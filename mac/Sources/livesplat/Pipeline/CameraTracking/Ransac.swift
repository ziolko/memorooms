// RANSAC on the GPU (Metal) for two-view geometry - the sampling phase of the LO-RANSAC from Geom.swift for many pairs at once: one threadgroup per
// pair, each thread draws minimal samples (7-point F, 4-point H DLT, 8-point E on rays), computes the model and its
// support (M-estimator: sum of truncated squared Sampson / transfer residuals), the group keeps the best model of the round.
// Rounds of 2048 hypotheses per pair up to a dynamic number of trials (from the inlier ratio, as in loransac). Local optimization
// of the best model (8-point / DLT on inliers, up to 10 steps) and the inlier mask stay on the CPU (Geom.localOpt), in parallel.
// F/H points Hartley-normalized per pair (float32), model denormalized before scoring in pixels - the same residuals as on the CPU.
import Foundation
import Metal

enum Ransac {
    typealias P2 = Geom.P2
    typealias V3 = Geom.V3
    typealias M3 = Geom.M3
    enum Kind {
        case f, h, e
        var minSamples: Int { switch self { case .f: return 7; case .h: return 4; case .e: return 8 } }
        var kernel: String { switch self { case .f: return "ransac_f"; case .h: return "ransac_h"; case .e: return "ransac_e" } }
        /// float4 entries per point pair in the data (E: two rays)
        var stride: Int { self == .e ? 2 : 1 }
    }

    struct PInfo { var off: UInt32, n: UInt32, seed: UInt32, pad: UInt32; var T1: SIMD4<Float>; var T2: SIMD4<Float> }   // 48 B as in the kernel
    static let BEST = 16                                                         // floats per pair result: score, nin, 2 unused, 9 model, 3 unused
    static let HPT = 8, TG = 256                                                 // hypotheses per thread, threads per group -> 2048 hypotheses per round

    static let gpu = GPU.shared
    static var loaded = false

    /// Sampling result for a pair: best model (row-major), inliers, score (sum of truncated residuals), number of trials.
    struct Raw { var model: M3? = nil; var nin = 0; var score = Double.greatestFiniteMagnitude; var trials = 0 }

    /// Sampling phase for all pairs: data[i] = the pair's points (F/H: float4 x1 y1 x2 y2 in pixels; E: 2 × float4 rays),
    /// n[i] point pairs, opts[i] (maxError in data units), seeds[i]; rounds up to the dynamic number of trials of each pair.
    static func sample(_ kind: Kind, data: [SIMD4<Float>], n: [Int], opts: [Geom.RansacOpts], seeds: [UInt64], norm: [(SIMD4<Float>, SIMD4<Float>)]? = nil) -> [Raw] {
        if !loaded { try! gpu.load(Paths.kernel("ransac"), library: "ransac"); loaded = true }
        let numPairs = n.count, minSamples = kind.minSamples
        var info = [PInfo](), off = 0
        for i in 0..<numPairs {
            let T = norm?[i] ?? (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(1, 0, 0, 0))
            let seed = UInt32(truncatingIfNeeded: seeds[i] &* 0x9E3779B97F4A7C15 >> 32)
            info.append(PInfo(off: UInt32(off), n: UInt32(n[i]), seed: seed, pad: 0, T1: T.0, T2: T.1)); off += n[i]
        }
        precondition(off * kind.stride == data.count)
        var out = [Raw](repeating: Raw(), count: numPairs), done = [Bool](repeating: false, count: numPairs)
        var maxTrials = [Int](repeating: 0, count: numPairs)                 // upper limit: from maxTrials and the minimum inlier ratio
        for i in 0..<numPairs {
            maxTrials[i] = min(opts[i].maxTrials, Geom.numTrials(Int(opts[i].minInlierRatio * 100000), 100000, minSamples, opts[i].confidence, opts[i].dynMult))
            if n[i] < minSamples { done[i] = true }
        }
        let bData = gpu.buf(data), bInfo = gpu.buf(info), perRound = HPT * TG
        var round: UInt32 = 0
        while true {
            let active = (0..<numPairs).filter { !done[$0] }
            if active.isEmpty { break }
            let bAct = gpu.buf(active.map { UInt32($0) }), bOut = gpu.zeros(4 * BEST * active.count)
            // maxRes shared per round: pairs with a different threshold go in separate calls (here: the same threshold for all pairs of a given kind)
            let maxRes = Float(opts[active[0]].maxError * opts[active[0]].maxError)
            gpu.runGroups(kind.kernel, active.count, TG, [bData, bInfo, bAct, round, maxRes, UInt32(HPT), bOut])
            let res = bOut.contents().assumingMemoryBound(to: Float.self)
            for (k, p) in active.enumerated() {
                let score = Double(res[BEST * k]), nin = Int(res[BEST * k + 1].bitPattern)
                out[p].trials += perRound
                if score < out[p].score { out[p].score = score; out[p].nin = nin; out[p].model = (0..<9).map { Double(res[BEST * k + 4 + $0]) } }
                // trials needed for the current best inlier count (as in loransac)
                let dynTrials = out[p].nin > 0 ? Geom.numTrials(out[p].nin, n[p], minSamples, opts[p].confidence, opts[p].dynMult) : Int.max
                let enough = out[p].trials >= dynTrials && out[p].trials >= opts[p].minTrials
                if out[p].trials >= maxTrials[p] || enough { done[p] = true }
            }
            round += 1
        }
        return out
    }

    /// Hartley normalization of a pair (like Geom.normalize): (s, cx, cy, 0) for both images.
    static func hartley(_ p: [P2]) -> SIMD4<Float> {
        let n = Double(p.count); var cx = 0.0, cy = 0.0
        for q in p { cx += q.0; cy += q.1 }; cx /= n; cy /= n
        var rms = 0.0; for q in p { rms += (q.0 - cx) * (q.0 - cx) + (q.1 - cy) * (q.1 - cy) }; rms = (rms / n).squareRoot()
        return SIMD4<Float>(Float(rms > 0 ? 2.0.squareRoot() / rms : 1), Float(cx), Float(cy), 0)
    }

    /// F for many pairs: sampling on the GPU + local optimization on the CPU (in parallel); result like Geom.ransacF.
    /// GPU input for F/H: all pairs' points as float4 (x1, y1, x2, y2) and each pair's Hartley normalization.
    static func pixelData(_ pairs: [([P2], [P2])]) -> (data: [SIMD4<Float>], norm: [(SIMD4<Float>, SIMD4<Float>)]) {
        var data = [SIMD4<Float>](); data.reserveCapacity(pairs.reduce(0) { $0 + $1.0.count })
        var norm = [(SIMD4<Float>, SIMD4<Float>)]()
        for (p1, p2) in pairs {
            for i in 0..<p1.count { data.append(SIMD4<Float>(Float(p1[i].0), Float(p1[i].1), Float(p2[i].0), Float(p2[i].1))) }
            norm.append(p1.isEmpty ? (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(1, 0, 0, 0)) : (hartley(p1), hartley(p2)))
        }
        return (data, norm)
    }

    static func F(_ pairs: [([P2], [P2])], opts: [Geom.RansacOpts], seeds: [UInt64]) -> [Geom.Report<M3>] {
        let (data, norm) = pixelData(pairs)
        let raw = sample(.f, data: data, n: pairs.map { $0.0.count }, opts: opts, seeds: seeds, norm: norm)
        var out = [Geom.Report<M3>](repeating: Geom.Report<M3>(), count: pairs.count)
        out.withUnsafeMutableBufferPointer { op in
            DispatchQueue.concurrentPerform(iterations: pairs.count) { i in
                let (p1, p2) = pairs[i], h1 = p1.map { ($0.0, $0.1, 1.0) }, h2 = p2.map { ($0.0, $0.1, 1.0) }
                op[i] = Geom.localOpt(raw[i], n: p1.count, minSamples: 7, localMin: 8, opts: opts[i],
                                      residuals: { F in (0..<p1.count).map { Geom.sampsonSq(h1[$0], h2[$0], F) } },
                                      local: { s in Geom.f8(s.map { p1[$0] }, s.map { p2[$0] }) })
            }
        }
        return out
    }
    static func H(_ pairs: [([P2], [P2])], opts: [Geom.RansacOpts], seeds: [UInt64]) -> [Geom.Report<M3>] {
        let (data, norm) = pixelData(pairs)
        let raw = sample(.h, data: data, n: pairs.map { $0.0.count }, opts: opts, seeds: seeds, norm: norm)
        var out = [Geom.Report<M3>](repeating: Geom.Report<M3>(), count: pairs.count)
        out.withUnsafeMutableBufferPointer { op in
            DispatchQueue.concurrentPerform(iterations: pairs.count) { i in
                let (p1, p2) = pairs[i]
                op[i] = Geom.localOpt(raw[i], n: p1.count, minSamples: 4, localMin: 4, opts: opts[i],
                                      residuals: { H in (0..<p1.count).map { Geom.hResidual(p1[$0], p2[$0], H) } },
                                      local: { s in Geom.hDLT(s.map { p1[$0] }, s.map { p2[$0] }) })
            }
        }
        return out
    }
    /// E on rays; opts[i].maxError in pixels (divided by f like Geom.ransacE).
    static func E(_ pairs: [([V3], [V3])], f: Double, opts: [Geom.RansacOpts], seeds: [UInt64]) -> [Geom.Report<M3>] {
        var data = [SIMD4<Float>]()                                             // per point pair: ray 1, ray 2
        for (r1, r2) in pairs {
            for i in 0..<r1.count {
                data.append(SIMD4<Float>(Float(r1[i].0), Float(r1[i].1), Float(r1[i].2), 0))
                data.append(SIMD4<Float>(Float(r2[i].0), Float(r2[i].1), Float(r2[i].2), 0))
            }
        }
        let rayOpts = opts.map { o -> Geom.RansacOpts in var p = o; p.maxError = o.maxError / f; return p }
        let raw = sample(.e, data: data, n: pairs.map { $0.0.count }, opts: rayOpts, seeds: seeds)
        var out = [Geom.Report<M3>](repeating: Geom.Report<M3>(), count: pairs.count)
        out.withUnsafeMutableBufferPointer { op in
            DispatchQueue.concurrentPerform(iterations: pairs.count) { i in
                let (r1, r2) = pairs[i]
                op[i] = Geom.localOpt(raw[i], n: r1.count, minSamples: 8, localMin: 8, opts: rayOpts[i],
                                      residuals: { E in (0..<r1.count).map { Geom.sampsonSq(r1[$0], r2[$0], E) } },
                                      local: { s in Geom.e8(s.map { r1[$0] }, s.map { r2[$0] }) })
            }
        }
        return out
    }
}
