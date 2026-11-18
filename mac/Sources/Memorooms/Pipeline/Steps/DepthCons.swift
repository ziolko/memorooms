// Step 9: consistent depth for all frames at once. For each good frame a smooth log-depth correction
// c_k (grid of GW×GH control points, bilinear interpolation), computed jointly (Adam, full batch; stops when the objective averaged
// over WINDOW iterations improves by less than TOL relative to the previous window, at most MAX_IT iterations):
//   - points: log(z_k·e^c_k) = log(z_point) at the pixels of the frame's COLMAP points, Cauchy SP;
//   - pair agreement: pixel of frame i -> 3D -> frame j: log(depth in j) = log(z_j·e^c_j) at the hit position (z_j bilinear between
//     its samples, nearest at depth edges), Cauchy SC, gate GATE;
//     pairs: temporal neighbors (±4, ±12) and from other loops (position < PAIR_D m, direction < PAIR_A°, gap > 60 frames);
//   - straight lines seen by many frames (Lines.multiFrame): anchors at the depth of the triangulated 3D line, used like points;
//   - grid smoothness (W_SM) and a weak prior c = 0 (W_0).
// After the correction, pixels next to the 3D lines get the line depth exactly (Lines.enforce).
// Depth maps are used at 1/DS resolution: map pixel x holds the full-resolution pixel DS·x + DS/2, i.e. the depth at map position x + OFF.
// Pixel and point samples drawn with SplitMix64; gradients computed by hand (exact analytic gradients, including the path
// through the hit position in frame j). The report splits the pair samples by outcome: used, outside frame j, no depth in j,
// behind / in front of j's surface by more than the gate. Writes <place>/session/depth/da3c/<frame>.bin (uint16 mm + source byte: 2 = COLMAP point
// within radius SRC_R px, 1 = interpolated depth).
import Foundation
import Metal

enum DepthCons {
    static let GW = 32, GH = 24, DS = 2
    static let SP: Float = 0.02, SC: Float = 0.02, GATE: Float = 0.15, W_SM: Float = 1.0, W_0: Float = 1e-3
    static let PAIR_D = 0.6, PAIR_A = 35.0, NPAIR = 3, NS = 600, NPT = 300, SRC_R = 25
    static let MAX_IT = 2000, WINDOW = 50, TOL = 1e-3
    static let OPT_SHARE = 0.3                                                  // part of the step's progress given to the optimization, the rest to writing
    static let OFF = (Float(DS / 2) + 0.5) / Float(DS)                          // map position of the depth sample of a map pixel

    struct Params { var W, H, GW, GH: Int32; var fx, fy, cx, cy, sc, sp, gate, off: Float }

    static func run(placeDir: String) throws {
        let files = PlaceFiles(placeDir), outDir = files.depthDA3C, t0 = Date()
        let index = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex)))
        let good = Set(try JSONDecoder().decode(Split.GoodFrames.self, from: Data(contentsOf: URL(fileURLWithPath: files.goodFrames))).good)
        var pointsByName = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionPoints)))
        if let d = FileManager.default.contents(atPath: files.sessionLidar), let lidar = try? JSONDecoder().decode([String: [[Double]]].self, from: d) {
            for (name, pts) in lidar { pointsByName[name, default: []] += pts }   // LiDAR depth (Depth step, iPhone Pro recordings)
        }
        let images = index.images.filter { good.contains($0.name) }, N = images.count
        let W0 = index.tex[0], H0 = index.tex[1], W = W0 / DS, H = H0 / DS
        var Z = [Float](repeating: 0, count: N * W * H), valid = [[Int32]](repeating: [], count: N)   // valid: map pixels with depth, per frame
        let lock = NSLock(); var firstError: Error? = nil
        Z.withUnsafeMutableBufferPointer { Zp in valid.withUnsafeMutableBufferPointer { validP in
            DispatchQueue.concurrentPerform(iterations: N) { i in
                guard let d = FileManager.default.contents(atPath: files.depthDA3PFile(images[i].name.dropLast(4))), d.count >= W0 * H0 * 2 else {
                    lock.lock(); if firstError == nil { firstError = Fail("missing \(files.depthDA3PFile(images[i].name.dropLast(4)))") }; lock.unlock(); return
                }
                var v = [Int32](); v.reserveCapacity(W * H)
                d.withUnsafeBytes { b in
                    for y in 0..<H { for x in 0..<W {
                        let z = Float(b.loadUnaligned(fromByteOffset: 2 * ((y * DS + DS / 2) * W0 + x * DS + DS / 2), as: UInt16.self)) / 1000
                        Zp[i * W * H + y * W + x] = z; if z > 0 { v.append(Int32(y * W + x)) }
                    } }
                }
                validP[i] = v
            }
        } }
        if let firstError { throw firstError }
        let M = images.map { $0.c2w }
        let C = M.map { ($0[3], $0[7], $0[11]) }, viewDir = M.map { ($0[2], $0[6], $0[10]) }
        // pairs
        var pairs = Set<[Int]>()
        for i in 0..<N {
            for d in [4, 12] where i + d < N { pairs.insert([i, i + d]); pairs.insert([i + d, i]) }
            var candidates = [(Double, Int)]()
            for j in 0..<N {
                let dist = Mat3.norm(Mat3.sub(C[j], C[i])), ang = acos(max(-1, min(1, Mat3.dot(viewDir[j], viewDir[i])))) * 180 / .pi
                if dist < PAIR_D && ang < PAIR_A && abs(j - i) > 60 { candidates.append((dist + ang / 100, j)) }
            }
            for (_, j) in candidates.sorted(by: { $0.0 < $1.0 }).prefix(NPAIR) { pairs.insert([i, j]); pairs.insert([j, i]) }
        }
        let pairList = pairs.sorted { $0[0] != $1[0] ? $0[0] < $1[0] : $0[1] < $1[1] }
        print("frames \(N), pairs \(pairList.count) (of which from other loops \(pairList.filter { abs($0[0] - $0[1]) > 60 }.count))")
        var rng = SplitMix(0)
        /// for each pair (i, j): n distinct pixels of frame i with depth, as triples (i, j, pixel)
        func samples(_ n: Int) -> [Int32] {
            var out = [Int32]()
            for pr in pairList where valid[pr[0]].count >= n {
                for v in rng.distinct(valid[pr[0]].count, n) { out += [Int32(pr[0]), Int32(pr[1]), valid[pr[0]][v]] }
            }
            return out
        }
        let trainSamples = samples(NS), evalSamples = samples(200)
        var ptFrame = [Int32](), ptU = [Float](), ptV = [Float](), ptZ = [Float]()
        for (i, im) in images.enumerated() {
            guard let pp = pointsByName[im.name], !pp.isEmpty else { continue }
            for k in rng.distinct(pp.count, min(pp.count, NPT * 2)) {
                ptFrame.append(Int32(i)); ptU.append(Float(pp[k][0] / Double(DS))); ptV.append(Float(pp[k][1] / Double(DS))); ptZ.append(Float(pp[k][2]))
            }
        }
        // straight lines seen by many frames: one 3D line for all of them -> anchors (pixel, line depth) like points, band at writing
        let cams = images.map { Lines.Cam(c2w: $0.c2w, fx: index.K[0], fy: index.K[1], cx: index.K[2], cy: index.K[3]) }
        let (frameLines, linesLog) = Lines.multiFrame(cams, W0, H0, depth: { try? Split.readDepth(files.depthDA3PFile(images[$0].name.dropLast(4)), W0 * H0) },
                                                      tex: { try? Image8.read(files.sessionTex(images[$0].name.dropLast(4))) })
        print(linesLog)
        var nLineAnchors = 0
        for (i, fl) in frameLines.enumerated() where !fl.anchors.isEmpty {
            for k in rng.distinct(fl.anchors.count, min(fl.anchors.count, NPT * 2)) {
                let a = fl.anchors[k]; ptFrame.append(Int32(i)); ptU.append(a.x / Float(DS)); ptV.append(a.y / Float(DS)); ptZ.append(a.z); nLineAnchors += 1
            }
        }
        print("line anchors among the points: \(nLineAnchors)")
        let isTrain = (0..<ptFrame.count).map { _ in rng.next() >> 63 == 0 }   // random half of the points for training, the rest for the report
        func pick<T>(_ a: [T], _ m: Bool) -> [T] { zip(a, isTrain).filter { $0.1 == m }.map { $0.0 } }
        // GPU
        let gpu = GPU.shared; try gpu.load(Paths.kernel("depthcons"), library: "depthcons")
        let Kds = index.K.map { Float($0 / Double(DS)) }
        var params = Params(W: Int32(W), H: Int32(H), GW: Int32(GW), GH: Int32(GH), fx: Kds[0], fy: Kds[1], cx: Kds[2], cy: Kds[3], sc: SC, sp: SP, gate: GATE, off: OFF)
        let bParams = gpu.dev.makeBuffer(bytes: &params, length: MemoryLayout<Params>.stride, options: .storageModeShared)!
        let c2wF = M.flatMap { m in (0..<12).map { Float(m[$0]) } }
        let w2cF = M.flatMap { m -> [Float] in                                   // inverse in Double, then Float (like np.linalg.inv -> float32)
            let Rt: Mat3.M3 = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]], t = Mat3.smul(Mat3.mulv(Rt, (m[3], m[7], m[11])), -1)
            return [Rt[0], Rt[1], Rt[2], t.0, Rt[3], Rt[4], Rt[5], t.1, Rt[6], Rt[7], Rt[8], t.2].map { Float($0) }
        }
        let bZ = gpu.buf(Z), bM = gpu.buf(c2wF), bMi = gpu.buf(w2cF), nG = N * GH * GW
        let G = gpu.zeros(nG * 4), dGp = gpu.zeros(nG * 4), dGq = gpu.zeros(nG * 4), m1 = gpu.zeros(nG * 4), m2 = gpu.zeros(nG * 4), sm = gpu.zeros(nG * 4)
        let acc = gpu.zeros(16)
        let bTr = gpu.buf(trainSamples), bEv = gpu.buf(evalSamples), nTr = trainSamples.count / 3, nEv = evalSamples.count / 3
        let trainPts = (gpu.buf(pick(ptFrame, true)), gpu.buf(pick(ptU, true)), gpu.buf(pick(ptV, true)), gpu.buf(pick(ptZ, true))), nTrainPts = pick(ptFrame, true).count
        let evalPts = (gpu.buf(pick(ptFrame, false)), gpu.buf(pick(ptU, false)), gpu.buf(pick(ptV, false)), gpu.buf(pick(ptZ, false))), nEvalPts = pick(ptFrame, false).count
        let pairRes = gpu.zeros(nEv * 4), pairOK = gpu.zeros(nEv), pointRes = gpu.zeros(nEvalPts * 4), pointOK = gpu.zeros(nEvalPts), dummy = gpu.zeros(4)

        func report(_ tag: String) {
            gpu.run("pairs", nEv, [bEv, bZ, G, bM, bMi, bParams, pairRes, pairOK, dummy, dummy, Int32(0)])
            gpu.run("points", nEvalPts, [evalPts.0, evalPts.1, evalPts.2, evalPts.3, bZ, G, bParams, pointRes, pointOK, dummy, dummy, Int32(0)])
            let r = pairRes.floats(nEv), ok = UnsafeBufferPointer(start: pairOK.ptr(UInt8.self), count: nEv)
            let a = (0..<nEv).filter { ok[$0] == 1 }.map { Double(abs(r[$0])) }
            var loopRes = [Double](), outcomes = [[Int]](repeating: [Int](repeating: 0, count: 6), count: 2)   // [neighbors, other loops][outcome]
            for s in 0..<nEv {
                let di: Int32 = evalSamples[3 * s] - evalSamples[3 * s + 1], loop = abs(di) > 60
                outcomes[loop ? 1 : 0][Int(ok[s])] += 1
                if loop && ok[s] == 1 { loopRes.append(Double(abs(r[s]))) }
            }
            let rp = pointRes.floats(nEvalPts), okp = UnsafeBufferPointer(start: pointOK.ptr(UInt8.self), count: nEvalPts)
            let ap = (0..<nEvalPts).filter { okp[$0] != 0 }.map { Double(abs(rp[$0])) }
            func quantile(_ x: [Double], _ f: Double) -> Double { let s = x.sorted(); let pos = f * Double(s.count - 1); let i = Int(pos); return i + 1 < s.count ? s[i] + (s[i + 1] - s[i]) * (pos - Double(i)) : s[i] }
            print(String(format: "%@: pair mismatch median %.2f %%, p90 %.2f %% (from other loops %.2f %%, p90 %.2f %%), within gate %.0f %%; points: median |Δ| %.2f %%",
                         tag, quantile(a, 0.5) * 100, quantile(a, 0.9) * 100, quantile(loopRes, 0.5) * 100, quantile(loopRes, 0.9) * 100, Double(a.count) / Double(nEv) * 100, quantile(ap, 0.5) * 100))
            for (k, name) in ["neighbors", "other loops"].enumerated() {
                let o = outcomes[k], n = Double(max(o.reduce(0, +), 1)), pct = { (c: Int) in Double(c) / n * 100 }
                print(String(format: "%@:   %@ samples: used %.1f %%, outside the frame %.1f %%, no depth %.1f %%, behind the surface %.1f %%, in front of the surface %.1f %%",
                             tag, name, pct(o[1]), pct(o[2]), pct(o[3]), pct(o[4]), pct(o[5])))
            }
        }
        report("before")
        var windowSum = 0.0, previousWindow = Double.infinity, iterations = 0
        let smoothCoef = Double(W_SM / (SC * SC) * 1e-2)                         // as in dc_adam
        func logIteration(_ it: Int) {
            let a = acc.floats(4), g = G.floats(nG).map { abs($0) }.sorted(), s = sm.floats(nG).reduce(0, +)
            print(String(format: "it %d: pairs %.3f, points %.3f, smoothness %.2e, |c| p95 %.1f %%; %.0f s", it, a[0] / max(a[1], 1), a[2] / max(a[3], 1), s,
                         g[Int(0.95 * Double(nG - 1))] * 100, Date().timeIntervalSince(t0)))
        }
        for it in 0..<MAX_IT {
            memset(acc.contents(), 0, 16)
            gpu.batch { c in
                gpu.run("pairs", nTr, [bTr, bZ, G, bM, bMi, bParams, dummy, dummy, dGp, acc, Int32(1)], cmd: c)
                gpu.run("points", nTrainPts, [trainPts.0, trainPts.1, trainPts.2, trainPts.3, bZ, G, bParams, dummy, dummy, dGq, acc, Int32(1)], cmd: c)
                gpu.run("dc_adam", nG, [G, dGp, dGq, acc, m1, m2, bParams, Int32(N), Int32(it + 1), W_SM, W_0, sm], cmd: c)
            }
            iterations = it + 1
            let a = acc.floats(4); windowSum += Double(a[0] / max(a[1], 1) + a[2] / max(a[3], 1))
            if it % 25 == 0 { Progress.report(OPT_SHARE * Double(it) / Double(MAX_IT)) }
            if it % 100 == 0 { logIteration(it) }
            if iterations % WINDOW == 0 {                                       // objective: mean data terms of the window + smoothness now
                let window = windowSum / Double(WINDOW) + smoothCoef * Double(sm.floats(nG).reduce(0, +)); windowSum = 0
                if previousWindow - window < TOL * previousWindow { break }
                previousWindow = window
            }
        }
        logIteration(iterations - 1)
        print("iterations \(iterations)\(iterations == MAX_IT ? " (limit reached without convergence)" : "")")
        report("after")
        // write at full resolution: correction interpolated at the pixel centers (the same field as in the kernels), source byte from radius
        // SRC_R around points; frames in parallel
        try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        let grid = G.floats(nG)
        /// per pixel along an axis: first grid node and the weight of the next one
        func nodes(_ size: Int, _ count: Int) -> [(Int, Float)] {
            (0..<size).map { let g = min((Float($0) + 0.5) / Float(size) * Float(count - 1), Float(count - 1) - 1e-4); return (Int(g), g - Float(Int(g))) }
        }
        let xNodes = nodes(W0, GW), yNodes = nodes(H0, GH)
        var written = 0
        DispatchQueue.concurrentPerform(iterations: N) { i in
            let im = images[i], base = im.name.dropLast(4)
            do {
                let z = try Split.readDepth(files.depthDA3PFile(base), W0 * H0)
                var nearPoint = [Bool](repeating: false, count: W0 * H0)
                for p in pointsByName[im.name] ?? [] { nearPoint[min(max(Int(p[1]), 0), H0 - 1) * W0 + min(max(Int(p[0]), 0), W0 - 1)] = true }
                nearPoint = Masks.dilate(nearPoint, W0, H0, 2 * SRC_R + 1)
                var out = Data(count: W0 * H0 * 3), corrected = [Float](repeating: 0, count: W0 * H0)
                out.withUnsafeMutableBytes { b in
                    let depthMM = b.bindMemory(to: UInt16.self), sourceByte = b.baseAddress!.advanced(by: W0 * H0 * 2).assumingMemoryBound(to: UInt8.self)
                    for y in 0..<H0 {
                        let (y0, ay) = yNodes[y]
                        for x in 0..<W0 {
                            let (x0, ax) = xNodes[x], node00 = i * GH * GW + y0 * GW + x0
                            let correction = (1 - ax) * (1 - ay) * grid[node00] + ax * (1 - ay) * grid[node00 + 1] + (1 - ax) * ay * grid[node00 + GW] + ax * ay * grid[node00 + GW + 1]
                            corrected[y * W0 + x] = z[y * W0 + x] > 0 ? z[y * W0 + x] * exp(correction) : 0     // computed in Float32
                        }
                    }
                    let lined = Lines.enforce(corrected, W0, H0, frameLines[i].fits)          // exact 3D line depth next to the lines
                    for k in 0..<(W0 * H0) {
                        depthMM[k] = UInt16(max(0, min(65535, lined[k] * 1000))); sourceByte[k] = lined[k] > 0 ? (nearPoint[k] ? 2 : 1) : 0
                    }
                }
                try out.write(to: URL(fileURLWithPath: files.depthDA3CFile(base)))
                lock.lock(); written += 1; if written % 25 == 0 { Progress.report(OPT_SHARE + (1 - OPT_SHARE) * Double(written) / Double(N)) }; lock.unlock()
            } catch { lock.lock(); if firstError == nil { firstError = error }; lock.unlock() }
        }
        if let firstError { throw Fail("could not write a depth map to \(outDir): \(firstError)") }
        print(String(format: "DONE: %@: %d frames; %.0f s", outDir, N, Date().timeIntervalSince(t0)))
    }
}
