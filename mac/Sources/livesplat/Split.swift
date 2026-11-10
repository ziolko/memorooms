// Step 8 (stage3/steps/s08_split.py): frame pose evaluation and split. For each frame, 2000 random pixels (SplitMix64) with da3p depth
// projected into every third frame that is >= 40 apart in the recording (other loops); agreement = fraction of visible points whose depth
// matches the neighbor's depth within 5 %. Good frame: agreement >= THR or no frames to compare with. Training on all good ones.
// Outlier poses (2026-11-07): frame farther than max(OUT_K × median, OUT_M m) from the median of camera positions in a symmetric window ±OUT_S s
// (at least OUT_N frames on each side) = wrong SfM registration (47331177: jumps of 2-167 m, smeared corridor) - excluded.
// Writes <D>/session/good_frames.json, <D>/session/split.json ({"train": [...]}). Computation in Float32 like in Python (MPS).
import Foundation

enum Split {
    static let THR = 0.3
    static let OUT_S = 3.0, OUT_N = 3, OUT_K = 10.0, OUT_M = 1.0

    /// Indices of frames whose poses are outliers relative to the local trajectory (see header).
    static func poseOutliers(_ ims: [Session.Img]) -> [Int] {
        let n = ims.count, C = ims.map { [$0.c2w[3], $0.c2w[7], $0.c2w[11]] }, t = ims.map { $0.t }
        var dev = [Double?](repeating: nil, count: n)
        for k in 0..<n {
            let b = (0..<k).filter { t[k] - t[$0] <= OUT_S }, a = ((k + 1)..<n).filter { t[$0] - t[k] <= OUT_S }
            guard b.count >= OUT_N, a.count >= OUT_N else { continue }
            let m = min(b.count, a.count), nb = Array(b.suffix(m)) + Array(a.prefix(m))
            var med = [0.0, 0.0, 0.0]
            for j in 0..<3 { let v = nb.map { C[$0][j] }.sorted(); med[j] = v.count % 2 == 1 ? v[v.count / 2] : 0.5 * (v[v.count / 2 - 1] + v[v.count / 2]) }
            dev[k] = ((0..<3).map { (C[k][$0] - med[$0]) * (C[k][$0] - med[$0]) }.reduce(0, +)).squareRoot()
        }
        let d = dev.compactMap { $0 }.sorted(); guard !d.isEmpty else { return [] }
        let thr = max(OUT_K * d[d.count / 2], OUT_M)
        return (0..<n).filter { dev[$0] != nil && dev[$0]! > thr }
    }

    struct Good: Codable { let good: [String]; let agree: [String: Double?]; let thr: Double }

    /// Depth map .bin (uint16 mm + source byte): depth in meters (Float).
    static func readDepth(_ path: String, _ n: Int) throws -> [Float] {
        guard let d = FileManager.default.contents(atPath: path) else { throw Fail("missing \(path)") }
        return d.withUnsafeBytes { b in (0..<n).map { Float(b.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) / 1000 } }
    }

    static func run(D: String) throws {
        let Se = "\(D)/session"
        let idx = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: "\(Se)/index.json")))
        let W = idx.tex[0], H = idx.tex[1], N = idx.images.count
        let fx = Float(idx.K[0]), fy = Float(idx.K[1]), cx = Float(idx.K[2]), cy = Float(idx.K[3])
        let Z = try idx.images.map { try readDepth("\(Se)/depth/da3p/\($0.name.dropLast(4)).bin", W * H) }
        let M = idx.images.map { $0.c2w.map { Float($0) } }                     // c2w by rows (4×4)
        let Mi: [[Float]] = M.map { m in                                         // inverse: [Rᵀ | -Rᵀ c]
            let R = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]], c = [m[3], m[7], m[11]]
            var o = [Float](repeating: 0, count: 12)
            for i in 0..<3 { for j in 0..<3 { o[4 * i + j] = R[j][i] }; o[4 * i + 3] = -(R[0][i] * c[0] + R[1][i] * c[1] + R[2][i] * c[2]) }
            return o
        }
        var rng = SplitMix(0); var agr = [Double?](repeating: nil, count: N)
        let refs = Array(stride(from: 0, to: N, by: 3))
        for k in 0..<N {
            let z = Z[k]; var ii = [Int](); for (p, v) in z.enumerated() where v > 0.1 { ii.append(p) }
            if ii.count < 500 { continue }
            let samp = (0..<2000).map { _ in ii[Int(rng.next() % UInt64(ii.count))] }
            let m = M[k]
            let X: [(Float, Float, Float)] = samp.map { p in
                let z0 = z[p], xc = (Float(p % W) + 0.5 - cx) / fx * z0, yc = (Float(p / W) + 0.5 - cy) / fy * z0
                return (m[0] * xc + m[1] * yc + m[2] * z0 + m[3], m[4] * xc + m[5] * yc + m[6] * z0 + m[7], m[8] * xc + m[9] * yc + m[10] * z0 + m[11])
            }
            var nv = 0, na = 0
            for j in refs where abs(j - k) >= 40 {
                let q = Mi[j], zj = Z[j]
                for x in X {
                    let yz = q[8] * x.0 + q[9] * x.1 + q[10] * x.2 + q[11]
                    let qz = max(yz, 1e-3)
                    let u = Int((fx * (q[0] * x.0 + q[1] * x.1 + q[2] * x.2 + q[3]) / qz + cx).rounded(.towardZero))
                    let v = Int((fy * (q[4] * x.0 + q[5] * x.1 + q[6] * x.2 + q[7]) / qz + cy).rounded(.towardZero))
                    guard yz > 0.1, u >= 0, u < W, v >= 0, v < H else { continue }
                    let d = zj[v * W + u]; if d <= 0 { continue }
                    let lr = log(max(yz, 1e-3) / max(d, 1e-3))
                    if lr < 0.05 { nv += 1; if abs(lr) < 0.05 { na += 1 } }
                }
            }
            if nv >= 500 { agr[k] = Double(na) / Double(nv) }
        }
        let outl = Set(poseOutliers(idx.images))
        let good = (0..<N).filter { (agr[$0] == nil || agr[$0]! >= THR) && !outl.contains($0) }
        var ag = [String: Double?](); for k in 0..<N { ag[idx.images[k].name] = agr[k] }
        try JSONEncoder().encode(Good(good: good.map { idx.images[$0].name }, agree: ag, thr: THR)).write(to: URL(fileURLWithPath: "\(Se)/good_frames.json"))
        try JSONSerialization.data(withJSONObject: ["train": good]).write(to: URL(fileURLWithPath: "\(Se)/split.json"))
        let a = agr.compactMap { $0 }.sorted(); let pc = { (p: Double) in a.isEmpty ? .nan : a[Int(p * Double(a.count - 1))] }
        print(String(format: "DONE: agreement p10/p50/p90 %.2f/%.2f/%.2f; without comparison %d; outlier poses %d%@; good frames (>= %.1f): %d/%d", pc(0.1), pc(0.5), pc(0.9),
                     N - a.count, outl.count, outl.isEmpty ? "" : " (" + outl.sorted().map { idx.images[$0].name } .joined(separator: ", ") + ")", THR, good.count, N))
    }
}
