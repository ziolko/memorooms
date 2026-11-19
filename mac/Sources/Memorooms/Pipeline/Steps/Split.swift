// Step 8: frame pose evaluation and split. For each frame, 2000 random pixels (SplitMix64) with da3p depth
// projected into every third frame that is >= 40 apart in the recording (other loops); agreement = fraction of visible points whose depth
// matches the neighbor's depth within 5 %. Good frame: agreement >= THR, or no frames to compare with and depth backed by COLMAP points
// (at least MIN_POINT_SHARE of the pixels). Training on all good ones.
// Outlier poses: a frame farther than max(OUT_K × median, OUT_M m) from the median of camera positions in a symmetric window ±OUT_S s
// (at least OUT_N frames on each side) is a wrong SfM registration (sudden jumps) and is excluded.
// Writes <place>/session/good_frames.json, <place>/session/split.json ({"train": [...]}). Computation in Float32.
import Foundation

enum Split {
    static let THR = 0.3
    static let OUT_S = 3.0, OUT_N = 3, OUT_K = 10.0, OUT_M = 1.0

    /// Indices of frames whose poses are outliers relative to the local trajectory (see header).
    static func poseOutliers(_ ims: [Session.Img]) -> [Int] {
        let n = ims.count, C = ims.map { [$0.c2w[3], $0.c2w[7], $0.c2w[11]] }, t = ims.map { $0.t }
        var deviation = [Double?](repeating: nil, count: n)
        for k in 0..<n {
            let before = (0..<k).filter { t[k] - t[$0] <= OUT_S }, after = ((k + 1)..<n).filter { t[$0] - t[k] <= OUT_S }
            guard before.count >= OUT_N, after.count >= OUT_N else { continue }
            let m = min(before.count, after.count), window = Array(before.suffix(m)) + Array(after.prefix(m))
            var med = [0.0, 0.0, 0.0]                                         // per-axis median of the symmetric window
            for j in 0..<3 { let v = window.map { C[$0][j] }.sorted(); med[j] = v.count % 2 == 1 ? v[v.count / 2] : 0.5 * (v[v.count / 2 - 1] + v[v.count / 2]) }
            deviation[k] = ((0..<3).map { (C[k][$0] - med[$0]) * (C[k][$0] - med[$0]) }.reduce(0, +)).squareRoot()
        }
        let d = deviation.compactMap { $0 }.sorted(); guard !d.isEmpty else { return [] }
        let thr = max(OUT_K * d[d.count / 2], OUT_M)
        return (0..<n).filter { deviation[$0] != nil && deviation[$0]! > thr }
    }

    struct GoodFrames: Codable { let good: [String]; let agree: [String: Double?]; let thr: Double }

    /// Depth map .bin (uint16 mm + source byte): depth in meters (Float).
    static func readDepth(_ path: String, _ n: Int) throws -> [Float] {
        guard let d = FileManager.default.contents(atPath: path) else { throw Fail("missing \(path)") }
        return d.withUnsafeBytes { b in (0..<n).map { Float(b.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) / 1000 } }
    }

    /// A frame without comparison needs at least this share of pixels whose depth comes from a frame with COLMAP points (source byte 2).
    static let MIN_POINT_SHARE = 0.5
    /// Share of the depth map's pixels with source byte 2 (DA3 corrected by the frame's COLMAP points; Depth.swift).
    static func pointShare(_ path: String, _ n: Int) throws -> Double {
        guard let d = FileManager.default.contents(atPath: path), d.count >= 3 * n else { throw Fail("missing \(path)") }
        return d.withUnsafeBytes { (b: UnsafeRawBufferPointer) in Double(b[(2 * n)..<(3 * n)].reduce(0) { $0 + ($1 == 2 ? 1 : 0) }) / Double(n) }
    }

    static func run(placeDir: String) throws {
        let files = PlaceFiles(placeDir)
        let index = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex)))
        let W = index.tex[0], H = index.tex[1], N = index.images.count
        let fx = Float(index.K[0]), fy = Float(index.K[1]), cx = Float(index.K[2]), cy = Float(index.K[3])
        let Z = try index.images.map { try readDepth(files.depthDA3PFile($0.name.dropLast(4)), W * H) }
        let M = index.images.map { $0.c2w.map { Float($0) } }                     // c2w by rows (4×4)
        let Mi: [[Float]] = M.map { m in                                         // inverse: [Rᵀ | -Rᵀ c]
            let R = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]], c = [m[3], m[7], m[11]]
            var o = [Float](repeating: 0, count: 12)
            for i in 0..<3 { for j in 0..<3 { o[4 * i + j] = R[j][i] }; o[4 * i + 3] = -(R[0][i] * c[0] + R[1][i] * c[1] + R[2][i] * c[2]) }
            return o
        }
        var rng = SplitMix(0); var agreement = [Double?](repeating: nil, count: N)
        let refs = Array(stride(from: 0, to: N, by: 3))
        for k in 0..<N {
            let z = Z[k]; var validPixels = [Int](); for (p, v) in z.enumerated() where v > 0.1 { validPixels.append(p) }
            if validPixels.count < 500 { continue }
            let samples = (0..<2000).map { _ in validPixels[Int(rng.next() % UInt64(validPixels.count))] }
            let m = M[k]
            let X: [(Float, Float, Float)] = samples.map { p in
                let z0 = z[p], xc = (Float(p % W) + 0.5 - cx) / fx * z0, yc = (Float(p / W) + 0.5 - cy) / fy * z0
                return (m[0] * xc + m[1] * yc + m[2] * z0 + m[3], m[4] * xc + m[5] * yc + m[6] * z0 + m[7], m[8] * xc + m[9] * yc + m[10] * z0 + m[11])
            }
            var visible = 0, agreeing = 0
            for j in refs where abs(j - k) >= 40 {
                let w2c = Mi[j], depthJ = Z[j]
                for x in X {
                    let zInJ = w2c[8] * x.0 + w2c[9] * x.1 + w2c[10] * x.2 + w2c[11]
                    let zInJClamped = max(zInJ, 1e-3)
                    let u = Int((fx * (w2c[0] * x.0 + w2c[1] * x.1 + w2c[2] * x.2 + w2c[3]) / zInJClamped + cx).rounded(.towardZero))
                    let v = Int((fy * (w2c[4] * x.0 + w2c[5] * x.1 + w2c[6] * x.2 + w2c[7]) / zInJClamped + cy).rounded(.towardZero))
                    guard zInJ > 0.1, u >= 0, u < W, v >= 0, v < H else { continue }
                    let dj = depthJ[v * W + u]; if dj <= 0 { continue }
                    let logRatio = log(max(zInJ, 1e-3) / max(dj, 1e-3))
                    if logRatio < 0.05 {                                         // visible: not behind j's surface
                        visible += 1; if abs(logRatio) < 0.05 { agreeing += 1 }
                    }
                }
            }
            if visible >= 500 { agreement[k] = Double(agreeing) / Double(visible) }
        }
        let outliers = Set(poseOutliers(index.images))
        // a frame without comparison is kept only when COLMAP points back its depth: DA3 alone on a view nothing else checks
        // (a sheer curtain right in front of the lens: depth jumping 0.8-2.3 m between neighbours) seeds a haze and eats the wall behind it
        let unchecked = Set((0..<N).filter { agreement[$0] == nil && (try? pointShare(files.depthDA3PFile(index.images[$0].name.dropLast(4)), W * H)) ?? 0 < MIN_POINT_SHARE })
        let good = (0..<N).filter { (agreement[$0] == nil || agreement[$0]! >= THR) && !outliers.contains($0) && !unchecked.contains($0) }
        var agreementByName = [String: Double?](); for k in 0..<N { agreementByName[index.images[k].name] = agreement[k] }
        try JSONEncoder().encode(GoodFrames(good: good.map { index.images[$0].name }, agree: agreementByName, thr: THR)).write(to: URL(fileURLWithPath: files.goodFrames))
        try JSONSerialization.data(withJSONObject: ["train": good]).write(to: URL(fileURLWithPath: files.splitJSON))
        let a = agreement.compactMap { $0 }.sorted(); let percentile = { (p: Double) in a.isEmpty ? .nan : a[Int(p * Double(a.count - 1))] }
        print(String(format: "DONE: agreement p10/p50/p90 %.2f/%.2f/%.2f; without comparison %d (of them DA3-only depth, dropped: %d); outlier poses %d%@; good frames (>= %.1f): %d/%d",
                     percentile(0.1), percentile(0.5), percentile(0.9), N - a.count, unchecked.count, outliers.count, outliers.isEmpty ? "" : " (" + outliers.sorted().map { index.images[$0].name } .joined(separator: ", ") + ")", THR, good.count, N))
    }
}
