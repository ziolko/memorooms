// Step 7: frame depth = COLMAP points where they exist, and Depth Anything 3 (CoreML, mac/convert/da3.py;
// multi-view with known poses and lens) in the gaps between them. Groups of 2·VIEWS+1 frames from a chain of every GAP-th frame; from each group
// the middle KEEP are written. Input as in the DA3 reference inference: tex 640×480 -> 504×378 (area averaging), ImageNet normalization, K
// rescaled, poses relative to the first view with median distance 1; network depth divided by the Umeyama scale (predicted poses
// vs given), upscaled to 640×480 (bilinear). Correction by a smooth map log(z_point / z_DA3) (Gaussian blur SIGMA px, outlier
// points > OUTLIER in log skipped, with no points nearby - the frame median).
// Straight lines of the photo made straight lines in 3D (Lines.straighten).
// Writes <place>/session/depth/da3p/<frame>.bin: uint16 mm (640×480) + source byte (2 = frame with points, 1 = DA3 only, 0 = none).
import Accelerate
import CoreML
import Foundation

enum Depth {
    typealias V3 = Mat3.V3
    typealias M3 = Mat3.M3
    static let VIEWS = 2, GAP = 6, KEEP = 3, PW = 504, PH = 378
    static let SIGMA = 25.0, OUTLIER = 0.3, MIN_PTS = 20

    /// Frame groups: (group order: center, then neighbors alternating, [(frame, position in group)]).
    /// Chains of every GAP-th frame are covered by windows of 2·VIEWS+1 frames moving by KEEP; each frame is written
    /// by the window in which it is most central (farthest from the window edge; first window on ties).
    static func groups(_ numFrames: Int) -> [([Int], [(Int, Int)])] {
        let groupSize = 2 * VIEWS + 1; var jobs = [([Int], [(Int, Int)])]()
        for chainStart in 0..<GAP {
            let chain = Array(stride(from: chainStart, to: numFrames, by: GAP)); if chain.isEmpty { continue }
            var starts = chain.count <= groupSize ? [0] : Array(stride(from: 0, through: chain.count - groupSize, by: KEEP))
            if chain.count > groupSize && starts.last! != chain.count - groupSize { starts.append(chain.count - groupSize) }
            func window(_ start: Int) -> [Int] { Array(chain[start..<min(chain.count, start + groupSize)]) }
            var owner = [Int: (centrality: Int, window: Int)]()                   // frame -> best window
            for (wi, start) in starts.enumerated() {
                let w = window(start)
                for (p, frame) in w.enumerated() {
                    let centrality = min(p, w.count - 1 - p)
                    if owner[frame] == nil || centrality > owner[frame]!.centrality { owner[frame] = (centrality, wi) }
                }
            }
            for (wi, start) in starts.enumerated() {
                let w = window(start); let owned = w.filter { owner[$0]!.window == wi }
                if owned.isEmpty { continue }
                let center = w.count / 2; var order = [w[center]]
                for i in stride(from: 1, through: center, by: 1) {
                    for side in [-1, 1] where center + side * i >= 0 && center + side * i < w.count { order.append(w[center + side * i]) }
                }
                jobs.append((order, owned.map { ($0, order.firstIndex(of: $0)!) }))
            }
        }
        return jobs
    }

    /// Downscale by area averaging (OpenCV INTER_AREA semantics at a non-integer scale), uint8, result rounded.
    static func resizeArea(_ im: Image8, _ ow: Int, _ oh: Int) -> Image8 {
        /// per output pixel: (source pixel, weight) of the source pixels it covers (partial at the ends)
        func tab(_ ssize: Int, _ dsize: Int) -> [[(Int, Float)]] {
            let scale = Double(ssize) / Double(dsize)
            return (0..<dsize).map { dx in
                let fsx1 = Double(dx) * scale, fsx2 = fsx1 + scale, cell = min(scale, Double(ssize) - fsx1)
                let sx1 = Int(ceil(fsx1)), sx2 = Int(floor(fsx2)); var t = [(Int, Float)]()
                if Double(sx1) - fsx1 > 1e-3 { t.append((sx1 - 1, Float((Double(sx1) - fsx1) / cell))) }
                for sx in sx1..<max(sx1, sx2) { t.append((sx, Float(1 / cell))) }
                if fsx2 - Double(sx2) > 1e-3 && sx2 < ssize { t.append((sx2, Float(min(min(fsx2 - Double(sx2), 1), cell) / cell))) }
                return t
            }
        }
        let xt = tab(im.w, ow), yt = tab(im.h, oh), c = im.c; var o = Image8(w: ow, h: oh, c: c)
        var buf = [Float](repeating: 0, count: ow * c)
        for dy in 0..<oh {
            var sum = [Float](repeating: 0, count: ow * c)                      // weighted sum of horizontally resampled rows
            for (sy, beta) in yt[dy] {
                for i in 0..<(ow * c) { buf[i] = 0 }
                for dx in 0..<ow { for (sx, a) in xt[dx] { for ch in 0..<c { buf[dx * c + ch] += Float(im.px[(sy * im.w + sx) * c + ch]) * a } } }
                for i in 0..<(ow * c) { sum[i] += beta * buf[i] }
            }
            for i in 0..<(ow * c) { o.px[dy * ow * c + i] = UInt8(max(0, min(255, sum[i].rounded(.toNearestOrEven)))) }
        }
        return o
    }

    /// Bilinear upscale of a Float map (OpenCV INTER_LINEAR semantics: pixel centers, border = last pixel).
    static func resizeLinear(_ z: [Float], _ w: Int, _ h: Int, _ ow: Int, _ oh: Int) -> [Float] {
        func tab(_ s: Int, _ d: Int) -> [(Int, Float)] {
            let sc = Double(s) / Double(d)
            return (0..<d).map { x in
                var f = Float((Double(x) + 0.5) * sc - 0.5); var i = Int(floor(f)); f -= Float(i)
                if i < 0 { i = 0; f = 0 }
                if i >= s - 1 { i = s - 1; f = 0 }
                return (i, f)
            }
        }
        let xt = tab(w, ow), yt = tab(h, oh); var o = [Float](repeating: 0, count: ow * oh)
        var r0 = [Float](repeating: 0, count: ow), r1 = [Float](repeating: 0, count: ow)
        for y in 0..<oh {
            let (sy, fy) = yt[y], sy1 = min(sy + 1, h - 1)
            for x in 0..<ow {
                let (sx, fx) = xt[x], sx1 = min(sx + 1, w - 1)
                r0[x] = z[sy * w + sx] * (1 - fx) + z[sy * w + sx1] * fx; r1[x] = z[sy1 * w + sx] * (1 - fx) + z[sy1 * w + sx1] * fx
            }
            for x in 0..<ow { o[y * ow + x] = r0[x] * (1 - fy) + r1[x] * fy }
        }
        return o
    }

    /// Gaussian blur like OpenCV GaussianBlur(ksize 0, sigma): kernel 2·round(4σ)+1, border reflected without repetition (BORDER_REFLECT_101).
    static func gaussBlur(_ a: [Float], _ w: Int, _ h: Int, _ sigma: Double) -> [Float] {
        let ks = Int((sigma * 8 + 1).rounded()) | 1, r = ks / 2
        var k = (0..<ks).map { exp(-Double(($0 - r) * ($0 - r)) / (2 * sigma * sigma)) }; let s = k.reduce(0, +); k = k.map { $0 / s }
        let kf = k.map { Float($0) }
        func pass(_ x: [Float], _ w: Int, _ h: Int) -> [Float] {                // horizontal, result transposed (h × w -> w × h)
            var out = [Float](repeating: 0, count: w * h); var row = [Float](repeating: 0, count: w + 2 * r); var res = [Float](repeating: 0, count: w)
            for y in 0..<h {
                for i in 0..<(w + 2 * r) {                                      // row padded by r on both sides (reflect 101)
                    var j = i - r; while j < 0 || j >= w { j = j < 0 ? -j : 2 * w - 2 - j }
                    row[i] = x[y * w + j]
                }
                vDSP_conv(row, 1, kf, 1, &res, 1, vDSP_Length(w), vDSP_Length(ks))
                for xx in 0..<w { out[xx * h + y] = res[xx] }
            }
            return out
        }
        return pass(pass(a, w, h), h, w)
    }

    /// DA3 depth (H×W) combined with points (u, v, z): (depth, agreement with points, or nil with < MIN_PTS points).
    static func fuse(_ z: [Float], _ W: Int, _ H: Int, _ pts: [[Double]]) -> ([Float], Double?) {
        var u = [Int](), v = [Int](), pointZ = [Double](), logRatio = [Double]()
        for p in pts {
            let ui = min(max(Int(p[0]), 0), W - 1), vi = min(max(Int(p[1]), 0), H - 1), zz = z[vi * W + ui]
            if p[2] > 0 && zz > 0 { u.append(ui); v.append(vi); pointZ.append(p[2]); logRatio.append(log(p[2] / Double(zz))) }
        }
        if logRatio.count < MIN_PTS { return (z, nil) }
        let med = median(logRatio); let inlier = logRatio.map { abs($0 - med) < OUTLIER }
        let inliers = (0..<logRatio.count).filter { inlier[$0] }
        // smooth correction map = blurred sum of log ratios / blurred point count (Nadaraya-Watson), the inlier median where there are no points
        var num = [Float](repeating: 0, count: W * H), den = [Float](repeating: 0, count: W * H)
        for i in inliers { num[v[i] * W + u[i]] += Float(logRatio[i]); den[v[i] * W + u[i]] += 1 }
        num = gaussBlur(num, W, H, SIGMA); den = gaussBlur(den, W, H, SIGMA)
        let globalLog = Float(median(inliers.map { logRatio[$0] }))
        var zf = [Float](repeating: 0, count: W * H)
        for i in 0..<(W * H) where z[i] > 0 {
            let correction = den[i] > 1e-4 ? (num[i] + globalLog * 1e-4) / (den[i] + 1e-4) : globalLog
            zf[i] = z[i] * exp(correction)
        }
        let fit = median(inliers.map { abs(Double(zf[v[$0] * W + u[$0]]) / pointZ[$0] - 1) })
        return (zf, fit)
    }

    /// Umeyama scale (evo, with scale correction): given translations (est) -> predicted (ref).
    static func umeyamaScale(_ est: [V3], _ ref: [V3]) -> Double {
        let n = Double(est.count)
        var me: V3 = (0, 0, 0), mr: V3 = (0, 0, 0)
        for i in 0..<est.count { me = Mat3.add(me, est[i]); mr = Mat3.add(mr, ref[i]) }
        me = Mat3.smul(me, 1 / n); mr = Mat3.smul(mr, 1 / n)
        var sig = 0.0, C: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0]
        for i in 0..<est.count {
            let a = Mat3.sub(est[i], me), b = Mat3.sub(ref[i], mr); sig += Mat3.dot(a, a) / n
            for r in 0..<3 { for c in 0..<3 { C[3 * r + c] += Mat3.comp(b, r) * Mat3.comp(a, c) / n } }
        }
        let ev = Mat3.eigSym3(Mat3.mulAcc(Mat3.tr(C), C)).vals                  // singular values ascending
        let sv = (max(ev.0, 0).squareRoot(), max(ev.1, 0).squareRoot(), max(ev.2, 0).squareRoot())
        let det = Mat3.det(C)
        return (sv.2 + sv.1 + (det < 0 ? -sv.0 : sv.0)) / sig
    }

    /// CoreML output as [Float] in row-major order (Float16 or Float32, taking memory strides into account).
    static func floats(_ a: MLMultiArray) -> [Float] {
        let shape = a.shape.map { $0.intValue }, strides = a.strides.map { $0.intValue }, n = shape.reduce(1, *)
        var out = [Float](repeating: 0, count: n); var index = [Int](repeating: 0, count: shape.count)   // multi-index of element i
        a.withUnsafeBytes { b in
            for i in 0..<n {
                var off = 0; for d in 0..<shape.count { off += index[d] * strides[d] }
                out[i] = a.dataType == .float16 ? Float(b.load(fromByteOffset: 2 * off, as: Float16.self)) : b.load(fromByteOffset: 4 * off, as: Float.self)
                var d = shape.count - 1; while d >= 0 { index[d] += 1; if index[d] < shape[d] { break }; index[d] = 0; d -= 1 }   // increment, last axis fastest
            }
        }
        return out
    }

    static func invertRigid4x4(_ m: [Double]) -> [Double] {                             // inverse of [R|t]
        let Rt: M3 = [m[0], m[4], m[8], m[1], m[5], m[9], m[2], m[6], m[10]], t = Mat3.smul(Mat3.mulv(Rt, (m[3], m[7], m[11])), -1)
        return [Rt[0], Rt[1], Rt[2], t.0, Rt[3], Rt[4], Rt[5], t.1, Rt[6], Rt[7], Rt[8], t.2, 0, 0, 0, 1]
    }

    static func mul44(_ a: [Double], _ b: [Double]) -> [Double] {
        var o = [Double](repeating: 0, count: 16)
        for i in 0..<4 { for j in 0..<4 { var s = 0.0; for k in 0..<4 { s += a[4 * i + k] * b[4 * k + j] }; o[4 * i + j] = s } }
        return o
    }

    static func run(placeDir: String) throws {
        // measurements (LSP_DEPTH_*): JOBS - only the first groups, OUT - output directory, UNITS gpu|all|ane - CoreML devices, PREFETCH=1 -
        // the next group's input is prepared while the current one is computed
        let env = ProcessInfo.processInfo.environment
        let files = PlaceFiles(placeDir), outDir = env["LSP_DEPTH_OUT"] ?? files.depthDA3P, t0 = Date()
        let index = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex)))
        var pointsByName = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionPoints)))
        // iPhone Pro recordings: LiDAR depth as more points (dense where it reaches; DA3 is bent on smooth walls); also for depth-cons
        let every = Int(ProcessInfo.processInfo.environment["MEMOROOMS_LIDAR_EVERY"] ?? "") ?? 1
        if every > 0, let lidar = Scale.lidarPoints(placeDir: placeDir, every: every) {
            print(lidar.note)
            for (name, pts) in lidar.points { pointsByName[name, default: []] += pts }
            try JSONSerialization.data(withJSONObject: lidar.points).write(to: URL(fileURLWithPath: files.sessionLidar))
        } else if FileManager.default.fileExists(atPath: files.sessionLidar) { try FileManager.default.removeItem(atPath: files.sessionLidar) }
        let images = index.images, N = images.count, W = index.tex[0], H = index.tex[1]
        try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        let units: MLComputeUnits = ["all": .all, "ane": .cpuAndNeuralEngine][env["LSP_DEPTH_UNITS"] ?? ""] ?? .cpuAndGPU
        let tl = Date(); let model = try Masks.loadModel("DA3", units: units); let numViews = 2 * VIEWS + 1
        print(String(format: "DA3 model: %.1f s (devices %@)", Date().timeIntervalSince(tl), env["LSP_DEPTH_UNITS"] ?? "gpu"))
        let prefetch = env["LSP_DEPTH_PREFETCH"] == "1"
        // input sets (2 with prefetching: one being computed, the other being prepared)
        let inputSets = try (0..<(prefetch ? 2 : 1)).map { _ in
            (try MLMultiArray(shape: [1, NSNumber(value: numViews), 3, NSNumber(value: PH), NSNumber(value: PW)], dataType: .float32),
             try MLMultiArray(shape: [1, NSNumber(value: numViews), 4, 4], dataType: .float32), try MLMultiArray(shape: [1, NSNumber(value: numViews), 3, 3], dataType: .float32))
        }
        let mean: [Float] = [0.485, 0.456, 0.406], std: [Float] = [0.229, 0.224, 0.225]
        let sx = Float(PW) / Float(W), sy = Float(PH) / Float(H)
        let K = index.K.map { Float($0) }
        var stats = [(Int, Double?)](), lineStats = [(Int, Int)](), firstWriteError: Error? = nil; var jobs = groups(N); var done = 0
        if let n = env["LSP_DEPTH_JOBS"].flatMap(Int.init) { jobs = Array(jobs.prefix(n)) }
        let writeQueue = DispatchQueue(label: "write", attributes: .concurrent), writeGroup = DispatchGroup(), lock = NSLock()
        /// camera center of a world -> camera pose [R|t] (row-major 4×4)
        func center(_ w2c: [Double]) -> V3 { let c = invertRigid4x4(w2c); return (c[3], c[7], c[11]) }
        /// input of group j into a set: images, poses, lens; returns world -> camera poses
        func prepareInput(_ j: Int, _ set: (MLMultiArray, MLMultiArray, MLMultiArray)) throws -> [[Double]] {
            // group shorter than numViews views (short video: frame chain < 2·VIEWS+1) - padded by repeating its frames (the network input has a fixed numViews);
            // only real positions are written (owned)
            let g0 = jobs[j].0, views = (0..<numViews).map { g0[$0 % g0.count] }, (x, ex, ix) = set
            let imagesP = x.dataPointer.assumingMemoryBound(to: Float.self), extrinsicsP = ex.dataPointer.assumingMemoryBound(to: Float.self), intrinsicsP = ix.dataPointer.assumingMemoryBound(to: Float.self)
            var w2c = [[Double]]()
            for (v, k) in views.enumerated() {
                let im = resizeArea(try Image8.read("\(files.sessionTexDir)/\(images[k].name)"), PW, PH), base = v * 3 * PH * PW
                for i in 0..<(PH * PW) { for c in 0..<3 { imagesP[base + c * PH * PW + i] = (Float(im.px[3 * i + 2 - c]) / 255 - mean[c]) / std[c] } }
                w2c.append(invertRigid4x4(images[k].c2w).map { Double(Float($0)) })           // like np.linalg.inv(...).astype(float32)
                let kk: [Float] = [K[0] * sx, 0, K[2] * sx, 0, K[1] * sy, K[3] * sy, 0, 0, 1]
                for i in 0..<9 { intrinsicsP[v * 9 + i] = kk[i] }
            }
            // poses relative to the first view, median distance from it = 1 (lower median for an even count)
            let ref = invertRigid4x4(w2c[0]); var relPoses = w2c.map { mul44($0, ref) }
            let dists = relPoses.map { Mat3.norm(center($0)) }.sorted()
            let medianDist = max(dists[(dists.count - 1) / 2], 0.1)
            for v in 0..<numViews { for r in 0..<3 { relPoses[v][4 * r + 3] /= medianDist }; for i in 0..<16 { extrinsicsP[v * 16 + i] = Float(relPoses[v][i]) } }
            return w2c
        }
        let prepQueue = DispatchQueue(label: "DA3 input"); var next: [[Double]]? = nil, nextErr: Error? = nil; let prepGroup = DispatchGroup()
        var tPrep = 0.0, tPred = 0.0
        for (j, (_, owned)) in jobs.enumerated() {
            let set = inputSets[j % inputSets.count]; var w2c: [[Double]]
            let tp0 = Date()
            if prefetch {
                if j == 0 { next = try autoreleasepool { try prepareInput(0, set) } } else { prepGroup.wait(); if let e = nextErr { throw e } }
                w2c = next!
                if j + 1 < jobs.count {
                    let s2 = inputSets[(j + 1) % inputSets.count]; prepGroup.enter()
                    prepQueue.async { autoreleasepool { do { next = try prepareInput(j + 1, s2) } catch { nextErr = error } }; prepGroup.leave() }
                }
            } else { w2c = try autoreleasepool { try prepareInput(j, set) } }
            let tq0 = Date(); tPrep += tq0.timeIntervalSince(tp0)
            let (predExtrinsics, predDepth): ([Float], [Float]) = try autoreleasepool {             // network output (IOSurface) released immediately, not at process end
                let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["images": set.0, "extrinsics": set.1, "intrinsics": set.2]))
                return (floats(out.featureValue(for: "pred_extrinsics")!.multiArrayValue!), floats(out.featureValue(for: "depth")!.multiArrayValue!))
            }
            tPred += Date().timeIntervalSince(tq0)
            // scale: given camera positions (est) to predicted (ref)
            let est = w2c.map(center)
            let predCenters = (0..<numViews).map { v -> V3 in center((0..<12).map { Double(predExtrinsics[v * 12 + $0]) } + [0, 0, 0, 1]) }
            let s = Float(umeyamaScale(est, predCenters))
            for (r, slot) in owned {                                            // frame r is view `slot` of the group
                let d = (0..<(PH * PW)).map { predDepth[slot * PH * PW + $0] / s }
                let name = images[r].name, pts = pointsByName[name] ?? []
                writeGroup.enter()
                writeQueue.async {
                    defer { writeGroup.leave() }
                    let dz = resizeLinear(d, PW, PH, W, H)
                    let (fusedPts, fit) = pts.isEmpty ? (dz, nil) : fuse(dz, W, H, pts)
                    // straight lines of the photo are straight lines in 3D (Lines.straighten)
                    let gray = (try? Image8.read(files.sessionTex(name.dropLast(4)))).map { Lines.gray($0) }
                    let (fused, nSeg, nFit) = gray.map { Lines.straighten(fusedPts, $0, W, H) } ?? (fusedPts, 0, 0)
                    let mask = (try? Image8.read(files.sessionMask(name.dropLast(4)), channels: 1))?.px ?? [UInt8](repeating: 255, count: W * H)
                    var outData = Data(count: W * H * 3)
                    outData.withUnsafeMutableBytes { b in
                        let depthMM = b.bindMemory(to: UInt16.self), sourceByte = b.baseAddress!.advanced(by: W * H * 2).assumingMemoryBound(to: UInt8.self)
                        for i in 0..<(W * H) {
                            let zo = mask[i] > 0 ? fused[i] : 0
                            depthMM[i] = UInt16(max(0, min(65535, zo * 1000))); sourceByte[i] = zo > 0 ? (fit != nil ? 2 : 1) : 0
                        }
                    }
                    var writeError: Error? = nil
                    do { try outData.write(to: URL(fileURLWithPath: "\(outDir)/\(name.dropLast(4)).bin")) } catch { writeError = error }
                    lock.lock(); stats.append((pts.count, fit)); lineStats.append((nSeg, nFit)); if firstWriteError == nil { firstWriteError = writeError }; lock.unlock()
                }
                done += 1
            }
            Progress.report(Double(j + 1) / Double(jobs.count))
            if j % 50 == 0 { print(String(format: "%d/%d: groups %d/%d; %.0f s", done, N, j + 1, jobs.count, Date().timeIntervalSince(t0))) }
        }
        writeGroup.wait()
        if let firstWriteError { throw Fail("could not write a depth map to \(outDir): \(firstWriteError)") }
        print(String(format: "time: input (waiting) %.1f s, network %.1f s, groups %d", tPrep, tPred, jobs.count))
        let fits = stats.compactMap { $0.1 }
        print(String(format: "straight lines: median %.0f segments and %.0f straightened line sides per frame", median(lineStats.map { Double($0.0) }), median(lineStats.map { Double($0.1) })))
        print(String(format: "DONE: %d frames -> %@; median points per frame %.0f, median agreement with points %.1f%%, frames without points %.0f%%; %.0f s",
                     N, outDir, median(stats.map { Double($0.0) }), median(fits) * 100, Double(stats.count - fits.count) / Double(stats.count) * 100, Date().timeIntervalSince(t0)))
    }
}
