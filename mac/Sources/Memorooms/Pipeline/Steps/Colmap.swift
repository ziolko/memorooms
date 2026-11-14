// Step 3: sparse reconstruction on keyframes - our own implementation, without the COLMAP program, following
// the same algorithm as its global pipeline (feature_extractor, sequential_matcher, geometric_verifier, view_graph_calibrator,
// global_mapper): SIFT features on the GPU (Sift.swift), pairs from the sequence (±SEQ_NEIGHBORS, quadratic) + loops and matching on the GPU (Match.swift),
// geometric verification, focal length from the view graph, rotation averaging and tracks (Geom.swift, Mapper.swift), global positioning,
// bundle adjustment and retriangulation (GP.swift, BA.swift, Tri.swift). SQLite database and model in the COLMAP layout (COLMAP tools
// can still read them). A single OPENCV camera (distortion self-calibration) with the initial focal length from step 1 without the “known” flag,
// refined from the view graph and in BA. SIFT with a lower PEAK threshold (the default 0.0067 yields too few features on low-texture surfaces such as white walls).
// iPhone recordings: the phone's gyroscope and gravity (motion.json) check the pair rotations before rotation averaging (Mapper.imuCheck).
// Person masks from step 2. Model -> <place>/colmap/model (+ points_colmap.json: image points with depth), focal length and principal point to video.json.
// Model read directly from the binary files (cameras.bin, images.bin, points3D.bin).
import Foundation
import MemoroomsShared
import SQLite3

enum Colmap {
    static let SEQ_NEIGHBORS = 12, PEAK = "0.002", NFEAT = "8192"
    // Distortion self-calibration: OPENCV camera (fx, fy, cx, cy, k1, k2, p1, p2) fitted in the mapper, frames undistorted in step 5.
    // Raw-camera footage needs real distortion; iPhone videos come out near zero (iOS already undistorts).

    /// params: for SIMPLE_PINHOLE (f, cx, cy). An OPENCV camera (self-calibration) is replaced on load with an equivalent
    /// distortion-free lens (f = (fx + fy)/2, same principal point; observations undistorted), original in dist (fx, fy, cx, cy, k1, k2, p1, p2).
    struct Camera { var model: Int32; let w: UInt64; let h: UInt64; var params: [Double]; var dist: [Double]? = nil }
    struct Image { let id: UInt32; let q: [Double]; let t: [Double]; let cam: UInt32; let name: String; let xy: [(Double, Double)]; let pid: [Int64] }
    struct Model {
        var cameras: [UInt32: Camera] = [:]; var images: [UInt32: Image] = [:]; var points: [Int64: (Double, Double, Double)] = [:]
    }

    /// Sequential reader of a COLMAP binary file.
    struct Reader {
        let data: Data; var offset = 0
        init(_ path: String) throws {
            guard let x = FileManager.default.contents(atPath: path) else { throw Fail("missing \(path)") }
            data = x
        }
        mutating func get<T>(_: T.Type) -> T {
            let v = data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: offset, as: T.self) }; offset += MemoryLayout<T>.size; return v
        }
        mutating func str() -> String {
            var b = [UInt8]()
            while true { let c = get(UInt8.self); if c == 0 { break }; b.append(c) }
            return String(decoding: b, as: UTF8.self)
        }
    }

    static let SIMPLE_PINHOLE: Int32 = 0, OPENCV: Int32 = 4                 // COLMAP camera model ids

    static func load(_ dir: String) throws -> Model {
        var m = Model()
        var r = try Reader("\(dir)/cameras.bin")
        let paramCount: [Int32: Int] = [0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12]   // per camera model id
        for _ in 0..<r.get(UInt64.self) {
            let id = r.get(UInt32.self), model = r.get(Int32.self), w = r.get(UInt64.self), h = r.get(UInt64.self)
            m.cameras[id] = Camera(model: model, w: w, h: h, params: (0..<paramCount[model]!).map { _ in r.get(Double.self) })
        }
        r = try Reader("\(dir)/images.bin")
        for _ in 0..<r.get(UInt64.self) {
            let id = r.get(UInt32.self)
            let q = (0..<4).map { _ in r.get(Double.self) }, t = (0..<3).map { _ in r.get(Double.self) }
            let cam = r.get(UInt32.self), name = r.str(); let n = Int(r.get(UInt64.self))
            var xy = [(Double, Double)](), pid = [Int64]()
            xy.reserveCapacity(n); pid.reserveCapacity(n)
            for _ in 0..<n { let x = r.get(Double.self), y = r.get(Double.self); xy.append((x, y)); pid.append(r.get(Int64.self)) }
            if let c = m.cameras[cam], c.model == OPENCV {                   // observations moved to the undistorted image (lens f, cx, cy)
                let p = c.params, fMean = (p[0] + p[1]) / 2
                xy = xy.map { pixel in
                    let distorted = ((pixel.0 - p[2]) / p[0], (pixel.1 - p[3]) / p[1])
                    let (x, y) = undistortNorm(distorted, p)
                    return (fMean * x + p[2], fMean * y + p[3])
                }
            }
            m.images[id] = Image(id: id, q: q, t: t, cam: cam, name: name, xy: xy, pid: pid)
        }
        for (id, c) in m.cameras where c.model == OPENCV {
            let fMean = (c.params[0] + c.params[1]) / 2
            m.cameras[id] = Camera(model: SIMPLE_PINHOLE, w: c.w, h: c.h, params: [fMean, c.params[2], c.params[3]], dist: c.params)
        }
        r = try Reader("\(dir)/points3D.bin")
        for _ in 0..<r.get(UInt64.self) {
            let id = Int64(r.get(UInt64.self)); let x = r.get(Double.self), y = r.get(Double.self), z = r.get(Double.self)
            r.offset += 3 + 8                                                   // skip color (3 bytes), error (double)
            let trackLength = Int(r.get(UInt64.self)); r.offset += trackLength * 8   // skip track: (image_id, point2D_idx)
            m.points[id] = (x, y, z)
        }
        return m
    }

    /// OPENCV distortion of normalized coordinates (p: fx, fy, cx, cy, k1, k2, p1, p2).
    static func distortNorm(_ q: (Double, Double), _ p: [Double]) -> (Double, Double) {
        let (x, y) = q, r2 = x * x + y * y, rad = 1 + p[4] * r2 + p[5] * r2 * r2
        return (x * rad + 2 * p[6] * x * y + p[7] * (r2 + 2 * x * x), y * rad + p[6] * (r2 + 2 * y * y) + 2 * p[7] * x * y)
    }
    /// Inverse of distortNorm (fixed-point iteration, like OpenCV undistortPoints).
    static func undistortNorm(_ q: (Double, Double), _ p: [Double]) -> (Double, Double) {
        var x = q.0, y = q.1
        for _ in 0..<20 {
            let (dx, dy) = distortNorm((x, y), p); x += q.0 - dx; y += q.1 - dy
        }
        return (x, y)
    }

    /// Image undistortion (W×H of this camera or downscaled by s): output pixel -> lens f, cx, cy -> distortion -> source
    /// pixel (COLMAP convention: pixel center +0.5). nearest: masks; outside the image / outside rows (bands): 0, valid = false.
    static func undistort(_ im: Image8, _ p: [Double], s: Double, rows: (Int, Int), nearest: Bool) -> (Image8, [Bool]) {
        let W = im.w, H = im.h, c = im.c, fMean = (p[0] + p[1]) / 2 * s, cx = p[2] * s, cy = p[3] * s
        var out = Image8(w: W, h: H, c: c), ok = [Bool](repeating: false, count: W * H)
        let firstRow = Double(rows.0), lastRow = Double(rows.1) - 1
        out.px.withUnsafeMutableBufferPointer { dstPx in ok.withUnsafeMutableBufferPointer { okPx in im.px.withUnsafeBufferPointer { srcPx in
            DispatchQueue.concurrentPerform(iterations: H) { j in
                for i in 0..<W {
                    let (xd, yd) = distortNorm(((Double(i) + 0.5 - cx) / fMean, (Double(j) + 0.5 - cy) / fMean), p)
                    let us = p[0] * s * xd + cx - 0.5, vs = p[1] * s * yd + cy - 0.5   // source pixel (0-based)
                    guard us >= 0, us <= Double(W - 1), vs >= firstRow, vs <= lastRow else { continue }
                    okPx[j * W + i] = true
                    let dst = (j * W + i) * c
                    if nearest {
                        let src = (Int(vs.rounded()) * W + Int(us.rounded())) * c
                        for k in 0..<c { dstPx[dst + k] = srcPx[src + k] }
                    } else {
                        let x0 = min(Int(us), W - 2), y0 = min(Int(vs), H - 2), ax = us - Double(x0), ay = vs - Double(y0)
                        let src00 = (y0 * W + x0) * c, src01 = (y0 * W + x0 + 1) * c, src10 = ((y0 + 1) * W + x0) * c, src11 = ((y0 + 1) * W + x0 + 1) * c
                        for k in 0..<c {
                            let p00 = Double(srcPx[src00 + k]), p01 = Double(srcPx[src01 + k])
                            let p10 = Double(srcPx[src10 + k]), p11 = Double(srcPx[src11 + k])
                            let value = ((p00 * (1 - ax) + p01 * ax) * (1 - ay) + (p10 * (1 - ax) + p11 * ax) * ay).rounded()
                            dstPx[dst + k] = UInt8(max(0, min(255, value)))
                        }
                    }
                }
            }
        } } }
        return (out, ok)
    }

    /// Image points with a 3D point: (u, v, depth in camera), only in front of the camera.
    static func imagePoints(_ m: Model, _ im: Image) -> [[Double]] {
        let R = Mat3.quatToRot(im.q); var out = [[Double]]()
        for (i, p) in im.pid.enumerated() where p >= 0 {
            guard let X = m.points[p] else { continue }
            let z = R[6] * X.0 + R[7] * X.1 + R[8] * X.2 + im.t[2]
            if z > 0 { out.append([im.xy[i].0, im.xy[i].1, z]) }
        }
        return out
    }

    static func run(placeDir: String) throws {
        let files = PlaceFiles(placeDir), fm = FileManager.default, t0 = Date()
        func log(_ s: String) { print("\(s); \(Int(Date().timeIntervalSince(t0))) s") }
        let video = try Frames.Video.load(files.videoJSON), frames = video.frames
        let keyframes = try JSONDecoder().decode(Masks.Keyframes.self, from: Data(contentsOf: URL(fileURLWithPath: files.keyframesJSON))).key
        if fm.fileExists(atPath: files.colmapDir) { try fm.removeItem(atPath: files.colmapDir) }
        try fm.createDirectory(atPath: files.colmapImages, withIntermediateDirectories: true); try fm.createDirectory(atPath: files.colmapMasks, withIntermediateDirectories: true)
        let W = video.width, H = video.height
        for k in keyframes {
            let file = frames[k].file
            try fm.createSymbolicLink(atPath: "\(files.colmapImages)/\(file)", withDestinationPath: URL(fileURLWithPath: files.frame(file)).standardizedFileURL.path)
            let mask = try Image8.read(files.mask(file), channels: 1)             // as in COLMAP: black = skip (mask: 0 = person / band)
            var big = Image8(w: W, h: H, c: 1)                                    // nearest neighbor to full resolution
            for y in 0..<H { let sy = y * mask.h / H; for x in 0..<W { big.px[y * W + x] = mask.px[sy * mask.w + x * mask.w / W] } }
            try big.write("\(files.colmapMasks)/\(file).png")
        }
        log("images: \(keyframes.count) of \(frames.count) frames")
        let db = files.colmapDatabase
        let f0 = video.f, cx0 = video.cx, cy0 = video.cy
        // database in the COLMAP layout (a single OPENCV camera without the known-focal-length flag) and SIFT features on the GPU (Sift.swift = VLFeat/COLMAP CPU,
        // 99.9 % of the same points); then matching (Match.swift: sequential pairs + loops on the GPU, matching on the GPU) -> matches table
        let imgNames = keyframes.map { frames[$0].file }.sorted()
        try Match.DB.create(db, w: W, h: H, params: [f0, f0, cx0, cy0, 0, 0, 0, 0], prior: false, names: imgNames)
        try Sift.runDB(db: db, images: files.colmapImages, masks: files.colmapMasks, Sift.Opts(peak: Double(PEAK)!, maxFeatures: Int(NFEAT)!), progress: { Progress.report(0.2 * $0) }) { log($0) }
        try Match.matchDB(db) { Progress.report(0.2 + 0.45 * $0) }
        // focal length from the data, not from a camera assumption (a fixed field-of-view start can converge to a wrong minimum): verification via the F matrix,
        // focal length from the view graph (Fetzer), pair poses, rotation averaging and tracks - our own (Mapper.swift, same as COLMAP's geometric_verifier,
        // view_graph_calibrator and global_mapper); geometries and camera written back to the database
        let database = try Match.DB(db)
        let (kp, names) = try database.keypoints(), cam = try database.camera()
        let lens = Geom.Lens(K: [f0, f0, cx0, cy0, 0, 0, 0, 0], w: Double(cam.w), h: Double(cam.h))
        let matches = try database.matches()
        let motion = imu(placeDir: placeDir, names: names, frames: frames)
        if motion == nil { log("no phone motion data for the images (not an iPhone recording): pair rotations not checked") }
        let front = try Mapper.front(kp: kp, names: names, matches: matches, lens: lens, log: log, imu: motion, verified: { Progress.report(0.7) })
        var model = front.0
        let pairs = front.1, calibratedLens = front.2
        try database.writeGeometries(pairs); try database.updateCamera(calibratedLens)
        log(String(format: "focal length from the view graph: %.0f px (start %.0f)", calibratedLens.f, f0)); Progress.report(0.72)
        try fm.createDirectory(atPath: "\(files.colmapSparse)/0", withIntermediateDirectories: true)
        // global positioning, bundle adjustment and retriangulation (GP.swift, BA.swift, Tri.swift - same as global_mapper), written to sparse/0
        guard model.images.count >= MIN_REG else { throw Fail("too few images with rotations: \(model.images.count) of \(keyframes.count) keyframes (required >= \(MIN_REG))") }
        log("model 0: \(model.images.count) images, global positioning"); Progress.report(0.75)
        try GP.solve(&model); GP.postFilter(&model)
        log("model 0: bundle adjustment"); Progress.report(0.8)
        try BA.iterative(&model)
        log("model 0: retriangulation"); Progress.report(0.9)
        let usablePairs = pairs.filter { $0.g.config != .degenerate && $0.g.config != .undefined }
        let triMatches = usablePairs.map { (Match.DB.pairId($0.a, $0.b), $0.a, $0.b, $0.g.inliers) }
        try Tri.run(&model, graph: Tri.Graph(model: model, matches: triMatches))
        try BA.save(model, "\(files.colmapSparse)/0", rigs: nil)
        Progress.report(1)
        try finish(placeDir: placeDir, nKey: keyframes.count, f0: f0)
    }

    /// The phone's motion sensors for the images (CoreMotion in motion.json of the iPhone recording): gravity at each image, image times
    /// and the gyroscope, on the motion clock (recording.json frame times from the first frame + video frame times, as Session.imuUp); nil
    /// without a recording.
    static func imu(placeDir: String, names: [UInt32: String], frames: [Frames.FrameRec]) -> Mapper.IMU? {
        guard let cap = Scale.capture(placeDir), let t0 = cap.frames.first?.t,
              let d = FileManager.default.contents(atPath: "\(cap.dir)/\(MotionFile.fileName)"),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let samples = j[MotionFile.samplesKey] as? [[Double]], samples.count > 100 else { return nil }
        let ts = samples.map { $0[MotionFile.time] }, gc = MotionFile.gravity, rc = MotionFile.rotationRate
        var timeOf = [String: Double](); for f in frames { timeOf[f.file] = f.time }
        var gravity = [UInt32: Geom.V3](), time = [UInt32: Double]()
        for (id, name) in names {
            guard let ft = timeOf[name] else { continue }
            let t = t0 + ft; var lo = 0, hi = ts.count - 1
            while lo < hi { let mid = (lo + hi) / 2; if ts[mid] < t { lo = mid + 1 } else { hi = mid } }
            if lo > 0 && abs(ts[lo - 1] - t) < abs(ts[lo] - t) { lo -= 1 }
            guard abs(ts[lo] - t) < 0.1 else { continue }
            gravity[id] = (samples[lo][gc], samples[lo][gc + 1], samples[lo][gc + 2]); time[id] = t
        }
        guard gravity.count >= names.count / 2 else { return nil }
        return Mapper.IMU(gravity: gravity, time: time, ts: ts, rate: samples.map { ($0[rc], $0[rc + 1], $0[rc + 2]) })
    }

    /// Abort the pipeline when the result is unreliable: too few images with a pose (< MIN_REG or < MIN_REG_FRAC of keyframes) or
    /// a nonsensical self-calibration - distortion non-monotonic within the frame or shifting the corners by > MAX_SHIFT of the radius.
    static let MIN_REG = 30, MIN_REG_FRAC = 0.6, MAX_SHIFT = 0.3
    static func check(_ m: Model, _ nKey: Int) throws {
        let n = m.images.count
        if n < MIN_REG || Double(n) < MIN_REG_FRAC * Double(nKey) {
            throw Fail(String(format: "too few images with a pose: %d of %d keyframes (required >= %d and >= %.0f %%)", n, nKey, MIN_REG, MIN_REG_FRAC * 100))
        }
        guard let c = m.cameras.values.first, let p = c.dist else { return }
        var r2max = 0.0                                                          // farthest frame corner (normalized coordinates)
        for (u, v) in [(0.0, 0.0), (Double(c.w), 0), (0, Double(c.h)), (Double(c.w), Double(c.h))] {
            let x = (u - p[2]) / p[0], y = (v - p[3]) / p[1]; r2max = max(r2max, x * x + y * y)
        }
        let k1 = p[4], k2 = p[5], shift = abs(k1 * r2max + k2 * r2max * r2max)
        // monotonic: d/dr of r·(1 + k1 r² + k2 r⁴) = 1 + 3 k1 r² + 5 k2 r⁴ > 0 up to the farthest corner
        let mono = stride(from: 0.0, through: r2max, by: r2max / 50).allSatisfy { 1 + 3 * k1 * $0 + 5 * k2 * $0 * $0 > 0 }
        if !mono || shift > MAX_SHIFT {
            throw Fail(String(format: "unreliable self-calibration: k1 %.4f, k2 %.4f (corner shift %.0f %%%@)", k1, k2, shift * 100, mono ? "" : ", non-monotonic"))
        }
    }

    /// Pick the largest model, image points, lens to video.json (rewritten as a dictionary: keys other than the lens are kept as they are).
    static func finish(placeDir: String, nKey: Int, f0: Double) throws {
        let files = PlaceFiles(placeDir), fm = FileManager.default
        let dirs = try fm.contentsOfDirectory(atPath: files.colmapSparse).filter { Int($0) != nil }.sorted()
        var best: (Model, String)? = nil
        for d in dirs {
            let m = try load("\(files.colmapSparse)/\(d)"); print("model \(d): \(m.images.count) images, \(m.points.count) points")
            if best == nil || m.images.count > best!.0.images.count { best = (m, d) }
        }
        guard let (m, d) = best else { throw Fail("COLMAP did not build a model") }
        try check(m, nKey)
        if fm.fileExists(atPath: files.colmapModel) { try fm.removeItem(atPath: files.colmapModel) }
        try fm.copyItem(atPath: "\(files.colmapSparse)/\(d)", toPath: files.colmapModel)
        try writePoints(m, files.colmapPoints)
        let p = m.cameras.values.first!.params
        var video = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: files.videoJSON))) as! [String: Any]
        video["f"] = p[0]; video["cx"] = p[1]; video["cy"] = p[2]
        try JSONSerialization.data(withJSONObject: video).write(to: URL(fileURLWithPath: files.videoJSON))
        let distNote = m.cameras.values.first!.dist.map { String(format: " (distortion: fx %.1f fy %.1f, k1 %.4f k2 %.4f p1 %.5f p2 %.5f)", $0[0], $0[1], $0[4], $0[5], $0[6], $0[7]) } ?? ""
        print(String(format: "DONE: model %@, %d/%d images, focal length %.0f -> %.0f px", d, m.images.count, nKey, f0, p[0]) + distNote)
    }

    static func writePoints(_ m: Model, _ path: String) throws {
        var pts = [String: [[Double]]]()
        for im in m.images.values { pts[im.name] = imagePoints(m, im) }
        try JSONSerialization.data(withJSONObject: pts).write(to: URL(fileURLWithPath: path))
    }
}
