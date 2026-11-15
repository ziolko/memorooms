// Step 5: training session from the COLMAP model.
// - world: y axis up, meters, origin = first image. Vertical: iPhone recording - IMU gravity (motion.json) carried into the world
//   via camera poses, averaged over images (imuUp; the vertical guessed below can be off by tens of degrees in close-ups with the camera tilted down);
//   without IMU - mean image “up” direction (up_cam) over images, refined by the normal of the largest plane of points deviating from
//   it by < PLANE_DEG (floor or ceiling; RANSAC); scale from step 4;
// - session frame img_<n> = COLMAP image (time order), c2w in OpenCV axes;
// - tex/ 640×480 (depth, init), frames/ = links to 1920×1440 frames (training), masks/ 640×480 (255 = pixel used),
//   points.json: the image's COLMAP points in tex pixels with depth in meters (closer than 10 cm = bad point);
// - K in tex pixels with the pixel-center convention (cx - 1) · 640 / 1920.
// - gains.json: log brightness gain of every frame against the others, from the COLMAP points' brightness, and whether the
//   recording used the camera's global tone mapping (FrameGains.swift);
// Writes <place>/session/{index.json, tex/, frames/, masks/, points.json, gains.json, world.json (COLMAP -> session world, for step 6)}.
// Plane RANSAC with the SplitMix64 generator (deterministic sample sequence, points in identifier order).
import Foundation
import MemoroomsShared

enum Session {
    static let PLANE_DEG = 20.0, TW = 640, TH = 480

    struct Img: Codable { let name: String; let src: String; let c2w: [Double]; let t: Double }
    struct Index: Codable { let tex: [Int]; let K: [Double]; let images: [Img] }
    struct World: Codable { let A: [[Double]]; let s: Double; let C0: [Double] }
    typealias V3 = Mat3.V3
    typealias M3 = Mat3.M3


    /// Normal of the largest plane deviating from up by < PLANE_DEG (RANSAC with 3000 samples, then a fit to all its points).
    static func planeUp(_ X: [V3], _ up: V3, _ tol: Double) -> (V3?, Int) {
        var rng = SplitMix(0); var bestCount = 0; var bestNormal: V3? = nil; var bestPoint: V3 = (0, 0, 0)
        let cosLim = cos(PLANE_DEG * .pi / 180)
        for _ in 0..<3000 {
            let i = rng.distinct(X.count, 3)
            let a = X[i[0]], b = X[i[1]], c = X[i[2]]
            var n = Mat3.cross(Mat3.sub(b, a), Mat3.sub(c, a)); let ln = Mat3.norm(n)
            if ln < 1e-9 { continue }
            n = Mat3.smul(n, 1 / ln)
            if abs(Mat3.dot(n, up)) < cosLim { continue }
            var k = 0; for p in X where abs(Mat3.dot(Mat3.sub(p, a), n)) < tol { k += 1 }
            if k > bestCount { bestCount = k; bestNormal = n; bestPoint = a }
        }
        guard let n0 = bestNormal else { return (nil, 0) }
        let inliers = X.filter { abs(Mat3.dot(Mat3.sub($0, bestPoint), n0)) < tol }
        var mean: V3 = (0, 0, 0); for p in inliers { mean = Mat3.add(mean, p) }; mean = Mat3.smul(mean, 1 / Double(inliers.count))
        var C: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0]
        for p in inliers { let d = Mat3.sub(p, mean); for r in 0..<3 { for q in 0..<3 { C[3 * r + q] += Mat3.comp(d, r) * Mat3.comp(d, q) } } }
        let n = Mat3.eigSym3(C).vecs.0
        return (Mat3.dot(n, up) > 0 ? n : Mat3.smul(n, -1), inliers.count)
    }

    /// Vertical from the IMU gravity of an iPhone recording: for an image (time in video t, rotation world -> camera R) the phone gravity from motion.json
    /// at time t0 + t (t0 = first frame of the recording), rotated phone -> camera (M) and camera -> world; vertical = minus the mean.
    /// M: rotation of the phone axes by ±90°/180° (24 possible) - the one for which the vertical varies least between images (app: portrait, back
    /// camera). Result only when the median spread < IMU_MAX_SPREAD; returns (vertical, spread [°]).
    static let IMU_MAX_SPREAD = 3.0
    static func imuUp(placeDir: String, times: [Double], Rs: [M3]) -> (V3, Double)? {
        guard let samples = Recordings.motion(placeDir) else { return nil }                      // all recordings, on the frames' clock
        let ts = samples.map { $0[MotionFile.time] }, gc = MotionFile.gravity
        func gravityAt(_ t: Double) -> V3? {                                   // nil: no sample near (a recording without motion)
            var lo = 0, hi = ts.count - 1
            while lo < hi { let mid = (lo + hi) / 2; if ts[mid] < t { lo = mid + 1 } else { hi = mid } }
            if lo > 0 && abs(ts[lo - 1] - t) < abs(ts[lo] - t) { lo -= 1 }
            return abs(ts[lo] - t) < 0.1 ? (samples[lo][gc], samples[lo][gc + 1], samples[lo][gc + 2]) : nil
        }
        let near = times.indices.compactMap { i in gravityAt(times[i]).map { (Rs[i], $0) } }
        guard near.count >= times.count / 2 else { return nil }
        let Rs = near.map { $0.0 }, gravity = near.map { $0.1 }
        var best: (V3, Double)? = nil
        for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            for sx in [1.0, -1.0] { for sy in [1.0, -1.0] { for sz in [1.0, -1.0] {
                var phoneToCam: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0]; phoneToCam[perm[0]] = sx; phoneToCam[3 + perm[1]] = sy; phoneToCam[6 + perm[2]] = sz
                guard abs(Mat3.det(phoneToCam) - 1) < 1e-9 else { continue }                    // rotations only (no reflections)
                let ups = zip(Rs, gravity).map { R, g -> V3 in
                    let u = Mat3.smul(Mat3.mulv(Mat3.tr(R), Mat3.mulv(phoneToCam, g)), -1); return Mat3.smul(u, 1 / max(Mat3.norm(u), 1e-12))
                }
                var meanUp: V3 = (0, 0, 0); for u in ups { meanUp = Mat3.add(meanUp, u) }; meanUp = Mat3.smul(meanUp, 1 / max(Mat3.norm(meanUp), 1e-12))
                let spread = median(ups.map { acos(max(-1, min(1, Mat3.dot($0, meanUp)))) * 180 / .pi })
                if best == nil || spread < best!.1 { best = (meanUp, spread) }
            } } }
        }
        guard let b = best, b.1 < IMU_MAX_SPREAD else { return nil }
        return b
    }

    static func run(placeDir: String) throws {
        let fm = FileManager.default, files = PlaceFiles(placeDir), sessionDir = files.sessionDir
        let video = try Frames.Video.load(files.videoJSON)
        let frames = video.frames, texScale = Double(TW) / Double(video.width)
        let m = try Colmap.load(files.colmapModel)
        var idxOf = [String: Int](); for (k, f) in frames.enumerated() { idxOf[f.file] = k }
        let images = m.images.values.map { (idxOf[$0.name]!, $0) }.sorted { $0.0 < $1.0 }
        let Rs = images.map { Mat3.quatToRot($0.1.q) }                           // world -> camera
        let Cs = zip(Rs, images).map { (R, im) in Mat3.smul(Mat3.mulv(Mat3.tr(R), Mat3.vec(im.1.t)), -1) }
        // vertical
        let upCam = Mat3.vec(video.up_cam)
        var upGuess: V3 = (0, 0, 0); for R in Rs { upGuess = Mat3.add(upGuess, Mat3.mulv(Mat3.tr(R), upCam)) }
        upGuess = Mat3.smul(upGuess, 1 / Double(Rs.count)); let spread = Mat3.norm(upGuess); upGuess = Mat3.smul(upGuess, 1 / spread)
        let X = m.points.keys.sorted().map { m.points[$0]! }
        let centerMedian: V3 = (median(Cs.map { $0.0 }), median(Cs.map { $0.1 }), median(Cs.map { $0.2 }))
        let (planeNormal, planeInliers) = planeUp(X, upGuess, 0.01 * median(X.map { Mat3.norm(Mat3.sub($0, centerMedian)) }))
        let imu = imuUp(placeDir: placeDir, times: images.map { frames[$0.0].time }, Rs: Rs)
        let up = imu?.0 ?? planeNormal ?? upGuess
        if let (u, sp) = imu {
            print(String(format: "vertical from IMU gravity (spread between images %.2f°); the guessed one would be off by %.1f°", sp, acos(max(-1, min(1, Mat3.dot(u, planeNormal ?? upGuess)))) * 180 / .pi))
        }
        let A = Mat3.alignRot(from: up, to: (0, 1, 0))                               // COLMAP world -> y-up world
        let s = (try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: files.metricScale))) as! [String: Any])["scale"] as! Double
        let C0 = Cs[0]
        print(String(format: "vertical from phone orientation (agreement %.2f); horizontal plane: %d points, correction %.1f°; scale %.4f m/COLMAP unit",
                     spread, planeInliers, acos(max(-1, min(1, Mat3.dot(up, upGuess)))) * 180 / .pi, s))
        // per-frame data of an earlier run is removed: the names (img_<n>) follow this model's images, so a run with another image set
        // (second pass after mirrors, rerun) would otherwise keep links, maps and depth of other frames under the same names
        for d in [files.sessionTexDir, files.sessionFramesDir, files.sessionMasksDir, files.path("session/depth")] where fm.fileExists(atPath: d) { try fm.removeItem(atPath: d) }
        for d in [files.sessionTexDir, files.sessionFramesDir, files.sessionMasksDir] { try fm.createDirectory(atPath: d, withIntermediateDirectories: true) }
        let cam = m.cameras.values.first!, cp = cam.params                       // model without distortion: identity undistortion
        let dist = cam.dist ?? [cp[0], cp[0], cp[1], cp[2], 0, 0, 0, 0]
        let donePath = files.undistortedList                                    // frames already undistorted (by file name)
        if !fm.fileExists(atPath: donePath) { fm.createFile(atPath: donePath, contents: nil) }
        var done = Set((try? String(contentsOfFile: donePath, encoding: .utf8))?.split(separator: "\n").map(String.init) ?? [])
        let doneLog = try FileHandle(forWritingTo: URL(fileURLWithPath: donePath)); defer { try? doneLog.close() }
        try JSONEncoder().encode(World(A: [[A[0], A[1], A[2]], [A[3], A[4], A[5]], [A[6], A[7], A[8]]], s: s, C0: Mat3.array(C0))).write(to: URL(fileURLWithPath: files.sessionWorld))
        var out = [Img](), pts = [String: [[Double]]](), brightness = [FrameGains.Sample]()
        for (imageNo, (k, im)) in images.enumerated() {
            let name = String(format: "img_%05d", imageNo), f = frames[k], R = Rs[imageNo]
            let Rw = Mat3.mulAcc(A, Mat3.tr(R)), Cw = Mat3.smul(Mat3.mulv(A, Mat3.sub(Cs[imageNo], C0)), s)
            out.append(Img(name: "\(name).jpg", src: f.file, c2w: [Rw[0], Rw[1], Rw[2], Cw.0, Rw[3], Rw[4], Rw[5], Cw.1,
                                                                 Rw[6], Rw[7], Rw[8], Cw.2, 0, 0, 0, 1], t: f.time))
            let link = files.sessionFrame(name)
            // self-calibration: frame undistorted in place (video/; list of undistorted ones - a resume doesn't undistort twice), mask too (outside the image 0)
            let framePath = files.frame(f.file)
            var frame = try Image8.read(framePath)
            if !done.contains(f.file) {
                frame = Colmap.undistort(frame, dist, s: 1, rows: (video.valid_rows[0], video.valid_rows[1]), nearest: false).0
                try frame.writeJPEG(framePath + ".tmp.jpg"); _ = try fm.replaceItemAt(URL(fileURLWithPath: framePath), withItemAt: URL(fileURLWithPath: framePath + ".tmp.jpg"))
                done.insert(f.file); doneLog.seekToEndOfFile(); doneLog.write(Data((f.file + "\n").utf8))
            }
            let tex = frame.shrink(video.width / TW)
            try tex.writeJPEG(files.sessionTex(name))
            if (try? fm.destinationOfSymbolicLink(atPath: link)) == nil {
                try fm.createSymbolicLink(atPath: link, withDestinationPath: URL(fileURLWithPath: framePath).standardizedFileURL.path)
            }
            let mask = try Image8.read(files.mask(f.file), channels: 1)
            var (undistMask, ok) = Colmap.undistort(mask, dist, s: Double(mask.w) / Double(video.width), rows: (0, mask.h), nearest: true)
            for i in 0..<(undistMask.w * undistMask.h) where !ok[i] { undistMask.px[i] = 0 }
            try undistMask.write(files.sessionMask(name))
            var imagePts = [[Double]]()
            for q in Colmap.imagePoints(m, im) {
                let u = (q[0] - 1) * texScale, v = (q[1] - 1) * texScale, z = q[2] * s
                if u >= 0 && u < Double(TW) && v >= 0 && v < Double(TH) && z > 0.1 { imagePts.append([u, v, z].map { ($0 * 1e4).rounded() / 1e4 }) }
            }
            if !imagePts.isEmpty { pts["\(name).jpg"] = imagePts }
            // brightness of the image's COLMAP points (5×5 pixels of the tex image, unmasked, neither nearly black nor nearly white)
            for (i, point) in im.pid.enumerated() where point >= 0 && m.points[point] != nil {
                let u = Int(((im.xy[i].0 - 1) * texScale).rounded()), v = Int(((im.xy[i].1 - 1) * texScale).rounded())
                guard u >= 2, v >= 2, u < tex.w - 2, v < tex.h - 2, undistMask.px[v * undistMask.w + u] != 0 else { continue }
                var sum = 0.0
                for dy in -2...2 { for dx in -2...2 {
                    let o = ((v + dy) * tex.w + u + dx) * 3
                    sum += 0.114 * Double(tex.px[o]) + 0.587 * Double(tex.px[o + 1]) + 0.299 * Double(tex.px[o + 2])
                } }
                let luminance = sum / (25 * 255)
                if luminance > 0.06 && luminance < 0.94 { brightness.append(.init(image: imageNo, point: Int(point), value: Float(log(luminance)))) }
            }
            if imageNo % 20 == 0 { Progress.report(Double(imageNo) / Double(images.count)) }
            if imageNo % 500 == 0 { print("\(imageNo)/\(images.count)") }
        }
        let p = m.cameras.values.first!.params
        try JSONEncoder().encode(Index(tex: [TW, TH], K: [p[0] * texScale, p[0] * texScale, (p[1] - 1) * texScale, (p[2] - 1) * texScale], images: out))
            .write(to: URL(fileURLWithPath: files.sessionIndex))
        try JSONSerialization.data(withJSONObject: pts).write(to: URL(fileURLWithPath: files.sessionPoints))
        let globalToneMapping = FrameGains.recordedWithGlobalToneMapping(placeDir: placeDir)
        try JSONEncoder().encode(FrameGains.Saved(globalToneMapping: globalToneMapping, gains: FrameGains.solve(images: out.count, samples: brightness)))
            .write(to: URL(fileURLWithPath: files.sessionGains))
        print("tone mapping of the recording: \(globalToneMapping ? "global" : "local")")
        var path = 0.0
        for i in 1..<out.count { let a = out[i - 1].c2w, b = out[i].c2w; path += Mat3.norm((b[3] - a[3], b[7] - a[7], b[11] - a[11])) }
        print(String(format: "DONE: session %@: %d frames, path %.1f m, median points per image %.0f", sessionDir, out.count, path, median(pts.values.map { Double($0.count) })))
    }
}
