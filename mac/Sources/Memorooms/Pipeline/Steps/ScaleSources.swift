// Step 4, scale sources from the iPhone app recordings of the place (each one, Recordings.swift). Files next to each video (usually
//   <place>/capture): recording.json (frames t in host clock, intrinsics, lidarToCamera), depth.bin (LiDAR), motion.json (IMU 100 Hz);
//   formats in shared/ (MemoroomsShared: RecordingInfo, DepthFile, MotionFile), the same code the iPhone app writes them with.
// Recording time of a frame = t of the recording's first frame + frame time from video.json − Recordings.offset of the recording.
// Order: LiDAR (depth in meters vs. COLMAP point depth), IMU (accelerations
// from the accelerometer vs. the second difference of COLMAP positions), then the existing filming-distance assumption. Each source returns
// a scale [m / COLMAP unit] and a description; nil when data is missing or unreliable.
import Foundation
import MemoroomsShared

extension Scale {
    struct CapFrame { let t: Double; let K: [Double]? }
    struct Capture { let dir: String; var frames: [CapFrame]; var lidarToCam: [Double]?; var rotation: Int?; var width: Int?; var height: Int? }
    typealias V3 = Mat3.V3
    typealias M3 = Mat3.M3

    /// Recording frames from recording.json next to the video.
    static func capture(videoPath src: String) -> Capture? {
        var isDir: ObjCBool = false                                             // photo directory: no iPhone recording
        if FileManager.default.fileExists(atPath: src, isDirectory: &isDir), isDir.boolValue { return nil }
        let dir = (src as NSString).deletingLastPathComponent
        for name in [RecordingInfo.fileName] {
            guard let d = FileManager.default.contents(atPath: "\(dir)/\(name)"), d.count > 0,
                  let rec = try? JSONDecoder().decode(RecordingInfo.self, from: d), let fr = rec.frames, !fr.isEmpty else { continue }
            let frames = fr.compactMap { f -> CapFrame? in
                guard let t = f.t else { return nil }
                var K: [Double]? = nil                                          // only when all four intrinsics are present
                if let fx = f.fx, let fy = f.fy, let cx = f.cx, let cy = f.cy { K = [fx, fy, cx, cy] }
                return CapFrame(t: t, K: K)
            }
            var width = rec.width, height = rec.height                          // a stretched recording: the intrinsics' 16:9 image (Frames.stretched16x9)
            if Frames.stretched16x9(videoPath: src), let w = width, let h = height { width = max(w, h); height = max(w, h) * 9 / 16 }
            return Capture(dir: dir, frames: frames, lidarToCam: rec.lidarToCamera, rotation: rec.rotation, width: width, height: height)
        }
        return nil
    }

    /// COLMAP: images of recording `rec` (Recordings.number) with time in its clock: (time, camera center, rotation world -> camera, name).
    static func colmapTimes(_ files: PlaceFiles, _ cap: Capture, recording rec: Int = 0) throws -> [(t: Double, C: V3, R: M3, name: String)] {
        let video = try Frames.Video.load(files.videoJSON)
        var time = [String: Double](); for f in video.frames { time[f.file] = f.time }
        let m = try Colmap.load(files.colmapModel), t0 = cap.frames[0].t - Recordings.offset(rec)
        return m.images.values.compactMap { im -> (Double, V3, M3, String)? in
            guard let tt = time[im.name], Recordings.number(im.name) == rec else { return nil }   // only this recording's frames (its clock, its sensors)
            let R = Mat3.quatToRot(im.q)
            return (t0 + tt, Mat3.smul(Mat3.mulv(Mat3.tr(R), Mat3.vec(im.t)), -1), R, im.name)
        }.sorted { $0.0 < $1.0 }
    }

    /// Nearest recording frame in time (up to 25 ms).
    static func nearest(_ fr: [CapFrame], _ t: Double) -> CapFrame? {
        var lo = 0, hi = fr.count - 1
        while lo < hi { let m = (lo + hi) / 2; if fr[m].t < t { lo = m + 1 } else { hi = m } }
        let closest = [lo - 1, lo].filter { $0 >= 0 && $0 < fr.count }.min { abs(fr[$0].t - t) < abs(fr[$1].t - t) }
        guard let i = closest, abs(fr[i].t - t) < 0.025 else { return nil }
        return fr[i]
    }

    // MARK: LiDAR

    struct DepthFrame { let t: Double; let w: Int; let h: Int; let K: [Float]; let off: Int }

    /// Frames of depth.bin (DepthFile): file header, then per frame a 60-byte header (t: Double, w, h: Int32, 11 Floats: intrinsics 3×3
    /// column-major + reference width and height) followed by w × h Float16 depths.
    static func depthIndex(_ data: Data) -> [DepthFrame] {
        guard DepthFile.hasMagic(data) else { return [] }
        let header = DepthFile.frameHeaderSize
        var o = DepthFile.fileHeaderSize, out = [DepthFrame]()
        data.withUnsafeBytes { b in
            while o + header <= data.count {
                let f = DepthFile.readFrameHeader(b, at: o), w = f.width, h = f.height
                guard w > 0, h > 0, o + DepthFile.frameSize(width: w, height: h) <= data.count else { break }
                out.append(DepthFrame(t: f.t, w: w, h: h, K: f.intrinsics, off: o + header)); o += DepthFile.frameSize(width: w, height: h)
            }
        }
        return out
    }

    /// Scale from LiDAR: image COLMAP point (pixel, depth) -> recording camera ray (frame intrinsics) -> LiDAR frame (rotation
    /// from lidarToCamera; 1-2 cm translation ignored) -> depth map pixel; median over images of the medians of d_LiDAR / z_COLMAP.
    static func fromLiDAR(_ files: PlaceFiles, _ ims: [(t: Double, C: V3, R: M3, name: String)], _ cap: Capture) -> (Double, String)? {
        guard let data = FileManager.default.contents(atPath: "\(cap.dir)/\(DepthFile.fileName)") else { return nil }
        let depthFrames = depthIndex(data)
        guard depthFrames.count >= 10 else { return nil }
        if let r = cap.rotation, r != 0 && r != 90 { return nil }                       // Frames frames rotated relative to the sensor (rare)
        guard let video = try? Frames.Video.load(files.videoJSON),
              let pts = try? JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: files.colmapPoints))),
              let recW = cap.width.map(Double.init), let recH = cap.height.map(Double.init) else { return nil }
        // rotation LiDAR -> camera (columns of a 4×3 matrix; simd: columns of 4 numbers with padding)
        var camFromLidar: M3 = Mat3.I3
        if let e = cap.lidarToCam, e.count == 16 || e.count == 12 {
            let stride = e.count == 16 ? 4 : 3
            for r in 0..<3 { for c in 0..<3 { camFromLidar[3 * r + c] = e[c * stride + r] } }
        }
        let lidarFromCam = Mat3.tr(camFromLidar), r0 = Double(video.valid_rows[0]), r1 = Double(video.valid_rows[1]), W = Double(video.width)
        // frames without intrinsics (iOS didn't provide them): COLMAP calibration (f, cx, cy in frame pixels) converted to recording pixels
        var colmapK: [Double]? = nil
        if let c = (try? Colmap.load(files.colmapModel))?.cameras.values.first {
            let f = c.params[0], cx = c.params[1], cy = c.params[2]
            colmapK = [f * recW / W, f * recH / (r1 - r0), cx * recW / W, (cy - r0) * recH / (r1 - r0)]
        }
        var perImage = [Double](), fromColmap = 0
        for im in ims {
            guard let p = pts[im.name], p.count >= 30, let f = nearest(cap.frames, im.t), let K = f.K ?? colmapK else { continue }
            if f.K == nil { fromColmap += 1 }
            guard let depthFrame = depthFrames.min(by: { abs($0.t - im.t) < abs($1.t - im.t) }), abs(depthFrame.t - im.t) < 0.04 else { continue }
            let sx = Double(depthFrame.w) / Double(depthFrame.K[9]), sy = Double(depthFrame.h) / Double(depthFrame.K[10])
            let fxl = Double(depthFrame.K[0]) * sx, fyl = Double(depthFrame.K[4]) * sy, cxl = Double(depthFrame.K[6]) * sx, cyl = Double(depthFrame.K[7]) * sy
            var ratios = [Double]()
            data.withUnsafeBytes { b in
                for q in p {
                    let x = q[0] * recW / W, y = (q[1] - r0) * recH / (r1 - r0)
                    let Xc = ((x - K[2]) / K[0] * q[2], (y - K[3]) / K[1] * q[2], q[2]), Xl = Mat3.mulv(lidarFromCam, Xc)
                    guard Xl.2 > 0 else { continue }
                    let u = Int(fxl * Xl.0 / Xl.2 + cxl), v = Int(fyl * Xl.1 / Xl.2 + cyl)
                    guard u >= 0, v >= 0, u < depthFrame.w, v < depthFrame.h else { continue }
                    let d = Double(Float(b.loadUnaligned(fromByteOffset: depthFrame.off + 2 * (v * depthFrame.w + u), as: Float16.self)))
                    if d > 0.1 && d < 6 { ratios.append(d / Xl.2) }
                }
            }
            if ratios.count >= 20 { perImage.append(median(ratios)) }
        }
        guard perImage.count >= 10 else { return nil }
        let s = perImage.sorted(), med = median(perImage)
        return (med, String(format: "LiDAR: %d images (%d depth frames), ratio p10/p50/p90 %.4f/%.4f/%.4f", perImage.count, depthFrames.count,
                            s[s.count / 10], med, s[s.count * 9 / 10])
                + (fromColmap > 0 ? ", COLMAP calibration" : "") + (cap.lidarToCam == nil ? ", no LiDAR -> camera rotation" : ""))
    }

    /// LiDAR depth as frame points for the depth step (iPhone Pro recordings): for every session frame of this recording, the nearest
    /// depth frame (< 40 ms); each LIDAR_STEP-th depth pixel in LIDAR_RANGE m that is not on a depth edge (a 4-neighbor differs by more
    /// than LIDAR_EDGE relative - mixed pixels) -> camera (lidarToCamera rotation; its translation only when it was measured for this
    /// recording's camera - the phone gives it for the 1× camera) -> session tex pixel (u, v) with depth in world units: LiDAR meters ×
    /// the world's units per meter (median over the frames of COLMAP point depth / LiDAR depth at the same pixel, so the world's own scale
    /// is kept). every: only each every-th frame of the recording gets points (an evaluation leaves the others out). nil without LiDAR.
    static let LIDAR_STEP = 2, LIDAR_RANGE = 0.2...4.0, LIDAR_EDGE: Float = 0.05
    static func lidarPoints(placeDir: String, every: Int = 1) -> (points: [String: [[Double]]], note: String)? {
        let files = PlaceFiles(placeDir)
        guard let index = try? JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex))),
              let colmapPts = try? JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionPoints))) else { return nil }
        // every recording of the place (Recordings.swift) with its own depth.bin, clock and LiDAR mounting; one world scale for all
        var raw = [String: [(Int, Int, Float)]](), ratios = [Double](), notes = [String]()
        for (rec, cap) in Recordings.captures(placeDir).enumerated() {
            guard let cap, let r = lidarFrames(cap, index: index, recording: rec, colmapPts: colmapPts, every: every) else { continue }
            raw.merge(r.raw) { a, _ in a }; ratios += r.ratios; notes.append(r.note)
        }
        guard ratios.count >= 100, !raw.isEmpty else { return nil }
        let unitsPerMeter = median(ratios), spread = median(ratios.map { abs(log($0 / unitsPerMeter)) })
        var points = [String: [[Double]]]()
        for (name, list) in raw { points[name] = list.map { [Double($0.0), Double($0.1), Double($0.2) * unitsPerMeter] } }
        return (points, String(format: "LiDAR points: %d frames, median %d per frame; world units per LiDAR meter %.4f (agreement with COLMAP points: median %.1f %%); ",
                                 points.count, Int(median(points.values.map { Double($0.count) })), unitsPerMeter, spread * 100) + notes.joined(separator: ", "))
    }
    /// LiDAR points (texture pixel, LiDAR meters) of one recording's session frames and its ratios COLMAP depth / LiDAR depth.
    static func lidarFrames(_ cap: Capture, index: Session.Index, recording rec: Int, colmapPts: [String: [[Double]]], every: Int)
        -> (raw: [String: [(Int, Int, Float)]], ratios: [Double], note: String)? {
        guard let data = FileManager.default.contents(atPath: "\(cap.dir)/\(DepthFile.fileName)") else { return nil }
        let depthFrames = depthIndex(data)
        guard depthFrames.count >= 10, cap.rotation.map({ $0 == 0 || $0 == 90 }) ?? true, let first = cap.frames.first?.t else { return nil }
        var camFromLidar: M3 = Mat3.I3, offset: V3 = (0, 0, 0)
        if let e = cap.lidarToCam, e.count == 16 || e.count == 12 {
            let stride = e.count == 16 ? 4 : 3
            for r in 0..<3 { for c in 0..<3 { camFromLidar[3 * r + c] = e[c * stride + r] } }
            let rec = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(cap.dir)/\(RecordingInfo.fileName)")))) as? [String: Any]
            if stride == 4, let from = rec?["lidarToCameraFrom"] as? String, from == rec?["camera"] as? String {   // millimeters
                offset = (Double(e[12]) / 1000, Double(e[13]) / 1000, Double(e[14]) / 1000)
            }
        }
        let TW = index.tex[0], TH = index.tex[1], K = index.K
        var raw = [String: [(Int, Int, Float)]](), ratios = [Double]()
        let mine = index.images.filter { Recordings.number($0.src) == rec }
        for (k, im) in mine.enumerated() where k % every == 0 {
            let t = first + im.t - Recordings.offset(rec)
            guard let df = depthFrames.min(by: { abs($0.t - t) < abs($1.t - t) }), abs(df.t - t) < 0.04 else { continue }
            let sx = Double(df.w) / Double(df.K[9]), sy = Double(df.h) / Double(df.K[10])
            let fxl = Double(df.K[0]) * sx, fyl = Double(df.K[4]) * sy, cxl = Double(df.K[6]) * sx, cyl = Double(df.K[7]) * sy
            var depth = [Float](repeating: 0, count: df.w * df.h)
            data.withUnsafeBytes { b in for i in 0..<depth.count { depth[i] = Float(b.loadUnaligned(fromByteOffset: df.off + 2 * i, as: Float16.self)) } }
            var grid = [Float](repeating: 0, count: TW * TH), out = [(Int, Int, Float)]()
            for v in stride(from: 1, to: df.h - 1, by: 1) { for u in stride(from: 1, to: df.w - 1, by: 1) {
                let d = depth[v * df.w + u]
                guard d.isFinite, LIDAR_RANGE.contains(Double(d)) else { continue }
                let nb = [depth[v * df.w + u - 1], depth[v * df.w + u + 1], depth[(v - 1) * df.w + u], depth[(v + 1) * df.w + u]]
                if nb.contains(where: { !$0.isFinite || abs($0 - d) > LIDAR_EDGE * d }) { continue }
                let Xl: V3 = ((Double(u) + 0.5 - cxl) / fxl * Double(d), (Double(v) + 0.5 - cyl) / fyl * Double(d), Double(d))
                let Xc = Mat3.add(Mat3.mulv(camFromLidar, Xl), offset)
                guard Xc.2 > 0.1 else { continue }
                let pu = Int(K[0] * Xc.0 / Xc.2 + K[2] + 0.5), pv = Int(K[1] * Xc.1 / Xc.2 + K[3] + 0.5)
                guard pu >= 0, pv >= 0, pu < TW, pv < TH else { continue }
                let z = Float(Xc.2), g = pv * TW + pu
                if grid[g] == 0 || z < grid[g] { grid[g] = z }
                if u % LIDAR_STEP == 0 && v % LIDAR_STEP == 0 { out.append((pu, pv, z)) }
            } }
            for p in colmapPts[im.name] ?? [] {                                  // world units per LiDAR meter at the COLMAP points
                let u = Int(p[0] + 0.5), v = Int(p[1] + 0.5)
                guard u >= 0, v >= 0, u < TW, v < TH, grid[v * TW + u] > 0 else { continue }
                ratios.append(p[2] / Double(grid[v * TW + u]))
            }
            raw[im.name] = out
        }
        guard !raw.isEmpty else { return nil }
        return (raw, ratios, "recording \(rec + 1): \(raw.count) frames" + (offset.2 == 0 && offset.0 == 0 ? ", rotation only" : ", with the measured offset"))
    }

    // MARK: IMU

    /// Scale from IMU. Rotation phone -> camera R_cd from the gyroscope (angular velocities of COLMAP cameras between neighboring images vs. the mean
    /// gyroscope reading, Kabsch, both signs). Then image triples (i, j, k) ~T apart: second difference of COLMAP positions
    /// x = (C_k - C_j)/Δ₂ - (C_j - C_i)/Δ₁ [units/s] = (1/s)·∫ w(τ) a_world(τ) dτ, w = (τ - t_i)/Δ₁ on the left, (t_k - τ)/Δ₂ on the right,
    /// a_world = R(τ)ᵀ R_cd (b - a_phone) · g (CoreMotion userAcceleration has the opposite sign to acceleration;
    /// using a_phone directly yields a negative scale, which is rejected). Unknowns: s and the constant accelerometer bias b (phone frame): least squares,
    /// 2 passes with outlier rejection. Result only with R² >= 0.5 and >= 30 triples.
    static func fromIMU(_ ims: [(t: Double, C: V3, R: M3, name: String)], _ cap: Capture) -> (Double, String)? {
        guard let d = FileManager.default.contents(atPath: "\(cap.dir)/\(MotionFile.fileName)"),
              let json = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let samples = json[MotionFile.samplesKey] as? [[Double]], samples.count > 500 else { return nil }
        let ts = samples.map { $0[MotionFile.time] }, G = 9.80665
        let rate = MotionFile.rotationRate, accel = MotionFile.acceleration
        func range(_ a: Double, _ b: Double) -> Range<Int> {
            func lowerBound(_ x: Double) -> Int { var lo = 0, hi = ts.count; while lo < hi { let m = (lo + hi) / 2; if ts[m] < x { lo = m + 1 } else { hi = m } }; return lo }
            return lowerBound(a)..<lowerBound(b)
        }
        // 1. R_cd from the gyroscope
        var best: (M3, Double)? = nil
        for sign in [1.0, -1.0] {
            var H = [Double](repeating: 0, count: 9), pairs = [(V3, V3)]()
            for n in 0..<(ims.count - 1) {
                let a = ims[n], b = ims[n + 1], dt = b.t - a.t
                guard dt > 0.05 && dt < 0.5 else { continue }
                let Q = Mat3.mulAcc(b.R, Mat3.tr(a.R)), c = max(-1, min(1, (Q[0] + Q[4] + Q[8] - 1) / 2)), ang = acos(c)
                guard ang > 0.02 && ang < 1.0 else { continue }
                // relative rotation -> angular velocity in the camera frame (axis-angle / dt)
                let axis = Mat3.smul((Q[7] - Q[5], Q[2] - Q[6], Q[3] - Q[1]), 1 / (2 * sin(ang)))
                let omegaCam = Mat3.smul(axis, -sign * ang / dt)
                let sampleRange = range(a.t, b.t); guard sampleRange.count >= 3 else { continue }
                var omegaPhone: V3 = (0, 0, 0)                                  // mean gyroscope reading over the interval
                for k in sampleRange { omegaPhone = Mat3.add(omegaPhone, (samples[k][rate], samples[k][rate + 1], samples[k][rate + 2])) }
                omegaPhone = Mat3.smul(omegaPhone, 1 / Double(sampleRange.count))
                pairs.append((omegaCam, omegaPhone))
                for r in 0..<3 { for q in 0..<3 { H[3 * r + q] += Mat3.comp(omegaCam, r) * Mat3.comp(omegaPhone, q) } }
            }
            guard pairs.count >= 20 else { continue }
            // Kabsch: rotation best mapping phone angular velocities onto camera ones
            let (U, _, V) = Mat3.svd3(H), Vt = Mat3.tr(V)
            var fixSign: Mat3.M3 = Mat3.I3; if Mat3.det(Mat3.mul(U, Vt)) < 0 { fixSign[8] = -1 }
            let R = Mat3.mul(Mat3.mul(U, fixSign), Vt)
            let res = median(pairs.map { Mat3.norm(Mat3.sub($0.0, Mat3.mulv(R, $0.1))) / max(Mat3.norm($0.0), 1e-6) })
            if best == nil || res < best!.1 { best = (R, res) }
        }
        guard let (camFromPhone, gyroError) = best, gyroError < 0.3 else { return nil }
        // 2. triples
        var rows = [([Double], Double)]()                                     // (coefficients [x, M row], y) per component
        var nTrip = 0
        for j in 0..<ims.count {
            let tj = ims[j].t
            for T in [0.6, 0.9] {
                guard let i = ims.indices.min(by: { abs(ims[$0].t - (tj - T)) < abs(ims[$1].t - (tj - T)) }),
                      let k = ims.indices.min(by: { abs(ims[$0].t - (tj + T)) < abs(ims[$1].t - (tj + T)) }) else { continue }
                let d1 = tj - ims[i].t, d2 = ims[k].t - tj
                guard abs(d1 - T) < 0.15, abs(d2 - T) < 0.15, d1 > 0.3, d2 > 0.3 else { continue }
                let x = Mat3.sub(Mat3.smul(Mat3.sub(ims[k].C, ims[j].C), 1 / d2), Mat3.smul(Mat3.sub(ims[j].C, ims[i].C), 1 / d1))
                var y: V3 = (0, 0, 0), M: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0]
                let sampleRange = range(ims[i].t, ims[k].t); guard sampleRange.count > 20 else { continue }
                var nearestImage = i
                for q in sampleRange {
                    let t = ts[q], dt = q + 1 < ts.count ? min(ts[q + 1] - t, 0.05) : 0.01
                    while nearestImage + 1 <= k && abs(ims[nearestImage + 1].t - t) < abs(ims[nearestImage].t - t) { nearestImage += 1 }
                    let w = t < tj ? (t - ims[i].t) / d1 : (ims[k].t - t) / d2
                    let worldFromPhone = Mat3.mulAcc(Mat3.tr(ims[nearestImage].R), camFromPhone)                      // phone -> COLMAP world
                    y = Mat3.add(y, Mat3.smul(Mat3.mulv(worldFromPhone, (samples[q][accel], samples[q][accel + 1], samples[q][accel + 2])), -G * w * dt))
                    for r in 0..<9 { M[r] += worldFromPhone[r] * G * w * dt }
                }
                nTrip += 1
                for r in 0..<3 { rows.append(([Mat3.comp(x, r), -M[3 * r], -M[3 * r + 1], -M[3 * r + 2]], Mat3.comp(y, r))) }   // s·x - M·b = y
            }
        }
        guard nTrip >= 30 else { return nil }
        func solve(_ rs: [([Double], Double)]) -> [Double]? {
            var A = [[Double]](repeating: [Double](repeating: 0, count: 5), count: 4)
            for (a, y) in rs { for r in 0..<4 { for c in 0..<4 { A[r][c] += a[r] * a[c] }; A[r][4] += a[r] * y } }
            for c in 0..<4 {
                guard let p = (c..<4).max(by: { abs(A[$0][c]) < abs(A[$1][c]) }), abs(A[p][c]) > 1e-12 else { return nil }
                A.swapAt(c, p)
                for r in 0..<4 where r != c { let f = A[r][c] / A[c][c]; for q in c..<5 { A[r][q] -= f * A[c][q] } }
            }
            return (0..<4).map { A[$0][4] / A[$0][$0] }
        }
        guard var sol = solve(rows) else { return nil }
        for _ in 0..<2 {                                                       // outlier rejection (3 × median |residual|)
            let res = rows.map { abs(zip($0.0, sol).map(*).reduce(0, +) - $0.1) }, lim = 3 * median(res)
            guard let s2 = solve(zip(rows, res).filter { $0.1 <= lim }.map { $0.0 }) else { break }
            sol = s2
        }
        let res = rows.map { zip($0.0, sol).map(*).reduce(0, +) - $0.1 }, yy = rows.map { $0.1 * $0.1 }.reduce(0, +)
        let r2 = 1 - res.map { $0 * $0 }.reduce(0, +) / max(yy, 1e-12)
        let s = sol[0]
        let note = String(format: "IMU: %d triples, R² %.2f, gyroscope/COLMAP error %.2f, constant accelerometer bias %.3f %.3f %.3f g",
                          nTrip, r2, gyroError, sol[1], sol[2], sol[3])
        guard s > 0 else { print(String(format: "imu scale: negative (%.4f), skipped; ", s) + note); return nil }
        return r2 >= 0.5 ? (s, note) : (-s, note)                              // negative: unreliable (for the log only)
    }

    /// All sources from the recordings (each with its own sensors; Recordings.swift); returns the chosen scale (the first reliable
    /// source in the order LiDAR, IMU; with several recordings the median of their reliable values) or nil.
    static func fromRecording(_ placeDir: String) -> (Double, String, [String: Any])? {
        let files = PlaceFiles(placeDir)
        let recs = Recordings.captures(placeDir).enumerated().compactMap { rec, cap -> (Capture, [(t: Double, C: V3, R: M3, name: String)])? in
            guard let cap, let ims = try? colmapTimes(files, cap, recording: rec), ims.count >= 20 else { return nil }
            return (cap, ims)
        }
        guard !recs.isEmpty else { return nil }
        var all = [String: Any](), pick: (Double, String)? = nil
        for (name, f) in [("lidar", { fromLiDAR(files, $0.1, $0.0) }), ("imu", { fromIMU($0.1, $0.0) })] as [(String, ((Capture, [(t: Double, C: V3, R: M3, name: String)])) -> (Double, String)?)] {
            let found = recs.compactMap { f($0) }
            guard !found.isEmpty else { continue }
            let good = found.filter { $0.0 > 0 }.map { $0.0 }, s = good.isEmpty ? found[0].0 : median(good)
            let note = found.map { $0.1 }.joined(separator: " | ") + (found.count > 1 ? String(format: " (%d of %d recordings reliable)", good.count, found.count) : "")
            print("scale \(name): " + (s > 0 ? String(format: "%.4f m/unit", s) : String(format: "%.4f m/unit (unreliable, skipped)", -s)) + "; " + note)
            all[name] = ["scale": abs(s), "ok": s > 0, "note": note]
            if pick == nil && s > 0 { pick = (s, name) }
        }
        return pick.map { ($0.0, $0.1, all) }
    }
}
