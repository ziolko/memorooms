// Recordings of a place: the pipeline's input is a list of one or more recordings of the same place (place.json "video", the first,
// and "extra", the rest), always processed the same way: as one longer recording - one reconstruction, one depth, one splat. A place
// of one recording is the list of one. (Building a new recording into an earlier splat's world and training on from it was tried: the
// colors of the recordings had to be forced together and the new seed gaussians doubled surfaces - each recording alone looked better.)
// - Frame names and clock: recording i's frames are <LETTERS[i]>_<n>.jpg (f_, b_, c_, …), their time OFFSET·i + the time in its video;
//   each recording's sensors (motion, LiDAR, recording.json) are read on that clock (motion, captures, offset).
// - Frames step (decode): every recording is checked against the first (sameCamera: the same camera, settings and frame format), decoded
//   (Frames.run) and its frames brought to the first recording's lens - tracking has one lens; pixels without a source are added to
//   the recording's bands (bands/<letter>.png). video.json: the first recording's lens and format, all frames.
// - Masks step: keyframes picked within each recording, masks with each recording's bands.
// - Camera tracking (Colmap): every recording must have ended up in the model (check).
import Foundation
import MemoroomsShared

enum Recordings {
    static let OFFSET = 100_000.0
    /// Frame name prefix letters of the recordings, in order: at most LETTERS.count recordings.
    static let LETTERS = Array("fbcdeghijklmnopqrstuvwxyz")
    /// Each recording must have at least MIN_FRAC of its keyframes in the model and at least MIN_FRAMES keyframes.
    static let MIN_FRAC = 0.5, MIN_FRAMES = 8

    static func prefix(_ i: Int) -> String { "\(LETTERS[i])_" }
    /// Which recording a frame belongs to (index in the place's list).
    static func number(_ file: String) -> Int {
        let c = Array(file.prefix(2)); return c.count == 2 && c[1] == "_" ? LETTERS.firstIndex(of: c[0]) ?? 0 : 0
    }
    /// Offset of recording i on the frames' clock: frame time = offset + time in its own video.
    static func offset(_ i: Int) -> Double { OFFSET * Double(i) }
    /// recording.json of every recording of the place, in order (nil: not an iPhone app recording).
    static func captures(_ placeDir: String) -> [Scale.Capture?] { of(placeDir).map { Scale.capture(videoPath: $0) } }
    /// Band mask (640×480, 0 = no image) of recording i's frames.
    static func bandsPNG(_ files: PlaceFiles, _ i: Int) -> String { files.path("bands/\(LETTERS[i]).png") }
    /// The first recording of a place (place.json "video", otherwise "source" in video.json), nil when unknown.
    static func video(ofPlace placeDir: String) -> String? {
        (PlaceInfo.load(placeDir)?.video ?? (try? Frames.Video.load(PlaceFiles(placeDir).videoJSON))?.source).map { Paths.relocate($0, placeDir: placeDir) }
    }
    /// The recordings after the first (place.json "extra").
    static func added(_ placeDir: String) -> [String] { PlaceInfo.load(placeDir)?.extra ?? [] }
    /// All recordings of a place, in order.
    static func of(_ placeDir: String) -> [String] { (video(ofPlace: placeDir).map { [$0] } ?? []) + added(placeDir) }
    /// All recordings of a place are still on this Mac and one more fits: another recording can be added to it.
    static func canExtend(_ placeDir: String) -> Bool {
        let all = of(placeDir)
        return !all.isEmpty && all.count < LETTERS.count && all.allSatisfy { FileManager.default.fileExists(atPath: $0) }
    }
    /// The place's recordings saved in place.json (the first one "video", the others "extra") when they differ from the saved ones.
    static func save(_ recordings: [String], placeDir: String) throws {
        guard let first = recordings.first, of(placeDir) != recordings else { return }
        let rest = recordings.count > 1 ? Array(recordings.dropFirst()) : nil, path = PlaceFiles(placeDir).placeJSON
        let info: PlaceInfo
        if let old = PlaceInfo.load(placeDir) {
            info = PlaceInfo(title: old.title, video: first, created: old.created, sample: old.sample, allFrames: old.allFrames, extra: rest, package: old.package)
        } else {
            info = PlaceInfo(title: (placeDir as NSString).lastPathComponent, video: first, created: Date(), extra: rest)
        }
        try JSONEncoder().encode(info).write(to: URL(fileURLWithPath: path))
    }

    /// Phone motion (motion.json) of all recordings on the frames' clock - sample time − the recording's first frame time + offset(i) -
    /// one time-sorted list; nil when no recording has enough of it. Gravity of every frame in the one world; the gyroscope only between
    /// frames close in time (Mapper.GYRO_MAX_S), so never across recordings.
    static func motion(_ placeDir: String) -> [[Double]]? {
        var all = [[Double]]()
        for (i, v) in of(placeDir).enumerated() {
            guard let cap = Scale.capture(videoPath: v), let t0 = cap.frames.first?.t,
                  let d = FileManager.default.contents(atPath: "\(cap.dir)/\(MotionFile.fileName)"),
                  let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let samples = j[MotionFile.samplesKey] as? [[Double]], samples.count > 100 else { continue }
            let shift = offset(i) - t0
            all += samples.map { var s = $0; s[MotionFile.time] += shift; return s }
        }
        return all.count > 100 ? all.sorted { $0[MotionFile.time] < $1[MotionFile.time] } : nil
    }

    // MARK: frames step

    /// Frames of all recordings in the place (see the top of the file).
    static func decode(_ recordings: [String], placeDir: String) async throws {
        guard let first = recordings.first else { throw Fail("no recording") }
        guard recordings.count <= LETTERS.count else { throw Fail("at most \(LETTERS.count) recordings can be joined, not \(recordings.count)") }
        let fm = FileManager.default, files = PlaceFiles(placeDir)
        for src in recordings {
            guard fm.fileExists(atPath: src) else { throw Fail("the recording \(src) is missing") }
            try sameCamera(first, src)
        }
        try save(recordings, placeDir: placeDir)
        for dir in [files.path("recordings"), files.path("bands")] where fm.fileExists(atPath: dir) { try fm.removeItem(atPath: dir) }
        try fm.createDirectory(atPath: files.path("bands"), withIntermediateDirectories: true)
        try Frames.clearVideoDir(files)
        var reference: Frames.Video? = nil, frames = [Frames.FrameRec]()
        for (i, src) in recordings.enumerated() {
            if recordings.count > 1 { print("recording \(i + 1) of \(recordings.count): \(src)") }
            let dir = files.path("recordings/\(LETTERS[i])")
            try fm.createDirectory(atPath: dir, withIntermediateDirectories: true)
            try await Frames.run(src: src, placeDir: dir)
            let decoded = try Frames.Video.load(PlaceFiles(dir).videoJSON)
            if reference == nil {                                               // the first recording sets the frame format and the lens
                reference = decoded
                for (from, to) in [(PlaceFiles(dir).validPNG, files.validPNG), (PlaceFiles(dir).viewJSON, files.viewJSON)] where fm.fileExists(atPath: from) {
                    if fm.fileExists(atPath: to) { try fm.removeItem(atPath: to) }
                    try fm.copyItem(atPath: from, toPath: to)
                }
            }
            frames += try await adopt(decoded, from: dir, number: i, placeDir: placeDir, reference: reference!)
            try fm.removeItem(atPath: dir)
        }
        try? fm.removeItem(atPath: files.path("recordings"))
        let r = reference!
        try JSONEncoder().encode(Frames.Video(source: r.source, fps: r.fps, width: r.width, height: r.height, valid_rows: r.valid_rows, up_cam: r.up_cam,
                                              f: r.f, cx: r.cx, cy: r.cy, frames: frames)).write(to: URL(fileURLWithPath: files.videoJSON))
        print("DONE: \(recordings.count) recording\(recordings.count == 1 ? "" : "s"), \(frames.count) frames")
    }

    /// The lens a recording's frames start from, when the iPhone recorded it (video.json's start lens is then the recorded one).
    static func recordedLens(_ v: Frames.Video) -> (f: Double, cx: Double, cy: Double)? {
        let rows = v.valid_rows
        guard let r = Frames.recordedIntrinsics(videoPath: v.source, lw: v.width, lh: rows[1] - rows[0], W: v.width, H: v.height, top: rows[0], turned: false),
              abs(r.f - v.f) < 1 else { return nil }
        return (v.f, v.cx, v.cy)
    }

    /// Recording `number`'s decoded frames (in `dir`) moved into the place as <letter>_<n>.jpg on the frames' clock, brought to the
    /// reference lens: a pinhole zoom about the principal points (distortion is near zero on iPhones; e.g. a 16:9 picture,
    /// Frames.stretched16x9, has a slightly other focal length than a 4:3 one), only when both lenses were recorded. Its bands - the
    /// reference's plus pixels with no source - in bandsPNG. Returns the frames.
    static func adopt(_ decoded: Frames.Video, from dir: String, number: Int, placeDir: String, reference video: Frames.Video) async throws -> [Frames.FrameRec] {
        let fm = FileManager.default, files = PlaceFiles(placeDir), src = decoded.source, prefix = prefix(number), offset = offset(number)
        guard decoded.width == video.width, decoded.height == video.height, decoded.up_cam == video.up_cam else {
            throw Fail("the recording \(src) has another frame format (\(decoded.width)×\(decoded.height)) than the first one (\(video.width)×\(video.height))")
        }
        if recorded(videoPath: src) == nil, max(decoded.f, video.f) / min(decoded.f, video.f) > 1.25 {     // not iPhone app recordings (sameCamera)
            throw Fail(String(format: "the recordings were made differently (focal lengths %.0f and %.0f px) - record all of them with the same camera and lens", decoded.f, video.f))
        }
        let from = recordedLens(decoded), to = recordedLens(video)
        var zoom = 1.0, resample = false
        if let from, let to {
            zoom = to.f / from.f
            resample = abs(zoom - 1) > 0.003 || abs(to.cx - from.cx) > 1 || abs(to.cy - from.cy) > 1
            if resample { print(String(format: "%@ frames brought to the first recording's lens: focal length %.0f -> %.0f px, principal point (%.0f, %.0f) -> (%.0f, %.0f)", prefix, from.f, to.f, from.cx, from.cy, to.cx, to.cy)) }
        }
        func source(_ x: Double, _ y: Double) -> (Double, Double) {           // frame pixel of the reference lens -> pixel of this recording's frame
            guard resample, let from, let to else { return (x, y) }
            return ((x - to.cx) / zoom + from.cx, (y - to.cy) / zoom + from.cy)
        }
        var bands = Image8(w: 640, h: 480, c: 1)                               // 255 = image
        let refBands = try Masks.bands(files)
        for y in 0..<480 { for x in 0..<640 {
            let (sx, sy) = source((Double(x) + 0.5) * Double(video.width) / 640, (Double(y) + 0.5) * Double(video.height) / 480)
            let none = sx < 0 || sx >= Double(video.width) || sy < Double(decoded.valid_rows[0]) || sy >= Double(decoded.valid_rows[1])
            bands.px[y * 640 + x] = none || refBands[y * 640 + x] ? 0 : 255
        } }
        try bands.write(bandsPNG(files, number))
        let from8 = PlaceFiles(dir), frames = decoded.frames
        // frames in parallel on a user-initiated queue (from the async context the work would run at a low priority, ~5× slower)
        try await withCheckedThrowingContinuation { (done: CheckedContinuation<Void, Error>) in
            DispatchQueue.global(qos: .userInitiated).async {
                let lock = NSLock(); var failure: Error? = nil
                DispatchQueue.concurrentPerform(iterations: frames.count) { i in
                    autoreleasepool {
                        let name = prefix + frames[i].file.dropFirst(2)          // f_00123.jpg -> <letter>_00123.jpg
                        do {
                            if !resample { try fm.moveItem(atPath: from8.frame(frames[i].file), toPath: files.frame(name)); return }
                            let im8 = try Image8.read(from8.frame(frames[i].file)); var out = Image8(w: im8.w, h: im8.h, c: 3)
                            for y in 0..<im8.h { for x in 0..<im8.w {
                                let (sx, sy) = source(Double(x) + 0.5, Double(y) + 0.5); let u = sx - 0.5, v = sy - 0.5
                                guard u >= 0, v >= 0, u < Double(im8.w - 1), v < Double(im8.h - 1) else { continue }
                                let x0 = Int(u), y0 = Int(v), ax = u - Double(x0), ay = v - Double(y0)
                                for c in 0..<3 {
                                    let p00 = Double(im8.px[(y0 * im8.w + x0) * 3 + c]), p01 = Double(im8.px[(y0 * im8.w + x0 + 1) * 3 + c])
                                    let p10 = Double(im8.px[((y0 + 1) * im8.w + x0) * 3 + c]), p11 = Double(im8.px[((y0 + 1) * im8.w + x0 + 1) * 3 + c])
                                    out.px[(y * im8.w + x) * 3 + c] = UInt8(max(0, min(255, ((p00 * (1 - ax) + p01 * ax) * (1 - ay) + (p10 * (1 - ax) + p11 * ax) * ay).rounded())))
                                }
                            } }
                            try out.writeJPEG(files.frame(name))
                        } catch { lock.withLock { failure = error } }
                    }
                }
                if let failure { done.resume(throwing: failure) } else { done.resume() }
            }
        }
        return frames.map { Frames.FrameRec(file: prefix + $0.file.dropFirst(2), time: offset + $0.time, sharp: $0.sharp) }
    }

    /// The recordings must have been made the same way, otherwise joining them fails at once: all from the iPhone app or none;
    /// the same camera ("wide", "ultrawide", …), all with LiDAR depth or all without, the same picture size and tone mapping, recorded focal
    /// lengths (median fx relative to the image width) within MAX_FOCAL_RATIO - the remaining difference (e.g. a 16:9 picture's slightly
    /// other focal length, Frames.stretched16x9) is taken out by resampling (adopt). Without recording.json: the focal lengths
    /// of the decoded videos within 1.25.
    static let MAX_FOCAL_RATIO = 1.05

    struct Recorded { let camera: String?; let lidar: Bool; let size: String; let fx: Double?; let tone: String? }
    /// recording.json next to a video (Memorooms iPhone app), nil for other videos and photo folders.
    static func recorded(videoPath: String) -> Recorded? {
        let dir = (videoPath as NSString).deletingLastPathComponent
        guard let d = FileManager.default.contents(atPath: "\(dir)/\(RecordingInfo.fileName)"),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
        let w = j["width"] as? Double ?? 0, h = j["height"] as? Double ?? 0, width = max(w, h)
        let fx = ((j["frames"] as? [[String: Any]]) ?? []).compactMap { $0["fx"] as? Double }.sorted()
        return Recorded(camera: j["camera"] as? String, lidar: (j["lidar"] as? String) == "recorded", size: "\(Int(width))×\(Int(min(w, h)))",
                        fx: fx.isEmpty || width == 0 ? nil : fx[fx.count / 2] / width, tone: j["toneMapping"] as? String)
    }
    /// A recording made the same way as the first one (iPhone app recordings; others: checked on the decoded focal lengths in adopt).
    static func sameCamera(_ main: String, _ other: String) throws {
        let m = recorded(videoPath: main), t = recorded(videoPath: other)
        let name = (other as NSString).deletingLastPathComponent.split(separator: "/").suffix(2).joined(separator: "/")
        func fail(_ what: String) -> Fail { Fail("the recordings were made differently (\(name): \(what)) - record all of them with the same iPhone, lens and settings") }
        switch (m, t) {
        case let (m?, t?):
            if m.camera != t.camera { throw fail("camera \(t.camera ?? "unknown") vs \(m.camera ?? "unknown")") }
            if m.lidar != t.lidar { throw fail(t.lidar ? "it has LiDAR depth, the first one not" : "the first one has LiDAR depth, it not") }
            if m.size != t.size { throw fail("picture \(t.size) vs \(m.size)") }
            if m.tone != t.tone { throw fail("tone mapping \(t.tone ?? "unknown") vs \(m.tone ?? "unknown")") }
            if let a = m.fx, let b = t.fx, max(a, b) / min(a, b) > MAX_FOCAL_RATIO {
                throw fail(String(format: "focal lengths %.0f %% apart", (max(a, b) / min(a, b) - 1) * 100))
            }
            if (m.fx == nil) != (t.fx == nil) { throw fail("lens data recorded for only one of them") }
        case (nil, nil): break
        default: throw fail(m == nil ? "only it is a Memorooms iPhone recording" : "it is not a Memorooms iPhone recording, the first one is")
        }
    }

    /// After tracking: every recording must be in the model (they overlap) - at least MIN_FRAC of each one's keyframes.
    static func check(_ m: BA.Model, keyframeNames: [String], log: (String) -> Void) throws {
        func group(_ name: String) -> String { prefix(number(name)) }
        var total = [String: Int](), placed = [String: Int]()
        for n in keyframeNames { total[group(n), default: 0] += 1 }
        for im in m.images.values { placed[group(im.name), default: 0] += 1 }
        let parts = total.keys.sorted { number($0) < number($1) }.map { "\($0) \(placed[$0] ?? 0) of \(total[$0]!)" }
        log("recordings in the model: " + parts.joined(separator: ", "))
        let missing = total.keys.filter { Double(placed[$0] ?? 0) < MIN_FRAC * Double(total[$0]!) }.sorted()
        guard missing.isEmpty else {
            throw Fail("the recordings could not be joined (\(parts.joined(separator: ", ")) frames in one model; too few of \(missing.joined(separator: ", "))) - they need to show the same spots")
        }
    }
}
