// Library of finished memories (2026-11-09; since 2026-11-10 in ~/Movies, previously ~/Memorooms): ~/Movies/Memorooms/<name>.ply (not in Documents: protected folder, macOS asks for permission) - one file per memory, file name = memory name.
// The user can copy them, rename them and add splats from other programs (the app watches the directory). Working data (recording,
// pipeline run) stays in ~/Library/Application Support/Memorooms/Places/<folder>; a comment in the PLY header links it to the file.
// Preview metadata in the PLY header ("comment memorooms.<key> <value>" lines, other programs ignore them):
//   id    - working folder (recording, thumbnail, preview settings)
//   start - starting pose: c2w of the recording's first frame (12 numbers, 3×4 rows; world y up, camera as in OpenCV)
//   fov   - focal length / recording image width (preview field of view)
//   eye   - eye height for walking in world units (Walker.calibrate: median height of the recording cameras above the ground; the scale can be
//           uncertain, so the body has dimensions from the recording, not from meters)
//   created  - date the splat was generated (ISO 8601)
//   recorded - recording date (ISO 8601; shown on the tile): creation date stored in the video; recording from the iPhone app - session name
//              ios-YYYYMMDD-HHMM (recording start); photo directory - EXIF of the first photo; otherwise the moment the memory was created
// A splat without this metadata (from another program): unsupported (AppModel.open).
import AVFoundation
import Foundation
import ImageIO

enum Library {
    /// ~/Movies/Memorooms (LIVESPLAT_LIBRARY=<directory>: a different one, e.g. for testing). 2026-11-10: moved from ~/Memorooms, because a sandboxed app
    /// (Mac App Store) has access to ~/Movies through an entitlement, without asking the user.
    static var dir: URL {
        let d = ProcessInfo.processInfo.environment["LIVESPLAT_LIBRARY"].map { URL(fileURLWithPath: $0) }
            ?? Paths.home.appendingPathComponent("Movies/Memorooms")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    struct Meta {
        var id: String? = nil; var start: [Double]? = nil; var fov: Double? = nil; var eye: Double? = nil; var created: Date? = nil; var recorded: Date? = nil
        var credit: String? = nil                                             // Zip-NeRF sample: where the video comes from (not our recording)
        var ours: Bool { id != nil }
    }

    /// Metadata from the PLY header (reads only the header).
    static func meta(_ path: String) -> Meta {
        var m = Meta()
        guard let h = FileHandle(forReadingAtPath: path) else { return m }
        defer { try? h.close() }
        var data = Data()
        while data.count < 16 << 20, let c = try? h.read(upToCount: 64 << 10), !c.isEmpty {
            data.append(c)
            if data.range(of: Data("end_header\n".utf8)) != nil { break }
        }
        guard let e = data.range(of: Data("end_header\n".utf8)) else { return m }
        for l in String(decoding: data[..<e.lowerBound], as: UTF8.self).split(separator: "\n") where l.hasPrefix("comment memorooms.") {
            let w = l.dropFirst("comment memorooms.".count).split(separator: " ", maxSplits: 1)
            guard w.count == 2 else { continue }
            let v = String(w[1]), nums = v.split(separator: " ").compactMap { Double($0) }
            switch w[0] {
            case "id": m.id = v
            case "start" where nums.count == 12: m.start = nums
            case "fov" where nums.count == 1: m.fov = nums[0]
            case "eye" where nums.count == 1: m.eye = nums[0]
            case "created": m.created = ISO8601DateFormatter().date(from: v)
            case "recorded": m.recorded = ISO8601DateFormatter().date(from: v)
            case "credit": m.credit = v
            default: break
            }
        }
        return m
    }

    /// Header comments for the memory from working folder D (from session/index.json); created - date the splat was generated.
    static func comments(D: String, created: Date = Date()) -> [String] {
        let iso = ISO8601DateFormatter()
        var c = ["memorooms.id \(URL(fileURLWithPath: D).lastPathComponent)", "memorooms.created \(iso.string(from: created))"]
        if let r = recorded(D: D) { c.append("memorooms.recorded \(iso.string(from: r))") }
        if Samples.of(D) != nil { c.append("memorooms.credit Sample, not recorded by Memorooms: \(Samples.credit), CC BY 4.0, \(Samples.projectURL.absoluteString)") }
        if let d = try? Data(contentsOf: URL(fileURLWithPath: "\(D)/session/index.json")), let idx = try? JSONDecoder().decode(Session.Index.self, from: d),
           let p = idx.images.first {
            c.append("memorooms.start " + p.c2w.prefix(12).map { String(format: "%.6f", $0) }.joined(separator: " "))
            c.append(String(format: "memorooms.fov %.6f", idx.K[0] / Double(idx.tex[0])))
        }
        return c
    }

    /// Recording date of the memory from working folder D (order: date in the video, iPhone session name, photo EXIF, place.json).
    static func recorded(D: String) -> Date? {
        let place = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/place.json")))) as? [String: Any]
        let video = (place?["video"] as? String
            ?? ((try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json")))) as? [String: Any])?["source"] as? String)
            .map { Paths.relocate($0, D: D) }
        var isDir: ObjCBool = false
        if let v = video, FileManager.default.fileExists(atPath: v, isDirectory: &isDir) {
            if isDir.boolValue {                                                  // photo directory: EXIF of the first one
                if let f = Frames.photos(v).first, let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: f) as CFURL, nil),
                   let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
                   let s = (p[kCGImagePropertyExifDictionary as String] as? [String: Any])?[kCGImagePropertyExifDateTimeOriginal as String] as? String {
                    let df = DateFormatter(); df.dateFormat = "yyyy:MM:dd HH:mm:ss"; df.locale = Locale(identifier: "en_US_POSIX")
                    if let d = df.date(from: s) { return d }
                }
            } else if let d = movieDate(URL(fileURLWithPath: v)) { return d }
        }
        let n = URL(fileURLWithPath: D).lastPathComponent                       // recording from the app: ios-YYYYMMDD-HHMM (recording start)
        if n.hasPrefix("ios-") {
            let df = DateFormatter(); df.dateFormat = "yyyyMMdd-HHmm"; df.locale = Locale(identifier: "en_US_POSIX")
            if let d = df.date(from: String(n.dropFirst(4).prefix(13))) { return d }
        }
        if let c = place?["created"] as? Double { return Date(timeIntervalSinceReferenceDate: c) }   // PlaceInfo.created (JSONEncoder: seconds since 2001)
        return nil
    }

    /// Creation date stored in the video (QuickTime / iTunes metadata: iPhone camera and others).
    static func movieDate(_ u: URL) -> Date? {
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var out: Date? = nil
        Task.detached {
            if let item = try? await AVURLAsset(url: u).load(.creationDate) { out = try? await item.load(.dateValue) }
            sem.signal()
        }
        sem.wait()
        return out
    }

    /// Eye height (world units) for splat m from the cameras of recording D (session/index.json): Walker.calibrate; nil without cameras.
    static func eye(_ m: Gaussians, D: String) -> Double? {
        guard let d = try? Data(contentsOf: URL(fileURLWithPath: "\(D)/session/index.json")), let idx = try? JSONDecoder().decode(Session.Index.self, from: d),
              !idx.images.isEmpty else { return nil }
        return Walker(means: m.meansHost(), opac: m.opacHost(), ls: m.lsHost()).calibrate(poses: idx.images.map { $0.c2w })
    }
    static func eyeComment(_ e: Double?) -> [String] { e.map { [String(format: "memorooms.eye %.4f", $0)] } ?? [] }

    /// A free name in the library: <title>.ply, otherwise <title> 2.ply, ... (except: a file that may stay - renaming to the same name).
    static func freeURL(_ title: String, except: URL? = nil) -> URL {
        let t = title.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        var u = dir.appendingPathComponent("\(t).ply"), k = 2
        while FileManager.default.fileExists(atPath: u.path) && u.standardizedFileURL != except?.standardizedFileURL {
            u = dir.appendingPathComponent("\(t) \(k).ply"); k += 1
        }
        return u
    }

    /// Library file of the memory from working folder D (by id in the header), nil = none.
    static func file(for D: String) -> URL? {
        let id = URL(fileURLWithPath: D).lastPathComponent
        return plys().first { meta($0.path).id == id }
    }

    static func plys() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension.lowercased() == "ply" && !$0.lastPathComponent.hasPrefix(".") }
    }

    /// Training result from D/splat into the library: header with metadata already present (training) - move; old result without metadata -
    /// copy with appended comments (streamed), then delete the old one. Name: title from place.json (Result.name).
    @discardableResult static func publish(D: String) throws -> URL? {
        guard let src = Result.find(D) else { return nil }
        let fm = FileManager.default, dst = freeURL(Result.name(D))
        if meta(src).id == URL(fileURLWithPath: D).lastPathComponent { try fm.moveItem(atPath: src, toPath: dst.path); return dst }
        let made = (try? fm.attributesOfItem(atPath: src)[.modificationDate] as? Date) ?? Date()   // old result: file modification date
        let e = (try? Gaussians(ply: src)).flatMap { eye($0, D: D) }                // old result: eye height from the loaded splat
        try addComments(src: src, dst: dst.path, comments(D: D, created: made) + eyeComment(e))
        try fm.removeItem(atPath: src)
        return dst
    }

    /// Changes memorooms.<key> comments in the file (old lines for these keys removed, new ones added); the file is rewritten via a copy next to it.
    static func setComments(_ path: String, _ kv: [String: String]) throws {
        guard let r = FileHandle(forReadingAtPath: path) else { throw Fail("missing \(path)") }
        var head = Data()
        while let c = try r.read(upToCount: 64 << 10), !c.isEmpty {
            head.append(c)
            if head.range(of: Data("end_header\n".utf8)) != nil { break }
        }
        guard let e = head.range(of: Data("end_header\n".utf8)) else { try? r.close(); throw Fail("bad PLY header: \(path)") }
        var lines = String(decoding: head[..<e.lowerBound], as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        if lines.last == "" { lines.removeLast() }
        lines.removeAll { l in kv.keys.contains { l.hasPrefix("comment memorooms.\($0) ") } }
        guard let fi = lines.firstIndex(where: { $0.hasPrefix("format ") }) else { try? r.close(); throw Fail("bad PLY header: \(path)") }
        lines.insert(contentsOf: kv.sorted { $0.key < $1.key }.map { "comment memorooms.\($0.key) \($0.value)" }, at: fi + 1)
        let tmp = path + ".part"
        FileManager.default.createFile(atPath: tmp, contents: nil)
        let w = try FileHandle(forWritingTo: URL(fileURLWithPath: tmp))
        w.write(Data((lines.joined(separator: "\n") + "\nend_header\n").utf8)); w.write(head[e.upperBound...])
        while let c = try r.read(upToCount: 16 << 20), !c.isEmpty { w.write(c) }
        try w.close(); try r.close()
        _ = try FileManager.default.replaceItemAt(URL(fileURLWithPath: path), withItemAt: URL(fileURLWithPath: tmp))
    }

    /// Copy of a PLY with comments added after the "format" line (rest of the header and data unchanged).
    static func addComments(src: String, dst: String, _ cs: [String]) throws {
        guard let r = FileHandle(forReadingAtPath: src) else { throw Fail("missing \(src)") }
        defer { try? r.close() }
        var head = Data()
        while let c = try r.read(upToCount: 64 << 10), !c.isEmpty {
            head.append(c)
            if head.range(of: Data("end_header\n".utf8)) != nil { break }
        }
        guard let e = head.range(of: Data("end_header\n".utf8)), let f = head.range(of: Data("\n".utf8), in: head.range(of: Data("format ".utf8))!.lowerBound..<e.lowerBound) else {
            throw Fail("bad PLY header: \(src)")
        }
        let tmp = dst + ".part"
        FileManager.default.createFile(atPath: tmp, contents: nil)
        let w = try FileHandle(forWritingTo: URL(fileURLWithPath: tmp))
        w.write(head[..<f.upperBound]); w.write(Data(cs.map { "comment \($0)\n" }.joined().utf8)); w.write(head[f.upperBound...])
        while let c = try r.read(upToCount: 16 << 20), !c.isEmpty { w.write(c) }
        try w.close()
        try FileManager.default.moveItem(atPath: tmp, toPath: dst)
    }
}
