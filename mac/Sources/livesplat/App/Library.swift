// Library of finished memories: ~/Movies/Memorooms/<name>.ply (not in Documents: protected folder, macOS asks for permission) - one file per memory, file name = memory name.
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
    /// ~/Movies/Memorooms (LIVESPLAT_LIBRARY=<directory>: a different one, e.g. for testing). ~/Movies because a sandboxed app
    /// (Mac App Store) has access to ~/Movies through an entitlement, without asking the user.
    static var dir: URL {
        let libraryDir = ProcessInfo.processInfo.environment["LIVESPLAT_LIBRARY"].map { URL(fileURLWithPath: $0) }
            ?? Paths.home.appendingPathComponent("Movies/Memorooms")
        try? FileManager.default.createDirectory(at: libraryDir, withIntermediateDirectories: true)
        return libraryDir
    }

    struct Meta {
        var id: String? = nil; var start: [Double]? = nil; var fov: Double? = nil; var eye: Double? = nil; var created: Date? = nil; var recorded: Date? = nil
        var credit: String? = nil                                             // Zip-NeRF sample: where the video comes from (not our recording)
        var ours: Bool { id != nil }
    }

    private static let endHeader = Data("end_header\n".utf8)

    /// Metadata from the PLY header (reads only the header).
    static func readHeaderMeta(_ path: String) -> Meta {
        var meta = Meta()
        guard let file = FileHandle(forReadingAtPath: path) else { return meta }
        defer { try? file.close() }
        var head = Data()
        while head.count < 16 << 20, let chunk = try? file.read(upToCount: 64 << 10), !chunk.isEmpty {
            head.append(chunk)
            if head.range(of: endHeader) != nil { break }
        }
        guard let headerEnd = head.range(of: endHeader) else { return meta }
        let headerText = String(decoding: head[..<headerEnd.lowerBound], as: UTF8.self)
        for line in headerText.split(separator: "\n") where line.hasPrefix("comment memorooms.") {
            let keyAndValue = line.dropFirst("comment memorooms.".count).split(separator: " ", maxSplits: 1)
            guard keyAndValue.count == 2 else { continue }
            let value = String(keyAndValue[1]), numbers = value.split(separator: " ").compactMap { Double($0) }
            switch keyAndValue[0] {
            case "id": meta.id = value
            case "start" where numbers.count == 12: meta.start = numbers
            case "fov" where numbers.count == 1: meta.fov = numbers[0]
            case "eye" where numbers.count == 1: meta.eye = numbers[0]
            case "created": meta.created = ISO8601DateFormatter().date(from: value)
            case "recorded": meta.recorded = ISO8601DateFormatter().date(from: value)
            case "credit": meta.credit = value
            default: break
            }
        }
        return meta
    }

    /// Header comments for the memory from working folder D (from session/index.json); created - date the splat was generated.
    static func comments(D: String, created: Date = Date()) -> [String] {
        let iso = ISO8601DateFormatter()
        var lines = ["memorooms.id \(URL(fileURLWithPath: D).lastPathComponent)", "memorooms.created \(iso.string(from: created))"]
        if let recordedDate = recorded(D: D) { lines.append("memorooms.recorded \(iso.string(from: recordedDate))") }
        if Samples.of(D) != nil { lines.append("memorooms.credit Sample, not recorded by Memorooms: \(Samples.credit), CC BY 4.0, \(Samples.projectURL.absoluteString)") }
        if let indexData = try? Data(contentsOf: URL(fileURLWithPath: "\(D)/session/index.json")),
           let index = try? JSONDecoder().decode(Session.Index.self, from: indexData),
           let firstImage = index.images.first {
            lines.append("memorooms.start " + firstImage.c2w.prefix(12).map { String(format: "%.6f", $0) }.joined(separator: " "))
            lines.append(String(format: "memorooms.fov %.6f", index.K[0] / Double(index.tex[0])))
        }
        return lines
    }

    /// Recording date of the memory from working folder D (order: date in the video, iPhone session name, photo EXIF, place.json).
    static func recorded(D: String) -> Date? {
        let placeJSON = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/place.json")))) as? [String: Any]
        let videoJSON = { (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json")))) as? [String: Any] }
        let video = (placeJSON?["video"] as? String ?? videoJSON()?["source"] as? String).map { Paths.relocate($0, D: D) }
        var isDir: ObjCBool = false
        if let video, FileManager.default.fileExists(atPath: video, isDirectory: &isDir) {
            if isDir.boolValue {                                                  // photo directory: EXIF of the first one
                if let firstPhoto = Frames.photos(video).first, let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: firstPhoto) as CFURL, nil),
                   let properties = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
                   let exif = properties[kCGImagePropertyExifDictionary as String] as? [String: Any],
                   let dateText = exif[kCGImagePropertyExifDateTimeOriginal as String] as? String {
                    let formatter = DateFormatter(); formatter.dateFormat = "yyyy:MM:dd HH:mm:ss"; formatter.locale = Locale(identifier: "en_US_POSIX")
                    if let date = formatter.date(from: dateText) { return date }
                }
            } else if let date = movieDate(URL(fileURLWithPath: video)) { return date }
        }
        let folderName = URL(fileURLWithPath: D).lastPathComponent              // recording from the app: ios-YYYYMMDD-HHMM (recording start)
        if folderName.hasPrefix("ios-") {
            let formatter = DateFormatter(); formatter.dateFormat = "yyyyMMdd-HHmm"; formatter.locale = Locale(identifier: "en_US_POSIX")
            if let date = formatter.date(from: String(folderName.dropFirst(4).prefix(13))) { return date }
        }
        if let created = placeJSON?["created"] as? Double { return Date(timeIntervalSinceReferenceDate: created) }   // PlaceInfo.created (JSONEncoder: seconds since 2001)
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
    static func eye(_ model: Gaussians, D: String) -> Double? {
        guard let indexData = try? Data(contentsOf: URL(fileURLWithPath: "\(D)/session/index.json")),
              let index = try? JSONDecoder().decode(Session.Index.self, from: indexData),
              !index.images.isEmpty else { return nil }
        return Walker(means: model.meansHost(), opac: model.opacHost(), ls: model.lsHost()).calibrate(poses: index.images.map { $0.c2w })
    }
    static func eyeComment(_ e: Double?) -> [String] { e.map { [String(format: "memorooms.eye %.4f", $0)] } ?? [] }

    /// A free name in the library: <title>.ply, otherwise <title> 2.ply, ... (except: a file that may stay - renaming to the same name).
    static func freeURL(_ title: String, except: URL? = nil) -> URL {
        let safeTitle = title.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        var url = dir.appendingPathComponent("\(safeTitle).ply"), number = 2
        while FileManager.default.fileExists(atPath: url.path) && url.standardizedFileURL != except?.standardizedFileURL {
            url = dir.appendingPathComponent("\(safeTitle) \(number).ply"); number += 1
        }
        return url
    }

    /// Library file of the memory from working folder D (by id in the header), nil = none.
    static func file(for D: String) -> URL? {
        let id = URL(fileURLWithPath: D).lastPathComponent
        return plys().first { readHeaderMeta($0.path).id == id }
    }

    static func plys() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension.lowercased() == "ply" && !$0.lastPathComponent.hasPrefix(".") }
    }

    /// Training result from D/splat into the library: header with metadata already present (training) - move; result without metadata (written by
    /// older versions) - copy with appended comments (streamed), then delete the original. Name: title from place.json (Result.name).
    @discardableResult static func publish(D: String) throws -> URL? {
        guard let src = Result.find(D) else { return nil }
        let fileManager = FileManager.default, dst = freeURL(Result.name(D))
        if readHeaderMeta(src).id == URL(fileURLWithPath: D).lastPathComponent { try fileManager.moveItem(atPath: src, toPath: dst.path); return dst }
        let made = (try? fileManager.attributesOfItem(atPath: src)[.modificationDate] as? Date) ?? Date()   // result without metadata: file modification date
        let eyeHeight = (try? Gaussians(ply: src)).flatMap { eye($0, D: D) }        // result without metadata: eye height from the loaded splat
        try addComments(src: src, dst: dst.path, comments(D: D, created: made) + eyeComment(eyeHeight))
        try fileManager.removeItem(atPath: src)
        return dst
    }

    /// Changes memorooms.<key> comments in the file (old lines for these keys removed, new ones added); the file is rewritten via a copy next to it.
    static func setComments(_ path: String, _ values: [String: String]) throws {
        guard let reader = FileHandle(forReadingAtPath: path) else { throw Fail("missing \(path)") }
        var head = Data()
        while let chunk = try reader.read(upToCount: 64 << 10), !chunk.isEmpty {
            head.append(chunk)
            if head.range(of: endHeader) != nil { break }
        }
        guard let headerEnd = head.range(of: endHeader) else { try? reader.close(); throw Fail("bad PLY header: \(path)") }
        let headerText = String(decoding: head[..<headerEnd.lowerBound], as: UTF8.self)
        var lines = headerText.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        if lines.last == "" { lines.removeLast() }
        lines.removeAll { line in values.keys.contains { line.hasPrefix("comment memorooms.\($0) ") } }
        guard let formatLine = lines.firstIndex(where: { $0.hasPrefix("format ") }) else { try? reader.close(); throw Fail("bad PLY header: \(path)") }
        let newComments = values.sorted { $0.key < $1.key }.map { "comment memorooms.\($0.key) \($0.value)" }
        lines.insert(contentsOf: newComments, at: formatLine + 1)
        let tmp = path + ".part"
        FileManager.default.createFile(atPath: tmp, contents: nil)
        let writer = try FileHandle(forWritingTo: URL(fileURLWithPath: tmp))
        writer.write(Data((lines.joined(separator: "\n") + "\nend_header\n").utf8))
        writer.write(head[headerEnd.upperBound...])                             // data already read past the header
        while let chunk = try reader.read(upToCount: 16 << 20), !chunk.isEmpty { writer.write(chunk) }
        try writer.close(); try reader.close()
        _ = try FileManager.default.replaceItemAt(URL(fileURLWithPath: path), withItemAt: URL(fileURLWithPath: tmp))
    }

    /// Copy of a PLY with comments added after the "format" line (rest of the header and data unchanged).
    static func addComments(src: String, dst: String, _ comments: [String]) throws {
        guard let reader = FileHandle(forReadingAtPath: src) else { throw Fail("missing \(src)") }
        defer { try? reader.close() }
        var head = Data()
        while let chunk = try reader.read(upToCount: 64 << 10), !chunk.isEmpty {
            head.append(chunk)
            if head.range(of: endHeader) != nil { break }
        }
        guard let headerEnd = head.range(of: endHeader) else { throw Fail("bad PLY header: \(src)") }
        let formatStart = head.range(of: Data("format ".utf8))!.lowerBound
        guard let formatLineEnd = head.range(of: Data("\n".utf8), in: formatStart..<headerEnd.lowerBound) else { throw Fail("bad PLY header: \(src)") }
        let tmp = dst + ".part"
        FileManager.default.createFile(atPath: tmp, contents: nil)
        let writer = try FileHandle(forWritingTo: URL(fileURLWithPath: tmp))
        writer.write(head[..<formatLineEnd.upperBound])
        writer.write(Data(comments.map { "comment \($0)\n" }.joined().utf8))
        writer.write(head[formatLineEnd.upperBound...])
        while let chunk = try reader.read(upToCount: 16 << 20), !chunk.isEmpty { writer.write(chunk) }
        try writer.close()
        try FileManager.default.moveItem(atPath: tmp, toPath: dst)
    }
}
