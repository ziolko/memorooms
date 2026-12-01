// Library: ~/Library/Application Support/Memorooms/Library (inside the sandbox container: no entitlement, no permission prompt; reached
// by the user through Show in Finder).
// - Memories: <name>/ - a folder (folder name = memory name) with its recordings - a folder each: a video with the iPhone app's files
//   next to it (recording.json, motion.json, depth.bin), or a folder of photos (media) - and the splat <name>.sog once it is made. No
//   other file: what the splat was made from is in its header (recordings), its working folder's place.json points at the folder
//   (package; a memory not made yet). A recording used by several memories is copied into each (a clone on the same volume: no extra
//   space). Recordings added (in the app or in Finder): the splat's recordings differ from the folder's - the memory can be made again
//   from all of them; the old splat stays until the new one replaces it. The splat is a .sog file (SOG.swift); training writes a .ply
//   in the working folder, publish converts it.
// - Splats from other programs: plain .ply or .sog files (shown, not opened).
// Working data of a memory (pipeline run, thumbnail, preview settings) stays in ~/Library/Application Support/Memorooms/Places/<id>.
// Preview metadata: in a .sog file meta.json extras {"memorooms": {<key>: <value>}}; in a .ply header (training results, older files)
// "comment memorooms.<key> <value>" lines (other programs ignore both):
//   id    - working folder (recording, thumbnail, preview settings)
//   start - starting pose: c2w of the recording's first frame (12 numbers, 3×4 rows; world y up, camera as in OpenCV)
//   fov   - focal length / recording image width (preview field of view)
//   eye   - eye height for walking in world units (Walker.calibrate: median height of the recording cameras above the ground; the scale can be
//           uncertain, so the body has dimensions from the recording, not from meters)
//   created  - date the splat was generated (ISO 8601)
//   recordings - what it was made from: a JSON list of recording folder names in the memory's folder (absolute paths: elsewhere)
//   recorded - recording date (ISO 8601; shown on the tile): creation date stored in the video; recording from the iPhone app - session name
//              ios-YYYYMMDD-HHMM (recording start); photo directory - EXIF of the first photo; otherwise the moment the memory was created
// A splat without this metadata (from another program): unsupported (AppModel.open).
import AVFoundation
import Foundation
import ImageIO

enum Library {
    /// Application Support/Memorooms/Library, next to Places and Models (MEMOROOMS_LIBRARY=<directory>: a different one, e.g. for
    /// testing). In the sandbox (Mac App Store) this is inside the app container, so it needs no entitlement.
    static var dir: URL {
        let libraryDir = ProcessInfo.processInfo.environment["MEMOROOMS_LIBRARY"].map { URL(fileURLWithPath: $0) }
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Memorooms/Library")
        try? FileManager.default.createDirectory(at: libraryDir, withIntermediateDirectories: true)
        return libraryDir
    }

    // MARK: memories and recordings

    // (code names a memory's folder in the library its “package”: what holds the memory; the working folder is Places/<id>)

    /// The memory's recordings now: its folders holding a recording (Library.media), in name order (iPhone session names: by time).
    static func recordings(in package: URL) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(at: package, includingPropertiesForKeys: [.isDirectoryKey])) ?? [])
            .filter { !$0.lastPathComponent.hasPrefix(".") && (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true && media(in: $0) != nil }
            .map(\.lastPathComponent).sorted { $0.localizedStandardCompare($1) == .orderedAscending }
    }
    /// A recording's name in a splat header: its folder in a memory's folder in the library; a recording elsewhere (command line runs):
    /// its absolute path.
    static func recordingName(_ path: String) -> String {
        let root = dir.standardizedFileURL.path + "/", p = URL(fileURLWithPath: path).standardizedFileURL.path
        guard p.hasPrefix(root) else { return path }
        let parts = p.dropFirst(root.count).split(separator: "/")
        return parts.count >= 2 ? String(parts[1]) : path
    }

    /// A recording's folder from its name (Library.recordings, splat header).
    static func recordingDir(_ package: URL, _ name: String) -> URL { name.hasPrefix("/") ? URL(fileURLWithPath: name) : package.appendingPathComponent(name) }
    static func media(_ package: URL, _ name: String) -> URL? { media(in: recordingDir(package, name)) }
    /// What the pipeline reads in a recording's folder: the video (video.mov, back.mov, otherwise the first movie), otherwise a folder of
    /// photos (the folder itself or one inside it); a file: that file.
    static func media(in dir: URL) -> URL? {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: dir.path, isDirectory: &isDir) else { return nil }
        if !isDir.boolValue { return dir }
        let names = ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? []).filter { !$0.hasPrefix(".") }.sorted()
        if let video = ["video.mov", "back.mov"].first(where: names.contains)
            ?? names.first(where: { ["mov", "mp4", "m4v"].contains(($0 as NSString).pathExtension.lowercased()) }) {
            return dir.appendingPathComponent(video)
        }
        if !Frames.photos(dir.path).isEmpty { return dir }
        return names.map { dir.appendingPathComponent($0) }.first { Thumbs.isFolder($0) && !Frames.photos($0.path).isEmpty }
    }
    static func safeName(_ name: String) -> String {
        let safe = name.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-").trimmingCharacters(in: .whitespaces)
        return safe.isEmpty || safe.hasPrefix(".") ? "Recording" : safe
    }
    /// A free name in `dir`: <name>, otherwise <name> 2, ...
    static func free(_ name: String, in dir: URL) -> URL {
        var url = dir.appendingPathComponent(safeName(name)), number = 2
        while FileManager.default.fileExists(atPath: url.path) { url = dir.appendingPathComponent("\(safeName(name)) \(number)"); number += 1 }
        return url
    }
    /// Recordings being received or unpacked (Library/.incoming): moved into a new memory's package once complete.
    static var incomingDir: URL { dir.appendingPathComponent(".incoming") }
    /// A working folder id used by no folder in Places/: <name>, otherwise <name> 2, ...
    static func freeID(_ name: String) -> String {
        var id = safeName(name), number = 2
        while FileManager.default.fileExists(atPath: Brand.places.appendingPathComponent(id).path) { id = "\(safeName(name)) \(number)"; number += 1 }
        return id
    }
    /// A new working folder for a memory's folder (its place.json pointing at it): its id.
    @discardableResult static func newWorkingFolder(for package: URL) throws -> String {
        let id = freeID(title(package)), placeDir = Brand.places.appendingPathComponent(id)
        try FileManager.default.createDirectory(at: placeDir, withIntermediateDirectories: true)
        let first = recordings(in: package).first.flatMap { media(package, $0) }
        let info = PlaceInfo(title: title(package), video: first?.path ?? "", created: Date(), package: package.path)
        try JSONEncoder().encode(info).write(to: URL(fileURLWithPath: PlaceFiles(placeDir.path).placeJSON))
        return id
    }
    /// The memory's folder of a working folder in its place.json (“package”), updated when it differs (renamed, a command line run).
    static func claim(_ placeDir: URL, _ package: URL) {
        guard var info = PlaceInfo.load(placeDir), info.package != package.path else { return }
        info.package = package.path
        try? JSONEncoder().encode(info).write(to: URL(fileURLWithPath: PlaceFiles(placeDir.path).placeJSON))
    }
    /// Memory folders pointed at by working folders (place.json “package”): folder path -> working folder id.
    static func claims() -> [String: String] {
        var out = [String: String]()
        for id in (try? FileManager.default.contentsOfDirectory(atPath: Brand.places.path)) ?? [] where !id.hasPrefix(".") {
            if let package = PlaceInfo.load(Brand.places.appendingPathComponent(id))?.package { out[URL(fileURLWithPath: package).standardizedFileURL.path] = id }
        }
        return out
    }
    /// A new memory, not made yet: a package named `title` with the recordings (folders, or video files - a folder each) moved (or cloned:
    /// copy) into it, and its working folder.
    /// Returns the package. Blocking (a copy may be large): call off the main thread.
    static func newMemory(title: String, recordings: [(dir: URL, copy: Bool)]) throws -> URL {
        let fm = FileManager.default, package = freeURL(title), partial = dir.appendingPathComponent(".\(package.lastPathComponent).part")
        try? fm.removeItem(at: partial)
        try fm.createDirectory(at: partial, withIntermediateDirectories: true)
        do {
            for (source, copy) in recordings {
                let target = free(source.deletingPathExtension().lastPathComponent, in: partial)
                var isDir: ObjCBool = false
                _ = fm.fileExists(atPath: source.path, isDirectory: &isDir)
                let to = isDir.boolValue ? target : target.appendingPathComponent(source.lastPathComponent)   // a video file: in a folder of its own
                if !isDir.boolValue { try fm.createDirectory(at: target, withIntermediateDirectories: true) }
                if copy { try fm.copyItem(at: source, to: to) } else { try fm.moveItem(at: source, to: to) }
            }
            try fm.moveItem(at: partial, to: package)                          // shown only when complete
        } catch { try? fm.removeItem(at: partial); throw error }
        try newWorkingFolder(for: package)
        return package
    }

    /// Memory folders in the library: folders with a splat, a recording, or a working folder pointing at them (claims; a sample not
    /// made yet).
    static func packages(_ claims: [String: String]) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey])) ?? []).filter { u in
            !u.lastPathComponent.hasPrefix(".") && (try? u.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
                && (claims[u.standardizedFileURL.path] != nil || !splats(in: u).isEmpty || !recordings(in: u).isEmpty)
        }
    }
    /// A memory's folder opened from outside: one with a splat made by Memorooms.
    static func isMemory(_ folder: URL) -> Bool { splats(in: folder).contains { readHeaderMeta($0.path).ours } }
    /// The memory's splat: <name>.sog named like its folder. A folder renamed outside the app (Finder): its one .sog under the old name
    /// (the app's rename and publish name it like the folder again).
    static func splat(_ package: URL) -> URL {
        let own = splatURL(package)
        if FileManager.default.fileExists(atPath: own.path) { return own }
        return splats(in: package).first ?? own
    }
    /// Where the memory's splat belongs: <name>/<name>.sog.
    static func splatURL(_ package: URL) -> URL { package.appendingPathComponent(title(package) + ".sog") }
    /// .sog files directly in a memory's folder (not in its recordings).
    static func splats(in package: URL) -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: package, includingPropertiesForKeys: nil)) ?? [])
            .filter { !$0.lastPathComponent.hasPrefix(".") && $0.pathExtension.lowercased() == "sog" }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }
    static func title(_ package: URL) -> String { package.lastPathComponent }
    /// The package of a working folder: the one its place.json points at.
    static func package(for placeDir: String) -> URL? {
        guard let path = PlaceInfo.load(placeDir)?.package, FileManager.default.fileExists(atPath: path) else { return nil }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    struct Meta {
        var id: String? = nil; var start: [Double]? = nil; var fov: Double? = nil; var eye: Double? = nil; var created: Date? = nil; var recorded: Date? = nil
        var credit: String? = nil                                             // sample: where the video comes from (not our recording)
        var recordings: [String]? = nil                                       // what the splat was made from (Library.recordingName)
        var ours: Bool { id != nil }
    }

    private static let endHeader = Data("end_header\n".utf8)

    /// Metadata of a splat file (Meta) - reads only the PLY header, or the SOG archive's directory and meta.json.
    static func readHeaderMeta(_ path: String) -> Meta {
        var meta = Meta()
        for (key, value) in metaValues(path) {
            let numbers = value.split(separator: " ").compactMap { Double($0) }
            switch key {
            case "id" where !value.contains("/") && !value.hasPrefix(".") && !value.isEmpty: meta.id = value   // a folder name in Places/, never a path
            case "start" where numbers.count == 12: meta.start = numbers
            case "fov" where numbers.count == 1: meta.fov = numbers[0]
            case "eye" where numbers.count == 1: meta.eye = numbers[0]
            case "created": meta.created = ISO8601DateFormatter().date(from: value)
            case "recorded": meta.recorded = ISO8601DateFormatter().date(from: value)
            case "credit": meta.credit = value
            case "recordings": meta.recordings = try? JSONDecoder().decode([String].self, from: Data(value.utf8))
            default: break
            }
        }
        return meta
    }

    /// The memorooms.<key> values of a splat file: .sog meta.json extras, otherwise the .ply header comments.
    static func metaValues(_ path: String) -> [String: String] {
        if path.lowercased().hasSuffix(".sog") { return SOG.meta(path) }
        guard let file = FileHandle(forReadingAtPath: path) else { return [:] }
        defer { try? file.close() }
        var head = Data()
        while head.count < 16 << 20, let chunk = try? file.read(upToCount: 64 << 10), !chunk.isEmpty {
            head.append(chunk)
            if head.range(of: endHeader) != nil { break }
        }
        guard let headerEnd = head.range(of: endHeader) else { return [:] }
        return values(String(decoding: head[..<headerEnd.lowerBound], as: UTF8.self).split(separator: "\n").filter { $0.hasPrefix("comment ") }.map { String($0.dropFirst("comment ".count)) })
    }

    /// "memorooms.<key> <value>" lines as key -> value.
    static func values(_ lines: [String]) -> [String: String] {
        var out = [String: String]()
        for line in lines where line.hasPrefix("memorooms.") {
            let keyAndValue = line.dropFirst("memorooms.".count).split(separator: " ", maxSplits: 1)
            if keyAndValue.count == 2 { out[String(keyAndValue[0])] = String(keyAndValue[1]) }
        }
        return out
    }

    /// Header comments for the memory from its working folder (from session/index.json); created - date the splat was generated.
    static func comments(placeDir: String, created: Date = Date()) -> [String] {
        let iso = ISO8601DateFormatter()
        var lines = ["memorooms.id \(URL(fileURLWithPath: placeDir).lastPathComponent)", "memorooms.created \(iso.string(from: created))"]
        if let recordedDate = recorded(placeDir: placeDir) { lines.append("memorooms.recorded \(iso.string(from: recordedDate))") }
        let names = Samples.of(placeDir) != nil ? [] : Recordings.of(placeDir).map(recordingName)
        if let json = try? JSONEncoder().encode(names) { lines.append("memorooms.recordings " + String(decoding: json, as: UTF8.self)) }
        if let sample = Samples.of(placeDir) { lines.append("memorooms.credit " + Samples.source(sample.id).creditLine) }
        if let indexData = try? Data(contentsOf: URL(fileURLWithPath: PlaceFiles(placeDir).sessionIndex)),
           let index = try? JSONDecoder().decode(Session.Index.self, from: indexData),
           let firstImage = index.images.first {
            lines.append("memorooms.start " + firstImage.c2w.prefix(12).map { String(format: "%.6f", $0) }.joined(separator: " "))
            lines.append(String(format: "memorooms.fov %.6f", index.K[0] / Double(index.tex[0])))
        }
        return lines
    }

    /// Recording date of the memory from its working folder (order: date in the video, iPhone session name, photo EXIF, place.json).
    static func recorded(placeDir: String) -> Date? {
        let placeInfo = PlaceInfo.load(placeDir)
        let video = (placeInfo?.video ?? (try? Frames.Video.load(PlaceFiles(placeDir).videoJSON))?.source).map { Paths.relocate($0, placeDir: placeDir) }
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
        if let video, let date = sessionDate(URL(fileURLWithPath: video).deletingLastPathComponent().lastPathComponent) { return date }
        if let date = sessionDate(URL(fileURLWithPath: placeDir).lastPathComponent) { return date }
        if let created = placeInfo?.created { return created }
        return nil
    }

    /// Start of a recording from the iPhone app from its session name ios-YYYYMMDD-HHMM, otherwise nil.
    static func sessionDate(_ name: String) -> Date? {
        guard name.hasPrefix("ios-") else { return nil }
        let formatter = DateFormatter(); formatter.dateFormat = "yyyyMMdd-HHmm"; formatter.locale = Locale(identifier: "en_US_POSIX")
        return formatter.date(from: String(name.dropFirst(4).prefix(13)))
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

    /// Eye height (world units) for splat m from the cameras of the recording (session/index.json): Walker.calibrate; nil without cameras.
    static func eye(_ model: Gaussians, placeDir: String) -> Double? {
        guard let indexData = try? Data(contentsOf: URL(fileURLWithPath: PlaceFiles(placeDir).sessionIndex)),
              let index = try? JSONDecoder().decode(Session.Index.self, from: indexData),
              !index.images.isEmpty else { return nil }
        return Walker(means: model.meansHost(), opac: model.opacHost(), ls: model.lsHost()).calibrate(poses: index.images.map { $0.c2w })
    }
    static func eyeComment(_ e: Double?) -> [String] { e.map { [String(format: "memorooms.eye %.4f", $0)] } ?? [] }

    /// A free name in the library: <title> (a memory's folder; ext: <title>.<ext>), otherwise <title> 2, ... (except: an item that may
    /// stay - renaming to the same name).
    static func freeURL(_ title: String, ext: String = "", except: URL? = nil) -> URL {
        let safeTitle = safeName(title), suffix = ext.isEmpty ? "" : ".\(ext)"
        var url = dir.appendingPathComponent(safeTitle + suffix), number = 2
        while FileManager.default.fileExists(atPath: url.path) && url.standardizedFileURL != except?.standardizedFileURL {
            url = dir.appendingPathComponent("\(safeTitle) \(number)\(suffix)"); number += 1
        }
        return url
    }

    /// The splat of the memory from its working folder, nil = not made yet.
    static func file(for placeDir: String) -> URL? {
        package(for: placeDir).map(splat).flatMap { FileManager.default.fileExists(atPath: $0.path) ? $0 : nil }
    }

    /// Plain .ply and .sog files in the library: splats from other programs (or copied out of a memory's folder).
    static func looseSplats() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [])
            .filter { ["ply", "sog"].contains($0.pathExtension.lowercased()) && !$0.lastPathComponent.hasPrefix(".") }
    }

    /// Training result (<place>/splat: a .sog, or a .ply from an experiment or an older version - converted, then deleted) into the
    /// memory's package as <name>.sog, replacing an earlier one (a memory made again with another recording). No package (a command line
    /// run): a new one named like the place (Result.name), made of the place's recordings. Metadata: the result's own when training wrote
    /// it, otherwise made from the working folder.
    @discardableResult static func publish(placeDir: String) throws -> URL? {
        guard let src = Result.find(placeDir) else { return nil }
        let fileManager = FileManager.default
        let package = try package(for: placeDir) ?? {                         // a command line run: a new memory folder
            let package = freeURL(Result.name(placeDir))
            try fileManager.createDirectory(at: package, withIntermediateDirectories: true)
            return package
        }()
        claim(URL(fileURLWithPath: placeDir, isDirectory: true), package)
        let dst = splatURL(package), part = package.appendingPathComponent(".splat.sog.part"), isSOG = src.lowercased().hasSuffix(".sog")
        let ownMeta = metaValues(src)["id"] == URL(fileURLWithPath: placeDir).lastPathComponent
        func madeMeta(_ model: Gaussians?) -> [String: String] {               // result without metadata: made now (date: the file's)
            let made = (try? fileManager.attributesOfItem(atPath: src)[.modificationDate] as? Date) ?? Date()
            return values(comments(placeDir: placeDir, created: made) + eyeComment(model.flatMap { eye($0, placeDir: placeDir) }))
        }
        try? fileManager.removeItem(at: part)
        if isSOG {
            try fileManager.moveItem(atPath: src, toPath: part.path)
            if !ownMeta { try SOG.setMeta(part.path, madeMeta(try? SOG.read(part.path))) }
        } else {
            let model = try Gaussians(ply: src)
            try SOG.write(model, path: part.path, meta: ownMeta ? metaValues(src) : madeMeta(model))
            try fileManager.removeItem(atPath: src)
        }
        if fileManager.fileExists(atPath: dst.path) { _ = try fileManager.replaceItemAt(dst, withItemAt: part) } else { try fileManager.moveItem(at: part, to: dst) }
        for old in splats(in: package) where old.lastPathComponent != dst.lastPathComponent { try? fileManager.removeItem(at: old) }  // the previous splat under an older name
        return dst
    }

    /// Changes memorooms.<key> comments in the file (old lines for these keys removed, new ones added); the file is rewritten via a copy next to it.
    static func setComments(_ path: String, _ values: [String: String]) throws {
        if path.lowercased().hasSuffix(".sog") { try SOG.setMeta(path, values); return }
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
