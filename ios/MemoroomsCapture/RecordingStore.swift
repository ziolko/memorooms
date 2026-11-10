import Foundation
import MemoroomsShared

/// A recording kept on this iPhone until it is sent (or deleted by the user).
struct SavedRecording: Identifiable, Equatable, Sendable {
    let folder: URL
    let complete: Bool                                            // false: interrupted (app killed); the last seconds may be missing
    let date: Date
    let duration: Double?                                         // seconds, from the frame times in recording.json
    let size: Int64                                               // bytes on disk
    var id: String { folder.lastPathComponent }
}

/// Recordings on disk: Application Support/Recordings/<session id>-<random suffix>/ with video.mov, motion.json, depth.bin and,
/// recording.json (rewritten while recording, final at the end) and, once the recording is finished, the completion marker. Excluded from backup: large, and deleted once sent.
/// Sharing as a file (makePackage) copies the recording into a temporary package; the recording stays.
enum RecordingStore {
    static let completeMarker = ".complete"

    static var root: URL {
        let support = (try? FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask, appropriateFor: nil, create: true))
            ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        return support.appendingPathComponent("Recordings", isDirectory: true)
    }

    /// A new, empty folder for a recording.
    static func makeFolder(sessionId: String) throws -> URL {
        let folder = root.appendingPathComponent(sessionId + "-" + UUID().uuidString.prefix(6), isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        try excludeFromBackup(root)
        try excludeFromBackup(folder)
        return folder
    }

    private static func excludeFromBackup(_ url: URL) throws {
        var values = URLResourceValues(); values.isExcludedFromBackup = true
        var url = url
        try url.setResourceValues(values)
    }

    /// Writes recording.json and then the completion marker (call after the video file has been finished).
    static func finish(_ folder: URL, info: Data) throws {
        try info.write(to: folder.appendingPathComponent(RecordingInfo.fileName), options: .atomic)
        try Data().write(to: folder.appendingPathComponent(completeMarker), options: .atomic)
    }

    /// Session id sent to the Mac: the folder name without its random suffix.
    static func sessionId(of folder: URL) -> String {
        let name = folder.lastPathComponent
        guard let dash = name.lastIndex(of: "-") else { return name }
        return String(name[..<dash])
    }

    /// Temporary packages for sharing (tmp/Share/<uuid>/), removed after the share sheet closes.
    static var shareRoot: URL { FileManager.default.temporaryDirectory.appendingPathComponent("Share", isDirectory: true) }

    /// <session id>.memorooms (RecordingPackage in shared/): a ZIP of a folder named after the session with the files sent to the Mac.
    /// Slow for large videos: call off the main thread. The recording itself is left untouched.
    static func makePackage(of folder: URL) throws -> URL {
        let fileManager = FileManager.default, session = sessionId(of: folder)
        let work = shareRoot.appendingPathComponent(UUID().uuidString, isDirectory: true)
        let staging = work.appendingPathComponent(session, isDirectory: true)
        try fileManager.createDirectory(at: staging, withIntermediateDirectories: true)
        do {
            for name in RecordingPackage.fileNames {
                let source = folder.appendingPathComponent(name)
                guard fileManager.fileExists(atPath: source.path) else { continue }
                try fileManager.copyItem(at: source, to: staging.appendingPathComponent(name))   // APFS clone: no extra space
            }
            guard fileManager.fileExists(atPath: staging.appendingPathComponent(RecordingPackage.videoName).path) else {
                throw CocoaError(.fileNoSuchFile, userInfo: [NSLocalizedDescriptionKey: "This recording has no video."])
            }
            let package = work.appendingPathComponent(session + "." + RecordingPackage.fileExtension)
            // the system zips the folder for uploading into a temporary file that only exists inside the accessor: move it out
            var coordinationError: NSError?, moveError: Error?
            NSFileCoordinator().coordinate(readingItemAt: staging, options: .forUploading, error: &coordinationError) { zip in
                do { try fileManager.moveItem(at: zip, to: package) } catch { moveError = error }
            }
            if let error = coordinationError ?? moveError { throw error }
            try? fileManager.removeItem(at: staging)
            return package
        } catch {
            try? fileManager.removeItem(at: work)
            throw error
        }
    }

    /// Removes a package from makePackage (with its temporary folder).
    static func removePackage(_ package: URL) {
        try? FileManager.default.removeItem(at: package.deletingLastPathComponent())
    }

    /// Leftover packages (app quit while sharing).
    static func removeAllPackages() {
        try? FileManager.default.removeItem(at: shareRoot)
    }

    /// All recording folders, newest first. A folder without the completion marker was left by a recording interrupted before it
    /// was finished (app killed or crashed). It is kept and listed as interrupted: its video (movie fragments) and the periodic
    /// recording.json / motion.json snapshots cover it up to the last few seconds, so it can still be sent. Nothing here is deleted
    /// or sent without the user's action.
    static func scan() -> [SavedRecording] {
        folders()
            .map { folder in
                SavedRecording(folder: folder, complete: FileManager.default.fileExists(atPath: folder.appendingPathComponent(completeMarker).path),
                               date: date(of: folder), duration: duration(of: folder), size: size(of: folder))
            }
            .sorted { $0.date > $1.date }
    }

    private static func folders() -> [URL] {
        let entries = (try? FileManager.default.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey],
                                                                     options: [.skipsHiddenFiles])) ?? []
        return entries.filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
    }

    /// Recording date from the session id (ios-yyyyMMdd-HHmm), else the folder's creation date.
    private static func date(of folder: URL) -> Date {
        let formatter = DateFormatter(); formatter.dateFormat = "yyyyMMdd-HHmm"
        let id = sessionId(of: folder)
        if id.hasPrefix("ios-"), let date = formatter.date(from: String(id.dropFirst(4))) { return date }
        return (try? folder.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? Date()
    }

    /// First to last frame time in recording.json.
    private static func duration(of folder: URL) -> Double? {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent(RecordingInfo.fileName)),
              let info = try? JSONDecoder().decode(RecordingInfo.self, from: data),
              let first = info.frames?.first?.t, let last = info.frames?.last?.t else { return nil }
        return last - first
    }

    private static func size(of folder: URL) -> Int64 {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: [.fileSizeKey])) ?? []
        return files.reduce(0) { $0 + Int64((try? $1.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0) }
    }
}
