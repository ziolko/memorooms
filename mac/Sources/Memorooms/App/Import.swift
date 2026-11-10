// Opening a <session>.memorooms file shared from the iPhone (RecordingPackage in shared/: a ZIP of the recording folder). The result is
// the same as a session received over the network (Peer.swift): Places/<session>/capture/ with the recording files and place.json, shown
// as not started. Unpacking: the file is first copied into the app's folder (sandbox: ditto is a child process and may not see
// the user's file), then /usr/bin/ditto -x -k into a temporary folder next to Places, then moved into place.
import Foundation
import MemoroomsShared
import UniformTypeIdentifiers

enum RecordingImport {
    /// Shown to the user when the file can't be used.
    struct Failure: LocalizedError, CustomStringConvertible {
        let message: String
        var errorDescription: String? { message }
        var description: String { message }
    }

    /// com.memorooms.recording (declared in make_app.sh), plus the plain extension when the type isn't registered (development build).
    static var types: [UTType] {
        let declared = UTType(importedAs: RecordingPackage.typeIdentifier, conformingTo: .zip)
        let byExtension = UTType(filenameExtension: RecordingPackage.fileExtension)
        return [declared] + (byExtension.map { $0 == declared ? [] : [$0] } ?? [])
    }

    static func isPackage(_ url: URL) -> Bool { url.pathExtension.lowercased() == RecordingPackage.fileExtension }

    /// place.json for a recording in <place>/capture, with its video (video.mov, back.mov or the first .mov/.mp4); kept if it already exists.
    /// False when there is no video. Shared by network receive and file import.
    static func makePlace(capture: URL, title: String) throws -> Bool {
        let place = capture.deletingLastPathComponent(), names = ((try? FileManager.default.contentsOfDirectory(atPath: capture.path)) ?? []).sorted()
        let videoName = [RecordingPackage.videoName, "back.mov"].first { names.contains($0) }
            ?? names.first { ["mov", "mp4"].contains(($0 as NSString).pathExtension.lowercased()) }
        guard let videoName else { return false }
        let placeJSON = URL(fileURLWithPath: PlaceFiles(place.path).placeJSON, isDirectory: false)
        if !FileManager.default.fileExists(atPath: placeJSON.path) {
            try JSONEncoder().encode(PlaceInfo(title: title, video: capture.appendingPathComponent(videoName).path, created: Date())).write(to: placeJSON)
        }
        return true
    }

    /// Unpacks `file` into a new place in `base` and returns its folder. An existing place with the same session is never touched:
    /// the new one gets the first free name (“<session> 2”, …). Blocking (copy and unzip of a large file): call off the main thread.
    static func run(_ file: URL, base: URL = Brand.places) throws -> URL {
        let fileManager = FileManager.default, name = file.lastPathComponent
        let notRecording = Failure(message: "“\(name)” isn't a Memorooms recording. Share a recording from the Memorooms app on your iPhone and open that file.")
        let scoped = file.startAccessingSecurityScopedResource()
        defer { if scoped { file.stopAccessingSecurityScopedResource() } }
        guard fileManager.isReadableFile(atPath: file.path) else { throw Failure(message: "Memorooms can't read “\(name)”.") }

        let work = base.deletingLastPathComponent().appendingPathComponent("Importing").appendingPathComponent(UUID().uuidString)
        defer { try? fileManager.removeItem(at: work); rmdir(work.deletingLastPathComponent().path) }   // Importing/ only when empty
        let zip = work.appendingPathComponent("package.zip"), unpacked = work.appendingPathComponent("unpacked")
        do {
            try fileManager.createDirectory(at: work, withIntermediateDirectories: true)
            try fileManager.copyItem(at: file, to: zip)
        } catch {
            throw Failure(message: "Could not copy “\(name)”: \(error.localizedDescription)")
        }
        let ditto = Process()
        ditto.executableURL = URL(fileURLWithPath: "/usr/bin/ditto"); ditto.arguments = ["-x", "-k", zip.path, unpacked.path]
        ditto.standardOutput = FileHandle.nullDevice; ditto.standardError = FileHandle.nullDevice
        do { try ditto.run(); ditto.waitUntilExit() } catch { throw Failure(message: "Could not unpack “\(name)”: \(error.localizedDescription)") }
        guard ditto.terminationStatus == 0 else { throw notRecording }
        try? fileManager.removeItem(at: zip)
        guard let recording = recordingFolder(in: unpacked) else { throw notRecording }

        let session = sessionName(file)
        try fileManager.createDirectory(at: base, withIntermediateDirectories: true)
        var placeDir = base.appendingPathComponent(session), number = 2                // first free name: “session”, “session 2”, …
        while fileManager.fileExists(atPath: placeDir.path) { placeDir = base.appendingPathComponent("\(session) \(number)"); number += 1 }
        let capture = URL(fileURLWithPath: PlaceFiles(placeDir.path).capture, isDirectory: true)
        do {
            try fileManager.createDirectory(at: placeDir, withIntermediateDirectories: false)
            try fileManager.moveItem(at: recording, to: capture)
            for extra in (try? fileManager.contentsOfDirectory(atPath: capture.path)) ?? [] where extra.hasPrefix(".") {   // like the network receive
                try? fileManager.removeItem(at: capture.appendingPathComponent(extra))
            }
            guard try makePlace(capture: capture, title: placeDir.lastPathComponent) else { throw notRecording }
        } catch {
            try? fileManager.removeItem(at: placeDir)
            if let failure = error as? Failure { throw failure }
            throw Failure(message: "Could not add “\(name)”: \(error.localizedDescription)")
        }
        return placeDir
    }

    /// The folder holding video.mov (preferably with recording.json): the archive's top level or a folder inside it (any depth up to 3).
    private static func recordingFolder(in root: URL) -> URL? {
        let fileManager = FileManager.default
        func has(_ dir: URL, _ file: String) -> Bool { fileManager.fileExists(atPath: dir.appendingPathComponent(file).path) }
        var candidates = [URL](), level = [root]
        for _ in 0..<4 {
            candidates += level.filter { has($0, RecordingPackage.videoName) }
            level = level.flatMap { dir in
                ((try? fileManager.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])) ?? [])
                    .filter { $0.lastPathComponent != "__MACOSX" && Thumbs.isFolder($0) }
            }
        }
        return candidates.first { has($0, RecordingInfo.fileName) } ?? candidates.first
    }

    /// Session id from the file name (“ios-20261109-1310.memorooms”; also after the system renamed a duplicate download).
    private static func sessionName(_ file: URL) -> String {
        let name = file.deletingPathExtension().lastPathComponent.trimmingCharacters(in: .whitespaces)
        let safe = name.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        return safe.isEmpty || safe.hasPrefix(".") ? "iPhone recording" : safe
    }
}
