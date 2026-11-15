// Opening a <session>.memorooms file shared from the iPhone (RecordingPackage in shared/: a ZIP of the recording folder). The result is
// the same as a session received over the network (Peer.swift): a new memory, not made yet, with the recording in its package (Library.swift).
// Unpacking: the file is first copied into the app's folder (sandbox: ditto is a child process and may not see the user's file), then
// /usr/bin/ditto -x -k into a temporary folder next to Places, then moved into place.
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

    /// Unpacks `file` into a new memory and returns its package (named after the session; “<session> 2”, … when taken). Blocking (copy
    /// and unzip of a large file): call off the main thread.
    static func run(_ file: URL) throws -> URL {
        let fileManager = FileManager.default, name = file.lastPathComponent
        let notRecording = Failure(message: "“\(name)” isn't a Memorooms recording. Share a recording from the Memorooms app on your iPhone and open that file.")
        let scoped = file.startAccessingSecurityScopedResource()
        defer { if scoped { file.stopAccessingSecurityScopedResource() } }
        guard fileManager.isReadableFile(atPath: file.path) else { throw Failure(message: "Memorooms can't read “\(name)”.") }

        let work = Brand.places.deletingLastPathComponent().appendingPathComponent("Importing").appendingPathComponent(UUID().uuidString)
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

        for extra in (try? fileManager.contentsOfDirectory(atPath: recording.path)) ?? [] where extra.hasPrefix(".") {   // like the network receive
            try? fileManager.removeItem(at: recording.appendingPathComponent(extra))
        }
        guard Library.media(in: recording) != nil else { throw notRecording }
        let session = unpacked.appendingPathComponent(sessionName(file))     // the recording's folder name in the package: the session
        do {
            if recording.standardizedFileURL != session.standardizedFileURL { try fileManager.moveItem(at: recording, to: session) }
            return try Library.newMemory(title: session.lastPathComponent, recordings: [(session, false)])
        } catch {
            throw Failure(message: "Could not add “\(name)”: \(error.localizedDescription)")
        }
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
