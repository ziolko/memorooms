// Memory model: places on disk and their place.json.
import AppKit

enum Brand {
    static let name = "Memorooms"
    static let tagline = "Keep the places you've lived in. Walk through them again, years from now."
    /// The community: questions, ideas and feedback (Help › Join Discord…; the same invite as the website and README).
    static let discord = URL(string: "https://discord.gg/a78rTbx2T")!
    /// Places: ~/Library/Application Support/Memorooms/Places/<name> (inside the sandbox container); MEMOROOMS_PLACES=<folder> for tests.
    static let places: URL = ProcessInfo.processInfo.environment["MEMOROOMS_PLACES"].map { URL(fileURLWithPath: $0, isDirectory: true) }
        ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent(name).appendingPathComponent("Places")
    /// Preview state of memories without a working folder on this Mac (a file from someone else; settings, thumbnail): Application Support/Memorooms/Imported/<file>.
    static var imported: URL { places.deletingLastPathComponent().appendingPathComponent("Imported") }
}

/// Memory: its folder in the library (package: ~/Movies/Memorooms/<name>/ - recordings, <name>.ply; Library.swift) and working folder dir
/// (run, thumbnail, preview settings: Places/<id>; a splat from outside the app: Imported/<file>). file: the splat, once made.
struct Place: Identifiable, Equatable {
    let dir: URL
    var id: String { package?.path ?? file?.path ?? dir.path }                // package / file: copies of one memory share a working folder
    var title: String
    var created: Date
    var file: URL? = nil
    var package: URL? = nil                                                   // nil: a plain .ply from another program
    var recordings = [String]()                                               // its recordings now (folder names in the package, Library.recordings)
    var built: [String]? = nil                                                // what its splat was made from (header memorooms.recordings)
    var generated: Date? = nil                                                // splat generation (memorooms.created; tile: recording date)
    var supported = true                                                      // library file with Memorooms metadata (splats from other programs: no)
    var credit: String? = nil                                                 // memorooms.credit from the header (sample, also a copy from someone else)
    var thumbDate: Date? = nil                                                // thumbnail's modification time: a new thumbnail changes the place, so its tile redraws
    var done: Bool { file != nil || Result.find(dir.path) != nil }
    /// Never run: no result and no run log (just added from the iPhone or a file).
    var notStarted: Bool { supported && !done && !FileManager.default.fileExists(atPath: files.runLog) }
    /// To be made again: its recordings differ from those its splat was made from (added in the app - AppModel.combine - or in Finder);
    /// the old splat stays until the new one replaces it.
    var remaking: Bool {
        guard file != nil, package != nil, let built, !recordings.isEmpty else { return false }
        return dir.deletingLastPathComponent().standardizedFileURL == Brand.places.standardizedFileURL   // its own working folder (not a copy's state)
            && Set(built) != Set(recordings)
    }
    /// Splat: the library file; places from older versions not yet moved - splat/<name>.ply in the folder (Result).
    var splat: String { file?.path ?? Result.find(dir.path) ?? Result.path(dir.path) }
    /// Paths inside the working folder.
    var files: PlaceFiles { PlaceFiles(dir.path) }
    var thumb: URL { URL(fileURLWithPath: files.thumb, isDirectory: false) }
    /// The sample the memory was made from (place.json "sample"), otherwise nil.
    var sample: Samples.Item? { Samples.of(dir.path) }
    /// Memory from a sample (working folder with "sample" or a file with memorooms.credit) - not the user's own recording.
    var isSample: Bool { credit != nil || sample != nil }
    /// Horizontal field of view of the video (°) from the lens measured by COLMAP (video.json after step 3); before that nil (only an assumed 95° exists).
    var fieldOfView: Double? {
        let files = self.files
        guard FileManager.default.fileExists(atPath: files.marker(.colmap)),
              let video = try? Frames.Video.load(files.videoJSON), video.f > 0 else { return nil }
        return 2 * atan(Double(video.width) / 2 / video.f) * 180 / .pi
    }
    /// Video not from the 0.5× lens (angle < 80°; iPhone ultra wide ~95-100°, main 1× ~65°): works, but room coverage is usually weaker.
    var narrowLens: Bool { (fieldOfView ?? 95) < 80 }
    static let narrowNote = "This video was filmed with the 1× camera. It will still work, but the 0.5× camera usually captures more of the room."

    /// A recording can be added to this memory: made here from recordings that are all still on this Mac (Library.media).
    var extendable: Bool {
        package != nil && dir.deletingLastPathComponent().standardizedFileURL == Brand.places.standardizedFileURL && supported && !isSample && !recordings.isEmpty && recordings.count < Recordings.LETTERS.count && recordings.allSatisfy { Library.media(package!, $0) != nil }
    }

    /// Finder: the inside of the memory's folder (recordings, splat); a plain .ply from another program: that file selected.
    func showInFinder() {
        if let package { NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: package.path) }
        else { NSWorkspace.shared.activateFileViewerSelecting([file ?? dir]) }
    }

    /// Path of the (first) recording: in the package, otherwise place.json, otherwise "source" in video.json.
    var video: String? {
        if let package, let first = recordings.first { return Library.media(package, first)?.path }
        func fromVideoJSON() -> String? { (try? Frames.Video.load(files.videoJSON))?.source }
        let path = PlaceInfo.load(dir)?.video ?? fromVideoJSON()
        return path.map { Paths.relocate($0, placeDir: dir.path) }
    }
}

/// The pipeline's input in the working folder (written by the app from the memory's recordings, Library.recordings): video - the first
/// recording, extra - the others (Recordings.swift); sample: sample id (Samples.swift); allFrames: all frames are keyframes (samples, photo
/// folders - no picking of the sharpest, Masks.allFrames); package: the memory's folder in the library.
struct PlaceInfo: Codable {
    var title: String; var video: String; let created: Date; var sample: String? = nil; var allFrames: Bool? = nil
    var extra: [String]? = nil; var package: String? = nil
    /// <dir>/place.json, nil when missing or unreadable.
    static func load(_ dir: URL) -> PlaceInfo? { load(dir.path) }
    static func load(_ placeDir: String) -> PlaceInfo? {
        (try? Data(contentsOf: URL(fileURLWithPath: PlaceFiles(placeDir).placeJSON))).flatMap { try? JSONDecoder().decode(PlaceInfo.self, from: $0) }
    }
}
