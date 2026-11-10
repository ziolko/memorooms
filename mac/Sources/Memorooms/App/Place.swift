// Memory model: places on disk and their place.json.
import Foundation

enum Brand {
    static let name = "Memorooms"
    static let tagline = "Keep the places you've lived in. Walk through them again, years from now."
    /// Places: ~/Library/Application Support/Memorooms/Places/<name> (inside the sandbox container); MEMOROOMS_PLACES=<folder> for tests.
    static let places: URL = ProcessInfo.processInfo.environment["MEMOROOMS_PLACES"].map { URL(fileURLWithPath: $0, isDirectory: true) }
        ?? FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent(name).appendingPathComponent("Places")
    /// Preview state of memories without a working folder on this Mac (a file from someone else; settings, thumbnail): Application Support/Memorooms/Imported/<file>.
    static var imported: URL { places.deletingLastPathComponent().appendingPathComponent("Imported") }
}

/// Memory: a finished splat in the library (file, ~/Movies/Memorooms; file name = name) and working folder dir (recording, run,
/// thumbnail, preview settings: Places/<folder>; a splat from outside the app: Imported/<file>). During processing only the folder.
struct Place: Identifiable, Equatable {
    let dir: URL
    var id: String { file?.path ?? dir.path }                                 // file: copies of one memory share a working folder
    var title: String
    var created: Date
    var file: URL? = nil
    var generated: Date? = nil                                                // splat generation (memorooms.created; tile: recording date)
    var supported = true                                                      // library file with Memorooms metadata (splats from other programs: no)
    var credit: String? = nil                                                 // memorooms.credit from the header (sample, also a copy from someone else)
    var thumbDate: Date? = nil                                                // thumbnail's modification time: a new thumbnail changes the place, so its tile redraws
    var done: Bool { file != nil || Result.find(dir.path) != nil }
    /// Never run: no result and no run log (just added from the iPhone or a file).
    var notStarted: Bool { supported && !done && !FileManager.default.fileExists(atPath: files.runLog) }
    /// Splat: the library file; places from older versions not yet moved - splat/<name>.ply in the folder (Result).
    var splat: String { file?.path ?? Result.find(dir.path) ?? Result.path(dir.path) }
    /// Paths inside the working folder.
    var files: PlaceFiles { PlaceFiles(dir.path) }
    var thumb: URL { URL(fileURLWithPath: files.thumb, isDirectory: false) }
    /// The Zip-NeRF sample the memory was made from (place.json "sample"), otherwise nil.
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

    /// Path of the recording (place.json, otherwise "source" in video.json).
    var video: String? {
        func fromVideoJSON() -> String? { (try? Frames.Video.load(files.videoJSON))?.source }
        let path = PlaceInfo.load(dir)?.video ?? fromVideoJSON()
        return path.map { Paths.relocate($0, placeDir: dir.path) }
    }
}

/// sample: Zip-NeRF sample id; allFrames: all frames are keyframes (samples, photo folders - no picking of the sharpest, Masks.allFrames).
struct PlaceInfo: Codable {
    var title: String; let video: String; let created: Date; var sample: String? = nil; var allFrames: Bool? = nil
    /// <dir>/place.json, nil when missing or unreadable.
    static func load(_ dir: URL) -> PlaceInfo? { load(dir.path) }
    static func load(_ placeDir: String) -> PlaceInfo? {
        (try? Data(contentsOf: URL(fileURLWithPath: PlaceFiles(placeDir).placeJSON))).flatMap { try? JSONDecoder().decode(PlaceInfo.self, from: $0) }
    }
}
