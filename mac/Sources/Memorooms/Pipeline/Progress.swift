// Inter-process communication: only through dedicated files, never through logs or stdout (those are for humans only
// and may contain anything):
// - step process -> run: <place>/.steps/<step>.json - a separate file per step (path in MEMOROOMS_STEP_FILE, set by Pipeline): step
//   progress and error message (Progress); kept after the run (last state of the step);
// - run -> window: <place>/status.json (RunStatus): run state, step states and times, progress of the current step, error.
// Each file has exactly one writing process; writes are always atomic (temporary file + swap), so a reader never sees half a file.
import Foundation

/// Step progress and error (step process). Without MEMOROOMS_STEP_FILE (command line) it does nothing.
enum Progress {
    struct Step: Codable { var progress: Double? = nil; var error: String? = nil }
    static let file = ProcessInfo.processInfo.environment["MEMOROOMS_STEP_FILE"]
    private static let lock = NSLock()
    nonisolated(unsafe) private static var state = Step(), lastWrite = Date.distantPast
    /// Fraction 0...1 of the current step (written at most every 0.25 s, the end always).
    static func report(_ fraction: Double) {
        guard let file else { return }
        lock.withLock {
            state.progress = min(max(fraction, 0), 1)
            guard state.progress == 1 || Date().timeIntervalSince(lastWrite) > 0.25 else { return }
            lastWrite = Date(); write(state, file)
        }
    }
    /// Step error message (main.swift on an exception), for the window: Details › Problem.
    static func fail(_ message: String) {
        guard let file else { return }
        lock.withLock { state.error = message; write(state, file) }
    }
    /// nil if the file is missing or invalid.
    static func read(_ path: String) -> Step? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else { return nil }
        return try? JSONDecoder().decode(Step.self, from: data)
    }
    private static func write(_ step: Step, _ path: String) {
        do { try JSONEncoder().encode(step).write(to: URL(fileURLWithPath: path), options: .atomic) } catch {
            logError("could not write the step file \(path) (the window won't see this step's progress or error): \(error)")
        }
    }
}

/// Run state in <place>/status.json: written only by Pipeline.run, read by the window (Job, RunReport). Times of finished steps carry over to later
/// runs (resuming skips them). pid: the run process - the window ignores a file from a previous run until the new one overwrites it.
struct RunStatus: Codable {
    enum State: String, Codable { case running, done, skipped, failed, stopped }
    struct Step: Codable { var state: State; var seconds: Double? = nil }
    var pid: Int32 = 0
    var state = State.running
    var step: String? = nil                                                   // current, interrupted or failed step
    var progress = 0.0                                                        // fraction of the current step
    var steps = [String: Step]()                                             // keyed by Pipeline.Step.rawValue
    var code: Int32? = nil, signal: Int32? = nil, message: String? = nil       // failed step: exit code or signal, step message
    var again: String? = nil                                                  // the step that sent the run back for a second pass (mirrors)
    var lowDisk: Int64? = nil                                                 // failed for lack of disk space: the bytes free then (Pipeline.MIN_FREE)
    /// State of a step (steps keyed by its rawValue).
    subscript(step: Pipeline.Step) -> Step? {
        get { steps[step.rawValue] }
        set { steps[step.rawValue] = newValue }
    }
    /// The step named by `step`, nil when none or unknown.
    var currentStep: Pipeline.Step? { step.flatMap(Pipeline.Step.init(rawValue:)) }
    static func load(_ placeDir: String) -> RunStatus? {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: PlaceFiles(placeDir).statusJSON)) else { return nil }
        return try? JSONDecoder().decode(RunStatus.self, from: data)
    }
    func save(_ placeDir: String) {
        let path = PlaceFiles(placeDir).statusJSON
        do { try JSONEncoder().encode(self).write(to: URL(fileURLWithPath: path), options: .atomic) } catch {
            logError("could not write \(path) (the window won't see the run state): \(error)")
        }
    }
}

/// Resources: embedded kernels (EmbedKernels plugin); models outside the program for now: environment variable, then the current directory (project root), then the source tree
/// of this file (window launched from Finder / any directory).
enum Paths {
    /// The real home directory (in the sandbox homeDirectoryForCurrentUser is the app container).
    static let home: URL = {
        if let user = getpwuid(getuid()), let dir = String(validatingCString: user.pointee.pw_dir) { return URL(fileURLWithPath: dir) }
        return FileManager.default.homeDirectoryForCurrentUser
    }()
    /// A path saved in place.json / video.json, but the place folder has moved (e.g. Application Support moved into the sandbox
    /// container): the same path relative to the place folder.
    static func relocate(_ path: String, placeDir: String) -> String {
        if FileManager.default.fileExists(atPath: path) { return path }
        // ".../old/location/<place folder name>/rest" -> "<placeDir>/rest"
        let placeFolder = "/" + (placeDir as NSString).lastPathComponent + "/"
        guard let match = path.range(of: placeFolder, options: .backwards) else { return path }
        let relocated = placeDir + "/" + path[match.upperBound...]
        return FileManager.default.fileExists(atPath: relocated) ? relocated : path
    }
    /// Project root: this file is <root>/mac/Sources/Memorooms/Progress.swift.
    /// Repository root, from this file's location: <root>/mac/Sources/Memorooms/Pipeline/Progress.swift.
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent().path
    static func find(_ envVariable: String, _ relativePath: String) -> String {
        if let value = ProcessInfo.processInfo.environment[envVariable] { return value }
        let inCurrentDir = FileManager.default.currentDirectoryPath + "/" + relativePath
        return FileManager.default.fileExists(atPath: inCurrentDir) ? inCurrentDir : root + "/" + relativePath
    }
    /// Models: MEMOROOMS_MODELS, the project directory (development version, if it exists), otherwise ~/Library/Application Support/Memorooms/Models
    /// (downloaded on the first run, ModelStore.swift).
    static var models: String {
        let projectModels = find("MEMOROOMS_MODELS", "mac/models")
        if ProcessInfo.processInfo.environment["MEMOROOMS_MODELS"] != nil || FileManager.default.fileExists(atPath: projectModels) { return projectModels }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Memorooms/Models").path
    }
    /// Kernel source Kernels/<name>.metal: embedded in the program; MEMOROOMS_KERNELS=<directory> - from files (experiments without rebuilding).
    static func kernel(_ name: String) throws -> String {
        if let dir = ProcessInfo.processInfo.environment["MEMOROOMS_KERNELS"] { return try String(contentsOfFile: "\(dir)/\(name).metal", encoding: .utf8) }
        guard let source = EmbeddedKernels.files[name] else { throw Fail("no embedded kernel \(name)") }
        return source
    }
}
