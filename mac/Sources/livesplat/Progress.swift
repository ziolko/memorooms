// Inter-process communication (2026-11-10): only through dedicated files, never through logs or stdout (those are for humans only
// and may contain anything):
// - step process -> run: <D>/.steps/<step>.json - a separate file per step (path in LIVESPLAT_STEP_FILE, set by Pipeline): step
//   progress and error message (Progress); kept after the run (last state of the step);
// - run -> window: <D>/status.json (RunStatus): run state, step states and times, progress of the current step, error.
// Each file has exactly one writing process; writes are always atomic (temporary file + swap), so a reader never sees half a file.
import Foundation

/// Step progress and error (step process). Without LIVESPLAT_STEP_FILE (command line) it does nothing.
enum Progress {
    struct Step: Codable { var progress: Double? = nil; var error: String? = nil }
    static let file = ProcessInfo.processInfo.environment["LIVESPLAT_STEP_FILE"]
    private static let lock = NSLock()
    nonisolated(unsafe) private static var state = Step(), last = Date.distantPast
    /// Fraction 0...1 of the current step (written at most every 0.25 s, the end always).
    static func report(_ f: Double) {
        guard let file else { return }
        lock.withLock {
            state.progress = min(max(f, 0), 1)
            guard state.progress == 1 || Date().timeIntervalSince(last) > 0.25 else { return }
            last = Date(); write(state, file)
        }
    }
    /// Step error message (main.swift on an exception), for the window: Details › Problem.
    static func fail(_ message: String) {
        guard let file else { return }
        lock.withLock { state.error = message; write(state, file) }
    }
    static func read(_ path: String) -> Step? { (try? Data(contentsOf: URL(fileURLWithPath: path))).flatMap { try? JSONDecoder().decode(Step.self, from: $0) } }
    private static func write(_ s: Step, _ path: String) { try? JSONEncoder().encode(s).write(to: URL(fileURLWithPath: path), options: .atomic) }
}

/// Run state in <D>/status.json: written only by Pipeline.run, read by the window (Job, RunReport). Times of finished steps carry over to later
/// runs (resuming skips them). pid: the run process - the window ignores a file from a previous run until the new one overwrites it.
struct RunStatus: Codable {
    enum State: String, Codable { case running, done, skipped, failed, stopped }
    struct Step: Codable { var state: State; var seconds: Double? = nil }
    var pid: Int32 = 0
    var state = State.running
    var step: String? = nil                                                   // current, interrupted or failed step
    var progress = 0.0                                                        // fraction of the current step
    var steps = [String: Step]()
    var code: Int32? = nil, signal: Int32? = nil, message: String? = nil       // failed step: exit code or signal, step message
    static func path(_ D: String) -> String { "\(D)/status.json" }
    static func load(_ D: String) -> RunStatus? { (try? Data(contentsOf: URL(fileURLWithPath: path(D)))).flatMap { try? JSONDecoder().decode(RunStatus.self, from: $0) } }
    func save(_ D: String) { try? JSONEncoder().encode(self).write(to: URL(fileURLWithPath: RunStatus.path(D)), options: .atomic) }
}

/// Resources: embedded kernels (EmbedKernels plugin); models outside the program for now: environment variable, then the current directory (project root), then the source tree
/// of this file (window launched from Finder / any directory).
enum Paths {
    /// The real home directory (in the sandbox homeDirectoryForCurrentUser is the app container).
    static let home: URL = {
        if let pw = getpwuid(getuid()), let d = String(validatingCString: pw.pointee.pw_dir) { return URL(fileURLWithPath: d) }
        return FileManager.default.homeDirectoryForCurrentUser
    }()
    /// A path saved in place.json / video.json, but the place folder has moved (2026-11-10: the sandbox moves Application Support
    /// into the app container): the same path relative to the place folder D.
    static func relocate(_ p: String, D: String) -> String {
        if FileManager.default.fileExists(atPath: p) { return p }
        let key = "/" + (D as NSString).lastPathComponent + "/"
        guard let r = p.range(of: key, options: .backwards) else { return p }
        let q = D + "/" + p[r.upperBound...]
        return FileManager.default.fileExists(atPath: q) ? q : p
    }
    static let root = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .deletingLastPathComponent().path
    static func find(_ env: String, _ rel: String) -> String {
        if let e = ProcessInfo.processInfo.environment[env] { return e }
        let cwd = FileManager.default.currentDirectoryPath + "/" + rel
        return FileManager.default.fileExists(atPath: cwd) ? cwd : root + "/" + rel
    }
    /// Models: LIVESPLAT_MODELS, the project directory (development version, if it exists), otherwise ~/Library/Application Support/Memorooms/Models
    /// (downloaded on the first run, ModelStore.swift).
    static var models: String {
        let p = find("LIVESPLAT_MODELS", "mac/models")
        if ProcessInfo.processInfo.environment["LIVESPLAT_MODELS"] != nil || FileManager.default.fileExists(atPath: p) { return p }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("Memorooms/Models").path
    }
    /// Kernel source (project, raster, util): embedded in the program; LIVESPLAT_KERNELS=<directory> - from files (experiments without rebuilding).
    static func kernel(_ name: String) throws -> String {
        if let d = ProcessInfo.processInfo.environment["LIVESPLAT_KERNELS"] { return try String(contentsOfFile: "\(d)/\(name).metal", encoding: .utf8) }
        guard let s = EmbeddedKernels.files[name] else { throw Fail("no embedded kernel \(name)") }
        return s
    }
}
