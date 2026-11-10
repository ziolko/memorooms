// The whole pipeline in one program: steps in order, each as a separate child process (the same executable with the
// step name - after a step all its memory, including CoreML models, goes back to the system), a <D>/.done_<step> marker after a successful
// step (a rerun skips finished ones), log <D>/run.log (for humans). State for the window: <D>/status.json (RunStatus, Progress.swift).
import Foundation

enum Pipeline {
    /// One processing run at a time: a flock lock on a file next to the places folder - shared by all copies of the app (development,
    /// TestFlight: the same container) and windows; released by the system when the run process ends (also when interrupted).
    static var lockPath: String { Brand.places.deletingLastPathComponent().appendingPathComponent("pipeline.lock").path }
    /// Whether any processing is in progress (lock taken).
    static func busy() -> Bool {
        try? FileManager.default.createDirectory(at: Brand.places.deletingLastPathComponent(), withIntermediateDirectories: true)
        let fd = open(lockPath, O_CREAT | O_RDWR, 0o644); guard fd >= 0 else { return false }
        defer { close(fd) }
        if flock(fd, LOCK_EX | LOCK_NB) == 0 { flock(fd, LOCK_UN); return false }
        return true
    }

    static func run(src: String, D: String) throws {
        try FileManager.default.createDirectory(atPath: D, withIntermediateDirectories: true)
        let lock = open(lockPath, O_CREAT | O_RDWR, 0o644)                    // held until the process ends (descriptor not closed)
        guard lock >= 0, flock(lock, LOCK_EX | LOCK_NB) == 0 else { throw Fail("another processing run is in progress (\(lockPath))") }
        // second lock in the place folder: one run per folder also between the app (container) and the command line (different global lock)
        let placeLock = open("\(D)/.pipeline.lock", O_CREAT | O_RDWR, 0o644)
        guard placeLock >= 0, flock(placeLock, LOCK_EX | LOCK_NB) == 0 else { throw Fail("this place is already being processed (\(D))") }
        let logPath = "\(D)/run.log", outPath = "\(D)/output.log"              // run.log: step markers; output.log: all output (for the window: details)
        func append(_ path: String, _ data: Data) {
            if let file = FileHandle(forWritingAtPath: path) {
                file.seekToEndOfFile(); file.write(data); try? file.close()
            } else {
                FileManager.default.createFile(atPath: path, contents: data)
            }
        }
        func log(_ message: String) {
            let timeFormat = DateFormatter(); timeFormat.dateFormat = "HH:mm:ss"
            let line = "\(timeFormat.string(from: Date())) \(message)\n"
            print(line, terminator: "")
            append(logPath, Data(line.utf8)); append(outPath, Data(line.utf8))
        }
        // (marker name, step command arguments)
        let steps: [(String, [String])] = [
            ("sample", ["sample", D]),                                          // Zip-NeRF sample video (only places with "sample" in place.json; Samples.swift)
            ("models", ["models"]),                                             // download models (only when missing; no marker - models are shared between places)
            ("frames", ["frames", src, D]), ("masks", ["masks", D]), ("colmap", ["colmap", D]), ("scale", ["scale", D]), ("session", ["session", D]),
            ("depth", ["depth", D]), ("split", ["split", D]), ("depth_cons", ["depth-cons", D]), ("init", ["init", D]), ("train", ["train", D]),   // init: splat/init.ply, train: splat/splat.ply (init.ply deleted)
        ]
        // state for the window: times of steps done in previous runs are kept, the rest starts over
        var status = RunStatus.load(D) ?? RunStatus()
        status.steps = status.steps.filter { $0.value.state == .done }
        status.pid = getpid(); status.state = .running; status.step = nil; status.progress = 0
        status.code = nil; status.signal = nil; status.message = nil
        status.save(D)
        let stepsDir = "\(D)/.steps"                                          // file of each step: <D>/.steps/<step>.json (Progress.swift)
        try? FileManager.default.createDirectory(atPath: stepsDir, withIntermediateDirectories: true)
        // stopping (Pause, quitting the app: SIGTERM): the current step is stopped too, log entry, exit; finished steps are kept
        // (markers), so a rerun starts the interrupted step over
        var current: (process: Process, name: String)? = nil, stopping = false   // the running step process
        let stateLock = NSLock()                                              // protects current, stopping and status (signal thread, progress thread)
        /// Changes status under the lock and saves it to status.json.
        func update(_ change: (inout RunStatus) -> Void) { stateLock.withLock { change(&status); status.save(D) } }
        signal(SIGTERM, SIG_IGN)                                              // SIGTERM is handled by the dispatch source below instead
        let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
        termSource.setEventHandler {
            let interrupted = stateLock.withLock { stopping = true; return current }
            if let (process, name) = interrupted {
                if process.isRunning { process.terminate(); process.waitUntilExit() }
                log("INTERRUPTED: step \(name) (stopped)")
            } else {
                log("INTERRUPTED (stopped)")
            }
            update { s in
                s.state = .stopped
                if let name = interrupted?.name { s.step = name; s.steps[name] = .init(state: .stopped) }
            }
            exit(143)
        }
        termSource.resume()
        // step process (name: step in status.json); its output (for humans) is passed through and appended to output.log; the step's progress
        // and error go from its own .steps/<step>.json file to status.json. One process - one file: each step writes only its own, the run
        // only status.json; the file from a previous attempt of this step (the process is no longer alive - locks) is deleted before start
        func runStep(_ name: String, _ arguments: [String]) throws {
            let process = Process()
            process.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
            process.arguments = arguments
            let stepFile = "\(stepsDir)/\(name).json"
            try? FileManager.default.removeItem(atPath: stepFile)
            var env = ProcessInfo.processInfo.environment; env["LIVESPLAT_STEP_FILE"] = stepFile; process.environment = env
            let pipe = Pipe(); process.standardOutput = pipe; process.standardError = pipe
            // output thread: passes the step's output through to stdout and appends whole lines to output.log
            let outputDone = DispatchSemaphore(value: 0), output = pipe.fileHandleForReading
            let outputThread = Thread {
                var pending = Data()                                          // received output not yet written to output.log
                while true {
                    let chunk = output.availableData; if chunk.isEmpty { break }   // empty: the step closed its output
                    FileHandle.standardOutput.write(chunk); pending.append(chunk)
                    if let lastNewline = pending.lastIndex(of: UInt8(ascii: "\n")) {
                        let completeLines = pending.startIndex...lastNewline
                        append(outPath, Data(pending[completeLines])); pending.removeSubrange(completeLines)
                    }
                }
                if !pending.isEmpty { append(outPath, pending) }
                outputDone.signal()
            }
            try process.run(); stateLock.withLock { current = (process, name) }; outputThread.start()
            let progressDone = DispatchSemaphore(value: 0)
            let progressThread = Thread {                                     // step progress: .steps/<step>.json -> status.json (every 0.5 s)
                while process.isRunning {
                    if let progress = Progress.read(stepFile)?.progress {
                        update { s in if s.step == name && s.progress != progress { s.progress = progress } }   // only this step
                    }
                    Thread.sleep(forTimeInterval: 0.5)
                }
                progressDone.signal()
            }
            progressThread.start()
            process.waitUntilExit(); outputDone.wait(); progressDone.wait()   // progress thread finished before the next step starts
            stateLock.withLock { current = nil }
            if stateLock.withLock({ stopping }) { Thread.sleep(forTimeInterval: 60) }   // stopping: the SIGTERM handler does the exit (without “ERROR”)
            let killedBySignal = process.terminationReason == .uncaughtSignal
            if killedBySignal || process.terminationStatus != 0 {
                let exitValue = process.terminationStatus                     // signal number or exit code
                let message = Progress.read(stepFile)?.error
                update { s in
                    s.state = .failed; s.step = name; s.steps[name] = .init(state: .failed); s.message = message
                    if killedBySignal { s.signal = exitValue } else { s.code = exitValue }
                }
                let failure = killedBySignal ? "interrupted (signal \(exitValue))" : "exited with code \(exitValue)"
                log("ERROR: step \(arguments[0]) \(failure)")
                throw Fail("step \(arguments[0]) \(failure)")
            }
        }
        log("== livesplat \(src) -> \(D)")
        // places written by earlier versions (initial splat in session/init, which is not read): redo init if training has not finished yet
        let fm = FileManager.default
        if fm.fileExists(atPath: "\(D)/.done_init"), !fm.fileExists(atPath: "\(D)/.done_train"), !fm.fileExists(atPath: "\(D)/splat/init.ply") {
            try? fm.removeItem(atPath: "\(D)/.done_init")
        }
        for (name, arguments) in steps {
            let doneMarker = "\(D)/.done_\(name)"
            if name == "sample" && Samples.of(D) == nil { continue }            // regular place: no sample step
            let alreadyDone = name == "models" ? ModelStore.ready : FileManager.default.fileExists(atPath: doneMarker)
            if alreadyDone {
                log("skipped (done): \(name)")
                update { s in if s.steps[name]?.state != .done { s.steps[name] = .init(state: .skipped) } }   // done earlier: the time is kept
                continue
            }
            log("START \(name)"); let t0 = Date()
            update { s in s.step = name; s.progress = 0; s.steps[name] = .init(state: .running) }
            try runStep(name, arguments)
            if name != "models" { FileManager.default.createFile(atPath: doneMarker, contents: nil) }
            let secs = Date().timeIntervalSince(t0)
            update { s in s.progress = 1; s.steps[name] = .init(state: .done, seconds: secs) }
            log(String(format: "OK %@ (%.0f s)", name, secs))
            let freed = Cleanup.run(D)
            if freed > 0 { log(String(format: "cleanup: %.2f GB", Double(freed) / 1e9)) }
        }
        update { s in s.state = .done; s.step = nil }
        log("END: \(Library.file(for: D)?.path ?? Result.path(D))")
    }
}

/// Place cleanup: intermediate data is deleted once all steps that read it are finished (the <D>/.done_<step> marker
/// of the last of them) - an interrupted run always has the data it needs to finish. After training these remain: splat/splat.ply, session/index.json
/// (poses: start and walk), video.json, place.json, thumbnail, logs, capture/ (the iPhone recording). LIVESPLAT_KEEP=1: no cleanup
/// (for rerunning individual steps while working on the pipeline).
enum Cleanup {
    /// (step after which the data is no longer needed, paths relative to <D>)
    static let rules: [(String, [String])] = [
        ("colmap", ["colmap/database.db", "colmap/database.db-shm", "colmap/database.db-wal", "colmap/sparse", "colmap/images", "colmap/masks", "colmap/log.txt"]),
        ("session", ["colmap/model", "colmap/points_colmap.json", "masks"]),
        ("depth_cons", ["session/depth/da3p", "session/points.json"]),
        ("train", ["video", "session/frames", "session/tex", "session/masks", "session/depth", "session/init", "splat/train.json", "splat/gainmap.f32"]),
    ]

    /// Deletes unneeded data; returns the number of bytes freed. Also: moves the training result (and old splat.ply, splat_10000.ply) to the library.
    @discardableResult static func run(_ D: String) -> Int64 {
        let fm = FileManager.default
        if fm.fileExists(atPath: "\(D)/.done_train"), Result.find(D) != nil {   // finished result -> library ~/Movies/Memorooms (Library.publish)
            do { if let u = try Library.publish(D: D) { print("in library: \(u.path)") } } catch { print("ERROR: moving to library: \(error)") }
        }
        if ProcessInfo.processInfo.environment["LIVESPLAT_KEEP"] == "1" { return 0 }
        var freed: Int64 = 0
        for (step, paths) in rules where fm.fileExists(atPath: "\(D)/.done_\(step)") {
            for relative in paths where fm.fileExists(atPath: "\(D)/\(relative)") {
                let path = "\(D)/\(relative)", bytes = size(path)
                if (try? fm.removeItem(atPath: path)) != nil { freed += bytes }
            }
        }
        return freed
    }

    static func size(_ path: String) -> Int64 {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue { return (try? fm.attributesOfItem(atPath: path)[.size] as? Int64) ?? 0 }
        // directory: sum of the regular files inside, recursively
        var total: Int64 = 0
        let files = fm.enumerator(atPath: path)?.compactMap({ $0 as? String }) ?? []
        for file in files {
            guard let attrs = try? fm.attributesOfItem(atPath: "\(path)/\(file)"), attrs[.type] as? FileAttributeType == .typeRegular else { continue }
            total += (attrs[.size] as? Int64) ?? 0
        }
        return total
    }
}

/// Result file: <D>/splat/<place name>.ply - name as in the window (title from place.json, otherwise the folder name), "/" and ":" -> "-".
enum Result {
    static func name(_ D: String) -> String {
        let placeJSON = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/place.json")))) as? [String: Any]
        let title = (placeJSON?["title"] as? String)?.trimmingCharacters(in: .whitespaces) ?? ""
        let displayName = title.isEmpty ? URL(fileURLWithPath: D).lastPathComponent : title
        let fileName = displayName.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        return fileName == "init" ? "init place" : fileName                    // init.ply = initial splat
    }
    static func path(_ D: String) -> String { "\(D)/splat/\(name(D)).ply" }
    /// Existing result: <name>.ply, otherwise the only other .ply in splat/ besides init.ply (old names: splat.ply, splat_10000.ply; a result
    /// saved under the name from before a rename during the run) - Cleanup.run renames it to <name>.ply.
    static func find(_ D: String) -> String? {
        if FileManager.default.fileExists(atPath: path(D)) { return path(D) }
        let splatFiles = (try? FileManager.default.contentsOfDirectory(atPath: "\(D)/splat")) ?? []
        let otherPlys = splatFiles.filter { $0.hasSuffix(".ply") && $0 != "init.ply" }.sorted()
        return otherPlys.first.map { "\(D)/splat/\($0)" }
    }
}
