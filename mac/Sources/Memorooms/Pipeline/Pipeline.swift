// The whole pipeline in one program: steps in order, each as a separate child process (the same executable with the
// step name - after a step all its memory, including CoreML models, goes back to the system), a <place>/.done_<step> marker after a successful
// step (a rerun skips finished ones), log <place>/run.log (for humans). State for the window: <place>/status.json (RunStatus, Progress.swift).
// Paths inside the place folder: PlaceFiles.
import Foundation

enum Pipeline {
    /// Free disk space a run needs before each step: a step writes up to several GB (frames, depth maps) and the system's swap needs
    /// room while the largest steps hold many GB in memory.
    static let MIN_FREE: Int64 = 5_000_000_000
    /// Bytes free on the volume of `path` (as the Finder counts it: purgeable space included), nil when unknown.
    static func freeSpace(_ path: String) -> Int64? {
        let values = try? URL(fileURLWithPath: path).resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
        return values?.volumeAvailableCapacityForImportantUsage
    }

    /// One processing run at a time: a flock lock on a file next to the places folder - shared by all copies of the app (development,
    /// TestFlight: the same container) and windows; released by the system when the run process ends (also when interrupted).
    static var lockPath: String { Brand.places.deletingLastPathComponent().appendingPathComponent("pipeline.lock").path }
    /// Whether any processing is in progress (lock taken).
    static func busy() -> Bool {
        try? FileManager.default.createDirectory(at: Brand.places.deletingLastPathComponent(), withIntermediateDirectories: true)
        let fd = open(lockPath, O_CREAT | O_RDWR, 0o644); guard fd >= 0 else { return false }   // no lock file possible: no run can hold it
        defer { close(fd) }
        if flock(fd, LOCK_EX | LOCK_NB) == 0 { flock(fd, LOCK_UN); return false }
        return true
    }

    static func run(recordings: [String], placeDir: String) throws {
        let files = PlaceFiles(placeDir)
        try FileManager.default.createDirectory(atPath: placeDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: Brand.places.deletingLastPathComponent(), withIntermediateDirectories: true)
        let lock = open(lockPath, O_CREAT | O_RDWR, 0o644)                    // held until the process ends (descriptor not closed)
        guard lock >= 0 else { throw Fail("cannot open the processing lock \(lockPath): \(String(cString: strerror(errno)))") }
        guard flock(lock, LOCK_EX | LOCK_NB) == 0 else { throw Fail("another processing run is in progress (\(lockPath))") }
        // second lock in the place folder: one run per folder also between the app (container) and the command line (different global lock)
        let placeLock = open(files.pipelineLock, O_CREAT | O_RDWR, 0o644)
        guard placeLock >= 0 else { throw Fail("cannot open the place lock \(files.pipelineLock): \(String(cString: strerror(errno)))") }
        guard flock(placeLock, LOCK_EX | LOCK_NB) == 0 else { throw Fail("this place is already being processed (\(placeDir))") }
        let logPath = files.runLog, outPath = files.outputLog             // run.log: step markers; output.log: all output (for the window: details)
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
        // step process arguments: sample - the sample video (only places with "sample" in place.json; Samples.swift); models - download
        // models (only when missing; no marker - models are shared between places); init: splat/init.ply, train: splat/<name>.sog (init.ply deleted)
        func arguments(_ step: Step) -> [String] {
            switch step {
            case .models: [step.command]
            case .frames: [step.command, placeDir] + recordings
            default: [step.command, placeDir]
            }
        }
        // state for the window: times of steps done in previous runs are kept, the rest starts over
        var status = RunStatus.load(placeDir) ?? RunStatus()
        status.steps = status.steps.filter { $0.value.state == .done }
        status.pid = getpid(); status.state = .running; status.step = nil; status.progress = 0
        status.code = nil; status.signal = nil; status.message = nil; status.again = nil; status.lowDisk = nil
        status.save(placeDir)
        do { try FileManager.default.createDirectory(atPath: files.stepsDir, withIntermediateDirectories: true) } catch {   // file of each step (Progress.swift)
            logError("could not create \(files.stepsDir) (step progress and errors won't reach the window): \(error)")
        }
        // stopping (Pause, quitting the app: SIGTERM): the current step is stopped too, log entry, exit; finished steps are kept
        // (markers), so a rerun starts the interrupted step over
        var current: (process: Process, step: Step)? = nil, stopping = false   // the running step process
        let stateLock = NSLock()                                              // protects current, stopping and status (signal thread, progress thread)
        /// Changes status under the lock and saves it to status.json.
        func update(_ change: (inout RunStatus) -> Void) { stateLock.withLock { change(&status); status.save(placeDir) } }
        signal(SIGTERM, SIG_IGN)                                              // SIGTERM is handled by the dispatch source below instead
        let termSource = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
        termSource.setEventHandler {
            let interrupted = stateLock.withLock { stopping = true; return current }
            if let (process, step) = interrupted {
                if process.isRunning { process.terminate(); process.waitUntilExit() }
                log("INTERRUPTED: step \(step.rawValue) (stopped)")
            } else {
                log("INTERRUPTED (stopped)")
            }
            update { s in
                s.state = .stopped
                if let step = interrupted?.step { s.step = step.rawValue; s[step] = .init(state: .stopped) }
            }
            exit(143)
        }
        termSource.resume()
        // step process (name: step in status.json); its output (for humans) is passed through and appended to output.log; the step's progress
        // and error go from its own .steps/<step>.json file to status.json. One process - one file: each step writes only its own, the run
        // only status.json; the file from a previous attempt of this step (the process is no longer alive - locks) is deleted before start
        func runStep(_ step: Step, _ arguments: [String]) throws {
            // a full disk: the step can't write, and the system can't grow its swap (it then kills the largest process - signal 9)
            if let free = Pipeline.freeSpace(placeDir), free < Pipeline.MIN_FREE {
                update { s in s.state = .failed; s.step = step.rawValue; s[step] = .init(state: .failed); s.lowDisk = free }
                log(String(format: "ERROR: not enough free disk space for step %@: %.1f GB free, at least %.0f GB needed", arguments[0], Double(free) / 1e9, Double(Pipeline.MIN_FREE) / 1e9))
                throw Fail("not enough free disk space")
            }
            let process = Process()
            process.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
            process.arguments = arguments
            let stepFile = files.stepFile(step)
            try? FileManager.default.removeItem(atPath: stepFile)
            var env = ProcessInfo.processInfo.environment; env["MEMOROOMS_STEP_FILE"] = stepFile; process.environment = env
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
            try process.run(); stateLock.withLock { current = (process, step) }; outputThread.start()
            let progressDone = DispatchSemaphore(value: 0)
            let progressThread = Thread {                                     // step progress: .steps/<step>.json -> status.json (every 0.5 s)
                while process.isRunning {
                    if let progress = Progress.read(stepFile)?.progress {
                        update { s in if s.step == step.rawValue && s.progress != progress { s.progress = progress } }   // only this step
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
                let free = Pipeline.freeSpace(placeDir), lowDisk = free.map { $0 < Pipeline.MIN_FREE } ?? false   // likely why it failed
                update { s in
                    s.state = .failed; s.step = step.rawValue; s[step] = .init(state: .failed); s.message = message
                    if killedBySignal { s.signal = exitValue } else { s.code = exitValue }
                    if lowDisk { s.lowDisk = free }
                }
                if lowDisk, let free { log(String(format: "disk almost full: %.1f GB free", Double(free) / 1e9)) }
                let failure = killedBySignal ? "interrupted (signal \(exitValue))" : "exited with code \(exitValue)"
                log("ERROR: step \(arguments[0]) \(failure)")
                throw Fail("step \(arguments[0]) \(failure)")
            }
        }
        log("== Memorooms \(recordings.joined(separator: " + ")) -> \(placeDir)")
        // places written by earlier versions (initial splat in session/init, which is not read): redo init if training has not finished yet
        let fm = FileManager.default
        if fm.fileExists(atPath: files.marker(.initSplat)), !fm.fileExists(atPath: files.marker(.train)), !fm.fileExists(atPath: files.initPLY) {
            try? fm.removeItem(atPath: files.marker(.initSplat))
        }
        // the result is gone (its splat deleted from the memory's folder) while training is marked done: everything starts over - the
        // intermediate data of finished steps was cleaned up after them, so no finished step can be reused
        if fm.fileExists(atPath: files.marker(.train)), Library.file(for: placeDir) == nil, Result.find(placeDir) == nil {
            for step in Step.allCases { try? fm.removeItem(atPath: files.marker(step)) }
            update { s in s.steps = [:] }                                       // nor the steps of earlier runs shown as done in the window
            log("no splat although training finished (deleted): starting over")
        }
        // steps of some places only: sample (sample memories)
        func applies(_ step: Step) -> Bool { step != .sample || Samples.of(placeDir) != nil }
        // a step may send the run back (mirrors: deletes the markers of colmap .. split for a second pass): the steps start over, finished
        // ones are skipped
        var restart = true
        while restart {
        restart = false
        for step in Step.allCases {
            let doneMarker = files.marker(step)
            if !applies(step) { continue }
            let alreadyDone = step == .models ? ModelStore.ready : FileManager.default.fileExists(atPath: doneMarker)
            if alreadyDone {
                log("skipped (done): \(step.rawValue)")
                update { s in if s[step]?.state != .done { s[step] = .init(state: .skipped) } }   // done earlier: the time is kept
                continue
            }
            log("START \(step.rawValue)"); let t0 = Date()
            update { s in s.step = step.rawValue; s.progress = 0; s[step] = .init(state: .running) }
            try runStep(step, arguments(step))
            let secs = Date().timeIntervalSince(t0)
            if let back = Step.allCases.prefix(while: { $0 != step }).first(where: { applies($0) && $0 != .models && !fm.fileExists(atPath: files.marker($0)) }) {
                update { s in                                                 // the window: the steps of the second pass start over
                    s.progress = 0; s.again = step.rawValue                            // (not shown done from the first pass), and why
                    for again in Step.allCases where applies(again) && again != .models && !fm.fileExists(atPath: files.marker(again)) { s[again] = nil }
                }
                log(String(format: "OK %@ (%.0f s): second pass from %@", step.rawValue, secs, back.rawValue))
                restart = true; break
            }
            if step != .models { FileManager.default.createFile(atPath: doneMarker, contents: nil) }
            update { s in s.progress = 1; s[step] = .init(state: .done, seconds: secs) }
            log(String(format: "OK %@ (%.0f s)", step.rawValue, secs))
            let freed = Cleanup.run(placeDir)
            if freed > 0 { log(String(format: "cleanup: %.2f GB", Double(freed) / 1e9)) }
        }
        }
        update { s in s.state = .done; s.step = nil }
        log("END: \(Library.file(for: placeDir)?.path ?? Result.path(placeDir))")
    }
}

/// Place cleanup: intermediate data is deleted once all steps that read it are finished (the <place>/.done_<step> marker
/// of the last of them) - an interrupted run always has the data it needs to finish. After training these remain: splat/splat.ply, session/index.json
/// (poses: start and walk), video.json, place.json, thumbnail, logs, capture/ (the iPhone recording). MEMOROOMS_KEEP=1: no cleanup
/// (for rerunning individual steps while working on the pipeline).
enum Cleanup {
    /// (step after which the data is no longer needed, paths relative to the place folder)
    static let rules: [(Pipeline.Step, [String])] = [
        (.colmap, ["bands", "colmap/database.db", "colmap/database.db-shm", "colmap/database.db-wal", "colmap/sparse", "colmap/images", "colmap/masks", "colmap/log.txt"]),
        (.session, ["colmap/model", "colmap/points_colmap.json"]),
        (.mirrors, ["masks"]),                                                   // keyframe masks: a second pass (mirrors) runs COLMAP again
        (.depthCons, ["session/depth/da3p", "session/points.json", "session/lidar.json", "mirrors/masks"]),
        (.train, ["video", "session/frames", "session/frames_cal", "session/tex", "session/masks", "session/depth", "session/init"]),
    ]

    /// Deletes unneeded data; returns the number of bytes freed. Also: moves the training result to the library (Library.publish).
    @discardableResult static func run(_ placeDir: String) -> Int64 {
        let fm = FileManager.default, files = PlaceFiles(placeDir)
        if fm.fileExists(atPath: files.marker(.train)), Result.find(placeDir) != nil {   // finished result -> library ~/Movies/Memorooms (Library.publish)
            do { if let u = try Library.publish(placeDir: placeDir) { print("in library: \(u.path)") } } catch { print("ERROR: moving to library: \(error)") }
        }
        if ProcessInfo.processInfo.environment["MEMOROOMS_KEEP"] == "1" { return 0 }
        var freed: Int64 = 0
        for (step, paths) in rules where fm.fileExists(atPath: files.marker(step)) {
            for relative in paths where fm.fileExists(atPath: files.path(relative)) {
                let path = files.path(relative), bytes = size(path)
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

/// Result file: <place>/splat/<place name>.sog - name as in the window (title from place.json, otherwise the folder name), "/" and ":" -> "-".
enum Result {
    static func name(_ placeDir: String) -> String {
        let title = PlaceInfo.load(placeDir)?.title.trimmingCharacters(in: .whitespaces) ?? ""
        let displayName = title.isEmpty ? URL(fileURLWithPath: placeDir).lastPathComponent : title
        let fileName = displayName.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        return fileName == "init" ? "init place" : fileName                    // init.ply = initial splat
    }
    static func path(_ placeDir: String) -> String { "\(PlaceFiles(placeDir).splatDir)/\(name(placeDir)).sog" }
    /// Existing result: <name>.sog, otherwise another .sog in splat/ (saved under the name from before a rename during the run), otherwise
    /// a .ply besides init.ply (a command line run with a step count: splat_<steps>.ply; results of older versions) - Library.publish
    /// takes either.
    static func find(_ placeDir: String) -> String? {
        if FileManager.default.fileExists(atPath: path(placeDir)) { return path(placeDir) }
        let splatDir = PlaceFiles(placeDir).splatDir
        let splatFiles = ((try? FileManager.default.contentsOfDirectory(atPath: splatDir)) ?? []).sorted()
        let other = splatFiles.first { $0.hasSuffix(".sog") } ?? splatFiles.first { $0.hasSuffix(".ply") && $0 != "init.ply" }
        return other.map { "\(splatDir)/\($0)" }
    }
}
