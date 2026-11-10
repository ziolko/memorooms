// The whole pipeline (stage3/run.sh) in one program: steps in order, each as a separate child process (the same executable with the
// step name - after a step all its memory, including CoreML models, goes back to the system), a <D>/.done_<step> marker after a successful
// step (a rerun skips finished ones), log <D>/run.log (for humans). State for the window: <D>/status.json (RunStatus, Progress.swift).
import Foundation

enum Pipeline {
    /// One processing run at a time (2026-11-10): a flock lock on a file next to the places folder - shared by all copies of the app (development,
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
        func append(_ path: String, _ d: Data) {
            if let h = FileHandle(forWritingAtPath: path) { h.seekToEndOfFile(); h.write(d); try? h.close() } else { FileManager.default.createFile(atPath: path, contents: d) }
        }
        func log(_ s: String) {
            let f = DateFormatter(); f.dateFormat = "HH:mm:ss"; let line = "\(f.string(from: Date())) \(s)\n"; print(line, terminator: "")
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
        var st = RunStatus.load(D) ?? RunStatus()
        st.steps = st.steps.filter { $0.value.state == .done }
        st.pid = getpid(); st.state = .running; st.step = nil; st.progress = 0; st.code = nil; st.signal = nil; st.message = nil
        st.save(D)
        let stepsDir = "\(D)/.steps"                                          // file of each step: <D>/.steps/<step>.json (Progress.swift)
        try? FileManager.default.createDirectory(atPath: stepsDir, withIntermediateDirectories: true)
        // stopping (Pause, quitting the app: SIGTERM): the current step is stopped too, log entry, exit; finished steps are kept
        // (markers), so a rerun starts the interrupted step over
        var current: (Process, String)? = nil, stopping = false
        let curLock = NSLock()                                                // protects current, stopping and st (signal thread, progress thread)
        func update(_ f: (inout RunStatus) -> Void) { curLock.withLock { f(&st); st.save(D) } }
        signal(SIGTERM, SIG_IGN)
        let term = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
        term.setEventHandler {
            let c = curLock.withLock { stopping = true; return current }
            if let (p, name) = c { if p.isRunning { p.terminate(); p.waitUntilExit() }; log("INTERRUPTED: step \(name) (stopped)") } else { log("INTERRUPTED (stopped)") }
            update { s in s.state = .stopped; if let n = c?.1 { s.step = n; s.steps[n] = .init(state: .stopped) } }
            exit(143)
        }
        term.resume()
        // step process (name: step in status.json); its output (for humans) is passed through and appended to output.log; the step's progress
        // and error go from its own .steps/<step>.json file to status.json. One process - one file: each step writes only its own, the run
        // only status.json; the file from a previous attempt of this step (the process is no longer alive - locks) is deleted before start
        func sub(_ name: String, _ a: [String]) throws {
            let p = Process(); p.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0]); p.arguments = a
            let stepFile = "\(stepsDir)/\(name).json"
            try? FileManager.default.removeItem(atPath: stepFile)
            var env = ProcessInfo.processInfo.environment; env["LIVESPLAT_STEP_FILE"] = stepFile; p.environment = env
            let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
            let done = DispatchSemaphore(value: 0), rd = pipe.fileHandleForReading
            let t = Thread {
                var carry = Data()
                while true {
                    let d = rd.availableData; if d.isEmpty { break }
                    FileHandle.standardOutput.write(d); carry.append(d)
                    if let nl = carry.lastIndex(of: 10) { append(outPath, Data(carry[carry.startIndex...nl])); carry.removeSubrange(carry.startIndex...nl) }
                }
                if !carry.isEmpty { append(outPath, carry) }
                done.signal()
            }
            try p.run(); curLock.withLock { current = (p, name) }; t.start()
            let polled = DispatchSemaphore(value: 0)
            let poll = Thread {                                                // step progress: .steps/<step>.json -> status.json (every 0.5 s)
                while p.isRunning {
                    if let f = Progress.read(stepFile)?.progress { update { s in if s.step == name && s.progress != f { s.progress = f } } }   // only this step
                    Thread.sleep(forTimeInterval: 0.5)
                }
                polled.signal()
            }
            poll.start()
            p.waitUntilExit(); done.wait(); polled.wait()                     // progress thread finished before the next step starts
            curLock.withLock { current = nil }
            if curLock.withLock({ stopping }) { Thread.sleep(forTimeInterval: 60) }   // stopping: the SIGTERM handler does the exit (without “ERROR”)
            if p.terminationReason == .uncaughtSignal || p.terminationStatus != 0 {
                let sig = p.terminationReason == .uncaughtSignal, msg = Progress.read(stepFile)?.error
                update { s in s.state = .failed; s.step = name; s.steps[name] = .init(state: .failed); s.message = msg
                              if sig { s.signal = p.terminationStatus } else { s.code = p.terminationStatus } }
                if sig { log("ERROR: step \(a[0]) interrupted (signal \(p.terminationStatus))"); throw Fail("step \(a[0]) interrupted (signal \(p.terminationStatus))") }
                log("ERROR: step \(a[0]) exited with code \(p.terminationStatus)"); throw Fail("step \(a[0]) exited with code \(p.terminationStatus)")
            }
        }
        log("== livesplat \(src) -> \(D)")
        // places from before 2026-11-09 (initial splat in session/init, no longer read): redo init if training has not finished yet
        let fm = FileManager.default
        if fm.fileExists(atPath: "\(D)/.done_init"), !fm.fileExists(atPath: "\(D)/.done_train"), !fm.fileExists(atPath: "\(D)/splat/init.ply") {
            try? fm.removeItem(atPath: "\(D)/.done_init")
        }
        for (name, a) in steps {
            let mark = "\(D)/.done_\(name)"
            if name == "sample" && Samples.of(D) == nil { continue }            // regular place: no sample step
            if name == "models" ? ModelStore.ready : FileManager.default.fileExists(atPath: mark) {
                log("skipped (done): \(name)")
                update { s in if s.steps[name]?.state != .done { s.steps[name] = .init(state: .skipped) } }   // done earlier: the time is kept
                continue
            }
            log("START \(name)"); let t0 = Date()
            update { s in s.step = name; s.progress = 0; s.steps[name] = .init(state: .running) }
            try sub(name, a)
            if name != "models" { FileManager.default.createFile(atPath: mark, contents: nil) }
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

/// Place cleanup (2026-11-09): intermediate data is deleted once all steps that read it are finished (the <D>/.done_<step> marker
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
            for p in paths where fm.fileExists(atPath: "\(D)/\(p)") {
                let s = size("\(D)/\(p)")
                if (try? fm.removeItem(atPath: "\(D)/\(p)")) != nil { freed += s }
            }
        }
        return freed
    }

    static func size(_ path: String) -> Int64 {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue { return (try? fm.attributesOfItem(atPath: path)[.size] as? Int64) ?? 0 }
        var t: Int64 = 0
        for f in fm.enumerator(atPath: path)?.compactMap({ $0 as? String }) ?? [] {
            if let a = try? fm.attributesOfItem(atPath: "\(path)/\(f)"), a[.type] as? FileAttributeType == .typeRegular { t += (a[.size] as? Int64) ?? 0 }
        }
        return t
    }
}

/// Result file (2026-11-09): <D>/splat/<place name>.ply - name as in the window (title from place.json, otherwise the folder name), "/" and ":" -> "-".
enum Result {
    static func name(_ D: String) -> String {
        let t = ((try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/place.json")))) as? [String: Any])?["title"] as? String
        let n = (t.map { $0.trimmingCharacters(in: .whitespaces) }.flatMap { $0.isEmpty ? nil : $0 } ?? URL(fileURLWithPath: D).lastPathComponent)
            .replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        return n == "init" ? "init place" : n                                  // init.ply = initial splat
    }
    static func path(_ D: String) -> String { "\(D)/splat/\(name(D)).ply" }
    /// Existing result: <name>.ply, otherwise the only other .ply in splat/ besides init.ply (old names: splat.ply, splat_10000.ply; a result
    /// saved under the name from before a rename during the run) - Cleanup.run renames it to <name>.ply.
    static func find(_ D: String) -> String? {
        if FileManager.default.fileExists(atPath: path(D)) { return path(D) }
        let fs = ((try? FileManager.default.contentsOfDirectory(atPath: "\(D)/splat")) ?? []).filter { $0.hasSuffix(".ply") && $0 != "init.ply" }.sorted()
        return fs.first.map { "\(D)/splat/\($0)" }
    }
}
