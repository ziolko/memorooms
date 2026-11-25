// Running the pipeline as a child process and tracking its progress.
import Foundation
import SwiftUI

/// Pipeline run in a child process: steps, progress, log.
@MainActor final class Job: ObservableObject {
    enum State { case pending, running, done, skipped, failed }
    struct Step: Identifiable { let id: Pipeline.Step; var weight: Double; var state = State.pending; var frac = 0.0 }
    /// User-visible stage: name, description, symbol, pipeline steps.
    struct Stage { let title: String; let detail: String; let symbol: String; let steps: [Pipeline.Step] }
    /// Why the run isn't going: a failed step, stopped, or a failure outside the steps.
    enum Failure: Equatable { case step(Pipeline.Step), lowDisk(free: Int64), stopped, notStarted, unknown }   // notStarted: never run (e.g. just received from the iPhone)
    // weights = typical step time on a Max chip (s; colmap: GPU SIFT + our mapper) - for stage progress and time remaining
    static let plan: [(Pipeline.Step, Double)] = [(.sample, 60), (.models, 120), (.frames, 10), (.masks, 75), (.colmap, 250), (.scale, 3), (.session, 15), (.depth, 300), (.split, 9),
                                                 (.mirrors, 60), (.depthCons, 20), (.photometric, 60), (.initSplat, 105), (.train, 790)]
    // scaling weights to the recording (measured): steps other than training ~ video duration (plan weights for
    // REF_SECONDS s of video), training ~ number of steps (Trainer.steps from the frame count; ~KEYS_PER_SECOND keyframes per second of video)
    static let REF_SECONDS = 140.0, KEYS_PER_SECOND = 9.0, TRAIN_STEP_SECONDS = 0.07
    /// Typical step times for a recording (s): seconds - video duration, frames - training frames (nil: from the video duration).
    static func weights(seconds: Double, frames: Int? = nil) -> [Pipeline.Step: Double] {
        let frameCount = frames ?? Int(seconds * KEYS_PER_SECOND)
        var weights = [Pipeline.Step: Double]()
        for (id, base) in plan {
            switch id {
            case .models, .sample: weights[id] = base                       // downloads: independent of the recording
            case .train: weights[id] = Double(Trainer.steps(frames: max(1, frameCount))) * TRAIN_STEP_SECONDS
            default: weights[id] = max(1, base * seconds / REF_SECONDS)
            }
        }
        return weights
    }
    /// Estimated time of the whole run (s, without downloading models).
    static func estimate(seconds: Double, frames: Int? = nil) -> Double {
        let processing = weights(seconds: seconds, frames: frames).filter { $0.key != .models && $0.key != .sample }
        return processing.values.reduce(0, +)
    }
    /// How many times longer than the plan weights the steps take on this Mac, by chip tier (machdep.cpu.brand_string, e.g. "Apple M4 Max").
    /// Base chip: measured on a MacBook Air with 16 GB (New York sample: 75 min); Pro: between the two.
    static let machineFactor: Double = {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var name = [CChar](repeating: 0, count: size + 1)
        sysctlbyname("machdep.cpu.brand_string", &name, &size, nil, 0)
        let chip = String(cString: name)
        if chip.hasSuffix("Max") || chip.hasSuffix("Ultra") { return 1 }
        return chip.hasSuffix("Pro") ? 1.5 : 2.3
    }()
    /// Share of the run's total weight that the typical pace counts for in the time remaining, next to the pace measured in this run.
    static let PRIOR_SHARE = 0.15
    private var seconds: Double? = nil
    /// Step weights for this recording (progress and time remaining); frames: number of training frames, once known (split.json).
    func rescale(seconds s: Double, frames: Int? = nil) {
        guard s > 0 else { return }
        seconds = s; let weights = Job.weights(seconds: s, frames: frames)
        for i in steps.indices { if let weight = weights[steps[i].id] { steps[i].weight = weight } }
    }
    /// Number of the place's training frames (after the split step), otherwise nil.
    static func trainFrames(_ dir: URL) -> Int? {
        let split = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: PlaceFiles(dir.path).splitJSON)))) as? [String: Any]
        return (split?["train"] as? [Any])?.count
    }
    /// The "Getting ready" stage is visible only when models need downloading (step "models" skipped = stage hidden, WorkingView).
    static let stages = [
        Stage(title: "Downloading the sample", detail: "A video made from the Zip-NeRF dataset by Google Research. Not recorded by Memorooms.", symbol: "arrow.down.circle", steps: [.sample]),
        Stage(title: "Getting ready", detail: "Downloading the machine vision models. This is needed just once.", symbol: "arrow.down.circle", steps: [.models]),
        Stage(title: "Watching your video", detail: "Extracting sharp images from your video and masking people.", symbol: "film", steps: [.frames, .masks]),
        Stage(title: "Retracing your steps", detail: "Working out where you stood and where you looked.", symbol: "figure.walk", steps: [.colmap, .scale, .session]),
        Stage(title: "Measuring the room", detail: "Finding how far away every wall and object is.", symbol: "ruler", steps: [.depth, .split, .mirrors, .depthCons]),
        Stage(title: "Rebuilding the room", detail: "Shaping the room in 3D until it looks just like your video.", symbol: "cube.transparent", steps: [.photometric, .initSplat, .train]),
    ]

    @Published var steps = Job.plan.map { Step(id: $0.0, weight: $0.1) }
    @Published var log = [String]()
    @Published var running = false
    @Published var failedStep: Failure? = nil
    @Published var started: Date? = nil
    @Published var now = Date()
    @Published var again: Pipeline.Step? = nil                                // a step sent the run back for a second pass (mirrors): why, for the window
    var dir: URL? = nil
    /// Whether the run is for this place (path comparison: the folder URL may or may not have a trailing “/”, depending on whether the folder already existed).
    func isFor(_ p: Place) -> Bool { dir.map { $0.standardizedFileURL.path == p.dir.standardizedFileURL.path } ?? false }
    var onFinish: ((Bool) -> Void)? = nil
    var afterStop: (() -> Void)? = nil                                       // after the process ends (quitting the app mid-run)
    /// Name of the memory in progress (place.json), for messages.
    var title: String {
        guard let d = dir else { return "this memory" }
        return PlaceInfo.load(d)?.title ?? d.lastPathComponent
    }
    private var proc: Process? = nil
    private var buf = Data()
    private var timer: Timer? = nil
    private var stopping = false

    /// Weighted fraction done of the given steps (0...1): finished steps count fully, the running one by its progress.
    private static func weightedFraction(_ steps: [Step]) -> Double {
        let doneWeight = steps.reduce(0) { $0 + $1.weight * ($1.state == .done || $1.state == .skipped ? 1 : $1.frac) }
        let totalWeight = steps.reduce(0) { $0 + $1.weight }
        return doneWeight / totalWeight
    }
    /// Share of the whole run done (0...1), weighted like the stages (the Dock icon's progress bar).
    var fraction: Double { Job.weightedFraction(steps) }
    var elapsed: Double { started.map { now.timeIntervalSince($0) } ?? 0 }
    /// Time remaining (s): the weight still to do times the pace (seconds per unit of weight). The pace starts at the typical one for this Mac
    /// (machineFactor) and moves to the one measured in this run as work gets done (steps finished before this run are "skipped": not counted).
    /// nil until this run has been measured for a minute and 1 % of the total weight.
    var eta: Double? {
        guard running else { return nil }
        var total = 0.0, done = 0.0, left = 0.0
        for step in steps {
            total += step.weight
            switch step.state {
            case .done: done += step.weight
            case .running: done += step.weight * step.frac; left += step.weight * (1 - step.frac)
            case .pending: left += step.weight
            case .skipped, .failed: break
            }
        }
        guard elapsed > 60, done > 0.01 * total else { return nil }
        let prior = Job.PRIOR_SHARE * total
        return left * (Job.machineFactor * prior + elapsed) / (prior + done)
    }

    func stageFrac(_ stage: Stage) -> Double { Job.weightedFraction(steps.filter { stage.steps.contains($0.id) }) }
    /// Step done: a marker in the place folder; models - shared by all places.
    static func finished(_ id: Pipeline.Step, _ d: URL) -> Bool {
        if notHere(id, d) { return true }                                     // regular place: the sample and base steps don't apply
        return id == .models ? ModelStore.ready : FileManager.default.fileExists(atPath: PlaceFiles(d.path).marker(id))
    }
    /// A step that doesn't occur in this place or leaves no marker (models, sample in a regular place): “skipped”, not “done”.
    static func skippable(_ id: Pipeline.Step, _ d: URL) -> Bool { id == .models || notHere(id, d) }
    /// Steps of some places only: sample (Zip-NeRF samples), base (extending another place).
    static func notHere(_ id: Pipeline.Step, _ d: URL) -> Bool { (id == .sample && Samples.of(d.path) == nil) }

    func stageState(_ stage: Stage) -> State {
        let stageSteps = steps.filter { stage.steps.contains($0.id) }
        if stageSteps.contains(where: { $0.state == .failed }) { return .failed }
        if stageSteps.allSatisfy({ $0.state == .done || $0.state == .skipped }) { return .done }
        if running && stageSteps.contains(where: { $0.state == .running || $0.state == .done || $0.state == .skipped }) { return .running }
        return .pending
    }

    /// What stopping a run costs (the Stop confirmation and the quit prompt): a step has no checkpoints, so the interrupted one starts over.
    static let stopWarning = "You can continue later, but the part in progress will have to be redone from its beginning. Everything finished before it is kept."

    /// Human-friendly error: what happened and what to do.
    var problem: (title: String, advice: String)? {
        guard let f = failedStep else { return nil }
        switch f {
        case .step(.sample): return ("We couldn't download the sample.", "Check your internet connection and try again. What's already downloaded is kept.")
        case .step(.models): return ("We couldn't download what's needed.", "Memorooms downloads its machine vision models the first time it makes a memory. Check your internet connection and try again.")
        case .step(.frames): return ("We couldn't open this video.", "Try another video file, or record a new one with your phone's camera app.")
        case .step(.frames) where dir.map({ Recordings.of($0.path).count > 1 }) ?? false:
            return ("We couldn't join these recordings.", "All recordings have to be made the same way - the same iPhone, lens (0.5× or 1×) and settings - and their videos have to be on this Mac. See Details for what differs.")
        case .step(.colmap) where dir.map({ Recordings.of($0.path).count > 1 }) ?? false:
            return ("The recordings couldn't be joined.", "Film some of the same spots in every recording, so all videos can be placed in one room. See Details for which one didn't fit.")
        case .step(.colmap), .step(.scale), .step(.session):
            return ("We couldn't retrace how you moved.", "This usually means the video moves too fast or the room is too dark. Try recording again: walk slowly, turn gently, and switch on the lights.")
        case .lowDisk(let free):
            return ("Your Mac is running out of space.", String(format: "Making a memory needs at least %.0f GB of free disk space while it runs, and there's %.1f GB now. Free up some space, then continue: everything finished so far is kept.", Double(Pipeline.MIN_FREE) / 1e9, Double(free) / 1e9))
        case .stopped: return ("Stopped.", "You can continue any time. The part that was interrupted is redone, everything finished before it is kept.")
        case .notStarted: return ("Ready to start", "Memorooms turns the video into a 3D memory on this Mac. It takes a while; you can keep using your Mac in the meantime.")
        default: return ("Something went wrong.", "Try again. If it keeps happening, record the room again.")
        }
    }

    /// Demo state (working-screen screenshot without computing): two stages done, the third halfway, 25 min since start.
    /// mirror: the second pass after a mirror was found (camera tracking again, with the reason shown).
    func demo(_ placeDir: URL, mirror: Bool = false) {
        dir = placeDir
        let runningIndex = mirror ? steps.firstIndex { $0.id == .colmap } ?? 6 : 6
        again = mirror ? .mirrors : nil
        for i in steps.indices {
            if i < runningIndex { steps[i].state = .done } else if i == runningIndex { steps[i].state = .running } else { steps[i].state = .pending }
            steps[i].frac = i == runningIndex ? 0.5 : 0
        }
        running = true; started = Date().addingTimeInterval(-1500); now = Date()
    }

    /// Place state without running: steps from markers, failed step from status.json; otherwise (stopped, interrupted, no file) - stopped.
    func show(_ placeDir: URL) {
        guard !running else { return }
        dir = placeDir; log = []; started = nil; again = nil
        for i in steps.indices {
            let id = steps[i].id
            if !Job.finished(id, placeDir) { steps[i].state = .pending }
            else if Job.skippable(id, placeDir) { steps[i].state = .skipped }
            else { steps[i].state = .done }
            steps[i].frac = 0
        }
        let status = RunStatus.load(placeDir.path), failed = status?.state == .failed ? status?.currentStep : nil
        if let failed, let i = steps.firstIndex(where: { $0.id == failed }) { steps[i].state = .failed; failedStep = status?.lowDisk.map { .lowDisk(free: $0) } ?? .step(failed) }
        else { failedStep = FileManager.default.fileExists(atPath: PlaceFiles(placeDir.path).runLog) ? .stopped : .notStarted }   // like the tile's “Not started”
    }

    func start(video: URL, dir placeDir: URL) {
        guard !running else { return }
        dir = placeDir; log = []; failedStep = nil; again = nil
        // step weights for the recording duration
        let knownFrames = Job.trainFrames(placeDir)
        if let sample = Samples.of(placeDir.path), !FileManager.default.fileExists(atPath: video.path) {
            rescale(seconds: sample.seconds, frames: knownFrames ?? Int(sample.seconds * 5))   // sample: video not downloaded yet (5 fps)
        } else {
            Task { [weak self] in
                var seconds = 0.0, frames = 0                                  // all recordings of the place (Recordings.swift)
                for v in [video] + Recordings.added(placeDir.path).map({ URL(fileURLWithPath: $0) }) {
                    let duration = await Thumbs.duration(v); seconds += duration; frames += Thumbs.frames(v, seconds: duration) ?? 0
                }
                self?.rescale(seconds: seconds, frames: knownFrames ?? (frames > 0 ? frames : nil))
            }
        }
        for i in steps.indices {
            steps[i].state = Job.finished(steps[i].id, placeDir) ? .skipped : .pending; steps[i].frac = 0
        }
        let process = Process()
        process.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
        process.arguments = ["run", placeDir.path, video.path] + Recordings.added(placeDir.path)
        var env = ProcessInfo.processInfo.environment
        env["MEMOROOMS_MODELS"] = Paths.models
        process.environment = env; process.currentDirectoryURL = placeDir
        let pipe = Pipe(); process.standardOutput = pipe; process.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            Task { @MainActor in self?.feed(data) }
        }
        process.terminationHandler = { [weak self] finished in
            let code = finished.terminationStatus
            Task { @MainActor in self?.ended(code) }
        }
        do { try process.run() } catch { failedStep = .unknown; return }
        proc = process; running = true; started = Date(); now = Date()
        timer = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: true) { [weak self] _ in Task { @MainActor in self?.now = Date(); self?.poll() } }
    }

    /// Stops the whole process tree: run -> step process -> COLMAP (from the leaves, so nothing is left orphaned).
    func stop() {
        guard let process = proc, process.isRunning else { return }
        func children(_ pid: Int32) -> [Int32] {                             // libproc (no /usr/bin/pgrep: sandbox)
            var pids = [pid_t](repeating: 0, count: 256)
            let count = proc_listchildpids(pid, &pids, Int32(pids.count * MemoryLayout<pid_t>.size))
            return count > 0 ? Array(pids.prefix(Int(count))) : []
        }
        /// pid and all its descendants, leaves first.
        func tree(_ pid: Int32) -> [Int32] { children(pid).flatMap { tree($0) } + [pid] }
        stopping = true
        // the run itself stops the current step and writes “INTERRUPTED” (Pipeline.run, SIGTERM); after 5 s the rest of the tree is killed
        let top = process.processIdentifier, all = tree(top)
        kill(top, SIGTERM)
        DispatchQueue.global().asyncAfter(deadline: .now() + 5) { for pid in all where kill(pid, 0) == 0 { kill(pid, SIGKILL) } }   // kill(pid, 0): still alive
    }

    /// Splits the process output into lines (a line can arrive in several pieces).
    private func feed(_ data: Data) {
        if data.isEmpty { return }
        buf.append(data)
        while let newline = buf.firstIndex(of: 10) {
            let line = String(decoding: buf[buf.startIndex..<newline], as: UTF8.self); buf.removeSubrange(buf.startIndex...newline)
            handle(line)
        }
    }

    /// Process output line: only for the log view (Details), irrelevant to state.
    private func handle(_ line: String) {
        log.append(line); if log.count > 400 { log.removeFirst(log.count - 400) }
    }

    /// Step states from the current run's status.json (a file from a previous run - different pid - is ignored).
    @discardableResult private func poll() -> RunStatus? {
        guard let placeDir = dir, let process = proc, let status = RunStatus.load(placeDir.path), status.pid == process.processIdentifier else { return nil }
        again = status.again.flatMap(Pipeline.Step.init(rawValue:))
        for i in steps.indices {
            guard let stepStatus = status[steps[i].id] else {                 // cleared (a second pass): to do again
                if steps[i].state == .done || steps[i].state == .running { steps[i].state = .pending; steps[i].frac = 0 }
                continue
            }
            switch stepStatus.state {
            case .running:
                let trainingStarts = steps[i].state != .running && steps[i].id == .train
                if trainingStarts, let seconds, let frames = Job.trainFrames(placeDir) { rescale(seconds: seconds, frames: frames) }   // exact number of training steps
                steps[i].state = .running; steps[i].frac = status.progress
            case .done: if steps[i].state != .skipped { steps[i].state = .done; steps[i].frac = 1 }   // done earlier: stays “skipped”
            case .skipped: steps[i].state = .skipped
            case .failed, .stopped: steps[i].state = .failed
            }
        }
        return status
    }

    private func ended(_ code: Int32) {
        if !buf.isEmpty { handle(String(decoding: buf, as: UTF8.self)); buf = Data() }   // last line without a newline
        let status = poll()
        running = false; timer?.invalidate(); timer = nil; now = Date(); proc = nil
        let ok = code == 0 && status?.state == .done
        if !ok {
            // a step named in status.json but unknown here: no step row fails, the problem is generic
            let failed = status?.step != nil ? status?.currentStep : steps.first { $0.state == .running }?.id
            for i in steps.indices where steps[i].state == .running || steps[i].id == failed {
                if steps[i].state != .done && steps[i].state != .skipped { steps[i].state = .failed }
            }
            if stopping || status?.state == .stopped || status == nil { failedStep = .stopped }
            else if let free = status?.lowDisk { failedStep = .lowDisk(free: free) }
            else { failedStep = failed.map { .step($0) } ?? .unknown }
        }
        stopping = false
        onFinish?(ok)
        afterStop?(); afterStop = nil
    }
}
