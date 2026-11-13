// Window state: the list of memories and actions on them.
import AppKit
import SwiftUI
import UserNotifications

enum Screen: Equatable { case home, working(Place), viewing(Place) }

@MainActor final class AppModel: ObservableObject {
    @Published var screen = Screen.home
    @Published var places = [Place]()
    @Published var notice: String? = nil
    /// Samples removed from the grid by the user (UserDefaults; they don't come back).
    @Published var hiddenSamples = Set(UserDefaults.standard.stringArray(forKey: "hiddenSamples") ?? []) {
        didSet { UserDefaults.standard.set(Array(hiddenSamples).sorted(), forKey: "hiddenSamples") }
    }
    @Published var importing: String? = nil                                // file being added: copied or unpacked (its name)
    private var importQueue = [URL]()
    /// Folder names of places just added (from the iPhone or a file): their tiles are marked “New” until opened or started.
    @Published var fresh = Set<String>()
    var announced = Set<String>()                                          // those of them whose tile has already played its arrival animation
    /// Working folders (paths) waiting for their turn: the first starts as soon as the running memory finishes (not after Stop).
    /// Kept only while the app runs.
    @Published var queue = [String]()
    @Published var latest: String? = nil                                   // id of the newest such place: the grid scrolls to its tile
    let job = Job()
    let peer = PeerReceiver()                                                 // receiving recordings from the iPhone (Peer.swift)

    /// Receiving from the iPhone turned on / off by the user (the “+” tile); always off after relaunch.
    func receive(_ on: Bool) { if on { peer.start() } else { peer.stop() } }

    init() {
        reload()
        Task.detached { ModelStore.removeObsolete() }                         // the old person mask model (178 MB) is not used anymore
        peer.onSession = { [weak self] dir, video in                           // session received: place in the list, not started
            guard let self else { return }
            let name = dir.lastPathComponent                                   // the received place shows as a tile; a dialog only on error
            if video { self.arrived(dir) } else { self.reload() }
            if !video { self.notice = "Received “\(name)” from your iPhone, but it has no video, so it cannot be turned into a memory here." }
            self.notify("Received from iPhone", video ? "Open “\(name)” and click Start to create the 3D memory." : "“\(name)” has no video.")
        }
                                                                              // listening only after choosing “From your iPhone” in the “+” tile, never at launch
        let args = CommandLine.arguments                                      // Memorooms gui <folder>: go straight to this place
        if args.count > 2 && args[1] == "gui" {
            let p = place(URL(fileURLWithPath: args[2]))
            if ProcessInfo.processInfo.environment["MEMOROOMS_DEMO"] == "working" { job.demo(p.dir); screen = .working(p) }   // diagnostics: working screen
            else if p.done { screen = .viewing(p) } else { job.show(p.dir); screen = .working(p) }
        }
        job.onFinish = { [weak self] ok in
            guard let self else { return }
            let finished = self.job.dir?.standardizedFileURL.path, stopped = self.job.failedStep == .stopped
            self.reload()
            if ok, let done = self.places.first(where: { $0.dir.standardizedFileURL.path == finished }) {   // now with its file in the library
                self.notify("Your memory is ready", "\(done.title) is ready to look at.")
                if case .working(let p) = self.screen, p.dir.standardizedFileURL.path == finished { self.screen = .viewing(done) }
            }
            if !stopped { self.startNextQueued() }
            // the place on screen is not the one running now: show its own state, not the finished run's
            if case .working(let p) = self.screen, !self.job.isFor(p), !self.job.running { self.job.show(p.dir) }
        }
        watchLibrary()
    }

    /// Watched library: files added, removed or renamed in Finder - list rebuilt (after 0.5 s of quiet: copying large files).
    private var watcher: DispatchSourceFileSystemObject? = nil, reloadTask: Task<Void, Never>? = nil
    private func watchLibrary() {
        let fd = Darwin.open(Library.dir.path, O_EVTONLY); guard fd >= 0 else { return }
        let source = DispatchSource.makeFileSystemObjectSource(fileDescriptor: fd, eventMask: [.write, .rename, .delete, .extend], queue: .main)
        source.setEventHandler { [weak self] in
            MainActor.assumeIsolated {
                self?.reloadTask?.cancel()                                    // debounce: reload only after 0.5 s without changes
                self?.reloadTask = Task { [weak self] in
                    try? await Task.sleep(for: .milliseconds(500))
                    if !Task.isCancelled { self?.reload() }
                }
            }
        }
        source.setCancelHandler { close(fd) }
        source.resume(); watcher = source
    }

    func place(_ dir: URL) -> Place {
        let info = PlaceInfo.load(dir)
        let made = (try? FileManager.default.attributesOfItem(atPath: dir.path)[.creationDate] as? Date) ?? Date()
        let thumbDate = try? FileManager.default.attributesOfItem(atPath: PlaceFiles(dir.path).thumb)[.modificationDate] as? Date
        return Place(dir: dir, title: info?.title ?? dir.lastPathComponent, created: info?.created ?? made, thumbDate: thumbDate)
    }

    /// List: library files (ours - with the working folder by id in the header; foreign - state in Imported/), then working folders without a file
    /// in the library (in progress, unfinished, from older versions not yet moved). A folder with finished training but no result = file deleted by the
    /// user - skipped.
    func reload() {
        let fileManager = FileManager.default
        var out = [Place](), claimed = Set<String>()                          // claimed: working folders shown through their library file
        // a working folder belongs to one file with its id: name = title from place.json, otherwise the oldest; copies (e.g. “Flowers copy”) -
        // separate memories with state in Imported/ (like a file from someone else) and a copy of the thumbnail
        let files = Library.plys().map { file -> (url: URL, meta: Library.Meta, created: Date) in
            let meta = Library.readHeaderMeta(file.path)
            return (file, meta, (try? fileManager.attributesOfItem(atPath: file.path)[.creationDate] as? Date) ?? Date())
        }.sorted { $0.created < $1.created }
        var owner = [String: URL]()                                           // working folder id -> the library file that owns it
        for (file, meta, _) in files {
            guard let id = meta.id, fileManager.fileExists(atPath: Brand.places.appendingPathComponent(id).path) else { continue }
            let placeTitle = PlaceInfo.load(Brand.places.appendingPathComponent(id))?.title
            if owner[id] == nil || file.deletingPathExtension().lastPathComponent == placeTitle { owner[id] = file }
        }
        for (file, meta, fileCreated) in files {
            let title = file.deletingPathExtension().lastPathComponent, made = meta.recorded ?? meta.created ?? fileCreated   // on the tile: recording date
            if let id = meta.id, owner[id] == file {
                claimed.insert(id)
                out.append(Place(dir: Brand.places.appendingPathComponent(id), title: title, created: made, file: file, generated: meta.created, credit: meta.credit))
            } else {                                                           // a copy, from someone else (no working folder) or from another program
                let stateDir = Brand.imported.appendingPathComponent(file.lastPathComponent), stateThumb = PlaceFiles(stateDir.path).thumb
                if let id = meta.id, owner[id] != nil, !fileManager.fileExists(atPath: stateThumb) {
                    try? fileManager.createDirectory(at: stateDir, withIntermediateDirectories: true)
                    try? fileManager.copyItem(atPath: PlaceFiles(Brand.places.appendingPathComponent(id).path).thumb, toPath: stateThumb)
                }
                out.append(Place(dir: stateDir, title: title, created: made, file: file, generated: meta.created, supported: meta.start != nil, credit: meta.credit))
            }
        }
        do {
            let base = Brand.places
            for name in (try? fileManager.contentsOfDirectory(atPath: base.path)) ?? [] where !claimed.contains(name) {
                let dir = base.appendingPathComponent(name), files = PlaceFiles(dir.path)
                if fileManager.fileExists(atPath: files.marker(.train)) && Result.find(dir.path) == nil { continue }
                if fileManager.fileExists(atPath: files.placeJSON) || fileManager.fileExists(atPath: files.runLog) {
                    let p = place(dir); out.append(p)
                    if !fileManager.fileExists(atPath: p.thumb.path), let video = p.video, fileManager.fileExists(atPath: video) {   // no thumbnail: from the video, then refresh
                        let thumb = p.thumb                                   // reload only once it exists (a failed write would loop)
                        Thumbs.save(URL(fileURLWithPath: video), to: thumb) { [weak self] in
                            if FileManager.default.fileExists(atPath: thumb.path) { Task { @MainActor in self?.reload() } }
                        }
                    }
                }
            }
        }
        places = out.sorted { $0.created > $1.created }
    }

    /// The unfinished place in working folder `dir`, if it is in the list.
    private func unfinished(_ dir: URL) -> Place? { places.first { $0.file == nil && $0.dir.lastPathComponent == dir.lastPathComponent } }

    /// A place just added (from the iPhone or a file): in the list, marked “New”, scrolled into view.
    private func arrived(_ dir: URL) {
        fresh.insert(dir.lastPathComponent); reload()
        latest = unfinished(dir)?.id
    }

    /// A file chosen, dropped or opened from Finder: a video, a photo directory or a .memorooms recording.
    func add(_ u: URL) { add([u]) }

    /// Each file becomes a place that is not started, like a recording received over the network: a “New” tile in the grid; the screen
    /// never changes. One after another, off the main thread (copying or unpacking a large file); a failure shows a notice.
    func add(_ urls: [URL]) {
        for u in urls {
            if !RecordingImport.isPackage(u) && Thumbs.isFolder(u) && Frames.photos(u.path).count < 10 {
                notice = "“\(u.lastPathComponent)” has no photos to use. Choose a video or a folder with at least 10 photos."; continue
            }
            importQueue.append(u)
        }
        guard importing == nil, let next = importQueue.first else { return }
        importQueue.removeFirst()
        importing = next.lastPathComponent
        Task.detached {
            let result = Swift.Result { try RecordingImport.isPackage(next) ? RecordingImport.run(next) : AppModel.makePlace(next) }
            await MainActor.run {
                self.importing = nil
                switch result {
                case .success(let dir): print("added \(next.path) -> \(dir.path)"); self.arrived(dir)
                case .failure(let error):
                    logError("could not add \(next.path): \(error)")
                    self.reload(); self.notice = error.localizedDescription
                }
                self.add([])                                                  // the next file, if any
            }
        }
    }

    /// New place from a video or a photo directory: folder, description and a copy of the source in <place>/capture (sandbox: access to
    /// the chosen file expires when the app quits, and pipeline steps are separate processes; on the same APFS volume the copy is a
    /// clone - takes no space). The copy stays, like iPhone recordings (for reprocessing). place.json is written last, so the place
    /// shows up only when complete. Blocking: call off the main thread.
    nonisolated static func makePlace(_ video: URL) throws -> URL {
        let title = Thumbs.title(video), fileManager = FileManager.default
        var placeDir = Brand.places.appendingPathComponent(title), number = 2         // first free name: “title”, “title 2”, …
        while fileManager.fileExists(atPath: placeDir.path) { placeDir = Brand.places.appendingPathComponent("\(title) \(number)"); number += 1 }
        let files = PlaceFiles(placeDir.path)
        let captureDir = URL(fileURLWithPath: files.capture, isDirectory: true), local = captureDir.appendingPathComponent(video.lastPathComponent)
        let info = PlaceInfo(title: title, video: local.path, created: Date(), allFrames: Thumbs.isFolder(video) ? true : nil)
        let scoped = video.startAccessingSecurityScopedResource()
        defer { if scoped { video.stopAccessingSecurityScopedResource() } }
        do {
            try fileManager.createDirectory(at: captureDir, withIntermediateDirectories: true)
            try fileManager.copyItem(at: video, to: local)
            try JSONEncoder().encode(info).write(to: URL(fileURLWithPath: files.placeJSON))
        } catch {
            try? fileManager.removeItem(at: placeDir)
            throw RecordingImport.Failure(message: "Could not add “\(video.lastPathComponent)”: \(error.localizedDescription)")
        }
        return placeDir
    }

    /// Processing in progress (here or in another copy of the app): a message instead of a second one at once.
    func busy(_ what: String) -> Bool {
        guard job.running || Pipeline.busy() else { return false }
        notice = "Another memory is being created right now. You can \(what) when it's done."; return true
    }

    /// New place from a Zip-NeRF sample: folder with place.json ("sample") and a thumbnail; the first pipeline step downloads the video (Samples.run).
    func startSample(_ sample: Samples.Item) {
        if busy("try the sample") { return }
        let fileManager = FileManager.default, title = "\(sample.title) (sample)"
        var placeDir = Brand.places.appendingPathComponent("sample-\(sample.id)"), number = 2
        while fileManager.fileExists(atPath: placeDir.path) { placeDir = Brand.places.appendingPathComponent("sample-\(sample.id) \(number)"); number += 1 }
        let files = PlaceFiles(placeDir.path), video = URL(fileURLWithPath: files.sampleVideo, isDirectory: false)
        let info = PlaceInfo(title: title, video: video.path, created: Date(), sample: sample.id, allFrames: true)
        do {
            try fileManager.createDirectory(atPath: files.capture, withIntermediateDirectories: true)
            try JSONEncoder().encode(info).write(to: URL(fileURLWithPath: files.placeJSON))
        } catch {
            logError("could not create the place folder \(placeDir.path): \(error)")
            notice = "Could not create a folder for “\(title)”: \(error.localizedDescription)"; return
        }
        if let thumb = Samples.thumb(sample.id) { try? fileManager.copyItem(at: thumb, to: URL(fileURLWithPath: files.thumb)) }
        let p = place(placeDir); reload()
        screen = .working(p); job.start(video: video, dir: placeDir)
    }

    func isQueued(_ p: Place) -> Bool { queue.contains(p.dir.standardizedFileURL.path) }

    /// Waits for its turn behind the memory being created now.
    func enqueue(_ p: Place) {
        fresh.remove(p.dir.lastPathComponent)
        if !isQueued(p) { queue.append(p.dir.standardizedFileURL.path) }
    }
    func dequeue(_ p: Place) { queue.removeAll { $0 == p.dir.standardizedFileURL.path } }

    /// The first queued place that can still run, started without changing the screen.
    private func startNextQueued() {
        while !job.running, !queue.isEmpty {
            let dir = URL(fileURLWithPath: queue.removeFirst(), isDirectory: true)
            guard FileManager.default.fileExists(atPath: dir.path) else { continue }   // deleted while waiting
            let p = place(dir)
            guard !p.done, let video = p.video, FileManager.default.fileExists(atPath: video) || p.sample != nil else { continue }
            job.start(video: URL(fileURLWithPath: video), dir: p.dir)
        }
    }

    /// Finishing an interrupted place (completed steps are skipped). While another memory is being created here, it is queued instead.
    func resume(_ p: Place) {
        if job.running && !job.isFor(p) { enqueue(p); return }
        if busy("continue “\(p.title)”") { return }
        fresh.remove(p.dir.lastPathComponent)
        // sample: the video may be missing - the "sample" step downloads it
        guard let video = p.video, FileManager.default.fileExists(atPath: video) || p.sample != nil else {
            job.failedStep = .step(.frames); screen = .working(p); return
        }
        screen = .working(p); job.start(video: URL(fileURLWithPath: video), dir: p.dir)
    }

    func open(_ p: Place) {
        if !p.supported { notice = "“\(p.title)” wasn't made with Memorooms, so it can't be opened here."; return }
        fresh.remove(p.dir.lastPathComponent)
        if p.done {
            screen = .viewing(p)
        } else if job.running {
            screen = .working(p)                                              // another one running: its own screen offers the queue
        } else {
            job.show(p.dir); screen = .working(p)                             // not running: “Start” / “Continue” / “Try again” on the place screen
        }
    }

    /// Rename: the file in the library (file name = memory name; foreign splat - also its state folder) and title in the working folder's
    /// place.json (the result's name on publishing, when the memory is still processing). The working folder is unchanged.
    func rename(_ p: Place, to name: String) {
        let newTitle = name.trimmingCharacters(in: .whitespacesAndNewlines), fileManager = FileManager.default
        guard !newTitle.isEmpty, newTitle != p.title else { return }
        if let file = p.file {
            let newFile = Library.freeURL(newTitle, except: file)
            guard (try? fileManager.moveItem(at: file, to: newFile)) != nil else { notice = "Could not rename “\(p.title)”."; return }
            let isImported = p.dir.deletingLastPathComponent().standardizedFileURL == Brand.imported.standardizedFileURL
            if isImported, fileManager.fileExists(atPath: p.dir.path) {
                do { try fileManager.moveItem(at: p.dir, to: Brand.imported.appendingPathComponent(newFile.lastPathComponent)) } catch {
                    logError("could not move the state folder of “\(p.title)” (\(p.dir.path)): \(error)")   // the renamed file gets a new one
                }
            }
        }
        if fileManager.fileExists(atPath: p.files.placeJSON) {
            let placeJSON = URL(fileURLWithPath: p.files.placeJSON)           // only the name; the rest (sample, allFrames) unchanged
            var info = PlaceInfo.load(p.dir) ?? PlaceInfo(title: newTitle, video: p.video ?? "", created: p.created)
            info.title = newTitle
            do { try JSONEncoder().encode(info).write(to: placeJSON) } catch {
                logError("could not save the new name in \(placeJSON.path): \(error)")
                notice = "Could not save the new name of “\(p.title)”."
            }
        }
        reload()
    }

    /// To the Trash: the library file and the working folder (or a foreign splat's state folder).
    func trash(_ p: Place) {
        let fileManager = FileManager.default
        var failed = false
        for url in [p.file, fileManager.fileExists(atPath: p.dir.path) ? p.dir : nil].compactMap({ $0 }) {
            do { try fileManager.trashItem(at: url, resultingItemURL: nil) } catch { failed = true; logError("could not move \(url.path) to the Trash: \(error)") }
        }
        dequeue(p)
        if failed { notice = "Could not move “\(p.title)” to the Trash." }
        reload()
    }

    func notify(_ title: String, _ body: String) {
        guard Bundle.main.bundleIdentifier != nil, !NSApp.isActive else { return }
        let content = UNMutableNotificationContent(); content.title = title; content.body = body; content.sound = .default
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil))
    }
}
