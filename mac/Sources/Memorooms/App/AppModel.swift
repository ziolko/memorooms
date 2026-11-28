// Window state: the list of memories and actions on them.
import AppKit
import SwiftUI

enum Screen: Equatable { case home, working(Place), viewing(Place) }

@MainActor final class AppModel: ObservableObject {
    @Published var screen = Screen.home
    @Published var places = [Place]()
    /// The home screen's name filter - kept here, not in the grid, so it is still there after a memory is opened and closed.
    @Published var homeFilter = ""
    @Published var notice: String? = nil
    /// Samples removed from the grid by the user (UserDefaults; they don't come back).
    @Published var hiddenSamples = Set(UserDefaults.standard.stringArray(forKey: "hiddenSamples") ?? []) {
        didSet { UserDefaults.standard.set(Array(hiddenSamples).sorted(), forKey: "hiddenSamples") }
    }
    @Published var importing: String? = nil                                // file being added: copied or unpacked (its name)
    private var importQueue = [URL]()
    /// Package names of memories just added (from the iPhone or a file): their tiles are marked “New” until opened or started.
    @Published var fresh = Set<String>()
    var announced = Set<String>()                                          // those of them whose tile has already played its arrival animation
    /// Working folders (paths) waiting for their turn: the first starts as soon as the running memory finishes (not after Stop).
    /// Kept only while the app runs.
    @Published var queue = [String]()
    @Published var latest: String? = nil                                   // id of the newest such memory: the grid scrolls to its tile
    /// Memories being made again with more recordings (combine): their recordings before, restored when that fails.
    private var remaking = [String: [String]]()
    let job = Job()
    let peer = PeerReceiver()                                                 // receiving recordings from the iPhone (Peer.swift)
    lazy var dock = DockStatus(job: job)                                      // progress, count and bounce on the Dock icon (DockStatus.swift)

    /// Receiving from the iPhone turned on / off by the user (the “+” tile); always off after relaunch.
    func receive(_ on: Bool) { if on { peer.start() } else { peer.stop() } }

    init() {
        reload()
        _ = dock
        Task.detached { ModelStore.removeObsolete() }                         // the old person mask model (178 MB) is not used anymore
        peer.onSession = { [weak self] package, video in                       // session received: a new memory in the list, not started
            guard let self else { return }
            let name = package.lastPathComponent                               // the received memory shows as a tile; a dialog only on error
            if video { self.arrived(package) } else { self.reload() }
            if !video { self.notice = "Received “\(name)” from your iPhone, but it has no video, so it cannot be turned into a memory here." }
            self.dock.attention()
        }
                                                                              // listening only after choosing “From your iPhone” in the “+” tile, never at launch
        let args = CommandLine.arguments                                      // Memorooms gui <folder>: go straight to this place
        if args.count > 2 && args[1] == "gui" {
            let p = place(URL(fileURLWithPath: args[2]))
            let demo = ProcessInfo.processInfo.environment["MEMOROOMS_DEMO"]   // diagnostics: working screen (mirror: its second pass)
            if demo == "working" || demo == "mirror" { job.demo(p.dir, mirror: demo == "mirror"); screen = .working(p) }
            else if p.done { screen = .viewing(p) } else { job.show(p.dir); screen = .working(p) }
        }
        job.onFinish = { [weak self] ok in
            guard let self else { return }
            let finished = self.job.dir?.standardizedFileURL.path, stopped = self.job.failedStep == .stopped
            if let finished, let before = self.remaking.removeValue(forKey: finished), !ok, !stopped {   // made again and failed: as it was before
                self.revert(URL(fileURLWithPath: finished, isDirectory: true), to: before)
            }
            self.reload()
            if ok, let done = self.places.first(where: { $0.dir.standardizedFileURL.path == finished }) {   // now with its file in the library
                self.dock.attention()
                if case .working(let p) = self.screen, p.dir.standardizedFileURL.path == finished { self.screen = .viewing(done) }
            }
            if !stopped { self.startNextQueued() }
            // the place on screen is not the one running now: show its own state, not the finished run's
            if case .working(let p) = self.screen, !self.job.isFor(p), !self.job.running { self.job.show(p.dir) }
        }
        watchLibrary()
    }

    /// Watched library and its recordings: items added, removed or renamed in Finder - lists rebuilt (after 0.5 s of quiet: copying large files).
    private var watchers = [DispatchSourceFileSystemObject](), reloadTask: Task<Void, Never>? = nil
    private func watchLibrary() {
        for dir in [Library.dir] {
            let fd = Darwin.open(dir.path, O_EVTONLY); guard fd >= 0 else { continue }
            let source = DispatchSource.makeFileSystemObjectSource(fileDescriptor: fd, eventMask: [.write, .rename, .delete, .extend], queue: .main)
            source.setEventHandler { [weak self] in
                MainActor.assumeIsolated {
                    self?.reloadTask?.cancel()                                // debounce: reload only after 0.5 s without changes
                    self?.reloadTask = Task { [weak self] in
                        try? await Task.sleep(for: .milliseconds(500))
                        if !Task.isCancelled { self?.reload() }
                    }
                }
            }
            source.setCancelHandler { close(fd) }
            source.resume(); watchers.append(source)
        }
    }

    /// The memory with working folder `dir` (the list's entry; a folder not in the list: from its place.json).
    func place(_ dir: URL) -> Place {
        if let p = places.first(where: { $0.dir.standardizedFileURL == dir.standardizedFileURL }) { return p }
        let info = PlaceInfo.load(dir)
        let made = (try? FileManager.default.attributesOfItem(atPath: dir.path)[.creationDate] as? Date) ?? Date()
        let thumbDate = try? FileManager.default.attributesOfItem(atPath: PlaceFiles(dir.path).thumb)[.modificationDate] as? Date
        return Place(dir: dir, title: info?.title ?? dir.lastPathComponent, created: info?.created ?? made, package: Library.package(for: dir.path), thumbDate: thumbDate)
    }

    /// The list: memory packages (a working folder belongs to one package, Library.package(for:); copies of a package and packages from
    /// another Mac - their own state in Imported/, like a file from someone else) and plain .ply / .sog files (other programs).
    func reload() {
        let fileManager = FileManager.default
        func created(_ u: URL) -> Date { (try? fileManager.attributesOfItem(atPath: u.path)[.creationDate] as? Date) ?? Date() }
        func modified(_ path: String) -> Date? { try? fileManager.attributesOfItem(atPath: path)[.modificationDate] as? Date }
        var out = [Place]()
        var claims = Library.claims()                                         // memory folder -> its working folder (place.json "package")
        for package in Library.packages(claims).sorted(by: { created($0) < created($1) }) {
            let key = package.standardizedFileURL.path, title = Library.title(package), recordings = Library.recordings(in: package)
            let splat = Library.splat(package), done = fileManager.fileExists(atPath: splat.path)
            let meta = done ? Library.readHeaderMeta(splat.path) : Library.Meta()
            var id = claims[key]
            if id == nil, let own = meta.id {                                  // its splat's working folder, when that one has lost its folder (renamed in Finder)
                let dir = Brand.places.appendingPathComponent(own)
                if let info = PlaceInfo.load(dir), info.package.map({ !fileManager.fileExists(atPath: $0) }) ?? true {
                    Library.claim(dir, package); claims[key] = own; id = own
                }
            }
            if id == nil, !done, !recordings.isEmpty, let new = try? Library.newWorkingFolder(for: package) {   // not made yet, put here by hand: a working folder
                claims[key] = new; id = new
            }
            let made = meta.recorded ?? meta.created ?? created(package)      // on the tile: recording date
            if let id {
                var p = Place(dir: Brand.places.appendingPathComponent(id), title: title, created: made, file: done ? splat : nil, package: package,
                              recordings: recordings, built: meta.recordings, generated: meta.created, credit: meta.credit)
                p.thumbDate = modified(p.files.thumb)
                if p.thumbDate == nil, let media = recordings.first.flatMap({ Library.media(package, $0) }) { makeThumb(media, p.thumb) }
                out.append(p)
            } else if done {                                                   // a copy, or from someone else (its working folder is another's or not here)
                let stateDir = Brand.imported.appendingPathComponent(package.lastPathComponent), stateThumb = PlaceFiles(stateDir.path).thumb
                if let own = meta.id, !fileManager.fileExists(atPath: stateThumb) {
                    let ownThumb = PlaceFiles(Brand.places.appendingPathComponent(own).path).thumb
                    if fileManager.fileExists(atPath: ownThumb) {
                        try? fileManager.createDirectory(at: stateDir, withIntermediateDirectories: true)
                        try? fileManager.copyItem(atPath: ownThumb, toPath: stateThumb)
                    }
                }
                out.append(Place(dir: stateDir, title: title, created: made, file: splat, package: package, recordings: recordings, built: meta.recordings,
                                 generated: meta.created, supported: meta.start != nil, credit: meta.credit))
            }
        }
        for file in Library.looseSplats() {                                         // from other programs (or a splat copied out of a package)
            let meta = Library.readHeaderMeta(file.path), stateDir = Brand.imported.appendingPathComponent(file.lastPathComponent)
            out.append(Place(dir: stateDir, title: file.deletingPathExtension().lastPathComponent, created: meta.recorded ?? meta.created ?? created(file), file: file,
                             generated: meta.created, supported: meta.start != nil, credit: meta.credit))
        }
        places = out.sorted { $0.created > $1.created }
    }

    /// Thumbnail from a video or photo folder, then the lists again (only once it exists: a failed write would loop).
    private func makeThumb(_ media: URL, _ thumb: URL) {
        try? FileManager.default.createDirectory(at: thumb.deletingLastPathComponent(), withIntermediateDirectories: true)
        Thumbs.save(media, to: thumb) { [weak self] in
            if FileManager.default.fileExists(atPath: thumb.path) { Task { @MainActor in self?.reload() } }
        }
    }

    /// A memory just added (from the iPhone or a file): in the list, marked “New”, scrolled into view.
    private func arrived(_ package: URL) {
        fresh.insert(package.lastPathComponent); reload()
        latest = places.first { $0.package?.lastPathComponent == package.lastPathComponent }?.id
    }

    /// Files chosen, dropped or opened from Finder: a video, a photo directory or a .memorooms recording - each a new memory, not made yet,
    /// marked “New” (a memory's folder: opened); the screen never changes. One after another, off the main thread (copying or unpacking a large file); a failure shows a notice.
    func add(_ u: URL) { add([u]) }
    func add(_ urls: [URL]) {
        for u in urls where Library.isMemory(u) { openPackage(u) }
        for u in urls where !Library.isMemory(u) {
            if !RecordingImport.isPackage(u) && Thumbs.isFolder(u) && Frames.photos(u.path).count < 10 {
                notice = "“\(u.lastPathComponent)” has no photos to use. Choose a video or a folder with at least 10 photos."; continue
            }
            importQueue.append(u)
        }
        guard importing == nil, let next = importQueue.first else { return }
        importQueue.removeFirst()
        importing = next.lastPathComponent
        Task.detached {
            let result = Swift.Result { try RecordingImport.isPackage(next) ? RecordingImport.run(next) : AppModel.makeMemory(next) }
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

    /// A memory's folder opened or dropped: one in the library is opened; one from elsewhere (e.g. from another Mac) is copied into the library first.
    func openPackage(_ u: URL) {
        var package = u
        if u.deletingLastPathComponent().standardizedFileURL != Library.dir.standardizedFileURL {
            let scoped = u.startAccessingSecurityScopedResource()
            defer { if scoped { u.stopAccessingSecurityScopedResource() } }
            package = Library.freeURL(Library.title(u))
            do { try FileManager.default.copyItem(at: u, to: package) } catch {
                notice = "Could not add “\(u.lastPathComponent)”: \(error.localizedDescription)"; return
            }
        }
        reload()
        if let p = places.first(where: { $0.package?.standardizedFileURL == package.standardizedFileURL }) { open(p) }
    }

    /// A new memory, not made yet, from a video or a photo directory: a copy of it in the package (sandbox: access to the chosen file expires
    /// when the app quits, and pipeline steps are separate processes; on the same APFS volume the copy is a clone - takes no space).
    /// Blocking: call off the main thread.
    nonisolated static func makeMemory(_ video: URL) throws -> URL {
        let scoped = video.startAccessingSecurityScopedResource()
        defer { if scoped { video.stopAccessingSecurityScopedResource() } }
        do { return try Library.newMemory(title: Thumbs.title(video), recordings: [(video, true)]) } catch {
            throw RecordingImport.Failure(message: "Could not add “\(video.lastPathComponent)”: \(error.localizedDescription)")
        }
    }

    /// The pipeline's input in the working folder from a memory's recordings (PlaceInfo); throws when one is missing or they were
    /// recorded differently (Recordings.sameCamera - checked here too, before anything changes).
    private func input(_ package: URL, _ recordings: [String], title: String, created: Date) throws -> PlaceInfo {
        let media = try recordings.map { name -> URL in
            guard let m = Library.media(package, name) else { throw Fail("The recording “\(name)” is missing from “\(title)”.") }
            return m
        }
        guard let first = media.first else { throw Fail("No recording.") }
        do { for m in media.dropFirst() { try Recordings.sameCamera(first.path, m.path) } } catch {
            throw Fail("These recordings can't be joined: they have to be made the same way - the same iPhone, lens (0.5× or 1×) and settings. (\(error))")
        }
        return PlaceInfo(title: title, video: first.path, created: created, allFrames: Thumbs.isFolder(first) ? true : nil,
                         extra: media.count > 1 ? media.dropFirst().map(\.path) : nil, package: package.path)
    }

    /// The working folder's pipeline input written from the memory's recordings (its folders, which may have been renamed, added or
    /// removed); returns the first recording. Samples and command line runs (no recording in the folder): as they are. nil with a notice
    /// when it can't be used.
    private func prepare(_ p: Place) -> URL? {
        guard p.sample == nil, let package = p.package, !p.recordings.isEmpty else { return p.video.map { URL(fileURLWithPath: $0) } }
        do {
            let info = try input(package, p.recordings, title: p.title, created: PlaceInfo.load(p.dir)?.created ?? Date())
            try FileManager.default.createDirectory(at: p.dir, withIntermediateDirectories: true)
            try JSONEncoder().encode(info).write(to: URL(fileURLWithPath: p.files.placeJSON))
            return URL(fileURLWithPath: info.video)
        } catch {
            logError("could not prepare \(p.dir.path): \(error)"); notice = error.localizedDescription; return nil
        }
    }

    /// Memories a new one (never started) can be added to instead of being made on its own (“Add to Existing Memory” next to “Start”).
    func targets(for p: Place) -> [Place] {
        guard p.notStarted, p.package != nil, !p.isSample, !p.recordings.isEmpty else { return [] }
        return places.filter { o in
            o.id != p.id && o.extendable && o.recordings.count + p.recordings.count <= Recordings.LETTERS.count && !(job.running && job.isFor(o))
        }
    }

    /// “Add to Existing Memory”: the new memory's recordings go into the target (combine), the new memory itself to the Trash.
    func add(_ p: Place, to target: Place) {
        guard combine(target, with: p) else { return }
        trash(p)
    }

    /// Adds the recordings of another memory to a memory: they are copied into its package (a clone on the same volume) and the memory
    /// is made again from all its recordings (one reconstruction, Recordings.swift); its splat stays until the new one replaces it. The
    /// working folder starts over (keeping its thumbnail and preview settings). When it fails, the memory goes back to its recordings
    /// before (the copies removed).
    @discardableResult func combine(_ p: Place, with other: Place) -> Bool {
        guard let package = p.package, let source = other.package else { return false }
        if job.running && (job.isFor(p) || job.isFor(other)) { notice = "A memory being made right now can't get more recordings. Try again when it's done."; return false }
        let fileManager = FileManager.default, before = Library.recordings(in: package)
        var added = [URL]()
        do {
            for name in other.recordings {
                let from = Library.recordingDir(source, name), to = Library.free(name, in: package)
                try fileManager.copyItem(at: from, to: to); added.append(to)
            }
            let info = try input(package, Library.recordings(in: package), title: p.title, created: PlaceInfo.load(p.dir)?.created ?? Date())
            try restart(p.dir)
            try JSONEncoder().encode(info).write(to: URL(fileURLWithPath: p.files.placeJSON))
        } catch {
            for u in added { try? fileManager.removeItem(at: u) }
            logError("could not combine \(package.path) with \(source.path): \(error)"); notice = "Could not add “\(other.title)” to “\(p.title)”: \(error.localizedDescription)"; return false
        }
        remaking[p.dir.standardizedFileURL.path] = before
        reload()
        open(place(p.dir))                                                     // not started: its old version with “Rebuild”
        return true
    }

    /// A working folder emptied for a new run: everything but the thumbnail and the preview settings.
    private func restart(_ dir: URL) throws {
        let fileManager = FileManager.default, keep: Set = ["thumb.jpg", "viewer.json"]
        try fileManager.createDirectory(at: dir, withIntermediateDirectories: true)
        for name in try fileManager.contentsOfDirectory(atPath: dir.path) where !keep.contains(name) { try fileManager.removeItem(at: dir.appendingPathComponent(name)) }
    }

    /// A memory made again that failed: its recordings as before (the copies removed), its working folder emptied (the splat in the
    /// package was never replaced).
    private func revert(_ dir: URL, to recordings: [String]) {
        guard let package = Library.package(for: dir.path) else { return }
        let title = Library.title(package), created = PlaceInfo.load(dir)?.created ?? Date()
        for name in Library.recordings(in: package) where !recordings.contains(name) { try? FileManager.default.removeItem(at: Library.recordingDir(package, name)) }
        do {
            let info = try input(package, recordings, title: title, created: created)
            try restart(dir)
            try JSONEncoder().encode(info).write(to: URL(fileURLWithPath: PlaceFiles(dir.path).placeJSON))
        } catch { logError("could not restore \(package.path): \(error)") }
        notice = "Could not add the recordings to “\(title)”. The memory is as it was before."
    }

    /// Processing in progress (here or in another copy of the app): a message instead of a second one at once.
    func busy(_ what: String) -> Bool {
        guard job.running || Pipeline.busy() else { return false }
        notice = "Another memory is being created right now. You can \(what) when it's done."; return true
    }

    /// New place from a sample: folder with place.json ("sample") and a thumbnail; the first pipeline step downloads the video (Samples.run).
    func startSample(_ sample: Samples.Item) {
        if busy("try the sample") { return }
        let fileManager = FileManager.default, title = "\(sample.title) (sample)"
        var placeDir = Brand.places.appendingPathComponent("sample-\(sample.id)"), number = 2
        while fileManager.fileExists(atPath: placeDir.path) { placeDir = Brand.places.appendingPathComponent("sample-\(sample.id) \(number)"); number += 1 }
        let files = PlaceFiles(placeDir.path), video = URL(fileURLWithPath: files.sampleVideo, isDirectory: false), package = Library.freeURL(title)
        let info = PlaceInfo(title: Library.title(package), video: video.path, created: Date(), sample: sample.id, allFrames: true, package: package.path)
        do {
            try fileManager.createDirectory(atPath: files.capture, withIntermediateDirectories: true)
            try JSONEncoder().encode(info).write(to: URL(fileURLWithPath: files.placeJSON))
            try fileManager.createDirectory(at: package, withIntermediateDirectories: true)
        } catch {
            try? fileManager.removeItem(at: placeDir); try? fileManager.removeItem(at: package)
            logError("could not create the place folder \(placeDir.path): \(error)")
            notice = "Could not create a folder for “\(title)”: \(error.localizedDescription)"; return
        }
        if let thumb = Samples.thumb(sample.id) { try? fileManager.copyItem(at: thumb, to: URL(fileURLWithPath: files.thumb)) }
        reload(); let p = place(placeDir)
        screen = .working(p); job.start(video: video, dir: placeDir)
    }

    func isQueued(_ p: Place) -> Bool { queue.contains(p.dir.standardizedFileURL.path) }

    /// Waits for its turn behind the memory being created now.
    func enqueue(_ p: Place) {
        fresh.remove(p.package?.lastPathComponent ?? "")
        if !isQueued(p) { queue.append(p.dir.standardizedFileURL.path) }
    }
    func dequeue(_ p: Place) { queue.removeAll { $0 == p.dir.standardizedFileURL.path } }

    /// The first queued place that can still run, started without changing the screen.
    private func startNextQueued() {
        while !job.running, !queue.isEmpty {
            let dir = URL(fileURLWithPath: queue.removeFirst(), isDirectory: true)
            guard FileManager.default.fileExists(atPath: dir.path) else { continue }   // deleted while waiting
            let p = place(dir)
            guard !p.done || p.remaking, let video = prepare(p), FileManager.default.fileExists(atPath: video.path) || p.sample != nil else { continue }
            job.start(video: video, dir: p.dir)
        }
    }

    /// Finishing an interrupted place (completed steps are skipped). While another memory is being created here, it is queued instead.
    func resume(_ p: Place) {
        if job.running && !job.isFor(p) { enqueue(p); return }
        if busy("continue “\(p.title)”") { return }
        fresh.remove(p.package?.lastPathComponent ?? "")
        // sample: the video may be missing - the "sample" step downloads it
        guard let video = prepare(p), FileManager.default.fileExists(atPath: video.path) || p.sample != nil else {
            job.failedStep = .step(.frames); screen = .working(p); return
        }
        screen = .working(p); job.start(video: video, dir: p.dir)
    }

    /// The memory last left for the home screen: Go › Forward (⌘]) opens it again, like a browser's forward.
    var lastOpened: Place? = nil
    /// Back to the home screen (Go › Back, ⌘[, and the screens' own back buttons), remembering the memory for goForward.
    func goBack() {
        switch screen {
        case .working(let p), .viewing(let p): lastOpened = p
        case .home: return
        }
        reload(); screen = .home
    }
    /// From the home screen: the memory last left with goBack, as it is now in the list (gone from it: nothing).
    func goForward() {
        guard screen == .home, let last = lastOpened else { return }
        let dir = last.dir.standardizedFileURL.path
        guard let p = places.first(where: { $0.dir.standardizedFileURL.path == dir }) else { lastOpened = nil; return }
        open(p)
    }
    var canGoForward: Bool { screen == .home && lastOpened != nil }

    func open(_ p: Place) {
        if !p.supported { notice = "“\(p.title)” wasn't made with Memorooms, so it can't be opened here."; return }
        fresh.remove(p.package?.lastPathComponent ?? "")
        if p.done {                                                           // also with recordings added: the old version + “Rebuild” (RebuildBanner)
            screen = .viewing(p)
        } else if job.running {
            screen = .working(p)                                              // another one running: its own screen offers the queue
        } else {
            job.show(p.dir); screen = .working(p)                             // not running: “Start” / “Continue” / “Try again” on the place screen
        }
    }

    /// Rename: the memory's folder or file in the library (its name = memory name; a copy or foreign splat - also its state folder) and title in
    /// the working folder's place.json. The working folder is unchanged. The memory open on the screen: the renamed one there (its paths moved).
    func rename(_ p: Place, to name: String) {
        let newTitle = name.trimmingCharacters(in: .whitespacesAndNewlines), fileManager = FileManager.default
        guard !newTitle.isEmpty, newTitle != p.title else { return }
        var moved: URL? = nil                                                 // its folder or file under the new name
        if let file = p.package ?? p.file {
            let newFile = Library.freeURL(newTitle, ext: file.pathExtension, except: file)
            guard (try? fileManager.moveItem(at: file, to: newFile)) != nil else { notice = "Could not rename “\(p.title)”."; return }
            moved = newFile
            if p.package != nil {                                             // its working folder pointing at it, its splat named like the memory
                if PlaceInfo.load(p.dir)?.package != nil { Library.claim(p.dir, newFile) }
                let splat = Library.splat(newFile), named = Library.splatURL(newFile)
                if splat != named, fileManager.fileExists(atPath: splat.path), !fileManager.fileExists(atPath: named.path) {
                    do { try fileManager.moveItem(at: splat, to: named) } catch { logError("could not rename \(splat.path): \(error)") }
                }
            }
            let isImported = p.dir.deletingLastPathComponent().standardizedFileURL == Brand.imported.standardizedFileURL
            if isImported, fileManager.fileExists(atPath: p.dir.path) {
                do { try fileManager.moveItem(at: p.dir, to: Brand.imported.appendingPathComponent(newFile.lastPathComponent)) } catch {
                    logError("could not move the state folder of “\(p.title)” (\(p.dir.path)): \(error)")   // the renamed file gets a new one
                }
            }
        }
        if var info = PlaceInfo.load(p.dir) {
            let placeJSON = URL(fileURLWithPath: p.files.placeJSON)           // only the name; the rest unchanged
            info.title = newTitle
            do { try JSONEncoder().encode(info).write(to: placeJSON) } catch {
                logError("could not save the new name in \(placeJSON.path): \(error)")
                notice = "Could not save the new name of “\(p.title)”."
            }
        }
        reload()
        let key = (moved ?? p.package ?? p.file ?? p.dir).standardizedFileURL.path
        if case .viewing(let shown) = screen, shown.id == p.id,
           let renamed = places.first(where: { ($0.package ?? $0.file ?? $0.dir).standardizedFileURL.path == key }) { screen = .viewing(renamed) }
    }

    /// To the Trash: the memory's folder (with its recordings) or file in the library and the working folder (or a copy's state folder).
    func trash(_ p: Place) {
        let fileManager = FileManager.default
        var failed = false
        for url in [p.package ?? p.file, fileManager.fileExists(atPath: p.dir.path) ? p.dir : nil].compactMap({ $0 }) {
            do { try fileManager.trashItem(at: url, resultingItemURL: nil) } catch { failed = true; logError("could not move \(url.path) to the Trash: \(error)") }
        }
        dequeue(p)
        if failed { notice = "Could not move “\(p.title)” to the Trash." }
        reload()
    }

}
