// Program window (livesplat without arguments) for non-technical people, in English, without jargon: start screen (choosing a video, recording
// tips, saved places), video chosen (thumbnail, estimated time), working (4 stages instead of 10 steps, video frames on screen,
// time remaining, details hidden), done (walking through the place, Preview.swift). Processing: `livesplat run` as a child process
// (the same executable; state and progress from <place>/status.json - RunStatus, Progress.swift; process output only for the log view). The window is created by AppKit (a SwiftUI WindowGroup
// in a program outside a .app bundle sometimes doesn't open a window).
import AVFoundation
import AppKit
import CoreImage
import ImageIO
import SwiftUI
import UniformTypeIdentifiers
import UserNotifications

enum Brand {
    static let name = "Memorooms"
    static let tagline = "Keep the places you've lived in. Walk through them again, years from now."
    /// Places: ~/Library/Application Support/Memorooms/Places/<name> (places in ~/LiveSplat are visible too).
    /// Compatibility with data written by earlier versions: an Application Support/Lived In directory is moved on first use, with a symlink
    /// left at the old location (places' place.json and video.json hold full paths to the videos).
    static let places: URL = {
        let fileManager = FileManager.default, base = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let oldDir = base.appendingPathComponent("Lived In"), newDir = base.appendingPathComponent(name)
        func isSymlink(_ url: URL) -> Bool { (try? fileManager.destinationOfSymbolicLink(atPath: url.path)) != nil }
        if !fileManager.fileExists(atPath: newDir.path), !isSymlink(oldDir), fileManager.fileExists(atPath: oldDir.path) {
            if (try? fileManager.moveItem(at: oldDir, to: newDir)) != nil { try? fileManager.createSymbolicLink(at: oldDir, withDestinationURL: newDir) }
        }
        return newDir.appendingPathComponent("Places")
    }()
    static var legacy: URL { FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("LiveSplat") }
    /// Preview state of memories without a working folder on this Mac (a file from someone else; settings, thumbnail): Application Support/Memorooms/Imported/<file>.
    static var imported: URL { places.deletingLastPathComponent().appendingPathComponent("Imported") }
}

final class AppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    var app: AppModel!
    func applicationDidFinishLaunching(_ n: Notification) {
        MainActor.assumeIsolated {
            app = AppModel()
            window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1100, height: 760), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                              backing: .buffered, defer: false)
            window.title = Brand.name; window.titleVisibility = .hidden; window.toolbarStyle = .unified; window.minSize = NSSize(width: 900, height: 640)
            let host = NSHostingView(rootView: RootView().environmentObject(app).environmentObject(app.job).environmentObject(app.peer))
            host.sceneBridgingOptions = [.toolbars]                              // SwiftUI .toolbar buttons (HomeView) in the window's title bar
            window.contentView = host
            window.center(); window.setFrameAutosaveName("main")
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            if Bundle.main.bundleIdentifier != nil { UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in } }
            if let shotPath = ProcessInfo.processInfo.environment["LIVESPLAT_SHOT"] {   // diagnostics: window snapshot (without Metal layers) after 4 s
                DispatchQueue.main.asyncAfter(deadline: .now() + 4) { [app, window] in
                    guard let app, let size = window?.contentView?.bounds.size else { return }
                    let screenView: AnyView = app.screen == .home ? AnyView(HomeView(scroll: false)) : AnyView(RootView())
                    let content = screenView.environmentObject(app).environmentObject(app.job).environmentObject(app.peer)
                        .frame(width: size.width).background(Color(nsColor: .windowBackgroundColor))
                    let renderer = ImageRenderer(content: content); renderer.scale = 2
                    if let image = renderer.nsImage, let tiff = image.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff) {
                        try? bitmap.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: shotPath))
                    }
                }
            }
        }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }

    /// Quitting during processing: a prompt; “Quit” stops the run cleanly (like Pause - finished steps are kept,
    /// “Continue” after relaunch finishes the rest) and only then quits the app (after 10 s at most).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            guard let app, app.job.running else { return .terminateNow }
            let alert = NSAlert()
            alert.messageText = "A memory is being created"
            alert.informativeText = "If you quit now, “\(app.job.title)” stops. Everything finished so far is kept, and you can continue it the next time you open Memorooms."
            alert.addButton(withTitle: "Keep Working"); alert.addButton(withTitle: "Quit")
            guard alert.runModal() == .alertSecondButtonReturn else { return .terminateCancel }
            var replied = false
            func reply() { if !replied { replied = true; NSApp.reply(toApplicationShouldTerminate: true) } }   // whichever comes first: run stopped or 10 s
            app.job.afterStop = { reply() }
            app.job.stop()
            DispatchQueue.main.asyncAfter(deadline: .now() + 10) { reply() }
            return .terminateLater
        }
    }
    func applicationWillTerminate(_ n: Notification) { MainActor.assumeIsolated { app?.job.stop() } }
}

/// Launches the window (from main.swift).
@MainActor func runGUI() -> Never {
    let application = NSApplication.shared, delegate = AppDelegate()
    application.setActivationPolicy(.regular); application.delegate = delegate
    let menu = NSMenu(), appItem = NSMenuItem(), appMenu = NSMenu()          // app menu: Hide (⌘H), Quit (⌘Q)
    appMenu.addItem(withTitle: "Hide \(Brand.name)", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
    appMenu.addItem(withTitle: "Quit \(Brand.name)", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    appItem.submenu = appMenu; menu.addItem(appItem); application.mainMenu = menu
    withExtendedLifetime(delegate) { application.run() }
    exit(0)
}

// MARK: - places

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
    var done: Bool { file != nil || Result.find(dir.path) != nil }
    /// Splat: the library file; places from older versions not yet moved - splat/<name>.ply in the folder (Result).
    var splat: String { file?.path ?? Result.find(dir.path) ?? Result.path(dir.path) }
    var thumb: URL { dir.appendingPathComponent("thumb.jpg") }
    /// The Zip-NeRF sample the memory was made from (place.json "sample"), otherwise nil.
    var sample: Samples.Item? { Samples.of(dir.path) }
    /// Memory from a sample (working folder with "sample" or a file with memorooms.credit) - not the user's own recording.
    var isSample: Bool { credit != nil || sample != nil }
    /// Horizontal field of view of the video (°) from the lens measured by COLMAP (video.json after step 3); before that nil (only an assumed 95° exists).
    var fieldOfView: Double? {
        guard FileManager.default.fileExists(atPath: dir.path + "/.done_colmap"),
              let videoJSON = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("video.json")))) as? [String: Any],
              let width = videoJSON["width"] as? Double ?? (videoJSON["width"] as? Int).map(Double.init),
              let focal = videoJSON["f"] as? Double, focal > 0 else { return nil }
        return 2 * atan(width / 2 / focal) * 180 / .pi
    }
    /// Video not from the 0.5× lens (angle < 80°; iPhone ultra wide ~95-100°, main 1× ~65°): works, but room coverage is usually weaker.
    var narrowLens: Bool { (fieldOfView ?? 95) < 80 }
    static let narrowNote = "This video was filmed with the 1× camera. It will still work, but the 0.5× camera usually captures more of the room."

    /// Path of the recording (place.json, otherwise "source" in video.json).
    var video: String? {
        func fromVideoJSON() -> String? {
            let json = try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("video.json")))
            return (json as? [String: Any])?["source"] as? String
        }
        let path = PlaceInfo.load(dir)?.video ?? fromVideoJSON()
        return path.map { Paths.relocate($0, D: dir.path) }
    }
}

/// sample: Zip-NeRF sample id; allFrames: all frames are keyframes (samples, photo folders - no picking of the sharpest, Masks.allFrames).
struct PlaceInfo: Codable {
    var title: String; let video: String; let created: Date; var sample: String? = nil; var allFrames: Bool? = nil
    /// <dir>/place.json, nil when missing or unreadable.
    static func load(_ dir: URL) -> PlaceInfo? {
        (try? Data(contentsOf: dir.appendingPathComponent("place.json"))).flatMap { try? JSONDecoder().decode(PlaceInfo.self, from: $0) }
    }
}

enum Screen: Equatable { case home, chosen(URL), working(Place), viewing(Place) }

@MainActor final class AppModel: ObservableObject {
    @Published var screen = Screen.home
    @Published var places = [Place]()
    @Published var notice: String? = nil
    /// Samples removed from the grid by the user (UserDefaults; they don't come back).
    @Published var hiddenSamples = Set(UserDefaults.standard.stringArray(forKey: "hiddenSamples") ?? []) {
        didSet { UserDefaults.standard.set(Array(hiddenSamples).sorted(), forKey: "hiddenSamples") }
    }
    @Published var copying = false                                         // copying the chosen video into the place folder (start)
    let job = Job()
    let peer = PeerReceiver()                                                 // receiving recordings from the iPhone (Peer.swift)

    /// Receiving from the iPhone turned on / off by the user (the “+” tile); always off after relaunch.
    func receive(_ on: Bool) { if on { peer.start() } else { peer.stop() } }

    init() {
        reload()
        peer.onSession = { [weak self] dir, video in                           // session received: place in the list, not started
            guard let self else { return }
            self.reload(); let name = dir.lastPathComponent                    // the received place shows as a tile; a dialog only on error
            if !video { self.notice = "Received “\(name)” from your iPhone, but it has no video, so it cannot be turned into a memory here." }
            self.notify("Received from iPhone", video ? "“\(name)” is ready to start." : "“\(name)” has no video.")
        }
                                                                              // listening only after choosing “From your iPhone” in the “+” tile, never at launch
        let args = CommandLine.arguments                                      // livesplat gui <folder>: go straight to this place
        if args.count > 2 && args[1] == "gui" {
            let p = place(URL(fileURLWithPath: args[2]))
            if ProcessInfo.processInfo.environment["LIVESPLAT_DEMO"] == "working" { job.demo(p.dir); screen = .working(p) }   // diagnostics: working screen
            else if p.done { screen = .viewing(p) } else { job.show(p.dir); screen = .working(p) }
        }
        job.onFinish = { [weak self] ok in
            guard let self, case .working(let p) = self.screen else { self?.reload(); return }
            self.reload()
            let updated = self.places.first { $0.dir.standardizedFileURL == p.dir.standardizedFileURL } ?? p   // now with its file in the library
            if ok { self.screen = .viewing(updated); self.notify("Your memory is ready", "\(updated.title) is ready to walk through.") }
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
        return Place(dir: dir, title: info?.title ?? dir.lastPathComponent, created: info?.created ?? made)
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
                let stateDir = Brand.imported.appendingPathComponent(file.lastPathComponent)
                if let id = meta.id, owner[id] != nil, !fileManager.fileExists(atPath: stateDir.appendingPathComponent("thumb.jpg").path) {
                    try? fileManager.createDirectory(at: stateDir, withIntermediateDirectories: true)
                    try? fileManager.copyItem(at: Brand.places.appendingPathComponent(id).appendingPathComponent("thumb.jpg"), to: stateDir.appendingPathComponent("thumb.jpg"))
                }
                out.append(Place(dir: stateDir, title: title, created: made, file: file, generated: meta.created, supported: meta.start != nil, credit: meta.credit))
            }
        }
        for base in [Brand.places, Brand.legacy] {
            for name in (try? fileManager.contentsOfDirectory(atPath: base.path)) ?? [] where !(base == Brand.places && claimed.contains(name)) {
                let dir = base.appendingPathComponent(name)
                if fileManager.fileExists(atPath: dir.path + "/.done_train") && Result.find(dir.path) == nil { continue }
                if fileManager.fileExists(atPath: dir.path + "/place.json") || fileManager.fileExists(atPath: dir.path + "/run.log") {
                    let p = place(dir); out.append(p)
                    if !fileManager.fileExists(atPath: p.thumb.path), let video = p.video, fileManager.fileExists(atPath: video) {   // no thumbnail: from the video, then refresh
                        Thumbs.save(URL(fileURLWithPath: video), to: p.thumb) { [weak self] in Task { @MainActor in self?.objectWillChange.send() } }
                    }
                }
            }
        }
        places = out.sorted { $0.created > $1.created }
    }

    /// A video or a photo directory (at least 10); otherwise a message.
    func choose(_ u: URL) {
        if Thumbs.isFolder(u) && Frames.photos(u.path).count < 10 { notice = "“\(u.lastPathComponent)” has no photos to use. Choose a video or a folder with at least 10 photos."; return }
        screen = .chosen(u)
    }

    /// New place from a video: folder, thumbnail, description; processing starts. The video (or photo folder) is copied to <place>/capture
    /// (sandbox: access to the chosen file expires when the app quits, and pipeline steps are separate processes; on the same
    /// APFS volume the copy is a clone - takes no space). It stays, like iPhone recordings (for reprocessing).
    func start(_ video: URL) {
        if busy("start this one") { return }
        let title = Thumbs.title(video), fileManager = FileManager.default
        var placeDir = Brand.places.appendingPathComponent(title), number = 2         // first free name: “title”, “title 2”, …
        while fileManager.fileExists(atPath: placeDir.path) { placeDir = Brand.places.appendingPathComponent("\(title) \(number)"); number += 1 }
        let captureDir = placeDir.appendingPathComponent("capture"), local = captureDir.appendingPathComponent(video.lastPathComponent)
        try? fileManager.createDirectory(at: captureDir, withIntermediateDirectories: true)
        let info = PlaceInfo(title: title, video: local.path, created: Date(), allFrames: Thumbs.isFolder(video) ? true : nil)
        try? JSONEncoder().encode(info).write(to: placeDir.appendingPathComponent("place.json"))
        Thumbs.save(video, to: placeDir.appendingPathComponent("thumb.jpg"))
        let p = place(placeDir); reload()
        screen = .working(p); copying = true
        Task.detached {
            let ok = (try? FileManager.default.copyItem(at: video, to: local)) != nil
            await MainActor.run {
                self.copying = false
                if ok { self.job.start(video: local, dir: placeDir) } else { self.job.failedStep = "frames" }
            }
        }
    }

    /// New place from a Zip-NeRF sample: folder with place.json ("sample") and a thumbnail; the first pipeline step downloads the video (Samples.run).
    /// Processing in progress (here or in another copy of the app): a message instead of a second one at once.
    func busy(_ what: String) -> Bool {
        guard job.running || Pipeline.busy() else { return false }
        notice = "Another memory is being created right now. You can \(what) when it's done."; return true
    }

    func startSample(_ sample: Samples.Item) {
        if busy("try the sample") { return }
        let fileManager = FileManager.default, title = "\(sample.title) (sample)"
        var placeDir = Brand.places.appendingPathComponent("sample-\(sample.id)"), number = 2
        while fileManager.fileExists(atPath: placeDir.path) { placeDir = Brand.places.appendingPathComponent("sample-\(sample.id) \(number)"); number += 1 }
        let video = placeDir.appendingPathComponent("capture/video.mov")
        try? fileManager.createDirectory(at: video.deletingLastPathComponent(), withIntermediateDirectories: true)
        let info = PlaceInfo(title: title, video: video.path, created: Date(), sample: sample.id, allFrames: true)
        try? JSONEncoder().encode(info).write(to: placeDir.appendingPathComponent("place.json"))
        if let thumb = Samples.thumb(sample.id) { try? fileManager.copyItem(at: thumb, to: placeDir.appendingPathComponent("thumb.jpg")) }
        let p = place(placeDir); reload()
        screen = .working(p); job.start(video: video, dir: placeDir)
    }

    /// Finishing an interrupted place (completed steps are skipped).
    func resume(_ p: Place) {
        if busy("continue “\(p.title)”") { return }
        // sample: the video may be missing - the "sample" step downloads it
        guard let video = p.video, FileManager.default.fileExists(atPath: video) || p.sample != nil else {
            job.failedStep = "frames"; screen = .working(p); return
        }
        screen = .working(p); job.start(video: URL(fileURLWithPath: video), dir: p.dir)
    }

    func open(_ p: Place) {
        if !p.supported { notice = "“\(p.title)” wasn't made with Memorooms, so it can't be opened here."; return }
        if p.done {
            screen = .viewing(p)
        } else if job.running {
            if job.isFor(p) { screen = .working(p) } else { notice = "Another memory is being created right now. You can continue “\(p.title)” when it's done." }
        } else {
            job.show(p.dir); screen = .working(p)                             // not started: “Continue” / “Try again” on the place screen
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
                try? fileManager.moveItem(at: p.dir, to: Brand.imported.appendingPathComponent(newFile.lastPathComponent))
            }
        }
        if fileManager.fileExists(atPath: p.dir.appendingPathComponent("place.json").path) {
            let placeJSON = p.dir.appendingPathComponent("place.json")         // only the name; the rest (sample, allFrames) unchanged
            var info = PlaceInfo.load(p.dir) ?? PlaceInfo(title: newTitle, video: p.video ?? "", created: p.created)
            info.title = newTitle
            try? JSONEncoder().encode(info).write(to: placeJSON)
        }
        reload()
    }

    /// To the Trash: the library file and the working folder (or a foreign splat's state folder).
    func trash(_ p: Place) {
        let fileManager = FileManager.default
        if let file = p.file { try? fileManager.trashItem(at: file, resultingItemURL: nil) }
        if fileManager.fileExists(atPath: p.dir.path) { try? fileManager.trashItem(at: p.dir, resultingItemURL: nil) }
        reload()
    }

    func notify(_ title: String, _ body: String) {
        guard Bundle.main.bundleIdentifier != nil, !NSApp.isActive else { return }
        let content = UNMutableNotificationContent(); content.title = title; content.body = body; content.sound = .default
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil))
    }
}

enum Thumbs {
    static func isFolder(_ u: URL) -> Bool { (try? u.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true }
    /// Place name: the video or directory name; for a directory named like “images” - the name of the directory above it (e.g. alameda/images -> alameda).
    static func title(_ url: URL) -> String {
        if isFolder(url) {
            let name = url.lastPathComponent, lower = name.lowercased()
            let isGenericName = lower.hasPrefix("images") || ["photos", "pictures", "jpg", "frames"].contains(lower)
            return isGenericName ? url.deletingLastPathComponent().lastPathComponent : name
        }
        return url.deletingPathExtension().lastPathComponent
    }
    /// The directory's middle photo, rotated per EXIF, longer side at most side.
    static func photo(_ dir: URL, side: Int) -> CGImage? {
        let photos = Frames.photos(dir.path)
        guard !photos.isEmpty, let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: photos[photos.count / 2]) as CFURL, nil) else { return nil }
        return CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                                            kCGImageSourceThumbnailMaxPixelSize: side] as CFDictionary)
    }
    static func write(_ image: CGImage, _ out: URL) {
        guard let destination = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary); CGImageDestinationFinalize(destination)
    }
    /// Frame from the 3rd second of the video (or the directory's middle photo) as JPEG (place thumbnail).
    static func save(_ video: URL, to out: URL, done: (@Sendable () -> Void)? = nil) {
        if isFolder(video) {
            DispatchQueue.global().async { if let image = photo(video, side: 960) { write(image, out) }; done?() }
            return
        }
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: video))
        generator.appliesPreferredTrackTransform = true; generator.maximumSize = CGSize(width: 960, height: 960)
        generator.generateCGImageAsynchronously(for: CMTime(seconds: 3, preferredTimescale: 600)) { image, _, _ in
            // like write(), but done is not called when writing fails
            guard let image, let destination = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
            CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary); CGImageDestinationFinalize(destination)
            done?()
        }
    }
    /// Estimated number of training frames: photo directory - as many as there are photos; video - nil (from the duration, Job.KEYS_PER_SECOND).
    static func frames(_ video: URL, seconds: Double) -> Int? { isFolder(video) ? Int((seconds * Masks.KEYFRAME_RATE).rounded()) : nil }
    /// Video duration (s); photo directory: as long as a video with the same number of keyframes (Masks.KEYFRAME_RATE per second).
    static func duration(_ video: URL) async -> Double {
        if isFolder(video) { return Double(Frames.photos(video.path).count) / Masks.KEYFRAME_RATE }
        return (try? await AVURLAsset(url: video).load(.duration).seconds) ?? 0
    }
}

// MARK: - run

/// Pipeline run in a child process: steps, progress, log.
@MainActor final class Job: ObservableObject {
    enum State { case pending, running, done, skipped, failed }
    struct Step: Identifiable { let id: String; var weight: Double; var state = State.pending; var frac = 0.0 }
    /// User-visible stage: name, description, symbol, pipeline steps.
    struct Stage { let title: String; let detail: String; let symbol: String; let steps: [String] }
    // weights = typical step time (s; colmap: GPU SIFT + our mapper) - for overall progress and time remaining
    static let plan: [(String, Double)] = [("sample", 60), ("models", 120), ("frames", 10), ("masks", 75), ("colmap", 250), ("scale", 3), ("session", 15), ("depth", 300), ("split", 9),
                                          ("depth_cons", 20), ("init", 105), ("train", 790)]
    // scaling weights to the recording (measured): steps other than training ~ video duration (plan weights for
    // REF_SECONDS s of video), training ~ number of steps (Trainer.steps from the frame count; ~KEYS_PER_SECOND keyframes per second of video)
    static let REF_SECONDS = 140.0, KEYS_PER_SECOND = 9.0, TRAIN_STEP_SECONDS = 0.07
    /// Typical step times for a recording (s): seconds - video duration, frames - training frames (nil: from the video duration).
    static func weights(seconds: Double, frames: Int? = nil) -> [String: Double] {
        let frameCount = frames ?? Int(seconds * KEYS_PER_SECOND)
        var weights = [String: Double]()
        for (id, base) in plan {
            switch id {
            case "models", "sample": weights[id] = base                     // downloads: independent of the recording
            case "train": weights[id] = Double(Trainer.steps(frames: max(1, frameCount))) * TRAIN_STEP_SECONDS
            default: weights[id] = max(1, base * seconds / REF_SECONDS)
            }
        }
        return weights
    }
    /// Estimated time of the whole run (s, without downloading models).
    static func estimate(seconds: Double, frames: Int? = nil) -> Double {
        let processing = weights(seconds: seconds, frames: frames).filter { $0.key != "models" && $0.key != "sample" }
        return processing.values.reduce(0, +)
    }
    private var seconds: Double? = nil
    /// Step weights for this recording (progress and time remaining); frames: number of training frames, once known (split.json).
    func rescale(seconds s: Double, frames: Int? = nil) {
        guard s > 0 else { return }
        seconds = s; let weights = Job.weights(seconds: s, frames: frames)
        for i in steps.indices { if let weight = weights[steps[i].id] { steps[i].weight = weight } }
    }
    /// Number of the place's training frames (after the split step), otherwise nil.
    static func trainFrames(_ dir: URL) -> Int? {
        let split = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("session/split.json")))) as? [String: Any]
        return (split?["train"] as? [Any])?.count
    }
    /// The "Getting ready" stage is visible only when models need downloading (step "models" skipped = stage hidden, WorkingView).
    static let stages = [
        Stage(title: "Downloading the sample", detail: "A video made from the Zip-NeRF dataset by Google Research. Not recorded by Memorooms.", symbol: "arrow.down.circle", steps: ["sample"]),
        Stage(title: "Getting ready", detail: "Downloading the machine vision models. Only needed this once.", symbol: "arrow.down.circle", steps: ["models"]),
        Stage(title: "Watching your video", detail: "Picking the sharpest moments and leaving out people.", symbol: "film", steps: ["frames", "masks"]),
        Stage(title: "Retracing your steps", detail: "Working out where you stood and where you looked.", symbol: "figure.walk", steps: ["colmap", "scale", "session"]),
        Stage(title: "Measuring the room", detail: "Finding how far away every wall and object is.", symbol: "ruler", steps: ["depth", "split", "depth_cons"]),
        Stage(title: "Rebuilding the room", detail: "Shaping the room in 3D until it looks just like your video.", symbol: "cube.transparent", steps: ["init", "train"]),
    ]

    @Published var steps = Job.plan.map { Step(id: $0.0, weight: $0.1) }
    @Published var log = [String]()
    @Published var running = false
    @Published var failedStep: String? = nil
    @Published var started: Date? = nil
    @Published var now = Date()
    var dir: URL? = nil
    /// Whether the run is for this place (path comparison: the folder URL may or may not have a trailing “/”, depending on whether the folder already existed).
    func isFor(_ p: Place) -> Bool { dir.map { $0.standardizedFileURL.path == p.dir.standardizedFileURL.path } ?? false }
    var onFinish: ((Bool) -> Void)? = nil
    var afterStop: (() -> Void)? = nil                                       // after the process ends (quitting the app mid-run)
    /// Name of the memory in progress (place.json), for messages.
    var title: String {
        guard let d = dir else { return "this memory" }
        return (try? Data(contentsOf: d.appendingPathComponent("place.json"))).flatMap { try? JSONDecoder().decode(PlaceInfo.self, from: $0) }?.title ?? d.lastPathComponent
    }
    var startFrac = 0.0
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
    var overall: Double { Job.weightedFraction(steps) }
    var elapsed: Double { started.map { now.timeIntervalSince($0) } ?? 0 }
    /// Time remaining from this run's pace (after the first minute), before that nil.
    var eta: Double? {
        let doneThisRun = overall - startFrac
        guard running, doneThisRun > 0.01, elapsed > 60 else { return nil }
        return elapsed / doneThisRun * (1 - overall)
    }

    func stageFrac(_ stage: Stage) -> Double { Job.weightedFraction(steps.filter { stage.steps.contains($0.id) }) }
    /// Step done: a marker in the place folder; models - shared by all places.
    static func finished(_ id: String, _ d: URL) -> Bool {
        if id == "sample" && Samples.of(d.path) == nil { return true }        // regular place: the sample step doesn't apply
        return id == "models" ? ModelStore.ready : FileManager.default.fileExists(atPath: d.path + "/.done_\(id)")
    }
    /// A step that doesn't occur in this place or leaves no marker (models, sample in a regular place): “skipped”, not “done”.
    static func skippable(_ id: String, _ d: URL) -> Bool { id == "models" || (id == "sample" && Samples.of(d.path) == nil) }

    func stageState(_ stage: Stage) -> State {
        let stageSteps = steps.filter { stage.steps.contains($0.id) }
        if stageSteps.contains(where: { $0.state == .failed }) { return .failed }
        if stageSteps.allSatisfy({ $0.state == .done || $0.state == .skipped }) { return .done }
        if running && stageSteps.contains(where: { $0.state == .running || $0.state == .done || $0.state == .skipped }) { return .running }
        return .pending
    }

    /// Human-friendly error: what happened and what to do.
    var problem: (title: String, advice: String)? {
        guard let f = failedStep else { return nil }
        switch f {
        case "sample": return ("We couldn't download the sample.", "Check your internet connection and try again. What's already downloaded is kept.")
        case "models": return ("We couldn't download what's needed.", "Memorooms downloads its machine vision models the first time it makes a memory. Check your internet connection and try again.")
        case "frames": return ("We couldn't open this video.", "Try another video file, or record a new one with your phone's camera app.")
        case "colmap", "scale", "session":
            return ("We couldn't retrace how you moved.", "This usually means the video moves too fast or the room is too dark. Try recording again: walk slowly, turn gently, and switch on the lights.")
        case "stopped": return ("Paused.", "You can continue any time - everything finished so far is kept.")
        default: return ("Something went wrong.", "Try again. If it keeps happening, record the room again.")
        }
    }

    /// Demo state (working-screen screenshot without computing): two stages done, the third halfway, 25 min since start.
    func demo(_ placeDir: URL) {
        dir = placeDir
        let runningIndex = 6
        for i in steps.indices {
            if i < runningIndex { steps[i].state = .done } else if i == runningIndex { steps[i].state = .running } else { steps[i].state = .pending }
            steps[i].frac = i == runningIndex ? 0.5 : 0
        }
        running = true; started = Date().addingTimeInterval(-1500); now = Date()
    }

    /// Place state without running: steps from markers, failed step from status.json; otherwise (stopped, interrupted, no file) - paused.
    func show(_ placeDir: URL) {
        guard !running else { return }
        dir = placeDir; log = []; started = nil
        for i in steps.indices {
            let id = steps[i].id
            if !Job.finished(id, placeDir) { steps[i].state = .pending }
            else if Job.skippable(id, placeDir) { steps[i].state = .skipped }
            else { steps[i].state = .done }
            steps[i].frac = 0
        }
        let status = RunStatus.load(placeDir.path), failed = status?.state == .failed ? status?.step : nil
        if let failed, let i = steps.firstIndex(where: { $0.id == failed }) { steps[i].state = .failed; failedStep = failed } else { failedStep = "stopped" }
    }

    func start(video: URL, dir placeDir: URL) {
        guard !running else { return }
        dir = placeDir; log = []; failedStep = nil
        // step weights for the recording duration
        let knownFrames = Job.trainFrames(placeDir)
        if let sample = Samples.of(placeDir.path), !FileManager.default.fileExists(atPath: video.path) {
            rescale(seconds: sample.seconds, frames: knownFrames ?? Int(sample.seconds * 5))   // sample: video not downloaded yet (5 fps)
        } else {
            Task { [weak self] in
                let duration = await Thumbs.duration(video)
                self?.rescale(seconds: duration, frames: knownFrames ?? Thumbs.frames(video, seconds: duration))
            }
        }
        for i in steps.indices {
            steps[i].state = Job.finished(steps[i].id, placeDir) ? .skipped : .pending; steps[i].frac = 0
        }
        let process = Process()
        process.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
        process.arguments = ["run", video.path, placeDir.path]
        var env = ProcessInfo.processInfo.environment
        env["LIVESPLAT_MODELS"] = Paths.models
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
        do { try process.run() } catch { failedStep = "unknown"; return }
        proc = process; running = true; started = Date(); now = Date(); startFrac = overall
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
        for i in steps.indices {
            guard let stepStatus = status.steps[steps[i].id] else { continue }
            switch stepStatus.state {
            case .running:
                let trainingStarts = steps[i].state != .running && steps[i].id == "train"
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
            let failed = status?.step ?? steps.first { $0.state == .running }?.id
            for i in steps.indices where steps[i].state == .running || steps[i].id == failed {
                if steps[i].state != .done && steps[i].state != .skipped { steps[i].state = .failed }
            }
            if stopping || status?.state == .stopped || status == nil { failedStep = "stopped" } else { failedStep = failed ?? "unknown" }
        }
        stopping = false
        onFinish?(ok)
        afterStop?(); afterStop = nil
    }
}

func humanTime(_ seconds: Double) -> String {
    let minutes = Int((seconds / 60).rounded())
    if minutes < 1 { return "less than a minute" }
    if minutes < 60 { return minutes == 1 ? "about 1 minute" : "about \(minutes) minutes" }
    let hours = minutes / 60, restRounded = (minutes % 60 + 2) / 5 * 5        // remaining minutes, rounded to 5
    return "about \(hours) hour\(hours > 1 ? "s" : "")" + (restRounded > 0 && restRounded < 60 ? " \(restRounded) minutes" : "")
}

// MARK: - views

struct RootView: View {
    @EnvironmentObject var app: AppModel
    var body: some View {
        Group {
            switch app.screen {
            case .home: HomeView()
            case .chosen(let u): ChosenView(video: u)
            case .working(let p): WorkingView(place: p)
            case .viewing(let p): PlaceViewer(place: p) { app.reload(); app.screen = .home }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
        .animation(.easeInOut(duration: 0.25), value: app.screen)
    }
}

/// Choosing a video or a photo directory (system dialog).
@MainActor func pickVideo() -> URL? {
    let p = NSOpenPanel(); p.allowedContentTypes = [.movie, .folder]; p.canChooseDirectories = true
    p.message = "Choose a video of a room, or a folder of photos taken in order"; p.prompt = "Choose"
    return p.runModal() == .OK ? p.url : nil
}

/// Main screen: window title bar (“How to Record”),
/// full-width grid of places (Zip-NeRF samples at the end, SampleCard); a video can be dropped anywhere on the window.
struct HomeView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var peer: PeerReceiver
    @State var dropping = false
    var scroll = true                                                         // false: no scrolling (diagnostic snapshot)

    var body: some View {
        VStack(spacing: 0) {
            if scroll { ScrollView { content } } else { content }
        }
        .overlay {
            if dropping {
                RoundedRectangle(cornerRadius: 14).strokeBorder(Color.accentColor, lineWidth: 3).background(Color.accentColor.opacity(0.06))
                    .overlay { Label("Drop a video or a folder of photos to make a memory", systemImage: "film").font(.title3.weight(.semibold)).foregroundStyle(.tint) }
                    .padding(10).allowsHitTesting(false)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $dropping) { items in
            _ = items.first?.loadObject(ofClass: URL.self) { u, _ in
                if let u, Thumbs.isFolder(u) || UTType(filenameExtension: u.pathExtension)?.conforms(to: .movie) == true { Task { @MainActor in app.choose(u) } }
            }
            return true
        }
        .alert(app.notice ?? "", isPresented: Binding(get: { app.notice != nil }, set: { if !$0 { app.notice = nil } })) { Button("OK") {} }
    }

    /// “How to Record” in the “Memories” header row.
    static func tipsButton(_ show: Binding<Bool>) -> some View {
        Button { show.wrappedValue.toggle() } label: { Label("How to Record", systemImage: "questionmark.circle").labelStyle(.titleAndIcon) }
            .popover(isPresented: show, arrowEdge: .bottom) { TipsView().padding(20).frame(width: 560) }
    }

    /// Always a grid of tiles (no separate welcome screen; Zip-NeRF samples at the end).
    var content: some View { PlacesGrid().padding(.horizontal, 32).padding(.vertical, 28) }
}

/// Downloadable Zip-NeRF sample: thumbnail with a “Sample” badge; clicking opens a dialog saying where the video comes from (not our recording),
/// with its size and time, then the download and regular processing (AppModel.startSample).
struct SampleCard: View {
    @EnvironmentObject var app: AppModel
    let sample: Samples.Item
    @State var hovered = false
    @State var asking = false
    @State var deleting = false
    var body: some View {
        Button { asking = true } label: {
            VStack(alignment: .leading, spacing: 10) {
                Color.secondary.opacity(0.12).aspectRatio(4 / 3, contentMode: .fit)
                    .overlay { if let u = Samples.thumb(sample.id), let im = NSImage(contentsOf: u) { Image(nsImage: im).resizable().scaledToFill() } }
                    .overlay(alignment: .topLeading) { SampleBadge().padding(8) }
                    .overlay(alignment: .bottomTrailing) {
                        Label("Try it", systemImage: "arrow.down.circle.fill").font(.callout.weight(.semibold))
                            .padding(.horizontal, 10).padding(.vertical, 5).background(.regularMaterial, in: Capsule()).padding(8).opacity(hovered ? 1 : 0)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(hovered ? 0.25 : 0.08), lineWidth: 1))
                    .shadow(color: .black.opacity(hovered ? 0.18 : 0.08), radius: hovered ? 10 : 4, y: hovered ? 4 : 2)
                VStack(alignment: .leading, spacing: 4) {
                    Text(sample.title).font(.body.weight(.semibold)).lineLimit(1)
                    Text("Sample from Zip-NeRF · Google Research").font(.caption).foregroundStyle(.secondary).lineLimit(1)
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain).help(Samples.notOurs)
        .contextMenu { remove }
        .overlay(alignment: .topTrailing) {                                    // like “…” on memory tiles
            if hovered {
                Menu { remove } label: { Image(systemName: "ellipsis").font(.body.weight(.bold)).frame(width: 26, height: 26) }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                    .background(.regularMaterial, in: Circle()).padding(8)
            }
        }
        .onHover { hovered = $0 }
        .animation(.easeOut(duration: 0.15), value: hovered)
        .popover(isPresented: $asking, arrowEdge: .bottom) { ask }
        .confirmationDialog("Delete the “\(sample.title)” sample?", isPresented: $deleting) {
            Button("Delete", role: .destructive) { app.hiddenSamples.insert(sample.id) }
        } message: { Text("It won't be shown here again.") }
    }

    var remove: some View { Button("Delete…", role: .destructive) { deleting = true } }   // like “Delete…” for memories: with confirmation

    var ask: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Try the \(sample.title) sample").font(.headline)
            Text(Samples.notOurs).fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 14) {
                Link("Zip-NeRF project", destination: Samples.projectURL)
                Link("CC BY 4.0 license", destination: Samples.licenseURL)
            }.font(.callout)
            Text("Memorooms downloads the video (\(sample.sizeText)) and then makes a memory from it on your Mac."
                 + (ModelStore.ready ? "" : " The first time, it also downloads its machine vision models (\(ModelStore.sizeText))."))
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            HStack {
                Spacer()
                Button("Cancel") { asking = false }.keyboardShortcut(.cancelAction)
                Button("Download and Make Memory") { asking = false; app.startSample(sample) }.buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
            }
        }
        .padding(18).frame(width: 420)
    }
}

/// “Sample” badge on a sample tile and on memories made from it (not our recording).
struct SampleBadge: View {
    var body: some View {
        Text("Sample").font(.caption.weight(.semibold)).padding(.horizontal, 8).padding(.vertical, 3).background(.regularMaterial, in: Capsule())
    }
}

struct TipsView: View {
    let tips = [("lightbulb", "Switch on the lights", "Bright rooms come out sharp."),
                ("figure.walk", "Walk slowly", "Small steps, turn gently."),
                ("arrow.triangle.2.circlepath", "Go all the way around", "Film every wall, corner and doorway from about 1 m."),
                ("camera.aperture", "Use the 0.5× lens", "It sees more of the room at once.")]
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("How to record a good video").font(.headline)
            LazyVGrid(columns: [GridItem(.flexible(), spacing: 12), GridItem(.flexible(), spacing: 12)], spacing: 12) {
                ForEach(tips, id: \.1) { t in
                    HStack(alignment: .top, spacing: 12) {
                        Image(systemName: t.0).font(.title2).foregroundStyle(.tint).frame(width: 30)
                        VStack(alignment: .leading, spacing: 3) {
                            Text(t.1).font(.subheadline.weight(.semibold))
                            Text(t.2).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 0)
                    }
                    .padding(12).frame(maxWidth: .infinity, minHeight: 78, alignment: .topLeading)
                    .background(RoundedRectangle(cornerRadius: 10).fill(Color.secondary.opacity(0.08)))
                }
            }
        }
    }
}

struct PlacesGrid: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var job: Job
    @State var toDelete: Place? = nil
    @State var renaming: Place? = nil
    @State var newName = ""
    @EnvironmentObject var peer: PeerReceiver
    @State var hovered: String? = nil                                         // tile under the mouse: highlight and the “…” menu
    @State var adding = false                                                 // source choice after clicking the “+” tile
    @State var showTips = false
    var body: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("Memories").font(.title2.weight(.semibold))
                if !app.places.isEmpty { Text("\(app.places.count)").font(.title3).foregroundStyle(.tertiary) }
                Spacer()
                HomeView.tipsButton($showTips)
            }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 230, maximum: 320), spacing: 22)], alignment: .leading, spacing: 26) {
                // receiving on: the “+” tile waits for the iPhone until the user clicks it again (then receiving turns off)
                Button {
                    if peer.denied { PeerReceiver.openSettings() }                     // no local network permission: go to Settings
                    else if peer.on { if peer.incoming == nil { app.receive(false) } } else { adding = true }
                } label: {
                    NewCard(hovered: hovered == NewCard.id, waiting: peer.on, problem: peer.problem, denied: peer.denied)
                }.buttonStyle(.plain).help(peer.denied ? PeerReceiver.deniedText : peer.on ? "Click to stop receiving from your iPhone" : "")
                    .onHover { h in if h { hovered = NewCard.id } else if hovered == NewCard.id { hovered = nil } }
                    .overlay(alignment: .topTrailing) {                                // no permission: cancel receiving (the tile goes back to “+”)
                        if peer.denied { Button("Cancel") { app.receive(false) }.controlSize(.small).padding(8) }
                    }
                    .popover(isPresented: $adding, arrowEdge: .bottom) { sources }
                if let i = peer.incoming, !app.places.contains(where: { $0.dir.lastPathComponent == i.session }) { IncomingCard(incoming: i) }
                ForEach(app.places) { p in
                    let busy = job.running && job.isFor(p)
                    Button { app.open(p) } label: { PlaceCard(place: p, busy: busy, hovered: hovered == p.id) }.buttonStyle(.plain)
                        .contextMenu { menu(p) }
                        .overlay(alignment: .topTrailing) {
                            if hovered == p.id && !busy {
                                Menu { menu(p) } label: { Image(systemName: "ellipsis").font(.body.weight(.bold)).frame(width: 26, height: 26) }
                                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                                    .background(.regularMaterial, in: Circle()).padding(8)
                            }
                        }
                        .onHover { h in if h { hovered = p.id } else if hovered == p.id { hovered = nil } }
                }
                // at the end: downloadable Zip-NeRF samples - always (also next to the user's own memories), except those already added or deleted by the user
                // (“Delete…” on the sample tile)
                let added = Set(app.places.compactMap { $0.sample?.id })
                ForEach(Samples.all.filter { !added.contains($0.id) && !app.hiddenSamples.contains($0.id) }) { SampleCard(sample: $0) }
            }
        }
        .alert("Rename Memory", isPresented: Binding(get: { renaming != nil }, set: { if !$0 { renaming = nil } })) {
            TextField("Name", text: $newName)
            Button("Rename") { if let p = renaming { app.rename(p, to: newName) }; renaming = nil }
            Button("Cancel", role: .cancel) { renaming = nil }
        }
        .confirmationDialog("Move “\(toDelete?.title ?? "")” to the Trash?", isPresented: Binding(get: { toDelete != nil }, set: { if !$0 { toDelete = nil } })) {
            Button("Move to Trash", role: .destructive) { if let p = toDelete { app.trash(p) }; toDelete = nil }
        } message: { Text("You can get it back from the Trash.") }
    }

    /// Two sources for a new memory (the “+” tile).
    var sources: some View {
        VStack(alignment: .leading, spacing: 4) {
            source("From your iPhone", "Record a room with the Memorooms app and send it here", "iphone.radiowaves.left.and.right") { app.receive(true) }
            source("From a video or photos…", "A video of a room, or a folder of photos taken in order", "film") { if let u = pickVideo() { app.choose(u) } }
        }
        .padding(8).frame(width: 340)
    }

    func source(_ title: String, _ detail: String, _ symbol: String, _ act: @escaping () -> Void) -> some View {
        Button { adding = false; act() } label: {
            HStack(spacing: 12) {
                Image(systemName: symbol).font(.title2).foregroundStyle(.tint).frame(width: 34)
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).font(.body.weight(.semibold))
                    Text(detail).font(.caption).foregroundStyle(.secondary)
                }
                Spacer(minLength: 0)
            }
            .padding(10).contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }

    @ViewBuilder func menu(_ p: Place) -> some View {
        Button("Rename…") { newName = p.title; renaming = p }
        Button("Show in Finder") { NSWorkspace.shared.activateFileViewerSelecting([p.file ?? p.dir]) }
        Divider()
        Button("Delete…", role: .destructive) { toDelete = p }.disabled(job.running && job.isFor(p))
    }
}

/// First grid tile: new memory (from the iPhone or from a video / photo directory).
struct NewCard: View {
    static let id = "+"
    var hovered = false
    var waiting = false                                                       // receiving on: “Ready for your iPhone”
    var problem: String? = nil
    var denied = false                                                        // no local network permission: clicking opens Settings
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Color.accentColor.opacity(hovered || waiting ? 0.10 : 0.05).aspectRatio(4 / 3, contentMode: .fit)
                .overlay {
                    if waiting {
                        VStack(spacing: 10) {
                            Image(systemName: problem == nil ? "iphone.radiowaves.left.and.right" : "exclamationmark.triangle").font(.system(size: 34, weight: .light))
                                .foregroundStyle(.tint).symbolEffect(.variableColor.iterative, isActive: problem == nil)
                            Text(denied ? "Turn on Memorooms in\nPrivacy & Security › Local Network" : problem ?? "Open Memorooms on your iPhone\nand tap Send")
                                .font(.caption).multilineTextAlignment(.center).foregroundStyle(.secondary)
                            Text(denied ? "Click to open Privacy & Security" : "Click to stop").font(.caption2).foregroundStyle(denied ? .secondary : .tertiary).opacity(hovered || denied ? 1 : 0)
                        }.padding(12)
                    } else { Image(systemName: "plus").font(.system(size: 40, weight: .light)).foregroundStyle(.tint) }
                }
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.accentColor.opacity(hovered ? 0.6 : 0.35), style: StrokeStyle(lineWidth: 1.5, dash: [6, 4])))
            VStack(alignment: .leading, spacing: 4) {
                Text(denied ? "Allow local network access" : waiting ? "Ready for your iPhone" : "New memory").font(.body.weight(.semibold))
                Text(waiting ? "This Mac shows up as “\(Host.current().localizedName ?? "Mac")”" : "From your iPhone, a video or photos").font(.caption).foregroundStyle(.secondary).lineLimit(1)
            }
        }
        .contentShape(Rectangle())
        .animation(.easeOut(duration: 0.15), value: hovered)
    }
}

/// Memory being received from the iPhone (before place.json and the regular tile exist).
struct IncomingCard: View {
    let incoming: PeerReceiver.Incoming
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Color.secondary.opacity(0.12).aspectRatio(4 / 3, contentMode: .fit)
                .overlay {
                    VStack(spacing: 14) {
                        Image(systemName: "iphone.and.arrow.forward").font(.system(size: 34, weight: .light)).foregroundStyle(.tint)
                            .symbolEffect(.pulse)
                        if let f = incoming.fraction { ProgressView(value: f).frame(width: 140) } else { ProgressView().controlSize(.small) }
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(0.08), lineWidth: 1))
            VStack(alignment: .leading, spacing: 4) {
                Text(incoming.session).font(.body.weight(.semibold)).lineLimit(1)
                HStack(spacing: 6) {
                    Circle().fill(Color.accentColor).frame(width: 7, height: 7)
                    Text(incoming.fraction.map { "Receiving from iPhone… \(Int($0 * 100)) %" } ?? "Receiving from iPhone…")
                }.font(.caption).foregroundStyle(.secondary)
            }
        }
    }
}

struct PlaceCard: View {
    let place: Place
    let busy: Bool
    var hovered = false
    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Color.secondary.opacity(0.12).aspectRatio(4 / 3, contentMode: .fit)            // size from the grid column, the image only fills it
                .overlay {
                    if let im = NSImage(contentsOf: place.thumb) { Image(nsImage: im).resizable().scaledToFill() }
                    else { Image(systemName: place.supported ? "photo" : "questionmark.square.dashed").font(.largeTitle).foregroundStyle(.tertiary) }
                }
                .overlay(alignment: .topLeading) { if place.isSample { SampleBadge().padding(8).help(Samples.notOurs) } }
                .clipShape(RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).strokeBorder(Color.primary.opacity(hovered ? 0.25 : 0.08), lineWidth: 1))
                .shadow(color: .black.opacity(hovered ? 0.18 : 0.08), radius: hovered ? 10 : 4, y: hovered ? 4 : 2)
            VStack(alignment: .leading, spacing: 4) {
                Text(place.title).font(.body.weight(.semibold)).lineLimit(1)
                HStack(spacing: 6) {
                    let status = self.status
                    Circle().fill(status.color).frame(width: 7, height: 7)
                    Text(status.text)
                    Text("·")
                    Text(place.created.formatted(date: .abbreviated, time: .omitted))
                        .help(place.generated.map { "Recorded \(place.created.formatted(date: .long, time: .shortened)) · Created \($0.formatted(date: .long, time: .shortened))" } ?? "")
                }.font(.caption).foregroundStyle(.secondary)
            }
        }
        .contentShape(Rectangle())
        .animation(.easeOut(duration: 0.15), value: hovered)
    }

    /// Status dot color and text under the title.
    var status: (color: Color, text: String) {
        if busy { return (.orange, "Working…") }
        if !place.supported { return (.red, "Not supported") }
        if place.done { return (.green, "Ready") }
        let started = FileManager.default.fileExists(atPath: place.dir.path + "/run.log")
        return (.secondary, started ? "Not finished" : "Not started")
    }
}

struct ChosenView: View {
    @EnvironmentObject var app: AppModel
    let video: URL
    @State var thumb: NSImage? = nil
    @State var seconds = 0.0
    let needsModels = !ModelStore.ready
    var body: some View {
        VStack(spacing: 26) {
            Spacer()
            ZStack {
                Color.secondary.opacity(0.15)
                if let thumb { Image(nsImage: thumb).resizable().scaledToFit() } else { ProgressView() }
            }
            .frame(maxWidth: 560, maxHeight: 360).clipShape(RoundedRectangle(cornerRadius: 18)).shadow(radius: 12, y: 6)
            VStack(spacing: 8) {
                Text(Thumbs.title(video)).font(.title2.weight(.semibold))
                if Thumbs.isFolder(video) { Text("\(Int((seconds * Masks.KEYFRAME_RATE).rounded())) photos").foregroundStyle(.secondary) }
                if seconds > 0 {
                    Text("This will take \(humanTime(max(300, Job.estimate(seconds: seconds, frames: Thumbs.frames(video, seconds: seconds))))). You can keep using your Mac in the meantime.")
                        .foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                if needsModels {                                              // first place: models to download (step "models", ModelStore.swift)
                    Label(ModelsNote.text, systemImage: "lock.shield")
                        .foregroundStyle(.secondary).multilineTextAlignment(.center).padding(.top, 4)
                }
            }
            HStack(spacing: 14) {
                Button("Choose another") { if let u = pickVideo() { app.choose(u) } }.controlSize(.large)
                Button { app.start(video) } label: { Label("Start", systemImage: "play.fill").padding(.horizontal, 18).padding(.vertical, 4) }
                    .buttonStyle(.borderedProminent).controlSize(.large).keyboardShortcut(.defaultAction)
            }
            Spacer()
        }
        .padding(40)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .overlay(alignment: .topLeading) { BackToMemories { app.screen = .home }.keyboardShortcut(.cancelAction).padding(.leading, 16).padding(.top, 34) }
        .task(id: video) {
            seconds = await Thumbs.duration(video)
            if Thumbs.isFolder(video) {
                let folder = video
                if let image = await Task.detached(operation: { Thumbs.photo(folder, side: 1200) }).value {
                    thumb = NSImage(cgImage: image, size: NSSize(width: image.width, height: image.height))
                }
                return
            }
            let generator = AVAssetImageGenerator(asset: AVURLAsset(url: video))
            generator.appliesPreferredTrackTransform = true; generator.maximumSize = CGSize(width: 1200, height: 1200)
            if let image = try? await generator.image(at: CMTime(seconds: min(3, seconds / 3), preferredTimescale: 600)).image {
                thumb = NSImage(cgImage: image, size: NSSize(width: image.width, height: image.height))
            }
        }
    }
}

/// Back to the memories grid: always the same button in the top left corner (preview, creating, chosen video).
struct BackToMemories: View {
    let action: () -> Void
    var body: some View { Button(action: action) { Label("My memories", systemImage: "chevron.left") }.buttonStyle(.borderless) }
}

struct WorkingView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var job: Job
    let place: Place
    @State var details = false
    var body: some View {
        HStack(spacing: 0) {
            FramesShow(place: place).frame(maxWidth: .infinity, maxHeight: .infinity).clipped()
                .overlay(alignment: .top) {                                    // “‹ My memories” as in the memory preview (Preview.swift)
                    HStack { BackToMemories { app.reload(); app.screen = .home }; Spacer() }
                        .padding(.horizontal, 16).padding(.top, 34).padding(.bottom, 10)
                        .background(LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom))
                        .foregroundStyle(.white)
                }
            // scrolling panel: expanded details don't enlarge the window
            GeometryReader { panel in ScrollView(.vertical) {
            VStack(alignment: .leading, spacing: 22) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(job.problem?.title ?? "Creating your memory").font(.title.weight(.semibold))
                    Text(place.title).foregroundStyle(.secondary)
                }
                VStack(alignment: .leading, spacing: 18) {
                    ForEach(visibleStages, id: \.title) { stage in StageRow(stage: stage) }
                }
                if place.narrowLens { LensNote() }
                if !job.running && !ModelStore.ready { ModelsNote() }               // before the first run (an iPhone recording doesn't go through ChosenView)
                if let problem = job.problem {
                    Text(problem.advice).fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Button(job.failedStep == "stopped" ? "Continue" : "Try again") { app.resume(place) }.buttonStyle(.borderedProminent)
                    }
                } else {
                    VStack(alignment: .leading, spacing: 8) {
                        ProgressView(value: job.overall).controlSize(.large)
                        Text(timeLeftText).foregroundStyle(.secondary).monospacedDigit()
                    }
                    Text("You can keep using your Mac. We'll let you know when your memory is ready.").font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Button("Pause") { job.stop() }
                    }
                }
                Spacer()
                // a button instead of DisclosureGroup: on macOS that one reacted only to the arrow and, with frequent refreshes during training,
                // lost clicks; text in the secondary color looked disabled
                Button { withAnimation(.easeInOut(duration: 0.15)) { details.toggle() } } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "chevron.right").rotationEffect(.degrees(details ? 90 : 0)).font(.caption.weight(.semibold))
                        Text("Details")
                        Spacer()
                    }.contentShape(Rectangle())
                }.buttonStyle(.plain).font(.callout)
                if details { DetailsView(place: place).font(.callout) }
            }
            .padding(32).frame(width: 400).frame(minHeight: panel.size.height, alignment: .top)
            } }.frame(width: 400)
            .background(Color(nsColor: .windowBackgroundColor))
        }
    }

    /// Stages to list: a download stage (“models”, “sample”) is hidden when all its steps were skipped.
    var visibleStages: [Job.Stage] {
        Job.stages.filter { stage in
            let allSkippedDownloads = stage.steps.allSatisfy { id in
                ["models", "sample"].contains(id) && job.steps.first { $0.id == id }?.state == .skipped
            }
            return !allSkippedDownloads
        }
    }

    /// “About 5 minutes left”, or a placeholder until the pace is known.
    var timeLeftText: String {
        guard let eta = job.eta else { return "Working out how long this will take…" }
        let time = humanTime(eta)
        return time.prefix(1).uppercased() + time.dropFirst() + " left"
    }
}

/// Lens notice (video not shot at 0.5×).
/// Note before the first run: models will be downloaded (step "models", ModelStore.swift).
struct ModelsNote: View {
    static var text: String { "To keep your videos private, Memorooms does all its processing on your Mac using on-device machine vision. The first time, it downloads the machine vision models it needs (\(ModelStore.sizeText)). After that, they're ready whenever you are." }
    var body: some View {
        Label { Text(ModelsNote.text).font(.callout).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "lock.shield").foregroundStyle(.tint) }
            .padding(12).background(RoundedRectangle(cornerRadius: 12).fill(Color.accentColor.opacity(0.10)))
    }
}

struct LensNote: View {
    var body: some View {
        Label { Text(Place.narrowNote).font(.callout).fixedSize(horizontal: false, vertical: true) } icon: { Image(systemName: "camera.aperture").foregroundStyle(.orange) }
            .padding(12).background(RoundedRectangle(cornerRadius: 12).fill(Color.orange.opacity(0.12)))
    }
}

/// Run details (for tech support): steps with times and the error in English (from run.log), copying the report, the log file,
/// the log tail (live from the run, otherwise from the place's output.log).
struct DetailsView: View {
    @EnvironmentObject var job: Job
    let place: Place
    @State var copied = false
    var body: some View {
        let r = RunReport(place: place, job: job)
        VStack(alignment: .leading, spacing: 10) {
            // step times only in the report (Copy report), not on screen
            if let p = r.problem { Text(p).font(.caption).foregroundStyle(.red).textSelection(.enabled).fixedSize(horizontal: false, vertical: true) }
            HStack {
                Button(copied ? "Copied" : "Copy report") {
                    NSPasteboard.general.clearContents(); NSPasteboard.general.setString(r.text, forType: .string)
                    copied = true; DispatchQueue.main.asyncAfter(deadline: .now() + 2) { copied = false }
                }
                Button("Show log file") { NSWorkspace.shared.activateFileViewerSelecting([place.dir.appendingPathComponent(r.logFile)]) }
            }.controlSize(.small)
            ScrollViewReader { sv in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 1) {
                        ForEach(Array(r.lines.enumerated()), id: \.offset) { i, l in Text(l).font(.system(size: 10, design: .monospaced)).id(i) }
                    }.frame(maxWidth: .infinity, alignment: .leading).textSelection(.enabled)
                }
                .frame(height: 140)
                .onAppear { if !r.lines.isEmpty { sv.scrollTo(r.lines.count - 1, anchor: .bottom) } }
                .onChange(of: r.lines.count) { _, n in if n > 0 { sv.scrollTo(n - 1, anchor: .bottom) } }
            }
        }.padding(.top, 6)
    }
}

/// Place run report: steps (English name, time or state) from run.log, error, log tail, text to copy.
struct RunReport {
    static let names = ["sample": "Downloading the sample", "models": "Downloading tools", "frames": "Reading the video", "masks": "Leaving out people", "colmap": "Retracing camera movement", "scale": "Working out the size",
                        "session": "Preparing frames", "depth": "Measuring distances", "split": "Checking frame quality", "depth_cons": "Making distances agree",
                        "init": "Building a first draft", "train": "Refining the room"]
    var steps = [(id: String, name: String, status: String)]()                // status: time or state
    var problem: String? = nil
    var lines = [String]()
    var logFile = "output.log"
    var text = ""

    @MainActor init(place: Place, job: Job) {
        // step states and times from status.json (RunStatus; times of steps done in earlier runs are kept)
        let placePath = place.dir.path, status = RunStatus.load(placePath)
        let running = job.running && job.isFor(place)
        for (id, _) in Job.plan {
            let liveState = running ? job.steps.first { $0.id == id }?.state : nil, saved = status?.steps[id]
            let stepStatus: String
            if liveState == .running { stepStatus = "working…" }
            else if saved?.state == .done { stepStatus = saved?.seconds.map(formatDuration) ?? "done" }
            else if saved?.state == .failed { stepStatus = "failed" }
            else if saved?.state == .stopped { stepStatus = "stopped" }
            else { stepStatus = "–" }
            steps.append((id, RunReport.names[id] ?? id, stepStatus))
        }
        if let status, status.state == .failed {
            let name = status.step.flatMap { RunReport.names[$0] } ?? "A step"
            if let signal = status.signal { problem = "\(name) stopped unexpectedly (crash, signal \(signal))." }
            else if let code = status.code { problem = "\(name) ended with an error (code \(code))." }
            else { problem = "\(name) failed." }
            if let message = status.message { problem! += " Message: " + message }
        }
        // log: live (this run), otherwise the tail of output.log (runs from older versions: run.log)
        if running || (job.isFor(place) && !job.log.isEmpty) { lines = job.log }
        else {
            if !FileManager.default.fileExists(atPath: placePath + "/output.log") { logFile = "run.log" }
            let log = (try? String(contentsOfFile: placePath + "/" + logFile, encoding: .utf8)) ?? ""
            lines = Array(log.split(separator: "\n", omittingEmptySubsequences: false).map(String.init).suffix(300))
        }
        let os = ProcessInfo.processInfo.operatingSystemVersionString
        let fov = place.fieldOfView.map { String(format: "%.0f° (%@)", $0, $0 < 80 ? "not 0.5× camera" : "0.5× camera") } ?? "not measured yet"
        let header = "\(Brand.name) report\nMemory: \(place.title)\nVideo: \(place.video ?? "-")\nField of view: \(fov)\nmacOS: \(os)\n\n"
        let stepsText = "Steps:\n" + steps.map { "  \($0.name): \($0.status)" }.joined(separator: "\n") + "\n"
        let problemText = problem.map { "\nProblem: \($0)\n" } ?? ""
        let logText = "\nLog (last \(min(lines.count, 200)) lines):\n" + lines.suffix(200).joined(separator: "\n") + "\n"
        text = header + stepsText + problemText + logText
    }
}

/// Duration as “42 s”, “3 min 5 s” or “1 h 20 min”.
func formatDuration(_ seconds: Double) -> String {
    let total = Int(seconds.rounded())
    if total < 60 { return "\(total) s" }
    if total < 3600 { return "\(total / 60) min \(total % 60) s" }
    return "\(total / 3600) h \(total / 60 % 60) min"
}

struct StageRow: View {
    @EnvironmentObject var job: Job
    let stage: Job.Stage
    var body: some View {
        let state = job.stageState(stage)
        let tint: Color = switch state {
        case .done: .green
        case .running: .accentColor
        case .failed: .red
        default: .secondary
        }
        let symbol = switch state {
        case .done: "checkmark"
        case .failed: "exclamationmark"
        default: stage.symbol
        }
        HStack(alignment: .center, spacing: 14) {                             // icon centered in the row (name, or name + description + bar)
            ZStack {
                Circle().fill(tint.opacity(state == .pending ? 0.1 : 0.18))
                Image(systemName: symbol).font(.system(size: 17, weight: .medium)).foregroundStyle(tint)
            }.frame(width: 40, height: 40)
            VStack(alignment: .leading, spacing: 4) {
                Text(stage.title).font(.headline).foregroundStyle(state == .pending ? .secondary : .primary)
                if state == .running {
                    Text(stage.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    ProgressView(value: job.stageFrac(stage)).controlSize(.small)
                }
            }
        }
    }
}

/// Working frame for display: without bars (valid_rows from view.json / video.json) and rotated back so that “up” (up_cam) is at the top.
enum FrameLook {
    static let ctx = CIContext()
    static func load(_ path: String, _ dir: URL) -> NSImage? {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil), var image = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        // view.json (written at the start of the frames step), for places from older versions video.json (created only at the end of the step)
        let view = ["view.json", "video.json"].lazy.compactMap { name in
            (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent(name)))) as? [String: Any]
        }.first
        if let rows = view?["valid_rows"] as? [Int], rows.count == 2, rows[1] > rows[0],
           let cropped = image.cropping(to: CGRect(x: 0, y: rows[0], width: image.width, height: rows[1] - rows[0])) { image = cropped }
        let up = view?["up_cam"] as? [Double] ?? [0, -1, 0]                  // world “up” in camera coordinates
        let orientation: CGImagePropertyOrientation?
        if up[0] < -0.5 { orientation = .right }
        else if up[0] > 0.5 { orientation = .left }
        else if up[1] > 0.5 { orientation = .down }
        else { orientation = nil }
        if let orientation {
            let rotated = CIImage(cgImage: image).oriented(orientation)
            if let rendered = ctx.createCGImage(rotated, from: rotated.extent) { image = rendered }
        }
        return NSImage(cgImage: image, size: NSSize(width: image.width, height: image.height))
    }
}

/// Video frames on the big screen while working (slideshow with crossfade and slow zoom); before frames are extracted - the thumbnail.
struct FramesShow: View {
    let place: Place
    @State var files = [String]()
    @State var slide = 0
    @State var image: NSImage? = nil
    @State var zoom = false
    var body: some View {
        Color.black.overlay {                                                 // the photo fills the space but doesn't determine the layout
            if let image {
                Image(nsImage: image).resizable().scaledToFill()
                    .scaleEffect(zoom ? 1.08 : 1.0).animation(.linear(duration: files.isEmpty ? 60 : 3.5), value: zoom)
                    .id(slide).transition(.opacity.animation(.easeInOut(duration: 1)))
            }
        }.clipped()
        // loop in the view's task (survives the panel refreshing every second; Timer.publish in the view struct was recreated and never fired)
        .task(id: place.id) {
            while !Task.isCancelled { refresh(); next(); try? await Task.sleep(for: .seconds(3.5)) }
        }
    }
    @State var keyframesFinal = false
    /// Up to ~60 frames evenly from the whole video, in order: keyframes (sharpest in their neighborhood, keyframes.json after the masks step) - then the list
    /// no longer changes; before that, all frames extracted so far (list refreshed every slide, so it doesn't get stuck at the start of the video).
    func refresh() {
        if keyframesFinal { return }
        let framesDir = place.dir.appendingPathComponent("video").path
        var names = [String]()
        if let keyframesData = try? Data(contentsOf: place.dir.appendingPathComponent("keyframes.json")),
           let keyframes = try? JSONDecoder().decode(Masks.Keyframes.self, from: keyframesData),
           let videoData = try? Data(contentsOf: place.dir.appendingPathComponent("video.json")),
           let frames = (try? JSONSerialization.jsonObject(with: videoData) as? [String: Any])?["frames"] as? [[String: Any]] {
            names = keyframes.key.compactMap { index in index < frames.count ? frames[index]["file"] as? String : nil }
            keyframesFinal = !names.isEmpty
        }
        if names.isEmpty { names = ((try? FileManager.default.contentsOfDirectory(atPath: framesDir)) ?? []).filter { $0.hasSuffix(".jpg") }.sorted() }
        guard !names.isEmpty else { return }
        let step = max(1.0, Double(names.count) / 60)
        let picked = stride(from: 0.0, to: Double(names.count), by: step).map { "\(framesDir)/\(names[Int($0)])" }
        if picked != files {                                                  // same position in the video after the list changes
            let position = files.isEmpty ? 0 : Double(slide % files.count) / Double(files.count)
            files = picked; slide = Int(position * Double(picked.count))
        }
    }
    func next() {
        // no frames (downloading models, start of the frames step): just the thumbnail, once, with a slow zoom, instead of crossfading to the same image every slide
        if files.isEmpty {
            guard image == nil, let thumb = NSImage(contentsOf: place.thumb) else { return }
            image = thumb; zoom = false; DispatchQueue.main.async { zoom = true }
            return
        }
        let frame = FrameLook.load(files[slide % files.count], place.dir)
        if let frame { withAnimation { image = frame; slide += 1 } }
        if ProcessInfo.processInfo.environment["LIVESPLAT_SHOT"] != nil { print("slide \(slide) of \(files.count)") }   // diagnostics
        zoom = false; DispatchQueue.main.async { zoom = true }
    }
}
