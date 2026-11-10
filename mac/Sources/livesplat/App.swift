// Okno programu (livesplat bez argumentów) dla osób nietechnicznych, po angielsku, bez żargonu: ekran startowy (wybór filmu, wskazówki
// nagrywania, zapisane miejsca), film wybrany (miniatura, szacowany czas), praca (4 etapy zamiast 10 kroków, klatki filmu na ekranie,
// czas do końca, szczegóły schowane), gotowe (spacer po miejscu, Preview.swift). Przetwarzanie: `livesplat run` jako proces potomny
// (ten sam plik wykonywalny; postęp z wierszy "@@P" i znaczników kroków Pipeline). Okno tworzone przez AppKit (WindowGroup SwiftUI
// w programie spoza pakietu .app czasem nie otwiera okna).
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
    /// Miejsca: ~/Library/Application Support/Memorooms/Places/<nazwa> (dawne przebiegi z ~/LiveSplat też widoczne).
    /// 8.11: aplikacja nazywała się „Lived In” - stary katalog przeniesiony przy pierwszym użyciu, w starym miejscu dowiązanie
    /// (place.json i video.json miejsc trzymają pełne ścieżki do filmów).
    static let places: URL = {
        let fm = FileManager.default, base = fm.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        let old = base.appendingPathComponent("Lived In"), new = base.appendingPathComponent(name)
        if !fm.fileExists(atPath: new.path), (try? fm.destinationOfSymbolicLink(atPath: old.path)) == nil, fm.fileExists(atPath: old.path) {
            if (try? fm.moveItem(at: old, to: new)) != nil { try? fm.createSymbolicLink(at: old, withDestinationURL: new) }
        }
        return new.appendingPathComponent("Places")
    }()
    static var legacy: URL { FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("LiveSplat") }
    /// Stan podglądu wspomnień bez folderu roboczego na tym Macu (plik od kogoś innego; ustawienia, miniatura): Application Support/Memorooms/Imported/<plik>.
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
            host.sceneBridgingOptions = [.toolbars]                              // przyciski z .toolbar SwiftUI (HomeView) w belce tytułowej okna
            window.contentView = host
            window.center(); window.setFrameAutosaveName("main")
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            if Bundle.main.bundleIdentifier != nil { UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in } }
            if let p = ProcessInfo.processInfo.environment["LIVESPLAT_SHOT"] {        // diagnostyka: zrzut okna (bez warstw Metal) po 4 s
                DispatchQueue.main.asyncAfter(deadline: .now() + 4) { [app, window] in
                    guard let app, let s = window?.contentView?.bounds.size else { return }
                    let v: AnyView = app.screen == .home ? AnyView(HomeView(scroll: false)) : AnyView(RootView())
                    let r = ImageRenderer(content: v.environmentObject(app).environmentObject(app.job).environmentObject(app.peer).frame(width: s.width).background(Color(nsColor: .windowBackgroundColor))); r.scale = 2
                    if let im = r.nsImage, let t = im.tiffRepresentation, let b = NSBitmapImageRep(data: t) {
                        try? b.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: p))
                    }
                }
            }
        }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }

    /// Zamknięcie w trakcie przetwarzania (10.11): pytanie; „Quit” zatrzymuje przebieg porządnie (jak Pause - gotowe kroki zostają,
    /// „Continue” po ponownym uruchomieniu dokończy) i dopiero wtedy zamyka aplikację (najwyżej po 10 s).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            guard let app, app.job.running else { return .terminateNow }
            let a = NSAlert()
            a.messageText = "A memory is being created"
            a.informativeText = "If you quit now, “\(app.job.title)” stops. Everything finished so far is kept, and you can continue it the next time you open Memorooms."
            a.addButton(withTitle: "Keep Working"); a.addButton(withTitle: "Quit")
            guard a.runModal() == .alertSecondButtonReturn else { return .terminateCancel }
            var replied = false
            func reply() { if !replied { replied = true; NSApp.reply(toApplicationShouldTerminate: true) } }
            app.job.afterStop = { reply() }
            app.job.stop()
            DispatchQueue.main.asyncAfter(deadline: .now() + 10) { reply() }
            return .terminateLater
        }
    }
    func applicationWillTerminate(_ n: Notification) { MainActor.assumeIsolated { app?.job.stop() } }
}

/// Uruchomienie okna (z main.swift).
@MainActor func runGUI() -> Never {
    let a = NSApplication.shared, d = AppDelegate()
    a.setActivationPolicy(.regular); a.delegate = d
    let menu = NSMenu(), item = NSMenuItem(), sub = NSMenu()                  // menu programu: Ukryj (⌘H), Zakończ (⌘Q)
    sub.addItem(withTitle: "Hide \(Brand.name)", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
    sub.addItem(withTitle: "Quit \(Brand.name)", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    item.submenu = sub; menu.addItem(item); a.mainMenu = menu
    withExtendedLifetime(d) { a.run() }
    exit(0)
}

// MARK: - miejsca

/// Wspomnienie: gotowy splat w bibliotece (file, ~/Movies/Memorooms; nazwa pliku = nazwa) i folder roboczy dir (nagranie, przebieg,
/// miniatura, ustawienia podglądu: Places/<folder>; splat spoza aplikacji: Imported/<plik>). W trakcie przetwarzania tylko folder.
struct Place: Identifiable, Equatable {
    let dir: URL
    var id: String { file?.path ?? dir.path }                                 // plik: kopie jednego wspomnienia mają wspólny folder roboczy
    var title: String
    var created: Date
    var file: URL? = nil
    var generated: Date? = nil                                                // wygenerowanie splata (memorooms.created; kafelek: data nagrania)
    var supported = true                                                      // plik biblioteki z metadanymi Memorooms (splaty z innych programów: nie)
    var credit: String? = nil                                                 // memorooms.credit z nagłówka (przykład, także kopia od kogoś)
    var done: Bool { file != nil || Result.find(dir.path) != nil }
    /// Splat: plik biblioteki; dawne miejsca jeszcze nieprzeniesione - splat/<nazwa>.ply w folderze (Result).
    var splat: String { file?.path ?? Result.find(dir.path) ?? Result.path(dir.path) }
    var thumb: URL { dir.appendingPathComponent("thumb.jpg") }
    /// Przykład Zip-NeRF, z którego powstało wspomnienie (place.json "sample"), inaczej nil.
    var sample: Samples.Item? { Samples.of(dir.path) }
    /// Wspomnienie z przykładu (folder roboczy z "sample" albo plik z memorooms.credit) - nie własne nagranie.
    var isSample: Bool { credit != nil || sample != nil }
    /// Poziomy kąt widzenia filmu (°) z obiektywu zmierzonego przez COLMAP (video.json po kroku 3); wcześniej nil (jest tylko założone 95°).
    var fieldOfView: Double? {
        guard FileManager.default.fileExists(atPath: dir.path + "/.done_colmap"),
              let v = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("video.json")))) as? [String: Any],
              let w = v["width"] as? Double ?? (v["width"] as? Int).map(Double.init), let f = v["f"] as? Double, f > 0 else { return nil }
        return 2 * atan(w / 2 / f) * 180 / .pi
    }
    /// Film nie z obiektywu 0,5× (kąt < 80°; ultraszeroki iPhone'a ~95-100°, główny 1× ~65°): działa, ale pokrycie pokoju zwykle słabsze.
    var narrowLens: Bool { (fieldOfView ?? 95) < 80 }
    static let narrowNote = "This video was filmed with the 1× camera. It will still work, but the 0.5× camera usually captures more of the room."

    var video: String? {
        let v = (try? Data(contentsOf: dir.appendingPathComponent("place.json"))).flatMap({ try? JSONDecoder().decode(PlaceInfo.self, from: $0) })?.video
            ?? (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("video.json")))).flatMap { ($0 as? [String: Any])?["source"] as? String }
        return v.map { Paths.relocate($0, D: dir.path) }
    }
}

/// sample: id przykładu Zip-NeRF; allFrames: wszystkie klatki są kluczowe (przykłady, foldery zdjęć - bez wyboru najostrzejszej, Masks.allFrames).
struct PlaceInfo: Codable { var title: String; let video: String; let created: Date; var sample: String? = nil; var allFrames: Bool? = nil }

enum Screen: Equatable { case home, chosen(URL), working(Place), viewing(Place) }

@MainActor final class AppModel: ObservableObject {
    @Published var screen = Screen.home
    @Published var places = [Place]()
    @Published var notice: String? = nil
    /// Przykłady usunięte z siatki przez użytkownika (UserDefaults; nie wracają).
    @Published var hiddenSamples = Set(UserDefaults.standard.stringArray(forKey: "hiddenSamples") ?? []) {
        didSet { UserDefaults.standard.set(Array(hiddenSamples).sorted(), forKey: "hiddenSamples") }
    }
    @Published var copying = false                                         // kopiowanie wybranego filmu do folderu miejsca (start)
    let job = Job()
    let peer = PeerReceiver()                                                 // odbiór nagrań z iPhone'a (Peer.swift)

    /// Odbiór z iPhone'a włączony / wyłączony przez użytkownika (kafelek „+”); po ponownym uruchomieniu zawsze wyłączony.
    func receive(_ on: Bool) { if on { peer.start() } else { peer.stop() } }

    init() {
        reload()
        peer.onSession = { [weak self] dir, video in                           // sesja odebrana: miejsce na liście, bez startu
            guard let self else { return }
            self.reload(); let t = dir.lastPathComponent                       // odebrane miejsce widać jako kafelek; okno tylko przy błędzie
            if !video { self.notice = "Received “\(t)” from your iPhone, but it has no video, so it cannot be turned into a memory here." }
            self.notify("Received from iPhone", video ? "“\(t)” is ready to start." : "“\(t)” has no video.")
        }
                                                                              // nasłuch tylko po wyborze „From your iPhone” w kafelku „+”, nigdy przy starcie
        let a = CommandLine.arguments                                         // livesplat gui <folder>: od razu to miejsce
        if a.count > 2 && a[1] == "gui" {
            let p = place(URL(fileURLWithPath: a[2]))
            if ProcessInfo.processInfo.environment["LIVESPLAT_DEMO"] == "working" { job.demo(p.dir); screen = .working(p) }   // diagnostyka: ekran pracy
            else if p.done { screen = .viewing(p) } else { job.show(p.dir); screen = .working(p) }
        }
        job.onFinish = { [weak self] ok in
            guard let self, case .working(let p) = self.screen else { self?.reload(); return }
            self.reload()
            let np = self.places.first { $0.dir.standardizedFileURL == p.dir.standardizedFileURL } ?? p   // już z plikiem w bibliotece
            if ok { self.screen = .viewing(np); self.notify("Your memory is ready", "\(np.title) is ready to walk through.") }
        }
        watchLibrary()
    }

    /// Biblioteka obserwowana: pliki dodane, usunięte albo przemianowane w Finderze - lista od nowa (po 0,5 s ciszy: kopiowanie dużych plików).
    private var watcher: DispatchSourceFileSystemObject? = nil, reloadTask: Task<Void, Never>? = nil
    private func watchLibrary() {
        let fd = Darwin.open(Library.dir.path, O_EVTONLY); guard fd >= 0 else { return }
        let s = DispatchSource.makeFileSystemObjectSource(fileDescriptor: fd, eventMask: [.write, .rename, .delete, .extend], queue: .main)
        s.setEventHandler { [weak self] in
            MainActor.assumeIsolated {
                self?.reloadTask?.cancel()
                self?.reloadTask = Task { [weak self] in try? await Task.sleep(for: .milliseconds(500)); if !Task.isCancelled { self?.reload() } }
            }
        }
        s.setCancelHandler { close(fd) }
        s.resume(); watcher = s
    }

    func place(_ d: URL) -> Place {
        let info = (try? Data(contentsOf: d.appendingPathComponent("place.json"))).flatMap { try? JSONDecoder().decode(PlaceInfo.self, from: $0) }
        let made = (try? FileManager.default.attributesOfItem(atPath: d.path)[.creationDate] as? Date) ?? Date()
        return Place(dir: d, title: info?.title ?? d.lastPathComponent, created: info?.created ?? made)
    }

    /// Lista: pliki biblioteki (nasze - z folderem roboczym po id w nagłówku; obce - stan w Imported/), potem foldery robocze bez pliku
    /// w bibliotece (w trakcie, nieskończone, dawne nieprzeniesione). Folder z ukończonym treningiem bez wyniku = plik usunięty przez
    /// użytkownika - pominięty.
    func reload() {
        let fm = FileManager.default
        var out = [Place](), claimed = Set<String>()
        // folder roboczy należy do jednego pliku z jego id: nazwa = tytuł z place.json, inaczej najstarszy; kopie (np. „Kwiaty copy”) -
        // osobne wspomnienia ze stanem w Imported/ (jak plik od kogoś innego) i kopią miniatury
        let files = Library.plys().map { f -> (URL, Library.Meta, Date) in
            let m = Library.meta(f.path)
            return (f, m, (try? fm.attributesOfItem(atPath: f.path)[.creationDate] as? Date) ?? Date())
        }.sorted { $0.2 < $1.2 }
        var owner = [String: URL]()
        for (f, m, _) in files {
            guard let id = m.id, fm.fileExists(atPath: Brand.places.appendingPathComponent(id).path) else { continue }
            let t = (try? Data(contentsOf: Brand.places.appendingPathComponent(id).appendingPathComponent("place.json"))).flatMap { try? JSONDecoder().decode(PlaceInfo.self, from: $0) }?.title
            if owner[id] == nil || f.deletingPathExtension().lastPathComponent == t { owner[id] = f }
        }
        for (f, m, fileMade) in files {
            let title = f.deletingPathExtension().lastPathComponent, made = m.recorded ?? m.created ?? fileMade   // na kafelku: data nagrania
            if let id = m.id, owner[id] == f {
                claimed.insert(id); out.append(Place(dir: Brand.places.appendingPathComponent(id), title: title, created: made, file: f, generated: m.created, credit: m.credit))
            } else {                                                           // kopia, od kogoś innego (bez folderu roboczego) albo z innego programu
                let d = Brand.imported.appendingPathComponent(f.lastPathComponent)
                if let id = m.id, owner[id] != nil, !fm.fileExists(atPath: d.appendingPathComponent("thumb.jpg").path) {
                    try? fm.createDirectory(at: d, withIntermediateDirectories: true)
                    try? fm.copyItem(at: Brand.places.appendingPathComponent(id).appendingPathComponent("thumb.jpg"), to: d.appendingPathComponent("thumb.jpg"))
                }
                out.append(Place(dir: d, title: title, created: made, file: f, generated: m.created, supported: m.start != nil, credit: m.credit))
            }
        }
        for base in [Brand.places, Brand.legacy] {
            for n in (try? fm.contentsOfDirectory(atPath: base.path)) ?? [] where !(base == Brand.places && claimed.contains(n)) {
                let d = base.appendingPathComponent(n)
                if fm.fileExists(atPath: d.path + "/.done_train") && Result.find(d.path) == nil { continue }
                if fm.fileExists(atPath: d.path + "/place.json") || fm.fileExists(atPath: d.path + "/run.log") {
                    let p = place(d); out.append(p)
                    if !fm.fileExists(atPath: p.thumb.path), let v = p.video, fm.fileExists(atPath: v) {   // brak miniatury: z filmu, potem odświeżenie
                        Thumbs.save(URL(fileURLWithPath: v), to: p.thumb) { [weak self] in Task { @MainActor in self?.objectWillChange.send() } }
                    }
                }
            }
        }
        places = out.sorted { $0.created > $1.created }
    }

    /// Film albo katalog zdjęć (co najmniej 10); inaczej komunikat.
    func choose(_ u: URL) {
        if Thumbs.isFolder(u) && Frames.photos(u.path).count < 10 { notice = "“\(u.lastPathComponent)” has no photos to use. Choose a video or a folder with at least 10 photos."; return }
        screen = .chosen(u)
    }

    /// Nowe miejsce z filmu: folder, miniatura, opis; start przetwarzania. Film (albo folder zdjęć) kopiowany do <miejsce>/capture
    /// (10.11, piaskownica: dostęp do wybranego pliku wygasa z zamknięciem aplikacji, a kroki przebiegu to osobne procesy; na tym samym
    /// dysku APFS kopia to klon - bez zajmowania miejsca). Zostaje jak nagrania z iPhone'a (ponowne przetworzenie).
    func start(_ video: URL) {
        if busy("start this one") { return }
        let title = Thumbs.title(video), fm = FileManager.default
        var d = Brand.places.appendingPathComponent(title), k = 2
        while fm.fileExists(atPath: d.path) { d = Brand.places.appendingPathComponent("\(title) \(k)"); k += 1 }
        let cap = d.appendingPathComponent("capture"), local = cap.appendingPathComponent(video.lastPathComponent)
        try? fm.createDirectory(at: cap, withIntermediateDirectories: true)
        try? JSONEncoder().encode(PlaceInfo(title: title, video: local.path, created: Date(), allFrames: Thumbs.isFolder(video) ? true : nil)).write(to: d.appendingPathComponent("place.json"))
        Thumbs.save(video, to: d.appendingPathComponent("thumb.jpg"))
        let p = place(d); reload()
        screen = .working(p); copying = true
        Task.detached {
            let ok = (try? FileManager.default.copyItem(at: video, to: local)) != nil
            await MainActor.run {
                self.copying = false
                if ok { self.job.start(video: local, dir: d) } else { self.job.failedStep = "frames" }
            }
        }
    }

    /// Nowe miejsce z przykładu Zip-NeRF: folder z place.json ("sample") i miniaturą; film pobiera pierwszy krok przebiegu (Samples.run).
    /// Trwa przetwarzanie (tu albo w innej kopii aplikacji): komunikat zamiast drugiego naraz.
    func busy(_ what: String) -> Bool {
        guard job.running || Pipeline.busy() else { return false }
        notice = "Another memory is being created right now. You can \(what) when it's done."; return true
    }

    func startSample(_ s: Samples.Item) {
        if busy("try the sample") { return }
        let fm = FileManager.default, title = "\(s.title) (sample)"
        var d = Brand.places.appendingPathComponent("sample-\(s.id)"), k = 2
        while fm.fileExists(atPath: d.path) { d = Brand.places.appendingPathComponent("sample-\(s.id) \(k)"); k += 1 }
        let video = d.appendingPathComponent("capture/video.mov")
        try? fm.createDirectory(at: video.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? JSONEncoder().encode(PlaceInfo(title: title, video: video.path, created: Date(), sample: s.id, allFrames: true)).write(to: d.appendingPathComponent("place.json"))
        if let t = Samples.thumb(s.id) { try? fm.copyItem(at: t, to: d.appendingPathComponent("thumb.jpg")) }
        let p = place(d); reload()
        screen = .working(p); job.start(video: video, dir: d)
    }

    /// Dokończenie przerwanego miejsca (gotowe kroki pomijane).
    func resume(_ p: Place) {
        if busy("continue “\(p.title)”") { return }
        guard let v = p.video, FileManager.default.fileExists(atPath: v) || p.sample != nil else { job.failedStep = "frames"; screen = .working(p); return }   // przykład: film pobiera krok "sample"
        screen = .working(p); job.start(video: URL(fileURLWithPath: v), dir: p.dir)
    }

    func open(_ p: Place) {
        if !p.supported { notice = "“\(p.title)” wasn't made with Memorooms, so it can't be opened here."; return }
        if p.done { screen = .viewing(p) }
        else if job.running { if job.isFor(p) { screen = .working(p) } else { notice = "Another memory is being created right now. You can continue “\(p.title)” when it's done." } }
        else { job.show(p.dir); screen = .working(p) }                       // bez startu: „Continue” / „Try again” na ekranie miejsca
    }

    /// Zmiana nazwy: plik w bibliotece (nazwa pliku = nazwa wspomnienia; splat obcy - także jego folder stanu) i title w place.json
    /// folderu roboczego (nazwa wyniku przy publikacji, gdy wspomnienie jeszcze w przetwarzaniu). Folder roboczy bez zmian.
    func rename(_ p: Place, to name: String) {
        let t = name.trimmingCharacters(in: .whitespacesAndNewlines), fm = FileManager.default
        guard !t.isEmpty, t != p.title else { return }
        if let f = p.file {
            let nu = Library.freeURL(t, except: f)
            guard (try? fm.moveItem(at: f, to: nu)) != nil else { notice = "Could not rename “\(p.title)”."; return }
            if p.dir.deletingLastPathComponent().standardizedFileURL == Brand.imported.standardizedFileURL, fm.fileExists(atPath: p.dir.path) {
                try? fm.moveItem(at: p.dir, to: Brand.imported.appendingPathComponent(nu.lastPathComponent))
            }
        }
        if fm.fileExists(atPath: p.dir.appendingPathComponent("place.json").path) {
            let pj = p.dir.appendingPathComponent("place.json")                // tylko nazwa; reszta (sample, allFrames) bez zmian
            var info = (try? Data(contentsOf: pj)).flatMap { try? JSONDecoder().decode(PlaceInfo.self, from: $0) } ?? PlaceInfo(title: t, video: p.video ?? "", created: p.created)
            info.title = t
            try? JSONEncoder().encode(info).write(to: pj)
        }
        reload()
    }

    /// Do Kosza: plik biblioteki i folder roboczy (albo folder stanu splatu obcego).
    func trash(_ p: Place) {
        let fm = FileManager.default
        if let f = p.file { try? fm.trashItem(at: f, resultingItemURL: nil) }
        if fm.fileExists(atPath: p.dir.path) { try? fm.trashItem(at: p.dir, resultingItemURL: nil) }
        reload()
    }

    func notify(_ title: String, _ body: String) {
        guard Bundle.main.bundleIdentifier != nil, !NSApp.isActive else { return }
        let c = UNMutableNotificationContent(); c.title = title; c.body = body; c.sound = .default
        UNUserNotificationCenter.current().add(UNNotificationRequest(identifier: UUID().uuidString, content: c, trigger: nil))
    }
}

enum Thumbs {
    static func isFolder(_ u: URL) -> Bool { (try? u.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true }
    /// Nazwa miejsca: nazwa filmu albo katalogu; katalog o nazwie typu „images” - nazwa katalogu nad nim (np. alameda/images -> alameda).
    static func title(_ u: URL) -> String {
        if isFolder(u) {
            let n = u.lastPathComponent
            return n.lowercased().hasPrefix("images") || ["photos", "pictures", "jpg", "frames"].contains(n.lowercased()) ? u.deletingLastPathComponent().lastPathComponent : n
        }
        return u.deletingPathExtension().lastPathComponent
    }
    /// Środkowe zdjęcie katalogu, obrócone wg EXIF, dłuższy bok najwyżej side.
    static func photo(_ dir: URL, side: Int) -> CGImage? {
        let ph = Frames.photos(dir.path)
        guard !ph.isEmpty, let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: ph[ph.count / 2]) as CFURL, nil) else { return nil }
        return CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
                                                            kCGImageSourceThumbnailMaxPixelSize: side] as CFDictionary)
    }
    static func write(_ im: CGImage, _ out: URL) {
        guard let d = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
        CGImageDestinationAddImage(d, im, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary); CGImageDestinationFinalize(d)
    }
    /// Kadr z 3. sekundy filmu (albo środkowe zdjęcie katalogu) jako JPEG (miniatura miejsca).
    static func save(_ video: URL, to out: URL, done: (@Sendable () -> Void)? = nil) {
        if isFolder(video) {
            DispatchQueue.global().async { if let im = photo(video, side: 960) { write(im, out) }; done?() }
            return
        }
        let g = AVAssetImageGenerator(asset: AVURLAsset(url: video)); g.appliesPreferredTrackTransform = true; g.maximumSize = CGSize(width: 960, height: 960)
        g.generateCGImageAsynchronously(for: CMTime(seconds: 3, preferredTimescale: 600)) { im, _, _ in
            guard let im, let d = CGImageDestinationCreateWithURL(out as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else { return }
            CGImageDestinationAddImage(d, im, [kCGImageDestinationLossyCompressionQuality: 0.85] as CFDictionary); CGImageDestinationFinalize(d)
            done?()
        }
    }
    /// Szacowana liczba klatek treningowych: katalog zdjęć - tyle, ile zdjęć; film - nil (z długości, Job.KEYS_PER_SECOND).
    static func frames(_ video: URL, seconds: Double) -> Int? { isFolder(video) ? Int((seconds * Masks.KEY_RATE).rounded()) : nil }
    /// Długość filmu (s); katalog zdjęć: tyle, ile film o tej samej liczbie klatek kluczowych (Masks.KEY_RATE na sekundę).
    static func duration(_ video: URL) async -> Double {
        if isFolder(video) { return Double(Frames.photos(video.path).count) / Masks.KEY_RATE }
        return (try? await AVURLAsset(url: video).load(.duration).seconds) ?? 0
    }
}

// MARK: - przebieg

/// Przebieg pipeline'u w procesie potomnym: kroki, postęp, dziennik.
@MainActor final class Job: ObservableObject {
    enum State { case pending, running, done, skipped, failed }
    struct Step: Identifiable { let id: String; var weight: Double; var state = State.pending; var frac = 0.0 }
    /// Etap widoczny dla użytkownika: nazwa, opis, symbol, kroki pipeline'u.
    struct Stage { let title: String; let detail: String; let symbol: String; let steps: [String] }
    // wagi = typowy czas kroku (s, IMG_0912; colmap bez programu COLMAP od 6.11: SIFT GPU + nasz mapper) - do łącznego postępu i czasu do końca
    static let plan: [(String, Double)] = [("sample", 60), ("models", 120), ("frames", 10), ("masks", 75), ("colmap", 250), ("scale", 3), ("session", 15), ("depth", 300), ("split", 9),
                                          ("depth_cons", 20), ("init", 105), ("train", 790)]
    // skalowanie wag do nagrania (9.11, z przebiegów IMG_0912/0935, ios-1806, ios-1143): kroki poza treningiem ~ długość filmu (wagi planu dla
    // REF_SECONDS s filmu), trening ~ liczba kroków (Trainer.steps z liczby klatek; ~KEYS_PER_SECOND klatek kluczowych na sekundę filmu)
    static let REF_SECONDS = 140.0, KEYS_PER_SECOND = 9.0, TRAIN_STEP_SECONDS = 0.07
    /// Typowy czas kroków dla nagrania (s): seconds - długość filmu, frames - klatki treningowe (nil: z długości filmu).
    static func weights(seconds: Double, frames: Int? = nil) -> [String: Double] {
        let n = frames ?? Int(seconds * KEYS_PER_SECOND)
        var w = [String: Double]()
        for (id, base) in plan {
            w[id] = id == "models" || id == "sample" ? base : id == "train" ? Double(Trainer.steps(frames: max(1, n))) * TRAIN_STEP_SECONDS : max(1, base * seconds / REF_SECONDS)
        }
        return w
    }
    /// Szacowany czas całego przebiegu (s, bez pobierania modeli).
    static func estimate(seconds: Double, frames: Int? = nil) -> Double { weights(seconds: seconds, frames: frames).filter { $0.key != "models" && $0.key != "sample" }.values.reduce(0, +) }
    private var seconds: Double? = nil
    /// Wagi kroków do tego nagrania (postęp i czas do końca); frames: liczba klatek treningowych, gdy już znana (split.json).
    func rescale(seconds s: Double, frames: Int? = nil) {
        guard s > 0 else { return }
        seconds = s; let w = Job.weights(seconds: s, frames: frames)
        for i in steps.indices { if let v = w[steps[i].id] { steps[i].weight = v } }
    }
    /// Liczba klatek treningowych miejsca (po kroku podziału), inaczej nil.
    static func trainFrames(_ d: URL) -> Int? {
        ((try? JSONSerialization.jsonObject(with: Data(contentsOf: d.appendingPathComponent("session/split.json")))) as? [String: Any])?["train"].flatMap { ($0 as? [Any])?.count }
    }
    /// Etap "Getting ready" widoczny tylko, gdy modele trzeba pobrać (krok "models" pominięty = etap ukryty, WorkingView).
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
    /// Czy przebieg dotyczy tego miejsca (porównanie ścieżek: URL folderu ma końcowe „/” albo nie, zależnie od tego, czy folder już istniał).
    func isFor(_ p: Place) -> Bool { dir.map { $0.standardizedFileURL.path == p.dir.standardizedFileURL.path } ?? false }
    var onFinish: ((Bool) -> Void)? = nil
    var afterStop: (() -> Void)? = nil                                       // po zakończeniu procesu (zamykanie aplikacji w trakcie)
    /// Nazwa wspomnienia w toku (place.json), do komunikatów.
    var title: String {
        guard let d = dir else { return "this memory" }
        return (try? Data(contentsOf: d.appendingPathComponent("place.json"))).flatMap { try? JSONDecoder().decode(PlaceInfo.self, from: $0) }?.title ?? d.lastPathComponent
    }
    var startFrac = 0.0
    private var proc: Process? = nil
    private var buf = Data()
    private var timer: Timer? = nil
    private var stopping = false

    var overall: Double { steps.reduce(0) { $0 + $1.weight * ($1.state == .done || $1.state == .skipped ? 1 : $1.frac) } / steps.reduce(0) { $0 + $1.weight } }
    var elapsed: Double { started.map { now.timeIntervalSince($0) } ?? 0 }
    /// Czas do końca z tempa tego przebiegu (po pierwszej minucie), wcześniej nil.
    var eta: Double? { let d = overall - startFrac; guard running, d > 0.01, elapsed > 60 else { return nil }; return elapsed / d * (1 - overall) }

    func stageFrac(_ s: Stage) -> Double {
        let st = steps.filter { s.steps.contains($0.id) }, w = st.reduce(0) { $0 + $1.weight }
        return st.reduce(0) { $0 + $1.weight * ($1.state == .done || $1.state == .skipped ? 1 : $1.frac) } / w
    }
    /// Krok zrobiony: znacznik w folderze miejsca; modele - wspólne dla wszystkich miejsc.
    static func finished(_ id: String, _ d: URL) -> Bool {
        if id == "sample" && Samples.of(d.path) == nil { return true }        // zwykłe miejsce: krok przykładu nie dotyczy
        return id == "models" ? ModelStore.ready : FileManager.default.fileExists(atPath: d.path + "/.done_\(id)")
    }
    /// Krok, który w tym miejscu nie występuje albo nie zostawia znacznika (modele, przykład w zwykłym miejscu): „pominięty”, nie „zrobiony”.
    static func skippable(_ id: String, _ d: URL) -> Bool { id == "models" || (id == "sample" && Samples.of(d.path) == nil) }

    func stageState(_ s: Stage) -> State {
        let st = steps.filter { s.steps.contains($0.id) }
        if st.contains(where: { $0.state == .failed }) { return .failed }
        if st.allSatisfy({ $0.state == .done || $0.state == .skipped }) { return .done }
        if running && st.contains(where: { $0.state == .running || $0.state == .done || $0.state == .skipped }) { return .running }
        return .pending
    }

    /// Błąd po ludzku: co się stało i co zrobić.
    var problem: (String, String)? {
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

    /// Stan pokazowy (zrzut ekranu pracy bez liczenia): dwa etapy gotowe, trzeci w połowie, 25 min od startu.
    func demo(_ d: URL) {
        dir = d
        for i in steps.indices { steps[i].state = i < 6 ? .done : i == 6 ? .running : .pending; steps[i].frac = i == 6 ? 0.5 : 0 }
        running = true; started = Date().addingTimeInterval(-1500); now = Date()
    }

    /// Stan miejsca bez uruchamiania: kroki ze znaczników, ostatni błąd z run.log (krok przerwany), inaczej wstrzymane.
    func show(_ d: URL) {
        guard !running else { return }
        dir = d; log = []; started = nil
        for i in steps.indices { steps[i].state = Job.finished(steps[i].id, d) ? (Job.skippable(steps[i].id, d) ? .skipped : .done) : .pending; steps[i].frac = 0 }
        let run = (try? String(contentsOfFile: d.path + "/run.log", encoding: .utf8)) ?? ""
        var failed: String? = nil
        for l in run.split(separator: "\n") {
            if l.contains("== livesplat") { failed = nil }
            if let r = l.range(of: "BŁĄD: krok ") { failed = String(l[r.upperBound...].prefix { $0 != " " }).replacingOccurrences(of: "-", with: "_") }
        }
        if let f = failed, let i = steps.firstIndex(where: { $0.id == f }) { steps[i].state = .failed; failedStep = f } else { failedStep = "stopped" }
    }

    func start(video: URL, dir d: URL) {
        guard !running else { return }
        dir = d; log = []; failedStep = nil
        let known = Job.trainFrames(d)
        if let smp = Samples.of(d.path), !FileManager.default.fileExists(atPath: video.path) { rescale(seconds: smp.seconds, frames: known ?? Int(smp.seconds * 5)) }   // przykład: film jeszcze niepobrany (5 kl./s)
        else { Task { [weak self] in let s = await Thumbs.duration(video); self?.rescale(seconds: s, frames: known ?? Thumbs.frames(video, seconds: s)) } }   // wagi do długości nagrania
        for i in steps.indices {
            steps[i].state = Job.finished(steps[i].id, d) ? .skipped : .pending; steps[i].frac = 0
        }
        let p = Process()
        p.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0])
        p.arguments = ["run", video.path, d.path]
        var env = ProcessInfo.processInfo.environment
        env["LIVESPLAT_PROGRESS"] = "1"; env["LIVESPLAT_MODELS"] = Paths.models
        p.environment = env; p.currentDirectoryURL = d
        let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            Task { @MainActor in self?.feed(data) }
        }
        p.terminationHandler = { [weak self] pr in
            let code = pr.terminationStatus
            Task { @MainActor in self?.ended(code) }
        }
        do { try p.run() } catch { failedStep = "unknown"; return }
        proc = p; running = true; started = Date(); now = Date(); startFrac = overall
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in Task { @MainActor in self?.now = Date() } }
    }

    /// Zatrzymanie całego drzewa procesów: przebieg -> proces kroku -> COLMAP (od liści, żeby nic nie zostało osierocone).
    func stop() {
        guard let p = proc, p.isRunning else { return }
        func children(_ pid: Int32) -> [Int32] {                             // libproc (bez /usr/bin/pgrep: piaskownica)
            var buf = [pid_t](repeating: 0, count: 256)
            let n = proc_listchildpids(pid, &buf, Int32(buf.count * MemoryLayout<pid_t>.size))
            return n > 0 ? Array(buf.prefix(Int(n))) : []
        }
        func tree(_ pid: Int32) -> [Int32] { children(pid).flatMap { tree($0) } + [pid] }
        stopping = true
        // przebieg sam zatrzymuje bieżący krok i zapisuje „PRZERWANE” (Pipeline.run, SIGTERM); po 5 s resztki drzewa siłą
        let top = p.processIdentifier, all = tree(top)
        kill(top, SIGTERM)
        DispatchQueue.global().asyncAfter(deadline: .now() + 5) { for pid in all where kill(pid, 0) == 0 { kill(pid, SIGKILL) } }
    }

    private func feed(_ data: Data) {
        if data.isEmpty { return }
        buf.append(data)
        while let nl = buf.firstIndex(of: 10) {
            let line = String(decoding: buf[buf.startIndex..<nl], as: UTF8.self); buf.removeSubrange(buf.startIndex...nl)
            handle(line)
        }
    }

    private func handle(_ line: String) {
        if line.hasPrefix("@@P ") {
            if let f = Double(line.dropFirst(4)), let i = steps.firstIndex(where: { $0.state == .running }) { steps[i].frac = f }
            return
        }
        log.append(line); if log.count > 400 { log.removeFirst(log.count - 400) }
        // znaczniki Pipeline: "HH:mm:ss START x", "HH:mm:ss OK x (N s)", "pominięty (zrobiony): x"
        let body = line.count > 9 && line.dropFirst(2).hasPrefix(":") ? String(line.dropFirst(9)) : line
        if body.hasPrefix("START "), let i = steps.firstIndex(where: { $0.id == String(body.dropFirst(6)) }) {
            steps[i].state = .running; steps[i].frac = 0
            if steps[i].id == "train", let s = seconds, let d = dir, let n = Job.trainFrames(d) { rescale(seconds: s, frames: n) }   // dokładna liczba kroków treningu
        }
        else if body.hasPrefix("OK "), let n = body.dropFirst(3).split(separator: " ").first, let i = steps.firstIndex(where: { $0.id == n }) { steps[i].state = .done; steps[i].frac = 1 }
        else if body.hasPrefix("pominięty (zrobiony): "), let i = steps.firstIndex(where: { $0.id == String(body.dropFirst(22)) }) { steps[i].state = .skipped }
    }

    private func ended(_ code: Int32) {
        if !buf.isEmpty { handle(String(decoding: buf, as: UTF8.self)); buf = Data() }
        running = false; timer?.invalidate(); timer = nil; now = Date(); proc = nil
        let ok = code == 0 && steps.allSatisfy { $0.state == .done || $0.state == .skipped }
        if !ok {
            let f = steps.first { $0.state == .running }
            for i in steps.indices where steps[i].state == .running { steps[i].state = .failed }
            failedStep = stopping ? "stopped" : f?.id ?? "unknown"
        }
        stopping = false
        onFinish?(ok)
        afterStop?(); afterStop = nil
    }
}

func humanTime(_ s: Double) -> String {
    let m = Int((s / 60).rounded())
    if m < 1 { return "less than a minute" }
    if m < 60 { return m == 1 ? "about 1 minute" : "about \(m) minutes" }
    let h = m / 60, r = (m % 60 + 2) / 5 * 5
    return "about \(h) hour\(h > 1 ? "s" : "")" + (r > 0 && r < 60 ? " \(r) minutes" : "")
}

// MARK: - widoki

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

/// Wybór filmu albo katalogu zdjęć (okno systemowe).
@MainActor func pickVideo() -> URL? {
    let p = NSOpenPanel(); p.allowedContentTypes = [.movie, .folder]; p.canChooseDirectories = true
    p.message = "Choose a video of a room, or a folder of photos taken in order"; p.prompt = "Choose"
    return p.runModal() == .OK ? p.url : nil
}

/// Ekran główny (8.11, przeprojektowany): belka tytułowa okna („How to Record”),
/// siatka miejsc na całą szerokość (na końcu przykłady Zip-NeRF, SampleCard); film można upuścić na całe okno.
struct HomeView: View {
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var peer: PeerReceiver
    @State var dropping = false
    var scroll = true                                                         // false: bez przewijania (zrzut diagnostyczny)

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

    /// „How to Record” w wierszu nagłówka „Memories” (9.11; wcześniej w belce tytułowej okna).
    static func tipsButton(_ show: Binding<Bool>) -> some View {
        Button { show.wrappedValue.toggle() } label: { Label("How to Record", systemImage: "questionmark.circle").labelStyle(.titleAndIcon) }
            .popover(isPresented: show, arrowEdge: .bottom) { TipsView().padding(20).frame(width: 560) }
    }

    /// Zawsze siatka kafelków (10.11: bez osobnego ekranu powitalnego; przykłady Zip-NeRF na końcu).
    var content: some View { PlacesGrid().padding(.horizontal, 32).padding(.vertical, 28) }
}

/// Przykład Zip-NeRF do pobrania (10.11): miniatura z plakietką „Sample”, kliknięcie - okno z informacją, skąd film (nie nasze nagranie),
/// rozmiarem i czasem, potem pobranie i zwykłe przetwarzanie (AppModel.startSample).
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
        .overlay(alignment: .topTrailing) {                                    // jak „…” na kafelkach wspomnień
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

    var remove: some View { Button("Delete…", role: .destructive) { deleting = true } }   // jak „Delete…” wspomnień: z potwierdzeniem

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

/// Plakietka „Sample” na kafelku przykładu i wspomnienia z niego (nie nasze nagranie).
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
    @State var hovered: String? = nil                                         // kafelek pod myszą: podświetlenie i menu „…”
    @State var adding = false                                                 // wybór źródła po kliknięciu kafelka „+”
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
                // odbiór włączony: kafelek „+” czeka na iPhone'a, aż użytkownik kliknie go znowu (wtedy odbiór się wyłącza)
                Button {
                    if peer.denied { PeerReceiver.openSettings() }                     // brak zgody na sieć lokalną: do Ustawień
                    else if peer.on { if peer.incoming == nil { app.receive(false) } } else { adding = true }
                } label: {
                    NewCard(hovered: hovered == NewCard.id, waiting: peer.on, problem: peer.problem, denied: peer.denied)
                }.buttonStyle(.plain).help(peer.denied ? PeerReceiver.deniedText : peer.on ? "Click to stop receiving from your iPhone" : "")
                    .onHover { h in if h { hovered = NewCard.id } else if hovered == NewCard.id { hovered = nil } }
                    .overlay(alignment: .topTrailing) {                                // brak zgody: rezygnacja z odbioru (kafelek wraca do „+”)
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
                // na końcu: przykłady Zip-NeRF do pobrania - zawsze (także obok własnych wspomnień), poza dodanymi i usuniętymi przez użytkownika
                // („Delete…” na kafelku przykładu)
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

    /// Dwa źródła nowego wspomnienia (kafelek „+”).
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

/// Pierwszy kafelek siatki: nowe wspomnienie (z iPhone'a albo z filmu / katalogu zdjęć).
struct NewCard: View {
    static let id = "+"
    var hovered = false
    var waiting = false                                                       // odbiór włączony: „Ready for your iPhone”
    var problem: String? = nil
    var denied = false                                                        // brak zgody na sieć lokalną: kliknięcie otwiera Ustawienia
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

/// Wspomnienie w trakcie odbioru z iPhone'a (zanim powstanie place.json i zwykły kafelek).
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
            Color.secondary.opacity(0.12).aspectRatio(4 / 3, contentMode: .fit)            // rozmiar z kolumny siatki, obraz tylko wypełnia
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
                    let started = FileManager.default.fileExists(atPath: place.dir.path + "/run.log")
                    Circle().fill(busy ? Color.orange : !place.supported ? Color.red : place.done ? Color.green : Color.secondary).frame(width: 7, height: 7)
                    Text(busy ? "Working…" : !place.supported ? "Not supported" : place.done ? "Ready" : started ? "Not finished" : "Not started")
                    Text("·")
                    Text(place.created.formatted(date: .abbreviated, time: .omitted))
                        .help(place.generated.map { "Recorded \(place.created.formatted(date: .long, time: .shortened)) · Created \($0.formatted(date: .long, time: .shortened))" } ?? "")
                }.font(.caption).foregroundStyle(.secondary)
            }
        }
        .contentShape(Rectangle())
        .animation(.easeOut(duration: 0.15), value: hovered)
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
                if Thumbs.isFolder(video) { Text("\(Int((seconds * Masks.KEY_RATE).rounded())) photos").foregroundStyle(.secondary) }
                if seconds > 0 {
                    Text("This will take \(humanTime(max(300, Job.estimate(seconds: seconds, frames: Thumbs.frames(video, seconds: seconds))))). You can keep using your Mac in the meantime.")
                        .foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                if needsModels {                                              // pierwsze miejsce: modele do pobrania (krok "models", ModelStore.swift)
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
                let v = video
                if let im = await Task.detached(operation: { Thumbs.photo(v, side: 1200) }).value { thumb = NSImage(cgImage: im, size: NSSize(width: im.width, height: im.height)) }
                return
            }
            let g = AVAssetImageGenerator(asset: AVURLAsset(url: video)); g.appliesPreferredTrackTransform = true; g.maximumSize = CGSize(width: 1200, height: 1200)
            if let im = try? await g.image(at: CMTime(seconds: min(3, seconds / 3), preferredTimescale: 600)).image {
                thumb = NSImage(cgImage: im, size: NSSize(width: im.width, height: im.height))
            }
        }
    }
}

/// Powrót do siatki wspomnień: zawsze ten sam przycisk w lewym górnym rogu (podgląd, tworzenie, wybrany film).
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
                .overlay(alignment: .top) {                                    // „‹ My memories” jak w podglądzie wspomnienia (Preview.swift)
                    HStack { BackToMemories { app.reload(); app.screen = .home }; Spacer() }
                        .padding(.horizontal, 16).padding(.top, 34).padding(.bottom, 10)
                        .background(LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom))
                        .foregroundStyle(.white)
                }
            // panel przewijany: rozwinięte szczegóły nie powiększają okna
            GeometryReader { g in ScrollView(.vertical) {
            VStack(alignment: .leading, spacing: 22) {
                VStack(alignment: .leading, spacing: 6) {
                    Text(job.problem?.0 ?? "Creating your memory").font(.title.weight(.semibold))
                    Text(place.title).foregroundStyle(.secondary)
                }
                VStack(alignment: .leading, spacing: 18) {
                    ForEach(Job.stages.filter { s in !s.steps.allSatisfy { id in ["models", "sample"].contains(id) && job.steps.first { $0.id == id }?.state == .skipped } }, id: \.title) { s in StageRow(stage: s) }
                }
                if place.narrowLens { LensNote() }
                if !job.running && !ModelStore.ready { ModelsNote() }               // przed pierwszym przebiegiem (nagranie z iPhone'a nie przechodzi przez ChosenView)
                if let pr = job.problem {
                    Text(pr.1).fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Button(job.failedStep == "stopped" ? "Continue" : "Try again") { app.resume(place) }.buttonStyle(.borderedProminent)
                    }
                } else {
                    VStack(alignment: .leading, spacing: 8) {
                        ProgressView(value: job.overall).controlSize(.large)
                        Text(job.eta.map { t in let s = humanTime(t); return s.prefix(1).uppercased() + s.dropFirst() + " left" } ?? "Working out how long this will take…")
                            .foregroundStyle(.secondary).monospacedDigit()
                    }
                    Text("You can keep using your Mac. We'll let you know when your memory is ready.").font(.callout).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack {
                        Button("Pause") { job.stop() }
                    }
                }
                Spacer()
                // przycisk zamiast DisclosureGroup: ten na macOS reagował tylko na strzałkę i przy częstym odświeżaniu w trakcie treningu
                // gubił kliknięcia; tekst w kolorze drugorzędnym wyglądał na wyłączony
                Button { withAnimation(.easeInOut(duration: 0.15)) { details.toggle() } } label: {
                    HStack(spacing: 6) {
                        Image(systemName: "chevron.right").rotationEffect(.degrees(details ? 90 : 0)).font(.caption.weight(.semibold))
                        Text("Details")
                        Spacer()
                    }.contentShape(Rectangle())
                }.buttonStyle(.plain).font(.callout)
                if details { DetailsView(place: place).font(.callout) }
            }
            .padding(32).frame(width: 400).frame(minHeight: g.size.height, alignment: .top)
            } }.frame(width: 400)
            .background(Color(nsColor: .windowBackgroundColor))
        }
    }
}

/// Uwaga o obiektywie (film nie z 0,5×).
/// Informacja przed pierwszym przebiegiem: modele zostaną pobrane (krok "models", ModelStore.swift).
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

/// Szczegóły przebiegu (dla pomocy technicznej): kroki z czasami i błąd po angielsku (z run.log), kopiowanie raportu, plik dziennika,
/// końcówka dziennika (na żywo z przebiegu, inaczej z output.log miejsca).
struct DetailsView: View {
    @EnvironmentObject var job: Job
    let place: Place
    @State var copied = false
    var body: some View {
        let r = RunReport(place: place, job: job)
        VStack(alignment: .leading, spacing: 10) {
            // czasy kroków tylko w raporcie (Copy report), nie na ekranie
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

/// Raport przebiegu miejsca: kroki (nazwa po angielsku, czas albo stan) z run.log, błąd, końcówka dziennika, tekst do skopiowania.
struct RunReport {
    static let names = ["sample": "Downloading the sample", "models": "Downloading tools", "frames": "Reading the video", "masks": "Leaving out people", "colmap": "Retracing camera movement", "scale": "Working out the size",
                        "session": "Preparing frames", "depth": "Measuring distances", "split": "Checking frame quality", "depth_cons": "Making distances agree",
                        "init": "Building a first draft", "train": "Refining the room"]
    var steps = [(String, String, String)]()                                  // (krok, nazwa, czas / stan)
    var problem: String? = nil
    var lines = [String]()
    var logFile = "output.log"
    var text = ""

    @MainActor init(place: Place, job: Job) {
        let d = place.dir.path, run = (try? String(contentsOfFile: d + "/run.log", encoding: .utf8)) ?? ""
        // ostatnia próba: od ostatniego nagłówka "== livesplat"; czasy kroków z całego pliku (kroki z wcześniejszych prób są pominięte w kolejnych)
        var secs = [String: String](), lastErr: String? = nil
        for l in run.split(separator: "\n") {
            let b = l.count > 9 && l.dropFirst(2).hasPrefix(":") ? l.dropFirst(9) : l[...]
            if b.hasPrefix("== livesplat") { lastErr = nil }
            if b.hasPrefix("OK "), let p = b.dropFirst(3).split(separator: " ").first {
                let n = b.split(separator: "(").last.map { $0.dropLast(3) } ?? ""; secs[String(p)] = n.isEmpty ? "done" : fmtSecs(Double(n) ?? 0)
            }
            if b.hasPrefix("BŁĄD: krok ") { lastErr = String(b) }
        }
        let running = job.running && job.isFor(place)
        for (id, _) in Job.plan {
            let st = running ? job.steps.first { $0.id == id }?.state : nil
            let v = st == .running ? "working…" : secs[id] ?? (lastErr?.contains("krok \(id == "depth_cons" ? "depth-cons" : id) ") == true ? "failed" : "–")
            steps.append((id, RunReport.names[id] ?? id, v))
        }
        if let e = lastErr {
            let id = Job.plan.map { $0.0 }.first { e.contains("krok \($0 == "depth_cons" ? "depth-cons" : $0) ") } ?? "", name = RunReport.names[id] ?? "A step"
            if let sig = e.range(of: "sygnał ") { problem = "\(name) stopped unexpectedly (crash, signal \(e[sig.upperBound...].prefix { $0.isNumber }))." }
            else if let c = e.range(of: "kodem ") { problem = "\(name) ended with an error (code \(e[c.upperBound...].prefix { $0.isNumber || $0 == "-" }))." }
            else { problem = "\(name) failed." }
        }
        // dziennik: na żywo (ten przebieg), inaczej końcówka output.log (dawne przebiegi: run.log)
        if running || (job.isFor(place) && !job.log.isEmpty) { lines = job.log }
        else {
            if !FileManager.default.fileExists(atPath: d + "/output.log") { logFile = "run.log" }
            let s = (try? String(contentsOfFile: d + "/" + logFile, encoding: .utf8)) ?? ""
            lines = Array(s.split(separator: "\n", omittingEmptySubsequences: false).map(String.init).filter { !$0.hasPrefix("@@P") }.suffix(300))
        }
        let msg = lines.last { $0.hasPrefix("BŁĄD:") && !$0.hasPrefix("BŁĄD: krok ") }   // komunikat samego kroku
        if let msg, problem != nil { problem! += " Message: " + msg.dropFirst(6) }
        let os = ProcessInfo.processInfo.operatingSystemVersionString
        let fov = place.fieldOfView.map { String(format: "%.0f° (%@)", $0, $0 < 80 ? "not 0.5× camera" : "0.5× camera") } ?? "not measured yet"
        text = "\(Brand.name) report\nMemory: \(place.title)\nVideo: \(place.video ?? "-")\nField of view: \(fov)\nmacOS: \(os)\n\nSteps:\n"
            + steps.map { "  \($0.1): \($0.2)" }.joined(separator: "\n") + "\n" + (problem.map { "\nProblem: \($0)\n" } ?? "")
            + "\nLog (last \(min(lines.count, 200)) lines):\n" + lines.suffix(200).joined(separator: "\n") + "\n"
    }
}

func fmtSecs(_ s: Double) -> String { let t = Int(s.rounded()); return t < 60 ? "\(t) s" : t < 3600 ? "\(t / 60) min \(t % 60) s" : "\(t / 3600) h \(t / 60 % 60) min" }

struct StageRow: View {
    @EnvironmentObject var job: Job
    let stage: Job.Stage
    var body: some View {
        let st = job.stageState(stage)
        let tint: Color = st == .done ? .green : st == .running ? .accentColor : st == .failed ? .red : .secondary
        HStack(alignment: .center, spacing: 14) {                             // ikona na środku wiersza (nazwa albo nazwa + opis + pasek)
            ZStack {
                Circle().fill(tint.opacity(st == .pending ? 0.1 : 0.18))
                Image(systemName: st == .done ? "checkmark" : st == .failed ? "exclamationmark" : stage.symbol).font(.system(size: 17, weight: .medium)).foregroundStyle(tint)
            }.frame(width: 40, height: 40)
            VStack(alignment: .leading, spacing: 4) {
                Text(stage.title).font(.headline).foregroundStyle(st == .pending ? .secondary : .primary)
                if st == .running {
                    Text(stage.detail).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    ProgressView(value: job.stageFrac(stage)).controlSize(.small)
                }
            }
        }
    }
}

/// Klatka robocza do pokazania: bez pasów (valid_rows z view.json / video.json) i obrócona z powrotem tak, by „góra” (up_cam) była u góry.
enum FrameLook {
    static let ctx = CIContext()
    static func load(_ path: String, _ dir: URL) -> NSImage? {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil), var im = CGImageSourceCreateImageAtIndex(src, 0, nil) else { return nil }
        // view.json (od 8.11, zapisany na starcie kroku klatek), dla starszych miejsc video.json (powstaje dopiero na końcu kroku)
        let v = ["view.json", "video.json"].lazy.compactMap { (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent($0)))) as? [String: Any] }.first
        if let rows = v?["valid_rows"] as? [Int], rows.count == 2, rows[1] > rows[0], let c = im.cropping(to: CGRect(x: 0, y: rows[0], width: im.width, height: rows[1] - rows[0])) { im = c }
        let up = v?["up_cam"] as? [Double] ?? [0, -1, 0]
        let o: CGImagePropertyOrientation? = up[0] < -0.5 ? .right : up[0] > 0.5 ? .left : up[1] > 0.5 ? .down : nil
        if let o, let r = ctx.createCGImage(CIImage(cgImage: im).oriented(o), from: CIImage(cgImage: im).oriented(o).extent) { im = r }
        return NSImage(cgImage: im, size: NSSize(width: im.width, height: im.height))
    }
}

/// Klatki filmu na dużym ekranie w trakcie pracy (pokaz z przenikaniem i powolnym przybliżeniem); przed wyciągnięciem klatek - miniatura.
struct FramesShow: View {
    let place: Place
    @State var files = [String]()
    @State var idx = 0
    @State var image: NSImage? = nil
    @State var zoom = false
    var body: some View {
        Color.black.overlay {                                                 // zdjęcie wypełnia miejsce, ale nie wyznacza układu
            if let image {
                Image(nsImage: image).resizable().scaledToFill()
                    .scaleEffect(zoom ? 1.08 : 1.0).animation(.linear(duration: files.isEmpty ? 60 : 3.5), value: zoom)
                    .id(idx).transition(.opacity.animation(.easeInOut(duration: 1)))
            }
        }.clipped()
        // pętla w zadaniu widoku (żyje mimo odświeżania panelu co sekundę; Timer.publish w strukturze widoku powstawał od nowa i nie strzelał)
        .task(id: place.id) {
            while !Task.isCancelled { refresh(); next(); try? await Task.sleep(for: .seconds(3.5)) }
        }
    }
    @State var final = false
    /// Do ~60 klatek równo z całego filmu, po kolei: klatki kluczowe (najostrzejsze w otoczeniu, keyframes.json po kroku masek) - wtedy lista
    /// już się nie zmienia; wcześniej wszystkie dotąd wyciągnięte klatki (lista odświeżana co slajd, żeby nie utknąć na początku filmu).
    func refresh() {
        if final { return }
        let d = place.dir.appendingPathComponent("video").path
        var names = [String]()
        if let kd = try? Data(contentsOf: place.dir.appendingPathComponent("keyframes.json")), let key = try? JSONDecoder().decode(Masks.Keyframes.self, from: kd),
           let vd = try? Data(contentsOf: place.dir.appendingPathComponent("video.json")),
           let fr = (try? JSONSerialization.jsonObject(with: vd) as? [String: Any])?["frames"] as? [[String: Any]] {
            names = key.key.compactMap { $0 < fr.count ? fr[$0]["file"] as? String : nil }; final = !names.isEmpty
        }
        if names.isEmpty { names = ((try? FileManager.default.contentsOfDirectory(atPath: d)) ?? []).filter { $0.hasSuffix(".jpg") }.sorted() }
        guard !names.isEmpty else { return }
        let step = max(1.0, Double(names.count) / 60)
        let pick = stride(from: 0.0, to: Double(names.count), by: step).map { "\(d)/\(names[Int($0)])" }
        if pick != files {                                                    // ta sama pozycja w filmie po zmianie listy
            let at = files.isEmpty ? 0 : Double(idx % files.count) / Double(files.count)
            files = pick; idx = Int(at * Double(pick.count))
        }
    }
    func next() {
        // bez klatek (pobieranie modeli, początek kroku klatek): sama miniatura, raz i powolne przybliżanie, zamiast przenikania co slajd do tego samego obrazka
        if files.isEmpty {
            guard image == nil, let im = NSImage(contentsOf: place.thumb) else { return }
            image = im; zoom = false; DispatchQueue.main.async { zoom = true }
            return
        }
        let im = FrameLook.load(files[idx % files.count], place.dir)
        if let im { withAnimation { image = im; idx += 1 } }
        if ProcessInfo.processInfo.environment["LIVESPLAT_SHOT"] != nil { print("slajd \(idx) z \(files.count)") }   // diagnostyka
        zoom = false; DispatchQueue.main.async { zoom = true }
    }
}
