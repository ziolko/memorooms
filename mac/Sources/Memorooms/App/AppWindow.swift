// Program window (Memorooms without arguments) for non-technical people, in English, without jargon: start screen (choosing a video, recording
// tips, saved places), working (4 stages instead of 10 steps, video frames on screen,
// time remaining, details hidden), done (walking through the place, Preview.swift). Processing: `Memorooms run` as a child process
// (the same executable; state and progress from <place>/status.json - RunStatus, Progress.swift; process output only for the log view). The window is created by AppKit (a SwiftUI WindowGroup
// in a program outside a .app bundle sometimes doesn't open a window).
import AppKit
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    var app: AppModel!
    private var openedBeforeLaunch = [URL]()                                  // files opened from Finder before the window exists
    /// Double-click / Open With in Finder: the files are added like those chosen in the dialog (AppModel.add).
    func application(_ sender: NSApplication, open urls: [URL]) {
        MainActor.assumeIsolated {
            guard let app else { openedBeforeLaunch += urls; return }
            app.add(urls)
        }
    }
    func applicationDidFinishLaunching(_ n: Notification) {
        MainActor.assumeIsolated {
            app = AppModel()
            if !openedBeforeLaunch.isEmpty { application(NSApp, open: openedBeforeLaunch); openedBeforeLaunch = [] }
            window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1100, height: 760), styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                              backing: .buffered, defer: false)
            window.title = Brand.name; window.titleVisibility = .hidden; window.toolbarStyle = .unified; window.minSize = NSSize(width: 900, height: 640)
            let host = NSHostingView(rootView: RootView().environmentObject(app).environmentObject(app.job).environmentObject(app.peer))
            host.sceneBridgingOptions = [.toolbars]                              // SwiftUI .toolbar buttons (HomeView) in the window's title bar
            window.contentView = host
            window.center(); window.setFrameAutosaveName("main")
            window.makeKeyAndOrderFront(nil)
            NSApp.activate(ignoringOtherApps: true)
            if let shotPath = ProcessInfo.processInfo.environment["MEMOROOMS_SHOT"] {   // diagnostics: window snapshot (without Metal layers) after 4 s
                DispatchQueue.main.asyncAfter(deadline: .now() + 4) { [app, window] in
                    guard let app, let view = window?.contentView else { return }
                    let size = view.bounds.size
                    if app.screen != .home {                                    // as drawn in the window (scroll views included)
                        if let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) {
                            view.cacheDisplay(in: view.bounds, to: rep)
                            try? rep.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: shotPath))
                        }
                        return
                    }
                    let screenView: AnyView = app.screen == .home ? AnyView(HomeView(scroll: false)) : AnyView(RootView())
                    let content = screenView.environmentObject(app).environmentObject(app.job).environmentObject(app.peer)
                        .frame(width: size.width)                          // the grid: its full height
                        .background(Color(nsColor: .windowBackgroundColor))
                    let renderer = ImageRenderer(content: content); renderer.scale = 2
                    if let image = renderer.nsImage, let tiff = image.tiffRepresentation, let bitmap = NSBitmapImageRep(data: tiff) {
                        try? bitmap.representation(using: .png, properties: [:])?.write(to: URL(fileURLWithPath: shotPath))
                    }
                }
            }
        }
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ s: NSApplication) -> Bool { true }

    /// Quitting during processing: a prompt; “Quit” stops the run cleanly (like Stop - finished steps are kept,
    /// “Continue” after relaunch finishes the rest) and only then quits the app (after 10 s at most).
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        MainActor.assumeIsolated {
            guard let app, app.job.running else { return .terminateNow }
            let alert = NSAlert()
            alert.messageText = "A memory is being created"
            alert.informativeText = "If you quit now, “\(app.job.title)” stops. \(Job.stopWarning)"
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
    @objc func showLicenses(_ sender: Any?) { MainActor.assumeIsolated { LicensesWindow.show() } }
    @objc func openDiscord(_ sender: Any?) { NSWorkspace.shared.open(Brand.discord) }
    /// Sharing's Sign in with Apple (Sharing.swift); shared links keep working until they expire.
    @objc func logOutOfSharing(_ sender: Any?) { MainActor.assumeIsolated { Task { await Sharing.shared.logOut() } } }
    @objc func goBack(_ sender: Any?) { MainActor.assumeIsolated { app?.goBack() } }
    @objc func goForward(_ sender: Any?) { MainActor.assumeIsolated { app?.goForward() } }
    /// Go › Back only away from the home screen, Forward only on it with a memory to return to; Log Out of Sharing only while signed in.
    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        MainActor.assumeIsolated {
            guard let app else { return false }
            switch item.action {
            case #selector(goBack(_:)): return app.screen != .home
            case #selector(goForward(_:)): return app.canGoForward
            case #selector(logOutOfSharing(_:)): item.isHidden = !Sharing.shared.hasAccount; return !item.isHidden
            default: return true
            }
        }
    }
}

/// Launches the window (from main.swift).
@MainActor func runGUI() -> Never {
    let application = NSApplication.shared, delegate = AppDelegate()
    application.setActivationPolicy(.regular); application.delegate = delegate
    let menu = NSMenu(), appItem = NSMenuItem(), appMenu = NSMenu()          // app menu: Log Out of Sharing (while signed in), Hide (⌘H), Quit (⌘Q)
    appMenu.addItem(withTitle: "Log Out of Sharing", action: #selector(AppDelegate.logOutOfSharing(_:)), keyEquivalent: "").target = delegate
    appMenu.addItem(withTitle: "Hide \(Brand.name)", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
    appMenu.addItem(withTitle: "Quit \(Brand.name)", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
    appItem.submenu = appMenu; menu.addItem(appItem)
    let editItem = NSMenuItem(), editMenu = NSMenu(title: "Edit")            // Edit: the standard text shortcuts (⌘Z, ⌘X, ⌘C, ⌘V, ⌘A) in text fields
    editMenu.addItem(withTitle: "Undo", action: Selector(("undo:")), keyEquivalent: "z")
    editMenu.addItem(withTitle: "Redo", action: Selector(("redo:")), keyEquivalent: "Z")
    editMenu.addItem(.separator())
    editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
    editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
    editMenu.addItem(withTitle: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v")
    editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
    editItem.submenu = editMenu; menu.addItem(editItem)
    let goItem = NSMenuItem(), goMenu = NSMenu(title: "Go")                   // Go: Back to the memories (⌘[), Forward to the last one left (⌘]), as in a browser
    goMenu.addItem(withTitle: "Back", action: #selector(AppDelegate.goBack(_:)), keyEquivalent: "[").target = delegate
    goMenu.addItem(withTitle: "Forward", action: #selector(AppDelegate.goForward(_:)), keyEquivalent: "]").target = delegate
    goItem.submenu = goMenu; menu.addItem(goItem)
    let helpItem = NSMenuItem(), helpMenu = NSMenu(title: "Help")            // Help: the community on Discord, Licenses… (open source used, with licenses)
    helpMenu.addItem(withTitle: "Join Discord…", action: #selector(AppDelegate.openDiscord(_:)), keyEquivalent: "").target = delegate
    let licenses = helpMenu.addItem(withTitle: "Licenses…", action: #selector(AppDelegate.showLicenses(_:)), keyEquivalent: "")
    licenses.target = delegate
    helpItem.submenu = helpMenu; menu.addItem(helpItem)
    application.mainMenu = menu; application.helpMenu = helpMenu
    withExtendedLifetime(delegate) { application.run() }
    exit(0)
}

struct RootView: View {
    @EnvironmentObject var app: AppModel
    var body: some View {
        Group {
            switch app.screen {
            case .home: HomeView()
            case .working(let p): WorkingView(place: p)
            case .viewing(let p): PlaceViewer(place: p) { app.goBack() }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Color(nsColor: .windowBackgroundColor))
        .overlay(alignment: .bottom) {                                         // on every screen: a file opened from Finder is imported behind any of them
            if let name = app.importing {
                HStack(spacing: 10) { ProgressView().controlSize(.small); Text("Adding “\(name)”…") }
                    .padding(.horizontal, 16).padding(.vertical, 10).background(.regularMaterial, in: Capsule()).padding(20)
                    .transition(.move(edge: .bottom).combined(with: .opacity))
            }
        }
        .animation(.easeInOut(duration: 0.25), value: app.screen)
        .animation(.easeOut(duration: 0.2), value: app.importing)
    }
}
