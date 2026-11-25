// The memory view's Share button (PlaceViewer's top bar) and its panel: a link anyone can open in a web browser (memorooms.app/view)
// for a few days, made on request (Sharing.share: Sign in with Apple the first time, a copy without private metadata uploaded), then
// shown with Copy, Open and Stop Sharing for as long as it works.
import AppKit
import AuthenticationServices
import SwiftUI

// Sheets (Sign in with Apple, the sign-out question) are shown on the main window, after closing the popover: a sheet asked from
// inside the popover attaches to the popover's own window, which can't show it - the app only dims.

struct ShareButton: View {
    let place: Place
    @State private var open = false
    @State private var signingInHere = false                                   // this button's Sign in with Apple is under way
    @State private var reopened = false                                        // ...and its panel came back for the service's part
    @ObservedObject private var sharing = Sharing.shared
    @StateObject private var model: ShareModel
    /// linkPreview: the picture for the link's preview in messengers (PreviewModel.linkPreview: rendered from the start pose).
    init(place: Place, linkPreview: @escaping @MainActor () async -> Data?) {
        self.place = place; _model = StateObject(wrappedValue: ShareModel(place, linkPreview: linkPreview))
    }
    var body: some View {
        // The viewer is dark (its top bar over the splat), the popover is not: the popover and its content follow the system's
        // appearance - set on the button too, since the popover takes its appearance from the view it comes from.
        let system: ColorScheme = NSApp.effectiveAppearance.bestMatch(from: [.darkAqua, .aqua]) == .darkAqua ? .dark : .light
        Button { open = true } label: { Label("Share", systemImage: "square.and.arrow.up").foregroundStyle(.white) }
            .disabled(!Sharing.canShare(place))
            .help(Sharing.canShare(place) ? "Share this memory as a link" : "Only memories made in Memorooms can be shared")
            .popover(isPresented: $open, arrowEdge: .bottom) {
                SharePanel(model: model, signIn: signIn, signOut: signOut, saveWebPage: saveWebPage).environment(\.colorScheme, system)
                    .foregroundStyle(Color.primary).buttonStyle(.bordered)   // the label colour - not `.primary`, which is the bar's white
            }
            .environment(\.colorScheme, system)
            // Apple's sheet done: the panel again at once, showing the service's part of signing in
            .onChange(of: sharing.signingIn) { _, now in if now && signingInHere { reopened = true; open = true } }
    }

    /// Sign in with Apple over the main window; the panel again once Apple's sheet is done (signing in, then the switch or the error) -
    /// only once: closed while the service signs in, it stays closed. Cancelled or failed at Apple: the panel again then.
    func signIn() {
        let window = NSApp.mainWindow
        open = false
        signingInHere = true
        Task { @MainActor in
            model.error = nil
            do { try await Sharing.shared.signIn(over: window) } catch Sharing.Failure.signInCancelled {} catch { model.error = error.localizedDescription }
            if !reopened { open = true }
            signingInHere = false; reopened = false
        }
    }

    /// The memory as one web page (WebPage.swift): the save panel on the main window.
    func saveWebPage() {
        open = false
        WebPage.saveAs(place, over: NSApp.mainWindow, preview: model.linkPreview)
    }

    /// Asks first (what signing out means), on the main window; deleting the account is offered at the bottom of that sheet.
    func signOut() {
        let window = NSApp.mainWindow
        open = false
        SignOutSheet.show(over: window) { choice in
            switch choice {
            case .signOut: Task { await Sharing.shared.logOut() }
            case .deleteAccount: confirmDelete(over: window)
            case .cancel: break
            }
        }
    }

    private func confirmDelete(over window: NSWindow?) {
        let ask = NSAlert()
        ask.alertStyle = .warning
        ask.messageText = "Delete your account?"
        ask.informativeText = "Your account and all memories you shared will be deleted, and their links will stop working. This can't be undone."
        ask.addButton(withTitle: "Cancel")                              // the default (Return): deleting needs a click
        let delete = ask.addButton(withTitle: "Delete Account")
        delete.hasDestructiveAction = true
        present(ask, over: window) { answer in
            guard answer == .alertSecondButtonReturn else { return }
            Task { @MainActor in
                do { try await Sharing.shared.deleteAccount() } catch {
                    let failed = NSAlert()
                    failed.messageText = "Your account wasn't deleted"
                    if case Sharing.Failure.notSignedIn = error {
                        failed.informativeText = "You were signed out. Sign in again in the Share panel, then delete your account."
                    } else if error is Sharing.Failure {
                        failed.informativeText = error.localizedDescription
                    } else {
                        failed.informativeText = "\(error.localizedDescription) Check your connection and try again."
                    }
                    present(failed, over: window) { _ in }
                }
            }
        }
    }

    /// A sheet over `window` (the alert window right away if there is none); `done` gets the button.
    private func present(_ alert: NSAlert, over window: NSWindow?, done: @escaping (NSApplication.ModalResponse) -> Void) {
        // after the previous alert's sheet has gone: a sheet can't open while another one closes
        DispatchQueue.main.async {
            if let window { alert.beginSheetModal(for: window, completionHandler: done) } else { done(alert.runModal()) }
        }
    }
}

/// Signing out, asked in a sheet laid out like the system's alerts, with Delete Account in a footer below the buttons (an NSAlert
/// can't have anything there: deleting is the rare choice, so not a third button).
struct SignOutSheet: View {
    enum Choice { case signOut, cancel, deleteAccount }
    let done: (Choice) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 0) {
                Text("Sign out of sharing?").font(.headline)
                Text("Memories you shared stay available until their links expire. You can sign in again anytime to share more.")
                    .fixedSize(horizontal: false, vertical: true).padding(.top, 10)
                HStack(spacing: 10) {
                    Button { done(.cancel) } label: { Text("Cancel").frame(maxWidth: .infinity) }.keyboardShortcut(.cancelAction)
                    Button { done(.signOut) } label: { Text("Sign Out").frame(maxWidth: .infinity) }.keyboardShortcut(.defaultAction)
                }
                .controlSize(.large).padding(.top, 20)
            }
            .padding(22)
            Divider()
            HStack {                                                          // the footer: deleting the account
                Text("Done with sharing for good?").foregroundStyle(.secondary)
                Spacer()
                Button("Delete Account…") { done(.deleteAccount) }.buttonStyle(.link)
            }
            .font(.footnote).padding(.horizontal, 22).padding(.vertical, 12)
        }
        .frame(width: 300)
    }

    /// The sheet over `window` (a modal window if there is none); `done` once it has closed.
    @MainActor static func show(over window: NSWindow?, done: @escaping (Choice) -> Void) {
        let sheet = NSWindow(contentRect: .zero, styleMask: [.titled], backing: .buffered, defer: true)
        var picked = Choice.cancel
        sheet.contentViewController = NSHostingController(rootView: SignOutSheet { choice in
            picked = choice
            if let parent = sheet.sheetParent { parent.endSheet(sheet) } else { NSApp.stopModal() }
        })
        if let window {
            window.beginSheet(sheet) { _ in DispatchQueue.main.async { done(picked) } }   // the next sheet after this one has gone
        } else {
            NSApp.runModal(for: sheet); sheet.orderOut(nil); done(picked)
        }
    }
}

/// The system's Sign in with Apple button (its look is Apple's rule); the action is ours (ShareButton.signIn).
struct AppleSignInButton: NSViewRepresentable {
    let dark: Bool, action: () -> Void
    final class Target: NSObject { var action: () -> Void = {}; @objc func clicked() { action() } }
    func makeCoordinator() -> Target { Target() }
    func makeNSView(context: Context) -> ASAuthorizationAppleIDButton {
        let button = ASAuthorizationAppleIDButton(authorizationButtonType: .signIn, authorizationButtonStyle: dark ? .white : .black)
        button.target = context.coordinator; button.action = #selector(Target.clicked)
        return button
    }
    func updateNSView(_ button: ASAuthorizationAppleIDButton, context: Context) { context.coordinator.action = action }
}

/// State of the panel: the memory's link (if it has one), an upload in progress, the last error.
@MainActor final class ShareModel: ObservableObject {
    let place: Place
    let linkPreview: @MainActor () async -> Data?
    @Published var link: SharedLink?
    @Published var busy = false
    @Published var progress: Double? = nil                                     // 0...1 the file going up (Sharing.share; at 1 the service checks it); nil while the copy is written
    @Published var error: String? = nil { didSet { if error == nil { limitReached = false } } }
    @Published var limitReached = false                                        // the error is one of sharing's limits
    @Published var copied = false
    init(_ place: Place, linkPreview: @escaping @MainActor () async -> Data?) {
        self.place = place; self.linkPreview = linkPreview
        link = Sharing.links(place.dir).last
    }

    /// The link still works on the service: a link gone there (made room for newer ones, stopped elsewhere) is forgotten.
    func check() async {
        guard let link, await Sharing.shared.isLive(link) == false else { return }
        Sharing.forget(link, dir: place.dir)
        self.link = Sharing.links(place.dir).last
    }

    func share() async {
        guard let splat = place.file?.path else { return }
        busy = true; progress = nil; error = nil
        defer { busy = false; progress = nil }
        do {
            link = try await Sharing.shared.share(splat: splat, title: place.title, preview: await linkPreview(), dir: place.dir, over: NSApp.mainWindow) { [weak self] in self?.progress = $0 }
            copy()
        } catch Sharing.Failure.signInCancelled {
        } catch {
            self.error = error.localizedDescription
            limitReached = (error as? Sharing.Failure)?.isLimit ?? false
        }
    }

    func stop() async {
        guard let link else { return }
        busy = true; error = nil
        defer { busy = false }
        do { try await Sharing.shared.stopSharing(link, dir: place.dir, over: NSApp.mainWindow); self.link = Sharing.links(place.dir).last }
        catch { self.error = error.localizedDescription }
    }

    func copy() {
        guard let link else { return }
        NSPasteboard.general.clearContents(); NSPasteboard.general.setString(link.url, forType: .string)
        copied = true
        Task { try? await Task.sleep(for: .seconds(2)); copied = false }
    }
}

/// Two ways, equal: a web page (Save…: one file, no account), then a link - one switch: on - the memory has a link (made when
/// switched on, with upload progress), shown with Copy and Open; off - no link (switching off stops the link for everyone); not signed
/// in: the Sign in with Apple button instead of the switch (a link is still shown - stopping it needs the account that shared it).
/// At the bottom while signed in with Apple: Sign Out (links keep working; deleting the account is offered there).
struct SharePanel: View {
    @ObservedObject var model: ShareModel
    let signIn: () -> Void, signOut: () -> Void, saveWebPage: () -> Void
    @ObservedObject private var sharing = Sharing.shared
    @Environment(\.colorScheme) private var colorScheme
    var body: some View {
        let needsSignIn = !sharing.signedIn
        VStack(alignment: .leading, spacing: 12) {
            // a web page: one file (WebPage.swift) - no account, no expiry
            HStack {
                Label("Share as a file", systemImage: "doc.richtext").font(.headline)
                Spacer()
                Button("Save…", action: saveWebPage)
            }
            Text("One file that opens in any browser, also offline. Keep it, send it, or put it on your own website.")
                .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            Divider()
            HStack {                                                          // the switch at the right edge, as in System Settings
                Label("Share with a link", systemImage: "link").font(.headline)
                Spacer()
                if !needsSignIn {
                    Toggle("Share with a link", isOn: Binding(get: { model.link != nil || model.busy },
                                                              set: { on in Task { if on { await model.share() } else { await model.stop() } } }))
                        .toggleStyle(.switch).labelsHidden().disabled(model.busy)
                }
            }
            if !needsSignIn {
                // what may be shared (App Store: the rules for what people share, at hand where they share)
                Text("Sharing is free. Links work for up to 7 days. [Terms](https://memorooms.app/rules/)")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if needsSignIn && sharing.signingIn {
                ProgressView { Text("Signing in…").font(.footnote).foregroundStyle(.secondary) }.progressViewStyle(.linear)
            } else if needsSignIn {
                Text("To share a link, sign in with your Apple Account.").font(.callout).fixedSize(horizontal: false, vertical: true)
                AppleSignInButton(dark: colorScheme == .dark, action: signIn).frame(height: 32)
            }
            if let link = model.link {
                HStack(spacing: 8) {
                    // without the scheme, so the whole link fits (Copy copies it all)
                    Text(link.url.replacingOccurrences(of: "https://", with: "")).font(.callout.monospaced()).textSelection(.enabled).lineLimit(1).truncationMode(.middle)
                        .padding(.horizontal, 9).padding(.vertical, 6).frame(maxWidth: .infinity, alignment: .leading)
                        .background(.quaternary, in: RoundedRectangle(cornerRadius: 6))
                    Button { model.copy() } label: { Text(model.copied ? "Copied" : "Copy").frame(minWidth: 52) }
                        .buttonStyle(.borderedProminent)
                }
                HStack {
                    Text("Works until \(link.expiryDate.formatted(date: .abbreviated, time: .shortened))")
                    Spacer()
                    Button("Open in Browser") { if let url = URL(string: link.url) { NSWorkspace.shared.open(url) } }.buttonStyle(.link)
                }
                .font(.footnote).foregroundStyle(.secondary)
            } else if model.busy {
                // one bar, always labelled (the panel keeps its height): the copy and its preview picture being made, the upload, then
                // the service storing and checking the file
                // (a value of nil does not make a determinate bar indeterminate on macOS - it draws it empty: two kinds of bar)
                if let progress = model.progress, progress >= 1 {
                    ProgressView { Text("Finishing…").font(.footnote).foregroundStyle(.secondary) }.progressViewStyle(.linear)
                } else {
                    let progress = model.progress ?? 0                         // preparing: empty, not moving
                    ProgressView(value: progress) {
                        Text(model.progress == nil ? "Preparing…" : "Uploading… \(Int(progress * 100))%").font(.footnote).foregroundStyle(.secondary)
                    }
                }
            }
            if let error = model.error {
                Text(error).font(.callout).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            if model.limitReached {
                // what people would pay for more: asked where they hit a limit
                Text("Need more? Contact us at [hello@memorooms.app](mailto:hello@memorooms.app?subject=Sharing%20limits).")
                    .font(.footnote).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            if sharing.signedIn && sharing.hasAccount {
                Divider()
                HStack {
                    Text("Signed in with your Apple Account")
                    Spacer()
                    Button("Sign Out…", action: signOut).buttonStyle(.link)
                }
                .font(.footnote).foregroundStyle(.secondary)
            }
        }
        .padding(16).frame(width: 380)
        .task { await model.check() }
    }
}
