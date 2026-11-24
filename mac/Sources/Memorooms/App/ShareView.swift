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
                SharePanel(model: model, signIn: signIn, signOut: signOut).environment(\.colorScheme, system)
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

    /// Asks first (what signing out means), on the main window.
    func signOut() {
        let window = NSApp.mainWindow
        open = false
        let ask = NSAlert()
        ask.messageText = "Sign out of sharing?"
        ask.informativeText = "Memories you shared stay available until their links expire. You can sign in again anytime to share more."
        ask.addButton(withTitle: "Sign Out"); ask.addButton(withTitle: "Cancel")
        let done = { (answer: NSApplication.ModalResponse) in if answer == .alertFirstButtonReturn { Task { await Sharing.shared.logOut() } } }
        if let window { ask.beginSheetModal(for: window, completionHandler: done) } else { done(ask.runModal()) }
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

/// One switch: on - the memory has a link (made when switched on, with upload progress), shown with Copy and Open; off - no link
/// (switching off stops the link for everyone). Not signed in: the Sign in with Apple button instead of the switch (a link is still
/// shown - stopping it needs the account that shared it). At the bottom while signed in with Apple: Sign Out (links keep working).
struct SharePanel: View {
    @ObservedObject var model: ShareModel
    let signIn: () -> Void, signOut: () -> Void
    @ObservedObject private var sharing = Sharing.shared
    @Environment(\.colorScheme) private var colorScheme
    var body: some View {
        let needsSignIn = !sharing.signedIn
        VStack(alignment: .leading, spacing: 12) {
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
                Text("To share memories, sign in with your Apple Account.").font(.callout).fixedSize(horizontal: false, vertical: true)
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
