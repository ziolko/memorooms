import AVFoundation
import SwiftUI

@main
struct MemoroomsCaptureApp: App {
    var body: some Scene { WindowGroup { ContentView() } }
}

/// Main screen: record a room, then send the saved recordings to Memorooms on the Mac. Recordings stay on this iPhone until the user
/// sends them (send sheet) or deletes them. The send sheet opens by itself after a recording is saved; no Mac is searched for outside
/// the sheet, and nothing is sent until the user taps a Mac in it.
struct ContentView: View {
    @StateObject private var recorder = RoomRecorder()
    @StateObject private var finder = MacFinder()
    @State private var tips: TipsOpening?                          // tips sheet: before the first recording, or from the (i) button
    @State private var startAfterTips = false                      // “Continue” tapped in the tips sheet: start once it has closed
    @AppStorage("tipsSeen") private var tipsSeen = false           // “Continue” tapped once: later recordings start right away
    @State private var sending: SavedRecording?                    // send sheet, open while set
    @Environment(\.scenePhase) private var scenePhase
    @State private var confirmCancel = false                       // “Cancel” while recording: confirmation (the recording is lost)
    @State private var cameraDenied = false                        // no camera permission: ask to enable it in Settings
    @State private var recordingToDelete: SavedRecording?          // “Delete” on a saved recording: confirmation

    private var isCameraOnScreen: Bool { recorder.phase == .preparing || recorder.phase == .recording }

    /// Alert binding: shown while there is a start error; dismissing it clears the error.
    private var startErrorShown: Binding<Bool> {
        Binding(get: { recorder.startError != nil }, set: { if !$0 { recorder.startError = nil } })
    }

    /// Alert binding: shown while there is a save error; dismissing it clears the error.
    private var saveErrorShown: Binding<Bool> {
        Binding(get: { recorder.saveError != nil }, set: { if !$0 { recorder.saveError = nil } })
    }

    var body: some View {
        ZStack {
            // camera preview always in the tree, hidden outside recording: if SwiftUI removes the preview layer on a screen change while
            // the session is attaching it on its queue, AVCaptureVideoPreviewLayer attachToFigCaptureSession asserts (crash)
            CameraView(layer: recorder.preview)
                .ignoresSafeArea()
                .opacity(isCameraOnScreen ? 1 : 0)
                .allowsHitTesting(false)
            switch recorder.phase {
            case .idle: mainScreen
            case .preparing, .recording: recordingScreen
            case .saving: savingScreen
            }
        }
        .onAppear { UIApplication.shared.isIdleTimerDisabled = true }
        .onChange(of: scenePhase) {
            if scenePhase == .active { recorder.refreshSaved() }
        }
        .onChange(of: recorder.saved) {                                       // a recording just saved: offer to send it
            if let id = recorder.justSaved, let recording = recorder.saved.first(where: { $0.id == id }) { openSend(recording) }
        }
        .sheet(item: $tips, onDismiss: {
            if startAfterTips { startAfterTips = false; record() }      // after the sheet is gone: the camera prompt can show
        }) { opening in
            TipsSheet(cancellable: opening == .beforeRecording) { tipsSeen = true; startAfterTips = true }
        }
        .sheet(item: $sending) { recording in SendSheet(recording: recording, recorder: recorder, finder: finder) }
        .alert("Camera access is off", isPresented: $cameraDenied) {
            Button("Open Settings") { openSettings() }
            Button("Cancel", role: .cancel) {}
        } message: { Text("Memorooms needs the camera to record rooms. Turn on Camera for Memorooms in Settings.") }
        .alert("Could not start the camera", isPresented: startErrorShown) {
            Button("OK") {}
        } message: { Text(recorder.startError ?? "") }
        .alert("Could not save the recording", isPresented: saveErrorShown) {
            Button("OK") {}
        } message: { Text(recorder.saveError ?? "") }
    }

    /// Recording after checking camera permission (first time: system prompt; denied: message pointing to Settings).
    private func record() {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: recorder.start()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { granted in
                DispatchQueue.main.async {
                    if granted { recorder.start() } else { cameraDenied = true }
                }
            }
        default: cameraDenied = true                                           // denied or restricted (Screen Time)
        }
    }

    // MARK: main screen

    private var mainScreen: some View {
        NavigationStack {
            List {
                Section { header }
                Section { recordCard }
                if !recorder.saved.isEmpty {                           // only recordings still to send; sent ones are on the Mac
                    Section {
                        ForEach(recorder.saved) { recordingRow($0) }
                    } header: {
                        Text("Ready to send")
                    }
                }
            }
            .listSectionSpacing(.compact)
            .contentMargins(.top, 0, for: .scrollContent)
            .toolbar(.hidden, for: .navigationBar)
            .confirmationDialog("Delete this recording?", isPresented: deleteConfirmationShown, titleVisibility: .visible,
                                presenting: recordingToDelete) { recording in
                Button("Delete Recording", role: .destructive) { recorder.delete(recording) }
                Button("Keep", role: .cancel) {}
            } message: { _ in
                Text("It hasn't been sent to your Mac yet and will be removed from this iPhone.")
            }
        }
    }

    /// App name and the (i) button that opens the recording tips.
    private var header: some View {
        HStack(alignment: .center) {
            Text("Memorooms").font(.largeTitle.bold())
            Spacer()
            Button { tips = .info } label: { Image(systemName: "info.circle").font(.title2) }
                .buttonStyle(.borderless).accessibilityLabel("How to record")
        }
        .listRowBackground(Color.clear)
        .listRowInsets(EdgeInsets(top: 8, leading: 4, bottom: 0, trailing: 4))
    }

    /// The primary action: what to do and the record button; the tips show before the first recording.
    private var recordCard: some View {
        VStack(spacing: 12) {
            Image(systemName: "video.fill")
                .font(.title2).foregroundStyle(.white)
                .frame(width: 56, height: 56).background(Color.accentColor, in: Circle())
            VStack(spacing: 4) {
                Text("Record a room").font(.title3.bold())
                Text("Walk slowly along the walls. Two to five minutes is enough. Then send it to Memorooms on your Mac, which turns it into 3D.")
                    .font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            Button { if tipsSeen { record() } else { tips = .beforeRecording } } label: {   // first time: the tips, “Continue” there starts recording
                HStack(spacing: 8) { Image(systemName: "record.circle"); Text("Start recording") }.font(.headline).frame(maxWidth: .infinity).padding(.vertical, 4)
            }
            .buttonStyle(.borderedProminent).controlSize(.large)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 12)
    }

    /// The whole row opens the send sheet.
    private func recordingRow(_ recording: SavedRecording) -> some View {
        Button { openSend(recording) } label: { recordingLabel(recording) }
            .foregroundStyle(.primary)
            .swipeActions {
                Button { recordingToDelete = recording } label: { Label("Delete", systemImage: "trash") }.tint(.red)
            }
            .contextMenu {
                Button { openSend(recording) } label: { Label("Send", systemImage: "paperplane") }
                Button(role: .destructive) { recordingToDelete = recording } label: { Label("Delete", systemImage: "trash") }
            }
    }

    private func recordingLabel(_ recording: SavedRecording) -> some View {
        HStack(spacing: 12) {
            RecordingThumbnail(folder: recording.folder)
            VStack(alignment: .leading, spacing: 3) {
                Text(recording.date, format: .dateTime.month().day().hour().minute()).font(.body.weight(.medium))
                Text(recording.details).font(.subheadline).foregroundStyle(.secondary)
                if !recording.complete {
                    (Text(Image(systemName: "exclamationmark.triangle.fill")) + Text(" Interrupted – the last seconds may be missing"))
                        .font(.caption).foregroundStyle(.orange)
                }
            }
            Spacer(minLength: 8)
            Image(systemName: "chevron.right").font(.footnote.weight(.semibold)).foregroundStyle(.tertiary)
        }
        .padding(.vertical, 4)
        .contentShape(Rectangle())
    }

    /// Dialog binding: shown while a recording waits for delete confirmation.
    private var deleteConfirmationShown: Binding<Bool> {
        Binding(get: { recordingToDelete != nil }, set: { if !$0 { recordingToDelete = nil } })
    }

    private func openSend(_ recording: SavedRecording) {
        recorder.justSaved = nil
        sending = recording
    }

    // MARK: recording

    private var recordingScreen: some View {
        ZStack {
            VStack {
                HStack(spacing: 8) {
                    if recorder.phase == .recording {
                        Circle().fill(.red).frame(width: 10, height: 10)
                        Text(recorder.clock).monospacedDigit()
                    } else {
                        ProgressView()
                        Text("Setting up the camera")
                    }
                    Text(recorder.badge).foregroundStyle(.secondary)
                }
                .font(.headline).padding(.horizontal, 14).padding(.vertical, 8).background(.ultraThinMaterial, in: Capsule())
                .padding(.top, 8)
                Spacer()
                if !recorder.hint.isEmpty {
                    Text(recorder.hint).font(.title3.weight(.semibold)).multilineTextAlignment(.center)
                        .padding(12).background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                }
                HStack(spacing: 16) {
                    Button("Cancel", action: cancelTapped).buttonStyle(.bordered)
                        .confirmationDialog("Discard this recording?", isPresented: $confirmCancel, titleVisibility: .visible) {
                            Button("Discard Recording", role: .destructive) { recorder.cancel() }
                            Button("Keep Recording", role: .cancel) {}
                        } message: { Text("What you've filmed so far will be deleted.") }
                    Button { recorder.stop() } label: {
                        Label("Finish", systemImage: "stop.fill").font(.title3.bold()).frame(maxWidth: .infinity).padding(.vertical, 8)
                    }
                    .buttonStyle(.borderedProminent).tint(.red).disabled(recorder.phase != .recording || !recorder.canStop)
                }
                .padding(.horizontal, 20).padding(.vertical, 12)
            }
        }
    }

    /// While recording, ask first (the recording would be lost); while the camera is still being set up, cancel right away.
    private func cancelTapped() {
        if recorder.phase == .recording { confirmCancel = true } else { recorder.cancel() }
    }

    private var savingScreen: some View {
        VStack(spacing: 22) {
            ProgressView().controlSize(.large)
            Text("Saving the recording…").font(.title2.bold())
        }
        .padding(28)
    }
}

extension SavedRecording {
    /// “1:23 · 456 MB” (duration only when known).
    var details: String {
        let sizeText = ByteCountFormatter.string(fromByteCount: size, countStyle: .file)
        guard let duration else { return sizeText }
        let seconds = Int(duration.rounded())
        return String(format: "%d:%02d", seconds / 60, seconds % 60) + " · " + sizeText
    }
}

/// Sending a saved recording to a Mac. The Mac search runs only while this sheet is open (the first time, the system asks about
/// the local network). Sending starts only when the user taps a Mac; the last Mac used is listed first. A sent recording is deleted
/// from the iPhone; on failure (or when the sheet is closed) it stays in the list.
struct SendSheet: View {
    let recording: SavedRecording
    @ObservedObject var recorder: RoomRecorder
    @ObservedObject var finder: MacFinder
    @AppStorage("mac") private var lastMac = ""                    // name of the Mac the user last sent to
    /// The user has tapped “Find my Mac” once: from then on the search starts with the sheet (the system local network
    /// prompt has been shown, so starting it no longer surprises anyone).
    @AppStorage("networkAsked") private var networkAsked = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase

    private enum Stage { case choosing, sending, sent, failed }
    @State private var stage = Stage.choosing
    @State private var target: MacFinder.Mac?                      // the Mac being sent to (kept for “Try again”)
    @State private var progress = 0.0                              // 0…1
    @State private var message = ""                                // the Mac's reply after a send, or the error
    @State private var task: Task<Void, Never>?
    @State private var preparing = false                           // building the .memorooms file for “Share…”
    @State private var shareTask: Task<Void, Never>?
    @State private var shareError: String?

    /// Found Macs, the last one used first.
    private var macs: [MacFinder.Mac] {
        finder.macs.filter { $0.name == lastMac } + finder.macs.filter { $0.name != lastMac }
    }

    var body: some View {
        NavigationStack {
            content
                .navigationTitle("Send to your Mac")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    switch stage {
                    case .sent: ToolbarItem(placement: .confirmationAction) { EmptyView() }   // the big “Done” button below
                    case .sending: ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                    default: ToolbarItem(placement: .cancellationAction) { Button("Close") { dismiss() } }
                    }
                }
        }
        .interactiveDismissDisabled(stage == .sending)
        .onAppear { if networkAsked { finder.start() } }
        .onDisappear {
            task?.cancel()                                         // closing while sending: the recording stays on the iPhone
            shareTask?.cancel()                                    // closing while preparing: the file is deleted once ready
            finder.stop()
        }
        .onChange(of: scenePhase) {                                // back from Settings or the permission prompt: look again
            if scenePhase == .active { finder.refresh() }
        }
    }

    @ViewBuilder private var content: some View {
        switch stage {
        case .choosing: chooser
        case .sending: sendingView
        case .sent: sentView
        case .failed: failedView
        }
    }

    // MARK: choosing a Mac

    private var chooser: some View {
        List {
            Section { summary }
            if !networkAsked {
                Section { findIntro }
            } else if finder.denied {
                Section {
                    NetworkDenied(detail: nil)
                        .frame(maxWidth: .infinity).padding(.vertical, 12)
                }
            } else {
                Section {
                    if macs.isEmpty {
                        HStack(spacing: 12) {
                            ProgressView().frame(width: 36)
                            Text("Looking for your Mac…").foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 6)
                    }
                    ForEach(macs) { macRow($0) }
                } header: {
                    Text(macs.isEmpty ? "Your Mac" : "Choose your Mac")
                } footer: {
                    Text(Self.receiveHint)
                }
            }
            shareSection
        }
        .listSectionSpacing(.compact)
        .contentMargins(.top, 8, for: .scrollContent)
        .alert("Could not prepare the file", isPresented: Binding(get: { shareError != nil }, set: { if !$0 { shareError = nil } })) {
            Button("OK") {}
        } message: { Text(shareError ?? "") }
    }

    static let receiveHint = "On your Mac, open Memorooms, click + and choose “From your iPhone”. Wi‑Fi must be on on both devices."

    /// Before the first search: what is needed on the Mac, and a button that starts looking (and so triggers the system
    /// local network prompt only when the user actually wants to send).
    private var findIntro: some View {
        VStack(spacing: 14) {
            HStack(spacing: 10) {
                Image(systemName: "iphone")
                Image(systemName: "arrow.right").font(.title3.weight(.semibold)).foregroundStyle(.secondary)
                Image(systemName: "laptopcomputer")
            }
            .font(.system(size: 34)).foregroundStyle(.tint)
            .padding(.top, 4)
            VStack(spacing: 6) {
                Text("Send straight to your Mac").font(.title3.bold())
                Text("On your Mac, open Memorooms, click + and choose “From your iPhone”.").font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            Button { networkAsked = true; finder.start() } label: {
                HStack(spacing: 8) { Image(systemName: "magnifyingglass"); Text("Find my Mac") }
                    .font(.headline).frame(maxWidth: .infinity).padding(.vertical, 4)
            }
            .buttonStyle(.borderedProminent).controlSize(.large)
            Text("Wi‑Fi must be on on both devices. Your iPhone will ask to find devices on your local network.")
                .font(.footnote).foregroundStyle(.secondary).multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 12)
    }

    // MARK: sharing as a file

    /// “Share…”: the recording as one .memorooms file (AirDrop, Files, …), opened by Memorooms on the Mac. The recording stays on the iPhone.
    private var shareSection: some View {
            Section {
                Button { share(recording) } label: {
                    HStack(spacing: 10) {
                        if preparing { ProgressView() } else { Image(systemName: "square.and.arrow.up") }
                        Text(preparing ? "Preparing…" : "Share…")
                    }
                }
                .disabled(preparing)
            } header: {
                Text("Or share as a file")
            } footer: {
                Text("Send it with AirDrop, then open it in Memorooms on your Mac.")
            }
    }

    /// Builds the package off the main thread, then shows the system share sheet; the package is deleted when that sheet closes.
    private func share(_ recording: SavedRecording) {
        preparing = true
        shareTask = Task {
            RecordingStore.removeAllPackages()                     // leftovers from an earlier share (app quit meanwhile)
            let folder = recording.folder
            let result = await Task.detached(priority: .userInitiated) { Result { try RecordingStore.makePackage(of: folder) } }.value
            preparing = false
            switch result {
            case .success(let package):
                if Task.isCancelled || !presentShareSheet(package) { RecordingStore.removePackage(package) }
            case .failure(let error):
                if !Task.isCancelled { shareError = error.localizedDescription }
            }
        }
    }

    /// UIActivityViewController over the topmost screen (this sheet); false when there is nothing to present it from.
    private func presentShareSheet(_ package: URL) -> Bool {
        let scene = UIApplication.shared.connectedScenes.compactMap { $0 as? UIWindowScene }.first { $0.activationState == .foregroundActive }
        guard var top = scene?.keyWindow?.rootViewController else { return false }
        while let presented = top.presentedViewController, !presented.isBeingDismissed { top = presented }
        let activity = UIActivityViewController(activityItems: [package], applicationActivities: nil)
        activity.completionWithItemsHandler = { _, _, _, _ in RecordingStore.removePackage(package) }
        activity.popoverPresentationController?.sourceView = top.view
        top.present(activity, animated: true)
        return true
    }

    /// What is about to be sent.
    private var summary: some View {
        HStack(spacing: 12) {
            RecordingThumbnail(folder: recording.folder)
            VStack(alignment: .leading, spacing: 3) {
                Text(recording.date, format: .dateTime.month().day().hour().minute()).font(.body.weight(.medium))
                Text(recording.details).font(.subheadline).foregroundStyle(.secondary)
            }
        }
        .padding(.vertical, 4)
    }

    private func macRow(_ mac: MacFinder.Mac) -> some View {
        HStack(spacing: 12) {
            Image(systemName: "laptopcomputer").font(.title3).foregroundStyle(.tint).frame(width: 36)
            VStack(alignment: .leading, spacing: 2) {
                Text(mac.name).font(.body.weight(.medium))
                if mac.name == lastMac { Text("Last used").font(.caption).foregroundStyle(.secondary) }
            }
            Spacer()
            Button("Send") { send(to: mac) }.buttonStyle(.borderedProminent).controlSize(.small)
        }
        .padding(.vertical, 4)
    }

    // MARK: sending

    private func send(to mac: MacFinder.Mac) {
        lastMac = mac.name; target = mac; message = ""; progress = 0
        stage = .sending
        task = Task {
            do {
                message = try await recorder.send(recording.folder, to: mac) { progress = $0 }
                stage = .sent
            } catch {
                if Task.isCancelled { return }
                message = error.localizedDescription; stage = .failed
            }
        }
    }

    /// Same Mac again when it is still there; otherwise back to the list of Macs.
    private func retry() {
        if let target, let mac = finder.macs.first(where: { $0.name == target.name }) { send(to: mac) } else { stage = .choosing }
    }

    private var sendingView: some View {
        VStack(spacing: 18) {
            Spacer()
            Text("Sending to \(target?.name ?? "your Mac")").font(.title2.bold()).multilineTextAlignment(.center)
            Text(recording.date, format: .dateTime.month().day().hour().minute()).foregroundStyle(.secondary)
            ProgressView(value: progress).frame(maxWidth: 280)
            Text("\(Int(progress * 100)) %").monospacedDigit().foregroundStyle(.secondary)
            Spacer()
            Text("Keep this screen open until it's done.").font(.footnote).foregroundStyle(.secondary)
        }
        .padding(28)
    }

    private var sentView: some View {
        VStack(spacing: 18) {
            Spacer()
            Image(systemName: "checkmark.circle.fill").font(.system(size: 64)).foregroundStyle(.green)
            Text("Sent").font(.title2.bold())
            Text(message).foregroundStyle(.secondary).multilineTextAlignment(.center)
            Spacer()
            Button { dismiss() } label: { Text("Done").frame(maxWidth: .infinity).padding(.vertical, 6) }
                .buttonStyle(.borderedProminent).buttonBorderShape(.capsule)
        }
        .padding(28)
    }

    private var failedView: some View {
        VStack(spacing: 18) {
            Spacer()
            Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 56)).foregroundStyle(.orange)
            Text("Could not send").font(.title2.bold())
            Text(message).foregroundStyle(.secondary).multilineTextAlignment(.center)
            Text("Nothing is lost: the recording stays on this iPhone.")
                .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
            Spacer()
            Button { retry() } label: { Text("Try again").frame(maxWidth: .infinity).padding(.vertical, 6) }
                .buttonStyle(.borderedProminent).buttonBorderShape(.capsule)
            Button("Choose another Mac") { stage = .choosing }
        }
        .padding(28)
    }
}

/// This app's settings (camera, local network).
@MainActor func openSettings() {
    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
}

/// No local network permission: the iPhone can't look for the Mac. Once enabled in Settings, the search picks it up on return to the app.
struct NetworkDenied: View {
    static let text = "Memorooms needs access to your local network to find your Mac. Turn on Local Network for Memorooms in Settings."
    let detail: String?
    var body: some View {
        VStack(spacing: 12) {
            Image(systemName: "wifi.exclamationmark").font(.system(size: 40)).foregroundStyle(.orange)
            Text("Local network access is off").font(.title3.bold())
            Text(Self.text + (detail.map { " " + $0 } ?? "")).font(.subheadline).foregroundStyle(.secondary).multilineTextAlignment(.center)
            Button("Open Settings") { openSettings() }.buttonStyle(.borderedProminent)
        }
    }
}

/// How the tips sheet was opened: before the first recording (with “Cancel”) or with the (i) button (without it).
enum TipsOpening: String, Identifiable {
    case beforeRecording, info
    var id: String { rawValue }
}

/// How to record a room, shown before the first recording and from the (i) button: “Continue” starts recording, “Cancel” (only before
/// the first recording) goes back.
struct TipsSheet: View {
    var cancellable = true
    let onStart: () -> Void
    @Environment(\.dismiss) private var dismiss
    typealias Tip = (icon: String, title: String, text: String)
    /// Phones without the 0.5× camera record with 1×: one extra tip.
    static let wideTip: Tip = ("camera.aperture", "Step back a little", "This iPhone has no 0.5× camera, so the 1× camera is used. It sees less at once: keep a bit further from the walls and film more slowly.")
    var tips: [Tip] { [Self.macTip] + (RoomRecorder.ultraWide == nil ? [Self.wideTip] : []) + Self.roomTips }
    /// First on the list: the iPhone only records, the 3D memory is made on a Mac.
    static let macTip: Tip = ("macbook", "You'll need your Mac too", "Memorooms on your Mac turns the recording into a 3D memory. Install it there from the App Store.")
    static let roomTips: [Tip] = [
                ("lightbulb", "Switch on the lights", "Bright rooms come out sharp."),
                ("scope", "Start facing the room", "Point the phone at something about 2 m away when you start: focus is set then and kept for the whole recording."),
                ("figure.walk", "Walk slowly", "Small steps, turn gently. The app tells you when the picture gets blurry."),
                ("arrow.triangle.2.circlepath", "Go all the way around", "Follow the walls about 1 m away and film every corner and doorway."),
                ("arrow.up.and.down", "Look up and down", "Tilt the phone now and then to catch the floor and the ceiling."),
                ("arrow.triangle.swap", "Film spots from several angles", "Pass the same places again from a different side or height: more viewpoints give a sharper 3D room."),
                ("clock", "2–5 minutes per room", "Longer is fine, but the Mac then takes longer to process it.")]
    var body: some View {
        NavigationStack {
            List(tips, id: \.title) { tip in
                Label {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(tip.title).font(.headline)
                        Text(tip.text).foregroundStyle(.secondary)
                    }
                } icon: {
                    Image(systemName: tip.icon).foregroundStyle(.tint)
                }
                .padding(.vertical, 4)
            }
            .navigationTitle("How to record")
            .navigationBarTitleDisplayMode(.inline)
            .safeAreaInset(edge: .bottom) {
                VStack(spacing: 8) {
                    Button { onStart(); dismiss() } label: {
                        Text("Continue").font(.headline).frame(maxWidth: .infinity).padding(.vertical, 4)
                    }
                    .buttonStyle(.borderedProminent)
                    if cancellable {
                        Button { dismiss() } label: { Text("Cancel").frame(maxWidth: .infinity).padding(.vertical, 4) }
                            .buttonStyle(.bordered)
                    }
                }
                .controlSize(.large).padding(.horizontal, 20).padding(.top, 12).padding(.bottom, 8)
                .background(Color(.systemGroupedBackground))   // opaque: the tips scroll under the buttons, not through them
            }
        }
    }
}

/// Preview from the recording camera (RoomRecorder session preview layer).
struct CameraView: UIViewRepresentable {
    let layer: AVCaptureVideoPreviewLayer
    /// A plain view that hosts the preview layer and keeps it sized to its bounds.
    final class Host: UIView {
        var preview: AVCaptureVideoPreviewLayer? {
            didSet {
                oldValue?.removeFromSuperlayer()
                if let preview { layer.addSublayer(preview) }
            }
        }
        override func layoutSubviews() { super.layoutSubviews(); preview?.frame = bounds }
    }
    func makeUIView(context: Context) -> Host {
        let host = Host()
        host.backgroundColor = .black
        host.preview = layer
        return host
    }
    func updateUIView(_ host: Host, context: Context) {}
}

/// First frame of a recording's video, cached as thumb.jpg in the recording folder (not part of what is sent or shared).
struct RecordingThumbnail: View {
    let folder: URL
    @State private var image: UIImage? = nil
    var body: some View {
        ZStack {
            Color(.tertiarySystemFill)
            if let image { Image(uiImage: image).resizable().scaledToFill() } else { Image(systemName: "video").foregroundStyle(.secondary) }
        }
        .frame(width: 48, height: 64)
        .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
        .task(id: folder) { image = await Self.load(folder) }
    }

    static func load(_ folder: URL) async -> UIImage? {
        let cached = folder.appendingPathComponent("thumb.jpg")
        if let image = UIImage(contentsOfFile: cached.path) { return image }
        let generator = AVAssetImageGenerator(asset: AVURLAsset(url: folder.appendingPathComponent("video.mov")))
        generator.appliesPreferredTrackTransform = true
        generator.maximumSize = CGSize(width: 240, height: 240)
        guard let frame = try? await generator.image(at: CMTime(seconds: 0.5, preferredTimescale: 600)).image else { return nil }
        let image = UIImage(cgImage: frame)
        try? image.jpegData(compressionQuality: 0.8)?.write(to: cached)          // best effort: regenerated next time if missing
        return image
    }
}
