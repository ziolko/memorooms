import AVFoundation
import SwiftUI

@main
struct MemoroomsCaptureApp: App {
    var body: some Scene { WindowGroup { ContentView().preferredColorScheme(.dark) } }
}

/// One flow: Mac with Memorooms -> room recording -> sending -> done.
struct ContentView: View {
    @StateObject private var recorder = RoomRecorder()
    @StateObject private var finder = MacFinder()
    @AppStorage("mac") private var chosen = ""
    @AppStorage("welcomed") private var welcomed = false                     // welcome screen completed (connect or “Not now”)
    @State private var showingTips = false
    @State private var showingMacPicker = false
    @Environment(\.scenePhase) private var scenePhase
    @State private var confirmCancel = false                       // “Cancel” while recording: confirmation (the recording is lost)
    @State private var cameraDenied = false                        // no camera permission: ask to enable it in Settings

    /// Send target: the chosen computer (only that one, even when temporarily not visible); with no choice - the first one found.
    private var mac: MacFinder.Mac? {
        if chosen.isEmpty { return finder.macs.first }
        return finder.macs.first { $0.name == chosen }
    }

    private var isCameraOnScreen: Bool { recorder.phase == .preparing || recorder.phase == .recording }

    /// Alert binding: shown while there is a start error; dismissing it clears the error.
    private var startErrorShown: Binding<Bool> {
        Binding(get: { recorder.startError != nil }, set: { if !$0 { recorder.startError = nil } })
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
            case .idle where !welcomed: WelcomeView(finder: finder, chosen: $chosen, done: $welcomed)
            case .idle: startScreen
            case .preparing, .recording: recordingScreen
            case .waitingForMac, .sending, .sent, .failed: sendScreen
            }
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            recorder.finder = finder
            if MacFinder.asked { finder.start() }                                  // local network permission: only after “Connect” or when sending
        }
        .onChange(of: chosen) { recorder.preferredMac = chosen }
        .onChange(of: scenePhase) { if scenePhase == .active { finder.refresh() } }   // after returning from the background: refresh the Mac state
        .sheet(isPresented: $showingTips) { TipsSheet() }
        .sheet(isPresented: $showingMacPicker) { MacPicker(finder: finder, chosen: $chosen) }
        .alert("Camera access is off", isPresented: $cameraDenied) {
            Button("Open Settings") { openSettings() }
            Button("Cancel", role: .cancel) {}
        } message: { Text("Memorooms needs the camera to record rooms. Turn on Camera for Memorooms in Settings.") }
        .alert("Could not start the camera", isPresented: startErrorShown) {
            Button("OK") {}
        } message: { Text(recorder.startError ?? "") }
    }

    /// Recording after checking camera permission (first time: system prompt; denied: message pointing to Settings).
    private func record() {
        recorder.preferredMac = chosen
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

    // MARK: start

    private var startScreen: some View {
        VStack(spacing: 28) {
            Spacer()
            AppLogo()
            VStack(spacing: 10) {
                Text("Memorooms").font(.largeTitle.bold())
                Text("Record a room and send it to Memorooms on your Mac.").foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            macRow
            VStack(spacing: 8) {                                              // no 0.5× = warning; LiDAR only when present
                if let warning = RoomRecorder.cameraWarning {
                    Label(warning, systemImage: "exclamationmark.triangle.fill").font(.callout).foregroundStyle(.yellow)
                        .padding(12).background(Color.yellow.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
                }
                if RoomRecorder.lidarWithUltraWide {                          // no LiDAR: no mention
                    Label("LiDAR depth is recorded too.", systemImage: "dot.radiowaves.forward").font(.caption).foregroundStyle(.secondary)
                }
            }
            Button { record() } label: {
                Label("Record a room", systemImage: "record.circle").font(.title3.bold()).frame(maxWidth: .infinity).padding(.vertical, 10)
            }
            .buttonStyle(.borderedProminent).buttonBorderShape(.capsule)
            Button("How to record") { showingTips = true }
            Spacer()
        }
        .padding(28)
    }

    /// Target computer; tapping opens the list of nearby computers (change before recording).
    @ViewBuilder private var macRow: some View {
        Button(action: macRowTapped) {
            VStack(spacing: 6) {
                HStack(spacing: 8) {
                    if finder.denied {
                        Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow)
                        Text("Can't look for your Mac")
                    } else if !finder.searching {
                        Image(systemName: "laptopcomputer")
                        Text("Connect to your Mac")
                    } else if let mac {
                        Image(systemName: "laptopcomputer")
                        Text("Sends to \(mac.name)")
                    } else if !chosen.isEmpty {
                        ProgressView()
                        Text("Waiting for \(chosen)…")
                    } else {
                        ProgressView()
                        Text("Looking for your Mac…")
                    }
                    Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                }
                if finder.denied {
                    Text(NetworkDenied.text + " You can also record now and send later.")
                        .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
                } else if mac == nil {
                    Text("On the Mac, open Memorooms and click “Receive from iPhone”. You can also record now and send later.")
                        .font(.caption).foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
            }
            .font(.callout).padding(.horizontal, 14).padding(.vertical, 10)
            .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
        }
        .buttonStyle(.plain)
    }

    private func macRowTapped() {
        if finder.denied {
            openSettings()
        } else {
            finder.start()
            showingMacPicker = true
        }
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

    // MARK: sending

    private var sendScreen: some View {
        VStack(spacing: 22) {
            Spacer()
            switch recorder.phase {
            case .waitingForMac where finder.denied:
                NetworkDenied(detail: "The recording is kept on this iPhone and is sent as soon as access is on.")
                Button("Discard recording", role: .destructive) { recorder.discard() }
            case .waitingForMac:
                ProgressView().controlSize(.large)
                Text("Waiting for your Mac").font(.title2.bold())
                Text("On the Mac, open Memorooms and click “Receive from iPhone”. The recording is kept on this iPhone until it is sent.")
                    .foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Discard recording", role: .destructive) { recorder.discard() }
            case .sending:
                Text("Sending to \(recorder.macName)").font(.title2.bold())
                ProgressView(value: recorder.progress).frame(maxWidth: 280)
                Text("\(Int(recorder.progress * 100)) %").monospacedDigit().foregroundStyle(.secondary)
            case .sent:
                Image(systemName: "checkmark.circle.fill").font(.system(size: 64)).foregroundStyle(.green)
                Text("Sent").font(.title2.bold())
                Text(recorder.message).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Record another room") { recorder.phase = .idle }.buttonStyle(.borderedProminent)
            default:
                Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 56)).foregroundStyle(.yellow)
                Text("Could not send").font(.title2.bold())
                Text(recorder.message).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Try again") { Task { await recorder.send() } }.buttonStyle(.borderedProminent)
                Button("Discard recording", role: .destructive) { recorder.discard() }
            }
            Spacer()
        }
        .padding(28)
    }
}

/// First launch: what is needed and connecting to the Mac. The system's local network access prompt appears only after
/// “Connect to my Mac” (searching for the Mac); “Not now” - straight to recording (prompt on the first send).
struct WelcomeView: View {
    @ObservedObject var finder: MacFinder
    @Binding var chosen: String
    @Binding var done: Bool
    var body: some View {
        VStack(spacing: 26) {
            Spacer()
            AppLogo()
            VStack(spacing: 10) {
                Text("Welcome to Memorooms").font(.largeTitle.bold()).multilineTextAlignment(.center)
                Text("Record the rooms you love with this iPhone. Your Mac turns them into memories you can walk through again.")
                    .foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            if !finder.searching {
                VStack(alignment: .leading, spacing: 14) {
                    step(1, "Open Memorooms on your Mac.")
                    step(2, "Click “Receive from iPhone” there.")
                    step(3, "Connect below. Your iPhone will ask to find devices nearby – allow it.")
                }
                .padding(16).frame(maxWidth: .infinity, alignment: .leading)
                .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
                Button { finder.start() } label: {
                    Label("Connect to my Mac", systemImage: "laptopcomputer").font(.title3.bold()).frame(maxWidth: .infinity).padding(.vertical, 10)
                }
                .buttonStyle(.borderedProminent).buttonBorderShape(.capsule)
            } else if finder.denied {
                NetworkDenied(detail: nil).padding(16).frame(maxWidth: .infinity)
                    .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
            } else if finder.macs.isEmpty {
                VStack(spacing: 10) {
                    ProgressView()
                    Text("Looking for your Mac…").font(.headline)
                    Text("Make sure Memorooms is open on the Mac and “Receive from iPhone” is clicked. Wi‑Fi and Bluetooth must be on.")
                        .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                .padding(16).frame(maxWidth: .infinity)
                .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
            } else {
                VStack(spacing: 0) {
                    ForEach(finder.macs) { mac in
                        Button { chosen = mac.name; done = true } label: {
                            HStack {
                                Image(systemName: "laptopcomputer").foregroundStyle(.tint)
                                Text(mac.name).foregroundStyle(.primary)
                                Spacer()
                                Text("Connect").bold()
                            }
                            .padding(.horizontal, 16).padding(.vertical, 14)
                        }
                        if mac != finder.macs.last { Divider().padding(.leading, 16) }
                    }
                }
                .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
            }
            Button("Not now – I'll record first") { done = true }.font(.callout)
            Spacer()
        }
        .padding(28)
    }
    private func step(_ number: Int, _ text: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text("\(number)").font(.callout.bold()).frame(width: 26, height: 26).background(Circle().fill(Color.accentColor.opacity(0.25)))
            Text(text)
        }
    }
}

/// The app icon (Assets: Logo = AppIcon) as shown on the welcome and start screens.
struct AppLogo: View {
    var body: some View {
        Image("Logo").resizable().frame(width: 104, height: 104)
            .clipShape(RoundedRectangle(cornerRadius: 23, style: .continuous)).shadow(color: .black.opacity(0.25), radius: 12, y: 6)
    }
}

/// Choosing a nearby computer with Memorooms (the list updates live). The choice is remembered.
struct MacPicker: View {
    @ObservedObject var finder: MacFinder
    @Binding var chosen: String
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            List {
                Section {
                    row("Any Mac nearby", detail: "The first one found", selected: chosen.isEmpty) { chosen = "" }
                    ForEach(finder.macs) { mac in
                        row(mac.name, detail: "Memorooms is waiting", selected: chosen == mac.name) { chosen = mac.name }
                    }
                    // keep showing the remembered Mac even while it is not found
                    if !chosen.isEmpty && !finder.macs.contains(where: { $0.name == chosen }) {
                        row(chosen, detail: "Not visible right now", selected: true) {}
                    }
                } footer: {
                    Text("A computer shows up here when Memorooms is open on it and “Receive from iPhone” is clicked. Wi‑Fi and Bluetooth must be on; the same Wi‑Fi network is not needed.")
                }
                if finder.denied {
                    NetworkDenied(detail: nil).frame(maxWidth: .infinity).padding(.vertical, 8)
                } else if finder.macs.isEmpty {
                    HStack { ProgressView(); Text("Looking…").foregroundStyle(.secondary) }
                }
            }
            .navigationTitle("Send to")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
    private func row(_ title: String, detail: String, selected: Bool, _ onPick: @escaping () -> Void) -> some View {
        Button { onPick(); dismiss() } label: {
            HStack {
                VStack(alignment: .leading, spacing: 2) {
                    Text(title).foregroundStyle(.primary)
                    Text(detail).font(.caption).foregroundStyle(.secondary)
                }
                Spacer()
                if selected { Image(systemName: "checkmark").foregroundStyle(.tint) }
            }
        }
    }
}

/// This app's settings (camera, local network).
@MainActor func openSettings() {
    if let url = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(url) }
}

/// No local network permission: the iPhone can't look for the Mac. Once enabled in Settings, browsing starts by itself (on return to the app).
struct NetworkDenied: View {
    static let text = "Memorooms needs access to your local network to find your Mac. Turn on Local Network for Memorooms in Settings."
    let detail: String?
    var body: some View {
        VStack(spacing: 12) {
            Image(systemName: "wifi.exclamationmark").font(.system(size: 40)).foregroundStyle(.yellow)
            Text("Local network access is off").font(.title3.bold())
            Text(Self.text + (detail.map { " " + $0 } ?? "")).foregroundStyle(.secondary).multilineTextAlignment(.center)
            Button("Open Settings") { openSettings() }.buttonStyle(.borderedProminent)
        }
    }
}

struct TipsSheet: View {
    @Environment(\.dismiss) private var dismiss
    let tips: [(icon: String, title: String, text: String)] = [
                ("lightbulb", "Switch on the lights", "Bright rooms come out sharp."),
                ("scope", "Start facing the room", "Point the phone at something about 2 m away when you start: focus is set then and kept for the whole recording."),
                ("figure.walk", "Walk slowly", "Small steps, turn gently. The app tells you when the picture gets blurry."),
                ("arrow.triangle.2.circlepath", "Go all the way around", "Follow the walls about 1 m away and film every corner and doorway."),
                ("arrow.up.and.down", "Look up and down", "Tilt the phone now and then to catch the floor and the ceiling."),
                ("clock", "1–3 minutes per room", "Longer is fine; there is no need to film the same spot twice.")]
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
            .toolbar { Button("Done") { dismiss() } }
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
