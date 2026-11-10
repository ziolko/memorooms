import AVFoundation
import SwiftUI

@main
struct MemoroomsCaptureApp: App {
    var body: some Scene { WindowGroup { ContentView().preferredColorScheme(.dark) } }
}

/// Jeden przepływ: Mac z Memorooms -> nagranie pokoju -> wysyłka -> gotowe.
struct ContentView: View {
    @StateObject private var rec = RoomRecorder()
    @StateObject private var finder = MacFinder()
    @AppStorage("mac") private var chosen = ""
    @AppStorage("welcomed") private var welcomed = false                     // ekran powitalny przeszedł (połączenie albo „Not now”)
    @State private var tips = false
    @State private var picking = false
    @Environment(\.scenePhase) private var phase
    @State private var confirmCancel = false                       // „Cancel” w trakcie nagrywania: potwierdzenie (nagranie przepada)
    @State private var cameraDenied = false                        // brak zgody na aparat: prośba o włączenie w Ustawieniach

    /// Cel wysyłki: wybrany komputer (tylko on, także gdy go chwilowo nie widać); bez wyboru - pierwszy znaleziony.
    private var mac: MacFinder.Mac? { chosen.isEmpty ? finder.macs.first : finder.macs.first { $0.name == chosen } }

    var body: some View {
        ZStack {
            // podgląd aparatu stale w drzewie, ukryty poza nagrywaniem (10.11, awaria z TestFlight: SwiftUI zdejmował warstwę podglądu
            // przy zmianie ekranu, gdy sesja na swojej kolejce ją podłączała - asercja w AVCaptureVideoPreviewLayer attachToFigCaptureSession)
            CameraView(layer: rec.preview).ignoresSafeArea().opacity(rec.phase == .preparing || rec.phase == .recording ? 1 : 0).allowsHitTesting(false)
            switch rec.phase {
            case .idle where !welcomed: WelcomeView(finder: finder, chosen: $chosen, done: $welcomed)
            case .idle: startScreen
            case .preparing, .recording: recordingScreen
            case .waitingForMac, .sending, .sent, .failed: sendScreen
            }
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            rec.finder = finder
            if MacFinder.asked { finder.start() }                                  // zgoda na sieć lokalną: dopiero po „Connect” albo przy wysyłce
        }
        .onChange(of: chosen) { rec.preferredMac = chosen }
        .onChange(of: phase) { if phase == .active { finder.refresh() } }       // po powrocie z tła: stan Maca od nowa
        .sheet(isPresented: $tips) { TipsSheet() }
        .sheet(isPresented: $picking) { MacPicker(finder: finder, chosen: $chosen) }
        .alert("Camera access is off", isPresented: $cameraDenied) {
            Button("Open Settings") { openSettings() }
            Button("Cancel", role: .cancel) {}
        } message: { Text("Memorooms needs the camera to record rooms. Turn on Camera for Memorooms in Settings.") }
        .alert("Could not start the camera", isPresented: Binding(get: { rec.startError != nil }, set: { if !$0 { rec.startError = nil } })) {
            Button("OK") {}
        } message: { Text(rec.startError ?? "") }
    }

    /// Nagrywanie po sprawdzeniu zgody na aparat (pierwszy raz: systemowe pytanie; odmowa: komunikat z drogą do Ustawień).
    private func record() {
        rec.preferredMac = chosen
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: rec.start()
        case .notDetermined:
            AVCaptureDevice.requestAccess(for: .video) { ok in DispatchQueue.main.async { if ok { rec.start() } else { cameraDenied = true } } }
        default: cameraDenied = true                                           // odmowa albo ograniczenie (Czas przed ekranem)
        }
    }

    // MARK: start

    private var startScreen: some View {
        VStack(spacing: 28) {
            Spacer()
            Image("Logo").resizable().frame(width: 104, height: 104)                 // ikona aplikacji (Assets: Logo = AppIcon)
                .clipShape(RoundedRectangle(cornerRadius: 23, style: .continuous)).shadow(color: .black.opacity(0.25), radius: 12, y: 6)
            VStack(spacing: 10) {
                Text("Memorooms").font(.largeTitle.bold())
                Text("Record a room and send it to Memorooms on your Mac.").foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
            macRow
            VStack(spacing: 8) {                                              // brak 0,5× = ostrzeżenie; LiDAR tylko gdy jest
                if let w = RoomRecorder.cameraWarning {
                    Label(w, systemImage: "exclamationmark.triangle.fill").font(.callout).foregroundStyle(.yellow)
                        .padding(12).background(Color.yellow.opacity(0.12), in: RoundedRectangle(cornerRadius: 12))
                }
                if RoomRecorder.lidarWithUltraWide {                          // brak LiDAR-u: bez wzmianki
                    Label("LiDAR depth is recorded too.", systemImage: "dot.radiowaves.forward").font(.caption).foregroundStyle(.secondary)
                }
            }
            Button { record() } label: {
                Label("Record a room", systemImage: "record.circle").font(.title3.bold()).frame(maxWidth: .infinity).padding(.vertical, 10)
            }
            .buttonStyle(.borderedProminent).buttonBorderShape(.capsule)
            Button("How to record") { tips = true }
            Spacer()
        }
        .padding(28)
    }

    /// Komputer docelowy; stuknięcie otwiera listę komputerów w pobliżu (zmiana przed nagraniem).
    @ViewBuilder private var macRow: some View {
        Button { if finder.denied { openSettings() } else { finder.start(); picking = true } } label: {
            VStack(spacing: 6) {
                HStack(spacing: 8) {
                    if finder.denied { Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.yellow); Text("Can't look for your Mac") }
                    else if !finder.searching { Image(systemName: "laptopcomputer"); Text("Connect to your Mac") }
                    else if let mac { Image(systemName: "laptopcomputer"); Text("Sends to \(mac.name)") }
                    else if !chosen.isEmpty { ProgressView(); Text("Waiting for \(chosen)…") }
                    else { ProgressView(); Text("Looking for your Mac…") }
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

    // MARK: nagrywanie

    private var recordingScreen: some View {
        ZStack {
            VStack {
                HStack(spacing: 8) {
                    if rec.phase == .recording { Circle().fill(.red).frame(width: 10, height: 10); Text(rec.clock).monospacedDigit() }
                    else { ProgressView(); Text("Setting up the camera") }
                    Text(rec.badge).foregroundStyle(.secondary)
                }
                .font(.headline).padding(.horizontal, 14).padding(.vertical, 8).background(.ultraThinMaterial, in: Capsule())
                .padding(.top, 8)
                Spacer()
                if !rec.hint.isEmpty {
                    Text(rec.hint).font(.title3.weight(.semibold)).multilineTextAlignment(.center)
                        .padding(12).background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 12))
                }
                HStack(spacing: 16) {
                    Button("Cancel") { if rec.phase == .recording { confirmCancel = true } else { rec.cancel() } }.buttonStyle(.bordered)
                        .confirmationDialog("Discard this recording?", isPresented: $confirmCancel, titleVisibility: .visible) {
                            Button("Discard Recording", role: .destructive) { rec.cancel() }
                            Button("Keep Recording", role: .cancel) {}
                        } message: { Text("What you've filmed so far will be deleted.") }
                    Button { rec.stop() } label: {
                        Label("Finish", systemImage: "stop.fill").font(.title3.bold()).frame(maxWidth: .infinity).padding(.vertical, 8)
                    }
                    .buttonStyle(.borderedProminent).tint(.red).disabled(rec.phase != .recording || !rec.canStop)
                }
                .padding(.horizontal, 20).padding(.vertical, 12)
            }
        }
    }

    // MARK: wysyłka

    private var sendScreen: some View {
        VStack(spacing: 22) {
            Spacer()
            switch rec.phase {
            case .waitingForMac where finder.denied:
                NetworkDenied(detail: "The recording is kept on this iPhone and is sent as soon as access is on.")
                Button("Discard recording", role: .destructive) { rec.discard() }
            case .waitingForMac:
                ProgressView().controlSize(.large)
                Text("Waiting for your Mac").font(.title2.bold())
                Text("On the Mac, open Memorooms and click “Receive from iPhone”. The recording is kept on this iPhone until it is sent.")
                    .foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Discard recording", role: .destructive) { rec.discard() }
            case .sending:
                Text("Sending to \(rec.macName)").font(.title2.bold())
                ProgressView(value: rec.progress).frame(maxWidth: 280)
                Text("\(Int(rec.progress * 100)) %").monospacedDigit().foregroundStyle(.secondary)
            case .sent:
                Image(systemName: "checkmark.circle.fill").font(.system(size: 64)).foregroundStyle(.green)
                Text("Sent").font(.title2.bold())
                Text(rec.message).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Record another room") { rec.phase = .idle }.buttonStyle(.borderedProminent)
            default:
                Image(systemName: "exclamationmark.triangle.fill").font(.system(size: 56)).foregroundStyle(.yellow)
                Text("Could not send").font(.title2.bold())
                Text(rec.message).foregroundStyle(.secondary).multilineTextAlignment(.center)
                Button("Try again") { Task { await rec.send() } }.buttonStyle(.borderedProminent)
                Button("Discard recording", role: .destructive) { rec.discard() }
            }
            Spacer()
        }
        .padding(28)
    }
}

/// Pierwsze uruchomienie: co jest potrzebne i połączenie z Makiem. Prośba systemu o dostęp do sieci lokalnej pojawia się dopiero po
/// „Connect to my Mac” (szukanie Maca); „Not now” - od razu do nagrywania (prośba przy pierwszej wysyłce).
struct WelcomeView: View {
    @ObservedObject var finder: MacFinder
    @Binding var chosen: String
    @Binding var done: Bool
    var body: some View {
        VStack(spacing: 26) {
            Spacer()
            Image("Logo").resizable().frame(width: 104, height: 104)
                .clipShape(RoundedRectangle(cornerRadius: 23, style: .continuous)).shadow(color: .black.opacity(0.25), radius: 12, y: 6)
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
                    ForEach(finder.macs) { m in
                        Button { chosen = m.name; done = true } label: {
                            HStack {
                                Image(systemName: "laptopcomputer").foregroundStyle(.tint)
                                Text(m.name).foregroundStyle(.primary)
                                Spacer()
                                Text("Connect").bold()
                            }
                            .padding(.horizontal, 16).padding(.vertical, 14)
                        }
                        if m != finder.macs.last { Divider().padding(.leading, 16) }
                    }
                }
                .background(Color.secondary.opacity(0.12), in: RoundedRectangle(cornerRadius: 14))
            }
            Button("Not now – I'll record first") { done = true }.font(.callout)
            Spacer()
        }
        .padding(28)
    }
    private func step(_ n: Int, _ t: String) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text("\(n)").font(.callout.bold()).frame(width: 26, height: 26).background(Circle().fill(Color.accentColor.opacity(0.25)))
            Text(t)
        }
    }
}

/// Wybór komputera z Memorooms w pobliżu (lista odświeża się na bieżąco). Wybór zostaje zapamiętany.
struct MacPicker: View {
    @ObservedObject var finder: MacFinder
    @Binding var chosen: String
    @Environment(\.dismiss) private var dismiss
    var body: some View {
        NavigationStack {
            List {
                Section {
                    row("Any Mac nearby", detail: "The first one found", selected: chosen.isEmpty) { chosen = "" }
                    ForEach(finder.macs) { m in row(m.name, detail: "Memorooms is waiting", selected: chosen == m.name) { chosen = m.name } }
                    if !chosen.isEmpty && !finder.macs.contains(where: { $0.name == chosen }) {
                        row(chosen, detail: "Not visible right now", selected: true) {}
                    }
                } footer: {
                    Text("A computer shows up here when Memorooms is open on it and “Receive from iPhone” is clicked. Wi‑Fi and Bluetooth must be on; the same Wi‑Fi network is not needed.")
                }
                if finder.denied { NetworkDenied(detail: nil).frame(maxWidth: .infinity).padding(.vertical, 8) }
                else if finder.macs.isEmpty { HStack { ProgressView(); Text("Looking…").foregroundStyle(.secondary) } }
            }
            .navigationTitle("Send to")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
    private func row(_ title: String, detail: String, selected: Bool, _ pick: @escaping () -> Void) -> some View {
        Button { pick(); dismiss() } label: {
            HStack {
                VStack(alignment: .leading, spacing: 2) { Text(title).foregroundStyle(.primary); Text(detail).font(.caption).foregroundStyle(.secondary) }
                Spacer()
                if selected { Image(systemName: "checkmark").foregroundStyle(.tint) }
            }
        }
    }
}

/// Ustawienia tej aplikacji (aparat, sieć lokalna).
@MainActor func openSettings() { if let u = URL(string: UIApplication.openSettingsURLString) { UIApplication.shared.open(u) } }

/// Brak zgody na sieć lokalną: iPhone nie może szukać Maca. Po włączeniu w Ustawieniach wyszukiwanie rusza samo (powrót do aplikacji).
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
    let tips = [("lightbulb", "Switch on the lights", "Bright rooms come out sharp."),
                ("scope", "Start facing the room", "Point the phone at something about 2 m away when you start: focus is set then and kept for the whole recording."),
                ("figure.walk", "Walk slowly", "Small steps, turn gently. The app tells you when the picture gets blurry."),
                ("arrow.triangle.2.circlepath", "Go all the way around", "Follow the walls about 1 m away and film every corner and doorway."),
                ("arrow.up.and.down", "Look up and down", "Tilt the phone now and then to catch the floor and the ceiling."),
                ("clock", "1–3 minutes per room", "Longer is fine; there is no need to film the same spot twice.")]
    var body: some View {
        NavigationStack {
            List(tips, id: \.1) { t in
                Label { VStack(alignment: .leading, spacing: 4) { Text(t.1).font(.headline); Text(t.2).foregroundStyle(.secondary) } }
                      icon: { Image(systemName: t.0).foregroundStyle(.tint) }
                    .padding(.vertical, 4)
            }
            .navigationTitle("How to record")
            .toolbar { Button("Done") { dismiss() } }
        }
    }
}

/// Podgląd z kamery nagrania (warstwa podglądu sesji RoomRecorder).
struct CameraView: UIViewRepresentable {
    let layer: AVCaptureVideoPreviewLayer
    final class Host: UIView {
        var preview: AVCaptureVideoPreviewLayer? { didSet { oldValue?.removeFromSuperlayer(); if let preview { layer.addSublayer(preview) } } }
        override func layoutSubviews() { super.layoutSubviews(); preview?.frame = bounds }
    }
    func makeUIView(context: Context) -> Host { let v = Host(); v.backgroundColor = .black; v.preview = layer; return v }
    func updateUIView(_ v: Host, context: Context) {}
}
