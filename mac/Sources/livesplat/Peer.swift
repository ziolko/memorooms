// Odbiór nagrań z iPhone'a (ios/LiveSplatCapture) wprost między urządzeniami: Network.framework z includePeerToPeer (AWDL, to samo
// łącze co AirDrop; przez wspólną sieć Wi-Fi też) i Bonjour „_memorooms._tcp” (ten Mac ogłasza się pod swoją nazwą). Protokół v1 po TCP:
// wiadomość = 4 bajty BE długości nagłówka, nagłówek JSON {v, session, name, size}, size bajtów treści; odpowiedź = 4 bajty BE + JSON
// {ok, photos, state, stage, lines} - ten sam kształt co status serwera Python (viewer/serve.py), więc aplikacja iPhone'a nie rozróżnia
// celu. Nazwy specjalne: "status" (pytanie o stan, size 0) i "done" (koniec sesji). Pliki lądują w Places/<sesja>/capture/, po „done”
// powstaje place.json z filmem (video.mov, back.mov albo pierwszy .mov/.mp4). Bez automatycznego startu przetwarzania: użytkownik
// uruchamia miejsce w oknie (zasada: nic nie startuje samo). W oknie nasłuch włącza i wyłącza kafelek „+”; po uruchomieniu zawsze wyłączony.
import AppKit
import Foundation
import Network

@MainActor final class PeerReceiver: ObservableObject {
    static let service = "_memorooms._tcp"
    /// Trwający odbiór: sesja (przyszłe miejsce), plik i jego postęp (nil: mały plik, bez procentów).
    struct Incoming: Equatable { var session: String; var file: String; var fraction: Double? }
    @Published var on = false                                                 // nasłuch tylko na życzenie: zgoda na sieć lokalną pyta dopiero wtedy
    @Published var ready = false                                              // usługa ogłoszona, iPhone może wysyłać
    @Published var problem: String? = nil                                     // nasłuch nieudany (tekst dla użytkownika)
    @Published var incoming: Incoming? = nil                                  // trwający odbiór albo nil
    @Published var denied = false                                             // brak zgody na sieć lokalną (Ustawienia systemowe)
    static let deniedText = "Your iPhone can't find this Mac because Memorooms doesn't have local network access. Turn on Memorooms in System Settings › Privacy & Security › Local Network."
    /// Ustawienia systemowe › Prywatność i ochrona. Listy „Sieć lokalna” nie da się otworzyć wprost (10.11, macOS 26: kotwice
    /// Privacy_LocalNetwork, LocalNetwork, privacy-localnetwork - sprawdzone, otwierają ogólny panel), więc komunikat mówi, gdzie dalej.
    static func openSettings() {
        if let u = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension") { NSWorkspace.shared.open(u) }
    }
    /// Odmowa zgody na sieć lokalną: błąd DNS-SD kDNSServiceErr_PolicyDenied (-65570).
    nonisolated static func policyDenied(_ e: NWError) -> Bool { if case .dns(let c) = e, c == -65570 { return true }; return false }
    var onSession: ((URL, Bool) -> Void)? = nil                               // po „done”: folder miejsca, czy jest w nim film
    private var listener: NWListener? = nil
    /// Sprawdzenie zgody na sieć lokalną (10.11): na macOS nasłuch przy odmowie bywa „gotowy”, a ogłoszenie Bonjour po cichu nie
    /// działa - wyszukiwanie własnej usługi przy odmowie czeka z kDNSServiceErr_PolicyDenied (i wraca do „ready” po zgodzie).
    private var check: NWBrowser? = nil
    private var activeObserver: NSObjectProtocol? = nil
    private var sessions = [ObjectIdentifier: PeerSession]()                  // żywe połączenia
    private let q = DispatchQueue(label: "peer-receive")

    func stop() {
        listener?.cancel(); listener = nil; check?.cancel(); check = nil
        if let o = activeObserver { NotificationCenter.default.removeObserver(o); activeObserver = nil }
        on = false; ready = false; incoming = nil; problem = nil; denied = false
    }

    /// Wyszukiwanie własnej usługi tylko po to, by poznać stan zgody; od nowa po powrocie do aplikacji (np. z Ustawień systemowych).
    private func checkPermission() {
        check?.cancel()
        let p = NWParameters(); p.includePeerToPeer = true
        let b = NWBrowser(for: .bonjour(type: Self.service, domain: nil), using: p)
        b.stateUpdateHandler = { [weak self, weak b] st in
            Task { @MainActor in
                guard let self, let b, self.check === b else { return }
                print("peer: zgoda na sieć lokalną - wyszukiwanie \(st)")              // okno: do logu; `livesplat receive`: na ekran
                switch st {
                case .waiting(let e), .failed(let e):
                    if Self.policyDenied(e) { self.denied = true; self.problem = Self.deniedText }
                case .ready:
                    if self.denied { self.denied = false; self.problem = nil }
                default: break
                }
            }
        }
        b.browseResultsChangedHandler = { _, _ in }
        b.start(queue: q); check = b
    }

    func start() {
        guard listener == nil else { return }
        on = true; problem = nil
        let name = Host.current().localizedName ?? "Mac"
        let p = NWParameters.tcp; p.includePeerToPeer = true
        guard let l = try? NWListener(using: p) else { problem = "Could not open a connection for your iPhone."; return }
        l.service = NWListener.Service(name: name, type: Self.service)
        l.stateUpdateHandler = { [weak self] st in
            Task { @MainActor in
                switch st {
                case .ready:
                    self?.ready = true; if self?.denied == false { self?.problem = nil }   // odmowa: z wyszukiwania (checkPermission)
                    print("peer: nasłuch \(Self.service) „\(name)”, port \(l.port?.rawValue ?? 0)")   // okno: do logu; `livesplat receive`: na ekran
                case .waiting(let e) where Self.policyDenied(e):                       // odmowa: nasłuch czeka, aż użytkownik zezwoli
                    self?.ready = false; self?.denied = true; self?.problem = Self.deniedText
                case .failed(let e):
                    self?.ready = false; self?.denied = Self.policyDenied(e)
                    self?.problem = Self.policyDenied(e) ? Self.deniedText : "Your iPhone cannot reach this Mac: \(e.localizedDescription)"
                case .cancelled: self?.ready = false
                default: break
                }
            }
        }
        l.newConnectionHandler = { [weak self] c in
            guard let self else { c.cancel(); return }
            let s = PeerSession(c, base: Brand.places, queue: self.q, mac: name)
            s.progress = { [weak self] i in Task { @MainActor in self?.incoming = i } }
            s.finished = { [weak self] dir, video in Task { @MainActor in self?.incoming = nil; self?.onSession?(dir, video) } }
            s.closed = { [weak self, weak s] in            // także samo sprawdzenie zasięgu z iPhone'a (połączenie bez wiadomości)
                Task { @MainActor in
                    guard let self else { return }
                    if let s { self.sessions.removeValue(forKey: ObjectIdentifier(s)) }
                    if self.sessions.isEmpty { self.incoming = nil }        // inny trwający odbiór zostaje na ekranie
                }
            }
            Task { @MainActor in self.sessions[ObjectIdentifier(s)] = s }
            s.run()
        }
        l.start(queue: q); listener = l
        checkPermission()
        activeObserver = NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in if let self, self.on { self.checkPermission() } }
        }
    }
}

/// Jedno połączenie z iPhone'em: kolejne wiadomości (plik po pliku) na kolejce odbioru.
final class PeerSession: @unchecked Sendable {
    struct Header: Decodable { let v: Int; let session: String; let name: String; let size: Int }
    struct Reply: Encodable { let ok: Bool; let photos: Int; let state: String; let stage: String; let lines: [String] }
    static let chunk = 1 << 20
    private let c: NWConnection, base: URL, q: DispatchQueue, mac: String
    private var dir: URL? = nil, session = "", files = 0
    var progress: (PeerReceiver.Incoming?) -> Void = { _ in }
    var finished: (URL, Bool) -> Void = { _, _ in }
    var closed: () -> Void = {}

    init(_ c: NWConnection, base: URL, queue: DispatchQueue, mac: String) { self.c = c; self.base = base; q = queue; self.mac = mac }

    func run() {
        c.stateUpdateHandler = { [weak self] st in
            switch st {
            case .failed(let e): self?.drop("połączenie nieudane: \(e)")
            case .cancelled: self?.closed()
            default: break
            }
        }
        c.start(queue: q); readMessage()
    }

    /// Koniec połączenia z powodem w logu (okno: output; `livesplat receive`: ekran).
    private func drop(_ why: String) { print("peer: \(why)"); c.cancel() }

    private func readMessage() {
        c.receive(minimumIncompleteLength: 4, maximumLength: 4) { [self] d, _, eof, e in
            guard let d, d.count == 4 else { if !eof { drop("brak nagłówka: \(e.map { "\($0)" } ?? "koniec danych")") } else { c.cancel() }; return }
            let n = Int(d[d.startIndex]) << 24 | Int(d[d.startIndex + 1]) << 16 | Int(d[d.startIndex + 2]) << 8 | Int(d[d.startIndex + 3])
            guard n > 0, n < 1 << 16 else { drop("zła długość nagłówka \(n)"); return }
            c.receive(minimumIncompleteLength: n, maximumLength: n) { [self] h, _, _, e in
                guard let h, let hdr = try? JSONDecoder().decode(Header.self, from: h), hdr.v == 1 else { drop("zły nagłówek: \(h.flatMap { String(data: $0, encoding: .utf8) } ?? "brak") \(e.map { "\($0)" } ?? "")"); return }
                handle(hdr)
            }
        }
    }

    private func handle(_ h: Header) {
        if dir == nil {
            let id = URL(fileURLWithPath: h.session).lastPathComponent
            guard !id.isEmpty, !id.hasPrefix(".") else { drop("zła nazwa sesji „\(h.session)”"); return }
            session = id
            let d = base.appendingPathComponent(id).appendingPathComponent("capture")
            try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true); dir = d
        }
        guard let dir else { return }
        let mark = dir.appendingPathComponent(".received")                    // znacznik „done” na dysku: status po ponownym połączeniu też „done”
        switch h.name {
        case "status":
            if let m = try? String(contentsOf: mark, encoding: .utf8) { replyDone(video: m == "video") } else { reply(state: "receiving", stage: "Receiving on \(mac)…") }
            readMessage()
        case "done":
            let video = makePlace(), place = dir.deletingLastPathComponent()
            try? (video ? "video" : "novideo").write(to: mark, atomically: true, encoding: .utf8)
            replyDone(video: video); finished(place, video); readMessage()
        default:
            let name = URL(fileURLWithPath: h.name).lastPathComponent
            guard !name.isEmpty, !name.hasPrefix("."), h.size >= 0 else { drop("zła nazwa pliku „\(h.name)”"); return }
            let f = dir.appendingPathComponent(name)
            FileManager.default.createFile(atPath: f.path, contents: nil)
            guard let fh = try? FileHandle(forWritingTo: f) else { drop("nie mogę zapisać \(f.path)"); return }
            progress(.init(session: session, file: name, fraction: h.size > 4 * Self.chunk ? 0 : nil))
            readPayload(fh, name: name, total: h.size, left: h.size)
        }
    }

    private func readPayload(_ fh: FileHandle, name: String, total: Int, left: Int) {
        if left == 0 { try? fh.close(); files += 1; reply(state: "receiving", stage: "Receiving on \(mac)…"); readMessage(); return }
        c.receive(minimumIncompleteLength: 1, maximumLength: min(left, Self.chunk)) { [self] d, _, _, e in
            guard let d, !d.isEmpty, (try? fh.write(contentsOf: d)) != nil else { try? fh.close(); drop("\(name): urwane po \(total - left) z \(total) B \(e.map { "(\($0))" } ?? "")"); return }
            if total > 4 * Self.chunk { progress(.init(session: session, file: name, fraction: Double(total - left + d.count) / Double(total))) }
            readPayload(fh, name: name, total: total, left: left - d.count)
        }
    }

    /// place.json z filmem sesji (jeśli jest); miejsce pojawia się w oknie, start ręczny.
    private func makePlace() -> Bool {
        guard let dir else { return false }
        let place = dir.deletingLastPathComponent(), names = ((try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []).sorted()
        let mov = ["video.mov", "back.mov"].first { names.contains($0) } ?? names.first { ["mov", "mp4"].contains(($0 as NSString).pathExtension.lowercased()) }
        guard let mov else { return false }
        let pj = place.appendingPathComponent("place.json")
        if !FileManager.default.fileExists(atPath: pj.path) {
            try? JSONEncoder().encode(PlaceInfo(title: session, video: dir.appendingPathComponent(mov).path, created: Date())).write(to: pj)
        }
        return true
    }

    private func replyDone(video: Bool) {
        let n = ((try? FileManager.default.contentsOfDirectory(atPath: dir?.path ?? "")) ?? []).filter { !$0.hasPrefix(".") }.count
        reply(state: "done", stage: video ? "Received by Memorooms on \(mac). Open the memory there to start."
                                           : "Received by Memorooms on \(mac), but there is no video in this session.",
              lines: ["\(n) files", "Saved in \(dir?.deletingLastPathComponent().path ?? "")"])
    }

    private func reply(state: String, stage: String, lines: [String] = []) {
        guard let j = try? JSONEncoder().encode(Reply(ok: true, photos: files, state: state, stage: stage, lines: lines)) else { return }
        var out = Data([UInt8(j.count >> 24 & 255), UInt8(j.count >> 16 & 255), UInt8(j.count >> 8 & 255), UInt8(j.count & 255)]); out.append(j)
        c.send(content: out, completion: .contentProcessed { _ in })
    }
}
