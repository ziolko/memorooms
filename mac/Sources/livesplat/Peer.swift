// Receiving recordings from the iPhone (ios/LiveSplatCapture) directly between devices: Network.framework with includePeerToPeer (AWDL, the same
// link as AirDrop; also over a shared Wi-Fi network) and Bonjour “_memorooms._tcp” (this Mac advertises itself under its own name). Protocol v1 over TCP:
// message = 4 BE bytes of header length, JSON header {v, session, name, size}, size bytes of content; reply = 4 BE bytes + JSON
// {ok, photos, state, stage, lines} - the same shape as the Python server status (viewer/serve.py), so the iPhone app doesn't distinguish
// the target. Special names: "status" (state query, size 0) and "done" (end of session). Files land in Places/<session>/capture/; after “done”
// place.json is created with the video (video.mov, back.mov or the first .mov/.mp4). No automatic processing start: the user
// starts the place in the window (rule: nothing starts on its own). In the window, listening is toggled by the “+” tile; always off after launch.
import AppKit
import Foundation
import Network

@MainActor final class PeerReceiver: ObservableObject {
    static let service = "_memorooms._tcp"
    /// Ongoing receive: session (future place), file and its progress (nil: small file, no percentage).
    struct Incoming: Equatable { var session: String; var file: String; var fraction: Double? }
    @Published var on = false                                                 // listening only on request: the local network permission prompt only appears then
    @Published var ready = false                                              // service advertised, the iPhone can send
    @Published var problem: String? = nil                                     // listening failed (user-facing text)
    @Published var incoming: Incoming? = nil                                  // ongoing receive or nil
    @Published var denied = false                                             // no local network permission (System Settings)
    static let deniedText = "Your iPhone can't find this Mac because Memorooms doesn't have local network access. Turn on Memorooms in System Settings › Privacy & Security › Local Network."
    /// System Settings › Privacy & Security. The “Local Network” list can't be opened directly (2026-11-10, macOS 26: anchors
    /// Privacy_LocalNetwork, LocalNetwork, privacy-localnetwork - tested, they open the general pane), so the message says where to go next.
    static func openSettings() {
        if let u = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension") { NSWorkspace.shared.open(u) }
    }
    /// Local network permission denied: DNS-SD error kDNSServiceErr_PolicyDenied (-65570).
    nonisolated static func policyDenied(_ e: NWError) -> Bool { if case .dns(let c) = e, c == -65570 { return true }; return false }
    var onSession: ((URL, Bool) -> Void)? = nil                               // after “done”: place folder, whether it contains a video
    private var listener: NWListener? = nil
    /// Local network permission check (2026-11-10): on macOS, when denied, the listener may still be “ready” while the Bonjour advertisement silently
    /// fails - browsing for our own service when denied waits with kDNSServiceErr_PolicyDenied (and returns to “ready” once allowed).
    private var check: NWBrowser? = nil
    private var activeObserver: NSObjectProtocol? = nil
    private var sessions = [ObjectIdentifier: PeerSession]()                  // live connections
    private let q = DispatchQueue(label: "peer-receive")

    func stop() {
        listener?.cancel(); listener = nil; check?.cancel(); check = nil
        if let o = activeObserver { NotificationCenter.default.removeObserver(o); activeObserver = nil }
        on = false; ready = false; incoming = nil; problem = nil; denied = false
    }

    /// Browsing for our own service only to learn the permission state; restarted on returning to the app (e.g. from System Settings).
    private func checkPermission() {
        check?.cancel()
        let p = NWParameters(); p.includePeerToPeer = true
        let b = NWBrowser(for: .bonjour(type: Self.service, domain: nil), using: p)
        b.stateUpdateHandler = { [weak self, weak b] st in
            Task { @MainActor in
                guard let self, let b, self.check === b else { return }
                print("peer: local network permission - browsing \(st)")              // window: to the log; `livesplat receive`: to the screen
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
                    self?.ready = true; if self?.denied == false { self?.problem = nil }   // denial: from browsing (checkPermission)
                    print("peer: listening \(Self.service) “\(name)”, port \(l.port?.rawValue ?? 0)")   // window: to the log; `livesplat receive`: to the screen
                case .waiting(let e) where Self.policyDenied(e):                       // denial: the listener waits until the user allows it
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
            s.closed = { [weak self, weak s] in            // also a bare reachability check from the iPhone (connection without a message)
                Task { @MainActor in
                    guard let self else { return }
                    if let s { self.sessions.removeValue(forKey: ObjectIdentifier(s)) }
                    if self.sessions.isEmpty { self.incoming = nil }        // another ongoing receive stays on screen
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

/// One connection with the iPhone: successive messages (file by file) on the receive queue.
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
            case .failed(let e): self?.drop("connection failed: \(e)")
            case .cancelled: self?.closed()
            default: break
            }
        }
        c.start(queue: q); readMessage()
    }

    /// Ends the connection with the reason in the log (window: output; `livesplat receive`: screen).
    private func drop(_ why: String) { print("peer: \(why)"); c.cancel() }

    private func readMessage() {
        c.receive(minimumIncompleteLength: 4, maximumLength: 4) { [self] d, _, eof, e in
            guard let d, d.count == 4 else { if !eof { drop("missing header: \(e.map { "\($0)" } ?? "end of data")") } else { c.cancel() }; return }
            let n = Int(d[d.startIndex]) << 24 | Int(d[d.startIndex + 1]) << 16 | Int(d[d.startIndex + 2]) << 8 | Int(d[d.startIndex + 3])
            guard n > 0, n < 1 << 16 else { drop("bad header length \(n)"); return }
            c.receive(minimumIncompleteLength: n, maximumLength: n) { [self] h, _, _, e in
                guard let h, let hdr = try? JSONDecoder().decode(Header.self, from: h), hdr.v == 1 else { drop("bad header: \(h.flatMap { String(data: $0, encoding: .utf8) } ?? "none") \(e.map { "\($0)" } ?? "")"); return }
                handle(hdr)
            }
        }
    }

    private func handle(_ h: Header) {
        if dir == nil {
            let id = URL(fileURLWithPath: h.session).lastPathComponent
            guard !id.isEmpty, !id.hasPrefix(".") else { drop("bad session name “\(h.session)”"); return }
            session = id
            let d = base.appendingPathComponent(id).appendingPathComponent("capture")
            try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true); dir = d
        }
        guard let dir else { return }
        let mark = dir.appendingPathComponent(".received")                    // “done” marker on disk: status after reconnecting is also “done”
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
            guard !name.isEmpty, !name.hasPrefix("."), h.size >= 0 else { drop("bad file name “\(h.name)”"); return }
            let f = dir.appendingPathComponent(name)
            FileManager.default.createFile(atPath: f.path, contents: nil)
            guard let fh = try? FileHandle(forWritingTo: f) else { drop("can't write \(f.path)"); return }
            progress(.init(session: session, file: name, fraction: h.size > 4 * Self.chunk ? 0 : nil))
            readPayload(fh, name: name, total: h.size, left: h.size)
        }
    }

    private func readPayload(_ fh: FileHandle, name: String, total: Int, left: Int) {
        if left == 0 { try? fh.close(); files += 1; reply(state: "receiving", stage: "Receiving on \(mac)…"); readMessage(); return }
        c.receive(minimumIncompleteLength: 1, maximumLength: min(left, Self.chunk)) { [self] d, _, _, e in
            guard let d, !d.isEmpty, (try? fh.write(contentsOf: d)) != nil else { try? fh.close(); drop("\(name): cut off after \(total - left) of \(total) B \(e.map { "(\($0))" } ?? "")"); return }
            if total > 4 * Self.chunk { progress(.init(session: session, file: name, fraction: Double(total - left + d.count) / Double(total))) }
            readPayload(fh, name: name, total: total, left: left - d.count)
        }
    }

    /// place.json with the session's video (if any); the place appears in the window, started manually.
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
