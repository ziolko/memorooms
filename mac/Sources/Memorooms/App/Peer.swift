// Receiving recordings from the iPhone (ios/MemoroomsCapture) directly between devices: Network.framework with includePeerToPeer (AWDL, the same
// link as AirDrop; also over a shared Wi-Fi network) and Bonjour “_memorooms._tcp” (this Mac advertises itself under its own name). Protocol v1 over TCP
// (PeerProtocol in shared/: message = 4 BE bytes of header length, JSON header {v, session, name, size}, size bytes of content; reply = 4 BE bytes + JSON
// {ok, photos, state, stage, lines} - a common status shape for all receivers, so the iPhone app doesn't distinguish
// the target). Special names: "status" (state query, size 0) and "done" (end of session). Files land in Library/.incoming/<session>/
// (“<session> 2”, … when that session was received before: <session>.received); after “done” the recording becomes a new memory, not
// made yet (Library.newMemory). Nothing starts on its own: the user starts it in the window. In the window, listening is toggled by
// the “+” tile; always off after launch.
import AppKit
import Foundation
import MemoroomsShared
import Network

@MainActor final class PeerReceiver: ObservableObject {
    static let service = PeerProtocol.service
    /// Ongoing receive: session (future place), file and its progress (nil: small file, no percentage).
    struct Incoming: Equatable { var session: String; var file: String; var fraction: Double? }
    @Published var on = false                                                 // listening only on request: the local network permission prompt only appears then
    @Published var ready = false                                              // service advertised, the iPhone can send
    @Published var problem: String? = nil                                     // listening failed (user-facing text)
    @Published var incoming: Incoming? = nil                                  // ongoing receive or nil
    @Published var denied = false                                             // no local network permission (System Settings)
    static let deniedText = "Your iPhone can't find this Mac because Memorooms doesn't have local network access. Turn on Memorooms in System Settings › Privacy & Security › Local Network."
    /// System Settings › Privacy & Security. The “Local Network” list can't be opened directly (macOS 26: anchors
    /// Privacy_LocalNetwork, LocalNetwork, privacy-localnetwork - tested, they open the general pane), so the message says where to go next.
    static func openSettings() {
        if let u = URL(string: "x-apple.systempreferences:com.apple.settings.PrivacySecurity.extension") { NSWorkspace.shared.open(u) }
    }
    /// Local network permission denied: DNS-SD error kDNSServiceErr_PolicyDenied (-65570).
    nonisolated static func policyDenied(_ e: NWError) -> Bool { if case .dns(let c) = e, c == -65570 { return true }; return false }
    var onSession: ((URL, Bool) -> Void)? = nil                               // after “done”: the new memory's package (no video: the received folder), whether it has a video
    private var listener: NWListener? = nil
    /// Local network permission check: on macOS, when denied, the listener may still be “ready” while the Bonjour advertisement silently
    /// fails - browsing for our own service when denied waits with kDNSServiceErr_PolicyDenied (and returns to “ready” once allowed).
    private var permissionBrowser: NWBrowser? = nil
    private var activeObserver: NSObjectProtocol? = nil
    private var sessions = [ObjectIdentifier: PeerSession]()                  // live connections
    private let queue = DispatchQueue(label: "peer-receive")

    func stop() {
        listener?.cancel(); listener = nil; permissionBrowser?.cancel(); permissionBrowser = nil
        if let o = activeObserver { NotificationCenter.default.removeObserver(o); activeObserver = nil }
        on = false; ready = false; incoming = nil; problem = nil; denied = false
    }

    /// Browsing for our own service only to learn the permission state; restarted on returning to the app (e.g. from System Settings).
    private func checkPermission() {
        permissionBrowser?.cancel()
        let params = NWParameters(); params.includePeerToPeer = true
        let browser = NWBrowser(for: .bonjour(type: Self.service, domain: nil), using: params)
        browser.stateUpdateHandler = { [weak self, weak browser] state in
            Task { @MainActor in
                guard let self, let browser, self.permissionBrowser === browser else { return }   // ignore a browser already replaced
                print("peer: local network permission - browsing \(state)")           // window: to the log; `Memorooms receive`: to the screen
                switch state {
                case .waiting(let e), .failed(let e):
                    if Self.policyDenied(e) { self.denied = true; self.problem = Self.deniedText }
                case .ready:
                    if self.denied { self.denied = false; self.problem = nil }
                default: break
                }
            }
        }
        browser.browseResultsChangedHandler = { _, _ in }
        browser.start(queue: queue); permissionBrowser = browser
    }

    func start() {
        guard listener == nil else { return }
        on = true; problem = nil
        let name = Host.current().localizedName ?? "Mac"
        let params = NWParameters.tcp; params.includePeerToPeer = true
        guard let newListener = try? NWListener(using: params) else { problem = "Could not open a connection for your iPhone."; return }
        newListener.service = NWListener.Service(name: name, type: Self.service)
        newListener.stateUpdateHandler = { [weak self] state in
            Task { @MainActor in
                switch state {
                case .ready:
                    self?.ready = true; if self?.denied == false { self?.problem = nil }   // denial: from browsing (checkPermission)
                    print("peer: listening \(Self.service) “\(name)”, port \(newListener.port?.rawValue ?? 0)")   // window: to the log; `Memorooms receive`: to the screen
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
        newListener.newConnectionHandler = { [weak self] connection in
            guard let self else { connection.cancel(); return }
            let session = PeerSession(connection, base: Library.incomingDir, queue: self.queue, mac: name)
            session.progress = { [weak self] incoming in Task { @MainActor in self?.incoming = incoming } }
            session.finished = { [weak self] dir, video in Task { @MainActor in self?.incoming = nil; self?.onSession?(dir, video) } }
            session.closed = { [weak self, weak session] in   // also a bare reachability check from the iPhone (connection without a message)
                Task { @MainActor in
                    guard let self else { return }
                    if let session { self.sessions.removeValue(forKey: ObjectIdentifier(session)) }
                    if self.sessions.isEmpty { self.incoming = nil }        // another ongoing receive stays on screen
                }
            }
            Task { @MainActor in self.sessions[ObjectIdentifier(session)] = session }
            session.run()
        }
        newListener.start(queue: queue); listener = newListener
        checkPermission()
        activeObserver = NotificationCenter.default.addObserver(forName: NSApplication.didBecomeActiveNotification, object: nil, queue: .main) { [weak self] _ in
            Task { @MainActor in if let self, self.on { self.checkPermission() } }
        }
    }
}

/// One connection with the iPhone: successive messages (file by file) on the receive queue.
final class PeerSession: @unchecked Sendable {
    static let chunk = 1 << 20
    private let connection: NWConnection, base: URL, queue: DispatchQueue, mac: String
    private var dir: URL? = nil, session = "", files = 0                     // dir: the session's folder in Library/.incoming
    var progress: (PeerReceiver.Incoming?) -> Void = { _ in }
    var finished: (URL, Bool) -> Void = { _, _ in }
    var closed: () -> Void = {}

    init(_ connection: NWConnection, base: URL, queue: DispatchQueue, mac: String) { self.connection = connection; self.base = base; self.queue = queue; self.mac = mac }

    func run() {
        connection.stateUpdateHandler = { [weak self] state in
            switch state {
            case .failed(let error): self?.drop("connection failed: \(error)")
            case .cancelled: self?.closed()
            default: break
            }
        }
        connection.start(queue: queue); readMessage()
    }

    /// Ends the connection with the reason in the log (window: output; `Memorooms receive`: screen).
    private func drop(_ why: String) { print("peer: \(why)"); connection.cancel() }

    /// Next message: 4-byte big-endian header length, then the JSON header (then handle() reads the content).
    private func readMessage() {
        connection.receive(minimumIncompleteLength: 4, maximumLength: 4) { [self] lengthBytes, _, eof, error in
            guard let lengthBytes, lengthBytes.count == 4 else {
                if !eof { drop("missing header: \(error.map { "\($0)" } ?? "end of data")") } else { connection.cancel() }
                return
            }
            let headerLength = PeerProtocol.length(lengthBytes)
            guard headerLength > 0, headerLength < PeerProtocol.maxHeaderLength else { drop("bad header length \(headerLength)"); return }
            connection.receive(minimumIncompleteLength: headerLength, maximumLength: headerLength) { [self] headerData, _, _, error in
                guard let headerData, let header = PeerProtocol.decodeHeader(headerData) else {
                    let headerText = headerData.flatMap { String(data: $0, encoding: .utf8) } ?? "none"
                    drop("bad header: \(headerText) \(error.map { "\($0)" } ?? "")")
                    return
                }
                handle(header)
            }
        }
    }

    private func handle(_ header: PeerProtocol.Header) {
        if dir == nil {                                                       // first message: the session's recording folder
            let id = URL(fileURLWithPath: header.session).lastPathComponent
            guard !id.isEmpty, !id.hasPrefix(".") else { drop("bad session name “\(header.session)”"); return }
            // A session received completely (<session>.received next to its folder) is never written into: the session gets the first free
            // name (“id 2”, …). A folder without it is an earlier receive of this session that broke off: continue in it.
            var recordingDir = base.appendingPathComponent(id), number = 2
            while FileManager.default.fileExists(atPath: recordingDir.appendingPathExtension("received").path) {
                recordingDir = base.appendingPathComponent("\(id) \(number)"); number += 1
            }
            session = recordingDir.lastPathComponent
            do { try FileManager.default.createDirectory(at: recordingDir, withIntermediateDirectories: true) } catch {
                drop("can't create \(recordingDir.path): \(error)"); return
            }
            dir = recordingDir
        }
        guard let dir else { return }
        let doneMarker = dir.appendingPathExtension("received")               // “done” marker on disk: status after reconnecting is also “done”
        switch header.name {
        case PeerProtocol.statusName:
            if let marker = try? String(contentsOf: doneMarker, encoding: .utf8) {
                replyDone(video: marker == "video", memory: nil)
            } else {
                reply(state: "receiving", stage: "Receiving on \(mac)…")
            }
            readMessage()
        case PeerProtocol.doneName:
            let video = Library.media(in: dir) != nil
            var memory = dir
            if video {                                                         // the phone keeps the recording and can retry
                for extra in (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? [] where extra.hasPrefix(".") {
                    try? FileManager.default.removeItem(at: dir.appendingPathComponent(extra))
                }
                do { memory = try Library.newMemory(title: session, recordings: [(dir, false)]) } catch { drop("can't make the memory: \(error)"); return }
            }
            do { try (video ? "video" : "novideo").write(to: doneMarker, atomically: true, encoding: .utf8) } catch {
                print("peer: can't write \(doneMarker.path) (a reconnecting phone won't see “done”): \(error)")
            }
            replyDone(video: video, memory: memory); finished(memory, video); readMessage()
        default:
            let name = URL(fileURLWithPath: header.name).lastPathComponent
            guard !name.isEmpty, !name.hasPrefix("."), header.size >= 0 else { drop("bad file name “\(header.name)”"); return }
            let fileURL = dir.appendingPathComponent(name)
            FileManager.default.createFile(atPath: fileURL.path, contents: nil)
            guard let file = try? FileHandle(forWritingTo: fileURL) else { drop("can't write \(fileURL.path)"); return }
            let showsPercent = header.size > 4 * Self.chunk                   // small files: no percentage
            progress(.init(session: session, file: name, fraction: showsPercent ? 0 : nil))
            readPayload(file, name: name, total: header.size, left: header.size)
        }
    }

    private func readPayload(_ file: FileHandle, name: String, total: Int, left: Int) {
        if left == 0 {
            try? file.close(); files += 1
            reply(state: "receiving", stage: "Receiving on \(mac)…"); readMessage()
            return
        }
        connection.receive(minimumIncompleteLength: 1, maximumLength: min(left, Self.chunk)) { [self] chunk, _, _, error in
            guard let chunk, !chunk.isEmpty, (try? file.write(contentsOf: chunk)) != nil else {
                try? file.close()
                drop("\(name): cut off after \(total - left) of \(total) B \(error.map { "(\($0))" } ?? "")")
                return
            }
            if total > 4 * Self.chunk {
                let received = total - left + chunk.count
                progress(.init(session: session, file: name, fraction: Double(received) / Double(total)))
            }
            readPayload(file, name: name, total: total, left: left - chunk.count)
        }
    }

    private func replyDone(video: Bool, memory: URL?) {
        reply(state: "done", stage: video ? "Received by Memorooms on \(mac). Open it there and click Start to create the 3D memory."
                                           : "Received by Memorooms on \(mac), but there is no video in this session.",
              lines: ["\(files) files"] + (memory.map { ["Saved as “\($0.lastPathComponent)”"] } ?? []))
    }

    /// Sends a reply: 4-byte big-endian length + JSON.
    private func reply(state: String, stage: String, lines: [String] = []) {
        guard let out = PeerProtocol.reply(.init(ok: true, photos: files, state: state, stage: stage, lines: lines)) else { return }
        connection.send(content: out, completion: .contentProcessed { _ in })
    }
}
