import Foundation
import MemoroomsShared
import Network

/// Nearby Macs with Memorooms receiving (“+” › “From your iPhone”): Bonjour “_memorooms._tcp” with includePeerToPeer (AWDL, like AirDrop) -
/// works without a shared Wi‑Fi network, Wi‑Fi on at both ends is enough; also over a shared network.
/// The Bonjour list can keep a Mac long after it disappears (app closed, sleep, out of range - without a goodbye the entry
/// lives until its TTL ends), so only Macs that accept a connection within PROBE_TIMEOUT s every PROBE_EVERY s are shown.
/// To keep the connection state reliable: a Mac disappears only after PROBE_FAILS failed checks in a row (AWDL takes varying
/// time to set up the link), .waiting is not a failure (transient during setup; refusal - via the timeout), checks don't overlap (an older
/// result doesn't overwrite a newer one), browsing restarts after an error and when the app returns from the background (refresh).
/// Searching runs only while the send sheet is open (start / stop); the first start shows the system local network prompt.
@MainActor final class MacFinder: ObservableObject {
    struct Mac: Identifiable, Equatable {
        let name: String, endpoint: NWEndpoint
        var id: String { name }
        static func == (a: Mac, b: Mac) -> Bool { a.name == b.name }
    }
    nonisolated static let PROBE_EVERY = 5.0, PROBE_TIMEOUT = 6.0, PROBE_FAILS = 2
    @Published var macs: [Mac] = []                                           // found and responding
    private var found: [Mac] = []                                             // from Bonjour (may be stale)
    private var alive = Set<String>()
    private var fails = [String: Int]()                                       // failed checks in a row
    private var browser: NWBrowser? = nil
    private var probing = false, probeAgain = false, probeLoop: Task<Void, Never>? = nil

    @Published private(set) var searching = false
    /// No local network permission (Settings › Memorooms › Local Network): browsing waits with error kDNSServiceErr_PolicyDenied.
    @Published private(set) var denied = false
    nonisolated static func policyDenied(_ error: NWError) -> Bool {
        let kDNSServiceErr_PolicyDenied: Int32 = -65570
        if case .dns(let code) = error, code == kDNSServiceErr_PolicyDenied { return true }
        return false
    }

    func start() {
        guard browser == nil else { return }
        searching = true
        browse()
        probeLoop = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(Self.PROBE_EVERY))
                await self?.probe()
            }
        }
    }

    /// Stops searching and forgets what was found (the next start looks again from scratch).
    func stop() {
        guard searching else { return }
        searching = false
        probeLoop?.cancel(); probeLoop = nil
        browser?.cancel(); browser = nil
        found = []; alive = []; fails = [:]; publish()
        denied = false                                                     // checked again on the next start (may have changed in Settings)
    }

    /// App back on screen: restart browsing (the system may have stopped it in the background) and check right away.
    func refresh() {
        guard searching else { return }
        browser?.cancel(); browser = nil; browse()
        Task { await probe() }
    }

    private func browse() {
        let params = NWParameters(); params.includePeerToPeer = true
        let newBrowser = NWBrowser(for: .bonjour(type: PeerUploader.service, domain: nil), using: params)
        newBrowser.browseResultsChangedHandler = { [weak self, weak newBrowser] results, _ in
            let list = results.compactMap { result -> Mac? in
                if case .service(let name, _, _, _) = result.endpoint { return Mac(name: name, endpoint: result.endpoint) }
                return nil
            }.sorted { $0.name < $1.name }
            Task { @MainActor in
                guard let self, self.browser === newBrowser else { return }    // stopped or replaced meanwhile
                self.found = list; self.publish(); await self.probe()
            }
        }
        // `self.browser === newBrowser` below: ignore events from a browser that has already been replaced
        newBrowser.stateUpdateHandler = { [weak self, weak newBrowser] state in
            // track the local network permission: denied / granted
            switch state {
            case .waiting(let error), .failed(let error):
                let isDenied = Self.policyDenied(error)
                Task { @MainActor in if self?.browser === newBrowser, self?.denied != isDenied { self?.denied = isDenied } }
            case .ready:
                Task { @MainActor in if self?.browser === newBrowser, self?.denied == true { self?.denied = false } }
            default: break
            }
            // browsing interrupted by the system: restart after a moment
            guard case .failed = state else { return }
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(1))
                guard let self, self.browser === newBrowser else { return }
                self.browser?.cancel(); self.browser = nil; self.browse()
            }
        }
        newBrowser.start(queue: .global(qos: .utility)); browser = newBrowser
    }

    private func publish() {
        let responding = found.filter { alive.contains($0.name) }
        if responding != macs { macs = responding }
    }

    /// Checks all found Macs at once; results go straight to the list. One at a time (a request during a check: run again after it).
    /// Responded - visible right away; failed to respond PROBE_FAILS times in a row - hidden.
    private func probe() async {
        if probing { probeAgain = true; return }
        probing = true; defer { probing = false }
        repeat {
            probeAgain = false
            let list = found
            let reachableByName = await withTaskGroup(of: (String, Bool).self) { group in
                for mac in list { group.addTask { (mac.name, await Self.reachable(mac.endpoint)) } }
                var results = [String: Bool]()
                for await (name, isReachable) in group { results[name] = isReachable }
                return results
            }
            guard searching else { return }                                // stopped during the check
            for (name, isReachable) in reachableByName {
                if isReachable {
                    alive.insert(name); fails[name] = 0
                } else {
                    let failCount = fails[name, default: 0] + 1
                    fails[name] = failCount
                    if failCount >= Self.PROBE_FAILS { alive.remove(name) }
                }
            }
            let names = Set(found.map(\.name))
            alive.formIntersection(names); fails = fails.filter { names.contains($0.key) }
            publish()
        } while probeAgain
    }

    /// Whether the Mac accepts a connection (just a TCP connection, no message - the Mac closes it silently).
    nonisolated static func reachable(_ endpoint: NWEndpoint) async -> Bool {
        let params = NWParameters.tcp; params.includePeerToPeer = true
        let connection = NWConnection(to: endpoint, using: params)
        let isReachable: Bool = await withCheckedContinuation { continuation in
            let once = Once()
            @Sendable func finish(_ result: Bool) { if once.take() { continuation.resume(returning: result) } }
            connection.stateUpdateHandler = { state in
                switch state {
                case .ready: finish(true)
                case .failed, .cancelled: finish(false)
                case .waiting(let error):                                            // connection refused - immediately; others (link setup) - we wait
                    if case .posix(let code) = error, code == .ECONNREFUSED { finish(false) }
                default: break
                }
            }
            connection.start(queue: .global(qos: .utility))
            DispatchQueue.global().asyncAfter(deadline: .now() + PROBE_TIMEOUT) { finish(false) }
        }
        connection.cancel()
        return isReachable
    }

    /// Thread-safe "first caller wins" flag: take() returns true exactly once.
    private final class Once: @unchecked Sendable {
        private let lock = NSLock(); private var done = false
        func take() -> Bool {
            lock.lock(); defer { lock.unlock() }
            if done { return false }
            done = true
            return true
        }
    }
}

/// Sends a session to Memorooms over a single TCP connection (PeerProtocol v1 in shared/; receiver: mac/Sources/Memorooms/App/Peer.swift):
/// message = 4-byte BE header length, JSON header {v, session, name, size}, body; reply = 4 BE bytes + status JSON. Large files in chunks
/// of 1 MB straight from disk.
actor PeerUploader {
    typealias Status = PeerProtocol.Reply
    static let service = PeerProtocol.service
    static let chunk = 1 << 20
    private let endpoint: NWEndpoint
    private let session: String
    private var conn: NWConnection? = nil
    private let queue = DispatchQueue(label: "peer-send")

    init(endpoint: NWEndpoint, session: String) { self.endpoint = endpoint; self.session = session }

    @discardableResult
    func post(path: String, body: Data) async throws -> Status {
        let connection = try await self.connection()
        try await send(connection, header(name: path, size: body.count))
        if !body.isEmpty { try await send(connection, body) }
        return try await reply(connection)
    }

    func postFile(path: String, file: URL, progress: @Sendable (Double) -> Void) async throws {
        let size = (try? FileManager.default.attributesOfItem(atPath: file.path)[.size] as? Int) ?? 0
        let connection = try await self.connection()
        try await send(connection, header(name: path, size: size))
        let fileHandle = try FileHandle(forReadingFrom: file); defer { try? fileHandle.close() }
        var sent = 0
        while sent < size {
            let chunk = fileHandle.readData(ofLength: min(Self.chunk, size - sent))
            guard !chunk.isEmpty else { break }
            try await send(connection, chunk); sent += chunk.count
            progress(Double(sent) / Double(max(size, 1)))
        }
        guard sent == size else { close(); throw Self.error("the recording got shorter while sending") }
        _ = try await reply(connection)
    }

    func close() { conn?.cancel(); conn = nil }

    /// Stops the transfer for good: closes the connection and refuses to open a new one.
    func cancel() { cancelled = true; close() }
    private var cancelled = false

    // MARK: connection

    /// The open connection, or a new one (waits until it is ready).
    private func connection() async throws -> NWConnection {
        if cancelled { throw CancellationError() }
        if let existing = conn, existing.state == .ready { return existing }
        conn?.cancel()
        let params = NWParameters.tcp; params.includePeerToPeer = true
        let connection = NWConnection(to: endpoint, using: params); conn = connection
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let once = Once()                                                  // continuation resumed once (states keep arriving)
            connection.stateUpdateHandler = { state in
                guard !once.done else { return }
                switch state {
                case .ready: once.done = true; continuation.resume()
                case .failed(let error): once.done = true; continuation.resume(throwing: error)
                case .cancelled: once.done = true; continuation.resume(throwing: Self.error("the connection was closed"))
                default: break
                }
            }
            connection.start(queue: queue)
        }
        return connection
    }

    private final class Once: @unchecked Sendable { var done = false }

    private func send(_ connection: NWConnection, _ data: Data) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            connection.send(content: data, completion: .contentProcessed { error in
                if let error { continuation.resume(throwing: error) } else { continuation.resume() }
            })
        }
    }

    /// Exactly `count` bytes (fails if the connection ends sooner).
    private func receive(_ connection: NWConnection, _ count: Int) async throws -> Data {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Data, Error>) in
            connection.receive(minimumIncompleteLength: count, maximumLength: count) { data, _, _, error in
                if let data, data.count == count {
                    continuation.resume(returning: data)
                } else {
                    continuation.resume(throwing: error ?? Self.error("the Mac closed the connection"))
                }
            }
        }
    }

    private func reply(_ connection: NWConnection) async throws -> Status {
        let length = PeerProtocol.length(try await receive(connection, 4))      // 4-byte big-endian
        guard length > 0, length < PeerProtocol.maxReplyLength else { throw Self.error("unexpected answer from the Mac") }
        return try PeerProtocol.decodeReply(try await receive(connection, length))
    }

    /// 4-byte big-endian length followed by the JSON header.
    private func header(name: String, size: Int) -> Data { PeerProtocol.header(session: session, name: name, size: size) }

    private static func error(_ message: String) -> NSError {
        NSError(domain: "Memorooms", code: 1, userInfo: [NSLocalizedDescriptionKey: message])
    }
}
