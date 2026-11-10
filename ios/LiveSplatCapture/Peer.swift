import Foundation
import Network

/// Macy z otwartym Memorooms („Receive from iPhone”) w pobliżu: Bonjour „_memorooms._tcp” z includePeerToPeer (AWDL, jak AirDrop) -
/// działa bez wspólnej sieci Wi‑Fi, wystarczy Wi‑Fi i Bluetooth włączone po obu stronach; przez wspólną sieć też.
/// Lista Bonjour potrafi trzymać Maca długo po jego zniknięciu (zamknięta aplikacja, uśpienie, poza zasięgiem - bez pożegnania wpis
/// żyje do końca TTL), więc pokazywane są tylko Macy, które co PROBE_EVERY s przyjmują połączenie w PROBE_TIMEOUT s.
/// 9.11 (stan połączenia bywał błędny): Mac znika dopiero po PROBE_FAILS nieudanych sprawdzeniach z rzędu (AWDL zestawia łącze różnie
/// długo), .waiting nie jest porażką (chwilowy przy zestawianiu; odmowa - przez limit czasu), sprawdzenia nie nakładają się (starszy
/// wynik nie nadpisuje nowszego), wyszukiwanie wznawiane po błędzie i po powrocie aplikacji z tła (refresh).
@MainActor final class MacFinder: ObservableObject {
    struct Mac: Identifiable, Equatable {
        let name: String, endpoint: NWEndpoint
        var id: String { name }
        static func == (a: Mac, b: Mac) -> Bool { a.name == b.name }
    }
    static let PROBE_EVERY = 5.0, PROBE_TIMEOUT = 6.0, PROBE_FAILS = 2
    @Published var macs: [Mac] = []                                           // znalezione i odpowiadające
    private var found: [Mac] = []                                             // z Bonjour (mogą być nieaktualne)
    private var alive = Set<String>()
    private var fails = [String: Int]()                                       // nieudane sprawdzenia z rzędu
    private var browser: NWBrowser? = nil
    private var probing = false, probeAgain = false, loop: Task<Void, Never>? = nil

    /// Szukanie już raz uruchomione (system zapytał o sieć lokalną) - od tego czasu startuje samo przy otwarciu aplikacji.
    static var asked: Bool { UserDefaults.standard.bool(forKey: "peerAsked") }
    @Published private(set) var searching = false
    /// Brak zgody na sieć lokalną (Ustawienia › Memorooms › Sieć lokalna): wyszukiwanie czeka z błędem kDNSServiceErr_PolicyDenied.
    @Published private(set) var denied = false
    nonisolated static func policyDenied(_ e: NWError) -> Bool { if case .dns(let c) = e, c == -65570 { return true }; return false }

    func start() {
        guard browser == nil else { return }
        UserDefaults.standard.set(true, forKey: "peerAsked"); searching = true
        browse()
        loop = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(Self.PROBE_EVERY))
                await self?.probe()
            }
        }
    }

    /// Powrót aplikacji na ekran: wyszukiwanie od nowa (system mógł je zatrzymać w tle) i sprawdzenie od razu.
    func refresh() {
        guard searching else { return }
        browser?.cancel(); browser = nil; browse()
        Task { await probe() }
    }

    private func browse() {
        let p = NWParameters(); p.includePeerToPeer = true
        let b = NWBrowser(for: .bonjour(type: PeerUploader.service, domain: nil), using: p)
        b.browseResultsChangedHandler = { [weak self] results, _ in
            let list = results.compactMap { r -> Mac? in
                if case .service(let name, _, _, _) = r.endpoint { return Mac(name: name, endpoint: r.endpoint) }
                return nil
            }.sorted { $0.name < $1.name }
            Task { @MainActor in guard let self else { return }; self.found = list; self.publish(); await self.probe() }
        }
        b.stateUpdateHandler = { [weak self, weak b] st in                    // wyszukiwanie przerwane przez system: od nowa po chwili
            switch st {                                                        // zgoda na sieć lokalną: odmowa / udzielona
            case .waiting(let e), .failed(let e):
                let d = Self.policyDenied(e)
                Task { @MainActor in if self?.browser === b, self?.denied != d { self?.denied = d } }
            case .ready: Task { @MainActor in if self?.browser === b, self?.denied == true { self?.denied = false } }
            default: break
            }
            guard case .failed = st else { return }
            Task { @MainActor in
                try? await Task.sleep(for: .seconds(1))
                guard let self, self.browser === b else { return }
                self.browser?.cancel(); self.browser = nil; self.browse()
            }
        }
        b.start(queue: .global(qos: .utility)); browser = b
    }

    private func publish() {
        let now = found.filter { alive.contains($0.name) }
        if now != macs { macs = now }
    }

    /// Sprawdzenie wszystkich znalezionych naraz; wynik od razu na liście. Jedno naraz (prośba w trakcie: jeszcze raz po nim).
    /// Odpowiedział - widoczny od razu; nie odpowiedział PROBE_FAILS razy z rzędu - ukryty.
    private func probe() async {
        if probing { probeAgain = true; return }
        probing = true; defer { probing = false }
        repeat {
            probeAgain = false
            let list = found
            let ok = await withTaskGroup(of: (String, Bool).self) { g in
                for m in list { g.addTask { (m.name, await Self.reachable(m.endpoint)) } }
                var r = [String: Bool](); for await (n, v) in g { r[n] = v }; return r
            }
            for (n, v) in ok {
                if v { alive.insert(n); fails[n] = 0 }
                else { fails[n, default: 0] += 1; if fails[n]! >= Self.PROBE_FAILS { alive.remove(n) } }
            }
            let names = Set(found.map(\.name))
            alive.formIntersection(names); fails = fails.filter { names.contains($0.key) }
            publish()
        } while probeAgain
    }

    /// Czy Mac przyjmuje połączenie (samo połączenie TCP, bez wiadomości - Mac zamyka je po cichu).
    nonisolated static func reachable(_ e: NWEndpoint) async -> Bool {
        let p = NWParameters.tcp; p.includePeerToPeer = true
        let c = NWConnection(to: e, using: p)
        let r: Bool = await withCheckedContinuation { k in
            let once = Once()
            func finish(_ v: Bool) { if once.take() { k.resume(returning: v) } }
            c.stateUpdateHandler = { st in
                switch st {
                case .ready: finish(true)
                case .failed, .cancelled: finish(false)
                case .waiting(let e):                                                // odmowa połączenia - od razu; inne (zestawianie łącza) - czekamy
                    if case .posix(let c) = e, c == .ECONNREFUSED { finish(false) }
                default: break
                }
            }
            c.start(queue: .global(qos: .utility))
            DispatchQueue.global().asyncAfter(deadline: .now() + PROBE_TIMEOUT) { finish(false) }
        }
        c.cancel()
        return r
    }

    private final class Once: @unchecked Sendable {
        private let l = NSLock(); private var done = false
        func take() -> Bool { l.lock(); defer { l.unlock() }; if done { return false }; done = true; return true }
    }
}

/// Wysyłka sesji do Memorooms po jednym połączeniu TCP (protokół v1, mac/Sources/livesplat/Peer.swift): wiadomość = 4 bajty BE
/// długości nagłówka, nagłówek JSON {v, session, name, size}, treść; odpowiedź = 4 bajty BE + JSON statusu. Duże pliki kawałkami
/// po 1 MB prosto z dysku.
actor PeerUploader {
    struct Status: Decodable { let state: String; let stage: String; let lines: [String] }
    static let service = "_memorooms._tcp"
    static let chunk = 1 << 20
    private let endpoint: NWEndpoint
    private let session: String
    private var conn: NWConnection? = nil
    private let q = DispatchQueue(label: "peer-send")

    init(endpoint: NWEndpoint, session: String) { self.endpoint = endpoint; self.session = session }

    @discardableResult
    func post(path: String, body: Data) async throws -> Status {
        let c = try await connection()
        try await send(c, header(name: path, size: body.count))
        if !body.isEmpty { try await send(c, body) }
        return try await reply(c)
    }

    func postFile(path: String, file: URL, progress: @Sendable (Double) -> Void) async throws {
        let size = (try? FileManager.default.attributesOfItem(atPath: file.path)[.size] as? Int) ?? 0
        let c = try await connection()
        try await send(c, header(name: path, size: size))
        let fh = try FileHandle(forReadingFrom: file); defer { try? fh.close() }
        var sent = 0
        while sent < size {
            let d = fh.readData(ofLength: min(Self.chunk, size - sent))
            guard !d.isEmpty else { break }
            try await send(c, d); sent += d.count
            progress(Double(sent) / Double(max(size, 1)))
        }
        guard sent == size else { close(); throw Self.error("the recording got shorter while sending") }
        _ = try await reply(c)
    }

    func close() { conn?.cancel(); conn = nil }

    // MARK: połączenie

    private func connection() async throws -> NWConnection {
        if let c = conn, c.state == .ready { return c }
        conn?.cancel()
        let p = NWParameters.tcp; p.includePeerToPeer = true
        let c = NWConnection(to: endpoint, using: p); conn = c
        try await withCheckedThrowingContinuation { (k: CheckedContinuation<Void, Error>) in
            let once = Once()                                                  // kontynuacja wznawiana raz (stany przychodzą dalej)
            c.stateUpdateHandler = { st in
                guard !once.done else { return }
                switch st {
                case .ready: once.done = true; k.resume()
                case .failed(let e): once.done = true; k.resume(throwing: e)
                case .cancelled: once.done = true; k.resume(throwing: Self.error("the connection was closed"))
                default: break
                }
            }
            c.start(queue: q)
        }
        return c
    }

    private final class Once: @unchecked Sendable { var done = false }

    private func send(_ c: NWConnection, _ d: Data) async throws {
        try await withCheckedThrowingContinuation { (k: CheckedContinuation<Void, Error>) in
            c.send(content: d, completion: .contentProcessed { e in if let e { k.resume(throwing: e) } else { k.resume() } })
        }
    }

    private func receive(_ c: NWConnection, _ n: Int) async throws -> Data {
        try await withCheckedThrowingContinuation { (k: CheckedContinuation<Data, Error>) in
            c.receive(minimumIncompleteLength: n, maximumLength: n) { d, _, _, e in
                if let d, d.count == n { k.resume(returning: d) } else { k.resume(throwing: e ?? Self.error("the Mac closed the connection")) }
            }
        }
    }

    private func reply(_ c: NWConnection) async throws -> Status {
        let l = try await receive(c, 4)
        let n = Int(l[l.startIndex]) << 24 | Int(l[l.startIndex + 1]) << 16 | Int(l[l.startIndex + 2]) << 8 | Int(l[l.startIndex + 3])
        guard n > 0, n < 1 << 20 else { throw Self.error("unexpected answer from the Mac") }
        return try JSONDecoder().decode(Status.self, from: try await receive(c, n))
    }

    private func header(name: String, size: Int) -> Data {
        let j = try! JSONSerialization.data(withJSONObject: ["v": 1, "session": session, "name": name, "size": size])
        var d = Data([UInt8(j.count >> 24 & 255), UInt8(j.count >> 16 & 255), UInt8(j.count >> 8 & 255), UInt8(j.count & 255)]); d.append(j)
        return d
    }

    private static func error(_ s: String) -> NSError { NSError(domain: "Memorooms", code: 1, userInfo: [NSLocalizedDescriptionKey: s]) }
}
