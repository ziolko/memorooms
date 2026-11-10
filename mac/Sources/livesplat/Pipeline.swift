// Cały pipeline (stage3/run.sh) w jednym programie: kroki po kolei, każdy jako osobny proces potomny (ten sam plik wykonywalny z nazwą
// kroku - po kroku cała jego pamięć, także modele CoreML, wraca do systemu), znacznik <D>/.done_<krok> po udanym kroku (ponowne
// uruchomienie pomija skończone), log <D>/run.log (dla ludzi). Stan dla okna: <D>/status.json (RunStatus, Progress.swift).
import Foundation

enum Pipeline {
    /// Jedno przetwarzanie naraz (10.11): blokada flock na pliku obok folderu miejsc - wspólna dla wszystkich kopii aplikacji (deweloperska,
    /// TestFlight: ten sam kontener) i okien; zwalniana przez system, gdy proces przebiegu się kończy (także przerwany).
    static var lockPath: String { Brand.places.deletingLastPathComponent().appendingPathComponent("pipeline.lock").path }
    /// Czy trwa jakieś przetwarzanie (blokada zajęta).
    static func busy() -> Bool {
        try? FileManager.default.createDirectory(at: Brand.places.deletingLastPathComponent(), withIntermediateDirectories: true)
        let fd = open(lockPath, O_CREAT | O_RDWR, 0o644); guard fd >= 0 else { return false }
        defer { close(fd) }
        if flock(fd, LOCK_EX | LOCK_NB) == 0 { flock(fd, LOCK_UN); return false }
        return true
    }

    static func run(src: String, D: String) throws {
        try FileManager.default.createDirectory(atPath: D, withIntermediateDirectories: true)
        let lock = open(lockPath, O_CREAT | O_RDWR, 0o644)                    // trzymana do końca procesu (deskryptor nie zamykany)
        guard lock >= 0, flock(lock, LOCK_EX | LOCK_NB) == 0 else { throw Fail("inne przetwarzanie jest w toku (\(lockPath))") }
        // druga blokada w folderze miejsca: jeden przebieg na folder także między aplikacją (kontener) a wierszem poleceń (inna blokada globalna)
        let placeLock = open("\(D)/.pipeline.lock", O_CREAT | O_RDWR, 0o644)
        guard placeLock >= 0, flock(placeLock, LOCK_EX | LOCK_NB) == 0 else { throw Fail("to miejsce jest już przetwarzane (\(D))") }
        let logPath = "\(D)/run.log", outPath = "\(D)/output.log"              // run.log: znaczniki kroków; output.log: całe wyjście (dla okna: szczegóły)
        func append(_ path: String, _ d: Data) {
            if let h = FileHandle(forWritingAtPath: path) { h.seekToEndOfFile(); h.write(d); try? h.close() } else { FileManager.default.createFile(atPath: path, contents: d) }
        }
        func log(_ s: String) {
            let f = DateFormatter(); f.dateFormat = "HH:mm:ss"; let line = "\(f.string(from: Date())) \(s)\n"; print(line, terminator: "")
            append(logPath, Data(line.utf8)); append(outPath, Data(line.utf8))
        }
        // (nazwa znacznika, argumenty polecenia kroku)
        let steps: [(String, [String])] = [
            ("sample", ["sample", D]),                                          // film przykładu Zip-NeRF (tylko miejsca z "sample" w place.json; Samples.swift)
            ("models", ["models"]),                                             // pobranie modeli (tylko gdy ich brak; bez znacznika - modele wspólne dla miejsc)
            ("frames", ["frames", src, D]), ("masks", ["masks", D]), ("colmap", ["colmap", D]), ("scale", ["scale", D]), ("session", ["session", D]),
            ("depth", ["depth", D]), ("split", ["split", D]), ("depth_cons", ["depth-cons", D]), ("init", ["init", D]), ("train", ["train", D]),   // init: splat/init.ply, train: splat/splat.ply (init.ply usuwany)
        ]
        // stan dla okna: czasy zrobionych kroków z poprzednich przebiegów zostają, reszta od nowa
        var st = RunStatus.load(D) ?? RunStatus()
        st.steps = st.steps.filter { $0.value.state == .done }
        st.pid = getpid(); st.state = .running; st.step = nil; st.progress = 0; st.code = nil; st.signal = nil; st.message = nil
        st.save(D)
        let stepsDir = "\(D)/.steps"                                          // plik każdego kroku: <D>/.steps/<krok>.json (Progress.swift)
        try? FileManager.default.createDirectory(atPath: stepsDir, withIntermediateDirectories: true)
        // zatrzymanie (Pause, zamknięcie aplikacji: SIGTERM): bieżący krok też zatrzymany, wpis w logu, koniec; gotowe kroki zostają
        // (znaczniki), więc ponowne uruchomienie zaczyna przerwany krok od nowa
        var current: (Process, String)? = nil, stopping = false
        let curLock = NSLock()                                                // chroni current, stopping i st (wątek sygnału, wątek postępu)
        func update(_ f: (inout RunStatus) -> Void) { curLock.withLock { f(&st); st.save(D) } }
        signal(SIGTERM, SIG_IGN)
        let term = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .global())
        term.setEventHandler {
            let c = curLock.withLock { stopping = true; return current }
            if let (p, name) = c { if p.isRunning { p.terminate(); p.waitUntilExit() }; log("PRZERWANE: krok \(name) (zatrzymane)") } else { log("PRZERWANE (zatrzymane)") }
            update { s in s.state = .stopped; if let n = c?.1 { s.step = n; s.steps[n] = .init(state: .stopped) } }
            exit(143)
        }
        term.resume()
        // proces kroku (name: krok w status.json); jego wyjście (dla ludzi) przekazywane dalej i dopisywane do output.log; postęp i błąd
        // kroku z jego własnego pliku .steps/<krok>.json do status.json. Jeden proces - jeden plik: każdy krok pisze tylko swój, przebieg
        // tylko status.json; plik z poprzedniej próby tego kroku (proces już nie żyje - blokady) usuwany przed startem
        func sub(_ name: String, _ a: [String]) throws {
            let p = Process(); p.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0]); p.arguments = a
            let stepFile = "\(stepsDir)/\(name).json"
            try? FileManager.default.removeItem(atPath: stepFile)
            var env = ProcessInfo.processInfo.environment; env["LIVESPLAT_STEP_FILE"] = stepFile; p.environment = env
            let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
            let done = DispatchSemaphore(value: 0), rd = pipe.fileHandleForReading
            let t = Thread {
                var carry = Data()
                while true {
                    let d = rd.availableData; if d.isEmpty { break }
                    FileHandle.standardOutput.write(d); carry.append(d)
                    if let nl = carry.lastIndex(of: 10) { append(outPath, Data(carry[carry.startIndex...nl])); carry.removeSubrange(carry.startIndex...nl) }
                }
                if !carry.isEmpty { append(outPath, carry) }
                done.signal()
            }
            try p.run(); curLock.withLock { current = (p, name) }; t.start()
            let polled = DispatchSemaphore(value: 0)
            let poll = Thread {                                                // postęp kroku: .steps/<krok>.json -> status.json (co 0,5 s)
                while p.isRunning {
                    if let f = Progress.read(stepFile)?.progress { update { s in if s.step == name && s.progress != f { s.progress = f } } }   // tylko ten krok
                    Thread.sleep(forTimeInterval: 0.5)
                }
                polled.signal()
            }
            poll.start()
            p.waitUntilExit(); done.wait(); polled.wait()                     // wątek postępu skończony, zanim ruszy następny krok
            curLock.withLock { current = nil }
            if curLock.withLock({ stopping }) { Thread.sleep(forTimeInterval: 60) }   // zatrzymanie: koniec robi obsługa SIGTERM (bez „BŁĄD”)
            if p.terminationReason == .uncaughtSignal || p.terminationStatus != 0 {
                let sig = p.terminationReason == .uncaughtSignal, msg = Progress.read(stepFile)?.error
                update { s in s.state = .failed; s.step = name; s.steps[name] = .init(state: .failed); s.message = msg
                              if sig { s.signal = p.terminationStatus } else { s.code = p.terminationStatus } }
                if sig { log("BŁĄD: krok \(a[0]) przerwany (sygnał \(p.terminationStatus))"); throw Fail("krok \(a[0]) przerwany (sygnał \(p.terminationStatus))") }
                log("BŁĄD: krok \(a[0]) zakończony z kodem \(p.terminationStatus)"); throw Fail("krok \(a[0]) zakończony z kodem \(p.terminationStatus)")
            }
        }
        log("== livesplat \(src) -> \(D)")
        // miejsca sprzed 9.11 (splat startowy w session/init, już nieczytany): init od nowa, jeśli trening jeszcze nie skończony
        let fm = FileManager.default
        if fm.fileExists(atPath: "\(D)/.done_init"), !fm.fileExists(atPath: "\(D)/.done_train"), !fm.fileExists(atPath: "\(D)/splat/init.ply") {
            try? fm.removeItem(atPath: "\(D)/.done_init")
        }
        for (name, a) in steps {
            let mark = "\(D)/.done_\(name)"
            if name == "sample" && Samples.of(D) == nil { continue }            // zwykłe miejsce: bez kroku przykładu
            if name == "models" ? ModelStore.ready : FileManager.default.fileExists(atPath: mark) {
                log("pominięty (zrobiony): \(name)")
                update { s in if s.steps[name]?.state != .done { s.steps[name] = .init(state: .skipped) } }   // zrobione wcześniej: czas zostaje
                continue
            }
            log("START \(name)"); let t0 = Date()
            update { s in s.step = name; s.progress = 0; s.steps[name] = .init(state: .running) }
            try sub(name, a)
            if name != "models" { FileManager.default.createFile(atPath: mark, contents: nil) }
            let secs = Date().timeIntervalSince(t0)
            update { s in s.progress = 1; s.steps[name] = .init(state: .done, seconds: secs) }
            log(String(format: "OK %@ (%.0f s)", name, secs))
            let freed = Cleanup.run(D)
            if freed > 0 { log(String(format: "sprzątanie: %.2f GB", Double(freed) / 1e9)) }
        }
        update { s in s.state = .done; s.step = nil }
        log("KONIEC: \(Library.file(for: D)?.path ?? Result.path(D))")
    }
}

/// Sprzątanie miejsca (9.11): dane pośrednie usuwane, gdy skończone są wszystkie kroki, które je czytają (znacznik <D>/.done_<krok>
/// ostatniego z nich) - przerwany przebieg zawsze ma dane do dokończenia. Po treningu zostają: splat/splat.ply, session/index.json
/// (pozy: start i spacer), video.json, place.json, miniatura, dzienniki, capture/ (nagranie z iPhone'a). LIVESPLAT_KEEP=1: bez sprzątania
/// (powtarzanie pojedynczych kroków przy pracy nad pipeline'em).
enum Cleanup {
    /// (krok, po którym dane są zbędne, ścieżki względem <D>)
    static let rules: [(String, [String])] = [
        ("colmap", ["colmap/database.db", "colmap/database.db-shm", "colmap/database.db-wal", "colmap/sparse", "colmap/images", "colmap/masks", "colmap/log.txt"]),
        ("session", ["colmap/model", "colmap/points_colmap.json", "masks"]),
        ("depth_cons", ["session/depth/da3p", "session/points.json"]),
        ("train", ["video", "session/frames", "session/tex", "session/masks", "session/depth", "session/init", "splat/train.json", "splat/gainmap.f32"]),
    ]

    /// Usuwa zbędne dane; zwraca liczbę zwolnionych bajtów. Także: wynik treningu (i dawne splat.ply, splat_10000.ply) do biblioteki.
    @discardableResult static func run(_ D: String) -> Int64 {
        let fm = FileManager.default
        if fm.fileExists(atPath: "\(D)/.done_train"), Result.find(D) != nil {   // gotowy wynik -> biblioteka ~/Movies/Memorooms (Library.publish)
            do { if let u = try Library.publish(D: D) { print("w bibliotece: \(u.path)") } } catch { print("BŁĄD: przeniesienie do biblioteki: \(error)") }
        }
        if ProcessInfo.processInfo.environment["LIVESPLAT_KEEP"] == "1" { return 0 }
        var freed: Int64 = 0
        for (step, paths) in rules where fm.fileExists(atPath: "\(D)/.done_\(step)") {
            for p in paths where fm.fileExists(atPath: "\(D)/\(p)") {
                let s = size("\(D)/\(p)")
                if (try? fm.removeItem(atPath: "\(D)/\(p)")) != nil { freed += s }
            }
        }
        return freed
    }

    static func size(_ path: String) -> Int64 {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue { return (try? fm.attributesOfItem(atPath: path)[.size] as? Int64) ?? 0 }
        var t: Int64 = 0
        for f in fm.enumerator(atPath: path)?.compactMap({ $0 as? String }) ?? [] {
            if let a = try? fm.attributesOfItem(atPath: "\(path)/\(f)"), a[.type] as? FileAttributeType == .typeRegular { t += (a[.size] as? Int64) ?? 0 }
        }
        return t
    }
}

/// Plik wyniku (9.11): <D>/splat/<nazwa miejsca>.ply - nazwa jak w oknie (title z place.json, inaczej nazwa folderu), "/" i ":" -> "-".
enum Result {
    static func name(_ D: String) -> String {
        let t = ((try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/place.json")))) as? [String: Any])?["title"] as? String
        let n = (t.map { $0.trimmingCharacters(in: .whitespaces) }.flatMap { $0.isEmpty ? nil : $0 } ?? URL(fileURLWithPath: D).lastPathComponent)
            .replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        return n == "init" ? "init place" : n                                  // init.ply = splat startowy
    }
    static func path(_ D: String) -> String { "\(D)/splat/\(name(D)).ply" }
    /// Istniejący wynik: <nazwa>.ply, inaczej jedyny inny .ply w splat/ poza init.ply (dawne nazwy: splat.ply, splat_10000.ply; wynik
    /// zapisany pod nazwą sprzed zmiany nazwy w trakcie przebiegu) - Cleanup.run przemianowuje go na <nazwa>.ply.
    static func find(_ D: String) -> String? {
        if FileManager.default.fileExists(atPath: path(D)) { return path(D) }
        let fs = ((try? FileManager.default.contentsOfDirectory(atPath: "\(D)/splat")) ?? []).filter { $0.hasSuffix(".ply") && $0 != "init.ply" }.sorted()
        return fs.first.map { "\(D)/splat/\($0)" }
    }
}
