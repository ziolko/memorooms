// Cały pipeline (stage3/run.sh) w jednym programie: kroki po kolei, każdy jako osobny proces potomny (ten sam plik wykonywalny z nazwą
// kroku - po kroku cała jego pamięć, także modele CoreML, wraca do systemu), znacznik <D>/.done_<krok> po udanym kroku (ponowne
// uruchomienie pomija skończone), log <D>/run.log.
import Foundation

enum Pipeline {
    static func run(src: String, D: String) throws {
        try FileManager.default.createDirectory(atPath: D, withIntermediateDirectories: true)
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
            ("models", ["models"]),                                             // pobranie modeli (tylko gdy ich brak; bez znacznika - modele wspólne dla miejsc)
            ("frames", ["frames", src, D]), ("masks", ["masks", D]), ("colmap", ["colmap", D]), ("scale", ["scale", D]), ("session", ["session", D]),
            ("depth", ["depth", D]), ("split", ["split", D]), ("depth_cons", ["depth-cons", D]), ("init", ["init", D]), ("train", ["train", D]),   // init: splat/init.ply, train: splat/splat.ply (init.ply usuwany)
        ]
        // proces kroku; jego wyjście przekazywane dalej (okno je czyta) i dopisywane do output.log (bez wierszy postępu "@@P")
        func sub(_ a: [String]) throws {
            let p = Process(); p.executableURL = Bundle.main.executableURL ?? URL(fileURLWithPath: CommandLine.arguments[0]); p.arguments = a
            let pipe = Pipe(); p.standardOutput = pipe; p.standardError = pipe
            let done = DispatchSemaphore(value: 0), rd = pipe.fileHandleForReading
            let t = Thread {
                var carry = Data()
                while true {
                    let d = rd.availableData; if d.isEmpty { break }
                    FileHandle.standardOutput.write(d); carry.append(d)
                    var keep = Data()
                    while let nl = carry.firstIndex(of: 10) {
                        let line = carry[carry.startIndex...nl]; carry.removeSubrange(carry.startIndex...nl)
                        if !line.starts(with: Data("@@P ".utf8)) { keep.append(line) }
                    }
                    if !keep.isEmpty { append(outPath, keep) }
                }
                if !carry.isEmpty { append(outPath, carry) }
                done.signal()
            }
            try p.run(); t.start(); p.waitUntilExit(); done.wait()
            if p.terminationReason == .uncaughtSignal { log("BŁĄD: krok \(a[0]) przerwany (sygnał \(p.terminationStatus))"); throw Fail("krok \(a[0]) przerwany (sygnał \(p.terminationStatus))") }
            if p.terminationStatus != 0 { log("BŁĄD: krok \(a[0]) zakończony z kodem \(p.terminationStatus)"); throw Fail("krok \(a[0]) zakończony z kodem \(p.terminationStatus)") }
        }
        log("== livesplat \(src) -> \(D)")
        // miejsca sprzed 9.11 (splat startowy w session/init, już nieczytany): init od nowa, jeśli trening jeszcze nie skończony
        let fm = FileManager.default
        if fm.fileExists(atPath: "\(D)/.done_init"), !fm.fileExists(atPath: "\(D)/.done_train"), !fm.fileExists(atPath: "\(D)/splat/init.ply") {
            try? fm.removeItem(atPath: "\(D)/.done_init")
        }
        for (name, a) in steps {
            let mark = "\(D)/.done_\(name)"
            if name == "models" ? ModelStore.ready : FileManager.default.fileExists(atPath: mark) { log("pominięty (zrobiony): \(name)"); continue }
            log("START \(name)"); let t0 = Date()
            try sub(a)
            if name != "models" { FileManager.default.createFile(atPath: mark, contents: nil) }
            log(String(format: "OK %@ (%.0f s)", name, Date().timeIntervalSince(t0)))
            let freed = Cleanup.run(D)
            if freed > 0 { log(String(format: "sprzątanie: %.2f GB", Double(freed) / 1e9)) }
        }
        log("KONIEC: \(D)/splat/splat.ply")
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
        ("train", ["video", "session/frames", "session/tex", "session/masks", "session/depth", "session/init"]),
    ]

    /// Usuwa zbędne dane; zwraca liczbę zwolnionych bajtów.
    @discardableResult static func run(_ D: String) -> Int64 {
        if ProcessInfo.processInfo.environment["LIVESPLAT_KEEP"] == "1" { return 0 }
        let fm = FileManager.default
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
