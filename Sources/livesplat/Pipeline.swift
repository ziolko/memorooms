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
            ("frames", ["frames", src, D]), ("masks", ["masks", D]), ("colmap", ["colmap", D]), ("scale", ["scale", D]), ("session", ["session", D]),
            ("depth", ["depth", D]), ("split", ["split", D]), ("depth_cons", ["depth-cons", D]), ("init", ["init", D]), ("train", ["train", D, "10000"]),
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
        for (name, a) in steps {
            let mark = "\(D)/.done_\(name)"
            if FileManager.default.fileExists(atPath: mark) { log("pominięty (zrobiony): \(name)"); continue }
            log("START \(name)"); let t0 = Date()
            try sub(a)
            FileManager.default.createFile(atPath: mark, contents: nil)
            log(String(format: "OK %@ (%.0f s)", name, Date().timeIntervalSince(t0)))
        }
        log("KONIEC: \(D)/splat/splat_10000.ply")
    }
}
