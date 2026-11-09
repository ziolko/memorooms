// Modele CoreML pobierane przy pierwszym użyciu (krok "models" pipeline'u): skompilowane .mlmodelc spakowane ditto (package_models.sh),
// lista plików i sumy SHA-256 w ModelManifest.swift (generowany przez package_models.sh). Pobranie do <modele>/.download, sprawdzenie
// sumy, rozpakowanie, przeniesienie gotowego <nazwa>.mlmodelc na miejsce (częściowy model nigdy nie leży w katalogu modeli).
// Adres: ModelManifest.base albo LIVESPLAT_MODELS_URL=<adres katalogu z plikami .zip>.
import CryptoKit
import Foundation

enum ModelStore {
    static var base: String { ProcessInfo.processInfo.environment["LIVESPLAT_MODELS_URL"] ?? ModelManifest.base }

    /// Model jest, jeśli w katalogu modeli leży .mlmodelc albo (wersja deweloperska) .mlpackage do skompilowania.
    static func present(_ name: String, in dir: String = Paths.models) -> Bool {
        let fm = FileManager.default
        return fm.fileExists(atPath: "\(dir)/\(name).mlmodelc") || fm.fileExists(atPath: "\(dir)/\(name).mlpackage")
    }
    static var missing: [ModelManifest.File] { ModelManifest.files.filter { !present($0.name) } }
    static var ready: Bool { missing.isEmpty }
    static var totalBytes: Int64 { ModelManifest.files.reduce(0) { $0 + $1.bytes } }
    /// Rozmiar dla użytkownika, zaokrąglony do 100 MB: "about 900 MB".
    static var sizeText: String { "about \(max(1, Int((Double(totalBytes) / 1e8).rounded())) * 100) MB" }

    /// Krok "models": pobranie brakujących modeli z postępem (Progress.report, łącznie po bajtach). Części po 100 MB zostają w .download
    /// po sprawdzeniu sumy, więc przerwane pobieranie (Pause, brak sieci) wznawia się od pierwszej brakującej części.
    static func run() throws {
        let todo = missing
        if todo.isEmpty { print("modele są: \(Paths.models)"); return }
        guard !base.isEmpty else { throw Fail("brak adresu modeli (ModelManifest.base albo LIVESPLAT_MODELS_URL)") }
        let fm = FileManager.default, dir = Paths.models, tmp = "\(dir)/.download"
        try fm.createDirectory(atPath: tmp, withIntermediateDirectories: true)
        let parts = todo.flatMap { $0.parts }, total = parts.reduce(0) { $0 + $1.bytes }
        func have(_ p: ModelManifest.Part) -> Bool { ((try? fm.attributesOfItem(atPath: "\(tmp)/\(p.file)")[.size] as? Int64) ?? -1) == p.bytes }
        var done = parts.filter(have).reduce(0) { $0 + $1.bytes }              // części pobrane w poprzednich próbach (suma sprawdzona przed zapisem)
        if done > 0 { print(String(format: "wznowienie: %.0f z %.0f MB już pobrane", Double(done) / 1e6, Double(total) / 1e6)) }
        Progress.report(Double(done) / Double(total))
        for f in todo {
            print(String(format: "pobieranie %@ (%.0f MB, %d części)", f.name, Double(f.bytes) / 1e6, f.parts.count))
            for p in f.parts where !have(p) {
                let url = URL(string: base.hasSuffix("/") ? base + p.file : base + "/" + p.file)!
                let part = URL(fileURLWithPath: "\(tmp)/\(p.file)"), dl = URL(fileURLWithPath: "\(tmp)/\(p.file).tmp"), start = done
                var err: Error? = nil
                for attempt in 1...3 {                                          // chwilowe błędy sieci: do 3 prób na część
                    do {
                        try download(url, to: dl) { got in Progress.report(Double(start + min(got, p.bytes)) / Double(total)) }
                        let sum = try sha256(dl)
                        guard sum == p.sha256 else { throw Fail("zła suma SHA-256 części \(p.file): \(sum), oczekiwana \(p.sha256)") }
                        err = nil; break
                    } catch { err = error; try? fm.removeItem(at: dl); print("próba \(attempt): \(error)") }
                }
                if let err { throw err }
                try? fm.removeItem(at: part); try fm.moveItem(at: dl, to: part)
                done += p.bytes; Progress.report(Double(done) / Double(total))
            }
            // sklejenie części w zip, suma całości, rozpakowanie, gotowy model na miejsce
            let zip = URL(fileURLWithPath: "\(tmp)/\(f.name).mlmodelc.zip")
            fm.createFile(atPath: zip.path, contents: nil)
            let w = try FileHandle(forWritingTo: zip)
            for p in f.parts {
                let r = try FileHandle(forReadingFrom: URL(fileURLWithPath: "\(tmp)/\(p.file)"))
                while let d = try r.read(upToCount: 8 << 20), !d.isEmpty { w.write(d) }
                try r.close()
            }
            try w.close()
            let sum = try sha256(zip)
            guard sum == f.sha256 else { try? fm.removeItem(at: zip); throw Fail("zła suma SHA-256 modelu \(f.name): \(sum), oczekiwana \(f.sha256)") }
            let out = "\(tmp)/\(f.name)"
            try? fm.removeItem(atPath: out)
            let x = Process(); x.executableURL = URL(fileURLWithPath: "/usr/bin/ditto"); x.arguments = ["-x", "-k", zip.path, out]
            try x.run(); x.waitUntilExit()
            guard x.terminationStatus == 0, fm.fileExists(atPath: "\(out)/\(f.name).mlmodelc") else { throw Fail("nie udało się rozpakować modelu \(f.name)") }
            let dst = "\(dir)/\(f.name).mlmodelc"
            try? fm.removeItem(atPath: dst)
            try fm.moveItem(atPath: "\(out)/\(f.name).mlmodelc", toPath: dst)
            try? fm.removeItem(atPath: out); try? fm.removeItem(at: zip)
            for p in f.parts { try? fm.removeItem(atPath: "\(tmp)/\(p.file)") }
            print("gotowe: \(dst)")
        }
        try? fm.removeItem(atPath: tmp)
    }

    /// Pobranie pliku (synchronicznie, w procesie kroku); postęp: liczba pobranych bajtów.
    static func download(_ url: URL, to dst: URL, progress: @escaping (Int64) -> Void) throws {
        let d = Fetch(dst: dst, progress: progress)
        let cfg = URLSessionConfiguration.ephemeral; cfg.timeoutIntervalForRequest = 60; cfg.timeoutIntervalForResource = 6 * 3600
        let s = URLSession(configuration: cfg, delegate: d, delegateQueue: nil)
        s.downloadTask(with: url).resume()
        d.done.wait(); s.finishTasksAndInvalidate()
        if let e = d.error { throw e }
    }

    static func sha256(_ u: URL) throws -> String {
        let h = try FileHandle(forReadingFrom: u); defer { try? h.close() }
        var sha = SHA256()
        while let d = try h.read(upToCount: 8 << 20), !d.isEmpty { sha.update(data: d) }
        return sha.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private final class Fetch: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
        let dst: URL, progress: (Int64) -> Void, done = DispatchSemaphore(value: 0)
        var error: Error? = nil
        var last = Date.distantPast
        init(dst: URL, progress: @escaping (Int64) -> Void) { self.dst = dst; self.progress = progress }
        func urlSession(_ s: URLSession, downloadTask t: URLSessionDownloadTask, didWriteData _: Int64, totalBytesWritten got: Int64, totalBytesExpectedToWrite _: Int64) {
            if Date().timeIntervalSince(last) > 0.5 { last = Date(); progress(got) }   // co pół sekundy, nie przy każdym kawałku
        }
        func urlSession(_ s: URLSession, downloadTask t: URLSessionDownloadTask, didFinishDownloadingTo loc: URL) {
            if let r = t.response as? HTTPURLResponse, r.statusCode != 200 { error = Fail("pobieranie \(t.originalRequest?.url?.absoluteString ?? ""): HTTP \(r.statusCode)"); return }
            do { try? FileManager.default.removeItem(at: dst); try FileManager.default.moveItem(at: loc, to: dst) } catch { self.error = error }   // plik tymczasowy znika po powrocie
        }
        func urlSession(_ s: URLSession, task: URLSessionTask, didCompleteWithError e: Error?) {
            if let e, error == nil { error = Fail("pobieranie \(task.originalRequest?.url?.absoluteString ?? ""): \(e.localizedDescription)") }
            done.signal()
        }
    }
}
