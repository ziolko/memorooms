// Przykładowe wspomnienia (10.11): filmy ze zdjęć zbioru Zip-NeRF (Barron i in., Google Research, CC BY 4.0) - nie nagrane przez nas
// (informacja na kafelku, przed pobraniem, w pliku wyniku). Kafelki przykładów zawsze w siatce (do „Delete…”); kliknięcie zakłada miejsce
// z "sample" w place.json, a pierwszy krok przebiegu ("sample") pobiera film do <miejsce>/capture/video.mov częściami po 100 MB
// (jak modele: ModelStore.download, sumy SHA-256, wznawianie od brakującej części). Pliki i sumy: SampleManifest.swift (package_samples.sh),
// miniatury: Resources/Samples/<id>.jpg.
import Foundation

enum Samples {
    struct Item: Identifiable {
        let id: String, title: String, seconds: Double, bytes: Int64, sha256: String, parts: [ModelManifest.Part]
        /// Rozmiar dla użytkownika, zaokrąglony do 10 MB: "about 230 MB".
        var sizeText: String { "about \(max(1, Int((Double(bytes) / 1e7).rounded())) * 10) MB" }
    }
    static let credit = "Zip-NeRF dataset by Barron et al. (Google Research)"
    static let notOurs = "This sample wasn't recorded by Memorooms. It's made from photos in the Zip-NeRF dataset by Barron et al. (Google Research), shared under CC BY 4.0, which we turned into a video."
    static let projectURL = URL(string: "https://jonbarron.info/zipnerf/")!
    static let licenseURL = URL(string: "https://creativecommons.org/licenses/by/4.0/")!
    static var base: String { ProcessInfo.processInfo.environment["LIVESPLAT_SAMPLES_URL"] ?? SampleManifest.base }
    static var all: [Item] { SampleManifest.samples }
    static func item(_ id: String) -> Item? { all.first { $0.id == id } }

    /// Przykład, z którego powstaje miejsce D (place.json "sample"), inaczej nil.
    static func of(_ D: String) -> Item? {
        let j = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/place.json")))) as? [String: Any]
        return (j?["sample"] as? String).flatMap(item)
    }
    /// Miniatura przykładu (w pakiecie aplikacji; z wiersza poleceń - z drzewa źródeł).
    static func thumb(_ id: String) -> URL? {
        if let u = Bundle.main.url(forResource: id, withExtension: "jpg", subdirectory: "Samples") { return u }
        let u = URL(fileURLWithPath: "\(Paths.root)/mac/Resources/Samples/\(id).jpg")
        return FileManager.default.fileExists(atPath: u.path) ? u : nil
    }

    /// Krok "sample": film przykładu do <D>/capture/video.mov (postęp po bajtach). Części w <D>/capture/.download zostają po sprawdzeniu
    /// sumy, więc przerwane pobieranie wznawia się od pierwszej brakującej.
    static func run(D: String) throws {
        guard let s = of(D) else { print("nie przykład: \(D)"); return }
        let fm = FileManager.default, cap = "\(D)/capture", tmp = "\(cap)/.download", out = URL(fileURLWithPath: "\(cap)/video.mov")
        if fm.fileExists(atPath: out.path) { print("film jest: \(out.path)"); return }
        try fm.createDirectory(atPath: tmp, withIntermediateDirectories: true)
        func have(_ p: ModelManifest.Part) -> Bool { ((try? fm.attributesOfItem(atPath: "\(tmp)/\(p.file)")[.size] as? Int64) ?? -1) == p.bytes }
        var done = s.parts.filter(have).reduce(0) { $0 + $1.bytes }
        Progress.report(Double(done) / Double(s.bytes))
        print(String(format: "pobieranie przykładu %@ (%.0f MB, %d części)", s.id, Double(s.bytes) / 1e6, s.parts.count))
        for p in s.parts where !have(p) {
            let url = URL(string: base.hasSuffix("/") ? base + p.file : base + "/" + p.file)!
            let part = URL(fileURLWithPath: "\(tmp)/\(p.file)"), dl = URL(fileURLWithPath: "\(tmp)/\(p.file).tmp"), start = done
            var err: Error? = nil
            for attempt in 1...3 {
                do {
                    try ModelStore.download(url, to: dl) { got in Progress.report(Double(start + min(got, p.bytes)) / Double(s.bytes)) }
                    let sum = try ModelStore.sha256(dl)
                    guard sum == p.sha256 else { throw Fail("zła suma SHA-256 części \(p.file): \(sum), oczekiwana \(p.sha256)") }
                    err = nil; break
                } catch { err = error; try? fm.removeItem(at: dl); print("próba \(attempt): \(error)") }
            }
            if let err { throw err }
            try? fm.removeItem(at: part); try fm.moveItem(at: dl, to: part)
            done += p.bytes; Progress.report(Double(done) / Double(s.bytes))
        }
        let whole = URL(fileURLWithPath: "\(tmp)/video.mov")
        fm.createFile(atPath: whole.path, contents: nil)
        let w = try FileHandle(forWritingTo: whole)
        for p in s.parts {
            let r = try FileHandle(forReadingFrom: URL(fileURLWithPath: "\(tmp)/\(p.file)"))
            while let d = try r.read(upToCount: 8 << 20), !d.isEmpty { w.write(d) }
            try r.close()
        }
        try w.close()
        let sum = try ModelStore.sha256(whole)
        guard sum == s.sha256 else { try? fm.removeItem(at: whole); throw Fail("zła suma SHA-256 filmu \(s.id): \(sum), oczekiwana \(s.sha256)") }
        try fm.moveItem(at: whole, to: out)
        try? fm.removeItem(atPath: tmp)
        print("gotowe: \(out.path)")
    }
}
