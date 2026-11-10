// Biblioteka gotowych wspomnień (9.11; od 10.11 w ~/Movies, wcześniej ~/Memorooms): ~/Movies/Memorooms/<nazwa>.ply (nie w Dokumentach: folder chroniony, macOS pyta o zgodę) - jeden plik na wspomnienie, nazwa pliku = nazwa wspomnienia.
// Użytkownik może je kopiować, zmieniać nazwy i dorzucać splaty z innych programów (aplikacja obserwuje katalog). Dane robocze (nagranie,
// przebieg) zostają w ~/Library/Application Support/Memorooms/Places/<folder>; łączy je z plikiem komentarz w nagłówku PLY.
// Metadane podglądu w nagłówku PLY (linie "comment memorooms.<klucz> <wartość>", inne programy je pomijają):
//   id    - folder roboczy (nagranie, miniatura, ustawienia podglądu)
//   start - poza startowa: c2w pierwszej klatki nagrania (12 liczb, wiersze 3×4; świat y w górę, kamera jak OpenCV)
//   fov   - ogniskowa / szerokość obrazu nagrania (kąt widzenia podglądu)
//   eye   - wysokość oczu do chodzenia w jednostkach świata (Walker.calibrate: mediana wysokości kamer nagrania nad podłożem; skala bywa
//           niepewna, więc ciało ma wymiary z nagrania, nie z metrów)
//   created  - data wygenerowania splata (ISO 8601)
//   recorded - data nagrania (ISO 8601; na kafelku): data utworzenia zapisana w filmie, nagranie z aplikacji iPhone'a - nazwa sesji
//              ios-RRRRMMDD-GGMM (start nagrania), katalog zdjęć - EXIF pierwszego zdjęcia, inaczej chwila założenia wspomnienia
// Splat bez tych metadanych (z innego programu): nieobsługiwany (AppModel.open).
import AVFoundation
import Foundation
import ImageIO

enum Library {
    /// ~/Movies/Memorooms (LIVESPLAT_LIBRARY=<katalog>: inny, np. do prób). 10.11: z ~/Memorooms, bo aplikacja w piaskownicy
    /// (Mac App Store) ma dostęp do ~/Movies przez uprawnienie, bez pytania użytkownika.
    static var dir: URL {
        let d = ProcessInfo.processInfo.environment["LIVESPLAT_LIBRARY"].map { URL(fileURLWithPath: $0) }
            ?? Paths.home.appendingPathComponent("Movies/Memorooms")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    struct Meta {
        var id: String? = nil; var start: [Double]? = nil; var fov: Double? = nil; var eye: Double? = nil; var created: Date? = nil; var recorded: Date? = nil
        var credit: String? = nil                                             // przykład Zip-NeRF: skąd film (nie nasze nagranie)
        var ours: Bool { id != nil }
    }

    /// Metadane z nagłówka PLY (czyta tylko nagłówek).
    static func meta(_ path: String) -> Meta {
        var m = Meta()
        guard let h = FileHandle(forReadingAtPath: path) else { return m }
        defer { try? h.close() }
        var data = Data()
        while data.count < 16 << 20, let c = try? h.read(upToCount: 64 << 10), !c.isEmpty {
            data.append(c)
            if data.range(of: Data("end_header\n".utf8)) != nil { break }
        }
        guard let e = data.range(of: Data("end_header\n".utf8)) else { return m }
        for l in String(decoding: data[..<e.lowerBound], as: UTF8.self).split(separator: "\n") where l.hasPrefix("comment memorooms.") {
            let w = l.dropFirst("comment memorooms.".count).split(separator: " ", maxSplits: 1)
            guard w.count == 2 else { continue }
            let v = String(w[1]), nums = v.split(separator: " ").compactMap { Double($0) }
            switch w[0] {
            case "id": m.id = v
            case "start" where nums.count == 12: m.start = nums
            case "fov" where nums.count == 1: m.fov = nums[0]
            case "eye" where nums.count == 1: m.eye = nums[0]
            case "created": m.created = ISO8601DateFormatter().date(from: v)
            case "recorded": m.recorded = ISO8601DateFormatter().date(from: v)
            case "credit": m.credit = v
            default: break
            }
        }
        return m
    }

    /// Komentarze nagłówka dla wspomnienia z folderu roboczego D (z session/index.json); created - data wygenerowania splata.
    static func comments(D: String, created: Date = Date()) -> [String] {
        let iso = ISO8601DateFormatter()
        var c = ["memorooms.id \(URL(fileURLWithPath: D).lastPathComponent)", "memorooms.created \(iso.string(from: created))"]
        if let r = recorded(D: D) { c.append("memorooms.recorded \(iso.string(from: r))") }
        if Samples.of(D) != nil { c.append("memorooms.credit Sample, not recorded by Memorooms: \(Samples.credit), CC BY 4.0, \(Samples.projectURL.absoluteString)") }
        if let d = try? Data(contentsOf: URL(fileURLWithPath: "\(D)/session/index.json")), let idx = try? JSONDecoder().decode(Session.Index.self, from: d),
           let p = idx.images.first {
            c.append("memorooms.start " + p.c2w.prefix(12).map { String(format: "%.6f", $0) }.joined(separator: " "))
            c.append(String(format: "memorooms.fov %.6f", idx.K[0] / Double(idx.tex[0])))
        }
        return c
    }

    /// Data nagrania wspomnienia z folderu roboczego D (kolejność: data w filmie, nazwa sesji iPhone'a, EXIF zdjęć, place.json).
    static func recorded(D: String) -> Date? {
        let place = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/place.json")))) as? [String: Any]
        let video = (place?["video"] as? String
            ?? ((try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json")))) as? [String: Any])?["source"] as? String)
            .map { Paths.relocate($0, D: D) }
        var isDir: ObjCBool = false
        if let v = video, FileManager.default.fileExists(atPath: v, isDirectory: &isDir) {
            if isDir.boolValue {                                                  // katalog zdjęć: EXIF pierwszego
                if let f = Frames.photos(v).first, let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: f) as CFURL, nil),
                   let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any],
                   let s = (p[kCGImagePropertyExifDictionary as String] as? [String: Any])?[kCGImagePropertyExifDateTimeOriginal as String] as? String {
                    let df = DateFormatter(); df.dateFormat = "yyyy:MM:dd HH:mm:ss"; df.locale = Locale(identifier: "en_US_POSIX")
                    if let d = df.date(from: s) { return d }
                }
            } else if let d = movieDate(URL(fileURLWithPath: v)) { return d }
        }
        let n = URL(fileURLWithPath: D).lastPathComponent                       // nagranie z aplikacji: ios-RRRRMMDD-GGMM (start nagrania)
        if n.hasPrefix("ios-") {
            let df = DateFormatter(); df.dateFormat = "yyyyMMdd-HHmm"; df.locale = Locale(identifier: "en_US_POSIX")
            if let d = df.date(from: String(n.dropFirst(4).prefix(13))) { return d }
        }
        if let c = place?["created"] as? Double { return Date(timeIntervalSinceReferenceDate: c) }   // PlaceInfo.created (JSONEncoder: s od 2001)
        return nil
    }

    /// Data utworzenia zapisana w filmie (metadane QuickTime / iTunes: aparat iPhone'a i inne).
    static func movieDate(_ u: URL) -> Date? {
        let sem = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var out: Date? = nil
        Task.detached {
            if let item = try? await AVURLAsset(url: u).load(.creationDate) { out = try? await item.load(.dateValue) }
            sem.signal()
        }
        sem.wait()
        return out
    }

    /// Wysokość oczu (jednostki świata) dla splatu m z kamer nagrania D (session/index.json): Walker.calibrate; nil bez kamer.
    static func eye(_ m: Gaussians, D: String) -> Double? {
        guard let d = try? Data(contentsOf: URL(fileURLWithPath: "\(D)/session/index.json")), let idx = try? JSONDecoder().decode(Session.Index.self, from: d),
              !idx.images.isEmpty else { return nil }
        return Walker(means: m.meansHost(), opac: m.opacHost(), ls: m.lsHost()).calibrate(poses: idx.images.map { $0.c2w })
    }
    static func eyeComment(_ e: Double?) -> [String] { e.map { [String(format: "memorooms.eye %.4f", $0)] } ?? [] }

    /// Wolna nazwa w bibliotece: <title>.ply, inaczej <title> 2.ply, ... (except: plik, który może zostać - zmiana nazwy na tę samą).
    static func freeURL(_ title: String, except: URL? = nil) -> URL {
        let t = title.replacingOccurrences(of: "/", with: "-").replacingOccurrences(of: ":", with: "-")
        var u = dir.appendingPathComponent("\(t).ply"), k = 2
        while FileManager.default.fileExists(atPath: u.path) && u.standardizedFileURL != except?.standardizedFileURL {
            u = dir.appendingPathComponent("\(t) \(k).ply"); k += 1
        }
        return u
    }

    /// Plik biblioteki wspomnienia z folderu roboczego D (po id w nagłówku), nil = brak.
    static func file(for D: String) -> URL? {
        let id = URL(fileURLWithPath: D).lastPathComponent
        return plys().first { meta($0.path).id == id }
    }

    static func plys() -> [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension.lowercased() == "ply" && !$0.lastPathComponent.hasPrefix(".") }
    }

    /// Wynik treningu z D/splat do biblioteki: nagłówek z metadanymi już jest (trening) - przeniesienie; dawny wynik bez metadanych -
    /// kopia z dopisanymi komentarzami (strumieniowo), potem usunięcie starego. Nazwa: tytuł z place.json (Result.name).
    @discardableResult static func publish(D: String) throws -> URL? {
        guard let src = Result.find(D) else { return nil }
        let fm = FileManager.default, dst = freeURL(Result.name(D))
        if meta(src).id == URL(fileURLWithPath: D).lastPathComponent { try fm.moveItem(atPath: src, toPath: dst.path); return dst }
        let made = (try? fm.attributesOfItem(atPath: src)[.modificationDate] as? Date) ?? Date()   // dawny wynik: data zapisu pliku
        let e = (try? Gaussians(ply: src)).flatMap { eye($0, D: D) }                // dawny wynik: wysokość oczu z wczytanego splatu
        try addComments(src: src, dst: dst.path, comments(D: D, created: made) + eyeComment(e))
        try fm.removeItem(atPath: src)
        return dst
    }

    /// Zmiana komentarzy memorooms.<klucz> w pliku (stare linie tych kluczy usunięte, nowe dopisane); plik przepisywany przez kopię obok.
    static func setComments(_ path: String, _ kv: [String: String]) throws {
        guard let r = FileHandle(forReadingAtPath: path) else { throw Fail("brak \(path)") }
        var head = Data()
        while let c = try r.read(upToCount: 64 << 10), !c.isEmpty {
            head.append(c)
            if head.range(of: Data("end_header\n".utf8)) != nil { break }
        }
        guard let e = head.range(of: Data("end_header\n".utf8)) else { try? r.close(); throw Fail("zły nagłówek PLY: \(path)") }
        var lines = String(decoding: head[..<e.lowerBound], as: UTF8.self).split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        if lines.last == "" { lines.removeLast() }
        lines.removeAll { l in kv.keys.contains { l.hasPrefix("comment memorooms.\($0) ") } }
        guard let fi = lines.firstIndex(where: { $0.hasPrefix("format ") }) else { try? r.close(); throw Fail("zły nagłówek PLY: \(path)") }
        lines.insert(contentsOf: kv.sorted { $0.key < $1.key }.map { "comment memorooms.\($0.key) \($0.value)" }, at: fi + 1)
        let tmp = path + ".part"
        FileManager.default.createFile(atPath: tmp, contents: nil)
        let w = try FileHandle(forWritingTo: URL(fileURLWithPath: tmp))
        w.write(Data((lines.joined(separator: "\n") + "\nend_header\n").utf8)); w.write(head[e.upperBound...])
        while let c = try r.read(upToCount: 16 << 20), !c.isEmpty { w.write(c) }
        try w.close(); try r.close()
        _ = try FileManager.default.replaceItemAt(URL(fileURLWithPath: path), withItemAt: URL(fileURLWithPath: tmp))
    }

    /// Kopia PLY z komentarzami dopisanymi po linii "format" (reszta nagłówka i dane bez zmian).
    static func addComments(src: String, dst: String, _ cs: [String]) throws {
        guard let r = FileHandle(forReadingAtPath: src) else { throw Fail("brak \(src)") }
        defer { try? r.close() }
        var head = Data()
        while let c = try r.read(upToCount: 64 << 10), !c.isEmpty {
            head.append(c)
            if head.range(of: Data("end_header\n".utf8)) != nil { break }
        }
        guard let e = head.range(of: Data("end_header\n".utf8)), let f = head.range(of: Data("\n".utf8), in: head.range(of: Data("format ".utf8))!.lowerBound..<e.lowerBound) else {
            throw Fail("zły nagłówek PLY: \(src)")
        }
        let tmp = dst + ".part"
        FileManager.default.createFile(atPath: tmp, contents: nil)
        let w = try FileHandle(forWritingTo: URL(fileURLWithPath: tmp))
        w.write(head[..<f.upperBound]); w.write(Data(cs.map { "comment \($0)\n" }.joined().utf8)); w.write(head[f.upperBound...])
        while let c = try r.read(upToCount: 16 << 20), !c.isEmpty { w.write(c) }
        try w.close()
        try FileManager.default.moveItem(atPath: tmp, toPath: dst)
    }
}
