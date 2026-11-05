// Krok 3 (stage3/steps/s03_colmap.py): COLMAP na klatkach kluczowych. Pary z kolejności (±SEQ, kwadratowo) + pętle z drzewa słów
// (plik z lokalnej pamięci ~/.cache/colmap, nic z sieci); jedna kamera OPENCV (samokalibracja zniekształceń, UNDIST) z ogniskową startową
// z kroku 1, doprecyzowaną przez mapper globalny. SIFT z niższym progiem PEAK (domyślny 0.0067 dawał ~290 cech na zdjęcie białego pokoju). Maski osób z kroku 2.
// Największy model -> <D>/colmap/model (+ points_colmap.json: punkty zdjęć z głębią), ogniskowa i punkt główny do video.json.
// Model COLMAP czytany wprost z plików binarnych (cameras.bin, images.bin, points3D.bin).
import Foundation

enum Colmap {
    static let SEQ = 12, PEAK = "0.002", NFEAT = "8192"
    /// Samokalibracja zniekształceń (domyślnie od 5.11): kamera OPENCV (fx, fy, cx, cy, k1, k2, p1, p2) dopasowywana w mapperze, klatki
    /// prostowane w kroku 5. ARKitScenes ultrawide (surowa kamera): k1 0.039, k2 -0.037, +2.9 dB; iPhone 15 Pro 0.5× (IMG_0912): k1 -0.0035,
    /// k2 0.0003 (iOS już prostuje - poprawka bliska zeru). LSP_UNDISTORT=0 - bez (SIMPLE_PINHOLE).
    static let UNDIST = ProcessInfo.processInfo.environment["LSP_UNDISTORT"] != "0"

    /// params: dla SIMPLE_PINHOLE (f, cx, cy). Kamera OPENCV (samokalibracja, LSP_UNDISTORT=1) przy wczytaniu zamieniana na równoważny
    /// obiektyw bez zniekształceń (f = (fx + fy)/2, ten sam punkt główny; obserwacje wyprostowane), oryginał w dist (fx, fy, cx, cy, k1, k2, p1, p2).
    struct Camera { var model: Int32; let w: UInt64; let h: UInt64; var params: [Double]; var dist: [Double]? = nil }
    struct Image { let id: UInt32; let q: [Double]; let t: [Double]; let cam: UInt32; let name: String; let xy: [(Double, Double)]; let pid: [Int64] }
    struct Model {
        var cameras: [UInt32: Camera] = [:]; var images: [UInt32: Image] = [:]; var points: [Int64: (Double, Double, Double)] = [:]

        /// Macierz obrotu świat -> kamera z kwaternionu (w, x, y, z).
        static func rot(_ q: [Double]) -> [[Double]] {
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot()
            let w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n
            return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]
        }
    }

    struct Reader {
        let d: Data; var o = 0
        init(_ path: String) throws {
            guard let x = FileManager.default.contents(atPath: path) else { throw Fail("brak \(path)") }
            d = x
        }
        mutating func get<T>(_: T.Type) -> T {
            let v = d.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: o, as: T.self) }; o += MemoryLayout<T>.size; return v
        }
        mutating func str() -> String {
            var b = [UInt8]()
            while true { let c = get(UInt8.self); if c == 0 { break }; b.append(c) }
            return String(decoding: b, as: UTF8.self)
        }
    }

    static func load(_ dir: String) throws -> Model {
        var m = Model()
        var r = try Reader("\(dir)/cameras.bin")
        let nparams: [Int32: Int] = [0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12]
        for _ in 0..<r.get(UInt64.self) {
            let id = r.get(UInt32.self), model = r.get(Int32.self), w = r.get(UInt64.self), h = r.get(UInt64.self)
            m.cameras[id] = Camera(model: model, w: w, h: h, params: (0..<nparams[model]!).map { _ in r.get(Double.self) })
        }
        r = try Reader("\(dir)/images.bin")
        for _ in 0..<r.get(UInt64.self) {
            let id = r.get(UInt32.self)
            let q = (0..<4).map { _ in r.get(Double.self) }, t = (0..<3).map { _ in r.get(Double.self) }
            let cam = r.get(UInt32.self), name = r.str(); let n = Int(r.get(UInt64.self))
            var xy = [(Double, Double)](), pid = [Int64]()
            xy.reserveCapacity(n); pid.reserveCapacity(n)
            for _ in 0..<n { let x = r.get(Double.self), y = r.get(Double.self); xy.append((x, y)); pid.append(r.get(Int64.self)) }
            if let c = m.cameras[cam], c.model == 4 {                        // OPENCV: obserwacje w obrazie wyprostowanym (obiektyw f, cx, cy)
                let p = c.params, fn = (p[0] + p[1]) / 2
                xy = xy.map { let (x, y) = undistortNorm((($0.0 - p[2]) / p[0], ($0.1 - p[3]) / p[1]), p); return (fn * x + p[2], fn * y + p[3]) }
            }
            m.images[id] = Image(id: id, q: q, t: t, cam: cam, name: name, xy: xy, pid: pid)
        }
        for (id, c) in m.cameras where c.model == 4 {
            m.cameras[id] = Camera(model: 0, w: c.w, h: c.h, params: [(c.params[0] + c.params[1]) / 2, c.params[2], c.params[3]], dist: c.params)
        }
        r = try Reader("\(dir)/points3D.bin")
        for _ in 0..<r.get(UInt64.self) {
            let id = Int64(r.get(UInt64.self)); let x = r.get(Double.self), y = r.get(Double.self), z = r.get(Double.self)
            r.o += 3 + 8                                                        // kolor (3 bajty), błąd (double)
            let tl = Int(r.get(UInt64.self)); r.o += tl * 8                     // ślad: (image_id, point2D_idx)
            m.points[id] = (x, y, z)
        }
        return m
    }

    /// Zniekształcenie OPENCV współrzędnych znormalizowanych (p: fx, fy, cx, cy, k1, k2, p1, p2).
    static func distortNorm(_ q: (Double, Double), _ p: [Double]) -> (Double, Double) {
        let (x, y) = q, r2 = x * x + y * y, rad = 1 + p[4] * r2 + p[5] * r2 * r2
        return (x * rad + 2 * p[6] * x * y + p[7] * (r2 + 2 * x * x), y * rad + p[6] * (r2 + 2 * y * y) + 2 * p[7] * x * y)
    }
    /// Odwrotność distortNorm (iteracja punktu stałego, jak cv2.undistortPoints).
    static func undistortNorm(_ q: (Double, Double), _ p: [Double]) -> (Double, Double) {
        var x = q.0, y = q.1
        for _ in 0..<20 {
            let (dx, dy) = distortNorm((x, y), p); x += q.0 - dx; y += q.1 - dy
        }
        return (x, y)
    }

    /// Wyprostowanie obrazu (W×H tej kamery albo zmniejszonego o s): piksel wyjścia -> obiektyw f, cx, cy -> zniekształcenie -> piksel
    /// źródła (konwencja COLMAP: środek piksela +0.5). nearest: maski; poza obrazem / poza wierszami rows (pasy): 0, valid = false.
    static func undistort(_ im: Image8, _ p: [Double], s: Double, rows: (Int, Int), nearest: Bool) -> (Image8, [Bool]) {
        let W = im.w, H = im.h, c = im.c, fn = (p[0] + p[1]) / 2 * s, cx = p[2] * s, cy = p[3] * s
        var out = Image8(w: W, h: H, c: c), ok = [Bool](repeating: false, count: W * H)
        let r0 = Double(rows.0), r1 = Double(rows.1) - 1
        out.px.withUnsafeMutableBufferPointer { op in ok.withUnsafeMutableBufferPointer { okp in im.px.withUnsafeBufferPointer { ip in
            DispatchQueue.concurrentPerform(iterations: H) { j in
                for i in 0..<W {
                    let (xd, yd) = distortNorm(((Double(i) + 0.5 - cx) / fn, (Double(j) + 0.5 - cy) / fn), p)
                    let us = p[0] * s * xd + cx - 0.5, vs = p[1] * s * yd + cy - 0.5
                    guard us >= 0, us <= Double(W - 1), vs >= r0, vs <= r1 else { continue }
                    okp[j * W + i] = true
                    if nearest {
                        let q = (Int(vs.rounded()) * W + Int(us.rounded())) * c
                        for k in 0..<c { op[(j * W + i) * c + k] = ip[q + k] }
                    } else {
                        let x0 = min(Int(us), W - 2), y0 = min(Int(vs), H - 2), ax = us - Double(x0), ay = vs - Double(y0)
                        for k in 0..<c {
                            let a = Double(ip[(y0 * W + x0) * c + k]), b = Double(ip[(y0 * W + x0 + 1) * c + k])
                            let d = Double(ip[((y0 + 1) * W + x0) * c + k]), e = Double(ip[((y0 + 1) * W + x0 + 1) * c + k])
                            op[(j * W + i) * c + k] = UInt8(max(0, min(255, ((a * (1 - ax) + b * ax) * (1 - ay) + (d * (1 - ax) + e * ax) * ay).rounded())))
                        }
                    }
                }
            }
        } } }
        return (out, ok)
    }

    /// Punkty zdjęcia z punktem 3D: (u, v, głębia w kamerze), tylko przed kamerą.
    static func imagePoints(_ m: Model, _ im: Image) -> [[Double]] {
        let R = Model.rot(im.q); var out = [[Double]]()
        for (i, p) in im.pid.enumerated() where p >= 0 {
            guard let X = m.points[p] else { continue }
            let z = R[2][0] * X.0 + R[2][1] * X.1 + R[2][2] * X.2 + im.t[2]
            if z > 0 { out.append([im.xy[i].0, im.xy[i].1, z]) }
        }
        return out
    }

    static func run(D: String) throws {
        let O = "\(D)/colmap", fm = FileManager.default, t0 = Date()
        func log(_ s: String) { print("\(s); \(Int(Date().timeIntervalSince(t0))) s") }
        // postęp kroku z dziennika COLMAP: ostatni wiersz "<rodzaj> image|file [i/n]" -> ułamek kroku przez map (np. dopasowanie: Indexing,
        // Processing po kolei, Processing dla wykrywania pętli - mniejsze n); polecenie bez liczników (map nil): rośnie z czasem do 95 %
        // odcinka [p0, p0 + dp]; nigdy nie maleje
        // stage (global_mapper, bez liczników): z dziennika polecenia etap (u od, u do, typowy czas s) - w etapie rośnie z czasem, skala czasu z
        // tempa dotychczasowych etapów
        func sh(_ a: [String], _ p0: Double, _ dp: Double, _ map: ((Substring, Double, Double) -> Double?)? = nil,
                stage: ((String) -> (Double, Double, Double)?)? = nil) throws {
            log("$ " + a.prefix(2).joined(separator: " "))
            let p = Process(); p.executableURL = URL(fileURLWithPath: "/opt/homebrew/bin/colmap"); p.arguments = Array(a.dropFirst())
            if !fm.fileExists(atPath: "\(O)/log.txt") { fm.createFile(atPath: "\(O)/log.txt", contents: nil) }   // dopisywanie (dziennik wszystkich poleceń)
            let fh = try FileHandle(forWritingTo: URL(fileURLWithPath: "\(O)/log.txt")); fh.seekToEndOfFile()
            p.standardOutput = fh; p.standardError = fh
            let start = (try? fm.attributesOfItem(atPath: "\(O)/log.txt")[.size] as? UInt64) ?? 0   // tylko wiersze tego polecenia
            try p.run()
            let ts = Date(); var best = p0, cur: (Double, Double, Double)? = nil, entered = ts, scale = 1.0
            let rx = try! Regex<(Substring, Substring, Substring, Substring)>(#"(\w+) (?:image|file) \[(\d+)/(\d+)\]"#)
            while p.isRunning {
                Thread.sleep(forTimeInterval: 2)
                guard Progress.on, let r = FileHandle(forReadingAtPath: "\(O)/log.txt") else { continue }
                let end = r.seekToEndOfFile(), back: UInt64 = stage == nil ? 4096 : 1 << 18; r.seek(toFileOffset: max(start, end > back ? end - back : 0))
                let tail = String(decoding: r.readDataToEndOfFile(), as: UTF8.self); try? r.close()
                var f = map == nil ? p0 + dp * 0.95 * (1 - exp(-Date().timeIntervalSince(ts) / 300)) : best   // z licznikami: czekamy na pierwszy
                if let map, let m = tail.matches(of: rx).last, let i = Double(m.2), let n = Double(m.3), n > 0, let v = map(m.1, i, n) { f = v }
                if let stage, let st = stage(tail) {
                    if cur == nil || cur!.0 != st.0 {                                 // nowy etap: skala czasu = dotychczasowy czas / typowy (240 s · u)
                        cur = st; entered = Date()
                        if st.0 > 0.03 { scale = min(5, max(0.3, entered.timeIntervalSince(ts) / (240 * st.0))) }
                    }
                    let dt = Date().timeIntervalSince(entered) / (st.2 * scale)
                    f = p0 + dp * (st.0 + (st.1 - st.0) * 0.95 * (1 - exp(-1.5 * dt)))
                }
                best = max(best, min(f, p0 + dp)); Progress.report(best)
            }
            try fh.close()
            if p.terminationStatus != 0 { throw Fail("błąd: \(a.prefix(2).joined(separator: " ")) (zob. \(O)/log.txt)") }
        }
        var video = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))) as! [String: Any]
        let fr = video["frames"] as! [[String: Any]]
        let key = try JSONDecoder().decode(Masks.Keyframes.self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/keyframes.json"))).key
        if fm.fileExists(atPath: O) { try fm.removeItem(atPath: O) }
        try fm.createDirectory(atPath: "\(O)/images", withIntermediateDirectories: true); try fm.createDirectory(atPath: "\(O)/masks", withIntermediateDirectories: true)
        let W = video["width"] as! Int, H = video["height"] as! Int
        for k in key {
            let n = fr[k]["file"] as! String
            try fm.createSymbolicLink(atPath: "\(O)/images/\(n)", withDestinationPath: URL(fileURLWithPath: "\(D)/video/\(n)").standardizedFileURL.path)
            let m = try Image8.read("\(D)/masks/\(n.dropLast(4)).png", channels: 1)  // COLMAP: czarne = pomiń (jak maska: 0 = osoba / pas)
            var big = Image8(w: W, h: H, c: 1)                                    // najbliższy sąsiad do pełnej rozdzielczości
            for y in 0..<H { let sy = y * m.h / H; for x in 0..<W { big.px[y * W + x] = m.px[sy * m.w + x * m.w / W] } }
            try big.write("\(O)/masks/\(n).png")
        }
        log("zdjęć: \(key.count) z \(fr.count) klatek")
        let db = "\(O)/database.db"
        let f0 = video["f"] as! Double, cx0 = video["cx"] as! Double, cy0 = video["cy"] as! Double
        try sh(["colmap", "feature_extractor", "--database_path", db, "--image_path", "\(O)/images", "--ImageReader.mask_path", "\(O)/masks",
                "--ImageReader.single_camera", "1", "--ImageReader.camera_model", UNDIST ? "OPENCV" : "SIMPLE_PINHOLE",
                "--ImageReader.camera_params", UNDIST ? "\(f0),\(f0),\(cx0),\(cy0),0,0,0,0" : "\(f0),\(cx0),\(cy0)", "--FeatureExtraction.use_gpu", "0",
                "--SiftExtraction.max_num_features", NFEAT, "--SiftExtraction.peak_threshold", PEAK], 0, 0.2) { k, i, n in k == "Processed" ? 0.2 * i / n : nil }
        try sh(["colmap", "sequential_matcher", "--database_path", db, "--SequentialMatching.overlap", "\(SEQ)", "--SequentialMatching.quadratic_overlap", "1",
                "--SequentialMatching.loop_detection", "1", "--SequentialMatching.loop_detection_period", "5", "--FeatureMatching.use_gpu", "0"], 0.2, 0.6) { k, i, n in
                    // czasy IMG_0912: indeks ~1,5 min, kolejne klatki ~6,5 min, pętle (co 5. klatka, n ~ 1/5 zdjęć) ~3,5 min
                    k == "Indexing" ? 0.2 + 0.08 * i / n : k != "Processing" ? nil : n >= 0.5 * Double(key.count) ? 0.28 + 0.37 * i / n : 0.65 + 0.15 * i / n }
        try fm.createDirectory(atPath: "\(O)/sparse", withIntermediateDirectories: true)
        try sh(["colmap", "global_mapper", "--database_path", db, "--image_path", "\(O)/images", "--output_path", "\(O)/sparse",
                "--GlobalMapper.ba_refine_focal_length", "1", "--GlobalMapper.ba_refine_principal_point", "0", "--GlobalMapper.ba_refine_extra_params", UNDIST ? "1" : "0"], 0.8, 0.2, stage: mapperStage)
        try finish(D: D, video: &video, nKey: key.count, f0: f0)
    }

    /// Etap global_mapper z dziennika (od najpóźniejszego): (u od, u do, typowy czas s); udziały i czasy z IMG_0912 (240 s: obroty i ślady 9 s,
    /// global positioning 77 s, bundle adjustment 101 s w 3 iteracjach z licznikiem, retriangulacja 54 s).
    static func mapperStage(_ s: String) -> (Double, Double, Double)? {
        if s.contains("Reconstruction done") { return (0.99, 1, 5) }
        if s.contains("Running iterative retriangulation") { return (0.78, 0.99, 54) }
        if let m = s.matches(of: try! Regex<(Substring, Substring, Substring)>(#"adjustment iteration (\d+) / (\d+) finished"#)).last,
           let i = Double(m.1), let n = Double(m.2), n > 0 { return (0.36 + 0.42 * i / n, 0.36 + 0.42 * min(i + 1, n) / n, 101 / n) }
        if s.contains("Running iterative bundle adjustment") { return (0.36, 0.5, 34) }
        if s.contains("Running global positioning") { return (0.04, 0.36, 77) }
        if s.contains("Running rotation averaging") { return (0.01, 0.04, 9) }
        return nil
    }

    /// Wybór największego modelu, punkty zdjęć, obiektyw do video.json (osobno: sprawdzian na modelu z Pythona).
    static func finish(D: String, video: inout [String: Any], nKey: Int, f0: Double) throws {
        let O = "\(D)/colmap", fm = FileManager.default
        let dirs = try fm.contentsOfDirectory(atPath: "\(O)/sparse").filter { Int($0) != nil }.sorted()
        var best: (Model, String)? = nil
        for d in dirs {
            let m = try load("\(O)/sparse/\(d)"); print("model \(d): \(m.images.count) zdjęć, \(m.points.count) punktów")
            if best == nil || m.images.count > best!.0.images.count { best = (m, d) }
        }
        guard let (m, d) = best else { throw Fail("COLMAP nie zbudował modelu") }
        if fm.fileExists(atPath: "\(O)/model") { try fm.removeItem(atPath: "\(O)/model") }
        try fm.copyItem(atPath: "\(O)/sparse/\(d)", toPath: "\(O)/model")
        try writePoints(m, "\(O)/points_colmap.json")
        let p = m.cameras.values.first!.params
        video["f"] = p[0]; video["cx"] = p[1]; video["cy"] = p[2]
        try JSONSerialization.data(withJSONObject: video).write(to: URL(fileURLWithPath: "\(D)/video.json"))
        let ds = m.cameras.values.first!.dist.map { String(format: " (zniekształcenia: fx %.1f fy %.1f, k1 %.4f k2 %.4f p1 %.5f p2 %.5f)", $0[0], $0[1], $0[4], $0[5], $0[6], $0[7]) } ?? ""
        print(String(format: "GOTOWE: model %@, %d/%d zdjęć, ogniskowa %.0f -> %.0f px", d, m.images.count, nKey, f0, p[0]) + ds)
    }

    static func writePoints(_ m: Model, _ path: String) throws {
        var pts = [String: [[Double]]]()
        for im in m.images.values { pts[im.name] = imagePoints(m, im) }
        try JSONSerialization.data(withJSONObject: pts).write(to: URL(fileURLWithPath: path))
    }
}
