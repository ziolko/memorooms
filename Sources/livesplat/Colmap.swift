// Krok 3 (stage3/steps/s03_colmap.py): rekonstrukcja rzadka na klatkach kluczowych - od 6.11 w całości nasza, bez programu COLMAP,
// ten sam algorytm co jego potok globalny (feature_extractor, sequential_matcher, geometric_verifier, view_graph_calibrator,
// global_mapper): cechy SIFT na GPU (Sift.swift), pary z kolejności (±SEQ, kwadratowo) + pętle i dopasowanie na GPU (Match.swift),
// weryfikacja geometryczna, ogniskowa z grafu widoków, uśrednianie obrotów i ślady (Geom.swift, Mapper.swift), pozycje globalne,
// bundle adjustment i retriangulacja (GP.swift, BA.swift, Tri.swift). Baza SQLite i model w układzie COLMAP-a (narzędzia COLMAP-a
// nadal mogą je czytać). Jedna kamera OPENCV (samokalibracja zniekształceń) z ogniskową startową z kroku 1 bez flagi „znana”,
// doprecyzowaną z grafu widoków i w BA. SIFT z niższym progiem PEAK (domyślny 0.0067 dawał ~290 cech na zdjęcie białego pokoju).
// Maski osób z kroku 2. Model -> <D>/colmap/model (+ points_colmap.json: punkty zdjęć z głębią), ogniskowa i punkt główny do video.json.
// Model czytany wprost z plików binarnych (cameras.bin, images.bin, points3D.bin).
import Foundation
import SQLite3

enum Colmap {
    static let SEQ = 12, PEAK = "0.002", NFEAT = "8192"
    // Samokalibracja zniekształceń (5.11): kamera OPENCV (fx, fy, cx, cy, k1, k2, p1, p2) dopasowywana w mapperze, klatki prostowane w kroku 5.
    // ARKitScenes ultrawide (surowa kamera): k1 0.039, k2 -0.037, +2.9 dB; iPhone 15 Pro 0.5× (IMG_0912): k1 -0.0035, k2 0.0003 (iOS prostuje).

    /// params: dla SIMPLE_PINHOLE (f, cx, cy). Kamera OPENCV (samokalibracja) przy wczytaniu zamieniana na równoważny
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
        var video = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))) as! [String: Any]
        let fr = video["frames"] as! [[String: Any]]
        let key = try JSONDecoder().decode(Masks.Keyframes.self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/keyframes.json"))).key
        if fm.fileExists(atPath: O) { try fm.removeItem(atPath: O) }
        try fm.createDirectory(atPath: "\(O)/images", withIntermediateDirectories: true); try fm.createDirectory(atPath: "\(O)/masks", withIntermediateDirectories: true)
        let W = video["width"] as! Int, H = video["height"] as! Int
        for k in key {
            let n = fr[k]["file"] as! String
            try fm.createSymbolicLink(atPath: "\(O)/images/\(n)", withDestinationPath: URL(fileURLWithPath: "\(D)/video/\(n)").standardizedFileURL.path)
            let m = try Image8.read("\(D)/masks/\(n.dropLast(4)).png", channels: 1)  // jak w COLMAP: czarne = pomiń (maska: 0 = osoba / pas)
            var big = Image8(w: W, h: H, c: 1)                                    // najbliższy sąsiad do pełnej rozdzielczości
            for y in 0..<H { let sy = y * m.h / H; for x in 0..<W { big.px[y * W + x] = m.px[sy * m.w + x * m.w / W] } }
            try big.write("\(O)/masks/\(n).png")
        }
        log("zdjęć: \(key.count) z \(fr.count) klatek")
        let db = "\(O)/database.db"
        let f0 = video["f"] as! Double, cx0 = video["cx"] as! Double, cy0 = video["cy"] as! Double
        // baza w układzie COLMAP-a (jedna kamera OPENCV bez flagi znanej ogniskowej) i cechy SIFT na GPU (Sift.swift = VLFeat/COLMAP CPU,
        // 99.9 % tych samych punktów); dalej dopasowanie (Match.swift: pary kolejne + pętle na GPU, dopasowanie na GPU) -> tabela matches
        let imgNames = key.map { fr[$0]["file"] as! String }.sorted()
        try Match.DB.create(db, w: W, h: H, params: [f0, f0, cx0, cy0, 0, 0, 0, 0], prior: false, names: imgNames)
        try Sift.runDB(db: db, images: "\(O)/images", masks: "\(O)/masks", Sift.Opts(peak: Double(PEAK)!, maxFeatures: Int(NFEAT)!), progress: { Progress.report(0.2 * $0) }) { log($0) }
        try Match.matchDB(db, log: "\(O)/retriever.log") { Progress.report(0.2 + 0.45 * $0) }
        // ogniskowa z danych, nie z założenia o kamerze (6.11, Meetingroom: start 95° dawał złe minimum): weryfikacja przez macierz F,
        // ogniskowa z grafu widoków (Fetzer), pozy par, uśrednianie obrotów i ślady - nasze (Mapper.swift, to samo co geometric_verifier,
        // view_graph_calibrator i global_mapper COLMAP-a, sprawdzone na IMG_0912, ultrawide i Meetingroom); geometrie i kamera z powrotem do bazy
        let d = try Match.DB(db)
        let (kp, names) = try d.keypoints(), cam = try d.camera()
        let lens = Geom.Lens(K: [f0, f0, cx0, cy0, 0, 0, 0, 0], w: Double(cam.w), h: Double(cam.h))
        let matches = try d.matches()
        var m = try Mapper.front(kp: kp, names: names, matches: matches, lens: lens) { msg in log(msg); if msg.hasPrefix("weryfikacja") { Progress.report(0.7) } }
        try d.writeGeometries(m.1); try d.updateCamera(m.2)
        log(String(format: "ogniskowa z grafu widoków: %.0f px (start %.0f)", m.2.f, f0)); Progress.report(0.72)
        try fm.createDirectory(atPath: "\(O)/sparse/0", withIntermediateDirectories: true)
        // pozycje globalne, bundle adjustment i retriangulacja (GP.swift, BA.swift, Tri.swift - to samo co global_mapper), zapis do sparse/0
        guard m.0.images.count >= MIN_REG else { throw Fail("za mało zdjęć z obrotami: \(m.0.images.count) z \(key.count) klatek kluczowych (wymagane >= \(MIN_REG))") }
        log("model 0: \(m.0.images.count) zdjęć, pozycje globalne"); Progress.report(0.75)
        try GP.solve(&m.0); GP.postFilter(&m.0)
        log("model 0: bundle adjustment"); Progress.report(0.8)
        try BA.iterative(&m.0)
        log("model 0: retriangulacja"); Progress.report(0.9)
        try Tri.run(&m.0, graph: Tri.Graph(model: m.0, matches: m.1.filter { $0.g.config != .degenerate && $0.g.config != .undefined }.map { (Match.DB.pairId($0.a, $0.b), $0.a, $0.b, $0.g.inliers) }))
        try BA.save(m.0, "\(O)/sparse/0", rigs: nil)
        Progress.report(1)
        try finish(D: D, video: &video, nKey: key.count, f0: f0)
    }

    /// Przerwanie potoku, gdy wynik niewiarygodny (5.11): za mało zdjęć z pozą (< MIN_REG albo < MIN_REG_FRAC klatek kluczowych) albo
    /// samokalibracja od czapy - zniekształcenie niemonotoniczne w kadrze albo przesuwające rogi o > MAX_SHIFT promienia
    /// (np. 25 z 86 zdjęć IMG_9987: przerwane przez liczbę zdjęć).
    static let MIN_REG = 30, MIN_REG_FRAC = 0.6, MAX_SHIFT = 0.3
    static func check(_ m: Model, _ nKey: Int) throws {
        let n = m.images.count
        if n < MIN_REG || Double(n) < MIN_REG_FRAC * Double(nKey) {
            throw Fail(String(format: "za mało zdjęć z pozą: %d z %d klatek kluczowych (wymagane >= %d i >= %.0f %%)", n, nKey, MIN_REG, MIN_REG_FRAC * 100))
        }
        guard let c = m.cameras.values.first, let p = c.dist else { return }
        var r2max = 0.0                                                          // najdalszy róg kadru (współrzędne znormalizowane)
        for (u, v) in [(0.0, 0.0), (Double(c.w), 0), (0, Double(c.h)), (Double(c.w), Double(c.h))] {
            let x = (u - p[2]) / p[0], y = (v - p[3]) / p[1]; r2max = max(r2max, x * x + y * y)
        }
        let k1 = p[4], k2 = p[5], shift = abs(k1 * r2max + k2 * r2max * r2max)
        let mono = stride(from: 0.0, through: r2max, by: r2max / 50).allSatisfy { 1 + 3 * k1 * $0 + 5 * k2 * $0 * $0 > 0 }
        if !mono || shift > MAX_SHIFT {
            throw Fail(String(format: "samokalibracja niewiarygodna: k1 %.4f, k2 %.4f (przesunięcie rogów %.0f %%%@)", k1, k2, shift * 100, mono ? "" : ", niemonotoniczne"))
        }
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
        try check(m, nKey)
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
