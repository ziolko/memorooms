// Krok 5 (stage3/steps/s05_session.py): sesja treningowa z modelu COLMAP.
// - świat: oś y w górę, metry, początek = pierwsze zdjęcie. Pion = średni kierunek „w górę” obrazu (up_cam) po zdjęciach, doprecyzowany
//   normalną największej płaszczyzny punktów odchylonej od niego o < PLANE_DEG (podłoga albo sufit; RANSAC); skala z kroku 4;
// - klatka sesji img_<n> = zdjęcie COLMAP (kolejność czasu), c2w w osiach OpenCV;
// - tex/ 640×480 (głębia, init), frames/ = dowiązania do klatek 1920×1440 (trening), masks/ 640×480 (255 = piksel używany),
//   points.json: punkty COLMAP zdjęcia w pikselach tex z głębią w metrach (bliżej 10 cm = błędny punkt);
// - K w pikselach tex z konwencją środka piksela (cx - 1) · 640 / 1920 (jak sesje stage2).
// Zapis <D>/session/{index.json, tex/, frames/, masks/, points.json, world.json (COLMAP -> świat sesji, do kroku 6)}.
// RANSAC płaszczyzny z generatorem SplitMix64 jak w Pythonie (ten sam ciąg prób, punkty w kolejności identyfikatorów).
import Foundation

enum Session {
    static let PLANE_DEG = 20.0, TW = 640, TH = 480

    struct Img: Codable { let name: String; let src: String; let c2w: [Double]; let t: Double }
    struct Index: Codable { let tex: [Int]; let K: [Double]; let images: [Img] }
    struct World: Codable { let A: [[Double]]; let s: Double; let C0: [Double] }


    /// Normalna największej płaszczyzny odchylonej od up o < PLANE_DEG (RANSAC 3000 prób, potem dopasowanie do wszystkich jej punktów).
    static func planeUp(_ X: [V3], _ up: V3, _ tol: Double) -> (V3?, Int) {
        var rng = SplitMix(0); var best = 0; var bn: V3? = nil; var ba: V3 = [0, 0, 0]
        let cosLim = cos(PLANE_DEG * .pi / 180)
        for _ in 0..<3000 {
            let i = rng.distinct(X.count, 3)
            let a = X[i[0]], b = X[i[1]], c = X[i[2]]
            var n = cross(sub(b, a), sub(c, a)); let ln = norm(n)
            if ln < 1e-9 { continue }
            n = scale(n, 1 / ln)
            if abs(dot(n, up)) < cosLim { continue }
            var k = 0; for p in X where abs(dot(sub(p, a), n)) < tol { k += 1 }
            if k > best { best = k; bn = n; ba = a }
        }
        guard let n0 = bn else { return (nil, 0) }
        let inl = X.filter { abs(dot(sub($0, ba), n0)) < tol }
        var mu: V3 = [0, 0, 0]; for p in inl { mu = add(mu, p) }; mu = scale(mu, 1 / Double(inl.count))
        var C: M3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        for p in inl { let d = sub(p, mu); for r in 0..<3 { for q in 0..<3 { C[r][q] += d[r] * d[q] } } }
        let n = eigSym(C).vecs[0]
        return (dot(n, up) > 0 ? n : scale(n, -1), inl.count)
    }

    static func run(D: String) throws {
        let fm = FileManager.default, O = "\(D)/session"
        let video = try JSONDecoder().decode(Frames.Video.self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json")))
        let fr = video.frames, S = Double(TW) / Double(video.width)
        let m = try Colmap.load("\(D)/colmap/model")
        var idxOf = [String: Int](); for (k, f) in fr.enumerated() { idxOf[f.file] = k }
        let ims = m.images.values.map { (idxOf[$0.name]!, $0) }.sorted { $0.0 < $1.0 }
        let Rs = ims.map { Colmap.Model.rot($0.1.q) }                           // świat -> kamera
        let Cs = zip(Rs, ims).map { (R, im) in scale(mv(tr(R), im.1.t), -1) }
        // pion
        var up0: V3 = [0, 0, 0]; for R in Rs { up0 = add(up0, mv(tr(R), video.up_cam)) }
        up0 = scale(up0, 1 / Double(Rs.count)); let spread = norm(up0); up0 = scale(up0, 1 / spread)
        let X = m.points.keys.sorted().map { let p = m.points[$0]!; return [p.0, p.1, p.2] }
        let cmed: V3 = (0..<3).map { j in median(Cs.map { $0[j] }) }
        let (n, ninl) = planeUp(X, up0, 0.01 * median(X.map { norm(sub($0, cmed)) }))
        let up = n ?? up0
        let A = alignRot(from: up, to: [0, 1, 0])                               // świat COLMAP -> świat y w górę
        let s = (try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/colmap/metric_scale.json"))) as! [String: Any])["scale"] as! Double
        let C0 = Cs[0]
        print(String(format: "pion z ułożenia telefonu (zgodność %.2f); płaszczyzna pozioma: %d punktów, poprawka %.1f°; skala %.4f m/jedn. COLMAP",
                     spread, ninl, acos(max(-1, min(1, dot(up, up0)))) * 180 / .pi, s))
        for d in ["tex", "frames", "masks"] { try fm.createDirectory(atPath: "\(O)/\(d)", withIntermediateDirectories: true) }
        let cam = m.cameras.values.first!, cp = cam.params                       // model bez zniekształceń (dawne sesje): prostowanie tożsamościowe
        let dist = cam.dist ?? [cp[0], cp[0], cp[1], cp[2], 0, 0, 0, 0]
        let donePath = "\(D)/video/.undistorted"                                // klatki już wyprostowane (po nazwie pliku)
        if !fm.fileExists(atPath: donePath) { fm.createFile(atPath: donePath, contents: nil) }
        var done = Set((try? String(contentsOfFile: donePath, encoding: .utf8))?.split(separator: "\n").map(String.init) ?? [])
        let doneLog = try FileHandle(forWritingTo: URL(fileURLWithPath: donePath)); defer { try? doneLog.close() }
        try JSONEncoder().encode(World(A: A, s: s, C0: C0)).write(to: URL(fileURLWithPath: "\(O)/world.json"))
        var out = [Img](), pts = [String: [[Double]]]()
        for (n_, (k, im)) in ims.enumerated() {
            let name = String(format: "img_%05d", n_), f = fr[k], R = Rs[n_]
            let Rw = mm(A, tr(R)), Cw = scale(mv(A, sub(Cs[n_], C0)), s)
            out.append(Img(name: "\(name).jpg", src: f.file, c2w: [Rw[0][0], Rw[0][1], Rw[0][2], Cw[0], Rw[1][0], Rw[1][1], Rw[1][2], Cw[1],
                                                                 Rw[2][0], Rw[2][1], Rw[2][2], Cw[2], 0, 0, 0, 1], t: f.time))
            let link = "\(O)/frames/\(name).jpg"
            // samokalibracja: klatka wyprostowana w miejscu (video/; lista wyprostowanych - wznowienie nie prostuje drugi raz), maska też (poza obrazem 0)
            let vp = "\(D)/video/\(f.file)"
            var ud = try Image8.read(vp)
            if !done.contains(f.file) {
                ud = Colmap.undistort(ud, dist, s: 1, rows: (video.valid_rows[0], video.valid_rows[1]), nearest: false).0
                try ud.writeJPEG(vp + ".tmp.jpg"); _ = try fm.replaceItemAt(URL(fileURLWithPath: vp), withItemAt: URL(fileURLWithPath: vp + ".tmp.jpg"))
                done.insert(f.file); doneLog.seekToEndOfFile(); doneLog.write(Data((f.file + "\n").utf8))
            }
            try ud.shrink(video.width / TW).writeJPEG("\(O)/tex/\(name).jpg")
            if (try? fm.destinationOfSymbolicLink(atPath: link)) == nil {
                try fm.createSymbolicLink(atPath: link, withDestinationPath: URL(fileURLWithPath: vp).standardizedFileURL.path)
            }
            let mk = try Image8.read("\(D)/masks/\(f.file.dropLast(4)).png", channels: 1)
            var (um, ok) = Colmap.undistort(mk, dist, s: Double(mk.w) / Double(video.width), rows: (0, mk.h), nearest: true)
            for i in 0..<(um.w * um.h) where !ok[i] { um.px[i] = 0 }
            try um.write("\(O)/masks/\(name).png")
            var pp = [[Double]]()
            for q in Colmap.imagePoints(m, im) {
                let u = (q[0] - 1) * S, v = (q[1] - 1) * S, z = q[2] * s
                if u >= 0 && u < Double(TW) && v >= 0 && v < Double(TH) && z > 0.1 { pp.append([u, v, z].map { ($0 * 1e4).rounded() / 1e4 }) }
            }
            if !pp.isEmpty { pts["\(name).jpg"] = pp }
            if n_ % 20 == 0 { Progress.report(Double(n_) / Double(ims.count)) }
            if n_ % 500 == 0 { print("\(n_)/\(ims.count)") }
        }
        let p = m.cameras.values.first!.params
        try JSONEncoder().encode(Index(tex: [TW, TH], K: [p[0] * S, p[0] * S, (p[1] - 1) * S, (p[2] - 1) * S], images: out))
            .write(to: URL(fileURLWithPath: "\(O)/index.json"))
        try JSONSerialization.data(withJSONObject: pts).write(to: URL(fileURLWithPath: "\(O)/points.json"))
        var path = 0.0
        for i in 1..<out.count { let a = out[i - 1].c2w, b = out[i].c2w; path += norm([b[3] - a[3], b[7] - a[7], b[11] - a[11]]) }
        print(String(format: "GOTOWE: sesja %@: %d klatek, trasa %.1f m, punkty na zdjęcie mediana %.0f", O, out.count, path, median(pts.values.map { Double($0.count) })))
    }
}
