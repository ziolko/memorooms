// Krok 4, źródła skali z nagrania aplikacji iPhone'a (8.11). Pliki obok filmu (katalog „source” z video.json, zwykle <D>/capture):
//   recording.json (klatki t w zegarze hosta, intrinsics, lidarToCamera), depth.bin (LiDAR, format w ios/.../RoomRecorder.swift),
//   motion.json (IMU 100 Hz). (ARKit usunięty 8.11 z aplikacji i stąd.)
// Czas klatki filmu = t pierwszej klatki nagrania + czas klatki z naszego video.json (Frames: od pierwszego znacznika w pliku).
// Kolejność: LiDAR (głębia w metrach kontra głębia punktów COLMAP), IMU (przyspieszenia
// z akcelerometru kontra druga różnica położeń COLMAP), potem dotychczasowe założenie odległości filmowania. Każde źródło zwraca
// skalę [m / jedn. COLMAP] i opis; nil, gdy danych brak albo są niepewne.
import Foundation

extension Scale {
    struct CapFrame { let t: Double; let K: [Double]? }
    struct Capture { let dir: String; var frames: [CapFrame]; var lidarToCam: [Double]?; var rotation: Int? }

    /// Klatki nagrania z recording.json obok filmu.
    static func capture(_ D: String) -> Capture? {
        guard let v = try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))) as? [String: Any],
              let src0 = v["source"] as? String else { return nil }
        let src = Paths.relocate(src0, D: D)
        var isDir: ObjCBool = false                                             // katalog zdjęć: bez nagrania z iPhone'a
        if FileManager.default.fileExists(atPath: src, isDirectory: &isDir), isDir.boolValue { return nil }
        let dir = (src as NSString).deletingLastPathComponent
        for name in ["recording.json"] {
            guard let d = FileManager.default.contents(atPath: "\(dir)/\(name)"), d.count > 0,
                  let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let fr = j["frames"] as? [[String: Any]], !fr.isEmpty else { continue }
            let frames = fr.compactMap { f -> CapFrame? in
                guard let t = f["t"] as? Double else { return nil }
                let K = (f["fx"] as? Double).flatMap { fx in (f["fy"] as? Double).flatMap { fy in (f["cx"] as? Double).flatMap { cx in (f["cy"] as? Double).map { [fx, fy, cx, $0] } } } }
                return CapFrame(t: t, K: K)
            }
            return Capture(dir: dir, frames: frames, lidarToCam: j["lidarToCamera"] as? [Double], rotation: j["rotation"] as? Int)
        }
        return nil
    }

    /// COLMAP: obrazy z czasem w zegarze nagrania: (czas, środek kamery, obrót świat -> kamera, nazwa).
    static func colmapTimes(_ D: String, _ cap: Capture) throws -> [(t: Double, C: V3, R: M3, name: String)] {
        let video = try JSONDecoder().decode(Frames.Video.self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json")))
        var time = [String: Double](); for f in video.frames { time[f.file] = f.time }
        let m = try Colmap.load("\(D)/colmap/model"), t0 = cap.frames[0].t
        return m.images.values.compactMap { im -> (Double, V3, M3, String)? in
            guard let tt = time[im.name] else { return nil }
            let R = Colmap.Model.rot(im.q)
            return (t0 + tt, scale(mv(tr(R), im.t), -1), R, im.name)
        }.sorted { $0.0 < $1.0 }
    }

    /// Najbliższa klatka nagrania w czasie (do 25 ms).
    static func nearest(_ fr: [CapFrame], _ t: Double) -> CapFrame? {
        var lo = 0, hi = fr.count - 1
        while lo < hi { let m = (lo + hi) / 2; if fr[m].t < t { lo = m + 1 } else { hi = m } }
        let c = [lo - 1, lo].filter { $0 >= 0 && $0 < fr.count }.min { abs(fr[$0].t - t) < abs(fr[$1].t - t) }
        return c.flatMap { abs(fr[$0].t - t) < 0.025 ? fr[$0] : nil }
    }

    // MARK: LiDAR

    struct DepthFrame { let t: Double; let w: Int; let h: Int; let K: [Float]; let off: Int }

    static func depthIndex(_ data: Data) -> [DepthFrame] {
        guard data.count > 8, String(decoding: data[0..<4], as: UTF8.self) == "LIDR" else { return [] }
        var o = 8, out = [DepthFrame]()
        data.withUnsafeBytes { b in
            while o + 60 <= data.count {
                let t = b.loadUnaligned(fromByteOffset: o, as: Double.self)
                let w = Int(b.loadUnaligned(fromByteOffset: o + 8, as: Int32.self)), h = Int(b.loadUnaligned(fromByteOffset: o + 12, as: Int32.self))
                let K = (0..<11).map { b.loadUnaligned(fromByteOffset: o + 16 + 4 * $0, as: Float.self) }
                guard w > 0, h > 0, o + 60 + w * h * 2 <= data.count else { break }
                out.append(DepthFrame(t: t, w: w, h: h, K: K, off: o + 60)); o += 60 + w * h * 2
            }
        }
        return out
    }

    /// Skala z LiDAR-u: punkt COLMAP obrazu (piksel, głębokość) -> promień kamery nagrania (intrinsics klatki) -> układ LiDAR-u (obrót
    /// z lidarToCamera; przesunięcie 1-2 cm pominięte) -> piksel mapy głębi; mediana po obrazach z median d_LiDAR / z_COLMAP.
    static func fromLiDAR(_ D: String, _ ims: [(t: Double, C: V3, R: M3, name: String)], _ cap: Capture) -> (Double, String)? {
        guard let data = FileManager.default.contents(atPath: "\(cap.dir)/depth.bin") else { return nil }
        let dfs = depthIndex(data)
        guard dfs.count >= 10 else { return nil }
        if let r = cap.rotation, r != 0 && r != 90 { return nil }                       // klatki Frames obrócone względem sensora (rzadkie)
        guard let video = try? JSONDecoder().decode(Frames.Video.self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))),
              let pts = try? JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/colmap/points_colmap.json"))),
              let rec = try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(cap.dir)/recording.json"))) as? [String: Any],
              let cw = rec["width"] as? Double, let ch = rec["height"] as? Double else { return nil }
        // obrót LiDAR -> kamera (kolumny macierzy 4×3; simd: kolumny po 4 liczby z wypełnieniem)
        var Rlc: M3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        if let e = cap.lidarToCam, e.count == 16 || e.count == 12 {
            let st = e.count == 16 ? 4 : 3
            Rlc = (0..<3).map { r in (0..<3).map { c in e[c * st + r] } }
        }
        let Rcl = tr(Rlc), r0 = Double(video.valid_rows[0]), r1 = Double(video.valid_rows[1]), W = Double(video.width)
        // klatki bez intrinsics (iOS ich nie dał): kalibracja COLMAP-a (f, cx, cy w pikselach klatek) przeliczona na piksele nagrania
        var Kc: [Double]? = nil
        if let c = (try? Colmap.load("\(D)/colmap/model"))?.cameras.values.first {
            let f = c.params[0], cx = c.params[1], cy = c.params[2]
            Kc = [f * cw / W, f * ch / (r1 - r0), cx * cw / W, (cy - r0) * ch / (r1 - r0)]
        }
        var per = [Double](), fromColmap = 0
        for im in ims {
            guard let p = pts[im.name], p.count >= 30, let f = nearest(cap.frames, im.t), let K = f.K ?? Kc else { continue }
            if f.K == nil { fromColmap += 1 }
            guard let df = dfs.min(by: { abs($0.t - im.t) < abs($1.t - im.t) }), abs(df.t - im.t) < 0.04 else { continue }
            let sx = Double(df.w) / Double(df.K[9]), sy = Double(df.h) / Double(df.K[10])
            let fxl = Double(df.K[0]) * sx, fyl = Double(df.K[4]) * sy, cxl = Double(df.K[6]) * sx, cyl = Double(df.K[7]) * sy
            var r = [Double]()
            data.withUnsafeBytes { b in
                for q in p {
                    let x = q[0] * cw / W, y = (q[1] - r0) * ch / (r1 - r0)
                    let Xc = [(x - K[2]) / K[0] * q[2], (y - K[3]) / K[1] * q[2], q[2]], Xl = mv(Rcl, Xc)
                    guard Xl[2] > 0 else { continue }
                    let u = Int(fxl * Xl[0] / Xl[2] + cxl), v = Int(fyl * Xl[1] / Xl[2] + cyl)
                    guard u >= 0, v >= 0, u < df.w, v < df.h else { continue }
                    let d = Double(Float(b.loadUnaligned(fromByteOffset: df.off + 2 * (v * df.w + u), as: Float16.self)))
                    if d > 0.1 && d < 6 { r.append(d / Xl[2]) }
                }
            }
            if r.count >= 20 { per.append(median(r)) }
        }
        guard per.count >= 10 else { return nil }
        let s = per.sorted(), med = median(per)
        return (med, String(format: "LiDAR: %d obrazów (%d klatek głębi), stosunek p10/p50/p90 %.4f/%.4f/%.4f", per.count, dfs.count,
                            s[s.count / 10], med, s[s.count * 9 / 10])
                + (fromColmap > 0 ? ", kalibracja COLMAP-a" : "") + (cap.lidarToCam == nil ? ", bez obrotu LiDAR -> kamera" : ""))
    }

    // MARK: IMU

    /// Skala z IMU. Obrót telefon -> kamera R_cd z żyroskopu (prędkości kątowe kamer COLMAP między sąsiednimi obrazami kontra średni
    /// odczyt żyroskopu, Kabsch, oba znaki). Potem trójki obrazów (i, j, k) odległe o ~T: druga różnica położeń COLMAP
    /// x = (C_k - C_j)/Δ₂ - (C_j - C_i)/Δ₁ [jedn./s] = (1/s)·∫ w(τ) a_świat(τ) dτ, w = (τ - t_i)/Δ₁ na lewo, (t_k - τ)/Δ₂ na prawo,
    /// a_świat = R(τ)ᵀ R_cd (b - a_tel) · g (userAcceleration z CoreMotion ma znak przeciwny do przyspieszenia: sprawdzone 10.11
    /// na nagraniu z LiDAR-em - z a_tel wprost skala wychodziła -0,996 skali z LiDAR-u, R² 0,92, i była po cichu odrzucana). Niewiadome: s i stały błąd akcelerometru b (układ telefonu): najmniejsze kwadraty,
    /// 2 przejścia z odrzuceniem odstających. Wynik tylko przy R² >= 0,5 i >= 30 trójkach.
    static func fromIMU(_ ims: [(t: Double, C: V3, R: M3, name: String)], _ cap: Capture) -> (Double, String)? {
        guard let d = FileManager.default.contents(atPath: "\(cap.dir)/motion.json"),
              let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let sm = j["samples"] as? [[Double]], sm.count > 500 else { return nil }
        let ts = sm.map { $0[0] }, G = 9.80665
        func range(_ a: Double, _ b: Double) -> Range<Int> {
            func lb(_ x: Double) -> Int { var lo = 0, hi = ts.count; while lo < hi { let m = (lo + hi) / 2; if ts[m] < x { lo = m + 1 } else { hi = m } }; return lo }
            return lb(a)..<lb(b)
        }
        // 1. R_cd z żyroskopu
        var best: (M3, Double)? = nil
        for sign in [1.0, -1.0] {
            var H = [Double](repeating: 0, count: 9), pairs = [(V3, V3)]()
            for n in 0..<(ims.count - 1) {
                let a = ims[n], b = ims[n + 1], dt = b.t - a.t
                guard dt > 0.05 && dt < 0.5 else { continue }
                let Q = mm(b.R, tr(a.R)), c = max(-1, min(1, (Q[0][0] + Q[1][1] + Q[2][2] - 1) / 2)), ang = acos(c)
                guard ang > 0.02 && ang < 1.0 else { continue }
                let ax = scale([Q[2][1] - Q[1][2], Q[0][2] - Q[2][0], Q[1][0] - Q[0][1]], 1 / (2 * sin(ang)))
                let wc = scale(ax, -sign * ang / dt)
                let rr = range(a.t, b.t); guard rr.count >= 3 else { continue }
                var wd: V3 = [0, 0, 0]; for k in rr { wd = add(wd, [sm[k][7], sm[k][8], sm[k][9]]) }; wd = scale(wd, 1 / Double(rr.count))
                pairs.append((wc, wd))
                for r in 0..<3 { for q in 0..<3 { H[3 * r + q] += wc[r] * wd[q] } }
            }
            guard pairs.count >= 20 else { continue }
            let (U, _, V) = Geom.svd3(H), Vt = Geom.tr(V)
            var D: Geom.M3 = Geom.I3; if Geom.det(Geom.mul(U, Vt)) < 0 { D[8] = -1 }
            let Rf = Geom.mul(Geom.mul(U, D), Vt), R: M3 = [[Rf[0], Rf[1], Rf[2]], [Rf[3], Rf[4], Rf[5]], [Rf[6], Rf[7], Rf[8]]]
            let res = median(pairs.map { norm(sub($0.0, mv(R, $0.1))) / max(norm($0.0), 1e-6) })
            if best == nil || res < best!.1 { best = (R, res) }
        }
        guard let (Rcd, gres) = best, gres < 0.3 else { return nil }
        // 2. trójki
        var rows = [([Double], Double)]()                                     // (współczynniki [x, M wiersz], y) po składowych
        var nTrip = 0
        for jn in 0..<ims.count {
            let tj = ims[jn].t
            for T in [0.6, 0.9] {
                guard let i = ims.indices.min(by: { abs(ims[$0].t - (tj - T)) < abs(ims[$1].t - (tj - T)) }),
                      let k = ims.indices.min(by: { abs(ims[$0].t - (tj + T)) < abs(ims[$1].t - (tj + T)) }) else { continue }
                let d1 = tj - ims[i].t, d2 = ims[k].t - tj
                guard abs(d1 - T) < 0.15, abs(d2 - T) < 0.15, d1 > 0.3, d2 > 0.3 else { continue }
                let x = sub(scale(sub(ims[k].C, ims[jn].C), 1 / d2), scale(sub(ims[jn].C, ims[i].C), 1 / d1))
                var y: V3 = [0, 0, 0], M: M3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
                let rr = range(ims[i].t, ims[k].t); guard rr.count > 20 else { continue }
                var near = i
                for q in rr {
                    let t = ts[q], dt = q + 1 < ts.count ? min(ts[q + 1] - t, 0.05) : 0.01
                    while near + 1 <= k && abs(ims[near + 1].t - t) < abs(ims[near].t - t) { near += 1 }
                    let w = t < tj ? (t - ims[i].t) / d1 : (ims[k].t - t) / d2
                    let Rwd = mm(tr(ims[near].R), Rcd)                                    // telefon -> świat COLMAP
                    y = add(y, scale(mv(Rwd, [sm[q][1], sm[q][2], sm[q][3]]), -G * w * dt))
                    for r in 0..<3 { for c in 0..<3 { M[r][c] += Rwd[r][c] * G * w * dt } }
                }
                nTrip += 1
                for r in 0..<3 { rows.append(([x[r], -M[r][0], -M[r][1], -M[r][2]], y[r])) }   // s·x - M·b = y
            }
        }
        guard nTrip >= 30 else { return nil }
        func solve(_ rs: [([Double], Double)]) -> [Double]? {
            var A = [[Double]](repeating: [Double](repeating: 0, count: 5), count: 4)
            for (a, y) in rs { for r in 0..<4 { for c in 0..<4 { A[r][c] += a[r] * a[c] }; A[r][4] += a[r] * y } }
            for c in 0..<4 {
                guard let p = (c..<4).max(by: { abs(A[$0][c]) < abs(A[$1][c]) }), abs(A[p][c]) > 1e-12 else { return nil }
                A.swapAt(c, p)
                for r in 0..<4 where r != c { let f = A[r][c] / A[c][c]; for q in c..<5 { A[r][q] -= f * A[c][q] } }
            }
            return (0..<4).map { A[$0][4] / A[$0][$0] }
        }
        guard var sol = solve(rows) else { return nil }
        for _ in 0..<2 {                                                       // odrzucenie odstających (3 × mediana |reszty|)
            let res = rows.map { abs(zip($0.0, sol).map(*).reduce(0, +) - $0.1) }, lim = 3 * median(res)
            guard let s2 = solve(zip(rows, res).filter { $0.1 <= lim }.map { $0.0 }) else { break }
            sol = s2
        }
        let res = rows.map { zip($0.0, sol).map(*).reduce(0, +) - $0.1 }, yy = rows.map { $0.1 * $0.1 }.reduce(0, +)
        let r2 = 1 - res.map { $0 * $0 }.reduce(0, +) / max(yy, 1e-12)
        let s = sol[0]
        let note = String(format: "IMU: %d trójek, R² %.2f, błąd żyroskop/COLMAP %.2f, stały błąd akcelerometru %.3f %.3f %.3f g",
                          nTrip, r2, gres, sol[1], sol[2], sol[3])
        guard s > 0 else { print(String(format: "skala imu: ujemna (%.4f), pominięta; ", s) + note); return nil }
        return r2 >= 0.5 ? (s, note) : (-s, note)                              // ujemna: niepewna (tylko do logu)
    }

    /// Wszystkie źródła z nagrania; zwraca wybraną skalę (pierwsza pewna w kolejności LiDAR, IMU) albo nil.
    static func fromRecording(_ D: String) -> (Double, String, [String: Any])? {
        guard let cap = capture(D), let ims = try? colmapTimes(D, cap), ims.count >= 20 else { return nil }
        var all = [String: Any](), pick: (Double, String)? = nil
        for (name, f) in [("lidar", { fromLiDAR(D, ims, cap) }), ("imu", { fromIMU(ims, cap) })] as [(String, () -> (Double, String)?)] {
            guard let (s, note) = f() else { continue }
            print("skala \(name): " + (s > 0 ? String(format: "%.4f m/jedn.", s) : String(format: "%.4f m/jedn. (niepewna, pominięta)", -s)) + "; " + note)
            all[name] = ["scale": abs(s), "ok": s > 0, "note": note]
            if pick == nil && s > 0 { pick = (s, name) }
        }
        return pick.map { ($0.0, $0.1, all) }
    }
}
