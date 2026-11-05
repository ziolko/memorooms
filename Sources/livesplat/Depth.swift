// Krok 7 (stage3/steps/s07_depth.py): głębia klatek = punkty COLMAP tam, gdzie są, a Depth Anything 3 (CoreML, swift/convert/da3.py;
// wielowidokowo ze znanymi pozami i obiektywem) w lukach między nimi. Grupy po 2·VIEWS+1 klatek z łańcucha co GAP klatek; z każdej grupy
// zapisywane KEEP środkowe. Wejście jak w api.inference: tex 640×480 -> 504×378 (jak cv2 INTER_AREA), normalizacja ImageNet, K
// przeskalowane, pozy względem pierwszego widoku z medianą odległości 1; głębia sieci dzielona przez skalę Umeyamy (przewidziane pozy
// vs podane), w górę do 640×480 (jak cv2 INTER_LINEAR). Poprawka gładką mapą log(z_punkt / z_DA3) (rozmycie Gaussa SIGMA px, punkty
// odstające > OUTLIER w log pomijane, bez punktów w okolicy - mediana klatki).
// Zapis <D>/session/depth/da3p/<klatka>.bin: uint16 mm (640×480) + bajt źródła (2 = klatka z punktami, 1 = sam DA3, 0 = brak).
import Accelerate
import CoreML
import Foundation

enum Depth {
    static let VIEWS = 2, GAP = 6, KEEP = 3, PW = 504, PH = 378
    static let SIGMA = 25.0, OUTLIER = 0.3, MIN_PTS = 20

    /// Grupy klatek jak w Pythonie: (kolejność grupy: środek, potem sąsiedzi naprzemiennie, [(klatka, pozycja w grupie)]).
    static func groups(_ N: Int) -> [([Int], [(Int, Int)])] {
        let G = 2 * VIEWS + 1; var jobs = [([Int], [(Int, Int)])]()
        for c0 in 0..<GAP {
            let ch = Array(stride(from: c0, to: N, by: GAP)); if ch.isEmpty { continue }
            var starts = ch.count <= G ? [0] : Array(stride(from: 0, through: ch.count - G, by: KEEP))
            if ch.count > G && starts.last! != ch.count - G { starts.append(ch.count - G) }
            var best = [Int: (Int, Int)]()
            for (si, s0) in starts.enumerated() {
                let w = Array(ch[s0..<min(ch.count, s0 + G)])
                for (p, k) in w.enumerated() { let sc = min(p, w.count - 1 - p); if best[k] == nil || sc > best[k]!.0 { best[k] = (sc, si) } }
            }
            for (si, s0) in starts.enumerated() {
                let w = Array(ch[s0..<min(ch.count, s0 + G)]); let outs = w.filter { best[$0]!.1 == si }
                if outs.isEmpty { continue }
                let c = w.count / 2; var g = [w[c]]
                for i in stride(from: 1, through: c, by: 1) { for s in [-1, 1] where c + s * i >= 0 && c + s * i < w.count { g.append(w[c + s * i]) } }
                jobs.append((g, outs.map { ($0, g.firstIndex(of: $0)!) }))
            }
        }
        return jobs
    }

    /// Zmniejszenie uśrednianiem powierzchni (cv2.INTER_AREA przy skali niecałkowitej), uint8, wynik zaokrąglony.
    static func resizeArea(_ im: Image8, _ ow: Int, _ oh: Int) -> Image8 {
        func tab(_ ssize: Int, _ dsize: Int) -> [[(Int, Float)]] {
            let scale = Double(ssize) / Double(dsize)
            return (0..<dsize).map { dx in
                let fsx1 = Double(dx) * scale, fsx2 = fsx1 + scale, cell = min(scale, Double(ssize) - fsx1)
                let sx1 = Int(ceil(fsx1)), sx2 = Int(floor(fsx2)); var t = [(Int, Float)]()
                if Double(sx1) - fsx1 > 1e-3 { t.append((sx1 - 1, Float((Double(sx1) - fsx1) / cell))) }
                for sx in sx1..<max(sx1, sx2) { t.append((sx, Float(1 / cell))) }
                if fsx2 - Double(sx2) > 1e-3 && sx2 < ssize { t.append((sx2, Float(min(min(fsx2 - Double(sx2), 1), cell) / cell))) }
                return t
            }
        }
        let xt = tab(im.w, ow), yt = tab(im.h, oh), c = im.c; var o = Image8(w: ow, h: oh, c: c)
        var buf = [Float](repeating: 0, count: ow * c)
        for dy in 0..<oh {
            var sum = [Float](repeating: 0, count: ow * c)
            for (sy, beta) in yt[dy] {
                for i in 0..<(ow * c) { buf[i] = 0 }
                for dx in 0..<ow { for (sx, a) in xt[dx] { for ch in 0..<c { buf[dx * c + ch] += Float(im.px[(sy * im.w + sx) * c + ch]) * a } } }
                for i in 0..<(ow * c) { sum[i] += beta * buf[i] }
            }
            for i in 0..<(ow * c) { o.px[dy * ow * c + i] = UInt8(max(0, min(255, sum[i].rounded(.toNearestOrEven)))) }
        }
        return o
    }

    /// Powiększenie dwuliniowe mapy Float (cv2.INTER_LINEAR: środki pikseli, brzeg = ostatni piksel).
    static func resizeLinear(_ z: [Float], _ w: Int, _ h: Int, _ ow: Int, _ oh: Int) -> [Float] {
        func tab(_ s: Int, _ d: Int) -> [(Int, Float)] {
            let sc = Double(s) / Double(d)
            return (0..<d).map { x in
                var f = Float((Double(x) + 0.5) * sc - 0.5); var i = Int(floor(f)); f -= Float(i)
                if i < 0 { i = 0; f = 0 }
                if i >= s - 1 { i = s - 1; f = 0 }
                return (i, f)
            }
        }
        let xt = tab(w, ow), yt = tab(h, oh); var o = [Float](repeating: 0, count: ow * oh)
        var r0 = [Float](repeating: 0, count: ow), r1 = [Float](repeating: 0, count: ow)
        for y in 0..<oh {
            let (sy, fy) = yt[y], sy1 = min(sy + 1, h - 1)
            for x in 0..<ow {
                let (sx, fx) = xt[x], sx1 = min(sx + 1, w - 1)
                r0[x] = z[sy * w + sx] * (1 - fx) + z[sy * w + sx1] * fx; r1[x] = z[sy1 * w + sx] * (1 - fx) + z[sy1 * w + sx1] * fx
            }
            for x in 0..<ow { o[y * ow + x] = r0[x] * (1 - fy) + r1[x] * fy }
        }
        return o
    }

    /// Rozmycie Gaussa jak cv2.GaussianBlur(ksize 0, sigma): jądro 2·round(4σ)+1, brzeg odbity bez powtórzenia (BORDER_REFLECT_101).
    static func gaussBlur(_ a: [Float], _ w: Int, _ h: Int, _ sigma: Double) -> [Float] {
        let ks = Int((sigma * 8 + 1).rounded()) | 1, r = ks / 2
        var k = (0..<ks).map { exp(-Double(($0 - r) * ($0 - r)) / (2 * sigma * sigma)) }; let s = k.reduce(0, +); k = k.map { $0 / s }
        let kf = k.map { Float($0) }
        func pass(_ x: [Float], _ w: Int, _ h: Int) -> [Float] {                // w poziomie, wynik transponowany (h × w -> w × h)
            var out = [Float](repeating: 0, count: w * h); var row = [Float](repeating: 0, count: w + 2 * r); var res = [Float](repeating: 0, count: w)
            for y in 0..<h {
                for i in 0..<(w + 2 * r) { var j = i - r; while j < 0 || j >= w { j = j < 0 ? -j : 2 * w - 2 - j }; row[i] = x[y * w + j] }
                vDSP_conv(row, 1, kf, 1, &res, 1, vDSP_Length(w), vDSP_Length(ks))
                for xx in 0..<w { out[xx * h + y] = res[xx] }
            }
            return out
        }
        return pass(pass(a, w, h), h, w)
    }

    /// Głębia DA3 (H×W) złożona z punktami (u, v, z): (głębia, zgodność z punktami albo nil przy < MIN_PTS punktów).
    static func fuse(_ z: [Float], _ W: Int, _ H: Int, _ pts: [[Double]]) -> ([Float], Double?) {
        var u = [Int](), v = [Int](), zp = [Double](), lr = [Double]()
        for p in pts {
            let ui = min(max(Int(p[0]), 0), W - 1), vi = min(max(Int(p[1]), 0), H - 1), zz = z[vi * W + ui]
            if p[2] > 0 && zz > 0 { u.append(ui); v.append(vi); zp.append(p[2]); lr.append(log(p[2] / Double(zz))) }
        }
        if lr.count < MIN_PTS { return (z, nil) }
        let med = median(lr); let ok = lr.map { abs($0 - med) < OUTLIER }
        var num = [Float](repeating: 0, count: W * H), den = [Float](repeating: 0, count: W * H)
        for i in 0..<lr.count where ok[i] { num[v[i] * W + u[i]] += Float(lr[i]); den[v[i] * W + u[i]] += 1 }
        num = gaussBlur(num, W, H, SIGMA); den = gaussBlur(den, W, H, SIGMA)
        let g = Float(median((0..<lr.count).filter { ok[$0] }.map { lr[$0] }))
        var zf = [Float](repeating: 0, count: W * H)
        for i in 0..<(W * H) where z[i] > 0 { zf[i] = z[i] * exp(den[i] > 1e-4 ? (num[i] + g * 1e-4) / (den[i] + 1e-4) : g) }
        let fit = median((0..<lr.count).filter { ok[$0] }.map { abs(Double(zf[v[$0] * W + u[$0]]) / zp[$0] - 1) })
        return (zf, fit)
    }

    /// Skala Umeyamy (evo, z korektą skali): przesunięcia podane (est) -> przewidziane (ref).
    static func umeyamaScale(_ est: [V3], _ ref: [V3]) -> Double {
        let n = Double(est.count)
        var me: V3 = [0, 0, 0], mr: V3 = [0, 0, 0]
        for i in 0..<est.count { me = add(me, est[i]); mr = add(mr, ref[i]) }
        me = scale(me, 1 / n); mr = scale(mr, 1 / n)
        var sig = 0.0, C: M3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        for i in 0..<est.count {
            let a = sub(est[i], me), b = sub(ref[i], mr); sig += dot(a, a) / n
            for r in 0..<3 { for c in 0..<3 { C[r][c] += b[r] * a[c] / n } }
        }
        let sv = eigSym(mm(tr(C), C)).vals.map { max($0, 0).squareRoot() }      // wartości osobliwe rosnąco
        let det = C[0][0] * (C[1][1] * C[2][2] - C[1][2] * C[2][1]) - C[0][1] * (C[1][0] * C[2][2] - C[1][2] * C[2][0]) + C[0][2] * (C[1][0] * C[2][1] - C[1][1] * C[2][0])
        return (sv[2] + sv[1] + (det < 0 ? -sv[0] : sv[0])) / sig
    }

    /// Wynik CoreML jako [Float] w kolejności wierszowej (Float16 albo Float32, z uwzględnieniem rozstawu w pamięci).
    static func floats(_ a: MLMultiArray) -> [Float] {
        let shp = a.shape.map { $0.intValue }, st = a.strides.map { $0.intValue }, n = shp.reduce(1, *)
        var out = [Float](repeating: 0, count: n); var id = [Int](repeating: 0, count: shp.count)
        a.withUnsafeBytes { b in
            for i in 0..<n {
                var off = 0; for d in 0..<shp.count { off += id[d] * st[d] }
                out[i] = a.dataType == .float16 ? Float(b.load(fromByteOffset: 2 * off, as: Float16.self)) : b.load(fromByteOffset: 4 * off, as: Float.self)
                var d = shp.count - 1; while d >= 0 { id[d] += 1; if id[d] < shp[d] { break }; id[d] = 0; d -= 1 }
            }
        }
        return out
    }

    static func inv44(_ m: [Double]) -> [Double] {                             // odwrotność [R|t]
        let R: M3 = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]], Rt = tr(R), t = scale(mv(Rt, [m[3], m[7], m[11]]), -1)
        return [Rt[0][0], Rt[0][1], Rt[0][2], t[0], Rt[1][0], Rt[1][1], Rt[1][2], t[1], Rt[2][0], Rt[2][1], Rt[2][2], t[2], 0, 0, 0, 1]
    }

    static func mul44(_ a: [Double], _ b: [Double]) -> [Double] {
        var o = [Double](repeating: 0, count: 16)
        for i in 0..<4 { for j in 0..<4 { var s = 0.0; for k in 0..<4 { s += a[4 * i + k] * b[4 * k + j] }; o[4 * i + j] = s } }
        return o
    }

    static func run(D: String) throws {
        // pomiary (LSP_DEPTH_*): JOBS - tylko pierwsze grupy, OUT - katalog wyników, UNITS gpu|all|ane - urządzenia CoreML, PREFETCH=1 -
        // wejście następnej grupy przygotowywane w trakcie liczenia bieżącej
        let env = ProcessInfo.processInfo.environment
        let Se = "\(D)/session", O = env["LSP_DEPTH_OUT"] ?? "\(Se)/depth/da3p", t0 = Date()
        let idx = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: "\(Se)/index.json")))
        let PTS = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: "\(Se)/points.json")))
        let ims = idx.images, N = ims.count, W = idx.tex[0], H = idx.tex[1]
        try FileManager.default.createDirectory(atPath: O, withIntermediateDirectories: true)
        let units: MLComputeUnits = ["all": .all, "ane": .cpuAndNeuralEngine][env["LSP_DEPTH_UNITS"] ?? ""] ?? .cpuAndGPU
        let tl = Date(); let model = try Masks.loadModel("DA3", units: units); let S = 2 * VIEWS + 1
        print(String(format: "model DA3: %.1f s (urządzenia %@)", Date().timeIntervalSince(tl), env["LSP_DEPTH_UNITS"] ?? "gpu"))
        let prefetch = env["LSP_DEPTH_PREFETCH"] == "1"
        // zestawy wejść (2 przy wyprzedzaniu: jeden liczony, drugi przygotowywany)
        let sets = try (0..<(prefetch ? 2 : 1)).map { _ in
            (try MLMultiArray(shape: [1, NSNumber(value: S), 3, NSNumber(value: PH), NSNumber(value: PW)], dataType: .float32),
             try MLMultiArray(shape: [1, NSNumber(value: S), 4, 4], dataType: .float32), try MLMultiArray(shape: [1, NSNumber(value: S), 3, 3], dataType: .float32))
        }
        let mean: [Float] = [0.485, 0.456, 0.406], std: [Float] = [0.229, 0.224, 0.225]
        let sx = Float(PW) / Float(W), sy = Float(PH) / Float(H)
        let K = idx.K.map { Float($0) }
        var stats = [(Int, Double?)](); var jobs = groups(N); var done = 0
        if let n = env["LSP_DEPTH_JOBS"].flatMap(Int.init) { jobs = Array(jobs.prefix(n)) }
        let wq = DispatchQueue(label: "zapis", attributes: .concurrent), wg = DispatchGroup(), lock = NSLock()
        /// wejście grupy j do zestawu: obrazy, pozy, obiektyw; zwraca pozy świat -> kamera
        func prep(_ j: Int, _ set: (MLMultiArray, MLMultiArray, MLMultiArray)) throws -> [[Double]] {
            // grupa krótsza niż S widoków (krótki film: łańcuch klatek < 2·VIEWS+1) - dopełniona powtórzeniem jej klatek (wejście sieci ma stałe S);
            // zapisywane tylko prawdziwe pozycje (outs)
            let g0 = jobs[j].0, grp = (0..<S).map { g0[$0 % g0.count] }, (x, ex, ix) = set
            let xp = x.dataPointer.assumingMemoryBound(to: Float.self), ep = ex.dataPointer.assumingMemoryBound(to: Float.self), ipt = ix.dataPointer.assumingMemoryBound(to: Float.self)
            var w2c = [[Double]]()
            for (v, k) in grp.enumerated() {
                let im = resizeArea(try Image8.read("\(Se)/tex/\(ims[k].name)"), PW, PH), base = v * 3 * PH * PW
                for i in 0..<(PH * PW) { for c in 0..<3 { xp[base + c * PH * PW + i] = (Float(im.px[3 * i + 2 - c]) / 255 - mean[c]) / std[c] } }
                w2c.append(inv44(ims[k].c2w).map { Double(Float($0)) })           // jak np.linalg.inv(...).astype(float32)
                let kk: [Float] = [K[0] * sx, 0, K[2] * sx, 0, K[1] * sy, K[3] * sy, 0, 0, 1]
                for i in 0..<9 { ipt[v * 9 + i] = kk[i] }
            }
            // pozy względem pierwszego widoku, mediana odległości od niego = 1 (torch.median: dolna)
            let ref = inv44(w2c[0]); var nrm = w2c.map { mul44($0, ref) }
            let dists = nrm.map { m -> Double in let c = inv44(m); return norm([c[3], c[7], c[11]]) }.sorted()
            let md = max(dists[(dists.count - 1) / 2], 0.1)
            for v in 0..<S { for r in 0..<3 { nrm[v][4 * r + 3] /= md }; for i in 0..<16 { ep[v * 16 + i] = Float(nrm[v][i]) } }
            return w2c
        }
        let pq = DispatchQueue(label: "wejście DA3"); var next: [[Double]]? = nil, nextErr: Error? = nil; let pg = DispatchGroup()
        var tPrep = 0.0, tPred = 0.0
        for (j, (_, outs)) in jobs.enumerated() {
            let set = sets[j % sets.count]; var w2c: [[Double]]
            let tp0 = Date()
            if prefetch {
                if j == 0 { next = try autoreleasepool { try prep(0, set) } } else { pg.wait(); if let e = nextErr { throw e } }
                w2c = next!
                if j + 1 < jobs.count {
                    let s2 = sets[(j + 1) % sets.count]; pg.enter()
                    pq.async { autoreleasepool { do { next = try prep(j + 1, s2) } catch { nextErr = error } }; pg.leave() }
                }
            } else { w2c = try autoreleasepool { try prep(j, set) } }
            let tq0 = Date(); tPrep += tq0.timeIntervalSince(tp0)
            let (pp, dpt): ([Float], [Float]) = try autoreleasepool {             // wynik sieci (IOSurface) zwalniany od razu, nie na końcu procesu
                let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["images": set.0, "extrinsics": set.1, "intrinsics": set.2]))
                return (floats(out.featureValue(for: "pred_extrinsics")!.multiArrayValue!), floats(out.featureValue(for: "depth")!.multiArrayValue!))
            }
            tPred += Date().timeIntervalSince(tq0)
            // skala: położenia kamer podanych (est) do przewidzianych (ref)
            let est = w2c.map { m -> V3 in let c = inv44(m); return [c[3], c[7], c[11]] }
            let pr = (0..<S).map { v -> V3 in let m = (0..<12).map { Double(pp[v * 12 + $0]) } + [0, 0, 0, 1]; let c = inv44(m); return [c[3], c[7], c[11]] }
            let s = Float(umeyamaScale(est, pr))
            for (r, pi) in outs {
                let d = (0..<(PH * PW)).map { dpt[pi * PH * PW + $0] / s }
                let name = ims[r].name, pts = PTS[name] ?? []
                wg.enter()
                wq.async {
                    defer { wg.leave() }
                    let dz = resizeLinear(d, PW, PH, W, H)
                    let (zo0, fit) = pts.isEmpty ? (dz, nil) : fuse(dz, W, H, pts)
                    let mk = (try? Image8.read("\(Se)/masks/\(name.dropLast(4)).png", channels: 1))?.px ?? [UInt8](repeating: 255, count: W * H)
                    var outd = Data(count: W * H * 3)
                    outd.withUnsafeMutableBytes { b in
                        let zp = b.bindMemory(to: UInt16.self), cf = b.baseAddress!.advanced(by: W * H * 2).assumingMemoryBound(to: UInt8.self)
                        for i in 0..<(W * H) {
                            let zo = mk[i] > 0 ? zo0[i] : 0
                            zp[i] = UInt16(max(0, min(65535, zo * 1000))); cf[i] = zo > 0 ? (fit != nil ? 2 : 1) : 0
                        }
                    }
                    try? outd.write(to: URL(fileURLWithPath: "\(O)/\(name.dropLast(4)).bin"))
                    lock.lock(); stats.append((pts.count, fit)); lock.unlock()
                }
                done += 1
            }
            Progress.report(Double(j + 1) / Double(jobs.count))
            if j % 50 == 0 { print(String(format: "%d/%d: grup %d/%d; %.0f s", done, N, j + 1, jobs.count, Date().timeIntervalSince(t0))) }
        }
        wg.wait()
        print(String(format: "czas: wejście (czekanie) %.1f s, sieć %.1f s, grup %d", tPrep, tPred, jobs.count))
        let fits = stats.compactMap { $0.1 }
        print(String(format: "GOTOWE: %d klatek -> %@; punktów na klatkę mediana %.0f, zgodność z punktami mediana %.1f%%, klatki bez punktów %.0f%%; %.0f s",
                     N, O, median(stats.map { Double($0.0) }), median(fits) * 100, Double(stats.count - fits.count) / Double(stats.count) * 100, Date().timeIntervalSince(t0)))
    }
}
