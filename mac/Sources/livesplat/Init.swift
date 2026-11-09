// Krok 10 (stage3/steps/s10_init.py): splat startowy („jedna powierzchnia” + dosiew dziur) ze spójnej głębi da3c, tylko dobre klatki.
// Odległości bezwzględne w PX = mediana głębi / fx (piksel przy medianie głębi) - bez zależności od skali sceny.
// 1. Prior: piksel pewny, gdy jego punkt 3D potwierdzają >= 2 z klatek ±6, ±12 (głębia sąsiada w 3 % + 1 PX) -> depth/prior/<n>.bin,
//    depth/prior_conf/<n>.png (alfa = udział potwierdzających) - cel kotwicy XYZ treningu.
// 2. Punkty: co STEP-ty pewny piksel, kostki VOX (2 PX) = średnia trafień (waga = liczba trafień); „z punktów”, gdy >= połowa trafień przy punkcie COLMAP.
// 3. Jedna powierzchnia: normalna kostki z sąsiadów (PCA), punkt przesunięty wzdłuż niej o ważoną medianę przesunięć sąsiadów w walcu
//    (promień SURF_R, ±SURF_A), znów kostki VOX; SURF_IT razy (paczki po 400 tys. punktów kolejno, jak w Pythonie).
// 5. Kolor: najbliższa klatka, potem średnia odporna ze wszystkich klatek, które widzą punkt (2 przejścia, drugie bez obserwacji > 12 %
//    jasności od średniej). 6. Gaussiany kuliste, sigma = 0.7·średnia odległość do 4 sąsiadów (0,2-3 VOX), krycie INIT_OP.
// 7. Dosiew (SEED_IT przejść, bez pikseli ramp krawędzi - ramps): piksele z kryciem < 0.5 w widokach z nagrania (głębia klatki, punkt
//    potwierdzony inną klatką - confirm)
//    i w widokach wirtualnych (kamery co VSTEP-ta obrócone o 90/180/270° i ±PITCH°): pierwszy punkt promienia potwierdzony głębią
//    >= CONF z NCAND najbliższych klatek. 8. Wycinanie po dosiewie (carveAll) -> splat/init.ply (trening usuwa go przed zapisem wyniku).
// Rachunki projekcji na GPU (Metal), sąsiedzi w siatce kubełków (Grid.swift zamiast cKDTree).
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

enum Init {
    static let STEP = 4, NEAR_FRAC = 0.5, SURF_KS = 48, SURF_IT = 2, INIT_OP: Float = 0.9
    /// Rozmiar kostki (m) i progi gęstości z nim związane (promienie jednej powierzchni 1,5 / 4 kostki, rozmiar gaussianów 0,2-3 kostki,
    /// siatka zajętości dosiewu): VOX_PX pikseli tekstury przy medianie głębi (mediana z / fx - bez zależności od skali); gdy kostek wyjdzie
    /// > INIT_MAX, kostka × √(nadmiar), raz. 5.11 (ultrawide 8 vs 6c, kostka 1 cm): połowa gaussianów, 2× krótszy trening, -0,1 dB.
    static let VOX_PX = 2.0, INIT_MAX = 4_000_000.0
    /// DMED: mediana głębi dobrych klatek; PX = DMED / fx - rozmiar piksela przy medianie głębi: jednostka wszystkich odległości bezwzględnych
    /// (tolerancje, progi skoków, bliska granica), żeby nic nie zależało od skali sceny (zgadywanej, 5.11 myliła się 1,9×).
    static var VOX = 0.01, DMED = 2.5, PX = 0.01
    static var SURF_R: Double { 1.5 * VOX }
    static var SURF_A: Double { 4 * VOX }
    static let SEED_IT = 2, SEED_STEP = 2, VSTEP = 10, CONF = 2, PITCH = 60.0, NCAND = 12, RES = 640
    static let C0: Float = 0.28209479177387814

    static var src: String { "#define PX \(Float(PX))f\n" + srcBody }
    static let srcBody = """
    #include <metal_stdlib>
    using namespace metal;
    // M: odwrotność c2w klatki (12, wierszami), K: fx, fy, cx, cy; z: głębia klatki (H×W)
    inline bool proj(float3 p, constant float* M, constant float* K, int W, int H, thread float& q, thread int& u, thread int& v) {
        float y0 = M[0] * p.x + M[1] * p.y + M[2] * p.z + M[3], y1 = M[4] * p.x + M[5] * p.y + M[6] * p.z + M[7];
        q = M[8] * p.x + M[9] * p.y + M[10] * p.z + M[11];
        u = int(K[0] * y0 / max(q, 1e-3f) + K[2]); v = int(K[1] * y1 / max(q, 1e-3f) + K[3]);
        return q > 10 * PX && u >= 0 && u < W && v >= 0 && v < H;
    }
    // głosy w przedziałach kierunku punkt -> kamera (24: ściana sześcianu × 2×2, ok. 45°), waga klatki w = dref / odległość;
    // na punkt i przedział: suma wag „przeciw” (q < 0.95·z - 2 PX), suma wag „za” (|q - z| < 5 %·z + 2 PX), największa waga (najbliższa
    // głosująca klatka). Jeden wątek na punkt, klatki kolejnymi wywołaniami.
    kernel void carve(device const float* P [[buffer(0)]], constant float* M [[buffer(1)]], constant float* K [[buffer(2)]],
                      device const float* z [[buffer(3)]], device half* vw [[buffer(4)]], device half* sw [[buffer(5)]], device half* mw [[buffer(6)]],
                      constant int& W [[buffer(7)]], constant int& H [[buffer(8)]], constant float& dref [[buffer(9)]],
                      uint i [[thread_position_in_grid]]) {
        float3 p = float3(P[3 * i], P[3 * i + 1], P[3 * i + 2]);
        float q; int u, v; if (!proj(p, M, K, W, H, q, u, v)) return;
        float zz = z[v * W + u]; if (zz <= 0) return;
        bool vi = q < zz * 0.95f - 2 * PX, su = fabs(q - zz) < 0.05f * zz + 2 * PX; if (!vi && !su) return;
        float3 t = float3(M[3], M[7], M[11]);
        float3 c = -float3(M[0] * t.x + M[4] * t.y + M[8] * t.z, M[1] * t.x + M[5] * t.y + M[9] * t.z, M[2] * t.x + M[6] * t.y + M[10] * t.z);
        float3 d = c - p, a = abs(d);
        int ax = a.x >= a.y && a.x >= a.z ? 0 : (a.y >= a.z ? 1 : 2);
        float s0 = ax == 0 ? d.y : d.x, s1 = ax == 2 ? d.y : d.z;
        uint b = 24 * i + uint(ax * 8 + (d[ax] > 0 ? 4 : 0) + (s0 > 0 ? 1 : 0) + (s1 > 0 ? 2 : 0));
        float w = dref / q;
        if (vi) vw[b] = half(float(vw[b]) + w); else sw[b] = half(float(sw[b]) + w);
        mw[b] = half(max(float(mw[b]), w));
    }
    // potwierdzenie dosiewu: punkt zgadza się (±5 % + 2 PX) z głębią co najmniej jednej klatki widzącej go
    // pod kątem >= cosmax od klatki źródłowej (C0: środek kamery źródłowej) i bez skoku głębi w swoim pikselu (jp); Ms: odwrotności c2w
    // wszystkich klatek, z: ich głębie (H×W)
    kernel void confirm(device const float* P [[buffer(0)]], device const float* C0 [[buffer(1)]], device const float* Ms [[buffer(2)]],
                        constant float* K [[buffer(3)]], device const float* z [[buffer(4)]], constant int& nf [[buffer(5)]],
                        constant int& W [[buffer(6)]], constant int& H [[buffer(7)]], constant float& cosmax [[buffer(8)]],
                        device uchar* ok [[buffer(9)]], device const uchar* jp [[buffer(10)]], uint i [[thread_position_in_grid]]) {
        float3 p = float3(P[3 * i], P[3 * i + 1], P[3 * i + 2]), r0 = normalize(float3(C0[3 * i], C0[3 * i + 1], C0[3 * i + 2]) - p);
        for (int f = 0; f < nf; f++) {
            device const float* Mf = Ms + 12 * f;
            float y0 = Mf[0] * p.x + Mf[1] * p.y + Mf[2] * p.z + Mf[3], y1 = Mf[4] * p.x + Mf[5] * p.y + Mf[6] * p.z + Mf[7];
            float q = Mf[8] * p.x + Mf[9] * p.y + Mf[10] * p.z + Mf[11]; if (q <= 10 * PX) continue;
            int u = int(K[0] * y0 / q + K[2]), v = int(K[1] * y1 / q + K[3]); if (u < 0 || u >= W || v < 0 || v >= H) continue;
            float3 t = float3(Mf[3], Mf[7], Mf[11]);
            float3 c = -float3(Mf[0] * t.x + Mf[4] * t.y + Mf[8] * t.z, Mf[1] * t.x + Mf[5] * t.y + Mf[9] * t.z, Mf[2] * t.x + Mf[6] * t.y + Mf[10] * t.z);
            if (dot(normalize(c - p), r0) > cosmax) continue;                              // za bliski kierunek - myli się tak samo
            size_t pi = size_t(f) * size_t(W * H) + size_t(v * W + u); if (jp[pi]) continue;     // klatka kontrolna też bez skoku w tym pikselu
            float zz = z[pi];
            if (zz > 0 && fabs(q - zz) < 0.05f * zz + 2 * PX) { ok[i] = 1; return; }
        }
    }
    // kolor: mode 0 - najbliższa klatka (best), 1 - suma obserwacji, 2 - suma obserwacji bliskich średniej ref
    kernel void color(device const float* P [[buffer(0)]], constant float* M [[buffer(1)]], constant float* K [[buffer(2)]],
                      device const float* z [[buffer(3)]], device const uchar* mk [[buffer(4)]], device const uchar* img [[buffer(5)]],
                      device float* best [[buffer(6)]], device float* col [[buffer(7)]], device float* sm [[buffer(8)]], device float* cnt [[buffer(9)]],
                      device const float* ref [[buffer(10)]], constant int& W [[buffer(11)]], constant int& H [[buffer(12)]], constant int& mode [[buffer(13)]],
                      uint i [[thread_position_in_grid]]) {
        float q; int u, v; if (!proj(float3(P[3 * i], P[3 * i + 1], P[3 * i + 2]), M, K, W, H, q, u, v)) return;
        int p = v * W + u; float zz = z[p];
        if (!(zz > 0 && fabs(q - zz) < 0.05f * zz + 2 * PX && mk[p] > 0)) return;
        float3 c = float3(img[3 * p + 2], img[3 * p + 1], img[3 * p]) / 255.0f;            // BGR -> RGB
        if (mode == 0) { if (q < best[i]) { best[i] = q; col[3 * i] = c.x; col[3 * i + 1] = c.y; col[3 * i + 2] = c.z; } return; }
        if (mode == 2) { float rm = (ref[3 * i] + ref[3 * i + 1] + ref[3 * i + 2]) / 3; if (fabs((c.x + c.y + c.z) / 3 - rm) >= 0.12f * rm + 0.02f) return; }
        sm[3 * i] += c.x; sm[3 * i + 1] += c.y; sm[3 * i + 2] += c.z; cnt[i] += 1;
    }
    // promień piksela z dziurą: pierwsza próbka głębokości (240, logarytmicznie 0.2-8 m) potwierdzona >= conf z kandydatów
    kernel void march(device const float* D [[buffer(0)]], constant float* C [[buffer(1)]], device const float* TV [[buffer(2)]],
                      constant float* Ms [[buffer(3)]], constant float* K [[buffer(4)]], device const float* Z [[buffer(5)]],
                      device const uchar* MK [[buffer(6)]], device const uchar* IM [[buffer(7)]], constant int* cand [[buffer(8)]],
                      constant int& nc [[buffer(9)]], constant int& W [[buffer(10)]], constant int& H [[buffer(11)]], constant int& conf [[buffer(12)]],
                      device float* out [[buffer(13)]], uint i [[thread_position_in_grid]]) {
        float3 d = float3(D[3 * i], D[3 * i + 1], D[3 * i + 2]); out[7 * i] = 0;
        for (int s = 0; s < 240; s++) {
            float3 x = float3(C[0], C[1], C[2]) + d * TV[s]; int cn = 0; float3 col = 0;
            for (int c = 0; c < nc; c++) {
                int k = cand[c]; float q; int u, v;
                if (!proj(x, Ms + 12 * c, K, W, H, q, u, v)) continue;
                int p = k * W * H + v * W + u; float zr = Z[p];
                if (zr > 0 && MK[p] > 0 && fabs(q - zr) < 0.02f * zr + 2 * PX) { cn++; col += float3(IM[3 * p + 2], IM[3 * p + 1], IM[3 * p]) / 255.0f; }
            }
            if (cn >= conf) { out[7 * i] = 1; out[7 * i + 1] = x.x; out[7 * i + 2] = x.y; out[7 * i + 3] = x.z; col /= cn;
                out[7 * i + 4] = col.x; out[7 * i + 5] = col.y; out[7 * i + 6] = col.z; return; }
        }
    }
    """

    struct Frames {
        let W: Int, H: Int, fx: Double, fy: Double, cx: Double, cy: Double, M: [[Double]], names: [String]
        func inv(_ k: Int) -> [Double] { Depth.inv44(M[k]) }
    }

    static func writeAlpha16(_ path: String, _ a: [UInt16], _ W: Int, _ H: Int) throws {   // PNG RGBA 16 bit, kanał alfa = pewność
        var px = [UInt16](repeating: 0, count: W * H * 4); for i in 0..<(W * H) { px[4 * i + 3] = a[i].bigEndian }
        let prov = CGDataProvider(data: Data(bytes: &px, count: px.count * 2) as CFData)!
        let im = CGImage(width: W, height: H, bitsPerComponent: 16, bitsPerPixel: 64, bytesPerRow: W * 8, space: CGColorSpace(name: CGColorSpace.linearSRGB)!,
                         bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder16Big.rawValue), provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dst, im, nil); if !CGImageDestinationFinalize(dst) { throw Fail("zapis \(path)") }
    }

    /// 1. prior; -> Z0 (da3c), SRC0 (bajt źródła), Z (prior) po indeksie klatki.
    static func prior(_ Se: String, _ F: Frames, _ good: Set<String>) throws -> ([Int: [Float]], [Int: [UInt8]], [Int: [Float]]) {
        let W = F.W, H = F.H, N = F.names.count; var Z0 = [Int: [Float]](), SRC0 = [Int: [UInt8]]()
        for k in 0..<N where good.contains(F.names[k] + ".jpg") {
            let p = "\(Se)/depth/da3c/\(F.names[k]).bin"; guard let d = FileManager.default.contents(atPath: p) else { continue }
            Z0[k] = d.withUnsafeBytes { b in (0..<(W * H)).map { Float(b.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) / 1000 } }
            SRC0[k] = [UInt8](d[(W * H * 2)..<(W * H * 3)])
        }
        do {                                                                    // mediana głębi -> PX (przed wszystkimi progami)
            var zs = [Double](); for k in Z0.keys.sorted() { let z = Z0[k]!; for p in stride(from: 0, to: z.count, by: 97) where z[p] > 0 { zs.append(Double(z[p])) } }
            guard !zs.isEmpty else { throw Fail("start: brak głębi w klatkach") }
            DMED = median(zs); PX = DMED / F.fx
        }
        for d in ["prior", "prior_conf"] { try FileManager.default.createDirectory(atPath: "\(Se)/depth/\(d)", withIntermediateDirectories: true) }
        var Z = [Int: [Float]](), agree = [Double](); let lock = NSLock(); let ks = Z0.keys.sorted()
        DispatchQueue.concurrentPerform(iterations: ks.count) { ii in
            let k = ks[ii], z = Z0[k]!, m = F.M[k]
            var vote = [Int](repeating: 0, count: W * H), seen = [Int](repeating: 0, count: W * H)
            let nb = [k - 12, k - 6, k + 6, k + 12].filter { $0 >= 0 && $0 < N && Z0[$0] != nil }
            let inv = nb.map { F.inv($0) }
            for p in 0..<(W * H) where Double(z[p]) > 10 * PX {
                let zz0 = Double(z[p]), xc = (Double(p % W) + 0.5 - F.cx) / F.fx * zz0, yc = (Double(p / W) + 0.5 - F.cy) / F.fy * zz0
                let X = [m[0] * xc + m[1] * yc + m[2] * zz0 + m[3], m[4] * xc + m[5] * yc + m[6] * zz0 + m[7], m[8] * xc + m[9] * yc + m[10] * zz0 + m[11]]
                for (jj, j) in nb.enumerated() {
                    let q = inv[jj], zz = q[8] * X[0] + q[9] * X[1] + q[10] * X[2] + q[11]
                    let u = Int(F.fx * (q[0] * X[0] + q[1] * X[1] + q[2] * X[2] + q[3]) / max(zz, 1e-3) + F.cx)
                    let v = Int(F.fy * (q[4] * X[0] + q[5] * X[1] + q[6] * X[2] + q[7]) / max(zz, 1e-3) + F.cy)
                    guard zz > 10 * PX, u >= 0, u < W, v >= 0, v < H else { continue }
                    let zj = Double(Z0[j]![v * W + u]); if zj <= 0 { continue }
                    seen[p] += 1; if abs(zj - zz) < 0.03 * zz + PX { vote[p] += 1 }
                }
            }
            var zp = [Float](repeating: 0, count: W * H), a16 = [UInt16](repeating: 0, count: W * H), out = Data(count: W * H * 3); var nok = 0, nv = 0
            out.withUnsafeMutableBytes { b in
                let zo = b.bindMemory(to: UInt16.self), ob = b.baseAddress!.advanced(by: W * H * 2).assumingMemoryBound(to: UInt8.self)
                for p in 0..<(W * H) where Double(z[p]) > 10 * PX {
                    nv += 1; let ok = vote[p] >= 2
                    if ok { nok += 1; zp[p] = z[p]; zo[p] = UInt16(max(0, min(65535, z[p] * 1000))); ob[p] = 1
                        a16[p] = UInt16(Float(Double(vote[p]) / Double(max(seen[p], 1))) * 65535) }
                }
            }
            try? out.write(to: URL(fileURLWithPath: "\(Se)/depth/prior/\(F.names[k]).bin"))
            try? writeAlpha16("\(Se)/depth/prior_conf/\(F.names[k]).png", a16, W, H)
            lock.lock(); Z[k] = zp; agree.append(Double(nok) / Double(max(nv, 1))); lock.unlock()
        }
        print(String(format: "prior: %d klatek, piksele potwierdzone w >= 2 sąsiednich klatkach: mediana %.0f%%", Z.count, median(agree) * 100))
        return (Z0, SRC0, Z)
    }

    /// Kostki VOX: średnia ważona położenia i koloru, suma wag, ważony głos; kostki w kolejności rosnących kluczy (jak np.unique).
    static func voxelMean(_ P: [Float], _ C: [Float], _ NV: [Double], _ Wt: [Double]) -> ([Float], [Float], [Double], [Double]) {
        let n = NV.count
        let vx = Float(VOX); func vk(_ x: Float) -> Int64 { Int64(floor(x / vx)) }    // jak numpy: float32 / 0.01 w float32
        var keys = [(Int64, Int64, Int64)](); keys.reserveCapacity(n)
        for i in 0..<n { keys.append((vk(P[3 * i]), vk(P[3 * i + 1]), vk(P[3 * i + 2]))) }
        let ord = (0..<n).sorted { let a = keys[$0], b = keys[$1]; return a.0 != b.0 ? a.0 < b.0 : a.1 != b.1 ? a.1 < b.1 : a.2 < b.2 }
        var oP = [Float](), oC = [Float](), oN = [Double](), oW = [Double]()
        var i = 0
        while i < n {
            var j = i; var sp = [0.0, 0.0, 0.0], sc = [0.0, 0.0, 0.0], sn = 0.0, sw = 0.0
            while j < n && keys[ord[j]] == keys[ord[i]] {
                let k = ord[j], w = Wt[k]; for d in 0..<3 { sp[d] += w * Double(P[3 * k + d]); sc[d] += w * Double(C[3 * k + d]) }; sn += w * NV[k]; sw += w; j += 1
            }
            for d in 0..<3 { oP.append(Float(sp[d] / sw)); oC.append(Float(sc[d] / sw)) }; oN.append(sn / sw); oW.append(sw); i = j
        }
        return (oP, oC, oN, oW)
    }

    static func surface(_ Se: String, _ F: Frames, _ Z0: [Int: [Float]], _ SRC0: [Int: [UInt8]], _ Z: [Int: [Float]], tex: [Int: Image8], masks: [Int: [UInt8]]) throws -> Gaussians {
        let W = F.W, H = F.H, ks = Z.keys.sorted()
        var P = [Float](), Cc = [Float](), NEAR = [Double]()
        for k in ks {                                                           // 2. punkty z pewnych pikseli (bez krawędzi głębi)
            let z = Z[k]!, m = F.M[k], im = tex[k]!
            for y in stride(from: STEP / 2, to: H, by: STEP) { for x in stride(from: STEP / 2, to: W, by: STEP) {
                let p = y * W + x; let zz = Double(z[p]); if zz <= 0 { continue }
                let xc = (Double(x) + 0.5 - F.cx) / F.fx * zz, yc = (Double(y) + 0.5 - F.cy) / F.fy * zz
                let wx: Double = m[0] * xc + m[1] * yc + m[2] * zz + m[3]
                let wy: Double = m[4] * xc + m[5] * yc + m[6] * zz + m[7]
                let wz: Double = m[8] * xc + m[9] * yc + m[10] * zz + m[11]
                P.append(Float(wx)); P.append(Float(wy)); P.append(Float(wz))
                Cc += [Float(im.px[3 * p + 2]) / 255, Float(im.px[3 * p + 1]) / 255, Float(im.px[3 * p]) / 255]; NEAR.append(SRC0[k]![p] == 2 ? 1 : 0)
            } }
        }
        var (Pv, Cv, NVF, WV) = voxelMean(P, Cc, NEAR, [Double](repeating: 1, count: NEAR.count))
        let dump = ProcessInfo.processInfo.environment["LSP_DUMP_INIT"]                  // diagnostyka: punkty po etapach
        if let d = dump { try Pv.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(d)_v0.f32")) } }
        if Double(WV.count) > INIT_MAX {                                        // limit punktów: większa kostka
            VOX *= (Double(WV.count) / INIT_MAX).squareRoot()
            print(String(format: "kostek %d > limit %.0f: kostka -> %.1f mm", WV.count, INIT_MAX, VOX * 1000))
            (Pv, Cv, NVF, WV) = voxelMean(P, Cc, NEAR, [Double](repeating: 1, count: NEAR.count))
        }
        print(String(format: "kostki %.1f mm: %d, trafień na kostkę mediana %d", VOX * 1000, WV.count, Int(median(WV))))
        for it in 0..<SURF_IT {                                                 // 3. jedna powierzchnia
            let grid = Grid(Pv, cell: max(2 * SURF_R, SURF_A)); let n = WV.count; var mv = [Double](repeating: 0, count: n)
            for c0 in stride(from: 0, to: n, by: 400_000) {
                let c1 = min(n, c0 + 400_000); var upd = [Float](repeating: 0, count: 3 * (c1 - c0))
                let updP = upd.withUnsafeMutableBufferPointer { $0 }, mvP = mv.withUnsafeMutableBufferPointer { $0 }   // zapis z wielu wątków bez kopii tablic
                let PvC = Pv
                DispatchQueue.concurrentPerform(iterations: c1 - c0) { ii in
                    let Pv = PvC
                    let i = c0 + ii, pc = (Double(Pv[3 * i]), Double(Pv[3 * i + 1]), Double(Pv[3 * i + 2]))
                    let (d, nb) = grid.query(pc, k: SURF_KS, bound: max(2 * SURF_R, SURF_A))
                    var Q = [V3](), w = [Double](), wn = [Double]()
                    for (dd, j) in zip(d, nb) {
                        let val = j < n
                        Q.append(val ? [Double(Pv[3 * j]) - pc.0, Double(Pv[3 * j + 1]) - pc.1, Double(Pv[3 * j + 2]) - pc.2] : [Double(Pv[0]) - pc.0, Double(Pv[1]) - pc.1, Double(Pv[2]) - pc.2])
                        w.append(val ? WV[j] : 0); wn.append(val && dd < 2 * SURF_R ? WV[j] : 0)
                    }
                    var cen: V3 = [0, 0, 0]; var sw = 0.0
                    for (q, x) in zip(Q, wn) { cen = add(cen, scale(q, x)); sw += x }
                    cen = scale(cen, 1 / max(sw, 1e-9))
                    var Cm: M3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
                    for (q, x) in zip(Q, wn) { let e = sub(q, cen); for r in 0..<3 { for s in 0..<3 { Cm[r][s] += x * e[r] * e[s] } } }
                    var nrm = eigSym(Cm).vecs[0]
                    var im = 0; for d in 1..<3 where abs(nrm[d]) > abs(nrm[im]) { im = d }           // znak jednoznaczny (jak w Pythonie)
                    if nrm[im] < 0 { nrm = scale(nrm, -1) }
                    var al = [(Double, Double)]()
                    for (jx, q) in Q.enumerated() {
                        let a = dot(q, nrm), lat = norm(sub(q, scale(nrm, a)))
                        al.append((a, nb[jx] < n && lat < SURF_R && abs(a) < SURF_A ? w[jx] : 0))
                    }
                    al.sort { $0.0 < $1.0 }
                    let tot = al.reduce(0) { $0 + $1.1 }; var med = 0.0
                    if tot > 0 { var cw = 0.0; for (a, x) in al { cw += x; if cw >= 0.5 * tot { med = a; break } } }
                    for dd in 0..<3 { updP[3 * ii + dd] = Float(Double(Pv[3 * i + dd]) + med * nrm[dd]) }
                    mvP[i] = med
                }
                for t in 0..<upd.count { Pv[3 * c0 + t] = upd[t] }
            }
            if let d = dump { try Pv.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(d)_s\(it).f32")) } }
            let n0 = n; (Pv, Cv, NVF, WV) = voxelMean(Pv, Cv, NVF, WV)
            let am = mv.map { abs($0) }.sorted()
            print(String(format: "jedna powierzchnia %d: przesunięcie wzdłuż normalnej mediana %.1f mm, p90 %.1f mm; kostki %d -> %d", it + 1, median(am) * 1000, am[Int(0.9 * Double(am.count - 1))] * 1000, n0, WV.count))
        }
        // (4. wycinanie przed dosiewem usunięte 6.11: wycinanie po dosiewie sprawdza też punkty powierzchni; ultrawide 8u bez niego
        //  - 249 vs 237 wiszących punktów przed obrazem, ten sam rozmiar splatu)
        let gpu = GPU.shared; try gpu.load(src)
        let n = WV.count, P2 = Pv
        let Kb = gpu.buf([Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)])
        func Mi(_ k: Int) -> MTLBuffer { gpu.buf(Array(F.inv(k).prefix(12)).map { Float($0) }) }
        // 5. kolory (GPU)
        let bP2 = gpu.buf(P2), best = gpu.buf([Float](repeating: 1e9, count: n)), col = gpu.buf([Float](repeating: 0.5, count: 3 * n))
        let sm = gpu.zeros(12 * n), cnt = gpu.zeros(4 * n)
        var fb = [Int: (MTLBuffer, MTLBuffer, MTLBuffer)]()
        for k in ks { fb[k] = (gpu.buf(Z0[k]!), gpu.buf(masks[k]!), gpu.buf(tex[k]!.px)) }
        for k in ks { let b = fb[k]!; gpu.run("color", n, [bP2, Mi(k), Kb, b.0, b.1, b.2, best, col, sm, cnt, col, Int32(W), Int32(H), Int32(0)]) }
        for pas in 1...2 {
            memset(sm.contents(), 0, 12 * n); memset(cnt.contents(), 0, 4 * n); let ref = gpu.buf(col.floats(3 * n))
            for k in ks { let b = fb[k]!; gpu.run("color", n, [bP2, Mi(k), Kb, b.0, b.1, b.2, best, col, sm, cnt, ref, Int32(W), Int32(H), Int32(pas)]) }
            let s = sm.floats(3 * n), c = cnt.floats(n), cp = col.ptr(Float.self)
            for i in 0..<n where c[i] > 0 { for d in 0..<3 { cp[3 * i + d] = s[3 * i + d] / c[i] } }
        }
        let C3 = col.floats(3 * n)
        // 6. gaussiany
        let grid = Grid(P2, cell: VOX); var sig = [Float](repeating: 0, count: n); let sigP = sig.withUnsafeMutableBufferPointer { $0 }
        DispatchQueue.concurrentPerform(iterations: n) { i in
            let (d, _) = grid.query((Double(P2[3 * i]), Double(P2[3 * i + 1]), Double(P2[3 * i + 2])), k: 5)
            sigP[i] = Float(min(max(0.7 * (d[1] + d[2] + d[3] + d[4]) / 4, 0.2 * VOX), 3 * VOX))
        }
        let ls = sig.map { log($0) }
        return Gaussians(means: P2, ls: ls.flatMap { [$0, $0] }, quats: (0..<n).flatMap { _ in [Float(1), 0, 0, 0] }, opac: [Float](repeating: log(INIT_OP / (1 - INIT_OP)), count: n),
                         dc: C3.map { ($0 - 0.5) / C0 }, lt: ls)
    }

    static func lookAt(_ C: V3, _ target: V3, _ up: V3) -> [Double] {
        var z = sub(target, C); z = scale(z, 1 / norm(z)); var x = cross(z, up); x = scale(x, 1 / norm(x)); let y = cross(z, x)
        return [x[0], y[0], z[0], C[0], x[1], y[1], z[1], C[1], x[2], y[2], z[2], C[2], 0, 0, 0, 1]
    }

    /// Splat startowy -> <D>/splat/init.ply (trening startuje od niego i usuwa go przed zapisem wyniku).
    static func run(D: String) throws {
        let Se = "\(D)/session", t0 = Date()
        let idx = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: "\(Se)/index.json")))
        let good = Set(try JSONDecoder().decode(Split.Good.self, from: Data(contentsOf: URL(fileURLWithPath: "\(Se)/good_frames.json"))).good)
        let F = Frames(W: idx.tex[0], H: idx.tex[1], fx: idx.K[0], fy: idx.K[1], cx: idx.K[2], cy: idx.K[3], M: idx.images.map { $0.c2w }, names: idx.images.map { String($0.name.dropLast(4)) })
        let (Z0, SRC0, Z) = try prior(Se, F, good); Progress.report(0.15)
        VOX = VOX_PX * PX                                                       // kostka z rozmiaru piksela przy medianie głębi
        print(String(format: "kostka: %.1f px przy medianie głębi %.2f m (fx %.0f) = %.1f mm", VOX_PX, DMED, F.fx, VOX * 1000))
        var tex = [Int: Image8](), masks = [Int: [UInt8]]()
        for k in Z0.keys { tex[k] = try Image8.read("\(Se)/tex/\(F.names[k]).jpg"); masks[k] = try Image8.read("\(Se)/masks/\(F.names[k]).png", channels: 1).px }
        var model = try surface(Se, F, Z0, SRC0, Z, tex: tex, masks: masks); Progress.report(0.5)
        print(String(format: "punkty startowe: %d (siatka %.1f mm); %.0f s", model.n, VOX * 1000, Date().timeIntervalSince(t0)))
        model = try seed(Se, F, Z0, tex, masks, model)
        model = try carveAll(F, Z0, model)
        try FileManager.default.createDirectory(atPath: "\(D)/splat", withIntermediateDirectories: true)
        try model.save(ply: "\(D)/splat/init.ply")
        print(String(format: "GOTOWE: splat startowy %d punktów -> %@/splat/init.ply; %.0f s", model.n, D, Date().timeIntervalSince(t0)))
    }

    /// 8. Wycinanie po dosiewie (5.11): głosują klatki co CARVE_STEP-tą dobrą klatkę (głębia da3c): „przeciw”, gdy punkt leży przed widzianą
    /// powierzchnią (z < 0.95·z_piksela - 2 PX), „za”, gdy zgadza się z nią (±5 % + 2 PX). Waga klatki = DMED / odległość punktu. Głosy
    /// zebrane w 24 przedziałach kierunku (kernel carve) - klatki z jednego miejsca mylą się podobnie (łańcuszek za lampą, ultrawide 8e);
    /// przedział głosuje z siłą swojej najbliższej klatki, proporcjonalnie do przewagi: siła × (przeciw - za) / (przeciw + za). Punkt usuwany,
    /// gdy bilans >= CARVE_MIN (0,5: jeden jednomyślny kierunek z <= 2× mediany głębi wystarcza - jadalnia filmowana z jednej strony).
    static let CARVE_STEP = 3, CARVE_MIN: Float = 0.5
    /// Bilans głosów na punkt: suma po przedziałach siła × (przeciw - za) / (przeciw + za) (sumy wag klatek).
    static func balance(_ viol: MTLBuffer, _ sup: MTLBuffer, _ mxw: MTLBuffer, _ n: Int) -> [Float] {
        let a = viol.ptr(Float16.self), b = sup.ptr(Float16.self), m = mxw.ptr(Float16.self)
        return (0..<n).map { i in
            var s: Float = 0
            for k in (24 * i)..<(24 * i + 24) { let v = Float(a[k]), u = Float(b[k]); if v + u > 0 { s += Float(m[k]) * (v - u) / (v + u) } }
            return s
        }
    }
    static func carveAll(_ F: Frames, _ Z0: [Int: [Float]], _ m: Gaussians) throws -> Gaussians {
        let gpu = GPU.shared; try gpu.load(src)
        let n = m.n, viol = gpu.zeros(n * 48), sup = gpu.zeros(n * 48), mxw = gpu.zeros(n * 48), ks = Z0.keys.sorted()
        let Kb = gpu.buf([Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)])
        for k in stride(from: 0, to: ks.count, by: CARVE_STEP).map({ ks[$0] }) {
            gpu.run("carve", n, [m.means, gpu.buf(Array(F.inv(k).prefix(12)).map { Float($0) }), Kb, gpu.buf(Z0[k]!), viol, sup, mxw, Int32(F.W), Int32(F.H), Float(DMED)])
        }
        let bal = balance(viol, sup, mxw, n); let keep = bal.map { $0 < CARVE_MIN }
        let nk = keep.filter { $0 }.count
        print(String(format: "wycinanie po dosiewie: usunięte %d z %d punktów (%.1f %%)", n - nk, n, Double(n - nk) / Double(n) * 100))
        return m.filtered(keep)
    }

    /// Skok głębi w oknie JUMP_R×JUMP_R (max - min > 10 %·max + 5 PX): DA3 rozmywa skok na kilkanaście pikseli (rampa), okno 3×3 tego nie widzi.
    /// Dosiew z nagrania: każdy punkt musi potwierdzić inna dobra klatka - pod kątem >= CONFIRM_DEG od źródłowej, bez skoku głębi w swoim
    /// pikselu, ze zgodną głębią (ultrawide 8l/8m: punkty z dalekich klatek i z rogu kadru, gdzie DA3 rozlewa żyrandol, wisiały przed obrazem).
    static let JUMP_R = 15, CONFIRM_DEG = 15.0
    /// Rampa krawędzi: w którymś z 4 kierunków (poziomo, pionowo, skosy) piksel leży wyraźnie (RAMP_T głębi) dalej niż piksel o RAMP_R px
    /// z jednej strony i bliżej niż z drugiej - głębia pośrednia rozmytego skoku DA3 (łańcuszki). Cienki przedmiot (kabel) jest bliżej niż
    /// obie strony - nie jest rampą. Pomijane w dosiewie z nagrania i wirtualnym (ultrawide 8y, 6.11: 249 -> 35 wiszących punktów przed
    /// obrazem). Łapie też pochyłe powierzchnie (ok. 18 % pikseli) - te zapełnia dosiew z innych klatek.
    static let RAMP_R = 9, RAMP_T: Float = 0.05
    static func ramps(_ z: [Float], _ W: Int, _ H: Int) -> [Bool] {
        var o = [Bool](repeating: false, count: W * H); let r = RAMP_R
        for y in 0..<H { for x in 0..<W {
            let c = z[y * W + x]; if c <= 0 { continue }
            for (dx, dy) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                let x0 = x - r * dx, y0 = y - r * dy, x1 = x + r * dx, y1 = y + r * dy
                guard x0 >= 0, x0 < W, y0 >= 0, y0 < H, x1 >= 0, x1 < W, y1 >= 0, y1 < H else { continue }
                let a = z[y0 * W + x0], b = z[y1 * W + x1]; if a <= 0 || b <= 0 { continue }
                if (c > a * (1 + RAMP_T) && c < b * (1 - RAMP_T)) || (c > b * (1 + RAMP_T) && c < a * (1 - RAMP_T)) { o[y * W + x] = true; break }
            }
        } }
        return o
    }

    static func jumps(_ z: [Float], _ W: Int, _ H: Int) -> [Bool] {
        let r = JUMP_R / 2
        func pass(_ a: [Float], _ w: Int, _ h: Int, _ f: (Float, Float) -> Float, _ e: Float) -> [Float] {   // wzdłuż wierszy, wynik transponowany
            var o = [Float](repeating: 0, count: w * h)
            for y in 0..<h { for x in 0..<w { var m = e; for d in max(0, x - r)...min(w - 1, x + r) { m = f(m, a[y * w + d]) }; o[x * h + y] = m } }
            return o
        }
        let zi = z.map { $0 > 0 ? $0 : 1e9 }
        let mx = pass(pass(z, W, H, max, 0), H, W, max, 0), mn = pass(pass(zi, W, H, min, 1e9), H, W, min, 1e9)
        return (0..<(W * H)).map { mn[$0] < 1e8 && mx[$0] - mn[$0] > 0.10 * mx[$0] + Float(5 * PX) }
    }

    static func seed(_ Se: String, _ F: Frames, _ Z0: [Int: [Float]], _ tex: [Int: Image8], _ masks: [Int: [UInt8]], _ m0: Gaussians) throws -> Gaussians {
        var model = m0; let W = F.W, H = F.H, ks = Z0.keys.sorted(), Wr = RES, Hr = RES * H / W
        let K: [Float] = [Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)].map { $0 * Float(Wr) / Float(W) }
        let sigLog = median(model.lsHost().map { Double($0) }), opLogit = median(model.opacHost().map { Double($0) })
        func alpha(_ c2w: [Double]) throws -> [Float] {
            let R: [Float] = [c2w[0], c2w[4], c2w[8], c2w[1], c2w[5], c2w[9], c2w[2], c2w[6], c2w[10]].map { Float($0) }
            let t: [Float] = (0..<3).map { i in Float(-(c2w[i] * c2w[3] + c2w[4 + i] * c2w[7] + c2w[8 + i] * c2w[11])) }
            return try autoreleasepool { try Render.render(model, R: R, t: t, K: K, W: Wr, H: Hr).A }   // bufory GPU zwalniane od razu
        }
        let up: V3 = [0, 1, 0]; var virt = [[Double]]()
        for k in stride(from: 0, to: ks.count, by: VSTEP).map({ ks[$0] }) {
            let m = F.M[k], C: V3 = [m[3], m[7], m[11]], f: V3 = [m[2], m[6], m[10]]; var fh = sub(f, scale(up, dot(f, up))); fh = scale(fh, 1 / max(norm(fh), 1e-6))
            for yaw in [90.0, 180, 270] { let a = yaw * .pi / 180; virt.append(lookAt(C, add(C, add(scale(fh, cos(a)), scale(cross(up, fh), sin(a)))), up)) }
            for p in [PITCH, -PITCH] { let b = p * .pi / 180; virt.append(lookAt(C, add(C, add(scale(fh, cos(b)), scale(up, sin(b)))), up)) }
        }
        let Ctr = ks.map { [F.M[$0][3], F.M[$0][7], F.M[$0][11]] }, Vtr = ks.map { [F.M[$0][2], F.M[$0][6], F.M[$0][10]] }
        print("dosiew: klatki z nagrania \(ks.count) (co \(SEED_STEP).), widoki wirtualne \(virt.count)")
        let gpu = GPU.shared
        var RP = [[Bool]](repeating: [], count: ks.count)                         // rampy krawędzi wszystkich klatek
        DispatchQueue.concurrentPerform(iterations: ks.count) { j in RP[j] = ramps(Z0[ks[j]]!, W, H) }
        let rampOf = Dictionary(uniqueKeysWithValues: ks.enumerated().map { ($1, RP[$0]) })
        print(String(format: "rampy krawędzi: %.1f %% pikseli", Double(RP.reduce(0) { $0 + $1.filter { $0 }.count }) / Double(ks.count * W * H) * 100))
        // dosiew wirtualny: głosuje tylko piksel w masce i poza rampą (jak dosiew z nagrania)
        let allZ = gpu.buf(ks.flatMap { Z0[$0]! }), allI = gpu.buf(ks.flatMap { tex[$0]!.px })
        let allM = gpu.buf(ks.flatMap { k -> [UInt8] in let mk = masks[k]!, rp = rampOf[k]!; return (0..<(W * H)).map { mk[$0] > 0 && !rp[$0] ? 255 : 0 } })
        let slot = Dictionary(uniqueKeysWithValues: ks.enumerated().map { ($1, $0) })
        let allMi = gpu.buf(ks.flatMap { Array(F.inv($0).prefix(12)).map { Float($0) } })
        let allJ: MTLBuffer = {                                                 // skoki głębi wszystkich klatek (do potwierdzania dosiewu)
            let b = gpu.zeros(ks.count * W * H), o = b.ptr(UInt8.self)
            DispatchQueue.concurrentPerform(iterations: ks.count) { j in let e = jumps(Z0[ks[j]]!, W, H); for p in 0..<(W * H) where e[p] { o[j * W * H + p] = 1 } }
            return b
        }()
        let tv = gpu.buf((0..<240).map { Float(DMED * exp(log(0.09) + (log(3.6) - log(0.09)) * Double($0) / 239)) })   // 0,09-3,6 × mediana głębi
        func report(_ tag: String) throws {
            var out = [String]()
            for (lab, vs) in [("nagranie", stride(from: 0, to: ks.count, by: 20).map { F.M[ks[$0]] }), ("wirtualne", stride(from: 0, to: virt.count, by: 3).map { virt[$0] })] {
                var tr = 0.0, low = 0.0, cntp = 0.0
                for v in vs { let a = try alpha(v); for x in a { tr += Double(1 - x); if x < 0.5 { low += 1 } }; cntp += Double(a.count) }
                out.append(String(format: "%@: prześwit %.2f %%, piksele z kryciem < 0.5: %.2f %%", lab, tr / cntp * 100, low / cntp * 100))
            }
            print("[\(tag)] " + out.joined(separator: "; ") + "; punktów \(model.n)")
        }
        func addPoints(_ P: [Double], _ Cc: [Float]) -> Int {
            if P.isEmpty { return 0 }
            let mh = model.meansHost(); var occ = Set<[Int64]>()
            let vxf = Float(VOX), vxd = VOX
            func kf(_ a: Float) -> Int64 { Int64(floor(a / vxf)) }
            func kd(_ a: Double) -> Int64 { Int64(floor(a / vxd)) }
            for i in 0..<model.n { occ.insert([kf(mh[3 * i]), kf(mh[3 * i + 1]), kf(mh[3 * i + 2])]) }
            let n = P.count / 3; var first = [[Int64]: Int]()
            for i in 0..<n { let k = [kd(P[3 * i]), kd(P[3 * i + 1]), kd(P[3 * i + 2])]; if first[k] == nil { first[k] = i } }
            let sel = first.filter { !occ.contains($0.key) }.sorted { a, b in a.key[0] != b.key[0] ? a.key[0] < b.key[0] : a.key[1] != b.key[1] ? a.key[1] < b.key[1] : a.key[2] < b.key[2] }.map { $0.value }
            if sel.isEmpty { return 0 }
            model = model.appending(means: sel.flatMap { i in (0..<3).map { Float(P[3 * i + $0]) } }, ls: Float(sigLog), opac: Float(opLogit),
                                    dc: sel.flatMap { i in (0..<3).map { (Cc[3 * i + $0] - 0.5) / C0 } })
            return sel.count
        }
        try report("start")
        let gx = (0..<(Wr * Hr)).map { Double($0 % Wr) }, gy = (0..<(Wr * Hr)).map { Double($0 / Wr) }
        for it in 0..<SEED_IT {
            var Pn = [Double](), Cn = [Float](), Pj = [Float](), Cj = [Float](), Oj = [Float]()
            for k in stride(from: it % SEED_STEP, to: ks.count, by: SEED_STEP).map({ ks[$0] }) {    // widoki z nagrania
                let a = try alpha(F.M[k]), z = Z0[k]!, mk = masks[k]!, im = tex[k]!, m = F.M[k], rp = rampOf[k]!
                for p in 0..<(Wr * Hr) where a[p] < 0.5 && mk[p] > 127 && Double(z[p]) > 10 * PX && !rp[p] {
                    let zz = Double(z[p]), xc = (gx[p] + 0.5 - Double(K[2])) / Double(K[0]) * zz, yc = (gy[p] + 0.5 - Double(K[3])) / Double(K[1]) * zz
                    let wx: Double = m[0] * xc + m[1] * yc + m[2] * zz + m[3]
                    let wy: Double = m[4] * xc + m[5] * yc + m[6] * zz + m[7]
                    let wz: Double = m[8] * xc + m[9] * yc + m[10] * zz + m[11]
                    let c = [Float(im.px[3 * p + 2]) / 255, Float(im.px[3 * p + 1]) / 255, Float(im.px[3 * p]) / 255]
                    Pj += [Float(wx), Float(wy), Float(wz)]; Cj += c; Oj += [Float(m[3]), Float(m[7]), Float(m[11])]
                }
            }
            if !Pj.isEmpty {                                                    // tylko potwierdzone z innego kierunku
                let nj = Pj.count / 3, ok = gpu.zeros(nj)
                gpu.run("confirm", nj, [gpu.buf(Pj), gpu.buf(Oj), allMi, gpu.buf([Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)]), allZ,
                                        Int32(ks.count), Int32(W), Int32(H), Float(cos(CONFIRM_DEG * .pi / 180)), ok, allJ])
                let o = ok.ptr(UInt8.self); var nc = 0
                for i in 0..<nj where o[i] != 0 { Pn += (0..<3).map { Double(Pj[3 * i + $0]) }; Cn += Cj[(3 * i)..<(3 * i + 3)]; nc += 1 }
                print(String(format: "dosiew z nagrania: potwierdzone %d z %d (%.0f %%)", nc, nj, Double(nc) / Double(nj) * 100))
            }
            let n1 = addPoints(Pn, Cn); Pn = []; Cn = []
            for c2w in virt { try autoreleasepool {                             // widoki wirtualne
                let a = try alpha(c2w); let holes = (0..<(Wr * Hr)).filter { a[$0] < 0.5 }
                if holes.count < 4 { return }
                var dirs = [Float]()
                for p in holes {
                    let r = [(gx[p] + 0.5 - Double(K[2])) / Double(K[0]), (gy[p] + 0.5 - Double(K[3])) / Double(K[1]), 1.0]
                    let d = [c2w[0] * r[0] + c2w[1] * r[1] + c2w[2], c2w[4] * r[0] + c2w[5] * r[1] + c2w[6], c2w[8] * r[0] + c2w[9] * r[1] + c2w[10]]
                    let l = norm(d); dirs += [Float(d[0] / l), Float(d[1] / l), Float(d[2] / l)]
                }
                let C: V3 = [c2w[3], c2w[7], c2w[11]], vdir: V3 = [c2w[2], c2w[6], c2w[10]]
                let order = (0..<ks.count).map { j -> (Double, Int) in (norm(sub(Ctr[j], C)) + acos(max(-1, min(1, dot(Vtr[j], vdir)))) * 180 / .pi / 60, j) }.sorted { $0.0 < $1.0 }
                let cand = order.prefix(NCAND).map { ks[$0.1] }
                let Ms = cand.flatMap { Array(F.inv($0).prefix(12)).map { Float($0) } }
                let out = gpu.zeros(holes.count * 28)
                gpu.run("march", holes.count, [gpu.buf(dirs), gpu.buf(C.map { Float($0) }), tv, gpu.buf(Ms), gpu.buf([Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)]),
                                               allZ, allM, allI, gpu.buf(cand.map { Int32(slot[$0]!) }), Int32(cand.count), Int32(W), Int32(H), Int32(CONF), out])
                let o = out.floats(holes.count * 7)
                for i in 0..<holes.count where o[7 * i] > 0 { Pn += [Double(o[7 * i + 1]), Double(o[7 * i + 2]), Double(o[7 * i + 3])]; Cn += [o[7 * i + 4], o[7 * i + 5], o[7 * i + 6]] }
            } }
            let n2 = addPoints(Pn, Cn)
            Progress.report(0.5 + 0.5 * Double(it + 1) / Double(SEED_IT))
            print("przebieg \(it + 1): dosiane z nagrania \(n1), z widoków wirtualnych \(n2)")
            try report("po przebiegu \(it + 1)")
        }
        return model
    }
}
