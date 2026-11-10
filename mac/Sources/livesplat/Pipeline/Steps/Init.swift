// Init step: seed splat (“single surface” + hole reseeding) from the consistent da3c depth, good frames only.
// Absolute distances in PX = median depth / fx (a pixel at the median depth) - independent of the scene scale.
// 1. Prior: a pixel is confident when its 3D point is confirmed by >= 2 of frames ±6, ±12 (neighbor depth within 3 % + 1 PX) -> depth/prior/<n>.bin,
//    depth/prior_conf/<n>.png (alpha = share of confirming frames) - the target of the training XYZ anchor.
// 2. Points: every STEP-th confident pixel, VOX cubes (2 PX) = mean of hits (weight = hit count); “from points” when >= half of the hits are near a COLMAP point.
// 3. Single surface: cube normal from neighbors (PCA), point shifted along it by the weighted median of neighbor offsets within a cylinder
//    (radius SURF_R, ±SURF_A), VOX cubes again; SURF_IT times (batches of 400k points in sequence).
// 4. Color: nearest frame, then a robust mean over all frames that see the point (2 passes, the second without observations > 12 %
//    brightness from the mean). 5. Spherical gaussians, sigma = 0.7·mean distance to 4 neighbors (0.2-3 VOX), opacity INIT_OP.
// 6. Reseeding (SEED_IT passes, excluding edge-ramp pixels - ramps): pixels with opacity < 0.5 in views from the recording (frame depth, point
//    confirmed by another frame - confirm)
//    and in virtual views (every VSTEP-th camera rotated by 90/180/270° and ±PITCH°): the first ray point confirmed by the depth of
//    >= CONF of the NCAND nearest frames. 7. Carving after reseeding (carveAll) -> splat/init.ply (training deletes it before saving the result).
// Projection math on the GPU (Metal), neighbors via a bucket grid (Grid.swift).
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

enum Init {
    typealias V3 = Mat3.V3
    typealias M3 = Mat3.M3
    static let STEP = 4, NEAR_FRAC = 0.5, SURF_KS = 48, SURF_IT = 2, INIT_OP: Float = 0.9
    /// Cube size (m) and the density thresholds tied to it (single-surface radii 1.5 / 4 cubes, gaussian size 0.2-3 cubes,
    /// reseeding occupancy grid): VOX_PX texture pixels at the median depth (median z / fx - scale independent); if the cube count comes out
    /// > INIT_MAX, cube × √(excess), once. A 2-pixel cube instead of a fixed 1 cm one: roughly half the gaussians and 2× shorter training for -0.1 dB.
    static let VOX_PX = 2.0, INIT_MAX = 4_000_000.0
    /// DMED: median depth of good frames; PX = DMED / fx - pixel size at the median depth: the unit of all absolute distances
    /// (tolerances, jump thresholds, near limit), so that nothing depends on the scene scale (which is only estimated and can be off by ~2×).
    static var VOX = 0.01, DMED = 2.5, PX = 0.01
    static var SURF_R: Double { 1.5 * VOX }
    static var SURF_A: Double { 4 * VOX }
    static let SEED_IT = 2, SEED_STEP = 2, VSTEP = 10, CONF = 2, PITCH = 60.0, NCAND = 12, RES = 640
    static let C0: Float = 0.28209479177387814

    static var src: String { "#define PX \(Float(PX))f\n" + srcBody }
    static let srcBody = """
    #include <metal_stdlib>
    using namespace metal;
    // M: inverse of the frame's c2w (12, row-major), K: fx, fy, cx, cy; z: frame depth (H×W)
    inline bool proj(float3 p, constant float* M, constant float* K, int W, int H, thread float& q, thread int& u, thread int& v) {
        float y0 = M[0] * p.x + M[1] * p.y + M[2] * p.z + M[3], y1 = M[4] * p.x + M[5] * p.y + M[6] * p.z + M[7];
        q = M[8] * p.x + M[9] * p.y + M[10] * p.z + M[11];
        u = int(K[0] * y0 / max(q, 1e-3f) + K[2]); v = int(K[1] * y1 / max(q, 1e-3f) + K[3]);
        return q > 10 * PX && u >= 0 && u < W && v >= 0 && v < H;
    }
    // votes in point -> camera direction bins (24: cube face × 2×2, approx. 45°), frame weight w = dref / distance;
    // per point and bin: sum of “against” weights (q < 0.95·z - 2 PX), sum of “for” weights (|q - z| < 5 %·z + 2 PX), the largest weight (nearest
    // voting frame). One thread per point, frames in successive dispatches.
    kernel void carve(device const float* P [[buffer(0)]], constant float* M [[buffer(1)]], constant float* K [[buffer(2)]],
                      device const float* z [[buffer(3)]], device half* vw [[buffer(4)]], device half* sw [[buffer(5)]], device half* mw [[buffer(6)]],
                      constant int& W [[buffer(7)]], constant int& H [[buffer(8)]], constant float& dref [[buffer(9)]],
                      uint i [[thread_position_in_grid]]) {
        float3 p = float3(P[3 * i], P[3 * i + 1], P[3 * i + 2]);
        float q; int u, v; if (!proj(p, M, K, W, H, q, u, v)) return;
        float zz = z[v * W + u]; if (zz <= 0) return;
        bool against = q < zz * 0.95f - 2 * PX, agrees = fabs(q - zz) < 0.05f * zz + 2 * PX; if (!against && !agrees) return;
        float3 t = float3(M[3], M[7], M[11]);
        float3 c = -float3(M[0] * t.x + M[4] * t.y + M[8] * t.z, M[1] * t.x + M[5] * t.y + M[9] * t.z, M[2] * t.x + M[6] * t.y + M[10] * t.z);   // camera center = -Rᵀ·t
        float3 d = c - p, a = abs(d);
        // bin = dominant axis (cube face pair) × its sign × signs of the two other components (2×2)
        int ax;
        if (a.x >= a.y && a.x >= a.z) ax = 0; else if (a.y >= a.z) ax = 1; else ax = 2;
        float side0 = ax == 0 ? d.y : d.x, side1 = ax == 2 ? d.y : d.z;
        uint b = 24 * i + uint(ax * 8 + (d[ax] > 0 ? 4 : 0) + (side0 > 0 ? 1 : 0) + (side1 > 0 ? 2 : 0));
        float w = dref / q;
        if (against) vw[b] = half(float(vw[b]) + w); else sw[b] = half(float(sw[b]) + w);
        mw[b] = half(max(float(mw[b]), w));
    }
    // reseeding confirmation: the point agrees (±5 % + 2 PX) with the depth of at least one frame that sees it
    // at an angle >= cosmax from the source frame (C0: source camera center) and with no depth jump at its pixel (jp); Ms: inverse c2w of
    // all frames, z: their depths (H×W)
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
            if (dot(normalize(c - p), r0) > cosmax) continue;                              // direction too close - makes the same mistake
            size_t pi = size_t(f) * size_t(W * H) + size_t(v * W + u); if (jp[pi]) continue;     // the checking frame must also have no jump at this pixel
            float zz = z[pi];
            if (zz > 0 && fabs(q - zz) < 0.05f * zz + 2 * PX) { ok[i] = 1; return; }
        }
    }
    // color: mode 0 - nearest frame (best), 1 - sum of observations, 2 - sum of observations close to the mean ref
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
    // ray of a hole pixel: the first depth sample (240, logarithmic 0.2-8 m) confirmed by >= conf of the candidates
    kernel void march(device const float* D [[buffer(0)]], constant float* C [[buffer(1)]], device const float* TV [[buffer(2)]],
                      constant float* Ms [[buffer(3)]], constant float* K [[buffer(4)]], device const float* Z [[buffer(5)]],
                      device const uchar* MK [[buffer(6)]], device const uchar* IM [[buffer(7)]], constant int* cand [[buffer(8)]],
                      constant int& nc [[buffer(9)]], constant int& W [[buffer(10)]], constant int& H [[buffer(11)]], constant int& conf [[buffer(12)]],
                      device float* out [[buffer(13)]], uint i [[thread_position_in_grid]]) {
        // out row (7): found flag, position (3), color (3)
        float3 d = float3(D[3 * i], D[3 * i + 1], D[3 * i + 2]); out[7 * i] = 0;
        for (int s = 0; s < 240; s++) {
            float3 x = float3(C[0], C[1], C[2]) + d * TV[s]; int numConfirm = 0; float3 col = 0;
            for (int c = 0; c < nc; c++) {
                int k = cand[c]; float q; int u, v;
                if (!proj(x, Ms + 12 * c, K, W, H, q, u, v)) continue;
                int p = k * W * H + v * W + u; float zr = Z[p];
                if (zr > 0 && MK[p] > 0 && fabs(q - zr) < 0.02f * zr + 2 * PX) { numConfirm++; col += float3(IM[3 * p + 2], IM[3 * p + 1], IM[3 * p]) / 255.0f; }
            }
            if (numConfirm >= conf) { out[7 * i] = 1; out[7 * i + 1] = x.x; out[7 * i + 2] = x.y; out[7 * i + 3] = x.z; col /= numConfirm;
                out[7 * i + 4] = col.x; out[7 * i + 5] = col.y; out[7 * i + 6] = col.z; return; }
        }
    }
    """

    struct Frames {
        let W: Int, H: Int, fx: Double, fy: Double, cx: Double, cy: Double, M: [[Double]], names: [String]
        func inv(_ k: Int) -> [Double] { Depth.invertRigid4x4(M[k]) }
        /// Pixel (x, y) at depth z -> camera-space point (xc, yc, z).
        @inline(__always) func unproject(_ x: Double, _ y: Double, _ z: Double) -> (Double, Double) { ((x + 0.5 - cx) / fx * z, (y + 0.5 - cy) / fy * z) }
    }

    /// Camera-space point -> world, with the c2w matrix m (4×4 row-major).
    @inline(__always) static func toWorld(_ m: [Double], _ xc: Double, _ yc: Double, _ zc: Double) -> (Double, Double, Double) {
        (m[0] * xc + m[1] * yc + m[2] * zc + m[3], m[4] * xc + m[5] * yc + m[6] * zc + m[7], m[8] * xc + m[9] * yc + m[10] * zc + m[11])
    }

    static func writeAlpha16(_ path: String, _ a: [UInt16], _ W: Int, _ H: Int) throws {   // PNG RGBA 16-bit, alpha channel = confidence
        var px = [UInt16](repeating: 0, count: W * H * 4); for i in 0..<(W * H) { px[4 * i + 3] = a[i].bigEndian }
        let prov = CGDataProvider(data: Data(bytes: &px, count: px.count * 2) as CFData)!
        let im = CGImage(width: W, height: H, bitsPerComponent: 16, bitsPerPixel: 64, bytesPerRow: W * 8, space: CGColorSpace(name: CGColorSpace.linearSRGB)!,
                         bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue | CGBitmapInfo.byteOrder16Big.rawValue), provider: prov, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
        let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dst, im, nil); if !CGImageDestinationFinalize(dst) { throw Fail("write \(path)") }
    }

    /// 1. prior; -> Z0 (da3c), SRC0 (source byte), Z (prior) by frame index.
    static func prior(_ files: PlaceFiles, _ F: Frames, _ good: Set<String>) throws -> ([Int: [Float]], [Int: [UInt8]], [Int: [Float]]) {
        let W = F.W, H = F.H, N = F.names.count; var Z0 = [Int: [Float]](), SRC0 = [Int: [UInt8]]()
        for k in 0..<N where good.contains(F.names[k] + ".jpg") {
            let p = files.depthDA3CFile(F.names[k]); guard let d = FileManager.default.contents(atPath: p) else { continue }
            Z0[k] = d.withUnsafeBytes { b in (0..<(W * H)).map { Float(b.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) / 1000 } }
            SRC0[k] = [UInt8](d[(W * H * 2)..<(W * H * 3)])
        }
        do {                                                                    // median depth -> PX (before all thresholds)
            var zs = [Double](); for k in Z0.keys.sorted() { let z = Z0[k]!; for p in stride(from: 0, to: z.count, by: 97) where z[p] > 0 { zs.append(Double(z[p])) } }
            guard !zs.isEmpty else { throw Fail("start: no depth in frames") }
            DMED = median(zs); PX = DMED / F.fx
        }
        for d in [files.depthPrior, files.depthPriorConf] { try FileManager.default.createDirectory(atPath: d, withIntermediateDirectories: true) }
        var Z = [Int: [Float]](), agree = [Double](); let lock = NSLock(); let ks = Z0.keys.sorted()
        DispatchQueue.concurrentPerform(iterations: ks.count) { ii in
            let k = ks[ii], z = Z0[k]!, m = F.M[k]
            var vote = [Int](repeating: 0, count: W * H), seen = [Int](repeating: 0, count: W * H)   // per pixel: confirming / seeing neighbor frames
            let neighbors = [k - 12, k - 6, k + 6, k + 12].filter { $0 >= 0 && $0 < N && Z0[$0] != nil }
            let neighborInv = neighbors.map { F.inv($0) }
            for p in 0..<(W * H) where Double(z[p]) > 10 * PX {
                let zz0 = Double(z[p]), (xc, yc) = F.unproject(Double(p % W), Double(p / W), zz0)
                let (wx, wy, wz) = toWorld(m, xc, yc, zz0), X = [wx, wy, wz]
                for (jj, j) in neighbors.enumerated() {
                    let q = neighborInv[jj], zz = q[8] * X[0] + q[9] * X[1] + q[10] * X[2] + q[11]
                    let u = Int(F.fx * (q[0] * X[0] + q[1] * X[1] + q[2] * X[2] + q[3]) / max(zz, 1e-3) + F.cx)
                    let v = Int(F.fy * (q[4] * X[0] + q[5] * X[1] + q[6] * X[2] + q[7]) / max(zz, 1e-3) + F.cy)
                    guard zz > 10 * PX, u >= 0, u < W, v >= 0, v < H else { continue }
                    let zj = Double(Z0[j]![v * W + u]); if zj <= 0 { continue }
                    seen[p] += 1; if abs(zj - zz) < 0.03 * zz + PX { vote[p] += 1 }
                }
            }
            // .bin file: W·H UInt16 depths (mm), then W·H source bytes (1 = prior)
            var zp = [Float](repeating: 0, count: W * H), conf16 = [UInt16](repeating: 0, count: W * H), out = Data(count: W * H * 3)
            var numConfirmed = 0, numValid = 0
            out.withUnsafeMutableBytes { b in
                let depthMM = b.bindMemory(to: UInt16.self), source = b.baseAddress!.advanced(by: W * H * 2).assumingMemoryBound(to: UInt8.self)
                for p in 0..<(W * H) where Double(z[p]) > 10 * PX {
                    numValid += 1; let ok = vote[p] >= 2
                    if ok { numConfirmed += 1; zp[p] = z[p]; depthMM[p] = UInt16(max(0, min(65535, z[p] * 1000))); source[p] = 1
                        conf16[p] = UInt16(Float(Double(vote[p]) / Double(max(seen[p], 1))) * 65535) }
                }
            }
            try? out.write(to: URL(fileURLWithPath: files.depthPriorFile(F.names[k])))
            try? writeAlpha16(files.depthPriorConfFile(F.names[k]), conf16, W, H)
            lock.lock(); Z[k] = zp; agree.append(Double(numConfirmed) / Double(max(numValid, 1))); lock.unlock()
        }
        print(String(format: "prior: %d frames, pixels confirmed in >= 2 neighboring frames: median %.0f%%", Z.count, median(agree) * 100))
        return (Z0, SRC0, Z)
    }

    /// VOX cubes: weighted mean of position and color, sum of weights, weighted vote; cubes in ascending key order.
    static func voxelMean(_ P: [Float], _ C: [Float], _ NV: [Double], _ Wt: [Double]) -> ([Float], [Float], [Double], [Double]) {
        let n = NV.count
        let vx = Float(VOX); func cellIndex(_ x: Float) -> Int64 { Int64(floor(x / vx)) }    // division in float32
        var keys = [(Int64, Int64, Int64)](); keys.reserveCapacity(n)
        for i in 0..<n { keys.append((cellIndex(P[3 * i]), cellIndex(P[3 * i + 1]), cellIndex(P[3 * i + 2]))) }
        let order = (0..<n).sorted { keys[$0] < keys[$1] }                    // lexicographic (x, y, z): points of one cube are adjacent
        var oP = [Float](), oC = [Float](), oN = [Double](), oW = [Double]()
        var i = 0
        while i < n {                                                           // one cube: order[i..<j]
            var j = i; var sumP = [0.0, 0.0, 0.0], sumC = [0.0, 0.0, 0.0], sumVote = 0.0, sumW = 0.0
            while j < n && keys[order[j]] == keys[order[i]] {
                let k = order[j], w = Wt[k]
                for d in 0..<3 { sumP[d] += w * Double(P[3 * k + d]); sumC[d] += w * Double(C[3 * k + d]) }
                sumVote += w * NV[k]; sumW += w; j += 1
            }
            for d in 0..<3 { oP.append(Float(sumP[d] / sumW)); oC.append(Float(sumC[d] / sumW)) }; oN.append(sumVote / sumW); oW.append(sumW); i = j
        }
        return (oP, oC, oN, oW)
    }

    static func surface(_ files: PlaceFiles, _ F: Frames, _ Z0: [Int: [Float]], _ SRC0: [Int: [UInt8]], _ Z: [Int: [Float]], tex: [Int: Image8], masks: [Int: [UInt8]]) throws -> Gaussians {
        let W = F.W, H = F.H, ks = Z.keys.sorted()
        var P = [Float](), Cc = [Float](), NEAR = [Double]()
        for k in ks {                                                           // 2. points from confident pixels (no depth edges)
            let z = Z[k]!, m = F.M[k], im = tex[k]!
            for y in stride(from: STEP / 2, to: H, by: STEP) { for x in stride(from: STEP / 2, to: W, by: STEP) {
                let p = y * W + x; let zz = Double(z[p]); if zz <= 0 { continue }
                let (xc, yc) = F.unproject(Double(x), Double(y), zz)
                let (wx, wy, wz) = toWorld(m, xc, yc, zz)
                P.append(Float(wx)); P.append(Float(wy)); P.append(Float(wz))
                Cc += [Float(im.px[3 * p + 2]) / 255, Float(im.px[3 * p + 1]) / 255, Float(im.px[3 * p]) / 255]; NEAR.append(SRC0[k]![p] == 2 ? 1 : 0)
            } }
        }
        var (Pv, Cv, NVF, WV) = voxelMean(P, Cc, NEAR, [Double](repeating: 1, count: NEAR.count))
        let dump = ProcessInfo.processInfo.environment["LSP_DUMP_INIT"]                  // diagnostics: points after each stage
        if let d = dump { try Pv.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(d)_v0.f32")) } }
        if Double(WV.count) > INIT_MAX {                                        // point limit: larger cube
            VOX *= (Double(WV.count) / INIT_MAX).squareRoot()
            print(String(format: "cubes %d > limit %.0f: cube -> %.1f mm", WV.count, INIT_MAX, VOX * 1000))
            (Pv, Cv, NVF, WV) = voxelMean(P, Cc, NEAR, [Double](repeating: 1, count: NEAR.count))
        }
        print(String(format: "cubes %.1f mm: %d, hits per cube median %d", VOX * 1000, WV.count, Int(median(WV))))
        for it in 0..<SURF_IT {                                                 // 3. single surface
            let grid = Grid(Pv, cell: max(2 * SURF_R, SURF_A)); let n = WV.count; var shifts = [Double](repeating: 0, count: n)
            for batchStart in stride(from: 0, to: n, by: 400_000) {
                let batchEnd = min(n, batchStart + 400_000); var updated = [Float](repeating: 0, count: 3 * (batchEnd - batchStart))
                let updatedP = updated.withUnsafeMutableBufferPointer { $0 }, shiftsP = shifts.withUnsafeMutableBufferPointer { $0 }   // writes from many threads without copying arrays
                let PvC = Pv
                DispatchQueue.concurrentPerform(iterations: batchEnd - batchStart) { ii in
                    let Pv = PvC
                    let i = batchStart + ii, pc = (Double(Pv[3 * i]), Double(Pv[3 * i + 1]), Double(Pv[3 * i + 2]))
                    let (dists, nb) = grid.query(pc, k: SURF_KS, bound: max(2 * SURF_R, SURF_A))
                    // per neighbor: offset from pc, weight (hit count) and weight for the normal fit (only within 2·SURF_R)
                    var offsets = [V3](), weights = [Double](), normalWeights = [Double]()
                    for (dist, j) in zip(dists, nb) {
                        let valid = j < n                                       // j == n: no neighbor (placeholder point 0, weight 0)
                        let src = valid ? j : 0
                        offsets.append((Double(Pv[3 * src]) - pc.0, Double(Pv[3 * src + 1]) - pc.1, Double(Pv[3 * src + 2]) - pc.2))
                        weights.append(valid ? WV[j] : 0); normalWeights.append(valid && dist < 2 * SURF_R ? WV[j] : 0)
                    }
                    var centroid: V3 = (0, 0, 0); var sw = 0.0
                    for (q, x) in zip(offsets, normalWeights) { centroid = Mat3.add(centroid, Mat3.smul(q, x)); sw += x }
                    centroid = Mat3.smul(centroid, 1 / max(sw, 1e-9))
                    var cov: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0]
                    for (q, x) in zip(offsets, normalWeights) {
                        let e = Mat3.sub(q, centroid); for r in 0..<3 { for s in 0..<3 { cov[3 * r + s] += x * Mat3.comp(e, r) * Mat3.comp(e, s) } }
                    }
                    var nrm = Mat3.eigSym3(cov).vecs.0                          // normal: direction of the smallest variance
                    var largest = 0; for d in 1..<3 where abs(Mat3.comp(nrm, d)) > abs(Mat3.comp(nrm, largest)) { largest = d }   // unambiguous sign
                    if Mat3.comp(nrm, largest) < 0 { nrm = Mat3.smul(nrm, -1) }
                    // (offset along the normal, weight) of neighbors inside the cylinder (radius SURF_R, half-height SURF_A)
                    var along = [(Double, Double)]()
                    for (jx, q) in offsets.enumerated() {
                        let a = Mat3.dot(q, nrm), lateral = Mat3.norm(Mat3.sub(q, Mat3.smul(nrm, a)))
                        along.append((a, nb[jx] < n && lateral < SURF_R && abs(a) < SURF_A ? weights[jx] : 0))
                    }
                    along.sort { $0.0 < $1.0 }
                    let total = along.reduce(0) { $0 + $1.1 }; var shift = 0.0     // weighted median of the offsets
                    if total > 0 { var cw = 0.0; for (a, x) in along { cw += x; if cw >= 0.5 * total { shift = a; break } } }
                    for dd in 0..<3 { updatedP[3 * ii + dd] = Float(Double(Pv[3 * i + dd]) + shift * Mat3.comp(nrm, dd)) }
                    shiftsP[i] = shift
                }
                for t in 0..<updated.count { Pv[3 * batchStart + t] = updated[t] }
            }
            if let d = dump { try Pv.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(d)_s\(it).f32")) } }
            let n0 = n; (Pv, Cv, NVF, WV) = voxelMean(Pv, Cv, NVF, WV)
            let am = shifts.map { abs($0) }.sorted()
            print(String(format: "single surface %d: shift along normal median %.1f mm, p90 %.1f mm; cubes %d -> %d", it + 1, median(am) * 1000, am[Int(0.9 * Double(am.count - 1))] * 1000, n0, WV.count))
        }
        // no carving before reseeding: carving after reseeding (7.) also checks surface points
        let gpu = GPU.shared; try gpu.load(src)
        let n = WV.count, P2 = Pv
        let Kb = gpu.buf([Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)])
        func Mi(_ k: Int) -> MTLBuffer { gpu.buf(Array(F.inv(k).prefix(12)).map { Float($0) }) }
        // 4. colors (GPU)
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
        // 5. gaussians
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
        var z = Mat3.sub(target, C); z = Mat3.smul(z, 1 / Mat3.norm(z)); var x = Mat3.cross(z, up); x = Mat3.smul(x, 1 / Mat3.norm(x)); let y = Mat3.cross(z, x)
        return [x.0, y.0, z.0, C.0, x.1, y.1, z.1, C.1, x.2, y.2, z.2, C.2, 0, 0, 0, 1]
    }

    /// Seed splat -> <place>/splat/init.ply (training starts from it and deletes it before saving the result).
    static func run(placeDir: String) throws {
        let files = PlaceFiles(placeDir), t0 = Date()
        let idx = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex)))
        let good = Set(try JSONDecoder().decode(Split.GoodFrames.self, from: Data(contentsOf: URL(fileURLWithPath: files.goodFrames))).good)
        let F = Frames(W: idx.tex[0], H: idx.tex[1], fx: idx.K[0], fy: idx.K[1], cx: idx.K[2], cy: idx.K[3], M: idx.images.map { $0.c2w }, names: idx.images.map { String($0.name.dropLast(4)) })
        let (Z0, SRC0, Z) = try prior(files, F, good); Progress.report(0.15)
        VOX = VOX_PX * PX                                                       // cube from the pixel size at the median depth
        print(String(format: "cube: %.1f px at median depth %.2f m (fx %.0f) = %.1f mm", VOX_PX, DMED, F.fx, VOX * 1000))
        var tex = [Int: Image8](), masks = [Int: [UInt8]]()
        for k in Z0.keys { tex[k] = try Image8.read(files.sessionTex(F.names[k])); masks[k] = try Image8.read(files.sessionMask(F.names[k]), channels: 1).px }
        var model = try surface(files, F, Z0, SRC0, Z, tex: tex, masks: masks); Progress.report(0.5)
        print(String(format: "seed points: %d (grid %.1f mm); %.0f s", model.n, VOX * 1000, Date().timeIntervalSince(t0)))
        model = try seed(files, F, Z0, tex, masks, model)
        model = try carveAll(F, Z0, model)
        try FileManager.default.createDirectory(atPath: files.splatDir, withIntermediateDirectories: true)
        try model.save(ply: files.initPLY)
        print(String(format: "DONE: seed splat of %d points -> %@/splat/init.ply; %.0f s", model.n, placeDir, Date().timeIntervalSince(t0)))
    }

    /// 7. Carving after reseeding: every CARVE_STEP-th good frame votes (da3c depth): “against” when the point lies in front of the seen
    /// surface (z < 0.95·z_pixel - 2 PX), “for” when it agrees with it (±5 % + 2 PX). Frame weight = DMED / point distance. Votes
    /// gathered in 24 direction bins (kernel carve) - frames from one spot make similar mistakes (e.g. a lamp chain against the wall behind it);
    /// a bin votes with the strength of its nearest frame, proportionally to the margin: strength × (against - for) / (against + for). A point is removed
    /// when the balance >= CARVE_MIN (0.5: one unanimous direction from <= 2× the median depth suffices - for areas filmed from one side only).
    static let CARVE_STEP = 3, CARVE_MIN: Float = 0.5
    /// Vote balance per point: sum over bins of strength × (against - for) / (against + for) (sums of frame weights).
    static func balance(_ viol: MTLBuffer, _ sup: MTLBuffer, _ mxw: MTLBuffer, _ n: Int) -> [Float] {
        let against = viol.ptr(Float16.self), agree = sup.ptr(Float16.self), strength = mxw.ptr(Float16.self)
        return (0..<n).map { i in
            var s: Float = 0
            for k in (24 * i)..<(24 * i + 24) { let v = Float(against[k]), u = Float(agree[k]); if v + u > 0 { s += Float(strength[k]) * (v - u) / (v + u) } }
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
        print(String(format: "carving after reseeding: removed %d of %d points (%.1f %%)", n - nk, n, Double(n - nk) / Double(n) * 100))
        return m.filtered(keep)
    }

    /// Depth jump in a JUMP_R×JUMP_R window (max - min > 10 %·max + 5 PX): DA3 blurs a jump over a dozen or so pixels (a ramp), a 3×3 window does not see it.
    /// Reseeding from the recording: every point must be confirmed by another good frame - at an angle >= CONFIRM_DEG from the source, with no depth jump at its
    /// pixel, with matching depth (otherwise points from distant frames and from frame corners, where DA3 smears thin objects, float in front of surfaces).
    static let JUMP_R = 15, CONFIRM_DEG = 15.0
    /// Edge ramp: in one of 4 directions (horizontal, vertical, diagonals) the pixel lies clearly (RAMP_T of depth) farther than the pixel RAMP_R px away
    /// on one side and closer than on the other - the intermediate depth of a blurred DA3 jump (chains). A thin object (a cable) is closer than
    /// both sides - it is not a ramp. Skipped in reseeding from the recording and virtual reseeding (prevents floating points in front of
    /// surfaces). Also catches slanted surfaces (approx. 18 % of pixels) - those are filled by reseeding from other frames.
    static let RAMP_R = 9, RAMP_T: Float = 0.05
    static func ramps(_ z: [Float], _ W: Int, _ H: Int) -> [Bool] {
        var o = [Bool](repeating: false, count: W * H); let r = RAMP_R
        for y in 0..<H { for x in 0..<W {
            let c = z[y * W + x]; if c <= 0 { continue }
            for (dx, dy) in [(1, 0), (0, 1), (1, 1), (1, -1)] {
                let x0 = x - r * dx, y0 = y - r * dy, x1 = x + r * dx, y1 = y + r * dy
                guard x0 >= 0, x0 < W, y0 >= 0, y0 < H, x1 >= 0, x1 < W, y1 >= 0, y1 < H else { continue }
                let a = z[y0 * W + x0], b = z[y1 * W + x1]; if a <= 0 || b <= 0 { continue }
                let betweenAB = c > a * (1 + RAMP_T) && c < b * (1 - RAMP_T), betweenBA = c > b * (1 + RAMP_T) && c < a * (1 - RAMP_T)
                if betweenAB || betweenBA { o[y * W + x] = true; break }
            }
        } }
        return o
    }

    static func jumps(_ z: [Float], _ W: Int, _ H: Int) -> [Bool] {
        let r = JUMP_R / 2
        // sliding-window min / max along rows, result transposed (applied twice = 2D window)
        func pass(_ a: [Float], _ w: Int, _ h: Int, _ f: (Float, Float) -> Float, _ initial: Float) -> [Float] {
            var o = [Float](repeating: 0, count: w * h)
            for y in 0..<h { for x in 0..<w { var m = initial; for d in max(0, x - r)...min(w - 1, x + r) { m = f(m, a[y * w + d]) }; o[x * h + y] = m } }
            return o
        }
        let zi = z.map { $0 > 0 ? $0 : 1e9 }                                    // no depth: ignored by min
        let mx = pass(pass(z, W, H, max, 0), H, W, max, 0), mn = pass(pass(zi, W, H, min, 1e9), H, W, min, 1e9)
        return (0..<(W * H)).map { mn[$0] < 1e8 && mx[$0] - mn[$0] > 0.10 * mx[$0] + Float(5 * PX) }
    }

    static func seed(_ files: PlaceFiles, _ F: Frames, _ Z0: [Int: [Float]], _ tex: [Int: Image8], _ masks: [Int: [UInt8]], _ m0: Gaussians) throws -> Gaussians {
        var model = m0; let W = F.W, H = F.H, ks = Z0.keys.sorted(), Wr = RES, Hr = RES * H / W
        let K: [Float] = [Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)].map { $0 * Float(Wr) / Float(W) }
        let sigLog = median(model.lsHost().map { Double($0) }), opLogit = median(model.opacHost().map { Double($0) })
        func alpha(_ c2w: [Double]) throws -> [Float] {
            let R: [Float] = [c2w[0], c2w[4], c2w[8], c2w[1], c2w[5], c2w[9], c2w[2], c2w[6], c2w[10]].map { Float($0) }
            let t: [Float] = (0..<3).map { i in Float(-(c2w[i] * c2w[3] + c2w[4 + i] * c2w[7] + c2w[8 + i] * c2w[11])) }
            return try autoreleasepool { try Render.render(model, R: R, t: t, K: K, W: Wr, H: Hr).A }   // GPU buffers freed immediately
        }
        let up: V3 = (0, 1, 0); var virt = [[Double]]()                         // c2w of the virtual views
        for k in stride(from: 0, to: ks.count, by: VSTEP).map({ ks[$0] }) {
            let m = F.M[k], C: V3 = (m[3], m[7], m[11]), forward: V3 = (m[2], m[6], m[10])
            var flatForward = Mat3.sub(forward, Mat3.smul(up, Mat3.dot(forward, up)))                 // horizontal viewing direction
            flatForward = Mat3.smul(flatForward, 1 / max(Mat3.norm(flatForward), 1e-6))
            let side = Mat3.cross(up, flatForward)
            for yaw in [90.0, 180, 270] {
                let a = yaw * .pi / 180; virt.append(lookAt(C, Mat3.add(C, Mat3.add(Mat3.smul(flatForward, cos(a)), Mat3.smul(side, sin(a)))), up))
            }
            for p in [PITCH, -PITCH] {
                let b = p * .pi / 180; virt.append(lookAt(C, Mat3.add(C, Mat3.add(Mat3.smul(flatForward, cos(b)), Mat3.smul(up, sin(b)))), up))
            }
        }
        let camCenters = ks.map { (F.M[$0][3], F.M[$0][7], F.M[$0][11]) }, camDirs = ks.map { (F.M[$0][2], F.M[$0][6], F.M[$0][10]) }
        print("reseeding: recording frames \(ks.count) (every \(SEED_STEP)th), virtual views \(virt.count)")
        let gpu = GPU.shared
        var rampMasks = [[Bool]](repeating: [], count: ks.count)                  // edge ramps of all frames
        DispatchQueue.concurrentPerform(iterations: ks.count) { j in rampMasks[j] = ramps(Z0[ks[j]]!, W, H) }
        let rampOf = Dictionary(uniqueKeysWithValues: ks.enumerated().map { ($1, rampMasks[$0]) })
        print(String(format: "edge ramps: %.1f %% of pixels", Double(rampMasks.reduce(0) { $0 + $1.filter { $0 }.count }) / Double(ks.count * W * H) * 100))
        // virtual reseeding: only pixels inside the mask and outside ramps vote (like reseeding from the recording)
        let allZ = gpu.buf(ks.flatMap { Z0[$0]! }), allI = gpu.buf(ks.flatMap { tex[$0]!.px })
        let allM = gpu.buf(ks.flatMap { k -> [UInt8] in let mk = masks[k]!, rp = rampOf[k]!; return (0..<(W * H)).map { mk[$0] > 0 && !rp[$0] ? 255 : 0 } })
        let slot = Dictionary(uniqueKeysWithValues: ks.enumerated().map { ($1, $0) })
        let allMi = gpu.buf(ks.flatMap { Array(F.inv($0).prefix(12)).map { Float($0) } })
        let allJ: MTLBuffer = {                                                 // depth jumps of all frames (for reseeding confirmation)
            let b = gpu.zeros(ks.count * W * H), o = b.ptr(UInt8.self)
            DispatchQueue.concurrentPerform(iterations: ks.count) { j in let e = jumps(Z0[ks[j]]!, W, H); for p in 0..<(W * H) where e[p] { o[j * W * H + p] = 1 } }
            return b
        }()
        let tv = gpu.buf((0..<240).map { Float(DMED * exp(log(0.09) + (log(3.6) - log(0.09)) * Double($0) / 239)) })   // 0.09-3.6 × median depth
        func report(_ tag: String) throws {
            var out = [String]()
            for (lab, vs) in [("recording", stride(from: 0, to: ks.count, by: 20).map { F.M[ks[$0]] }), ("virtual", stride(from: 0, to: virt.count, by: 3).map { virt[$0] })] {
                var tr = 0.0, low = 0.0, cntp = 0.0
                for v in vs { let a = try alpha(v); for x in a { tr += Double(1 - x); if x < 0.5 { low += 1 } }; cntp += Double(a.count) }
                out.append(String(format: "%@: see-through %.2f %%, pixels with opacity < 0.5: %.2f %%", lab, tr / cntp * 100, low / cntp * 100))
            }
            print("[\(tag)] " + out.joined(separator: "; ") + "; points \(model.n)")
        }
        func addPoints(_ P: [Double], _ Cc: [Float]) -> Int {
            if P.isEmpty { return 0 }
            // at most one new point per VOX cube, only in cubes without an existing gaussian
            let mh = model.meansHost(); var occupied = Set<[Int64]>()
            let vxf = Float(VOX), vxd = VOX
            func cellF(_ a: Float) -> Int64 { Int64(floor(a / vxf)) }
            func cellD(_ a: Double) -> Int64 { Int64(floor(a / vxd)) }
            for i in 0..<model.n { occupied.insert([cellF(mh[3 * i]), cellF(mh[3 * i + 1]), cellF(mh[3 * i + 2])]) }
            let n = P.count / 3; var firstInCell = [[Int64]: Int]()
            for i in 0..<n { let k = [cellD(P[3 * i]), cellD(P[3 * i + 1]), cellD(P[3 * i + 2])]; if firstInCell[k] == nil { firstInCell[k] = i } }
            let sel = firstInCell.filter { !occupied.contains($0.key) }
                .sorted { a, b in                                               // deterministic order: by cube (x, y, z)
                    a.key[0] != b.key[0] ? a.key[0] < b.key[0] : a.key[1] != b.key[1] ? a.key[1] < b.key[1] : a.key[2] < b.key[2]
                }
                .map { $0.value }
            if sel.isEmpty { return 0 }
            model = model.appending(means: sel.flatMap { i in (0..<3).map { Float(P[3 * i + $0]) } }, ls: Float(sigLog), opac: Float(opLogit),
                                    dc: sel.flatMap { i in (0..<3).map { (Cc[3 * i + $0] - 0.5) / C0 } })
            return sel.count
        }
        try report("start")
        let gx = (0..<(Wr * Hr)).map { Double($0 % Wr) }, gy = (0..<(Wr * Hr)).map { Double($0 / Wr) }
        for it in 0..<SEED_IT {
            var Pn = [Double](), Cn = [Float](), Pj = [Float](), Cj = [Float](), Oj = [Float]()
            for k in stride(from: it % SEED_STEP, to: ks.count, by: SEED_STEP).map({ ks[$0] }) {    // views from the recording
                let a = try alpha(F.M[k]), z = Z0[k]!, mk = masks[k]!, im = tex[k]!, m = F.M[k], rp = rampOf[k]!
                for p in 0..<(Wr * Hr) where a[p] < 0.5 && mk[p] > 127 && Double(z[p]) > 10 * PX && !rp[p] {
                    let zz = Double(z[p]), xc = (gx[p] + 0.5 - Double(K[2])) / Double(K[0]) * zz, yc = (gy[p] + 0.5 - Double(K[3])) / Double(K[1]) * zz
                    let (wx, wy, wz) = toWorld(m, xc, yc, zz)
                    let c = [Float(im.px[3 * p + 2]) / 255, Float(im.px[3 * p + 1]) / 255, Float(im.px[3 * p]) / 255]
                    Pj += [Float(wx), Float(wy), Float(wz)]; Cj += c; Oj += [Float(m[3]), Float(m[7]), Float(m[11])]
                }
            }
            if !Pj.isEmpty {                                                    // only those confirmed from another direction
                let nj = Pj.count / 3, ok = gpu.zeros(nj)
                gpu.run("confirm", nj, [gpu.buf(Pj), gpu.buf(Oj), allMi, gpu.buf([Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)]), allZ,
                                        Int32(ks.count), Int32(W), Int32(H), Float(cos(CONFIRM_DEG * .pi / 180)), ok, allJ])
                let confirmed = ok.ptr(UInt8.self); var nc = 0
                for i in 0..<nj where confirmed[i] != 0 { Pn += (0..<3).map { Double(Pj[3 * i + $0]) }; Cn += Cj[(3 * i)..<(3 * i + 3)]; nc += 1 }
                print(String(format: "reseeding from the recording: confirmed %d of %d (%.0f %%)", nc, nj, Double(nc) / Double(nj) * 100))
            }
            let n1 = addPoints(Pn, Cn); Pn = []; Cn = []
            for c2w in virt { try autoreleasepool {                             // virtual views
                let a = try alpha(c2w); let holes = (0..<(Wr * Hr)).filter { a[$0] < 0.5 }
                if holes.count < 4 { return }
                var dirs = [Float]()
                for p in holes {
                    let r = ((gx[p] + 0.5 - Double(K[2])) / Double(K[0]), (gy[p] + 0.5 - Double(K[3])) / Double(K[1]))
                    let d = (c2w[0] * r.0 + c2w[1] * r.1 + c2w[2], c2w[4] * r.0 + c2w[5] * r.1 + c2w[6], c2w[8] * r.0 + c2w[9] * r.1 + c2w[10])
                    let l = Mat3.norm(d); dirs += [Float(d.0 / l), Float(d.1 / l), Float(d.2 / l)]
                }
                let C: V3 = (c2w[3], c2w[7], c2w[11]), vdir: V3 = (c2w[2], c2w[6], c2w[10])
                // candidate frames: nearest by (distance + viewing angle in degrees / 60)
                let order = (0..<ks.count).map { j -> (Double, Int) in
                    let angleDeg = acos(max(-1, min(1, Mat3.dot(camDirs[j], vdir)))) * 180 / .pi
                    return (Mat3.norm(Mat3.sub(camCenters[j], C)) + angleDeg / 60, j)
                }.sorted { $0.0 < $1.0 }
                let cand = order.prefix(NCAND).map { ks[$0.1] }
                let Ms = cand.flatMap { Array(F.inv($0).prefix(12)).map { Float($0) } }
                let out = gpu.zeros(holes.count * 28)
                gpu.run("march", holes.count, [gpu.buf(dirs), gpu.buf([Float(C.0), Float(C.1), Float(C.2)]), tv, gpu.buf(Ms), gpu.buf([Float(F.fx), Float(F.fy), Float(F.cx), Float(F.cy)]),
                                               allZ, allM, allI, gpu.buf(cand.map { Int32(slot[$0]!) }), Int32(cand.count), Int32(W), Int32(H), Int32(CONF), out])
                let o = out.floats(holes.count * 7)                             // row: found, position (3), color (3)
                for i in 0..<holes.count where o[7 * i] > 0 { Pn += [Double(o[7 * i + 1]), Double(o[7 * i + 2]), Double(o[7 * i + 3])]; Cn += [o[7 * i + 4], o[7 * i + 5], o[7 * i + 6]] }
            } }
            let n2 = addPoints(Pn, Cn)
            Progress.report(0.5 + 0.5 * Double(it + 1) / Double(SEED_IT))
            print("pass \(it + 1): reseeded from the recording \(n1), from virtual views \(n2)")
            try report("after pass \(it + 1)")
        }
        return model
    }
}
