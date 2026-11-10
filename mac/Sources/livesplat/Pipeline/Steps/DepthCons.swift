// Step 9: consistent depth for all frames at once. For each good frame a smooth log-depth correction
// c_k (grid of GW×GH control points, bilinear interpolation), computed jointly (Adam, full batch, IT iterations):
//   - points: log(z_k·e^c_k) = log(z_point) at the pixels of the frame's COLMAP points, Cauchy SP;
//   - pair agreement: pixel of frame i -> 3D -> frame j: log(depth in j) = log(z_j·e^c_j) at the hit pixel, Cauchy SC, gate GATE;
//     pairs: temporal neighbors (±4, ±12) and from other loops (position < PAIR_D m, direction < PAIR_A°, gap > 60 frames);
//   - grid smoothness (W_SM) and a weak prior c = 0 (W_0).
// Pixel and point samples drawn with SplitMix64; gradients computed by hand (exact analytic gradients, including the path
// through the position of the hit pixel in frame j). Writes <D>/session/depth/da3c/<frame>.bin (uint16 mm + source byte: 2 = COLMAP point
// within radius SRC_R px, 1 = interpolated depth).
import Foundation
import Metal

enum DepthCons {
    static let GW = 32, GH = 24, DS = 2
    static let SP: Float = 0.02, SC: Float = 0.02, GATE: Float = 0.15, W_SM: Float = 1.0, W_0: Float = 1e-3
    static let PAIR_D = 0.6, PAIR_A = 35.0, NPAIR = 3, NS = 600, NPT = 300, IT = 1500, SRC_R = 25

    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    struct P { int W, H, GW, GH; float fx, fy, cx, cy, sc, sp, gate; };

    // c_f(u, v): grid f, u, v in map pixels; weights and indices of 4 nodes, derivatives w.r.t. u, v (0 when clamped)
    inline float field(device const float* G, constant P& p, int f, float u, float v, thread int* id, thread float* w, thread float& du, thread float& dv) {
        float gx0 = u / p.W * (p.GW - 1), gy0 = v / p.H * (p.GH - 1);
        float hx = p.GW - 1 - 1e-4f, hy = p.GH - 1 - 1e-4f;
        float gx = clamp(gx0, 0.0f, hx), gy = clamp(gy0, 0.0f, hy);
        int x0 = int(floor(gx)), y0 = int(floor(gy)); float ax = gx - x0, ay = gy - y0;
        int b = f * p.GH * p.GW;
        id[0] = b + y0 * p.GW + x0; id[1] = id[0] + 1; id[2] = id[0] + p.GW; id[3] = id[2] + 1;
        w[0] = (1 - ax) * (1 - ay); w[1] = ax * (1 - ay); w[2] = (1 - ax) * ay; w[3] = ax * ay;
        float g0 = G[id[0]], g1 = G[id[1]], g2 = G[id[2]], g3 = G[id[3]];
        float dax = (gx0 >= 0 && gx0 <= hx) ? float(p.GW - 1) / p.W : 0, day = (gy0 >= 0 && gy0 <= hy) ? float(p.GH - 1) / p.H : 0;
        du = ((1 - ay) * (g1 - g0) + ay * (g3 - g2)) * dax; dv = ((1 - ax) * (g2 - g0) + ax * (g3 - g1)) * day;
        return w[0] * g0 + w[1] * g1 + w[2] * g2 + w[3] * g3;
    }

    // pair (i, j, p): residual r, ok; mode 1: gradient into grids (unnormalized), loss sum and ok count
    kernel void pairs(device const int* S [[buffer(0)]], device const float* Z [[buffer(1)]], device const float* G [[buffer(2)]],
                      device const float* M [[buffer(3)]], device const float* Mi [[buffer(4)]], constant P& p [[buffer(5)]],
                      device float* R [[buffer(6)]], device uchar* OK [[buffer(7)]], device atomic_float* dG [[buffer(8)]],
                      device atomic_float* acc [[buffer(9)]], constant int& mode [[buffer(10)]], uint s [[thread_position_in_grid]]) {
        int i = S[3 * s], j = S[3 * s + 1], pixel = S[3 * s + 2];
        int WH = p.W * p.H;
        float vi = float(pixel / p.W) + 0.5f, ui = float(pixel % p.W) + 0.5f;
        int idi[4]; float wi[4]; float dui, dvi;
        float fi = field(G, p, i, ui, vi, idi, wi, dui, dvi);
        float zi = Z[i * WH + pixel] * exp(fi);
        float dx = (ui - p.cx) / p.fx, dy = (vi - p.cy) / p.fy;
        device const float* m = M + 12 * i; device const float* n = Mi + 12 * j;
        float3 a = float3(m[0] * dx + m[1] * dy + m[2], m[4] * dx + m[5] * dy + m[6], m[8] * dx + m[9] * dy + m[10]);   // Rᵢ·(dx, dy, 1)
        float3 xw = a * zi + float3(m[3], m[7], m[11]);
        float3 A = float3(n[0] * a.x + n[1] * a.y + n[2] * a.z, n[4] * a.x + n[5] * a.y + n[6] * a.z, n[8] * a.x + n[9] * a.y + n[10] * a.z);
        float3 Y = float3(n[0] * xw.x + n[1] * xw.y + n[2] * xw.z + n[3], n[4] * xw.x + n[5] * xw.y + n[6] * xw.z + n[7], n[8] * xw.x + n[9] * xw.y + n[10] * xw.z + n[11]);
        float q = Y.z, qc = max(q, 1e-3f);
        float u2 = p.fx * Y.x / qc + p.cx, v2 = p.fy * Y.y / qc + p.cy;
        bool ok = (q > 0.1f) && (u2 >= 0) && (u2 < p.W) && (v2 >= 0) && (v2 < p.H);
        int hitPixel = int(clamp(v2, 0.0f, float(p.H - 1))) * p.W + int(clamp(u2, 0.0f, float(p.W - 1)));
        float rawZj = Z[j * WH + hitPixel]; ok = ok && rawZj > 0;
        float uc = clamp(u2, 0.0f, p.W - 1e-3f), vc = clamp(v2, 0.0f, p.H - 1e-3f);
        int idj[4]; float wj[4]; float duj, dvj;
        float fj = field(G, p, j, uc, vc, idj, wj, duj, dvj);
        float zj = rawZj * exp(fj);
        float r = log(qc) - log(max(zj, 1e-3f));
        ok = ok && fabs(r) < p.gate;
        if (mode == 0) { R[s] = r; OK[s] = ok ? 1 : 0; return; }
        if (!ok) return;
        atomic_fetch_add_explicit(&acc[0], log(1 + (r / p.sc) * (r / p.sc)), memory_order_relaxed);
        atomic_fetch_add_explicit(&acc[1], 1.0f, memory_order_relaxed);
        float g = 2 * r / (p.sc * p.sc + r * r);
        // dr/dzi: log q and the position of the hit pixel in j (u2, v2 via q and Y)
        float du2 = (u2 >= 0 && u2 <= p.W - 1e-3f) ? p.fx * (A.x * q - Y.x * A.z) / (q * q) : 0;
        float dv2 = (v2 >= 0 && v2 <= p.H - 1e-3f) ? p.fy * (A.y * q - Y.y * A.z) / (q * q) : 0;
        float dfj_dzi = duj * du2 + dvj * dv2;
        bool zjClamped = zj <= 1e-3f;
        float drdzi = A.z / q - (zjClamped ? 0 : dfj_dzi);
        float gi = g * drdzi * zi;
        for (int k = 0; k < 4; k++) atomic_fetch_add_explicit(&dG[idi[k]], gi * wi[k], memory_order_relaxed);
        if (!zjClamped) for (int k = 0; k < 4; k++) atomic_fetch_add_explicit(&dG[idj[k]], -g * wj[k], memory_order_relaxed);
    }

    kernel void points(device const int* F [[buffer(0)]], device const float* U [[buffer(1)]], device const float* V [[buffer(2)]],
                       device const float* PZ [[buffer(3)]], device const float* Z [[buffer(4)]], device const float* G [[buffer(5)]],
                       constant P& p [[buffer(6)]], device float* R [[buffer(7)]], device uchar* OK [[buffer(8)]],
                       device atomic_float* dG [[buffer(9)]], device atomic_float* acc [[buffer(10)]], constant int& mode [[buffer(11)]],
                       uint s [[thread_position_in_grid]]) {
        int f = F[s]; float u = U[s], v = V[s];
        int pixel = int(clamp(v, 0.0f, float(p.H - 1))) * p.W + int(clamp(u, 0.0f, float(p.W - 1)));
        float zz = Z[f * p.W * p.H + pixel]; bool ok = zz > 0;
        int id[4]; float w[4]; float du, dv;
        float fv = field(G, p, f, u, v, id, w, du, dv);
        float x = zz * exp(fv); float r = log(max(x, 1e-3f)) - log(PZ[s]);
        if (mode == 0) { R[s] = r; OK[s] = ok ? 1 : 0; return; }
        if (!ok) return;
        atomic_fetch_add_explicit(&acc[2], log(1 + (r / p.sp) * (r / p.sp)), memory_order_relaxed);
        atomic_fetch_add_explicit(&acc[3], 1.0f, memory_order_relaxed);
        if (x <= 1e-3f) return;
        float g = 2 * r / (p.sp * p.sp + r * r);
        for (int k = 0; k < 4; k++) atomic_fetch_add_explicit(&dG[id[k]], g * w[k], memory_order_relaxed);
    }

    // total gradient (pairs / count, points / count, smoothness, prior) and an Adam step (standard Adam, lr 0.01)
    kernel void adam(device float* G [[buffer(0)]], device float* dGp [[buffer(1)]], device float* dGq [[buffer(2)]],
                     device float* acc [[buffer(3)]], device float* m1 [[buffer(4)]], device float* m2 [[buffer(5)]],
                     constant P& p [[buffer(6)]], constant int& N [[buffer(7)]], constant int& t [[buffer(8)]],
                     constant float& wsm [[buffer(9)]], constant float& w0 [[buffer(10)]], device float* sm [[buffer(11)]],
                     uint k [[thread_position_in_grid]]) {
        int x = k % p.GW, y = (k / p.GW) % p.GH;
        float g = dGp[k] / max(acc[1], 1.0f) + dGq[k] / max(acc[3], 1.0f);
        // n1, n2: number of vertical / horizontal neighbor differences (normalization)
        float n1 = float(N) * (p.GH - 1) * p.GW, n2 = float(N) * p.GH * (p.GW - 1), smoothCoef = wsm / (p.sc * p.sc) * 1e-2f;
        float gs = 0;                                                         // gradient of the smoothness term
        if (y > 0) gs += 2 * (G[k] - G[k - p.GW]) / n1;
        if (y < p.GH - 1) gs -= 2 * (G[k + p.GW] - G[k]) / n1;
        if (x > 0) gs += 2 * (G[k] - G[k - 1]) / n2;
        if (x < p.GW - 1) gs -= 2 * (G[k + 1] - G[k]) / n2;
        g += smoothCoef * gs + w0 / (p.sc * p.sc) * 2 * G[k] / (float(N) * p.GH * p.GW);
        if (y < p.GH - 1) sm[k] = (G[k + p.GW] - G[k]) * (G[k + p.GW] - G[k]) / n1; else sm[k] = 0;   // for the smoothness report
        if (x < p.GW - 1) sm[k] += (G[k + 1] - G[k]) * (G[k + 1] - G[k]) / n2;
        float b1 = 0.9f, b2 = 0.999f;
        m1[k] = b1 * m1[k] + (1 - b1) * g; m2[k] = b2 * m2[k] + (1 - b2) * g * g;
        float bc1 = 1 - pow(b1, float(t)), bc2 = 1 - pow(b2, float(t));
        G[k] -= 0.01f / bc1 * m1[k] / (sqrt(m2[k]) / sqrt(bc2) + 1e-8f);
        dGp[k] = 0; dGq[k] = 0;
    }
    """

    struct Params { var W, H, GW, GH: Int32; var fx, fy, cx, cy, sc, sp, gate: Float }

    static func run(D: String) throws {
        let sessionDir = "\(D)/session", inDir = "\(sessionDir)/depth/da3p", outDir = "\(sessionDir)/depth/da3c", t0 = Date()
        let index = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: "\(sessionDir)/index.json")))
        let good = Set(try JSONDecoder().decode(Split.GoodFrames.self, from: Data(contentsOf: URL(fileURLWithPath: "\(sessionDir)/good_frames.json"))).good)
        let pointsByName = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: "\(sessionDir)/points.json")))
        let images = index.images.filter { good.contains($0.name) }, N = images.count
        let W0 = index.tex[0], H0 = index.tex[1], W = W0 / DS, H = H0 / DS
        var Z = [Float](repeating: 0, count: N * W * H)
        for (i, im) in images.enumerated() {
            let z = try Split.readDepth("\(inDir)/\(im.name.dropLast(4)).bin", W0 * H0)
            for y in 0..<H { for x in 0..<W { Z[i * W * H + y * W + x] = z[(y * DS + DS / 2) * W0 + x * DS + DS / 2] } }   // center of the DS×DS block
        }
        let M = images.map { $0.c2w }
        let C = M.map { [$0[3], $0[7], $0[11]] }, viewDir = M.map { [$0[2], $0[6], $0[10]] }
        // pairs
        var pairs = Set<[Int]>()
        for i in 0..<N {
            for d in [4, 12] where i + d < N { pairs.insert([i, i + d]); pairs.insert([i + d, i]) }
            var candidates = [(Double, Int)]()
            for j in 0..<N {
                let dist = norm(sub(C[j], C[i])), ang = acos(max(-1, min(1, dot(viewDir[j], viewDir[i])))) * 180 / .pi
                if dist < PAIR_D && ang < PAIR_A && abs(j - i) > 60 { candidates.append((dist + ang / 100, j)) }
            }
            for (_, j) in candidates.sorted(by: { $0.0 < $1.0 }).prefix(NPAIR) { pairs.insert([i, j]); pairs.insert([j, i]) }
        }
        let pairList = pairs.sorted { $0[0] != $1[0] ? $0[0] < $1[0] : $0[1] < $1[1] }
        print("frames \(N), pairs \(pairList.count) (of which from other loops \(pairList.filter { abs($0[0] - $0[1]) > 60 }.count))")
        let valid = (0..<N).map { i in (0..<(W * H)).filter { Z[i * W * H + $0] > 0 } }
        var rng = SplitMix(0)
        /// for each pair (i, j): n distinct pixels of frame i with depth, as triples (i, j, pixel)
        func samples(_ n: Int) -> [Int32] {
            var out = [Int32]()
            for pr in pairList where valid[pr[0]].count >= n {
                for v in rng.distinct(valid[pr[0]].count, n) { out += [Int32(pr[0]), Int32(pr[1]), Int32(valid[pr[0]][v])] }
            }
            return out
        }
        let trainSamples = samples(NS), evalSamples = samples(200)
        var ptFrame = [Int32](), ptU = [Float](), ptV = [Float](), ptZ = [Float]()
        for (i, im) in images.enumerated() {
            guard let pp = pointsByName[im.name], !pp.isEmpty else { continue }
            for k in rng.distinct(pp.count, min(pp.count, NPT * 2)) {
                ptFrame.append(Int32(i)); ptU.append(Float(pp[k][0] / Double(DS))); ptV.append(Float(pp[k][1] / Double(DS))); ptZ.append(Float(pp[k][2]))
            }
        }
        let isTrain = (0..<ptFrame.count).map { _ in rng.next() >> 63 == 0 }   // random half of the points for training, the rest for the report
        func pick<T>(_ a: [T], _ m: Bool) -> [T] { zip(a, isTrain).filter { $0.1 == m }.map { $0.0 } }
        // GPU
        let gpu = GPU.shared; try gpu.load(src)
        let Kds = index.K.map { Float($0 / Double(DS)) }
        var params = Params(W: Int32(W), H: Int32(H), GW: Int32(GW), GH: Int32(GH), fx: Kds[0], fy: Kds[1], cx: Kds[2], cy: Kds[3], sc: SC, sp: SP, gate: GATE)
        let bParams = gpu.dev.makeBuffer(bytes: &params, length: MemoryLayout<Params>.stride, options: .storageModeShared)!
        let c2wF = M.flatMap { m in (0..<12).map { Float(m[$0]) } }
        let w2cF = M.flatMap { m -> [Float] in                                   // inverse in Double, then Float (like np.linalg.inv -> float32)
            let R: M3 = [[m[0], m[1], m[2]], [m[4], m[5], m[6]], [m[8], m[9], m[10]]], c = [m[3], m[7], m[11]], Rt = tr(R), t = scale(mv(Rt, c), -1)
            return [Rt[0][0], Rt[0][1], Rt[0][2], t[0], Rt[1][0], Rt[1][1], Rt[1][2], t[1], Rt[2][0], Rt[2][1], Rt[2][2], t[2]].map { Float($0) }
        }
        let bZ = gpu.buf(Z), bM = gpu.buf(c2wF), bMi = gpu.buf(w2cF), nG = N * GH * GW
        let G = gpu.zeros(nG * 4), dGp = gpu.zeros(nG * 4), dGq = gpu.zeros(nG * 4), m1 = gpu.zeros(nG * 4), m2 = gpu.zeros(nG * 4), sm = gpu.zeros(nG * 4)
        let acc = gpu.zeros(16)
        let bTr = gpu.buf(trainSamples), bEv = gpu.buf(evalSamples), nTr = trainSamples.count / 3, nEv = evalSamples.count / 3
        let trainPts = (gpu.buf(pick(ptFrame, true)), gpu.buf(pick(ptU, true)), gpu.buf(pick(ptV, true)), gpu.buf(pick(ptZ, true))), nTrainPts = pick(ptFrame, true).count
        let evalPts = (gpu.buf(pick(ptFrame, false)), gpu.buf(pick(ptU, false)), gpu.buf(pick(ptV, false)), gpu.buf(pick(ptZ, false))), nEvalPts = pick(ptFrame, false).count
        let pairRes = gpu.zeros(nEv * 4), pairOK = gpu.zeros(nEv), pointRes = gpu.zeros(nEvalPts * 4), pointOK = gpu.zeros(nEvalPts), dummy = gpu.zeros(4)

        func report(_ tag: String) {
            gpu.run("pairs", nEv, [bEv, bZ, G, bM, bMi, bParams, pairRes, pairOK, dummy, dummy, Int32(0)])
            gpu.run("points", nEvalPts, [evalPts.0, evalPts.1, evalPts.2, evalPts.3, bZ, G, bParams, pointRes, pointOK, dummy, dummy, Int32(0)])
            let r = pairRes.floats(nEv), ok = UnsafeBufferPointer(start: pairOK.ptr(UInt8.self), count: nEv)
            let a = (0..<nEv).filter { ok[$0] != 0 }.map { Double(abs(r[$0])) }
            var loopRes = [Double]()
            for s in 0..<nEv where ok[s] != 0 { let di: Int32 = evalSamples[3 * s] - evalSamples[3 * s + 1]; if abs(di) > 60 { loopRes.append(Double(abs(r[s]))) } }
            let rp = pointRes.floats(nEvalPts), okp = UnsafeBufferPointer(start: pointOK.ptr(UInt8.self), count: nEvalPts)
            let ap = (0..<nEvalPts).filter { okp[$0] != 0 }.map { Double(abs(rp[$0])) }
            func quantile(_ x: [Double], _ f: Double) -> Double { let s = x.sorted(); let pos = f * Double(s.count - 1); let i = Int(pos); return i + 1 < s.count ? s[i] + (s[i + 1] - s[i]) * (pos - Double(i)) : s[i] }
            print(String(format: "%@: pair mismatch median %.2f %%, p90 %.2f %% (from other loops %.2f %%, p90 %.2f %%), within gate %.0f %%; points: median |Δ| %.2f %%",
                         tag, quantile(a, 0.5) * 100, quantile(a, 0.9) * 100, quantile(loopRes, 0.5) * 100, quantile(loopRes, 0.9) * 100, Double(a.count) / Double(nEv) * 100, quantile(ap, 0.5) * 100))
        }
        report("before")
        for it in 0..<IT {
            memset(acc.contents(), 0, 16)
            gpu.batch { c in
                gpu.run("pairs", nTr, [bTr, bZ, G, bM, bMi, bParams, dummy, dummy, dGp, acc, Int32(1)], cmd: c)
                gpu.run("points", nTrainPts, [trainPts.0, trainPts.1, trainPts.2, trainPts.3, bZ, G, bParams, dummy, dummy, dGq, acc, Int32(1)], cmd: c)
                gpu.run("adam", nG, [G, dGp, dGq, acc, m1, m2, bParams, Int32(N), Int32(it + 1), W_SM, W_0, sm], cmd: c)
            }
            if it % 25 == 0 { Progress.report(Double(it) / Double(IT)) }
            if it % 250 == 0 || it == IT - 1 {
                let a = acc.floats(4), g = G.floats(nG).map { abs($0) }.sorted(), s = sm.floats(nG).reduce(0, +)
                print(String(format: "it %d: pairs %.3f, points %.3f, smoothness %.2e, |c| p95 %.1f %%; %.0f s", it, a[0] / max(a[1], 1), a[2] / max(a[3], 1), s,
                             g[Int(0.95 * Double(nG - 1))] * 100, Date().timeIntervalSince(t0)))
            }
        }
        report("after")
        // write at full resolution: correction upscaled bilinearly (align_corners), source byte from radius SRC_R around points
        try FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        let grid = G.floats(nG)
        for (i, im) in images.enumerated() {
            let base = im.name.dropLast(4)
            let z = try Split.readDepth("\(inDir)/\(base).bin", W0 * H0)
            var nearPoint = [Bool](repeating: false, count: W0 * H0)
            for p in pointsByName[im.name] ?? [] { nearPoint[min(max(Int(p[1]), 0), H0 - 1) * W0 + min(max(Int(p[0]), 0), W0 - 1)] = true }
            nearPoint = Masks.dilate(nearPoint, W0, H0, 2 * SRC_R + 1)
            var out = Data(count: W0 * H0 * 3)
            out.withUnsafeMutableBytes { b in
                let depthMM = b.bindMemory(to: UInt16.self), sourceByte = b.baseAddress!.advanced(by: W0 * H0 * 2).assumingMemoryBound(to: UInt8.self)
                for y in 0..<H0 {
                    let gy = Float(y) * Float(GH - 1) / Float(H0 - 1); let y0 = min(Int(gy), GH - 2), ay = gy - Float(y0)
                    for x in 0..<W0 {
                        let gx = Float(x) * Float(GW - 1) / Float(W0 - 1); let x0 = min(Int(gx), GW - 2), ax = gx - Float(x0)
                        let node00 = i * GH * GW + y0 * GW + x0
                        let correction = (1 - ax) * (1 - ay) * grid[node00] + ax * (1 - ay) * grid[node00 + 1] + (1 - ax) * ay * grid[node00 + GW] + ax * ay * grid[node00 + GW + 1]
                        let v: Float = z[y * W0 + x] > 0 ? z[y * W0 + x] * exp(correction) : 0           // computed in Float32
                        depthMM[y * W0 + x] = UInt16(max(0, min(65535, v * 1000)))
                        sourceByte[y * W0 + x] = v > 0 ? (nearPoint[y * W0 + x] ? 2 : 1) : 0
                    }
                }
            }
            try out.write(to: URL(fileURLWithPath: "\(outDir)/\(base).bin"))
        }
        print(String(format: "DONE: %@: %d frames; %.0f s", outDir, N, Date().timeIntervalSince(t0)))
    }
}
