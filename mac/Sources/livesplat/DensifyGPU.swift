// Dogęszczanie na GPU (zamiast pętli CPU w Train.swift densify): flagi gaussianów (usuwany / gorący / duży), progi, listy klonów i
// podziałów (skan), nowe wiersze z szumem SplitMix64 liczonym na GPU (ten sam ciąg co CPU: wartość t od stanu s = mix(s + γ·(t+1))),
// zwarcie tablic (zachowane wiersze -> bufor roboczy -> z powrotem) i dopisanie nowych na końcu. Bufory robocze z puli, bez alokacji
// po pierwszym razie.
import Foundation
import Metal

extension Trainer {
    static let densSrc = """
    #include <metal_stdlib>
    using namespace metal;
    // fl: bit 0 zostaje (krycie > PRUNE, rozmiar < MAX), bit 1 gorący (średni gradient > THR), bit 2 duży (> 1 % sceny)
    kernel void dens_flags(device const float* ga [[buffer(0)]], device const float* gc [[buffer(1)]], device const float* op [[buffer(2)]],
                           device const float* ls [[buffer(3)]], device float* g [[buffer(4)]], device uchar* fl [[buffer(5)]], constant int& n [[buffer(6)]],
                           constant float& thr [[buffer(7)]], constant float& lmax [[buffer(8)]], constant float& lbig [[buffer(9)]], constant float& prune [[buffer(10)]],
                           uint i [[thread_position_in_grid]]) {
        if ((int)i >= n) return;
        float gi = ga[i] / max(gc[i], 1.0f), mx = max(max(ls[3 * i], ls[3 * i + 1]), ls[3 * i + 2]);
        bool keep = 1.0f / (1.0f + exp(-op[i])) > prune && mx < lmax, hot = gi > thr && keep;
        g[i] = gi; fl[i] = uchar((keep ? 1 : 0) | (hot ? 2 : 0) | (mx > lbig ? 4 : 0));
    }
    // ostateczne flagi (próg największych gradientów, miejsce): zostaje / klon / podział jako 0-1 do skanów
    kernel void dens_final(device const float* g [[buffer(0)]], device const uchar* fl [[buffer(1)]], device uint* kU [[buffer(2)]], device uint* cU [[buffer(3)]],
                           device uint* sU [[buffer(4)]], constant int& n [[buffer(5)]], constant float& g2 [[buffer(6)]], constant int& useG2 [[buffer(7)]],
                           constant int& room [[buffer(8)]], uint i [[thread_position_in_grid]]) {
        if ((int)i >= n) return;
        uchar f = fl[i]; bool hot = (f & 2) && (!useG2 || g[i] >= g2) && room > 0, big = f & 4;
        bool cl = hot && !big, sp = hot && big;
        kU[i] = ((f & 1) && !sp) ? 1 : 0; cU[i] = cl ? 1 : 0; sU[i] = sp ? 1 : 0;
    }
    kernel void dens_index(device const uint* f [[buffer(0)]], device const uint* off [[buffer(1)]], device uint* idx [[buffer(2)]], constant int& n [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) { if ((int)i < n && f[i]) idx[off[i]] = i; }
    inline ulong smix(ulong z) { z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul; z = (z ^ (z >> 27)) * 0x94D049BB133111EBul; return z ^ (z >> 31); }
    // q-ta liczba normalna ciągu od stanu s (dwie wartości SplitMix na liczbę, Box-Muller, tylko cos)
    inline float snormal(ulong s, uint q) {
        ulong v1 = smix(s + 0x9E3779B97F4A7C15ul * ulong(2 * q + 1)), v2 = smix(s + 0x9E3779B97F4A7C15ul * ulong(2 * q + 2));
        float u1 = (float(v1 >> 11) + 1.0f) * 1.1102230246251565e-16f, u2 = float(v2 >> 11) * 1.1102230246251565e-16f;
        return sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);
    }
    inline float half_opac(float o) { float al = clamp(1.0f / (1.0f + exp(-o)), 1e-4f, 0.999f); float an = clamp(1.0f - sqrt(1.0f - al), 1e-4f, 0.999f); return log(an / (1.0f - an)); }
    struct DP { uint nC, nS; ulong sC, sS0, sS1; int KR; };
    // nowe wiersze: klony (szum ·0.5·oś), potem podziały j = 0, 1 (szum ·oś, rozmiar / 1.6); zapis do buforów dopisków
    kernel void dens_new(device const float* means [[buffer(0)]], device const float* ls [[buffer(1)]], device const float* q [[buffer(2)]],
                         device const float* op [[buffer(3)]], device const float* dc [[buffer(4)]], device const float* rest [[buffer(5)]],
                         device const uint* cIdx [[buffer(6)]], device const uint* sIdx [[buffer(7)]], constant DP& P [[buffer(8)]],
                         device float* aM [[buffer(9)]], device float* aL [[buffer(10)]], device float* aQ [[buffer(11)]], device float* aO [[buffer(12)]],
                         device float* aD [[buffer(13)]], device float* aR [[buffer(14)]], uint r [[thread_position_in_grid]]) {
        uint nAdd = P.nC + 2 * P.nS; if (r >= nAdd) return;
        uint s; float sc, dl; ulong st; uint qn;
        if (r < P.nC) { s = cIdx[r]; sc = 0.5f; dl = 0; st = P.sC; qn = r; }
        else { uint rr = r - P.nC, j = rr / P.nS, k = rr % P.nS; s = sIdx[k]; sc = 1.0f; dl = log(1.6f); st = j == 0 ? P.sS0 : P.sS1; qn = k; }
        float w0 = q[4 * s], x0 = q[4 * s + 1], y0 = q[4 * s + 2], z0 = q[4 * s + 3], l = max(sqrt(w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0), 1e-12f);
        float w = w0 / l, x = x0 / l, y = y0 / l, z = z0 / l;
        float3 c0 = float3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), c1 = float3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x));
        float a = snormal(st, 2 * qn) * sc * exp(ls[3 * s]), b = snormal(st, 2 * qn + 1) * sc * exp(ls[3 * s + 1]);
        float3 p = float3(means[3 * s], means[3 * s + 1], means[3 * s + 2]) + c0 * a + c1 * b;
        aM[3 * r] = p.x; aM[3 * r + 1] = p.y; aM[3 * r + 2] = p.z;
        for (int k = 0; k < 3; k++) { aL[3 * r + k] = ls[3 * s + k] - dl; aD[3 * r + k] = dc[3 * s + k]; }
        for (int k = 0; k < 4; k++) aQ[4 * r + k] = q[4 * s + k];
        aO[r] = half_opac(op[s]);
        for (int k = 0; k < P.KR; k++) aR[r * P.KR + k] = rest[s * P.KR + k];
    }
    kernel void dens_halve(device float* op [[buffer(0)]], device const uint* cIdx [[buffer(1)]], constant uint& nC [[buffer(2)]], uint r [[thread_position_in_grid]]) {
        if (r < nC) op[cIdx[r]] = half_opac(op[cIdx[r]]);
    }
    kernel void dens_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], device const uint* kU [[buffer(2)]], device const uint* off [[buffer(3)]],
                          constant int& k [[buffer(4)]], constant int& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
        if ((int)i >= n || !kU[i]) return; uint o = off[i];
        for (int c = 0; c < k; c++) dst[o * k + c] = src[i * k + c];
    }
    """

    func densifyGPU(_ ext: Float, _ srng: inout SplitMix) -> (Int, Int, Int) {
        let n = model.n, KR = model.restK * 3; var tt = [Double](); var tq = Date(); func lap() { tt.append(Date().timeIntervalSince(tq)); tq = Date() }
        let g = buf("d_g", 4 * n), fl = buf("d_fl", n)
        gpu.run("dens_flags", n, [gacc, gcnt, model.opac, model.ls3, g, fl, Int32(n), Trainer.GRAD_THR, Float(log(Trainer.MAX_SIZE * 2)), Float(log(0.01 * ext)), Trainer.PRUNE_OPAC])
        // próg: najwyżej DENSIFY_MAX_FRAC naraz (największe gradienty) - wartości gorących na CPU (pamięć współdzielona)
        let lim = Int(Trainer.DENSIFY_MAX_FRAC * Double(n)), gp = g.ptr(Float.self), fp = fl.ptr(UInt8.self)
        hotVals.removeAll(keepingCapacity: true)
        for i in 0..<n where fp[i] & 2 != 0 { hotVals.append(gp[i]) }
        var g2: Float = 0, useG2: Int32 = 0
        if hotVals.count > lim && lim > 0 { hotVals.sort(by: >); g2 = hotVals[lim - 1]; useG2 = 1 }
        lap()
        let room = Trainer.MAX_GAUSS - n
        let kU = buf("d_kU", 4 * n), cU = buf("d_cU", 4 * n), sU = buf("d_sU", 4 * n), kO = buf("d_kO", 4 * n), cO = buf("d_cO", 4 * n), sO = buf("d_sO", 4 * n)
        let tk = buf("d_tk", 4), tc = buf("d_tc", 4), ts = buf("d_ts", 4), cIdx = buf("d_cI", 4 * n), sIdx = buf("d_sI", 4 * n)
        gpu.batch { cb in
            gpu.run("dens_final", n, [g, fl, kU, cU, sU, Int32(n), g2, useG2, Int32(room)], cmd: cb)
            gpu.run1("scan_excl", [kU, kO, Int32(n), tk], cmd: cb); gpu.run1("scan_excl", [cU, cO, Int32(n), tc], cmd: cb); gpu.run1("scan_excl", [sU, sO, Int32(n), ts], cmd: cb)
            gpu.run("dens_index", n, [cU, cO, cIdx, Int32(n)], cmd: cb); gpu.run("dens_index", n, [sU, sO, sIdx, Int32(n)], cmd: cb)
        }
        lap()
        let nK = Int(tk.ptr(UInt32.self)[0]), nC = Int(tc.ptr(UInt32.self)[0]), nS = Int(ts.ptr(UInt32.self)[0]), nAdd = nC + 2 * nS
        precondition(nK + nAdd <= max(Trainer.MAX_GAUSS, n), "dogęszczanie: ponad MAX_GAUSS")   // room <= 0: bez nowych (nAdd = 0)
        if nK + nAdd > cap {                                                    // za mało miejsca: pojemność ×1.5 (jednorazowa realokacja)
            let nc = max(nK + nAdd, min(Trainer.MAX_GAUSS, cap * 3 / 2)); model.reserve(nc)
            for (nm, k) in dims() where k > 0 {
                for d in [mBufs, vBufs].indices {
                    let old = d == 0 ? mBufs[nm]! : vBufs[nm]!; let nb = gpu.zeros(4 * k * nc); memcpy(nb.contents(), old.contents(), 4 * k * n)
                    if d == 0 { mBufs[nm] = nb } else { vBufs[nm] = nb }
                }
            }
            let ga = gpu.zeros(4 * nc), gc2 = gpu.zeros(4 * nc); memcpy(ga.contents(), gacc.contents(), 4 * n); memcpy(gc2.contents(), gcnt.contents(), 4 * n)
            gacc = ga; gcnt = gc2; cap = nc
            print("  pojemność modelu -> \(nc)")
        }
        // stany generatora: klony (4 wartości na wiersz), podziały j = 0 i 1 (jak kolejne wywołania normals na CPU)
        let G: UInt64 = 0x9E3779B97F4A7C15, sC = srng.s, sS0 = sC &+ G &* UInt64(4 * nC), sS1 = sS0 &+ G &* UInt64(4 * nS)
        srng.s = sS1 &+ G &* UInt64(4 * nS)
        var dp = DP(nC: UInt32(nC), nS: UInt32(nS), sC: sC, sS0: sS0, sS1: sS1, KR: Int32(KR))
        let aM = buf("d_aM", 12 * nAdd), aL = buf("d_aL", 12 * nAdd), aQ = buf("d_aQ", 16 * nAdd), aO = buf("d_aO", 4 * nAdd), aD = buf("d_aD", 12 * nAdd), aR = buf("d_aR", 4 * KR * nAdd)
        let tmp = buf("d_tmp", 4 * max(KR, 4) * n)                                 // roboczy: zachowane wiersze najdłuższej tablicy
        let adds: [String: MTLBuffer] = ["means": aM, "ls3": aL, "quats": aQ, "opac": aO, "dc": aD, "rest": aR]
        gpu.batch { cb in
            if nAdd > 0 {
                gpu.run("dens_new", nAdd, [model.means, model.ls3, model.quats, model.opac, model.dc, model.rest, cIdx, sIdx, Data(bytes: &dp, count: MemoryLayout<DP>.stride),
                                           aM, aL, aQ, aO, aD, aR], cmd: cb)
                if nC > 0 { gpu.run("dens_halve", nC, [model.opac, cIdx, UInt32(nC)], cmd: cb) }
            }
            // zwarcie: param -> tmp (zachowane), tmp -> param, dopiski na końcu; stany Adama tak samo, nowe wiersze 0
            for (nm, k) in dims() where k > 0 {
                for (bi, b) in [params().first { $0.0 == nm }!.1, mBufs[nm]!, vBufs[nm]!].enumerated() {
                    gpu.run("dens_rows", n, [b, tmp, kU, kO, Int32(k), Int32(n)], cmd: cb)
                    let bl = cb.makeBlitCommandEncoder()!
                    bl.copy(from: tmp, sourceOffset: 0, to: b, destinationOffset: 0, size: 4 * k * nK)
                    if nAdd > 0 {
                        if bi == 0 { bl.copy(from: adds[nm]!, sourceOffset: 0, to: b, destinationOffset: 4 * k * nK, size: 4 * k * nAdd) }
                        else { bl.fill(buffer: b, range: (4 * k * nK)..<(4 * k * (nK + nAdd)), value: 0) }
                    }
                    bl.endEncoding()
                }
            }
            let bl = cb.makeBlitCommandEncoder()!
            bl.fill(buffer: gacc, range: 0..<(4 * (nK + nAdd)), value: 0); bl.fill(buffer: gcnt, range: 0..<(4 * (nK + nAdd)), value: 0); bl.endEncoding()
        }
        lap(); if ProcessInfo.processInfo.environment["LSP_PROF"] == "1" { print("  dogęszczanie: flagi+próg \(Int(tt[0] * 1000)) ms, skany \(Int(tt[1] * 1000)) ms, wiersze \(Int(tt[2] * 1000)) ms; gorących \(hotVals.count)") }
        model.n = nK + nAdd
        return (n - nK, nC, nS)                                                     // usunięte (z oryginałami podziałów), klony, podziały
    }

    struct DP { var nC: UInt32, nS: UInt32; var sC: UInt64, sS0: UInt64, sS1: UInt64; var KR: Int32 }
}
