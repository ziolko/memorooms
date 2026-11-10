// RANSAC on the GPU (Metal) for two-view geometry - the sampling phase of the LO-RANSAC from Geom.swift for many pairs at once: one threadgroup per
// pair, each thread draws minimal samples (7-point F, 4-point H DLT, 8-point E on rays), computes the model and its
// support (M-estimator: sum of truncated squared Sampson / transfer residuals), the group keeps the best model of the round.
// Rounds of 2048 hypotheses per pair up to a dynamic number of trials (from the inlier ratio, as in loransac). Local optimization
// of the best model (8-point / DLT on inliers, up to 10 steps) and the inlier mask stay on the CPU (Geom.localOpt), in parallel.
// F/H points Hartley-normalized per pair (float32), model denormalized before scoring in pixels - the same residuals as on the CPU.
import Foundation
import Metal

enum Ransac {
    typealias P2 = Geom.P2
    typealias V3 = Geom.V3
    typealias M3 = Geom.M3
    enum Kind {
        case f, h, e
        var minSamples: Int { switch self { case .f: return 7; case .h: return 4; case .e: return 8 } }
        var kernel: String { switch self { case .f: return "ransac_f"; case .h: return "ransac_h"; case .e: return "ransac_e" } }
        /// float4 entries per point pair in the data (E: two rays)
        var stride: Int { self == .e ? 2 : 1 }
    }

    struct PInfo { var off: UInt32, n: UInt32, seed: UInt32, pad: UInt32; var T1: SIMD4<Float>; var T2: SIMD4<Float> }   // 48 B as in the kernel
    static let BEST = 16                                                         // floats per pair result: score, nin, 2 unused, 9 model, 3 unused
    static let HPT = 8, TG = 256                                                 // hypotheses per thread, threads per group -> 2048 hypotheses per round

    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    struct PInfo { uint off, n, seed, pad; float4 T1; float4 T2; };
    struct Best { float score; uint nin; uint pad0, pad1; float m[9]; float pad2[3]; };
    inline float cbrt(float x) { return x < 0 ? -pow(-x, 1.0f / 3) : pow(x, 1.0f / 3); }
    inline uint hash32(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }

    // null space of r×9 (Gaussian elimination with pivoting): k vectors from free columns; 0 when rank != 9 - k
    inline int nullspace(thread float* A, int r, thread float* N, int k) {
        int pivotCol[8]; int rank = 0;
        for (int c = 0; c < 9 && rank < r; c++) {
            int p = -1; float best = 0;
            for (int i = rank; i < r; i++) { float v = fabs(A[i * 9 + c]); if (v > best) { best = v; p = i; } }
            if (best < 1e-9f) continue;
            if (p != rank) for (int j = 0; j < 9; j++) { float t = A[p * 9 + j]; A[p * 9 + j] = A[rank * 9 + j]; A[rank * 9 + j] = t; }
            float inv = 1.0f / A[rank * 9 + c]; for (int j = 0; j < 9; j++) A[rank * 9 + j] *= inv;
            for (int i = 0; i < r; i++) if (i != rank) { float f = A[i * 9 + c]; if (f != 0) for (int j = 0; j < 9; j++) A[i * 9 + j] -= f * A[rank * 9 + j]; }
            pivotCol[rank++] = c;
        }
        if (rank != 9 - k) return 0;
        int kk = 0;
        for (int c = 0; c < 9; c++) {
            bool piv = false; for (int i = 0; i < rank; i++) if (pivotCol[i] == c) piv = true;
            if (piv) continue;
            for (int j = 0; j < 9; j++) N[kk * 9 + j] = 0;
            N[kk * 9 + c] = 1;
            for (int i = 0; i < rank; i++) N[kk * 9 + pivotCol[i]] = -A[i * 9 + c];
            kk++;
        }
        return kk;
    }
    // real roots of x³ + c2 x² + c1 x + c0 (like Geom.cubicRoots, with a Newton step)
    inline int cubic(float c2, float c1, float c0, thread float* out) {
        float c2o3 = c2 / 3, a = c1 - c2 * c2o3, b = (2 * c2 * c2 * c2 - 9 * c2 * c1) / 27 + c0, c = b * b / 4 + a * a * a / 27;
        int n = 0;
        if (c > 0) { c = sqrt(c); b *= -0.5f; out[0] = cbrt(b + c) + cbrt(b - c) - c2o3; n = 1; }
        else { float q = 3 * b / (2 * a) * sqrt(-3 / a), d = 2 * sqrt(-a / 3), ac = acos(clamp(q, -1.0f, 1.0f)) / 3;
               out[0] = d * cos(ac) - c2o3; out[1] = d * cos(ac - 2 * M_PI_F / 3) - c2o3; out[2] = d * cos(ac - 4 * M_PI_F / 3) - c2o3; n = 3; }
        for (int i = 0; i < n; i++) { float x = out[i], x2 = x * x, dn = 3 * x2 + 2 * c2 * x + c1; if (dn != 0) out[i] = x - (x2 * x + c2 * x2 + c1 * x + c0) / dn; }
        return n;
    }
    // 7-point F (normalized points) -> up to 3 matrices row-major, normalized
    inline int f7(thread const float2* p1, thread const float2* p2, thread float* out) {
        float A[63];
        for (int i = 0; i < 7; i++) { float x1 = p1[i].x, y1 = p1[i].y, x2 = p2[i].x, y2 = p2[i].y;
            float row[9] = {x1 * x2, x1 * y2, x1, y1 * x2, y1 * y2, y1, x2, y2, 1}; for (int j = 0; j < 9; j++) A[i * 9 + j] = row[j]; }
        float N[18]; if (nullspace(A, 7, N, 2) != 2) return 0;
        float f1[9], f2[9]; for (int k = 0; k < 9; k++) { f2[k] = N[9 + k]; f1[k] = N[k] - f2[k]; }
        float t0 = f1[4] * f1[8] - f1[5] * f1[7], t1 = f1[3] * f1[8] - f1[5] * f1[6], t2 = f1[3] * f1[7] - f1[4] * f1[6];
        float t3 = f2[4] * f2[8] - f2[5] * f2[7], t4 = f2[3] * f2[8] - f2[5] * f2[6], t5 = f2[3] * f2[7] - f2[4] * f2[6];
        float c0 = f1[0] * t0 - f1[1] * t1 + f1[2] * t2;
        if (fabs(c0) < 1e-12f) return 0;
        float c1 = f2[0] * t0 - f2[1] * t1 + f2[2] * t2 - f2[3] * (f1[1] * f1[8] - f1[2] * f1[7]) + f2[4] * (f1[0] * f1[8] - f1[2] * f1[6])
            - f2[5] * (f1[0] * f1[7] - f1[1] * f1[6]) + f2[6] * (f1[1] * f1[5] - f1[2] * f1[4]) - f2[7] * (f1[0] * f1[5] - f1[2] * f1[3]) + f2[8] * (f1[0] * f1[4] - f1[1] * f1[3]);
        float c2 = f1[0] * t3 - f1[1] * t4 + f1[2] * t5 - f1[3] * (f2[1] * f2[8] - f2[2] * f2[7]) + f1[4] * (f2[0] * f2[8] - f2[2] * f2[6])
            - f1[5] * (f2[0] * f2[7] - f2[1] * f2[6]) + f1[6] * (f2[1] * f2[5] - f2[2] * f2[4]) - f1[7] * (f2[0] * f2[5] - f2[2] * f2[3]) + f1[8] * (f2[0] * f2[4] - f2[1] * f2[3]);
        float c3 = f2[0] * t3 - f2[1] * t4 + f2[2] * t5;
        float r[3]; int nr = cubic(c1 / c0, c2 / c0, c3 / c0, r);
        for (int m = 0; m < nr; m++) {
            float e[9]; float nn = 0; for (int k = 0; k < 9; k++) { e[k] = f1[k] * r[m] + f2[k]; nn += e[k] * e[k]; } nn = sqrt(nn);
            const int ord[9] = {0, 3, 6, 1, 4, 7, 2, 5, 8};
            for (int k = 0; k < 9; k++) out[m * 9 + k] = e[ord[k]] / nn;
        }
        return nr;
    }
    // F = T2ᵀ F' T1, T = [s 0 -s cx; 0 s -s cy; 0 0 1]
    inline void denormF(thread const float* Fn, float4 T1, float4 T2, thread float* F) {
        float s1 = T1.x, a1 = -T1.x * T1.y, b1 = -T1.x * T1.z, s2 = T2.x, a2 = -T2.x * T2.y, b2 = -T2.x * T2.z;
        // M = F' T1
        float M[9] = {Fn[0] * s1, Fn[1] * s1, Fn[0] * a1 + Fn[1] * b1 + Fn[2],  Fn[3] * s1, Fn[4] * s1, Fn[3] * a1 + Fn[4] * b1 + Fn[5],  Fn[6] * s1, Fn[7] * s1, Fn[6] * a1 + Fn[7] * b1 + Fn[8]};
        // F = T2ᵀ M; T2ᵀ = [s2 0 0; 0 s2 0; a2 b2 1]
        for (int c = 0; c < 3; c++) { F[c] = s2 * M[c]; F[3 + c] = s2 * M[3 + c]; F[6 + c] = a2 * M[c] + b2 * M[3 + c] + M[6 + c]; }
    }
    // H = T2⁻¹ H' T1, T2⁻¹ = [1/s 0 cx; 0 1/s cy; 0 0 1]
    inline void denormH(thread const float* Hn, float4 T1, float4 T2, thread float* H) {
        float s1 = T1.x, a1 = -T1.x * T1.y, b1 = -T1.x * T1.z, is2 = 1.0f / T2.x, cx = T2.y, cy = T2.z;
        float M[9] = {Hn[0] * s1, Hn[1] * s1, Hn[0] * a1 + Hn[1] * b1 + Hn[2],  Hn[3] * s1, Hn[4] * s1, Hn[3] * a1 + Hn[4] * b1 + Hn[5],  Hn[6] * s1, Hn[7] * s1, Hn[6] * a1 + Hn[7] * b1 + Hn[8]};
        for (int c = 0; c < 3; c++) { H[c] = is2 * M[c] + cx * M[6 + c]; H[3 + c] = is2 * M[3 + c] + cy * M[6 + c]; H[6 + c] = M[6 + c]; }
    }
    inline float sampson(float3 x1, float3 x2, thread const float* F) {
        float3 l1 = float3(F[0] * x1.x + F[1] * x1.y + F[2] * x1.z, F[3] * x1.x + F[4] * x1.y + F[5] * x1.z, F[6] * x1.x + F[7] * x1.y + F[8] * x1.z);
        float num = dot(x2, l1);
        float c0 = x2.x * F[0] + x2.y * F[3] + x2.z * F[6], c1 = x2.x * F[1] + x2.y * F[4] + x2.z * F[7];
        float den = c0 * c0 + c1 * c1 + l1.x * l1.x + l1.y * l1.y;
        return den == 0 ? INFINITY : num * num / den;
    }
    inline void scoreF(device const float4* pts, uint n, thread const float* F, float maxRes, thread float& score, thread uint& nin) {
        float s = 0; uint k = 0;
        for (uint i = 0; i < n; i++) { float4 q = pts[i]; float r = sampson(float3(q.xy, 1), float3(q.zw, 1), F); if (r <= maxRes) { k++; s += r; } else s += maxRes; }
        score = s; nin = k;
    }
    inline void scoreE(device const float4* rays, uint n, thread const float* E, float maxRes, thread float& score, thread uint& nin) {
        float s = 0; uint k = 0;
        for (uint i = 0; i < n; i++) { float r = sampson(rays[2 * i].xyz, rays[2 * i + 1].xyz, E); if (r <= maxRes) { k++; s += r; } else s += maxRes; }
        score = s; nin = k;
    }
    inline void scoreH(device const float4* pts, uint n, thread const float* H, float maxRes, thread float& score, thread uint& nin) {
        float s = 0; uint k = 0;
        for (uint i = 0; i < n; i++) { float4 q = pts[i];
            float w = H[6] * q.x + H[7] * q.y + H[8], iw = 1.0f / w;
            float dx = q.z - (H[0] * q.x + H[1] * q.y + H[2]) * iw, dy = q.w - (H[3] * q.x + H[4] * q.y + H[5]) * iw, r = dx * dx + dy * dy;
            if (r <= maxRes) { k++; s += r; } else s += maxRes; }
        score = s; nin = k;
    }
    // eigendecomposition of a symmetric 3×3 (Jacobi): values and vectors in the columns of V
    inline void eig3(thread float* A, thread float* V) {
        for (int i = 0; i < 9; i++) V[i] = (i % 4 == 0) ? 1.0f : 0.0f;
        for (int sweep = 0; sweep < 10; sweep++) {
            float off = A[1] * A[1] + A[2] * A[2] + A[5] * A[5]; if (off < 1e-20f) break;
            for (int p = 0; p < 3; p++) for (int q = p + 1; q < 3; q++) {
                float apq = A[3 * p + q]; if (apq == 0) continue;
                float th = (A[3 * q + q] - A[3 * p + p]) / (2 * apq), t = (th >= 0 ? 1.0f : -1.0f) / (fabs(th) + sqrt(th * th + 1)), c = rsqrt(t * t + 1), s = t * c;
                for (int k = 0; k < 3; k++) { float akp = A[3 * k + p], akq = A[3 * k + q]; A[3 * k + p] = c * akp - s * akq; A[3 * k + q] = s * akp + c * akq; }
                for (int k = 0; k < 3; k++) { float apk = A[3 * p + k], aqk = A[3 * q + k]; A[3 * p + k] = c * apk - s * aqk; A[3 * q + k] = s * apk + c * aqk; }
                for (int k = 0; k < 3; k++) { float vkp = V[3 * k + p], vkq = V[3 * k + q]; V[3 * k + p] = c * vkp - s * vkq; V[3 * k + q] = s * vkp + c * vkq; }
            }
        }
    }
    // projection onto a rank-2 matrix (s₃ = 0) like Geom.e8: E = s₀ u₀ v₀ᵀ + s₁ u₁ v₁ᵀ
    inline void rank2(thread float* E) {
        float A[9], V[9];
        for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) { float s = 0; for (int k = 0; k < 3; k++) s += E[3 * k + i] * E[3 * k + j]; A[3 * i + j] = s; }
        eig3(A, V);
        int o0 = 0, o1 = 1, o2 = 2;                                           // two largest
        float l0 = A[0], l1 = A[4], l2 = A[8];
        if (l0 < l1) { int t = o0; o0 = o1; o1 = t; float tl = l0; l0 = l1; l1 = tl; }
        if (l1 < l2) { int t = o1; o1 = o2; o2 = t; float tl = l1; l1 = l2; l2 = tl; }
        if (l0 < l1) { int t = o0; o0 = o1; o1 = t; float tl = l0; l0 = l1; l1 = tl; }
        float out[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        int ords[2] = {o0, o1};
        for (int m = 0; m < 2; m++) {
            int c = ords[m]; float3 v = float3(V[c], V[3 + c], V[6 + c]);
            float3 u = float3(E[0] * v.x + E[1] * v.y + E[2] * v.z, E[3] * v.x + E[4] * v.y + E[5] * v.z, E[6] * v.x + E[7] * v.y + E[8] * v.z);   // = s u
            out[0] += u.x * v.x; out[1] += u.x * v.y; out[2] += u.x * v.z; out[3] += u.y * v.x; out[4] += u.y * v.y; out[5] += u.y * v.z; out[6] += u.z * v.x; out[7] += u.z * v.y; out[8] += u.z * v.z;
        }
        for (int i = 0; i < 9; i++) E[i] = out[i];
    }
    inline bool collinear(thread const float2* p) {
        for (int a = 0; a < 4; a++) for (int b = a + 1; b < 4; b++) for (int c = b + 1; c < 4; c++) {
            float2 d1 = p[b] - p[a], d2 = p[c] - p[a]; float len2 = dot(d1, d1) * dot(d2, d2), crossZ = d1.x * d2.y - d1.y * d2.x;
            if (len2 == 0 || crossZ * crossZ <= 1e-24f * len2) return true;
        }
        return false;
    }
    // k distinct random indices < n (redraw on a repeat)
    inline void sample(thread uint& rngState, uint n, int k, thread int* idx) {
        for (int i = 0; i < k; i++) {
            bool distinct;
            do {
                rngState = hash32(rngState); idx[i] = rngState % n;
                distinct = true; for (int j = 0; j < i; j++) if (idx[j] == idx[i]) distinct = false;
            } while (!distinct);
        }
    }
    // the thread with the lowest score in the group (first on ties) writes its model as the pair result
    #define REDUCE \\
        threadgroup float groupScores[256]; threadgroup uint bestThread; \\
        groupScores[tid] = bestScore; threadgroup_barrier(mem_flags::mem_threadgroup); \\
        if (tid == 0) { float b = INFINITY; uint bestIdx = 0; for (uint i = 0; i < tgs; i++) if (groupScores[i] < b) { b = groupScores[i]; bestIdx = i; } bestThread = bestIdx; } \\
        threadgroup_barrier(mem_flags::mem_threadgroup); \\
        if (tid == bestThread) { out[gid].score = bestScore; out[gid].nin = bestN; for (int k = 0; k < 9; k++) out[gid].m[k] = bestM[k]; }

    kernel void ransac_f(device const float4* pts [[buffer(0)]], device const PInfo* info [[buffer(1)]], device const uint* active [[buffer(2)]],
                         constant uint& round [[buffer(3)]], constant float& maxRes [[buffer(4)]], constant uint& hpt [[buffer(5)]],
                         device Best* out [[buffer(6)]], uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]]) {
        PInfo pair = info[active[gid]];
        float bestScore = INFINITY; uint bestN = 0; float bestM[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (pair.n >= 7) {
            uint rngState = hash32(pair.seed ^ hash32(round * 7919u + tid * 104729u + 17u));
            for (uint h = 0; h < hpt; h++) {
                int idx[7]; sample(rngState, pair.n, 7, idx);
                float2 a[7], b[7];
                for (int k = 0; k < 7; k++) { float4 q = pts[pair.off + idx[k]]; a[k] = pair.T1.x * (q.xy - pair.T1.yz); b[k] = pair.T2.x * (q.zw - pair.T2.yz); }
                float M[27]; int nm = f7(a, b, M);
                for (int m = 0; m < nm; m++) { float F[9]; denormF(M + 9 * m, pair.T1, pair.T2, F); float sc; uint nin; scoreF(pts + pair.off, pair.n, F, maxRes, sc, nin);
                    if (sc < bestScore) { bestScore = sc; bestN = nin; for (int k = 0; k < 9; k++) bestM[k] = F[k]; } }
            }
        }
        REDUCE
    }
    kernel void ransac_h(device const float4* pts [[buffer(0)]], device const PInfo* info [[buffer(1)]], device const uint* active [[buffer(2)]],
                         constant uint& round [[buffer(3)]], constant float& maxRes [[buffer(4)]], constant uint& hpt [[buffer(5)]],
                         device Best* out [[buffer(6)]], uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]]) {
        PInfo pair = info[active[gid]];
        float bestScore = INFINITY; uint bestN = 0; float bestM[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (pair.n >= 4) {
            uint rngState = hash32(pair.seed ^ hash32(round * 7919u + tid * 104729u + 29u));
            for (uint h = 0; h < hpt; h++) {
                int idx[4]; sample(rngState, pair.n, 4, idx);
                float2 a[4], b[4];
                for (int k = 0; k < 4; k++) { float4 q = pts[pair.off + idx[k]]; a[k] = pair.T1.x * (q.xy - pair.T1.yz); b[k] = pair.T2.x * (q.zw - pair.T2.yz); }
                if (collinear(a) || collinear(b)) continue;
                float A[72];
                for (int i = 0; i < 4; i++) { float x1 = a[i].x, y1 = a[i].y, x2 = b[i].x, y2 = b[i].y;
                    float r0[9] = {x1, y1, 1, 0, 0, 0, -x2 * x1, -x2 * y1, -x2}, r1[9] = {0, 0, 0, x1, y1, 1, -y2 * x1, -y2 * y1, -y2};
                    for (int j = 0; j < 9; j++) { A[(2 * i) * 9 + j] = r0[j]; A[(2 * i + 1) * 9 + j] = r1[j]; } }
                float Hn[9]; if (nullspace(A, 8, Hn, 1) != 1) continue;
                float det = Hn[0] * (Hn[4] * Hn[8] - Hn[5] * Hn[7]) - Hn[1] * (Hn[3] * Hn[8] - Hn[5] * Hn[6]) + Hn[2] * (Hn[3] * Hn[7] - Hn[4] * Hn[6]);
                float norm2 = 0; for (int k = 0; k < 9; k++) norm2 += Hn[k] * Hn[k];
                if (fabs(det) < 1e-8f * norm2 * sqrt(norm2)) continue;          // (nearly) singular H
                float H[9]; denormH(Hn, pair.T1, pair.T2, H); float sc; uint nin; scoreH(pts + pair.off, pair.n, H, maxRes, sc, nin);
                if (sc < bestScore) { bestScore = sc; bestN = nin; for (int k = 0; k < 9; k++) bestM[k] = H[k]; }
            }
        }
        REDUCE
    }
    kernel void ransac_e(device const float4* rays [[buffer(0)]], device const PInfo* info [[buffer(1)]], device const uint* active [[buffer(2)]],
                         constant uint& round [[buffer(3)]], constant float& maxRes [[buffer(4)]], constant uint& hpt [[buffer(5)]],
                         device Best* out [[buffer(6)]], uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], uint tgs [[threads_per_threadgroup]]) {
        PInfo pair = info[active[gid]];
        float bestScore = INFINITY; uint bestN = 0; float bestM[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        if (pair.n >= 8) {
            uint rngState = hash32(pair.seed ^ hash32(round * 7919u + tid * 104729u + 41u));
            for (uint h = 0; h < hpt; h++) {
                int idx[8]; sample(rngState, pair.n, 8, idx);
                float A[72];
                for (int i = 0; i < 8; i++) { float3 a = rays[2 * (pair.off + idx[i])].xyz, b = rays[2 * (pair.off + idx[i]) + 1].xyz;
                    float r[9] = {b.x * a.x, b.x * a.y, b.x * a.z, b.y * a.x, b.y * a.y, b.y * a.z, b.z * a.x, b.z * a.y, b.z * a.z};
                    for (int j = 0; j < 9; j++) A[i * 9 + j] = r[j]; }
                float E[9]; if (nullspace(A, 8, E, 1) != 1) continue;
                rank2(E);
                float sc; uint nin; scoreE(rays + 2 * pair.off, pair.n, E, maxRes, sc, nin);
                if (sc < bestScore) { bestScore = sc; bestN = nin; for (int k = 0; k < 9; k++) bestM[k] = E[k]; }
            }
        }
        REDUCE
    }
    """

    static let gpu = GPU.shared
    static var loaded = false

    /// Sampling result for a pair: best model (row-major), inliers, score (sum of truncated residuals), number of trials.
    struct Raw { var model: M3? = nil; var nin = 0; var score = Double.greatestFiniteMagnitude; var trials = 0 }

    /// Sampling phase for all pairs: data[i] = the pair's points (F/H: float4 x1 y1 x2 y2 in pixels; E: 2 × float4 rays),
    /// n[i] point pairs, opts[i] (maxError in data units), seeds[i]; rounds up to the dynamic number of trials of each pair.
    static func sample(_ kind: Kind, data: [SIMD4<Float>], n: [Int], opts: [Geom.RansacOpts], seeds: [UInt64], norm: [(SIMD4<Float>, SIMD4<Float>)]? = nil) -> [Raw] {
        if !loaded { try! gpu.load(src); loaded = true }
        let numPairs = n.count, minSamples = kind.minSamples
        var info = [PInfo](), off = 0
        for i in 0..<numPairs {
            let T = norm?[i] ?? (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(1, 0, 0, 0))
            let seed = UInt32(truncatingIfNeeded: seeds[i] &* 0x9E3779B97F4A7C15 >> 32)
            info.append(PInfo(off: UInt32(off), n: UInt32(n[i]), seed: seed, pad: 0, T1: T.0, T2: T.1)); off += n[i]
        }
        precondition(off * kind.stride == data.count)
        var out = [Raw](repeating: Raw(), count: numPairs), done = [Bool](repeating: false, count: numPairs)
        var maxTrials = [Int](repeating: 0, count: numPairs)                 // upper limit: from maxTrials and the minimum inlier ratio
        for i in 0..<numPairs {
            maxTrials[i] = min(opts[i].maxTrials, Geom.numTrials(Int(opts[i].minInlierRatio * 100000), 100000, minSamples, opts[i].confidence, opts[i].dynMult))
            if n[i] < minSamples { done[i] = true }
        }
        let bData = gpu.buf(data), bInfo = gpu.buf(info), perRound = HPT * TG
        var round: UInt32 = 0
        while true {
            let active = (0..<numPairs).filter { !done[$0] }
            if active.isEmpty { break }
            let bAct = gpu.buf(active.map { UInt32($0) }), bOut = gpu.zeros(4 * BEST * active.count)
            // maxRes shared per round: pairs with a different threshold go in separate calls (here: the same threshold for all pairs of a given kind)
            let maxRes = Float(opts[active[0]].maxError * opts[active[0]].maxError)
            gpu.runGroups(kind.kernel, active.count, TG, [bData, bInfo, bAct, round, maxRes, UInt32(HPT), bOut])
            let res = bOut.contents().assumingMemoryBound(to: Float.self)
            for (k, p) in active.enumerated() {
                let score = Double(res[BEST * k]), nin = Int(res[BEST * k + 1].bitPattern)
                out[p].trials += perRound
                if score < out[p].score { out[p].score = score; out[p].nin = nin; out[p].model = (0..<9).map { Double(res[BEST * k + 4 + $0]) } }
                // trials needed for the current best inlier count (as in loransac)
                let dynTrials = out[p].nin > 0 ? Geom.numTrials(out[p].nin, n[p], minSamples, opts[p].confidence, opts[p].dynMult) : Int.max
                let enough = out[p].trials >= dynTrials && out[p].trials >= opts[p].minTrials
                if out[p].trials >= maxTrials[p] || enough { done[p] = true }
            }
            round += 1
        }
        return out
    }

    /// Hartley normalization of a pair (like Geom.normalize): (s, cx, cy, 0) for both images.
    static func hartley(_ p: [P2]) -> SIMD4<Float> {
        let n = Double(p.count); var cx = 0.0, cy = 0.0
        for q in p { cx += q.0; cy += q.1 }; cx /= n; cy /= n
        var rms = 0.0; for q in p { rms += (q.0 - cx) * (q.0 - cx) + (q.1 - cy) * (q.1 - cy) }; rms = (rms / n).squareRoot()
        return SIMD4<Float>(Float(rms > 0 ? 2.0.squareRoot() / rms : 1), Float(cx), Float(cy), 0)
    }

    /// F for many pairs: sampling on the GPU + local optimization on the CPU (in parallel); result like Geom.ransacF.
    /// GPU input for F/H: all pairs' points as float4 (x1, y1, x2, y2) and each pair's Hartley normalization.
    static func pixelData(_ pairs: [([P2], [P2])]) -> (data: [SIMD4<Float>], norm: [(SIMD4<Float>, SIMD4<Float>)]) {
        var data = [SIMD4<Float>](); data.reserveCapacity(pairs.reduce(0) { $0 + $1.0.count })
        var norm = [(SIMD4<Float>, SIMD4<Float>)]()
        for (p1, p2) in pairs {
            for i in 0..<p1.count { data.append(SIMD4<Float>(Float(p1[i].0), Float(p1[i].1), Float(p2[i].0), Float(p2[i].1))) }
            norm.append(p1.isEmpty ? (SIMD4<Float>(1, 0, 0, 0), SIMD4<Float>(1, 0, 0, 0)) : (hartley(p1), hartley(p2)))
        }
        return (data, norm)
    }

    static func F(_ pairs: [([P2], [P2])], opts: [Geom.RansacOpts], seeds: [UInt64]) -> [Geom.Report<M3>] {
        let (data, norm) = pixelData(pairs)
        let raw = sample(.f, data: data, n: pairs.map { $0.0.count }, opts: opts, seeds: seeds, norm: norm)
        var out = [Geom.Report<M3>](repeating: Geom.Report<M3>(), count: pairs.count)
        out.withUnsafeMutableBufferPointer { op in
            DispatchQueue.concurrentPerform(iterations: pairs.count) { i in
                let (p1, p2) = pairs[i], h1 = p1.map { ($0.0, $0.1, 1.0) }, h2 = p2.map { ($0.0, $0.1, 1.0) }
                op[i] = Geom.localOpt(raw[i], n: p1.count, minSamples: 7, localMin: 8, opts: opts[i],
                                      residuals: { F in (0..<p1.count).map { Geom.sampsonSq(h1[$0], h2[$0], F) } },
                                      local: { s in Geom.f8(s.map { p1[$0] }, s.map { p2[$0] }) })
            }
        }
        return out
    }
    static func H(_ pairs: [([P2], [P2])], opts: [Geom.RansacOpts], seeds: [UInt64]) -> [Geom.Report<M3>] {
        let (data, norm) = pixelData(pairs)
        let raw = sample(.h, data: data, n: pairs.map { $0.0.count }, opts: opts, seeds: seeds, norm: norm)
        var out = [Geom.Report<M3>](repeating: Geom.Report<M3>(), count: pairs.count)
        out.withUnsafeMutableBufferPointer { op in
            DispatchQueue.concurrentPerform(iterations: pairs.count) { i in
                let (p1, p2) = pairs[i]
                op[i] = Geom.localOpt(raw[i], n: p1.count, minSamples: 4, localMin: 4, opts: opts[i],
                                      residuals: { H in (0..<p1.count).map { Geom.hResidual(p1[$0], p2[$0], H) } },
                                      local: { s in Geom.hDLT(s.map { p1[$0] }, s.map { p2[$0] }) })
            }
        }
        return out
    }
    /// E on rays; opts[i].maxError in pixels (divided by f like Geom.ransacE).
    static func E(_ pairs: [([V3], [V3])], f: Double, opts: [Geom.RansacOpts], seeds: [UInt64]) -> [Geom.Report<M3>] {
        var data = [SIMD4<Float>]()                                             // per point pair: ray 1, ray 2
        for (r1, r2) in pairs {
            for i in 0..<r1.count {
                data.append(SIMD4<Float>(Float(r1[i].0), Float(r1[i].1), Float(r1[i].2), 0))
                data.append(SIMD4<Float>(Float(r2[i].0), Float(r2[i].1), Float(r2[i].2), 0))
            }
        }
        let rayOpts = opts.map { o -> Geom.RansacOpts in var p = o; p.maxError = o.maxError / f; return p }
        let raw = sample(.e, data: data, n: pairs.map { $0.0.count }, opts: rayOpts, seeds: seeds)
        var out = [Geom.Report<M3>](repeating: Geom.Report<M3>(), count: pairs.count)
        out.withUnsafeMutableBufferPointer { op in
            DispatchQueue.concurrentPerform(iterations: pairs.count) { i in
                let (r1, r2) = pairs[i]
                op[i] = Geom.localOpt(raw[i], n: r1.count, minSamples: 8, localMin: 8, opts: rayOpts[i],
                                      residuals: { E in (0..<r1.count).map { Geom.sampsonSq(r1[$0], r2[$0], E) } },
                                      local: { s in Geom.e8(s.map { r1[$0] }, s.map { r2[$0] }) })
            }
        }
        return out
    }
}
