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
