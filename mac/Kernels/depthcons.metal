#include <metal_stdlib>
using namespace metal;
struct P { int W, H, GW, GH; float fx, fy, cx, cy, sc, sp, gate, off; };

// Depth of frame f at map position (u, v); map pixel x holds the depth sampled at x + p.off. Bilinear between the 4 surrounding samples,
// with derivatives w.r.t. u, v (0 when clamped). Where a sample is missing or the samples differ by more than EDGE (a depth edge):
// the nearest sample, zero derivatives. 0 = no depth.
constant float EDGE = 1.1f;
inline float depthAt(device const float* Z, constant P& p, int f, float u, float v, thread float& du, thread float& dv) {
    float x = u - p.off, y = v - p.off;
    int x0 = clamp(int(floor(x)), 0, p.W - 2), y0 = clamp(int(floor(y)), 0, p.H - 2);
    float ax0 = x - x0, ay0 = y - y0, ax = saturate(ax0), ay = saturate(ay0);
    device const float* z = Z + (f * p.H + y0) * p.W + x0;
    float z00 = z[0], z10 = z[1], z01 = z[p.W], z11 = z[p.W + 1];
    float lo = min(min(z00, z10), min(z01, z11)), hi = max(max(z00, z10), max(z01, z11));
    du = 0; dv = 0;
    if (lo <= 0 || hi > EDGE * lo) return ay < 0.5f ? (ax < 0.5f ? z00 : z10) : (ax < 0.5f ? z01 : z11);
    if (ax0 == ax) du = (1 - ay) * (z10 - z00) + ay * (z11 - z01);
    if (ay0 == ay) dv = (1 - ax) * (z01 - z00) + ax * (z11 - z10);
    return (1 - ax) * (1 - ay) * z00 + ax * (1 - ay) * z10 + (1 - ax) * ay * z01 + ax * ay * z11;
}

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

// pair (i, j, p); mode 0: residual r and outcome (1 = used, 2 = outside frame j, 3 = no depth in j, 4 = behind j's surface by more than
// the gate, 5 = in front of it by more than the gate); mode 1: gradient into grids (unnormalized), loss sum and count of used samples
kernel void pairs(device const int* S [[buffer(0)]], device const float* Z [[buffer(1)]], device const float* G [[buffer(2)]],
                  device const float* M [[buffer(3)]], device const float* Mi [[buffer(4)]], constant P& p [[buffer(5)]],
                  device float* R [[buffer(6)]], device uchar* OK [[buffer(7)]], device atomic_float* dG [[buffer(8)]],
                  device atomic_float* acc [[buffer(9)]], constant int& mode [[buffer(10)]], uint s [[thread_position_in_grid]]) {
    int i = S[3 * s], j = S[3 * s + 1], pixel = S[3 * s + 2];
    int WH = p.W * p.H;
    float vi = float(pixel / p.W) + p.off, ui = float(pixel % p.W) + p.off;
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
    bool inFrame = (q > 0.1f) && (u2 >= 0) && (u2 < p.W) && (v2 >= 0) && (v2 < p.H);
    float uc = clamp(u2, 0.0f, p.W - 1e-3f), vc = clamp(v2, 0.0f, p.H - 1e-3f);
    float dzu, dzv; float rawZj = depthAt(Z, p, j, uc, vc, dzu, dzv);
    int idj[4]; float wj[4]; float duj, dvj;
    float fj = field(G, p, j, uc, vc, idj, wj, duj, dvj);
    float zj = rawZj * exp(fj);
    float r = log(qc) - log(max(zj, 1e-3f));
    uchar outcome = !inFrame ? 2 : rawZj <= 0 ? 3 : r >= p.gate ? 4 : r <= -p.gate ? 5 : 1;
    if (mode == 0) { R[s] = r; OK[s] = outcome; return; }
    if (outcome != 1) return;
    atomic_fetch_add_explicit(&acc[0], log(1 + (r / p.sc) * (r / p.sc)), memory_order_relaxed);
    atomic_fetch_add_explicit(&acc[1], 1.0f, memory_order_relaxed);
    float g = 2 * r / (p.sc * p.sc + r * r);
    // dr/dzi: log q and the position of the hit pixel in j (u2, v2 via q and Y), which moves both j's depth and j's correction
    float du2 = (u2 >= 0 && u2 <= p.W - 1e-3f) ? p.fx * (A.x * q - Y.x * A.z) / (q * q) : 0;
    float dv2 = (v2 >= 0 && v2 <= p.H - 1e-3f) ? p.fy * (A.y * q - Y.y * A.z) / (q * q) : 0;
    float dfj_dzi = duj * du2 + dvj * dv2 + (dzu * du2 + dzv * dv2) / rawZj;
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
    float dzu, dzv; float zz = depthAt(Z, p, f, u, v, dzu, dzv); bool ok = zz > 0;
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
kernel void dc_adam(device float* G [[buffer(0)]], device float* dGp [[buffer(1)]], device float* dGq [[buffer(2)]],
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
