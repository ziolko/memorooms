#include <metal_stdlib>
using namespace metal;
// fl: bit 0 kept (opacity > PRUNE, size < MAX), bit 1 hot (mean gradient > THR), bit 2 large (> 1 % of the scene)
kernel void dens_flags(device const float* ga [[buffer(0)]], device const float* gc [[buffer(1)]], device const float* op [[buffer(2)]],
                       device const float* ls [[buffer(3)]], device float* g [[buffer(4)]], device uchar* fl [[buffer(5)]], constant int& n [[buffer(6)]],
                       constant float& thr [[buffer(7)]], constant float& lmax [[buffer(8)]], constant float& lbig [[buffer(9)]], constant float& prune [[buffer(10)]],
                       uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return;
    float meanGrad = ga[i] / max(gc[i], 1.0f), maxLogScale = max(max(ls[3 * i], ls[3 * i + 1]), ls[3 * i + 2]);
    bool keep = 1.0f / (1.0f + exp(-op[i])) > prune && maxLogScale < lmax, hot = meanGrad > thr && keep;
    g[i] = meanGrad; fl[i] = uchar((keep ? 1 : 0) | (hot ? 2 : 0) | (maxLogScale > lbig ? 4 : 0));
}
// final flags (top-gradient threshold, room): keep / clone / split as 0-1 for the scans
kernel void dens_final(device const float* g [[buffer(0)]], device const uchar* fl [[buffer(1)]], device uint* kU [[buffer(2)]], device uint* cU [[buffer(3)]],
                       device uint* sU [[buffer(4)]], constant int& n [[buffer(5)]], constant float& g2 [[buffer(6)]], constant int& useG2 [[buffer(7)]],
                       constant int& room [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return;
    uchar f = fl[i]; bool hot = (f & 2) && (!useG2 || g[i] >= g2) && room > 0, big = f & 4;
    bool clone = hot && !big, split = hot && big;                          // a split original is removed (replaced by its 2 halves)
    kU[i] = ((f & 1) && !split) ? 1 : 0; cU[i] = clone ? 1 : 0; sU[i] = split ? 1 : 0;
}
kernel void dens_index(device const uint* f [[buffer(0)]], device const uint* off [[buffer(1)]], device uint* idx [[buffer(2)]], constant int& n [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) { if ((int)i < n && f[i]) idx[off[i]] = i; }
inline ulong smix(ulong z) { z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ul; z = (z ^ (z >> 27)) * 0x94D049BB133111EBul; return z ^ (z >> 31); }
// q-th normal number of the sequence from state s (two SplitMix values per number, Box-Muller, cos only)
inline float snormal(ulong s, uint q) {
    ulong v1 = smix(s + 0x9E3779B97F4A7C15ul * ulong(2 * q + 1)), v2 = smix(s + 0x9E3779B97F4A7C15ul * ulong(2 * q + 2));
    float u1 = (float(v1 >> 11) + 1.0f) * 1.1102230246251565e-16f, u2 = float(v2 >> 11) * 1.1102230246251565e-16f;
    return sqrt(-2.0f * log(u1)) * cos(6.283185307179586f * u2);
}
// opacity logit -> logit of the opacity a' with (1 - a')² = 1 - a (two copies stacked look like the original)
inline float half_opac(float o) {
    float alpha = clamp(1.0f / (1.0f + exp(-o)), 1e-4f, 0.999f);
    float alphaNew = clamp(1.0f - sqrt(1.0f - alpha), 1e-4f, 0.999f);
    return log(alphaNew / (1.0f - alphaNew));
}
// nC clones, nS splits; RNG states for clones (sC) and the two split halves (sS0, sS1); KR floats of SH rest per row
struct DP { uint nC, nS; ulong sC, sS0, sS1; int KR; };
// new rows: clones (noise ·0.5·axis), then splits j = 0, 1 (noise ·axis, size / 1.6); written to the append buffers
kernel void dens_new(device const float* means [[buffer(0)]], device const float* ls [[buffer(1)]], device const float* q [[buffer(2)]],
                     device const float* op [[buffer(3)]], device const float* dc [[buffer(4)]], device const float* rest [[buffer(5)]],
                     device const uint* cIdx [[buffer(6)]], device const uint* sIdx [[buffer(7)]], constant DP& P [[buffer(8)]],
                     device float* aM [[buffer(9)]], device float* aL [[buffer(10)]], device float* aQ [[buffer(11)]], device float* aO [[buffer(12)]],
                     device float* aD [[buffer(13)]], device float* aR [[buffer(14)]], uint r [[thread_position_in_grid]]) {
    uint nAdd = P.nC + 2 * P.nS; if (r >= nAdd) return;
    // src: source gaussian; noiseScale: noise × axis length; logShrink: subtracted from log-scales; rngState / seqIdx: RNG stream and position
    uint src; float noiseScale, logShrink; ulong rngState; uint seqIdx;
    if (r < P.nC) { src = cIdx[r]; noiseScale = 0.5f; logShrink = 0; rngState = P.sC; seqIdx = r; }
    else {
        uint splitRow = r - P.nC, whichHalf = splitRow / P.nS, k = splitRow % P.nS;   // rows: all first halves, then all second halves
        src = sIdx[k]; noiseScale = 1.0f; logShrink = log(1.6f); rngState = whichHalf == 0 ? P.sS0 : P.sS1; seqIdx = k;
    }
    float w0 = q[4 * src], x0 = q[4 * src + 1], y0 = q[4 * src + 2], z0 = q[4 * src + 3], l = max(sqrt(w0 * w0 + x0 * x0 + y0 * y0 + z0 * z0), 1e-12f);
    float w = w0 / l, x = x0 / l, y = y0 / l, z = z0 / l;
    // first two columns of the rotation matrix (the gaussian's two main axes)
    float3 c0 = float3(1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), c1 = float3(2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x));
    float a = snormal(rngState, 2 * seqIdx) * noiseScale * exp(ls[3 * src]), b = snormal(rngState, 2 * seqIdx + 1) * noiseScale * exp(ls[3 * src + 1]);
    float3 p = float3(means[3 * src], means[3 * src + 1], means[3 * src + 2]) + c0 * a + c1 * b;
    aM[3 * r] = p.x; aM[3 * r + 1] = p.y; aM[3 * r + 2] = p.z;
    for (int k = 0; k < 3; k++) { aL[3 * r + k] = ls[3 * src + k] - logShrink; aD[3 * r + k] = dc[3 * src + k]; }
    for (int k = 0; k < 4; k++) aQ[4 * r + k] = q[4 * src + k];
    aO[r] = half_opac(op[src]);
    for (int k = 0; k < P.KR; k++) aR[r * P.KR + k] = rest[src * P.KR + k];
}
kernel void dens_halve(device float* op [[buffer(0)]], device const uint* cIdx [[buffer(1)]], constant uint& nC [[buffer(2)]], uint r [[thread_position_in_grid]]) {
    if (r < nC) op[cIdx[r]] = half_opac(op[cIdx[r]]);
}
kernel void dens_rows(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], device const uint* kU [[buffer(2)]], device const uint* off [[buffer(3)]],
                      constant int& k [[buffer(4)]], constant int& n [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= n || !kU[i]) return; uint dstRow = off[i];
    for (int c = 0; c < k; c++) dst[dstRow * k + c] = src[i * k + c];
}
