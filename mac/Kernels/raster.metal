
#include <metal_stdlib>
using namespace metal;
constant float AMIN = 1.0f / 255.0f;
constant float AMAX = 0.99f;

kernel void fwd4(constant float* m2 [[buffer(0)]], constant float* con [[buffer(1)]], constant float* op [[buffer(2)]],
                 constant float* ft [[buffer(3)]], constant float* pl [[buffer(4)]], constant int* gidx [[buffer(5)]],
                 constant int* starts [[buffer(6)]], constant int* counts [[buffer(7)]],
                 device float* out [[buffer(8)]], device float* outz [[buffer(9)]], device float* Tout [[buffer(10)]],
                 device int* ncon [[buffer(11)]], constant int& tw [[buffer(12)]], constant int& F [[buffer(13)]],
                 constant float& tmin [[buffer(14)]], constant float* cam [[buffer(15)]], constant float* zcut [[buffer(16)]],
                 device int* imax [[buffer(17)]],
                 uint gid [[thread_position_in_grid]]) {
  int tile = gid / 256, l = gid % 256;
  float px = (tile % tw) * 16 + (l % 16) + 0.5f, py = (tile / tw) * 16 + (l / 16) + 0.5f;
  float rx = (px - cam[2]) / cam[0], ry = (py - cam[3]) / cam[1];
  int s = starts[tile], e = s + counts[tile];
  float T = 1.0f; float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0}; float az = 0, az2 = 0, af = 0, aw2 = 0;
  float wmax = 0, zmax = 0; int gmax = -1; float znear = 1e9f, zfar = -1e9f; int gn = -1, gf = -1;                       // the pixel's dominant gaussian (largest weight) and its depth
  float zct = zcut[gid];
  int last = s;
  for (int i = s; i < e; i++) {
    int g = gidx[i];
    float dx = px - m2[2 * g], dy = py - m2[2 * g + 1];
    float ca = con[3 * g], cb = con[3 * g + 1], cc = con[3 * g + 2];
    float pw = 0.5f * (ca * dx * dx + cc * dy * dy) + cb * dx * dy;
    if (pw < 0) continue;
    float a = min(AMAX, op[g] * exp(-pw));
    if (a < AMIN) continue;
    float Tn = T * (1 - a);
    if (Tn < tmin) break;
    float w = a * T;
    for (int f = 0; f < F; f++) acc[f] += w * ft[g * F + f];
    constant float* q = pl + 11 * g;
    float num = q[6] * rx + q[7] * ry + q[8];
    float den = max(1e-12f, q[0] * rx * rx + 2 * q[1] * rx * ry + 2 * q[2] * rx + q[3] * ry * ry + 2 * q[4] * ry + q[5]);
    float zc = q[9];
    float zi = clamp(num / den, 0.5f * zc, 2.0f * zc);
    if (op[g] > cam[4]) { float sz = cam[5] * q[10] / sqrt(den); float zn = zi - sz, zf = zi + sz;
      if (zn < znear) { znear = zn; gn = g; } if (zf > zfar) { zfar = zf; gf = g; } }
    az += w * zi; az2 += w * zi * zi;
    if (zct > 0 && zi < zct) af += w;
    aw2 += w * w;
    if (w > wmax) { wmax = w; zmax = zi; gmax = g; }
    T = Tn; last = i + 1;
  }
  for (int f = 0; f < F; f++) out[gid * F + f] = acc[f];
  outz[8 * gid] = az; outz[8 * gid + 1] = az2; outz[8 * gid + 2] = af; outz[8 * gid + 3] = aw2; outz[8 * gid + 4] = wmax; outz[8 * gid + 5] = zmax;
  outz[8 * gid + 6] = gn >= 0 ? znear : 0.0f; outz[8 * gid + 7] = gf >= 0 ? zfar : 0.0f;
  imax[3 * gid] = gmax; imax[3 * gid + 1] = gn; imax[3 * gid + 2] = gf;
  Tout[gid] = T; ncon[gid] = last;
}

kernel void bwd4(constant float* m2 [[buffer(0)]], constant float* con [[buffer(1)]], constant float* op [[buffer(2)]],
                 constant float* ft [[buffer(3)]], constant float* pl [[buffer(4)]], constant int* gidx [[buffer(5)]],
                 constant int* starts [[buffer(6)]], constant int* tend [[buffer(7)]],
                 constant float* gi [[buffer(8)]], constant float* gz [[buffer(9)]], constant float* gT [[buffer(10)]],
                 constant float* Tf [[buffer(11)]], constant int* ncon [[buffer(12)]],
                 device atomic_float* dm [[buffer(13)]], device atomic_float* dc [[buffer(14)]],
                 device atomic_float* dop [[buffer(15)]], device atomic_float* dft [[buffer(16)]],
                 device atomic_float* dpl [[buffer(17)]],
                 constant int& tw [[buffer(18)]], constant int& F [[buffer(19)]], constant float* cam [[buffer(20)]],
                 constant float* zcut [[buffer(21)]], constant int* imax [[buffer(22)]], device atomic_float* dmabs [[buffer(23)]],
                 uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  int tile = gid / 256, l = gid % 256;
  float px = (tile % tw) * 16 + (l % 16) + 0.5f, py = (tile / tw) * 16 + (l / 16) + 0.5f;
  float rx = (px - cam[2]) / cam[0], ry = (py - cam[3]) / cam[1];
  int s = starts[tile], e = tend[tile], mine = ncon[gid];
  float T = Tf[gid];
  float g[8]; for (int f = 0; f < F; f++) g[f] = gi[gid * F + f];
  float gz0 = gz[8 * gid], gz1 = gz[8 * gid + 1], gz2 = gz[8 * gid + 2], gz3 = gz[8 * gid + 3], gz5 = gz[8 * gid + 5], gz6 = gz[8 * gid + 6], gz7 = gz[8 * gid + 7];
  int gmax = imax[3 * gid], gn = imax[3 * gid + 1], gf = imax[3 * gid + 2];                                            // the z_dom channel gradient goes only to the dominant gaussian (no gradient through the selection)
  float zct = zcut[gid];
  float B = T * gT[gid];
  for (int i = e - 1; i >= s; i--) {
    int gg = gidx[i];
    float dmx = 0, dmy = 0, dca = 0, dcb = 0, dcc = 0, dO = 0; float dF[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dq[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; float dsm = 0;
    bool ok = i < mine;
    if (ok) {
      float dx = px - m2[2 * gg], dy = py - m2[2 * gg + 1];
      float ca = con[3 * gg], cb = con[3 * gg + 1], cc = con[3 * gg + 2];
      float pw = 0.5f * (ca * dx * dx + cc * dy * dy) + cb * dx * dy;
      float e0 = op[gg] * exp(-pw);
      float a = min(AMAX, e0);
      ok = pw >= 0 && a >= AMIN;
      if (ok) {
        float Ti = T / (1 - a);
        float w = a * Ti, fg = 0;
        for (int f = 0; f < F; f++) { float v = ft[gg * F + f]; fg += v * g[f]; dF[f] = w * g[f]; }
        constant float* q = pl + 11 * gg;
        float num = q[6] * rx + q[7] * ry + q[8];
        float den = max(1e-12f, q[0] * rx * rx + 2 * q[1] * rx * ry + 2 * q[2] * rx + q[3] * ry * ry + 2 * q[4] * ry + q[5]);
        float zc = q[9];
        float zr = num / den;
        bool zin = zr > 0.5f * zc && zr < 2.0f * zc;
        float zi = clamp(zr, 0.5f * zc, 2.0f * zc);
        // Σw²: the gaussian's “feature” = w, so d/dα_i has the form of a feature channel with fg = 2·w·g (T_i·fg − B/(1−α), B += w·fg = 2w²g)
        fg += zi * gz0 + zi * zi * gz1 + ((zct > 0 && zi < zct) ? gz2 : 0.0f) + 2.0f * w * gz3;
        float dzi = w * (gz0 + 2 * zi * gz1) + ((gg == gmax) ? gz5 : 0.0f) + ((gg == gn) ? gz6 : 0.0f) + ((gg == gf) ? gz7 : 0.0f);
        if (zin) { float ka = dzi / den, kp = -dzi * zr / den;
          dq[0] = kp * rx * rx; dq[1] = 2 * kp * rx * ry; dq[2] = 2 * kp * rx; dq[3] = kp * ry * ry; dq[4] = 2 * kp * ry; dq[5] = kp;
          dq[6] = ka * rx; dq[7] = ka * ry; dq[8] = ka; }
        if (op[gg] > cam[4] && (gg == gn || gg == gf)) {
          float sq = sqrt(den), sz = cam[5] * q[10] / sq;
          float dsz = ((gg == gf) ? gz7 : 0.0f) - ((gg == gn) ? gz6 : 0.0f);
          float dden = -0.5f * dsz * sz / den;
          dq[0] += dden * rx * rx; dq[1] += dden * 2 * rx * ry; dq[2] += dden * 2 * rx; dq[3] += dden * ry * ry; dq[4] += dden * 2 * ry; dq[5] += dden;
          dsm += dsz * cam[5] / sq; }
        float da = Ti * fg - B / (1 - a);
        B += w * fg;
        T = Ti;
        if (e0 <= AMAX) {
          dO = da * exp(-pw);
          float dpw = -da * a;
          dca = 0.5f * dx * dx * dpw; dcb = dx * dy * dpw; dcc = 0.5f * dy * dy * dpw;
          dmx = -(ca * dx + cb * dy) * dpw; dmy = -(cb * dx + cc * dy) * dpw;
        }
      }
    }
    float amx = simd_sum(fabs(dmx)), amy = simd_sum(fabs(dmy));       // 2026-11-04 AbsGS: Σ|pixel contribution| (without cancellation) for densification
    dmx = simd_sum(dmx); dmy = simd_sum(dmy); dca = simd_sum(dca); dcb = simd_sum(dcb); dcc = simd_sum(dcc); dO = simd_sum(dO);
    for (int j = 0; j < 9; j++) dq[j] = simd_sum(dq[j]);
    dsm = simd_sum(dsm);
    for (int f = 0; f < F; f++) dF[f] = simd_sum(dF[f]);
    bool any = simd_any(ok);
    if (lane == 0 && any) {
      atomic_fetch_add_explicit(&dm[2 * gg], dmx, memory_order_relaxed);
      atomic_fetch_add_explicit(&dm[2 * gg + 1], dmy, memory_order_relaxed);
      atomic_fetch_add_explicit(&dmabs[2 * gg], amx, memory_order_relaxed);
      atomic_fetch_add_explicit(&dmabs[2 * gg + 1], amy, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gg], dca, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gg + 1], dcb, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gg + 2], dcc, memory_order_relaxed);
      atomic_fetch_add_explicit(&dop[gg], dO, memory_order_relaxed);
      for (int f = 0; f < F; f++) atomic_fetch_add_explicit(&dft[gg * F + f], dF[f], memory_order_relaxed);
      for (int j = 0; j < 9; j++) atomic_fetch_add_explicit(&dpl[11 * gg + j], dq[j], memory_order_relaxed);
      atomic_fetch_add_explicit(&dpl[11 * gg + 10], dsm, memory_order_relaxed);
    }
  }
}
