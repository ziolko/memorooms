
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
  int tile = gid / 256, pixInTile = gid % 256;
  float px = (tile % tw) * 16 + (pixInTile % 16) + 0.5f, py = (tile / tw) * 16 + (pixInTile / 16) + 0.5f;
  float rx = (px - cam[2]) / cam[0], ry = (py - cam[3]) / cam[1];
  int first = starts[tile], end = first + counts[tile];
  // feat: Σ w·features; sumWZ, sumWZ2: Σ w·z, Σ w·z²; sumWFront: Σ w in front of zCut; sumW2: Σ w² (w = alpha·T, the blending weight)
  float T = 1.0f; float feat[8] = {0, 0, 0, 0, 0, 0, 0, 0}; float sumWZ = 0, sumWZ2 = 0, sumWFront = 0, sumW2 = 0;
  float wmax = 0, zmax = 0; int gmax = -1;                                                // the pixel's dominant gaussian (largest weight) and its depth
  float znear = 1e9f, zfar = -1e9f; int gNear = -1, gFar = -1;                            // nearest front / farthest back extent of the opaque gaussians
  float zCut = zcut[gid];
  int last = first;
  for (int i = first; i < end; i++) {
    int gauss = gidx[i];
    float dx = px - m2[2 * gauss], dy = py - m2[2 * gauss + 1];
    float ca = con[3 * gauss], cb = con[3 * gauss + 1], cc = con[3 * gauss + 2];
    float power = 0.5f * (ca * dx * dx + cc * dy * dy) + cb * dx * dy;
    if (power < 0) continue;
    float a = min(AMAX, op[gauss] * exp(-power));
    if (a < AMIN) continue;
    float Tnext = T * (1 - a);
    if (Tnext < tmin) break;
    float w = a * T;
    for (int f = 0; f < F; f++) feat[f] += w * ft[gauss * F + f];
    // per-pixel depth: intersection of the pixel ray (rx, ry, 1) with the gaussian's plane quadric (pl layout as in pfwd)
    constant float* plane = pl + 11 * gauss;
    float num = plane[6] * rx + plane[7] * ry + plane[8];
    float den = max(1e-12f, plane[0] * rx * rx + 2 * plane[1] * rx * ry + 2 * plane[2] * rx + plane[3] * ry * ry + 2 * plane[4] * ry + plane[5]);
    float zc = plane[9];
    float depth = clamp(num / den, 0.5f * zc, 2.0f * zc);
    if (op[gauss] > cam[4]) { float sz = cam[5] * plane[10] / sqrt(den); float zn = depth - sz, zf = depth + sz;
      if (zn < znear) { znear = zn; gNear = gauss; } if (zf > zfar) { zfar = zf; gFar = gauss; } }
    sumWZ += w * depth; sumWZ2 += w * depth * depth;
    if (zCut > 0 && depth < zCut) sumWFront += w;
    sumW2 += w * w;
    if (w > wmax) { wmax = w; zmax = depth; gmax = gauss; }
    T = Tnext; last = i + 1;
  }
  for (int f = 0; f < F; f++) out[gid * F + f] = feat[f];
  // outz (8 per pixel): Σwz, Σwz², Σw in front of zCut, Σw², max w, z of max w, near z, far z
  outz[8 * gid] = sumWZ; outz[8 * gid + 1] = sumWZ2; outz[8 * gid + 2] = sumWFront; outz[8 * gid + 3] = sumW2; outz[8 * gid + 4] = wmax; outz[8 * gid + 5] = zmax;
  outz[8 * gid + 6] = gNear >= 0 ? znear : 0.0f; outz[8 * gid + 7] = gFar >= 0 ? zfar : 0.0f;
  imax[3 * gid] = gmax; imax[3 * gid + 1] = gNear; imax[3 * gid + 2] = gFar;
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
  int tile = gid / 256, pixInTile = gid % 256;
  float px = (tile % tw) * 16 + (pixInTile % 16) + 0.5f, py = (tile / tw) * 16 + (pixInTile / 16) + 0.5f;
  float rx = (px - cam[2]) / cam[0], ry = (py - cam[3]) / cam[1];
  int first = starts[tile], end = tend[tile], numContrib = ncon[gid];
  float T = Tf[gid];
  float dLdPixel[8]; for (int f = 0; f < F; f++) dLdPixel[f] = gi[gid * F + f];
  float gz0 = gz[8 * gid], gz1 = gz[8 * gid + 1], gz2 = gz[8 * gid + 2], gz3 = gz[8 * gid + 3], gz5 = gz[8 * gid + 5], gz6 = gz[8 * gid + 6], gz7 = gz[8 * gid + 7];
  int gmax = imax[3 * gid], gNear = imax[3 * gid + 1], gFar = imax[3 * gid + 2];                                            // the z_dom channel gradient goes only to the dominant gaussian (no gradient through the selection)
  float zCut = zcut[gid];
  float B = T * gT[gid];                                 // back-to-front: B = contribution of everything behind the current gaussian
  for (int i = end - 1; i >= first; i--) {
    int gauss = gidx[i];
    float dmx = 0, dmy = 0, dca = 0, dcb = 0, dcc = 0, dO = 0; float dF[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dq[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; float dsm = 0;
    bool ok = i < numContrib;
    if (ok) {
      float dx = px - m2[2 * gauss], dy = py - m2[2 * gauss + 1];
      float ca = con[3 * gauss], cb = con[3 * gauss + 1], cc = con[3 * gauss + 2];
      float power = 0.5f * (ca * dx * dx + cc * dy * dy) + cb * dx * dy;
      float alphaRaw = op[gauss] * exp(-power);
      float a = min(AMAX, alphaRaw);
      ok = power >= 0 && a >= AMIN;
      if (ok) {
        float Ti = T / (1 - a);
        float w = a * Ti, fg = 0;
        for (int f = 0; f < F; f++) { float v = ft[gauss * F + f]; fg += v * dLdPixel[f]; dF[f] = w * dLdPixel[f]; }
        constant float* plane = pl + 11 * gauss;
        float num = plane[6] * rx + plane[7] * ry + plane[8];
        float den = max(1e-12f, plane[0] * rx * rx + 2 * plane[1] * rx * ry + 2 * plane[2] * rx + plane[3] * ry * ry + 2 * plane[4] * ry + plane[5]);
        float zc = plane[9];
        float zRaw = num / den;
        bool zInRange = zRaw > 0.5f * zc && zRaw < 2.0f * zc;
        float depth = clamp(zRaw, 0.5f * zc, 2.0f * zc);
        // Σw²: the gaussian's “feature” = w, so d/dα_i has the form of a feature channel with fg = 2·w·g (T_i·fg − B/(1−α), B += w·fg = 2w²g)
        fg += depth * gz0 + depth * depth * gz1 + ((zCut > 0 && depth < zCut) ? gz2 : 0.0f) + 2.0f * w * gz3;
        float dzi = w * (gz0 + 2 * depth * gz1) + ((gauss == gmax) ? gz5 : 0.0f) + ((gauss == gNear) ? gz6 : 0.0f) + ((gauss == gFar) ? gz7 : 0.0f);
        if (zInRange) { float ka = dzi / den, kp = -dzi * zRaw / den;
          dq[0] = kp * rx * rx; dq[1] = 2 * kp * rx * ry; dq[2] = 2 * kp * rx; dq[3] = kp * ry * ry; dq[4] = 2 * kp * ry; dq[5] = kp;
          dq[6] = ka * rx; dq[7] = ka * ry; dq[8] = ka; }
        if (op[gauss] > cam[4] && (gauss == gNear || gauss == gFar)) {
          float sq = sqrt(den), sz = cam[5] * plane[10] / sq;
          float dsz = ((gauss == gFar) ? gz7 : 0.0f) - ((gauss == gNear) ? gz6 : 0.0f);
          float dden = -0.5f * dsz * sz / den;
          dq[0] += dden * rx * rx; dq[1] += dden * 2 * rx * ry; dq[2] += dden * 2 * rx; dq[3] += dden * ry * ry; dq[4] += dden * 2 * ry; dq[5] += dden;
          dsm += dsz * cam[5] / sq; }
        float da = Ti * fg - B / (1 - a);
        B += w * fg;
        T = Ti;
        if (alphaRaw <= AMAX) {
          dO = da * exp(-power);
          float dpw = -da * a;
          dca = 0.5f * dx * dx * dpw; dcb = dx * dy * dpw; dcc = 0.5f * dy * dy * dpw;
          dmx = -(ca * dx + cb * dy) * dpw; dmy = -(cb * dx + cc * dy) * dpw;
        }
      }
    }
    float amx = simd_sum(fabs(dmx)), amy = simd_sum(fabs(dmy));       // AbsGS: Σ|pixel contribution| (without cancellation) for densification
    dmx = simd_sum(dmx); dmy = simd_sum(dmy); dca = simd_sum(dca); dcb = simd_sum(dcb); dcc = simd_sum(dcc); dO = simd_sum(dO);
    for (int j = 0; j < 9; j++) dq[j] = simd_sum(dq[j]);
    dsm = simd_sum(dsm);
    for (int f = 0; f < F; f++) dF[f] = simd_sum(dF[f]);
    bool any = simd_any(ok);
    if (lane == 0 && any) {
      atomic_fetch_add_explicit(&dm[2 * gauss], dmx, memory_order_relaxed);
      atomic_fetch_add_explicit(&dm[2 * gauss + 1], dmy, memory_order_relaxed);
      atomic_fetch_add_explicit(&dmabs[2 * gauss], amx, memory_order_relaxed);
      atomic_fetch_add_explicit(&dmabs[2 * gauss + 1], amy, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gauss], dca, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gauss + 1], dcb, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gauss + 2], dcc, memory_order_relaxed);
      atomic_fetch_add_explicit(&dop[gauss], dO, memory_order_relaxed);
      for (int f = 0; f < F; f++) atomic_fetch_add_explicit(&dft[gauss * F + f], dF[f], memory_order_relaxed);
      for (int j = 0; j < 9; j++) atomic_fetch_add_explicit(&dpl[11 * gauss + j], dq[j], memory_order_relaxed);
      atomic_fetch_add_explicit(&dpl[11 * gauss + 10], dsm, memory_order_relaxed);
    }
  }
}
