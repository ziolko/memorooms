
#include <metal_stdlib>
using namespace metal;
constant float AMIN = 1.0f / 255.0f;
constant float AMAX = 0.99f;

kernel void fwd4(constant float* m2 [[buffer(0)]], constant float* con [[buffer(1)]], constant float* op [[buffer(2)]],
                 constant float* ft [[buffer(3)]], constant float* pl [[buffer(4)]], constant int* gidx [[buffer(5)]],
                 constant int* starts [[buffer(6)]], constant int* counts [[buffer(7)]],
                 device float* out [[buffer(8)]], device float* outz [[buffer(9)]], device float* Tout [[buffer(10)]],
                 device int* ncon [[buffer(11)]], constant int& tw [[buffer(12)]], constant int& F [[buffer(13)]],
                 constant float& tmin [[buffer(14)]], constant float* cam [[buffer(15)]], device int* imax [[buffer(16)]],
                 uint gid [[thread_position_in_grid]]) {
  int tile = gid / 256, pixInTile = gid % 256;
  float px = (tile % tw) * 16 + (pixInTile % 16) + 0.5f, py = (tile / tw) * 16 + (pixInTile / 16) + 0.5f;
  float rx = (px - cam[2]) / cam[0], ry = (py - cam[3]) / cam[1];
  int first = starts[tile], end = first + counts[tile];
  // feat: Σ w·features; sumWZ: Σ w·z (w = alpha·T, the blending weight)
  float T = 1.0f; float feat[8] = {0, 0, 0, 0, 0, 0, 0, 0}; float sumWZ = 0;
  float znear = 1e9f, zfar = -1e9f; int gNear = -1, gFar = -1;                            // nearest front / farthest back extent of the opaque gaussians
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
    sumWZ += w * depth;
    T = Tnext; last = i + 1;
  }
  for (int f = 0; f < F; f++) out[gid * F + f] = feat[f];
  // outz (3 per pixel): Σwz, near z, far z; imax (2 per pixel): the gaussians of near z and far z
  outz[3 * gid] = sumWZ; outz[3 * gid + 1] = gNear >= 0 ? znear : 0.0f; outz[3 * gid + 2] = gFar >= 0 ? zfar : 0.0f;
  imax[2 * gid] = gNear; imax[2 * gid + 1] = gFar;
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
                 constant int* imax [[buffer(21)]],
                 uint gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  int tile = gid / 256, pixInTile = gid % 256;
  float px = (tile % tw) * 16 + (pixInTile % 16) + 0.5f, py = (tile / tw) * 16 + (pixInTile / 16) + 0.5f;
  float rx = (px - cam[2]) / cam[0], ry = (py - cam[3]) / cam[1];
  int first = starts[tile], end = tend[tile], numContrib = ncon[gid];
  float T = Tf[gid];
  float dLdPixel[8]; for (int f = 0; f < F; f++) dLdPixel[f] = gi[gid * F + f];
  // depth gradients (gz, 2 per pixel) w.r.t. near z and far z go only to the gaussians that set them (no gradient through the selection)
  float gzn = gz[2 * gid], gzf = gz[2 * gid + 1];
  int gNear = imax[2 * gid], gFar = imax[2 * gid + 1];
  float B = T * gT[gid];                                 // back-to-front: B = contribution of everything behind the current gaussian
  for (int i = end - 1; i >= first; i--) {
    int gauss = gidx[i];
    float dmx = 0, dmy = 0, dca = 0, dcb = 0, dcc = 0, dO = 0; float dF[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float dq[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}; float dsm = 0;
    bool ok = i < numContrib, nf = false;                // nf: the gaussian sets this pixel's near or far z (plane gradients)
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
        nf = gauss == gNear || gauss == gFar;
        if (nf) {                                         // per-pixel depth of the gaussian's plane quadric (as in fwd4) and its gradient
          constant float* plane = pl + 11 * gauss;
          float num = plane[6] * rx + plane[7] * ry + plane[8];
          float den = max(1e-12f, plane[0] * rx * rx + 2 * plane[1] * rx * ry + 2 * plane[2] * rx + plane[3] * ry * ry + 2 * plane[4] * ry + plane[5]);
          float zc = plane[9];
          float zRaw = num / den;
          float dzi = ((gauss == gNear) ? gzn : 0.0f) + ((gauss == gFar) ? gzf : 0.0f);
          if (zRaw > 0.5f * zc && zRaw < 2.0f * zc) { float ka = dzi / den, kp = -dzi * zRaw / den;
            dq[0] = kp * rx * rx; dq[1] = 2 * kp * rx * ry; dq[2] = 2 * kp * rx; dq[3] = kp * ry * ry; dq[4] = 2 * kp * ry; dq[5] = kp;
            dq[6] = ka * rx; dq[7] = ka * ry; dq[8] = ka; }
          if (op[gauss] > cam[4]) {
            float sq = sqrt(den), sz = cam[5] * plane[10] / sq;
            float dsz = ((gauss == gFar) ? gzf : 0.0f) - ((gauss == gNear) ? gzn : 0.0f);
            float dden = -0.5f * dsz * sz / den;
            dq[0] += dden * rx * rx; dq[1] += dden * 2 * rx * ry; dq[2] += dden * 2 * rx; dq[3] += dden * ry * ry; dq[4] += dden * 2 * ry; dq[5] += dden;
            dsm += dsz * cam[5] / sq; }
        }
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
    if (!simd_any(ok)) continue;                         // no pixel of this SIMD group blends the gaussian: nothing to add
    dmx = simd_sum(dmx); dmy = simd_sum(dmy); dca = simd_sum(dca); dcb = simd_sum(dcb); dcc = simd_sum(dcc); dO = simd_sum(dO);
    bool anyNF = simd_any(nf);                          // plane gradients only where some lane's near / far gaussian is this one
    if (anyNF) { for (int j = 0; j < 9; j++) dq[j] = simd_sum(dq[j]); dsm = simd_sum(dsm); }
    for (int f = 0; f < F; f++) dF[f] = simd_sum(dF[f]);
    if (lane == 0) {
      atomic_fetch_add_explicit(&dm[2 * gauss], dmx, memory_order_relaxed);
      atomic_fetch_add_explicit(&dm[2 * gauss + 1], dmy, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gauss], dca, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gauss + 1], dcb, memory_order_relaxed);
      atomic_fetch_add_explicit(&dc[3 * gauss + 2], dcc, memory_order_relaxed);
      atomic_fetch_add_explicit(&dop[gauss], dO, memory_order_relaxed);
      for (int f = 0; f < F; f++) atomic_fetch_add_explicit(&dft[gauss * F + f], dF[f], memory_order_relaxed);
      if (anyNF) {
        for (int j = 0; j < 9; j++) atomic_fetch_add_explicit(&dpl[11 * gauss + j], dq[j], memory_order_relaxed);
        atomic_fetch_add_explicit(&dpl[11 * gauss + 10], dsm, memory_order_relaxed);
      }
    }
  }
}
