// SOG encoding: nearest palette entry of every SH vector (k-means assignment). Points (n, D) and centroids (K, D) as half; each
// thread holds one point in registers and scans the centroids, which the group loads tile by tile into threadgroup memory.
// D (floats per SH vector: 9, 24 or 45) is fixed at compile time (SOG_D), so the point stays in registers.
#include <metal_stdlib>
using namespace metal;
#ifndef SOG_D
#define SOG_D 45
#endif
constant int SOG_TILE = 64;

kernel void sog_nearest(device const half* pts [[buffer(0)]], device const half* cen [[buffer(1)]], device uint* label [[buffer(2)]],
                        device float* dist [[buffer(3)]], constant int& n [[buffer(4)]], constant int& K [[buffer(5)]],
                        uint i [[thread_position_in_grid]], uint t [[thread_index_in_threadgroup]], uint tg [[threads_per_threadgroup]]) {
  threadgroup half tile[SOG_TILE * SOG_D];
  bool live = (int)i < n;
  float p[SOG_D];
  for (int d = 0; d < SOG_D; d++) p[d] = live ? float(pts[(int)i * SOG_D + d]) : 0.0f;
  float best = INFINITY; uint bestK = 0;
  for (int k0 = 0; k0 < K; k0 += SOG_TILE) {
    int count = min(SOG_TILE, K - k0);
    for (int j = (int)t; j < count * SOG_D; j += (int)tg) tile[j] = cen[k0 * SOG_D + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < count; c++) {
      float s = 0;
      for (int d = 0; d < SOG_D; d++) { float e = p[d] - float(tile[c * SOG_D + d]); s = fma(e, e, s); }
      if (s < best) { best = s; bestK = (uint)(k0 + c); }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (live) { label[i] = bestK; dist[i] = best; }
}
