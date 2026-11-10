
#include <metal_stdlib>
using namespace metal;
kernel void qnorm(device float* q [[buffer(0)]], constant int& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if ((int)i >= n) return;
  float a = q[4 * i], b = q[4 * i + 1], c = q[4 * i + 2], d = q[4 * i + 3];
  float len = max(sqrt(a * a + b * b + c * c + d * d), 1e-12f);
  q[4 * i] = a / len; q[4 * i + 1] = b / len; q[4 * i + 2] = c / len; q[4 * i + 3] = d / len;
}
// clamp log-thickness lt to [lo, larger of the two log-axes ls]
kernel void thick(device float* lt [[buffer(0)]], constant float* ls [[buffer(1)]], constant int& n [[buffer(2)]],
                  constant float& lo [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if ((int)i >= n) return;
  lt[i] = min(max(lt[i], lo), max(ls[2 * i], ls[2 * i + 1]));
}
