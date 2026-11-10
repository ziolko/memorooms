
#include <metal_stdlib>
using namespace metal;
kernel void qnorm(device float* q [[buffer(0)]], constant int& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if ((int)i >= n) return;
  float a = q[4 * i], b = q[4 * i + 1], c = q[4 * i + 2], d = q[4 * i + 3];
  float len = max(sqrt(a * a + b * b + c * c + d * d), 1e-12f);
  q[4 * i] = a / len; q[4 * i + 1] = b / len; q[4 * i + 2] = c / len; q[4 * i + 3] = d / len;
}
