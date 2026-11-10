#include <metal_stdlib>
using namespace metal;
// opacity of the selected ones (sigmoid) and features to blend: color (3) + normal or position (3)
kernel void gather(device const float* opac [[buffer(0)]], device const int* sel [[buffer(1)]], device const float* col [[buffer(2)]],
                   device const float* f3 [[buffer(3)]], device float* op [[buffer(4)]], device float* ft [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    op[i] = 1.0f / (1.0f + exp(-opac[sel[i]]));
    for (int k = 0; k < 3; k++) { ft[6 * i + k] = col[3 * i + k]; ft[6 * i + 3 + k] = f3[3 * i + k]; }
}
