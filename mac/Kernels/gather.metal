#include <metal_stdlib>
using namespace metal;
// opacity of the selected ones (sigmoid) and the feature to blend: color (3)
kernel void gather(device const float* opac [[buffer(0)]], device const int* sel [[buffer(1)]], device const float* col [[buffer(2)]],
                   device float* op [[buffer(3)]], device float* ft [[buffer(4)]], constant int& n [[buffer(5)]],
                   uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return;
    op[i] = 1.0f / (1.0f + exp(-opac[sel[i]]));
    for (int k = 0; k < 3; k++) ft[3 * i + k] = col[3 * i + k];
}
