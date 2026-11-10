#include <metal_stdlib>
using namespace metal;
// color from tiles (16×16, F features per pixel) to the texture
kernel void to_tex(device const float* out [[buffer(0)]], constant int& tw [[buffer(1)]], constant int& F [[buffer(2)]],
                   texture2d<float, access::write> tex [[texture(0)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= tex.get_width() || p.y >= tex.get_height()) return;
    // tile layout: 256 consecutive pixels per 16×16 tile, row-major inside the tile
    int tile = int(p.y) / 16 * tw + int(p.x) / 16, inTile = (int(p.y) % 16) * 16 + int(p.x) % 16;
    int s = tile * 256 + inTile;
    tex.write(float4(saturate(out[s * F]), saturate(out[s * F + 1]), saturate(out[s * F + 2]), 1), p);
}
