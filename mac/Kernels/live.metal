#include <metal_stdlib>
using namespace metal;
// color from tiles (16×16, F features per pixel) to the texture; white balance: gains on the linear (sRGB-decoded) color
static float lin(float x) { return x <= 0.04045f ? x / 12.92f : pow((x + 0.055f) / 1.055f, 2.4f); }
static float enc(float x) { return x <= 0.0031308f ? x * 12.92f : 1.055f * pow(x, 1 / 2.4f) - 0.055f; }
kernel void to_tex(device const float* out [[buffer(0)]], constant int& tw [[buffer(1)]], constant int& F [[buffer(2)]],
                   constant float4& wb [[buffer(3)]], texture2d<float, access::write> tex [[texture(0)]], uint2 p [[thread_position_in_grid]]) {
    if (p.x >= tex.get_width() || p.y >= tex.get_height()) return;
    // tile layout: 256 consecutive pixels per 16×16 tile, row-major inside the tile
    int tile = int(p.y) / 16 * tw + int(p.x) / 16, inTile = (int(p.y) % 16) * 16 + int(p.x) % 16;
    int s = tile * 256 + inTile;
    float3 c = saturate(float3(out[s * F], out[s * F + 1], out[s * F + 2]));
    if (any(wb.xyz != 1)) c = saturate(float3(enc(lin(c.x) * wb.x), enc(lin(c.y) * wb.y), enc(lin(c.z) * wb.z)));
    tex.write(float4(c, 1), p);
}
