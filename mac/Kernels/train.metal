#include <metal_stdlib>
using namespace metal;
constant int TW_ = 80;
constant int GX_ = TRAIN_GX, GY_ = TRAIN_GY, GN_ = TRAIN_GN;      // TRAIN_*: #defines prepended at load time (Trainer.GX, GY)
// per-channel frame gain map: bilinear from nodes at the frame corners (align_corners), multipliers exp(log); gm[3·node + channel]
inline float3 gmapAt(int x, int y, int W, int H, constant float* gm) {
    float u = (float)x * (GX_ - 1) / (float)(W - 1), v = (float)y * (GY_ - 1) / (float)(H - 1);
    int i0 = min((int)u, GX_ - 2), j0 = min((int)v, GY_ - 2); float fu = u - i0, fv = v - j0;
    // offsets of the 4 surrounding nodes: top-left, top-right, bottom-left, bottom-right
    int tl = 3 * (j0 * GX_ + i0), tr = tl + 3, bl = 3 * ((j0 + 1) * GX_ + i0), br = bl + 3;
    float3 logGain = (1 - fu) * (1 - fv) * float3(gm[tl], gm[tl + 1], gm[tl + 2]) + fu * (1 - fv) * float3(gm[tr], gm[tr + 1], gm[tr + 2])
             + (1 - fu) * fv * float3(gm[bl], gm[bl + 1], gm[bl + 2]) + fu * fv * float3(gm[br], gm[br + 1], gm[br + 2]);
    return exp(logGain);
}
kernel void compact(device const char* vis [[buffer(0)]], device const uint* off [[buffer(1)]], device int* sel [[buffer(2)]], constant int& n [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) { if ((int)i < n && vis[i]) sel[off[i]] = int(i); }
kernel void vis_u32(device const char* vis [[buffer(0)]], device uint* o [[buffer(1)]], constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < n) o[i] = vis[i] ? 1 : 0; }
kernel void gather_xyz(device const float* opac [[buffer(0)]], device const int* sel [[buffer(1)]], device const float* col [[buffer(2)]],
                       device const float* means [[buffer(3)]], device float* op [[buffer(4)]], device float* ft [[buffer(5)]], constant int& n [[buffer(6)]],
                       uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return; int src = sel[i];
    op[i] = 1.0f / (1.0f + exp(-opac[src]));
    for (int k = 0; k < 3; k++) { ft[6 * i + k] = col[3 * i + k]; ft[6 * i + 3 + k] = means[3 * src + k]; }
}
// image pixel (x, y) -> index in the tile layout (16×16 tiles, 256 consecutive pixels each); `s` below is always such an index
// render outputs per tile-layout pixel: out (6: rgb, position·A), outz (8, see fwd4), T (transmittance, A = 1 - T)
inline int tidx(int x, int y, int tw) { return ((y / 16) * tw + x / 16) * 256 + (y % 16) * 16 + x % 16; }

// lens vignetting: photo ≈ render · G, G = 1 + a·r² + b·r⁴, r² = 2((x-cx)/W)² + 2((y-cy)/H)² (frame corner ≈ 1), a and b
// learned together with the model (one pair for the whole recording). Without it a uniform surface seen once in the center, once in a frame corner
// (e.g. ~7 % darker in the corner of an ultrawide lens) gets dark semi-transparent gaussians in front of it - gray blotches from new viewpoints.
inline float vigr2(int x, int y, int W, int H, float cx, float cy) {
    float dx = ((float)x + 0.5f - cx) / (float)W, dy = ((float)y + 0.5f - cy) / (float)H; return 2 * (dx * dx + dy * dy); }
inline float vig(float r2, float a, float b) { return 1 + a * r2 + b * r2 * r2; }
// frame gain map fit (gradient-free): log(photo / render·G) per channel in GX×GY cells (pixels outside the mask
// and nearly black / white by luminance skipped) -> acc[16 + 3·cell + channel] sum, acc[16 + 3·GN_ + cell] count
kernel void gfit(device const float* out [[buffer(0)]], device const uchar* gt8 [[buffer(1)]], device const uchar* mbits [[buffer(2)]],
                 device atomic_float* acc [[buffer(3)]], constant int& W [[buffer(4)]], constant int& H [[buffer(5)]], constant int& tw [[buffer(6)]],
                 constant float* vg [[buffer(7)]], uint p [[thread_position_in_grid]]) {
    if ((int)p >= W * H) return;
    int x = p % W, y = p / W, s = tidx(x, y, tw);
    float m = (mbits[p >> 3] >> (7 - (p & 7))) & 1; if (m <= 0) return;    // mask: 1 bit per pixel, MSB first
    float G = vig(vigr2(x, y, W, H, vg[2], vg[3]), vg[0], vg[1]);
    float lumRender = G * (0.299f * out[6 * s] + 0.587f * out[6 * s + 1] + 0.114f * out[6 * s + 2]);
    float lumPhoto = (0.299f * gt8[3 * p] + 0.587f * gt8[3 * p + 1] + 0.114f * gt8[3 * p + 2]) / 255.0f;
    if (lumRender <= 0.05f || lumPhoto <= 0.05f || lumRender >= 0.97f || lumPhoto >= 0.97f) return;
    int cell = (y * GY_ / H) * GX_ + x * GX_ / W;
    for (int c = 0; c < 3; c++) {
        float logRatio = clamp(log(max(float(gt8[3 * p + c]) / 255.0f, 1e-3f) / max(G * out[6 * s + c], 1e-3f)), -0.5f, 0.5f);
        atomic_fetch_add_explicit(&acc[16 + 3 * cell + c], logRatio, memory_order_relaxed);
    }
    atomic_fetch_add_explicit(&acc[16 + 3 * GN_ + cell], 1.0f, memory_order_relaxed);
}
// preparation: image x = G·rgb·M + gt·(1-M) (for SSIM), sums: ΣM, Σ(A>0.5)·M, |G·rgb-gt|·M (for the log); vg = [a, b, cx, cy],
// gm = frame gain map (GX×GY log), G = vignette · map
kernel void prep(device const float* out [[buffer(0)]], device const float* T [[buffer(1)]], device const uchar* gt8 [[buffer(2)]],
                 device const uchar* mbits [[buffer(3)]], device float* X [[buffer(4)]], device float* Y [[buffer(5)]], device float* Mf [[buffer(6)]],
                 device atomic_float* acc [[buffer(7)]], constant int& W [[buffer(8)]], constant int& H [[buffer(9)]], constant int& tw [[buffer(10)]],
                 constant float* vg [[buffer(11)]], constant float* gm [[buffer(12)]], uint p [[thread_position_in_grid]]) {
    if ((int)p >= W * H) return;
    int x = p % W, y = p / W, s = tidx(x, y, tw);
    float m = (mbits[p >> 3] >> (7 - (p & 7))) & 1;
    float a = max(1 - T[s], 1e-4f); float l1 = 0;
    float3 G = vig(vigr2(x, y, W, H, vg[2], vg[3]), vg[0], vg[1]) * gmapAt(x, y, W, H, gm);
    for (int c = 0; c < 3; c++) {
        float rendered = G[c] * out[6 * s + c], photo = float(gt8[3 * p + c]) / 255.0f;
        X[c * W * H + p] = rendered * m + photo * (1 - m); Y[c * W * H + p] = photo; l1 += fabs(rendered - photo) * m;
    }
    Mf[p] = m;
    atomic_fetch_add_explicit(&acc[0], m, memory_order_relaxed);
    atomic_fetch_add_explicit(&acc[1], (a > 0.5f ? 1.0f : 0.0f) * m, memory_order_relaxed);
    atomic_fetch_add_explicit(&acc[2], l1, memory_order_relaxed);
}
// convolution with a Gaussian window (11, σ 1.5) without padding: horizontal (in: nc maps W×H -> W-10), vertical (H -> H-10); transposed (full)
kernel void conv_h(device const float* in [[buffer(0)]], device float* o [[buffer(1)]], constant float* g [[buffer(2)]], constant int& W [[buffer(3)]],
                   constant int& H [[buffer(4)]], constant int& nc [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    int Wo = W - 10; if ((int)i >= Wo * H * nc) return;
    int c = i / (Wo * H), r = i % (Wo * H), y = r / Wo, x = r % Wo; float s = 0;
    for (int k = 0; k < 11; k++) s += g[k] * in[c * W * H + y * W + x + k];
    o[i] = s;
}
kernel void conv_v(device const float* in [[buffer(0)]], device float* o [[buffer(1)]], constant float* g [[buffer(2)]], constant int& W [[buffer(3)]],
                   constant int& H [[buffer(4)]], constant int& nc [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    int Ho = H - 10; if ((int)i >= W * Ho * nc) return;
    int c = i / (W * Ho), r = i % (W * Ho), y = r / W, x = r % W; float s = 0;
    for (int k = 0; k < 11; k++) s += g[k] * in[c * W * H + (y + k) * W + x];
    o[i] = s;
}
kernel void convT_v(device const float* in [[buffer(0)]], device float* o [[buffer(1)]], constant float* g [[buffer(2)]], constant int& W [[buffer(3)]],
                    constant int& Ho [[buffer(4)]], constant int& nc [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    int H = Ho + 10; if ((int)i >= W * H * nc) return;
    int c = i / (W * H), r = i % (W * H), y = r / W, x = r % W; float s = 0;
    for (int k = 0; k < 11; k++) { int yy = y - k; if (yy >= 0 && yy < Ho) s += g[k] * in[c * W * Ho + yy * W + x]; }
    o[i] = s;
}
kernel void convT_h(device const float* in [[buffer(0)]], device float* o [[buffer(1)]], constant float* g [[buffer(2)]], constant int& Wo [[buffer(3)]],
                    constant int& H [[buffer(4)]], constant int& nc [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    int W = Wo + 10; if ((int)i >= W * H * nc) return;
    int c = i / (W * H), r = i % (W * H), y = r / W, x = r % W; float s = 0;
    for (int k = 0; k < 11; k++) { int xx = x - k; if (xx >= 0 && xx < Wo) s += g[k] * in[c * Wo * H + y * Wo + xx]; }
    o[i] = s;
}
// maps for SSIM: [x, y, x², y², x·y] × 3 channels
kernel void ssim_in(device const float* X [[buffer(0)]], device const float* Y [[buffer(1)]], device float* o [[buffer(2)]], constant int& n [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    if ((int)i >= 3 * n) return; float x = X[i], y = Y[i];
    o[i] = x; o[3 * n + i] = y; o[6 * n + i] = x * x; o[9 * n + i] = y * y; o[12 * n + i] = x * y;
}
// SSIM at a map point and gradient coefficients w.r.t. μx, E[x²], E[x·y] (together with dL/dS = -0.2 / count)
kernel void ssim_map(device const float* f [[buffer(0)]], device float* gc [[buffer(1)]], device atomic_float* acc [[buffer(2)]],
                     constant int& n [[buffer(3)]], constant float& dLdS [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= 3 * n) return;
    float mx = f[i], my = f[3 * n + i], exx = f[6 * n + i], eyy = f[9 * n + i], exy = f[12 * n + i];
    float c1 = 0.0001f, c2 = 0.0009f;
    float vx = exx - mx * mx, vy = eyy - my * my, cxy = exy - mx * my;
    float A1 = 2 * mx * my + c1, A2 = 2 * cxy + c2, B1 = mx * mx + my * my + c1, B2 = vx + vy + c2;
    float S = A1 * A2 / (B1 * B2);
    atomic_fetch_add_explicit(&acc[3], S, memory_order_relaxed);
    float dA1 = A2 / (B1 * B2), dA2 = A1 / (B1 * B2), dB1 = -S / B1, dB2 = -S / B2;
    gc[i] = dLdS * (dA1 * 2 * my + dA2 * (-2 * my) + dB1 * 2 * mx + dB2 * (-2 * mx));
    gc[3 * n + i] = dLdS * dB2;
    gc[6 * n + i] = dLdS * 2 * dA2;
}
// SSIM in a single pass: 11×11 window (product of Gaussian weights, no padding) on x = rgb·M + gt·(1-M) and y = gt; at a map point
// S and gradient coefficients w.r.t. μx, E[x²], E[x·y] (with dL/dS); no intermediate maps
kernel void ssim_fwd(device const float* X [[buffer(0)]], device const float* Y [[buffer(1)]], device float* gc [[buffer(2)]], device atomic_float* acc [[buffer(3)]],
                     constant float* g [[buffer(4)]], constant int& W [[buffer(5)]], constant int& H [[buffer(6)]], constant float& dLdS [[buffer(7)]],
                     uint i [[thread_position_in_grid]]) {
    int Wo = W - 10, Ho = H - 10, nm = Wo * Ho; if ((int)i >= 3 * nm) return;
    int c = i / nm, r = i % nm, y = r / Wo, x = r % Wo; float mx = 0, my = 0, exx = 0, eyy = 0, exy = 0;
    device const float* Xc = X + c * W * H; device const float* Yc = Y + c * W * H;
    for (int a = 0; a < 11; a++) { float ga = g[a]; int row = (y + a) * W + x;
        for (int b = 0; b < 11; b++) {
            float w = ga * g[b], xv = Xc[row + b], yv = Yc[row + b];
            mx += w * xv; my += w * yv; exx += w * xv * xv; eyy += w * yv * yv; exy += w * xv * yv;
        } }
    float c1 = 0.0001f, c2 = 0.0009f, vx = exx - mx * mx, vy = eyy - my * my, cxy = exy - mx * my;
    float A1 = 2 * mx * my + c1, A2 = 2 * cxy + c2, B1 = mx * mx + my * my + c1, B2 = vx + vy + c2, S = A1 * A2 / (B1 * B2);
    atomic_fetch_add_explicit(&acc[3], S, memory_order_relaxed);
    float dA1 = A2 / (B1 * B2), dA2 = A1 / (B1 * B2), dB1 = -S / B1, dB2 = -S / B2;
    gc[i] = dLdS * (dA1 * 2 * my - dA2 * 2 * my + dB1 * 2 * mx - dB2 * 2 * mx); gc[3 * nm + i] = dLdS * dB2; gc[6 * nm + i] = dLdS * 2 * dA2;
}
kernel void ssim_bwd(device const float* gc [[buffer(0)]], device const float* X [[buffer(1)]], device const float* Y [[buffer(2)]], device float* dX [[buffer(3)]],
                     constant float* g [[buffer(4)]], constant int& W [[buffer(5)]], constant int& H [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    int n = W * H; if ((int)i >= 3 * n) return;
    int Wo = W - 10, Ho = H - 10, nm = Wo * Ho, c = i / n, p = i % n, y = p / W, x = p % W; float sm = 0, sxx = 0, sxy = 0;
    for (int a = 0; a < 11; a++) { int yy = y - a; if (yy < 0 || yy >= Ho) continue;
        for (int b = 0; b < 11; b++) { int xx = x - b; if (xx < 0 || xx >= Wo) continue;
            float w = g[a] * g[b]; int q = c * nm + yy * Wo + xx; sm += w * gc[q]; sxx += w * gc[3 * nm + q]; sxy += w * gc[6 * nm + q]; } }
    dX[i] = sm + 2 * X[i] * sxx + Y[i] * sxy;
}
kernel void inv_fill(device int* inv [[buffer(0)]], constant int& n [[buffer(1)]], uint i [[thread_position_in_grid]]) { if ((int)i < n) inv[i] = -1; }
kernel void inv_set(device const int* sel [[buffer(0)]], device int* inv [[buffer(1)]], constant int& ns [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if ((int)i < ns) inv[sel[i]] = int(i); }
// Adam for all n rows; gradient only for visible ones (compact, row j = inv[r]), the rest 0
kernel void adam_s(device float* p [[buffer(0)]], device const float* gs [[buffer(1)]], device const int* inv [[buffer(2)]], device float* m [[buffer(3)]],
                   device float* v [[buffer(4)]], constant float& lr [[buffer(5)]], constant float& bc1 [[buffer(6)]], constant float& bc2s [[buffer(7)]],
                   constant int& n [[buffer(8)]], constant int& k [[buffer(9)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= n * k) return;
    int row = i / k, visRow = inv[row]; float gg = visRow >= 0 ? gs[visRow * k + i % k] : 0.0f;
    m[i] = 0.9f * m[i] + 0.1f * gg; v[i] = 0.999f * v[i] + 0.001f * gg * gg;
    p[i] -= lr / bc1 * m[i] / (sqrt(v[i]) / bc2s + 1e-15f);
}
// box sums (no padding in the denominator: count_include_pad = False) - horizontal / vertical, k = half window
kernel void box_h(device const float* in [[buffer(0)]], device float* o [[buffer(1)]], constant int& W [[buffer(2)]], constant int& H [[buffer(3)]],
                  constant int& k [[buffer(4)]], constant int& nc [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= W * H * nc) return; int c = i / (W * H), r = i % (W * H), y = r / W, x = r % W; float s = 0;
    int a = max(0, x - k), b = min(W - 1, x + k); for (int j = a; j <= b; j++) s += in[c * W * H + y * W + j];
    o[i] = s / float(b - a + 1);
}
kernel void box_v(device const float* in [[buffer(0)]], device float* o [[buffer(1)]], constant int& W [[buffer(2)]], constant int& H [[buffer(3)]],
                  constant int& k [[buffer(4)]], constant int& nc [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= W * H * nc) return; int c = i / (W * H), r = i % (W * H), y = r / W, x = r % W; float s = 0;
    int a = max(0, y - k), b = min(H - 1, y + k); for (int j = a; j <= b; j++) s += in[c * W * H + j * W + x];
    o[i] = s / float(b - a + 1);
}
// photo luminance and its square (for 7×7 smoothness) and pixels with interpolated depth (640×480 -> W×H nearest)
kernel void smooth_in(device const float* Y [[buffer(0)]], device const uchar* interp [[buffer(1)]], device float* o [[buffer(2)]],
                      device float* oi [[buffer(3)]], constant int& W [[buffer(4)]], constant int& H [[buffer(5)]], constant int& hasI [[buffer(6)]],
                      uint p [[thread_position_in_grid]]) {
    int n = W * H; if ((int)p >= n) return;
    float g = (Y[p] + Y[n + p] + Y[2 * n + p]) / 3.0f;
    o[p] = g; o[n + p] = g * g;
    int x = p % W, y = p / W; oi[p] = hasI ? float(interp[(y * 480 / H) * 640 + x * 640 / W]) : 0.0f;
}
struct LP { float tolr, rsm, xtol, xabs; float fx, fy, cx, cy; float R[9]; float t[3]; float campos[3]; int hasX; float l1w, nM, nCov, free; float ga, gb, xsm; };
// flatness: second differences of positions P = F/A along x and y at two scales sc[0..1] px: e = P(p-s) + P(p+s) - 2P(p), r = |e|/D (D depth of p);
// penalty w·(r - tol) for tol < r < cap (cap: depth edge), w = wsm·M; C = w·e/|e|/D (12 floats per pixel) for gathering the gradient in plane_g
kernel void plane_c(device const float* out [[buffer(0)]], device const float* outz [[buffer(1)]], device const float* T [[buffer(2)]],
                    device const float* Mf [[buffer(3)]], device const float* wsmap [[buffer(4)]], device const half* XC [[buffer(5)]],
                    device float* C [[buffer(6)]], device atomic_float* acc [[buffer(7)]], constant int& W [[buffer(8)]], constant int& H [[buffer(9)]],
                    constant int& tw [[buffer(10)]], constant int* sc [[buffer(11)]], constant float& tol [[buffer(12)]], constant float* edge [[buffer(13)]],
                    uint p [[thread_position_in_grid]]) {       // edge = [EDGE_REL, EDGE_ABS]
    if ((int)p >= W * H) return;
    int x = p % W, y = p / W; float w0 = wsmap[p] * Mf[p], loss = 0;
    for (int k = 0; k < 12; k++) C[12 * p + k] = 0;
    if (w0 <= 0.05f) return;
    int s0 = tidx(x, y, tw); float a0 = 1 - T[s0]; if (a0 <= 0.5f) return;
    float D = outz[8 * s0] / a0; if (D <= 0.05f) return;
    float P0[3]; for (int c = 0; c < 3; c++) P0[c] = out[6 * s0 + 3 + c] / a0;
    float cap = edge[0] * D + edge[1];
    for (int si = 0; si < 2; si++) { int s = sc[si];
        for (int d = 0; d < 2; d++) {                                      // d = 0: along x, d = 1: along y
            int sx = d == 0 ? s : 0, sy = d == 1 ? s : 0;
            int x1 = x - sx, y1 = y - sy, x2 = x + sx, y2 = y + sy;
            if (x1 < 0 || y1 < 0 || x2 >= W || y2 >= H) continue;
            int p1 = y1 * W + x1, p2 = y2 * W + x2; if (Mf[p1] <= 0 || Mf[p2] <= 0) continue;
            int s1 = tidx(x1, y1, tw), s2 = tidx(x2, y2, tw); float a1 = 1 - T[s1], a2 = 1 - T[s2];
            if (a1 <= 0.5f || a2 <= 0.5f) continue;
            // an edge between stencil points disables it: segment samples every s/8 - min of photo smoothness and the prior depth edge mask (XC = 0)
            float w = w0; bool noEdge = true;
            for (int k = 0; k <= 16 && noEdge; k++) {
                int xs = x1 + (x2 - x1) * k / 16, ys = y1 + (y2 - y1) * k / 16; w = min(w, wsmap[ys * W + xs]);
                if (float(XC[(ys * 240 / H) * 320 + xs * 320 / W]) <= 0) noEdge = false;   // XC: 320×240 prior confidence
            }
            if (!noEdge || w <= 0.05f) continue;
            float e[3], normSq = 0;
            for (int c = 0; c < 3; c++) { e[c] = out[6 * s1 + 3 + c] / a1 + out[6 * s2 + 3 + c] / a2 - 2 * P0[c]; normSq += e[c] * e[c]; }
            float nrm = sqrt(normSq), r = nrm / D;
            if (r <= tol || nrm >= cap || nrm <= 0) continue;
            loss += w * (r - tol);
            for (int c = 0; c < 3; c++) C[12 * p + (si * 2 + d) * 3 + c] = w * e[c] / nrm / D;
        }
    }
    if (loss > 0) atomic_fetch_add_explicit(&acc[11], loss, memory_order_relaxed);
}
// flatness gradient at pixel q: -2·C(q) + C(q - s) + C(q + s) (stencils where q is the center / a neighbor) -> gi (features 3..5), gT
kernel void plane_g(device const float* C [[buffer(0)]], device const float* out [[buffer(1)]], device const float* T [[buffer(2)]],
                    device float* gi [[buffer(3)]], device float* gT [[buffer(4)]], constant int& W [[buffer(5)]], constant int& H [[buffer(6)]],
                    constant int& tw [[buffer(7)]], constant int* sc [[buffer(8)]], constant float& wp [[buffer(9)]],
                    uint p [[thread_position_in_grid]]) {
    if ((int)p >= W * H) return;
    int x = p % W, y = p / W; float grad[3] = {0, 0, 0};
    for (int si = 0; si < 2; si++) { int s = sc[si];
        for (int d = 0; d < 2; d++) { int k = (si * 2 + d) * 3;            // offset of this stencil's 3 floats in C
            for (int c = 0; c < 3; c++) grad[c] -= 2 * C[12 * p + k + c];
            int sx = d == 0 ? s : 0, sy = d == 1 ? s : 0;
            int xa = x - sx, ya = y - sy, xb = x + sx, yb = y + sy;
            if (xa >= 0 && ya >= 0) { int q = ya * W + xa; for (int c = 0; c < 3; c++) grad[c] += C[12 * q + k + c]; }
            if (xb < W && yb < H) { int q = yb * W + xb; for (int c = 0; c < 3; c++) grad[c] += C[12 * q + k + c]; }
        }
    }
    if (grad[0] == 0 && grad[1] == 0 && grad[2] == 0) return;
    int s0 = tidx(x, y, tw); float a = max(1 - T[s0], 1e-4f), aw = (1 - T[s0] > 1e-4f) ? 1.0f : 0.0f, gradT = 0;
    for (int c = 0; c < 3; c++) { float gP = wp * grad[c]; gi[6 * s0 + 3 + c] += gP / a; gradT += gP * out[6 * s0 + 3 + c] / (a * a); }
    gT[s0] += gradT * aw;
}
// loss gradients at a pixel -> tile layout: gi (6 features), gz (8 channels, only 6, 7), gT
kernel void grads(device const float* out [[buffer(0)]], device const float* outz [[buffer(1)]], device const float* T [[buffer(2)]],
                  device const float* X [[buffer(3)]], device const float* Y [[buffer(4)]], device const float* Mf [[buffer(5)]],
                  device const float* dX [[buffer(6)]], device const float* wsmap [[buffer(7)]], device const float* FZ [[buffer(8)]],
                  device const half* XZ [[buffer(9)]], device const half* XC [[buffer(10)]], device float* gi [[buffer(11)]],
                  device float* gz [[buffer(12)]], device float* gT [[buffer(13)]], device atomic_float* acc [[buffer(14)]],
                  constant LP& L [[buffer(15)]], constant int& W [[buffer(16)]], constant int& H [[buffer(17)]], constant int& tw [[buffer(18)]],
                  constant float* gm [[buffer(19)]], uint p [[thread_position_in_grid]]) {
    if ((int)p >= W * H) return;
    int n = W * H, x = p % W, y = p / W, s = tidx(x, y, tw);
    float m = Mf[p], T0 = T[s], a = max(1 - T0, 1e-4f), aw = (1 - T0 > 1e-4f) ? 1.0f : 0.0f;
    float covm = (a > 0.5f ? 1.0f : 0.0f) * m;
    // photo: L1 + SSIM (via x = G·M·rgb·M + gt·(1-M), G vignette, M frame gain map); dL/drgb = G·M·dL/dx,
    // dL/da = Σ dL/dx·rgb·M·r², dL/db = Σ dL/dx·rgb·M·r⁴ -> acc[9], acc[10]
    float r2 = vigr2(x, y, W, H, L.cx, L.cy), V = vig(r2, L.ga, L.gb), dga = 0, dgb = 0;
    float3 Mg = gmapAt(x, y, W, H, gm);
    for (int c = 0; c < 3; c++) {
        float G = V * Mg[c], r0 = out[6 * s + c], r = G * r0, photo = Y[c * n + p], d = r - photo;
        float signD = d > 0 ? 1.0f : (d < 0 ? -1.0f : 0.0f);
        float dLdx = L.l1w * signD * m + dX[c * n + p] * m;               // L1 + SSIM gradient w.r.t. the corrected render
        gi[6 * s + c] = dLdx * G; dga += dLdx * r0 * Mg[c] * r2; dgb += dLdx * r0 * Mg[c] * r2 * r2;
    }
    if (m > 0) { atomic_fetch_add_explicit(&acc[9], dga, memory_order_relaxed); atomic_fetch_add_explicit(&acc[10], dgb, memory_order_relaxed); }
    // depth range
    float D = outz[8 * s] / a, zn = outz[8 * s + 6], zf = outz[8 * s + 7];
    bool hasRange = zf > 0 && zn > 0;
    float wsm = wsmap[p];                                                // photo smoothness / share of interpolated - computed on the CPU in the background
    float Dc = max(D, 0.05f), rel = hasRange ? (zf - zn) / Dc : 0.0f;    // depth range relative to the depth
    float wr = covm * (hasRange ? 1.0f : 0.0f) * wsm;
    float gradRange = (rel - L.tolr >= 0 && hasRange) ? wr / Dc / max(L.nCov, 1.0f) : 0.0f;
    atomic_fetch_add_explicit(&acc[4], max(rel - L.tolr, 0.0f) * wr, memory_order_relaxed);
    for (int c = 0; c < 8; c++) gz[8 * s + c] = 0;
    gz[8 * s + 6] = -gradRange; gz[8 * s + 7] = gradRange;
    // free space: the pixel's nearest gaussian no closer than FREE × da3c depth (also where the depth is uncertain and the XYZ anchor
    // does not act); one-sided penalty with a wide margin - DA3 errors do not trigger it
    {
        float zPrior = FZ[(y * 240 / H) * 320 + x * 320 / W];           // FZ: 320×240 da3c depth
        if (zPrior > 0 && zn > 0 && m > 0 && zn < L.free * zPrior) {
            float gradFree = m / zPrior / max(L.nM, 1.0f);
            atomic_fetch_add_explicit(&acc[8], (L.free * zPrior - zn) / zPrior * m, memory_order_relaxed);
            gz[8 * s + 6] -= gradFree;
        }
    }
    // XYZ anchor: P = F / A, target = camera + Rᵀ (ray · z)
    float gradT = 0; for (int c = 0; c < 3; c++) gi[6 * s + 3 + c] = 0;
    if (L.hasX) {
        // XZ, XC: 320×240 prior depth and its confidence; cf: this pixel's anchor weight
        int q = (y * 240 / H) * 320 + x * 320 / W; float zt = float(XZ[q]), cf = float(XC[q]) * m * (zt > 0 ? 1.0f : 0.0f) * (a > 0.5f ? 1.0f : 0.0f);
        if (cf > 0) {
            float rx = ((float)x + 0.5f - L.cx) / L.fx * zt, ry = ((float)y + 0.5f - L.cy) / L.fy * zt, rz = zt;
            float Pt[3], P[3], dd[3], e2 = 0;
            for (int c = 0; c < 3; c++) {
                Pt[c] = L.campos[c] + rx * L.R[c] + ry * L.R[3 + c] + rz * L.R[6 + c]; P[c] = out[6 * s + 3 + c] / a;
                dd[c] = P[c] - Pt[c]; e2 += dd[c] * dd[c];
            }
            float nrm = sqrt(e2), e = nrm - (L.xtol * (1 + L.xsm * wsm) * zt + L.xabs);   // looser on smooth areas (the DA3 prior undulates)
            atomic_fetch_add_explicit(&acc[5], max(e, 0.0f) * cf, memory_order_relaxed);
            atomic_fetch_add_explicit(&acc[6], cf, memory_order_relaxed);
            if (e >= 0 && nrm > 0) {
                for (int c = 0; c < 3; c++) { float gP = cf * dd[c] / nrm; gi[6 * s + 3 + c] = gP / a; gradT += gP * out[6 * s + 3 + c] / (a * a); }
            }
        }
    }
    gT[s] = gradT * aw;                                                    // dL/dT = -dL/dA, dL/dA = -Σ gP·F/A²
}
kernel void ssim_dx(device const float* d [[buffer(0)]], device const float* X [[buffer(1)]], device const float* Y [[buffer(2)]],
                    device float* o [[buffer(3)]], constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= 3 * n) return; o[i] = d[i] + 2 * X[i] * d[3 * n + i] + Y[i] * d[6 * n + i];
}
kernel void tend(device const int* ncon [[buffer(0)]], device int* te [[buffer(1)]], constant int& nt [[buffer(2)]], uint t [[thread_position_in_grid]]) {
    if ((int)t >= nt) return; int m = 0; for (int l = 0; l < 256; l++) m = max(m, ncon[t * 256 + l]); te[t] = m;
}
// XYZ gradient scale (1 / Σcf known only after the pass) for channels 3..5 and T
kernel void xyz_norm(device float* gi [[buffer(0)]], device float* gT [[buffer(1)]], device const float* acc [[buffer(2)]], constant int& nt [[buffer(3)]],
                     uint s [[thread_position_in_grid]]) {
    if ((int)s >= nt) return; float k = 1.0f / max(acc[6], 1.0f);
    for (int c = 3; c < 6; c++) gi[6 * s + c] *= k; gT[s] *= k;
}
kernel void dext(device const float* lrx [[buffer(0)]], device float* g [[buffer(1)]], device atomic_float* acc [[buffer(2)]], constant int& n [[buffer(3)]],
                 constant float& lr0 [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return; float r = max(lrx[i] - lr0, 0.0f); g[i] = 2 * r / float(n);
    atomic_fetch_add_explicit(&acc[7], r * r, memory_order_relaxed);
}
// after the backward rasterization: opacity (sigmoid), position from features, color to the projection; densification statistics
kernel void post(device const int* sel [[buffer(0)]], device const float* dop [[buffer(1)]], device const float* op [[buffer(2)]],
                 device const float* dft [[buffer(3)]], device float* gcol [[buffer(4)]], device float* dopac [[buffer(5)]],
                 constant int& n [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return;
    dopac[i] = dop[i] * op[i] * (1 - op[i]);                              // compact gradients: row i = i-th visible
    for (int k = 0; k < 3; k++) gcol[3 * i + k] = dft[6 * i + k];
}
kernel void post2(device const int* sel [[buffer(0)]], device const float* dft [[buffer(1)]], device float* dmeans [[buffer(2)]],
                  device const float* dm2 [[buffer(3)]], device float* gacc [[buffer(4)]], device float* gcnt [[buffer(5)]],
                  constant int& n [[buffer(6)]], constant float& hw [[buffer(7)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return; int src = sel[i];
    for (int k = 0; k < 3; k++) dmeans[3 * i + k] += dft[6 * i + 3 + k];
    gacc[src] += sqrt(dm2[2 * i] * dm2[2 * i] + dm2[2 * i + 1] * dm2[2 * i + 1]) * hw; gcnt[src] += 1;   // screen-space gradient norm (pixels -> NDC)
}
// Adam (m, v, bias correction, eps 1e-15)
kernel void adam(device float* p [[buffer(0)]], device const float* g [[buffer(1)]], device float* m [[buffer(2)]], device float* v [[buffer(3)]],
                 constant float& lr [[buffer(4)]], constant float& bc1 [[buffer(5)]], constant float& bc2s [[buffer(6)]], constant int& n [[buffer(7)]],
                 uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return;
    float gg = g[i]; m[i] = 0.9f * m[i] + 0.1f * gg; v[i] = 0.999f * v[i] + 0.001f * gg * gg;
    p[i] -= lr / bc1 * m[i] / (sqrt(v[i]) / bc2s + 1e-15f);
}
// clamp log-thickness (3rd log-scale) to [lo, larger of the two other log-scales]
kernel void thick3(device float* ls3 [[buffer(0)]], constant int& n [[buffer(1)]], constant float& lo [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if ((int)i >= n) return; ls3[3 * i + 2] = min(max(ls3[3 * i + 2], lo), max(ls3[3 * i], ls3[3 * i + 1]));
}
