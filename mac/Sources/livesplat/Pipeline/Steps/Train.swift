// Train step: splat training (recipe rsP3) on the GPU. Starts from the seed splat <D>/splat/init.ply (init step; deleted before the result is saved), STEPS steps at 1280×960,
// one frame per step (SplitMix64 permutations). Loss: photo 0.8·L1 + 0.2·(1 - SSIM) outside the mask, XYZ anchor to the depth
// prior, pixel depth range, free space (FREE), needles - with gradients computed by hand in the kernels. Backward pass:
// raster bwd4 -> opacity (sigmoid), features (color to the projection, position directly to the means), projection pbwd. Adam (eps 1e-15), position lr
// decaying exponentially, quaternion normalization, thickness in [1e-4, longest axis]. Densification on the GPU (DensifyGPU.swift):
// clone small / split large ones with mean gradient > GRAD_THR, prune transparent and oversized ones; SplitMix64 noise.
// Saves <D>/splat/<place name>.ply (steps from the frame count) or splat_<step>.ply (steps given). Lens vignetting G(r) = 1 + a r² + b r⁴ (2 parameters shared by the recording, Adam on the
// CPU) and the per-frame GX×GY gain map (gradient-free fit) multiply the render before the loss - the model keeps colors without vignetting
// and without per-frame exposure; a, b in <out>/train.json, maps in gainmap.f32. Flatness (PLANE_*) evens out smooth surfaces where the DA3 prior undulates.
import Foundation
import ImageIO
import Metal

final class Trainer {
    static var W = 1280, H = 960                                                // training size: 1280×960, smaller for smaller frames (no upscaling)
    static let SH_DEG = 3
    static let LR_MEAN: Float = 5e-5, LR_SCALE: Float = 1e-2, LR_ROT: Float = 1e-3, LR_OPAC: Float = 0.1, LR_DC: Float = 2.5e-3, LR_FINAL: Float = 0.01
    static let XYZC_TOL: Float = 0.01, XYZC_ABS: Float = 0.005, XYZ_RES = 320
    static let RANGE_TOL: Float = 0.015, RANGE_SMOOTH: Float = 0.02, RANGE_WIN = 31, DEXT_RATIO: Float = 1.2
    /// Free space: the pixel's nearest gaussian no closer than FREE × da3c depth - floaters where the XYZ anchor has weight 0
    /// (e.g. background through a door: a blob close in front of the camera against a floor several meters further away).
    static let FREE: Float = 0.5
    /// Step count (when not given): 12 passes over each training frame, 4000..20000 (66 frames -> 4000, 727 -> 8724, 1700 -> 20000).
    static let PASSES = 12, MIN_STEPS = 4000, MAX_STEPS = 20000
    static func steps(frames n: Int) -> Int { min(MAX_STEPS, max(MIN_STEPS, PASSES * n)) }
    static let DENSIFY_FROM = 500, DENSIFY_EVERY = 200, DENSIFY_MAX_FRAC = 0.03
    static let DENSIFY_UNTIL_FRAC = 0.6                                         // densify until 60 % of steps, the rest: refinement
    static let GRAD_THR: Float = 2e-4, PRUNE_OPAC: Float = 0.005, MAX_SIZE: Float = 0.1, MAX_GAUSS = 6_000_000
    static let LOG_THIN: Float = log(1e-4)
    /// Flatness: second differences of positions P = F/A along x and y at scales PLANE_S px (at 1280), penalty PLANE_W·wsm·max(|e|/D - TOL, 0),
    /// skipped where |e|/D >= CAP (depth edges). The XYZ anchor on smooth areas (wsm ~ 1: no texture / depth only from DA3) has
    /// tolerance XYZC_TOL·(1 + XYZC_SMOOTH·wsm) - the DA3 prior undulates there (on walls by up to a few cm), and flatness is meant to even it out.
    /// A flatness stencil counts only where there is no edge between its points (an occlusion, e.g. a towel roll on a table, is not a
    /// fold): the photo is smooth along the whole segment (min wsm of samples every s/8), no sample of the segment lies on a prior depth edge
    /// (the same edge mask as in the XYZ anchor: jump > EDGE_REL·z + EDGE_ABS in 3×3 with a 2 px band -> confidence XC = 0), and the second difference
    /// of the render does not exceed the same measure EDGE_REL·D + EDGE_ABS. One definition of discontinuity for the anchor and flatness.
    static let PLANE_W: Float = 1.0, PLANE_TOL: Float = 0.003, PLANE_S = [16, 48], XYZC_SMOOTH: Float = 4
    static let EDGE_REL: Float = 0.03, EDGE_ABS: Float = 0.02                   // depth edge: jump > 3 %·z + 0.02 units (XYZ anchor and flatness)
    /// Known limitation: a dark semi-transparent layer a few cm in front of a surface whose brightness in the photos changes while walking past
    /// (the filmer's shadow / sheen). A penalty on Σ of gaussian weights in front of the pixel depth cut does not fix it: with the cut from the dominant
    /// gaussian it is almost inactive on a surface made of small disks; with the cut from the opacity median it erodes the surface itself.
    /// A per-gaussian “center in front of the prior at the center pixel” penalty (per view or averaged over views) does not tell layers in front of
    /// a wall from the wall: the prior with confidence XC > 0 covers only about a third of the frame (walls and ceiling have almost no prior, because
    /// da3c disagrees there between frames), and most gaussians a few cm in front of the wall plane that the prior sees lie “on” it. It needs better prior coverage.
    /// Per-frame GX×GY gain map: log multiplier at the nodes, gradient-free
    /// fit from step GM_START (new = (1-BLEND)·old + BLEND·SHRINK·measurement, |log| <= GM_MAX); absorbs auto exposure and
    /// the iPhone's local tone mapping (the same surface is darker seen from afar than up close), which otherwise shows up as dark gaussians.
    /// One map per RGB channel (GC = 3 maps per frame) - auto white balance shifts B/R between frames by up to ~±9 %, which a luminance
    /// map does not remove; it shows up as color blotches on uniform walls from off-trajectory views.
    /// A finer map (e.g. 12×9 from step 0) lowers the training loss but absorbs frame appearance: the model without the map deviates from
    /// the photos more and the blotches on walls stay - hence a coarse 4×3 map from step GM_START.
    static let GX = 4, GY = 3, GC = 3, GM_START = 2000, GM_BLEND: Float = 0.5, GM_SHRINK: Float = 0.8, GM_MAX: Float = 0.25

    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    constant int TW_ = 80;
    constant int GX_ = \(Trainer.GX), GY_ = \(Trainer.GY), GN_ = \(Trainer.GX * Trainer.GY);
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
    """

    struct LP {                                                                 // like struct LP in the kernels (field order = memory layout)
        var tolr, rsm, xtol, xabs, fx, fy, cx, cy: Float
        var R: (Float, Float, Float, Float, Float, Float, Float, Float, Float); var t: (Float, Float, Float); var campos: (Float, Float, Float)
        var hasX: Int32; var l1w, nM, nCov, free, ga, gb, xsm: Float
    }
    static let LR_VIG: Float = 1e-3
    var vig: [Float] = [0, 0], vigM: [Float] = [0, 0], vigV: [Float] = [0, 0]   // vignetting: a, b and Adam state (CPU, 2 parameters)
    var gmap = [Float]()                                                        // frame gain maps: frame × GY·GX (log multiplier)

    let gpu = GPU.shared
    var model: Gaussians
    let S: String, cams: [[Double]], names: [String], train: [Int], K: [Float]
    var mBufs: [String: MTLBuffer] = [:], vBufs: [String: MTLBuffer] = [:]
    var gacc: MTLBuffer, gcnt: MTLBuffer
    var photoStream: PhotoStream? = nil
    var cap = 0                                                                 // capacity of the model and Adam buffers (rows)
    let gwin: MTLBuffer
    var pool: [String: MTLBuffer] = [:]
    var hotVals = [Float]()                                                     // GPU densification scratch (capacity grows once)

    func buf(_ name: String, _ bytes: Int, zero: Bool = false) -> MTLBuffer {   // reusable scratch buffers (grow when needed)
        if let b = pool[name], b.length >= bytes { if zero { memset(b.contents(), 0, bytes) }; return b }
        let b = gpu.zeros(max(bytes, 4)); pool[name] = b; return b
    }

    let seedPath: String
    init(D: String) throws {
        S = "\(D)/session"
        let idx = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: "\(S)/index.json")))
        cams = idx.images.map { $0.c2w }; names = idx.images.map { String($0.name.dropLast(4)) }
        train = (try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(S)/split.json"))) as! [String: Any])["train"] as! [Int]
        if let v = try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))) as? [String: Any], let w = v["width"] as? Int {
            Trainer.W = min(1280, w); Trainer.H = Trainer.W * 3 / 4
        }
        K = idx.K.map { Float($0 * Double(Trainer.W) / Double(idx.tex[0])) }
        seedPath = "\(D)/splat/init.ply"; model = try Gaussians(ply: seedPath)   // seed splat from the init step
        try gpu.load(Trainer.src); try gpu.load(Trainer.densSrc); try Render.kernels()
        // backward projection with compact gradients (row i = i-th visible instead of g): a patch of the pbwd kernel from Kernels/project.metal
        var ps = try Paths.kernel("project")
        for (o, n) in [("kernel void pbwd(", "kernel void pbwd_c("), ("dquats[4 * g + k]", "dquats[4 * i + k]"), ("ddc[3 * g + ch]", "ddc[3 * i + ch]"),
                       ("drest[(g * KR + k) * 3 + ch]", "drest[(i * KR + k) * 3 + ch]"), ("dmeans[3 * g + k] = gp[k]; dls[3 * g + k] = gl[k];", "dmeans[3 * i + k] = gp[k]; dls[3 * i + k] = gl[k];")] {
            guard ps.contains(o) else { throw Fail("pbwd patch: missing \(o)") }
            ps = ps.replacingOccurrences(of: o, with: n)
        }
        try gpu.load(ps)
        let g = (0..<11).map { exp(-pow(Double($0) - 5, 2) / (2 * 1.5 * 1.5)) }, gs = g.reduce(0, +)
        gwin = gpu.buf(g.map { Float($0 / gs) })
        gacc = gpu.zeros(4); gcnt = gpu.zeros(4)                                // the real ones (sized to capacity) in run()
    }

    func ensureAdam() {
        for (nm, b) in params() where mBufs[nm] == nil || mBufs[nm]!.length < b.length { mBufs[nm] = gpu.zeros(b.length); vBufs[nm] = gpu.zeros(b.length) }
    }

    func dims() -> [(String, Int)] { [("means", 3), ("ls3", 3), ("quats", 4), ("opac", 1), ("dc", 3), ("rest", model.restK * 3)] }

    func params() -> [(String, MTLBuffer)] { [("means", model.means), ("ls3", model.ls3), ("quats", model.quats), ("opac", model.opac), ("dc", model.dc), ("rest", model.rest)] }

    /// Learning rate of a parameter group; positions decay exponentially from LR_MEAN·ext to LR_MEAN·ext·LR_FINAL.
    @inline(__always) func learningRate(_ name: String, _ it: Int, _ steps: Int, _ ext: Float) -> Float {
        switch name {
        case "means": return Trainer.LR_MEAN * ext * pow(Trainer.LR_FINAL, Float(it) / Float(steps))
        case "ls3": return Trainer.LR_SCALE
        case "quats": return Trainer.LR_ROT
        case "opac": return Trainer.LR_OPAC
        case "dc": return Trainer.LR_DC
        default: return Trainer.LR_DC / 20                                      // "rest": higher SH bands
        }
    }

    /// One step on frame `frame` (iteration `it`): render, losses, gradients, Adam. Returns (L1, SSIM, flatness) for the log.
    func step(_ frame: Int, _ it: Int, _ steps: Int, _ ext: Float) throws -> (Float, Float, Float) {
        let W = Trainer.W, H = Trainer.H, n = model.n, c2w = cams[frame]
        // world -> camera: R = rotation of c2w transposed, t = -R·(camera center)
        let R: [Float] = [c2w[0], c2w[4], c2w[8], c2w[1], c2w[5], c2w[9], c2w[2], c2w[6], c2w[10]].map { Float($0) }
        let t: [Float] = (0..<3).map { i in Float(-(c2w[i] * c2w[3] + c2w[4 + i] * c2w[7] + c2w[8 + i] * c2w[11])) }
        let campos = (0..<3).map { j in -(R[j] * t[0] + R[3 + j] * t[1] + R[6 + j] * t[2]) }
        let cp: [Float] = R + t + K + [Float(W), Float(H)] + campos                // camera constants (setBytes, no buffer)
        // culling and selecting visible ones (scan on the GPU)
        let vis = buf("vis", n), visu = buf("visu", 4 * n), off = buf("off", 4 * n), tot = buf("tot", 4)
        gpu.batch { cb in
            gpu.run("cull", n, [model.means, model.ls3, cp, vis, Int32(n)], cmd: cb)
            gpu.run("vis_u32", n, [vis, visu, Int32(n)], cmd: cb)
            gpu.run1("scan_excl", [visu, off, Int32(n), tot], cmd: cb)
        }
        let ns = Int(tot.ptr(UInt32.self)[0]); let sel = buf("sel", 4 * ns)
        let NPL = 11, ip: [Int32] = [Int32(ns), Int32(model.deg), Int32(model.restK), Int32(NPL)]
        let m2 = buf("m2", ns * 8), con = buf("con", ns * 12), rad = buf("rad", ns * 4), z = buf("z", ns * 4), vis2 = buf("vis2", ns), pl = buf("pl", ns * NPL * 4)
        let col = buf("col", ns * 12), nc = buf("nc", ns * 12), kd = buf("kd", ns * 4), lrx = buf("lrx", ns * 4), op = buf("op", ns * 4), ft = buf("ft", ns * 24)
        gpu.batch { cb in
            gpu.run("compact", n, [vis, off, sel, Int32(n)], cmd: cb)
            gpu.run("pfwd", ns, [model.means, model.ls3, model.quats, model.dc, model.rest, sel, cp, ip, m2, con, rad, z, vis2, pl, col, nc, kd, lrx], cmd: cb)
            gpu.run("gather_xyz", ns, [model.opac, sel, col, model.means, op, ft, Int32(ns)], cmd: cb)
        }
        let (gidx, starts, counts, _) = try TileSort.bin(m2, rad, vis2, kd, n: ns, W: W, H: H)
        let tw = (W + 15) / 16, th = (H + 15) / 16, nt = tw * th, F = 6
        let out = buf("out", nt * 256 * F * 4), outz = buf("outz", nt * 256 * 32), T = buf("T", nt * 256 * 4), ncon = buf("ncon", nt * 256 * 4)
        let imax = buf("imax", nt * 256 * 12), zc = buf("zc", nt * 256 * 4, zero: true), cam: [Float] = K + [0.1, 1.5]
        // photo, mask, frame maps
        let fr = photoStream!.take(it - 1); defer { photoStream!.release() }       // frame prepared in the background (Metal buffers, no copy)
        let gt8 = fr.photo, mb = fr.mask, wsmB = fr.rangeWeights, hasX = fr.hasX, XZ = fr.targetDepth, XC = fr.targetConfidence
        let npx = W * H, Wo = W - 10, Ho = H - 10, nm = Wo * Ho                 // nm: pixels of the SSIM map (11×11 window, no padding)
        // acc (GPU sums): 0 ΣM, 1 Σ covered·M, 2 L1, 3 SSIM, 4 depth range, 5 XYZ anchor, 6 Σ anchor weight, 7 needles, 8 free space,
        // 9-10 dL/d(vignette a, b), 11 flatness, 16.. gain map fit (per cell and channel: Σ log ratio, then per cell: pixel count)
        let X = buf("X", 12 * npx), Y = buf("Y", 12 * npx), Mf = buf("Mf", 4 * npx), acc = buf("acc", 4 * (16 + 4 * Trainer.GX * Trainer.GY), zero: true)
        let gcf = buf("gcf", 36 * nm)
        let dX = buf("dX", 12 * npx)
        let gi = buf("gi", nt * 256 * F * 4), gz = buf("gz", nt * 256 * 32), gT = buf("gT", nt * 256 * 4)
        let vg: [Float] = [vig[0], vig[1], K[2], K[3]], NG = Trainer.GX * Trainer.GY, fitMap = it >= Trainer.GM_START
        gpu.batch { cb in
            gpu.run("fwd4", nt * 256, [m2, con, op, ft, pl, gidx, starts, counts, out, outz, T, ncon, Int32(tw), Int32(F), Float(1e-4), cam, zc, imax], cmd: cb)
            if fitMap { gpu.run("gfit", npx, [out, gt8, mb, acc, Int32(W), Int32(H), Int32(tw), vg], cmd: cb) }
        }
        let NC = NG * Trainer.GC                                                // gain map floats per frame
        if fitMap {                                                             // per-channel frame gain map: measurement in cells -> blend with the old one
            let sums = acc.floats(16 + 4 * NG), cellPx = Float(npx) / Float(NG)
            for cell in 0..<NG { for ch in 0..<Trainer.GC {
                let cnt = sums[16 + 3 * NG + cell]
                let fit: Float = cnt > 0.05 * cellPx ? sums[16 + 3 * cell + ch] / cnt : 0, i = frame * NC + 3 * cell + ch
                let blended = (1 - Trainer.GM_BLEND) * gmap[i] + Trainer.GM_BLEND * Trainer.GM_SHRINK * fit
                gmap[i] = min(max(blended, -Trainer.GM_MAX), Trainer.GM_MAX)
            } }
            // gauge: mean of maps over frames = 0 at every node and channel - the maps carry only differences between frames, and the mean
            // brightness and color of the recording is held by the model (without this the model drifts brighter than the photos, and the maps mask it)
            let nf = gmap.count / NC; var mean = [Float](repeating: 0, count: NC)
            for f in 0..<nf { for j in 0..<NC { mean[j] += gmap[f * NC + j] } }
            for j in 0..<NC { mean[j] /= Float(max(nf, 1)) }
            for f in 0..<nf { for j in 0..<NC { gmap[f * NC + j] -= mean[j] } }
        }
        let gm = Array(gmap[(frame * NC)..<(frame * NC + NC)])
        gpu.batch { cb in
            gpu.run("prep", npx, [out, T, gt8, mb, X, Y, Mf, acc, Int32(W), Int32(H), Int32(tw), vg, gm], cmd: cb)
        }
        let maskSums = acc.floats(3); let nM = maskSums[0], nCov = maskSums[1]
        let dLdS = Float(-0.2 / Double(3 * nm)); _ = Ho
        var lp = LP(tolr: Trainer.RANGE_TOL, rsm: Trainer.RANGE_SMOOTH, xtol: Trainer.XYZC_TOL, xabs: Trainer.XYZC_ABS, fx: K[0], fy: K[1], cx: K[2], cy: K[3],
                    R: (R[0], R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8]), t: (t[0], t[1], t[2]), campos: (campos[0], campos[1], campos[2]), hasX: hasX ? 1 : 0,
                    l1w: 0.8 / (max(nM, 1) * 3), nM: nM, nCov: nCov, free: Trainer.FREE, ga: vig[0], gb: vig[1], xsm: Trainer.XYZC_SMOOTH)
        let lpb = Data(bytes: &lp, count: MemoryLayout<LP>.stride)
        let glrx = buf("glrx", ns * 4), pC = buf("pC", 48 * npx)
        let psc: [Int32] = Trainer.PLANE_S.map { Int32(max(2, $0 * W / 1280)) }, pw = Trainer.PLANE_W / max(nM, 1)
        gpu.batch { cb in
            gpu.run("ssim_fwd", 3 * nm, [X, Y, gcf, acc, gwin, Int32(W), Int32(H), dLdS], cmd: cb)
            gpu.run("ssim_bwd", 3 * npx, [gcf, X, Y, dX, gwin, Int32(W), Int32(H)], cmd: cb)
            gpu.run("grads", npx, [out, outz, T, X, Y, Mf, dX, wsmB, fr.freeSpaceDepth, XZ, XC, gi, gz, gT, acc, lpb, Int32(W), Int32(H), Int32(tw), gm], cmd: cb)
            gpu.run("xyz_norm", nt * 256, [gi, gT, acc, Int32(nt * 256)], cmd: cb)
            gpu.run("plane_c", npx, [out, outz, T, Mf, wsmB, XC, pC, acc, Int32(W), Int32(H), Int32(tw), psc, Trainer.PLANE_TOL, [Trainer.EDGE_REL, Trainer.EDGE_ABS]], cmd: cb)
            gpu.run("plane_g", npx, [pC, out, T, gi, gT, Int32(W), Int32(H), Int32(tw), psc, pw], cmd: cb)
            gpu.run("dext", ns, [lrx, glrx, acc, Int32(ns), Float(log(Trainer.DEXT_RATIO))], cmd: cb)
        }
        // backward
        let dm = buf("dm", ns * 8, zero: true), dcn = buf("dcn", ns * 12, zero: true), dop = buf("dop", ns * 4, zero: true), dft = buf("dft", ns * 24, zero: true)
        let dpl = buf("dpl", ns * NPL * 4, zero: true), dmabs = buf("dmabs", ns * 8, zero: true), tend = buf("tend", nt * 4)
        let gcol = buf("gcol", ns * 12), zero3 = buf("zero3", ns * 12, zero: true), zero1 = buf("zero1", ns * 4, zero: true)
        var grads = [String: MTLBuffer]()
        for (name, width) in dims() { grads[name] = buf("g_" + name, 4 * width * ns) }   // compact gradients: visible only (pbwd_c / post write every row)
        let inv = buf("inv", 4 * n)                                             // model row -> visible row (-1: not visible)
        gpu.batch { cb in
            gpu.run("tend", nt, [ncon, tend, Int32(nt)], cmd: cb)
            gpu.runGroups("bwd4", nt, 256, [m2, con, op, ft, pl, gidx, starts, tend, gi, gz, gT, T, ncon, dm, dcn, dop, dft, dpl, Int32(tw), Int32(F), cam, zc, imax, dmabs], cmd: cb)
            gpu.run("post", ns, [sel, dop, op, dft, gcol, grads["opac"]!, Int32(ns)], cmd: cb)
            gpu.run("inv_fill", n, [inv, Int32(n)], cmd: cb); gpu.run("inv_set", ns, [sel, inv, Int32(ns)], cmd: cb)
            gpu.run("pbwd_c", ns, [model.means, model.ls3, model.quats, model.dc, model.rest, sel, cp, ip, dm, dcn, zero1, dpl, gcol, zero3,
                                 grads["means"]!, grads["ls3"]!, grads["quats"]!, grads["dc"]!, grads["rest"]!, glrx], cmd: cb)
            gpu.run("post2", ns, [sel, dft, grads["means"]!, dm, gacc, gcnt, Int32(ns), Float(W) / 2], cmd: cb)
            // Adam
            let tt = Float(it), bc1 = 1 - pow(Float(0.9), tt), bc2s = sqrt(1 - pow(Float(0.999), tt))
            for (name, b) in params() {
                let width = dims().first { $0.0 == name }!.1
                let lr = learningRate(name, it, steps, ext)
                if width > 0 { gpu.run("adam_s", n * width, [b, grads[name]!, inv, mBufs[name]!, vBufs[name]!, lr, bc1, bc2s, Int32(n), Int32(width)], cmd: cb) }
            }
            gpu.run("qnorm", n, [model.quats, Int32(n)], cmd: cb)
            gpu.run("thick3", n, [model.ls3, Int32(n), Trainer.LOG_THIN], cmd: cb)
        }
        if let dp = ProcessInfo.processInfo.environment["LSP_DUMP_GRADS"], it == 1 {    // diagnostics: first-step gradients
            let sp = sel.ptr(Int32.self)
            for (name, width) in dims() {                                        // compact -> full (n rows)
                var full = [Float](repeating: 0, count: width * n); let gp = grads[name]!.ptr(Float.self)
                for i in 0..<ns { for c in 0..<width { full[Int(sp[i]) * width + c] = gp[i * width + c] } }
                try full.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(dp)_\(name).f32")) }
            }
            try Data(bytes: dm.contents(), count: ns * 8).write(to: URL(fileURLWithPath: "\(dp)_m2.f32"))
            try Data(bytes: gi.contents(), count: nt * 256 * F * 4).write(to: URL(fileURLWithPath: "\(dp)_gi.f32"))
            try Data(bytes: gz.contents(), count: nt * 256 * 32).write(to: URL(fileURLWithPath: "\(dp)_gz.f32"))
            try Data(bytes: gT.contents(), count: nt * 256 * 4).write(to: URL(fileURLWithPath: "\(dp)_gT.f32"))
            try Data(bytes: sel.contents(), count: ns * 4).write(to: URL(fileURLWithPath: "\(dp)_sel.i32"))
            print("step 1 gradients (frame \(frame)) -> \(dp)_*"); exit(0)
        }
        let sums = acc.floats(12)
        do {                                                                    // Adam for vignetting (a, b) on the CPU
            let tt = Float(it), bc1 = 1 - pow(Float(0.9), tt), bc2s = sqrt(1 - pow(Float(0.999), tt))
            for j in 0..<2 {
                let g = sums[9 + j]; vigM[j] = 0.9 * vigM[j] + 0.1 * g; vigV[j] = 0.999 * vigV[j] + 0.001 * g * g
                vig[j] -= Trainer.LR_VIG / bc1 * vigM[j] / (sqrt(vigV[j]) / bc2s + 1e-15)
            }
        }
        return (sums[2] / max(nM, 1) / 3, sums[3] / Float(3 * nm), sums[11] * pw)
    }

    /// Process memory statistics (resident_size = memory in use).
    static func taskInfo() -> mach_task_basic_info {
        var ti = mach_task_basic_info(); var cnt = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
        _ = withUnsafeMutablePointer(to: &ti) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(cnt)) { task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &cnt) } }
        return ti
    }

    /// Training; result <out>/<name>.ply (name nil: splat_<steps>).
    func run(steps: Int, out: String, name: String? = nil, comments: [String] = []) throws {
        let t0 = Date()
        if model.deg < Trainer.SH_DEG {                                         // SH degree 3 (new coefficients 0)
            let newK = (Trainer.SH_DEG + 1) * (Trainer.SH_DEG + 1) - 1, oldK = model.restK, newRest = gpu.zeros(4 * model.n * newK * 3)
            if oldK > 0 {                                                       // copy the existing coefficients to the start of each wider row
                let src = model.rest.ptr(Float.self), dst = newRest.ptr(Float.self)
                for i in 0..<model.n { for k in 0..<(oldK * 3) { dst[i * newK * 3 + k] = src[i * oldK * 3 + k] } }
            }
            model.rest = newRest; model.restK = newK; model.deg = Trainer.SH_DEG
        }
        // capacity: start × 1.25 (up to MAX_GAUSS, but not less than start - the seed splat is sometimes larger than MAX_GAUSS, then no densification),
        // grows ×1.5 when needed (rarely)
        cap = max(model.n, min(Trainer.MAX_GAUSS, Int(Double(model.n) * 1.25)))
        model.reserve(cap); gacc = gpu.zeros(4 * cap); gcnt = gpu.zeros(4 * cap)
        // scene extent: 2 × median distance of the gaussians from their centroid
        let mh = model.meansHost(), n0 = model.n
        var centroid = [0.0, 0.0, 0.0]; for i in 0..<n0 { for c in 0..<3 { centroid[c] += Double(mh[3 * i + c]) } }; centroid = centroid.map { $0 / Double(n0) }
        var dist = [Double](repeating: 0, count: n0)
        for i in 0..<n0 { var s2 = 0.0; for c in 0..<3 { let d = Double(mh[3 * i + c]) - centroid[c]; s2 += d * d }; dist[i] = s2.squareRoot() }
        let ext = Float(median(dist) * 2)
        print("start: \(model.n) gaussians (seed splat)")
        ensureAdam()
        var densT = 0.0, densN = 0
        var rng = SplitMix(0), srng = SplitMix(1), order = [Int](), schedule = [Int]()     // frame order up front (the photo stream reads it in the background)
        for _ in 0..<steps {                                                    // consecutive random permutations of the training frames
            if order.isEmpty { order = rng.permutation(train) }
            schedule.append(order.removeLast())
        }
        photoStream = PhotoStream(S: S, names: names, schedule: schedule, W: Trainer.W, H: Trainer.H, rsm: Trainer.RANGE_SMOOTH,
                                  win: max(3, Int(Double(Trainer.RANGE_WIN) * Double(Trainer.W) / 640) | 1))
        print("training frames \(train.count); frame data prepared in the background")
        gmap = [Float](repeating: 0, count: cams.count * Trainer.GX * Trainer.GY * Trainer.GC)
        var tp = Date(); var l1s: Float = 0, sss: Float = 0, pls: Float = 0
        for it in 1...steps {
            let frame = schedule[it - 1]
            let (l1, ss, pl) = try autoreleasepool { try step(frame, it, steps, ext) }; l1s += l1; sss += ss; pls += pl
            if Trainer.DENSIFY_FROM <= it && Double(it) <= Trainer.DENSIFY_UNTIL_FRAC * Double(steps) && it % Trainer.DENSIFY_EVERY == 0 {
                let td = Date()
                let (pruned, clones, splits) = autoreleasepool { densifyGPU(ext, &srng) }   // old buffers freed immediately (otherwise a GB leak every 200 steps)
                densT += Date().timeIntervalSince(td); densN += 1
                if it % (Trainer.DENSIFY_EVERY * 10) == 0 { print("  densification \(it): pruned \(pruned), clones \(clones), splits \(splits) -> \(model.n)") }
            }
            if it % 100 == 0 {
                Progress.report(Double(it) / Double(steps))
                let ti = Trainer.taskInfo()
                let gabs = gmap.reduce(0) { $0 + abs($1) } / Float(max(gmap.count, 1))
                print(String(format: "progress: step %d/%d, %.3f s/step, gaussians %d, L1 %.4f, SSIM %.4f, flatness %.5f, vignette %.4f %.4f, map |log| %.3f; memory: process %.2f GB, GPU %.2f GB",
                             it, steps, Date().timeIntervalSince(tp) / 100, model.n, l1s / 100, sss / 100, pls / 100, vig[0], vig[1], gabs,
                             Double(ti.resident_size) / 1e9, Double(gpu.dev.currentAllocatedSize) / 1e9))
                tp = Date(); l1s = 0; sss = 0; pls = 0
            }
        }
        try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
        let file = name ?? "splat_\(String(format: "%05d", steps))"
        if name != nil { try? FileManager.default.removeItem(atPath: seedPath) }   // pipeline run (result <place name>.ply): seed splat no longer needed - saves disk space
        try model.save(ply: "\(out)/\(file).ply", comments: comments.isEmpty ? [] : comments + Library.eyeComment(Library.eye(model, D: String(S.dropLast("/session".count)))))
        if name == nil {                                                        // diagnostics (train <D> <steps>); not needed in a pipeline run - nobody reads them
            try "{\"vignette\": [\(vig[0]), \(vig[1])], \"gainmap\": [\(Trainer.GX), \(Trainer.GY), \(Trainer.GC)]}\n".write(toFile: "\(out)/train.json", atomically: true, encoding: .utf8)
            try gmap.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(out)/gainmap.f32")) }   // frame × GY·GX × channel log multiplier (diagnostics)
        }
        print(String(format: "densification: %d times, avg %.3f s; vignetting a %.4f b %.4f (frame corner %.3f)", densN, densT / Double(max(densN, 1)), vig[0], vig[1], 1 + vig[0] + vig[1]))
        print(String(format: "DONE: %d gaussians -> %@; %.0f s", model.n, out, Date().timeIntervalSince(t0)))
    }
}
