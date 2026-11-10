// SIFT feature extraction on the GPU (Metal) - the same algorithm as VLFeat vl_sift, which colmap feature_extractor (CPU) uses:
// Gaussian pyramid (first octave -1 = 2× linear upsampling, incremental smoothing, border by replication), DoG, extrema
// 3×3×3 with quadratic refinement (up to 5 shifts), peak and edge thresholds, orientations (36 bins bilinear, 6 smoothings,
// peaks >= 0.8 max, first 2 like COLMAP), descriptor 4×4×8 (trilinear, Gaussian window σ = 2 bins, magnif 3),
// L2 normalization -> clip 0.2 -> L2 -> L1-root (COLMAP) -> ×512 uint8 -> UBC permutation. Level selection up to max features and masks
// as in COLMAP (feature/sift.cc, controllers/feature_extraction.cc). Grayscale like COLMAP: 0.2126 R + 0.7152 G + 0.0722 B (+0.5).
// Differences from VLFeat: exact atan2/sqrt/exp instead of table approximations; floating-point computations in a different order.
// No downscaling of large images (COLMAP: max_image_size 3200) - frames from step 1 are at most 1920×1440 (Frames.W × H).
// Check on the same files (test-sift): 99.9 % of the same points, position error 0.000 px, descriptor distance 4.5 (random 440).
import Foundation
import Metal
import SQLite3

enum Sift {
    struct Opts { var octaves = 4, levels = 3, firstOctave = -1; var peak = 0.02 / 3, edge = 10.0; var maxOrient = 2, maxFeatures = 8192 }
    /// Point in image pixels (COLMAP convention: pixel center +0.5), scale, orientation (rad).
    struct Key { var x: Float, y: Float, scale: Float, ori: Float }
    struct Features { var keys: [Key]; var desc: [UInt8] }                      // desc: keys.count × 128 (UBC)

    /// Candidate from the GPU (layout matching the `detect` kernel): position and scale in the image and in the octave, DoG level, octave.
    struct Cand { var x: Float, y: Float, sigma: Float, s: Float; var level: Int32; var ox: Float, oy: Float, osig: Float; var o: Int32 }

    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    struct Cand { float x, y, sigma, s; int level; float ox, oy, osig; int o; };
    constant float PI2 = 6.283185307179586f;

    // 2× upsampling like copy_and_upsample_rows ×2: even = pixel, odd = mean of neighbors, last = replication
    kernel void sift_up2(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int& w [[buffer(2)]],
                         constant int& h [[buffer(3)]], uint id [[thread_position_in_grid]]) {
        int W = 2 * w, H = 2 * h; if ((int)id >= W * H) return;
        int X = id % W, Y = id / W, x0 = X / 2, y0 = Y / 2, x1 = min(x0 + 1, w - 1), y1 = min(y0 + 1, h - 1);
        float fx = (X & 1) ? 0.5f : 0.f, fy = (Y & 1) ? 0.5f : 0.f;
        float a = src[y0 * w + x0], b = src[y0 * w + x1], c = src[y1 * w + x0], d = src[y1 * w + x1];
        dst[id] = (1 - fy) * ((1 - fx) * a + fx * b) + fy * ((1 - fx) * c + fx * d);
    }
    // 2× downsampling (every other pixel)
    kernel void sift_down2(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant int& w [[buffer(2)]],
                           constant int& h [[buffer(3)]], uint id [[thread_position_in_grid]]) {
        int W = w / 2, H = h / 2; if ((int)id >= W * H) return;
        int X = id % W, Y = id / W; dst[id] = src[(2 * Y) * w + 2 * X];
    }
    // 1D convolution with kernel k (2r+1), border by replication (VL_PAD_BY_CONTINUITY); dir 0 = x, 1 = y
    kernel void sift_gauss(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]], constant float* k [[buffer(2)]],
                           constant int& r [[buffer(3)]], constant int& w [[buffer(4)]], constant int& h [[buffer(5)]],
                           constant int& dir [[buffer(6)]], uint id [[thread_position_in_grid]]) {
        if ((int)id >= w * h) return;
        int x = id % w, y = id / w; float acc = 0;
        if (dir == 0) { for (int i = -r; i <= r; i++) acc += k[i + r] * src[y * w + clamp(x + i, 0, w - 1)]; }
        else { for (int i = -r; i <= r; i++) acc += k[i + r] * src[clamp(y + i, 0, h - 1) * w + x]; }
        dst[id] = acc;
    }
    kernel void sift_dog(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device float* d [[buffer(2)]],
                         constant int& n [[buffer(3)]], constant int& off [[buffer(4)]], uint id [[thread_position_in_grid]]) { if ((int)id < n) d[off + id] = b[id] - a[id]; }
    // Gaussian level gradient: magnitude and angle in [0, 2π) (central differences, one-sided at the border like update_gradient)
    kernel void sift_grad(device const float* src [[buffer(0)]], device float* g0 [[buffer(1)]], constant int& w [[buffer(2)]],
                          constant int& h [[buffer(3)]], constant int& off [[buffer(4)]], uint id [[thread_position_in_grid]]) {
        if ((int)id >= w * h) return;
        device float* g = g0 + off;
        int x = id % w, y = id / w; float v = src[id], gx, gy;
        if (x == 0) gx = src[id + 1] - v; else if (x == w - 1) gx = v - src[id - 1]; else gx = 0.5f * (src[id + 1] - src[id - 1]);
        if (y == 0) gy = src[id + w] - v; else if (y == h - 1) gy = v - src[id - w]; else gy = 0.5f * (src[id + w] - src[id - w]);
        float ang = atan2(gy, gx) + PI2; while (ang > PI2) ang -= PI2; while (ang < 0) ang += PI2;
        g[2 * id] = sqrt(gx * gx + gy * gy); g[2 * id + 1] = ang;
    }
    // DoG extrema (levels d = 1..nd-2) and quadratic refinement like vl_sift_detect; result appended atomically
    kernel void sift_detect(device const float* dog [[buffer(0)]], constant int& w [[buffer(1)]], constant int& h [[buffer(2)]],
                            constant int& nd [[buffer(3)]], constant float& tp [[buffer(4)]], constant float& te [[buffer(5)]],
                            constant float& sigma0 [[buffer(6)]], constant int& S [[buffer(7)]], constant int& o [[buffer(8)]],
                            device atomic_uint* count [[buffer(9)]], device Cand* out [[buffer(10)]], constant uint& cap [[buffer(11)]],
                            uint id [[thread_position_in_grid]]) {
        int so = w * h; if ((int)id >= (nd - 2) * so) return;
        int d = 1 + id / so, y = (id % so) / w, x = id % w;
        if (x < 1 || x > w - 2 || y < 1 || y > h - 2) return;
        device const float* pt = dog + d * so + y * w + x;
        float v = pt[0];
        bool mx = v >= 0.8f * tp, mn = v <= -0.8f * tp;
        for (int ds = -1; ds <= 1 && (mx || mn); ds++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
            if (ds == 0 && dy == 0 && dx == 0) continue;
            float u = pt[ds * so + dy * w + dx]; mx = mx && v > u; mn = mn && v < u;
        }
        if (!mx && !mn) return;
        float Dx = 0, Dy = 0, Ds = 0, Dxx = 0, Dyy = 0, Dss = 0, Dxy = 0, Dxs = 0, Dys = 0, b[3] = {0, 0, 0};
        int dx = 0, dy = 0;
        for (int iter = 0; iter < 5; iter++) {
            x += dx; y += dy;
            pt = dog + d * so + y * w + x;
            #define AT(a, b, c) pt[(a) + (b) * w + (c) * so]
            Dx = 0.5f * (AT(1, 0, 0) - AT(-1, 0, 0)); Dy = 0.5f * (AT(0, 1, 0) - AT(0, -1, 0)); Ds = 0.5f * (AT(0, 0, 1) - AT(0, 0, -1));
            Dxx = AT(1, 0, 0) + AT(-1, 0, 0) - 2 * AT(0, 0, 0); Dyy = AT(0, 1, 0) + AT(0, -1, 0) - 2 * AT(0, 0, 0); Dss = AT(0, 0, 1) + AT(0, 0, -1) - 2 * AT(0, 0, 0);
            Dxy = 0.25f * (AT(1, 1, 0) + AT(-1, -1, 0) - AT(-1, 1, 0) - AT(1, -1, 0));
            Dxs = 0.25f * (AT(1, 0, 1) + AT(-1, 0, -1) - AT(-1, 0, 1) - AT(1, 0, -1));
            Dys = 0.25f * (AT(0, 1, 1) + AT(0, -1, -1) - AT(0, -1, 1) - AT(0, 1, -1));
            float A[9] = {Dxx, Dxy, Dxs, Dxy, Dyy, Dys, Dxs, Dys, Dss};              // A[i + 3j] = A(i, j)
            b[0] = -Dx; b[1] = -Dy; b[2] = -Ds;
            bool sing = false;
            for (int j = 0; j < 3 && !sing; j++) {
                float maxa = 0, maxabsa = 0; int maxi = -1;
                for (int i = j; i < 3; i++) { float a = A[i + 3 * j], ab = fabs(a); if (ab > maxabsa) { maxa = a; maxabsa = ab; maxi = i; } }
                if (maxabsa < 1e-10f) { b[0] = 0; b[1] = 0; b[2] = 0; sing = true; break; }
                int i = maxi;
                for (int jj = j; jj < 3; jj++) { float t = A[i + 3 * jj]; A[i + 3 * jj] = A[j + 3 * jj]; A[j + 3 * jj] = t / maxa; }
                { float t = b[j]; b[j] = b[i]; b[i] = t; b[j] /= maxa; }
                for (int ii = j + 1; ii < 3; ii++) { float xf = A[ii + 3 * j]; for (int jj = j; jj < 3; jj++) A[ii + 3 * jj] -= xf * A[j + 3 * jj]; b[ii] -= xf * b[j]; }
            }
            if (!sing) for (int i = 2; i > 0; i--) { float xf = b[i]; for (int ii = i - 1; ii >= 0; ii--) b[ii] -= xf * A[ii + 3 * i]; }
            dx = ((b[0] > 0.6f && x < w - 2) ? 1 : 0) + ((b[0] < -0.6f && x > 1) ? -1 : 0);
            dy = ((b[1] > 0.6f && y < h - 2) ? 1 : 0) + ((b[1] < -0.6f && y > 1) ? -1 : 0);
            if (dx == 0 && dy == 0) break;
        }
        float val = pt[0] + 0.5f * (Dx * b[0] + Dy * b[1] + Ds * b[2]);
        float score = (Dxx + Dyy) * (Dxx + Dyy) / (Dxx * Dyy - Dxy * Dxy);
        float xn = x + b[0], yn = y + b[1], s = d - 1, sn = s + b[2];
        bool good = fabs(val) > tp && score < (te + 1) * (te + 1) / te && score >= 0 && fabs(b[0]) < 1.5f && fabs(b[1]) < 1.5f && fabs(b[2]) < 1.5f
                    && xn >= 0 && xn <= w - 1 && yn >= 0 && yn <= h - 1 && sn >= -1 && sn <= S + 1;
        if (!good) return;
        uint k = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed); if (k >= cap) return;
        float xper = exp2((float)o);
        Cand c; c.ox = xn; c.oy = yn; c.osig = sigma0 * exp2(sn / S); c.s = sn; c.level = (int)s; c.o = o;
        c.x = xn * xper; c.y = yn * xper; c.sigma = c.osig * xper;
        out[k] = c;
    }
    // orientations like vl_sift_calc_keypoint_orientations (bilinear histogram of 36, 6 smoothings, peaks > 0.8 max); first maxo (COLMAP)
    kernel void sift_orient(device const Cand* cands [[buffer(0)]], device const float* grad [[buffer(1)]], constant int& w [[buffer(2)]],
                            constant int& h [[buffer(3)]], constant int& maxo [[buffer(4)]], device float* angles [[buffer(5)]],
                            device int* nang [[buffer(6)]], constant uint& n [[buffer(7)]], uint id [[thread_position_in_grid]]) {
        if (id >= n) return;
        Cand c = cands[id]; nang[id] = 0;
        float x = c.ox, y = c.oy, sigma = c.osig; int xi = (int)(x + 0.5f), yi = (int)(y + 0.5f);
        if (xi < 0 || xi > w - 1 || yi < 0 || yi > h - 1) return;
        float sigmaw = 1.5f * sigma; int W = max((int)floor(3.0f * sigmaw), 1);
        device const float* g = grad + 2 * w * h * c.level;
        float hist[36]; for (int i = 0; i < 36; i++) hist[i] = 0;
        for (int ys = max(-W, -yi); ys <= min(W, h - 1 - yi); ys++) for (int xs = max(-W, -xi); xs <= min(W, w - 1 - xi); xs++) {
            float dx = (float)(xi + xs) - x, dy = (float)(yi + ys) - y, r2 = dx * dx + dy * dy;
            if (r2 >= W * W + 0.6f) continue;
            float e = r2 / (2 * sigmaw * sigmaw), wgt = e > 25.0f ? 0.f : exp(-e);
            int p = 2 * ((yi + ys) * w + xi + xs); float mod = g[p], ang = g[p + 1], fbin = 36 * ang / PI2;
            int bin = (int)floor(fbin - 0.5f); float rbin = fbin - bin - 0.5f;
            hist[(bin + 36) % 36] += (1 - rbin) * mod * wgt; hist[(bin + 1) % 36] += rbin * mod * wgt;
        }
        for (int it = 0; it < 6; it++) {
            float prev = hist[35], first = hist[0]; int i;
            for (i = 0; i < 35; i++) { float nh = (prev + hist[i] + hist[i + 1]) / 3.0f; prev = hist[i]; hist[i] = nh; }
            hist[i] = (prev + hist[i] + first) / 3.0f;
        }
        float maxh = 0; for (int i = 0; i < 36; i++) maxh = max(maxh, hist[i]);
        int na = 0;
        for (int i = 0; i < 36 && na < maxo; i++) {
            float h0 = hist[i], hm = hist[(i + 35) % 36], hp = hist[(i + 1) % 36];
            if (h0 > 0.8f * maxh && h0 > hm && h0 > hp) { float di = -0.5f * (hp - hm) / (hp + hm - 2 * h0); angles[maxo * id + na] = PI2 * (i + di + 0.5f) / 36; na++; }
        }
        nang[id] = na;
    }
    // descriptor like vl_sift_calc_keypoint_descriptor + L1-root, ×512 uint8, UBC permutation (COLMAP); one thread per (candidate, orientation)
    kernel void sift_descr(device const Cand* cands [[buffer(0)]], device const float* grad [[buffer(1)]], constant int& w [[buffer(2)]],
                           constant int& h [[buffer(3)]], constant int& maxo [[buffer(4)]], device const float* angles [[buffer(5)]],
                           device const int* nang [[buffer(6)]], device uchar* out [[buffer(7)]], constant uint& n [[buffer(8)]],
                           uint id [[thread_position_in_grid]]) {
        if (id >= n * maxo) return;
        uint ci = id / maxo; int k = id % maxo; if (k >= nang[ci]) return;
        Cand c = cands[ci]; float angle0 = angles[id];
        float x = c.ox, y = c.oy, sigma = c.osig; int xi = (int)(x + 0.5f), yi = (int)(y + 0.5f);
        float descr[128]; for (int i = 0; i < 128; i++) descr[i] = 0;
        device uchar* o = out + 128 * id;
        if (xi < 0 || xi >= w || yi < 0 || yi >= h - 1) { for (int i = 0; i < 128; i++) o[i] = 0; return; }
        float st0 = sin(angle0), ct0 = cos(angle0), SBP = 3.0f * sigma + 2.220446049250313e-16f;
        int W = (int)floor(sqrt(2.0f) * SBP * 5 / 2.0f + 0.5f);
        device const float* g = grad + 2 * w * h * c.level;
        for (int dyi = max(-W, 1 - yi); dyi <= min(W, h - yi - 2); dyi++) for (int dxi = max(-W, 1 - xi); dxi <= min(W, w - xi - 2); dxi++) {
            int p = 2 * ((yi + dyi) * w + xi + dxi); float mod = g[p], angle = g[p + 1];
            float theta = angle - angle0; while (theta > PI2) theta -= PI2; while (theta < 0) theta += PI2;
            float dx = xi + dxi - x, dy = yi + dyi - y;
            float nx = (ct0 * dx + st0 * dy) / SBP, ny = (-st0 * dx + ct0 * dy) / SBP, nt = 8 * theta / PI2;
            float e = (nx * nx + ny * ny) / (2.0f * 2 * 2), win = e > 25.0f ? 0.f : exp(-e);
            int binx = (int)floor(nx - 0.5f), biny = (int)floor(ny - 0.5f), bint = (int)floor(nt);
            float rbinx = nx - (binx + 0.5f), rbiny = ny - (biny + 0.5f), rbint = nt - bint;
            for (int dbx = 0; dbx < 2; dbx++) for (int dby = 0; dby < 2; dby++) for (int dbt = 0; dbt < 2; dbt++) {
                int bx = binx + dbx, by = biny + dby;
                if (bx >= -2 && bx < 2 && by >= -2 && by < 2) {
                    float wt = win * mod * fabs(1 - dbx - rbinx) * fabs(1 - dby - rbiny) * fabs(1 - dbt - rbint);
                    descr[(by + 2) * 32 + (bx + 2) * 8 + (bint + dbt) % 8] += wt;
                }
            }
        }
        float nrm = 0; for (int i = 0; i < 128; i++) nrm += descr[i] * descr[i]; nrm = sqrt(nrm) + 1.19209290e-07f;
        for (int i = 0; i < 128; i++) { descr[i] /= nrm; if (descr[i] > 0.2f) descr[i] = 0.2f; }
        nrm = 0; for (int i = 0; i < 128; i++) nrm += descr[i] * descr[i]; nrm = sqrt(nrm) + 1.19209290e-07f;
        float l1 = 0; for (int i = 0; i < 128; i++) { descr[i] /= nrm; l1 += descr[i]; }
        const int q[8] = {0, 7, 6, 5, 4, 3, 2, 1};
        for (int i = 0; i < 16; i++) for (int kk = 0; kk < 8; kk++) {
            float v = round(512.0f * sqrt(descr[8 * i + kk] / l1));
            o[8 * i + q[kk]] = (uchar)clamp(v, 0.f, 255.f);
        }
    }
    """

    static let gpu = GPU.shared
    static var loaded = false
    static let CAP = 1 << 17                                                     // candidates per octave

    /// GPU buffers for the largest octave (base dimensions w, h after upsampling).
    final class Work {
        var w = 0, h = 0
        var oct = [MTLBuffer](), tmp: MTLBuffer, dog: MTLBuffer, grad: MTLBuffer, cand: MTLBuffer, count: MTLBuffer, ang: MTLBuffer, nang: MTLBuffer, desc: MTLBuffer, gray: MTLBuffer
        init(w: Int, h: Int, levels: Int, maxo: Int) {
            self.w = w; self.h = h; let n = w * h
            for _ in 0..<(levels + 3) { oct.append(gpu.zeros(4 * n)) }
            tmp = gpu.zeros(4 * n); dog = gpu.zeros(4 * n * (levels + 2)); grad = gpu.zeros(8 * n * levels)
            cand = gpu.zeros(MemoryLayout<Cand>.stride * CAP); count = gpu.zeros(4)
            ang = gpu.zeros(4 * CAP * maxo); nang = gpu.zeros(4 * CAP); desc = gpu.zeros(128 * CAP * maxo); gray = gpu.zeros(4 * n)
        }
    }
    static var work: Work? = nil

    static func gaussKernel(_ sigma: Double) -> [Float] {
        let r = max(Int(ceil(4 * sigma)), 1); var k = [Float](repeating: 0, count: 2 * r + 1), acc: Float = 0
        for j in 0...(2 * r) { let d = Float(j - r) / Float(sigma); k[j] = exp(-0.5 * d * d); acc += k[j] }
        return k.map { $0 / acc }
    }

    /// Features of a grayscale image (float 0..1, w × h); mask: 0 = skip (like COLMAP, after level selection).
    static func extract(_ gray: [Float], w: Int, h: Int, mask: Image8? = nil, _ opt: Opts = Opts()) -> Features {
        if !loaded { try! gpu.load(src); loaded = true }
        let S = opt.levels, oMin = opt.firstOctave, sigmak = pow(2.0, 1.0 / Double(S)), sigma0 = 1.6 * sigmak
        let dsigma0 = sigma0 * (1 - 1 / (sigmak * sigmak)).squareRoot()
        let W0 = oMin < 0 ? w << (-oMin) : w >> oMin, H0 = oMin < 0 ? h << (-oMin) : h >> oMin
        if work == nil || work!.w * work!.h < W0 * H0 { work = Work(w: W0, h: H0, levels: S, maxo: opt.maxOrient) }
        let wk = work!
        memcpy(wk.gray.contents(), gray, 4 * w * h)
        var levelKeys = [[(Key, [UInt8])]]()                                     // per level (octave, DoG): keys with orientations + descriptors
        var levelCount = [Int]()                                                 // number of points per level (without duplication by orientations)
        let nd = S + 2, ng = S + 3
        for oi in 0..<opt.octaves {
            let o = oMin + oi, ow = o < 0 ? w << (-o) : w >> o, oh = o < 0 ? h << (-o) : h >> o, n = ow * oh
            let cmd = gpu.q.makeCommandBuffer()!
            if oi == 0 {
                precondition(o == -1 || o == 0, "first octave only -1 or 0")
                if o < 0 { gpu.run("sift_up2", n, [wk.gray, wk.oct[0], Int32(w), Int32(h)], cmd: cmd) } else { memcpyGPU(wk.gray, wk.oct[0], 4 * n, cmd) }
                let sa = sigma0 * pow(sigmak, -1.0), sb = 0.5 * pow(2.0, Double(-oMin))
                if sa > sb { smooth(wk, 0, 0, ow, oh, (sa * sa - sb * sb).squareRoot(), cmd) }
            } else {
                let pw = ow * 2, ph = oh * 2
                gpu.run("sift_down2", n, [wk.oct[S], wk.tmp, Int32(pw), Int32(ph)], cmd: cmd)   // level s_best = min(s_min + S, s_max) = S - 1 (index S)
                memcpyGPU(wk.tmp, wk.oct[0], 4 * n, cmd)
                let sa = sigma0 * pow(sigmak, -1.0), sb = sigma0 * pow(sigmak, Double(S - 1 - S))
                if sa > sb { smooth(wk, 0, 0, ow, oh, (sa * sa - sb * sb).squareRoot(), cmd) }
            }
            for g in 1..<ng { smooth(wk, g - 1, g, ow, oh, dsigma0 * pow(sigmak, Double(g - 1)), cmd) }   // s = g - 1 (s_min = -1)
            for d in 0..<nd { gpu.run("sift_dog", n, [wk.oct[d], wk.oct[d + 1], wk.dog, Int32(n), Int32(n * d)], cmd: cmd) }
            for g in 1...S { gpu.run("sift_grad", n, [wk.oct[g], wk.grad, Int32(ow), Int32(oh), Int32(2 * n * (g - 1))], cmd: cmd) }
            memset(wk.count.contents(), 0, 4)
            gpu.run("sift_detect", (nd - 2) * n, [wk.dog, Int32(ow), Int32(oh), Int32(nd), Float(opt.peak), Float(opt.edge), Float(sigma0), Int32(S), Int32(o),
                                                 wk.count, wk.cand, UInt32(CAP)], cmd: cmd)
            cmd.commit(); cmd.waitUntilCompleted()
            let nc = min(Int(wk.count.contents().load(as: UInt32.self)), CAP)
            if ProcessInfo.processInfo.environment["LIVESPLAT_SIFT_DEBUG"] != nil { print("  octave \(o): \(ow)×\(oh), candidates \(wk.count.contents().load(as: UInt32.self)) (limit \(CAP))") }
            var perLevel = [[(Key, [UInt8])]](repeating: [], count: S), cnt = [Int](repeating: 0, count: S)
            if nc > 0 {
                let cmd2 = gpu.q.makeCommandBuffer()!
                gpu.run("sift_orient", nc, [wk.cand, wk.grad, Int32(ow), Int32(oh), Int32(opt.maxOrient), wk.ang, wk.nang, UInt32(nc)], cmd: cmd2)
                gpu.run("sift_descr", nc * opt.maxOrient, [wk.cand, wk.grad, Int32(ow), Int32(oh), Int32(opt.maxOrient), wk.ang, wk.nang, wk.desc, UInt32(nc)], cmd: cmd2)
                cmd2.commit(); cmd2.waitUntilCompleted()
                let cands = UnsafeBufferPointer(start: wk.cand.contents().assumingMemoryBound(to: Cand.self), count: nc)
                let na = wk.nang.contents().assumingMemoryBound(to: Int32.self), ang = wk.ang.contents().assumingMemoryBound(to: Float.self)
                let desc = wk.desc.contents().assumingMemoryBound(to: UInt8.self)
                for i in 0..<nc {
                    let c = cands[i], lv = Int(c.level); cnt[lv] += 1
                    for k in 0..<Int(na[i]) {
                        let j = opt.maxOrient * i + k
                        perLevel[lv].append((Key(x: c.x + 0.5, y: c.y + 0.5, scale: c.sigma, ori: ang[j]), Array(UnsafeBufferPointer(start: desc + 128 * j, count: 128))))
                    }
                }
            }
            levelKeys.append(contentsOf: perLevel); levelCount.append(contentsOf: cnt)
        }
        // levels from the coarsest until max features is exceeded (like COLMAP: the whole exceeding level is kept)
        var first = 0, total = 0
        for i in stride(from: levelKeys.count - 1, through: 0, by: -1) { total += levelCount[i]; if total > opt.maxFeatures { first = i; break } }
        var keys = [Key](), desc = [UInt8]()
        for i in first..<levelKeys.count { for (k, d) in levelKeys[i] {
            if let m = mask { let x = Int(k.x), y = Int(k.y); if x >= 0 && x < m.w && y >= 0 && y < m.h && m.px[y * m.w * m.c + x * m.c] == 0 { continue } }
            keys.append(k); desc.append(contentsOf: d) } }
        return Features(keys: keys, desc: desc)
    }

    static func memcpyGPU(_ a: MTLBuffer, _ b: MTLBuffer, _ n: Int, _ cmd: MTLCommandBuffer) { let e = cmd.makeBlitCommandEncoder()!; e.copy(from: a, sourceOffset: 0, to: b, destinationOffset: 0, size: n); e.endEncoding() }
    static func smooth(_ wk: Work, _ from: Int, _ to: Int, _ w: Int, _ h: Int, _ sigma: Double, _ cmd: MTLCommandBuffer) {
        let k = gaussKernel(sigma), r = Int32(k.count / 2), n = w * h
        gpu.run("sift_gauss", n, [wk.oct[from], wk.tmp, k, r, Int32(w), Int32(h), Int32(0)], cmd: cmd)
        gpu.run("sift_gauss", n, [wk.tmp, wk.oct[to], k, r, Int32(w), Int32(h), Int32(1)], cmd: cmd)
    }

    // MARK: images and database

    /// Grayscale like COLMAP (Bitmap::CloneAsGrey): 0.2126 R + 0.7152 G + 0.0722 B + 0.5 -> uint8 -> /255.
    static func gray(_ path: String) throws -> ([Float], Int, Int) {
        let im = try Image8.read(path, channels: 3)                               // BGR
        var g = [Float](repeating: 0, count: im.w * im.h)
        for i in 0..<(im.w * im.h) {
            let b = Float(im.px[3 * i]), gg = Float(im.px[3 * i + 1]), r = Float(im.px[3 * i + 2])
            g[i] = Float(UInt8(min(255, 0.2126 * r + 0.7152 * gg + 0.0722 * b + 0.5))) / 255
        }
        return (g, im.w, im.h)
    }

    /// Features of all images from the images table -> keypoints, descriptors (replaces existing ones); masks <masks>/<name>.png (0 = skip).
    static func runDB(db path: String, images: String, masks: String?, _ opt: Opts = Opts(), progress: ((Double) -> Void)? = nil, log: ((String) -> Void)? = nil) throws {
        let t0 = Date(), d = try Match.DB(path), fm = FileManager.default
        var im = [(UInt32, String)]()
        try d.rows("SELECT image_id, name FROM images ORDER BY image_id") { s in im.append((UInt32(sqlite3_column_int64(s, 0)), String(cString: sqlite3_column_text(s, 1)))) }
        try d.exec("DELETE FROM keypoints; DELETE FROM descriptors; BEGIN")
        var sk: OpaquePointer?, sd: OpaquePointer?
        guard sqlite3_prepare_v2(d.db, "INSERT INTO keypoints (image_id, rows, cols, data) VALUES (?, ?, 6, ?)", -1, &sk, nil) == SQLITE_OK,
              sqlite3_prepare_v2(d.db, "INSERT INTO descriptors (image_id, type, rows, cols, data) VALUES (?, 0, ?, 128, ?)", -1, &sd, nil) == SQLITE_OK else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(d.db)))") }
        defer { sqlite3_finalize(sk); sqlite3_finalize(sd) }
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        var total = 0, tGPU = 0.0
        for (k, (id, name)) in im.enumerated() {
            let (g, w, h) = try gray("\(images)/\(name)")
            var mask: Image8? = nil
            if let m = masks, fm.fileExists(atPath: "\(m)/\(name).png") { mask = try Image8.read("\(m)/\(name).png", channels: 1) }
            let t = Date(); let f = extract(g, w: w, h: h, mask: mask, opt); tGPU += Date().timeIntervalSince(t)
            var kp = [Float](); kp.reserveCapacity(6 * f.keys.count)
            for q in f.keys { let c = q.scale * cos(q.ori), sn = q.scale * sin(q.ori); kp += [q.x, q.y, c, -sn, sn, c] }
            sqlite3_bind_int64(sk, 1, Int64(id)); sqlite3_bind_int64(sk, 2, Int64(f.keys.count))
            kp.withUnsafeBytes { _ = sqlite3_bind_blob(sk, 3, $0.baseAddress, Int32($0.count), transient) }
            guard sqlite3_step(sk) == SQLITE_DONE else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(d.db)))") }; sqlite3_reset(sk)
            sqlite3_bind_int64(sd, 1, Int64(id)); sqlite3_bind_int64(sd, 2, Int64(f.keys.count))
            f.desc.withUnsafeBytes { _ = sqlite3_bind_blob(sd, 3, $0.baseAddress, Int32($0.count), transient) }
            guard sqlite3_step(sd) == SQLITE_DONE else { throw Fail("sqlite: \(String(cString: sqlite3_errmsg(d.db)))") }; sqlite3_reset(sd)
            total += f.keys.count
            if (k + 1) % 100 == 0 || k + 1 == im.count { log?("features: \(k + 1) / \(im.count) images, \(total / (k + 1)) per image") }
            if (k + 1) % 10 == 0 { progress?(Double(k + 1) / Double(im.count)) }
        }
        try d.exec("COMMIT")
        print(String(format: "DONE: %d images, %d features (%.0f per image); extraction %.1f s, total %.1f s", im.count, total, Double(total) / Double(max(1, im.count)), tGPU, Date().timeIntervalSince(t0)))
    }

    /// Agreement check against COLMAP features in the database: first n images; repeatability (our point within 1 px, scale 10 %, angle 10°),
    /// descriptor distance of matched points vs random ones.
    static func compare(db path: String, images: String, masks: String?, n: Int, _ opt: Opts = Opts()) throws {
        let d = try Match.DB("file:\(path)?immutable=1"), fm = FileManager.default
        var im = [(UInt32, String)]()
        try d.rows("SELECT image_id, name FROM images ORDER BY image_id LIMIT \(n)") { s in im.append((UInt32(sqlite3_column_int64(s, 0)), String(cString: sqlite3_column_text(s, 1)))) }
        let (data, at) = try d.descriptors()
        var kpc = [UInt32: [Float]]()
        try d.rows("SELECT image_id, rows, data FROM keypoints") { s in let id = UInt32(sqlite3_column_int64(s, 0)), m = Int(sqlite3_column_int64(s, 1))
            if let b = sqlite3_column_blob(s, 2) { kpc[id] = Array(UnsafeBufferPointer(start: b.assumingMemoryBound(to: Float.self), count: 6 * m)) } }
        var g = SplitMix(5)
        for (id, name) in im {
            let (gr, w, h) = try gray("\(images)/\(name)")
            var mask: Image8? = nil
            if let m = masks, fm.fileExists(atPath: "\(m)/\(name).png") { mask = try Image8.read("\(m)/\(name).png", channels: 1) }
            let t = Date(); let f = extract(gr, w: w, h: h, mask: mask, opt); let dt = Date().timeIntervalSince(t)
            let c = kpc[id] ?? [], nc = c.count / 6, (off, _) = at[id] ?? (0, 0)
            // grid of our points
            var grid = [Int: [Int]](); func cell(_ x: Float, _ y: Float) -> Int { Int(y / 4) * 100000 + Int(x / 4) }
            for (i, q) in f.keys.enumerated() { grid[cell(q.x, q.y), default: []].append(i) }
            var hit = 0, dpos = [Double](), ddesc = [Double](), drand = [Double](), octHit = [Int: Int](), octAll = [Int: Int](), octOurs = [Int: Int]()
            for q in f.keys { octOurs[max(0, min(5, Int(floor(log2(Double(q.scale) / 1.6)) + 1))), default: 0] += 1 }
            for i in 0..<nc {
                let x = c[6 * i], y = c[6 * i + 1], a11 = c[6 * i + 2], a21 = c[6 * i + 4], sc = (a11 * a11 + a21 * a21).squareRoot(), ori = atan2(a21, a11)
                octAll[max(0, min(5, Int(floor(log2(Double(sc) / 1.6)) + 1))), default: 0] += 1
                var best = -1, bd = Float(1)
                for dy in -1...1 { for dx in -1...1 { for j in grid[cell(x, y) + dy * 100000 + dx] ?? [] {
                    let q = f.keys[j], e = ((q.x - x) * (q.x - x) + (q.y - y) * (q.y - y)).squareRoot()
                    var da = abs(q.ori - ori); if da > .pi { da = 2 * .pi - da }
                    if e < bd && abs(log(q.scale / sc)) < 0.1 && da < 10 * .pi / 180 { bd = e; best = j }
                } } }
                if best < 0 { continue }
                hit += 1; dpos.append(Double(bd))
                var s2 = 0.0; for k in 0..<128 { let u = Double(data[128 * (off + i) + k]) - Double(f.desc[128 * best + k]); s2 += u * u }; ddesc.append(s2.squareRoot())
                let r = Int(g.next() % UInt64(f.keys.count)); s2 = 0; for k in 0..<128 { let u = Double(data[128 * (off + i) + k]) - Double(f.desc[128 * r + k]); s2 += u * u }; drand.append(s2.squareRoot())
                octHit[max(0, min(5, Int(floor(log2(Double(sc) / 1.6)) + 1))), default: 0] += 1
            }
            func med(_ a: [Double]) -> Double { a.isEmpty ? 0 : a.sorted()[a.count / 2] }
            print(String(format: "%@: COLMAP %d features, ours %d; matched %d (%.1f %%), median position error %.3f px, median descriptor distance %.1f (random %.1f); %.0f ms",
                         name, nc, f.keys.count, hit, 100 * Double(hit) / Double(max(1, nc)), med(dpos), med(ddesc), med(drand), dt * 1000))
            print("   by octave (scale 1.6·2^o): " + (0...5).map { "o\($0 - 1): COLMAP \(octAll[$0] ?? 0) ours \(octOurs[$0] ?? 0) common \(octHit[$0] ?? 0)" }.joined(separator: "; "))
        }
    }

    // MARK: checks

    static func test() throws {
        var g = SplitMix(44), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("FAILED: \(what)") }; ok += 1; print("  ok: \(what)") }
        func u() -> Double { Double(g.next() >> 11) / Double(1 << 53) }
        // 1. Gaussian blobs of known scales on a uniform background -> a point at the center of each, scales in proportion
        let W = 256, H = 256
        var im = [Float](repeating: 0.5, count: W * H)
        let blobs: [(Double, Double, Double)] = [(60.3, 60.2, 2.5), (180.4, 70.1, 5), (100.2, 180.3, 10)]   // (x, y, σ); off the pixel grid (a tie of 4 pixels at the center = no extremum, as in VLFeat)
        for y in 0..<H { for x in 0..<W { for (bx, by, bs) in blobs {
            let d2 = (Double(x) + 0.5 - bx) * (Double(x) + 0.5 - bx) + (Double(y) + 0.5 - by) * (Double(y) + 0.5 - by)
            im[y * W + x] -= Float(0.4 * exp(-d2 / (2 * bs * bs))) } } }
        let f = extract(im, w: W, h: H, mask: nil, Opts(peak: 0.002))
        var found = [Key]()
        for (bx, by, bs) in blobs {
            let near = f.keys.filter { abs(Double($0.x) - bx) < 1.5 && abs(Double($0.y) - by) < 1.5 }
            guard let best = near.max(by: { $0.scale < $1.scale }) else {
                print("  points (\(f.keys.count)): " + f.keys.prefix(12).map { String(format: "(%.1f, %.1f, σ %.2f)", $0.x, $0.y, $0.scale) }.joined(separator: " "))
                throw Fail("FAILED: no point in blob \((bx, by, bs))") }
            found.append(best)
        }
        let ratios = (1..<blobs.count).map { Double(found[$0].scale / found[$0 - 1].scale) / (blobs[$0].2 / blobs[$0 - 1].2) }
        try expect(ratios.allSatisfy { abs($0 - 1) < 0.15 } && found.allSatisfy { Double($0.scale) > 0.5 * 1.0 },
                   String(format: "blobs σ 2.5/5/10: points at centers, scales %.2f/%.2f/%.2f (ratios %.2f, %.2f)", found[0].scale, found[1].scale, found[2].scale, ratios[0], ratios[1]))
        // 2. random texture rotated by 90°: point repeatability and descriptor agreement
        var noise = [Float](repeating: 0, count: W * H); for i in 0..<(W * H) { noise[i] = Float(u()) }
        let k = gaussKernel(1.5), r = k.count / 2
        var tmp = noise, tex = noise
        for y in 0..<H { for x in 0..<W { var a: Float = 0; for i in -r...r { a += k[i + r] * noise[y * W + min(max(x + i, 0), W - 1)] }; tmp[y * W + x] = a } }
        for y in 0..<H { for x in 0..<W { var a: Float = 0; for i in -r...r { a += k[i + r] * tmp[min(max(y + i, 0), H - 1) * W + x] }; tex[y * W + x] = a } }
        let lo = tex.min()!, hi = tex.max()!; tex = tex.map { ($0 - lo) / (hi - lo) }
        var rot = [Float](repeating: 0, count: W * H)                            // 90° counterclockwise rotation: new(x', y') = old(W-1-y', x')
        for yy in 0..<W { for xx in 0..<H { rot[yy * H + xx] = tex[xx * W + (W - 1 - yy)] } }
        let fa = extract(tex, w: W, h: H, mask: nil, Opts(peak: 0.002)), fb = extract(rot, w: H, h: W, mask: nil, Opts(peak: 0.002))
        var hit = 0, dd = [Double](), dr = [Double]()
        for (i, a) in fa.keys.enumerated() {
            let tx = a.y, ty = Float(W) - a.x                                        // (u, v) -> (v, W - u)
            var best = -1, bd: Float = 1
            for (j, b) in fb.keys.enumerated() {
                let e = ((b.x - tx) * (b.x - tx) + (b.y - ty) * (b.y - ty)).squareRoot()
                if e < bd && abs(log(b.scale / a.scale)) < 0.2 { bd = e; best = j }
            }
            if best < 0 { continue }
            hit += 1
            var s2 = 0.0; for q in 0..<128 { let d = Double(fa.desc[128 * i + q]) - Double(fb.desc[128 * best + q]); s2 += d * d }; dd.append(s2.squareRoot())
            let rj = Int(g.next() % UInt64(fb.keys.count)); s2 = 0; for q in 0..<128 { let d = Double(fa.desc[128 * i + q]) - Double(fb.desc[128 * rj + q]); s2 += d * d }; dr.append(s2.squareRoot())
        }
        func med(_ a: [Double]) -> Double { a.isEmpty ? 0 : a.sorted()[a.count / 2] }
        let rep = Double(hit) / Double(max(1, fa.keys.count))
        try expect(fa.keys.count > 200 && rep > 0.8 && med(dd) < 0.4 * med(dr),
                   String(format: "texture rotated by 90°: %d points, repeatability %.0f %%, descriptor distance %.0f vs random %.0f", fa.keys.count, 100 * rep, med(dd), med(dr)))
        // 3. mask: left half excluded; feature limit: whole levels from the coarsest
        var mask = Image8(w: W, h: H, c: 1, fill: 255); for y in 0..<H { for x in 0..<(W / 2) { mask.px[y * W + x] = 0 } }
        let fm = extract(tex, w: W, h: H, mask: mask, Opts(peak: 0.002))
        try expect(fm.keys.allSatisfy { $0.x >= Float(W / 2) } && fm.keys.count > fa.keys.count / 4, "mask: \(fm.keys.count) points, all in the right half")
        let fl = extract(tex, w: W, h: H, mask: nil, Opts(peak: 0.002, maxFeatures: 100))
        try expect(fl.keys.count < fa.keys.count && fl.keys.map { $0.scale }.min()! > fa.keys.map { $0.scale }.min()!,
                   "limit 100 features: \(fl.keys.count) points (without limit \(fa.keys.count)), smallest scale \(String(format: "%.2f", fl.keys.map { $0.scale }.min()!)) > \(String(format: "%.2f", fa.keys.map { $0.scale }.min()!))")
        print("SIFT checks: \(ok) ok")
    }
}
