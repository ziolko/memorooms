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
                        constant int& nd [[buffer(3)]], constant float& peakThr [[buffer(4)]], constant float& edgeThr [[buffer(5)]],
                        constant float& sigma0 [[buffer(6)]], constant int& S [[buffer(7)]], constant int& o [[buffer(8)]],
                        device atomic_uint* count [[buffer(9)]], device Cand* out [[buffer(10)]], constant uint& capacity [[buffer(11)]],
                        uint id [[thread_position_in_grid]]) {
    int planeSize = w * h; if ((int)id >= (nd - 2) * planeSize) return;
    int d = 1 + id / planeSize, y = (id % planeSize) / w, x = id % w;
    if (x < 1 || x > w - 2 || y < 1 || y > h - 2) return;
    device const float* pt = dog + d * planeSize + y * w + x;
    float v = pt[0];
    bool isMax = v >= 0.8f * peakThr, isMin = v <= -0.8f * peakThr;
    for (int ds = -1; ds <= 1 && (isMax || isMin); ds++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) {
        if (ds == 0 && dy == 0 && dx == 0) continue;
        float u = pt[ds * planeSize + dy * w + dx]; isMax = isMax && v > u; isMin = isMin && v < u;
    }
    if (!isMax && !isMin) return;
    // quadratic refinement: solve Hessian · b = -gradient; move to a neighbor pixel while the offset is > 0.6 (up to 5 times)
    float Dx = 0, Dy = 0, Ds = 0, Dxx = 0, Dyy = 0, Dss = 0, Dxy = 0, Dxs = 0, Dys = 0, b[3] = {0, 0, 0};
    int dx = 0, dy = 0;
    for (int iter = 0; iter < 5; iter++) {
        x += dx; y += dy;
        pt = dog + d * planeSize + y * w + x;
        #define AT(a, b, c) pt[(a) + (b) * w + (c) * planeSize]
        Dx = 0.5f * (AT(1, 0, 0) - AT(-1, 0, 0)); Dy = 0.5f * (AT(0, 1, 0) - AT(0, -1, 0)); Ds = 0.5f * (AT(0, 0, 1) - AT(0, 0, -1));
        Dxx = AT(1, 0, 0) + AT(-1, 0, 0) - 2 * AT(0, 0, 0); Dyy = AT(0, 1, 0) + AT(0, -1, 0) - 2 * AT(0, 0, 0); Dss = AT(0, 0, 1) + AT(0, 0, -1) - 2 * AT(0, 0, 0);
        Dxy = 0.25f * (AT(1, 1, 0) + AT(-1, -1, 0) - AT(-1, 1, 0) - AT(1, -1, 0));
        Dxs = 0.25f * (AT(1, 0, 1) + AT(-1, 0, -1) - AT(-1, 0, 1) - AT(1, 0, -1));
        Dys = 0.25f * (AT(0, 1, 1) + AT(0, -1, -1) - AT(0, -1, 1) - AT(0, 1, -1));
        float A[9] = {Dxx, Dxy, Dxs, Dxy, Dyy, Dys, Dxs, Dys, Dss};              // A[i + 3j] = A(i, j)
        b[0] = -Dx; b[1] = -Dy; b[2] = -Ds;
        // Gaussian elimination with partial pivoting (as in VLFeat), then back substitution; singular -> b = 0
        bool singular = false;
        for (int j = 0; j < 3 && !singular; j++) {
            float pivot = 0, pivotAbs = 0; int pivotRow = -1;
            for (int i = j; i < 3; i++) { float a = A[i + 3 * j], ab = fabs(a); if (ab > pivotAbs) { pivot = a; pivotAbs = ab; pivotRow = i; } }
            if (pivotAbs < 1e-10f) { b[0] = 0; b[1] = 0; b[2] = 0; singular = true; break; }
            int i = pivotRow;
            for (int jj = j; jj < 3; jj++) { float t = A[i + 3 * jj]; A[i + 3 * jj] = A[j + 3 * jj]; A[j + 3 * jj] = t / pivot; }
            { float t = b[j]; b[j] = b[i]; b[i] = t; b[j] /= pivot; }
            for (int ii = j + 1; ii < 3; ii++) { float xf = A[ii + 3 * j]; for (int jj = j; jj < 3; jj++) A[ii + 3 * jj] -= xf * A[j + 3 * jj]; b[ii] -= xf * b[j]; }
        }
        if (!singular) for (int i = 2; i > 0; i--) { float xf = b[i]; for (int ii = i - 1; ii >= 0; ii--) b[ii] -= xf * A[ii + 3 * i]; }
        dx = ((b[0] > 0.6f && x < w - 2) ? 1 : 0) + ((b[0] < -0.6f && x > 1) ? -1 : 0);
        dy = ((b[1] > 0.6f && y < h - 2) ? 1 : 0) + ((b[1] < -0.6f && y > 1) ? -1 : 0);
        if (dx == 0 && dy == 0) break;
    }
    float val = pt[0] + 0.5f * (Dx * b[0] + Dy * b[1] + Ds * b[2]);       // refined DoG value
    float edgeScore = (Dxx + Dyy) * (Dxx + Dyy) / (Dxx * Dyy - Dxy * Dxy);
    float xn = x + b[0], yn = y + b[1], s = d - 1, sn = s + b[2];
    bool strongPeak = fabs(val) > peakThr;
    bool notEdge = edgeScore < (edgeThr + 1) * (edgeThr + 1) / edgeThr && edgeScore >= 0;
    bool smallOffset = fabs(b[0]) < 1.5f && fabs(b[1]) < 1.5f && fabs(b[2]) < 1.5f;
    bool inside = xn >= 0 && xn <= w - 1 && yn >= 0 && yn <= h - 1 && sn >= -1 && sn <= S + 1;
    if (!(strongPeak && notEdge && smallOffset && inside)) return;
    uint k = atomic_fetch_add_explicit(count, 1u, memory_order_relaxed); if (k >= capacity) return;
    float octaveScale = exp2((float)o);                                   // octave pixel -> image pixel
    Cand c; c.ox = xn; c.oy = yn; c.osig = sigma0 * exp2(sn / S); c.s = sn; c.level = (int)s; c.o = o;
    c.x = xn * octaveScale; c.y = yn * octaveScale; c.sigma = c.osig * octaveScale;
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
    float sigmaw = 1.5f * sigma; int radius = max((int)floor(3.0f * sigmaw), 1);
    device const float* g = grad + 2 * w * h * c.level;
    float hist[36]; for (int i = 0; i < 36; i++) hist[i] = 0;
    for (int ys = max(-radius, -yi); ys <= min(radius, h - 1 - yi); ys++) for (int xs = max(-radius, -xi); xs <= min(radius, w - 1 - xi); xs++) {
        float dx = (float)(xi + xs) - x, dy = (float)(yi + ys) - y, r2 = dx * dx + dy * dy;
        if (r2 >= radius * radius + 0.6f) continue;
        float e = r2 / (2 * sigmaw * sigmaw), wgt = e > 25.0f ? 0.f : exp(-e);
        int p = 2 * ((yi + ys) * w + xi + xs); float mod = g[p], ang = g[p + 1], fbin = 36 * ang / PI2;
        int bin = (int)floor(fbin - 0.5f); float rbin = fbin - bin - 0.5f;
        hist[(bin + 36) % 36] += (1 - rbin) * mod * wgt; hist[(bin + 1) % 36] += rbin * mod * wgt;
    }
    // circular box smoothing [1 1 1] / 3, 6 times
    for (int it = 0; it < 6; it++) {
        float prev = hist[35], first = hist[0]; int i;
        for (i = 0; i < 35; i++) { float nh = (prev + hist[i] + hist[i + 1]) / 3.0f; prev = hist[i]; hist[i] = nh; }
        hist[i] = (prev + hist[i] + first) / 3.0f;
    }
    float maxh = 0; for (int i = 0; i < 36; i++) maxh = max(maxh, hist[i]);
    int numAngles = 0;
    for (int i = 0; i < 36 && numAngles < maxo; i++) {
        float h0 = hist[i], hPrev = hist[(i + 35) % 36], hNext = hist[(i + 1) % 36];
        if (h0 > 0.8f * maxh && h0 > hPrev && h0 > hNext) {
            float peakOffset = -0.5f * (hNext - hPrev) / (hNext + hPrev - 2 * h0);   // parabola fit through 3 bins
            angles[maxo * id + numAngles] = PI2 * (i + peakOffset + 0.5f) / 36; numAngles++;
        }
    }
    nang[id] = numAngles;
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
    float descr[128]; for (int i = 0; i < 128; i++) descr[i] = 0;         // [by][bx][orientation], 4×4×8
    device uchar* o = out + 128 * id;
    if (xi < 0 || xi >= w || yi < 0 || yi >= h - 1) { for (int i = 0; i < 128; i++) o[i] = 0; return; }
    float st0 = sin(angle0), ct0 = cos(angle0), binSize = 3.0f * sigma + 2.220446049250313e-16f;   // spatial bin size in pixels (magnif 3)
    int radius = (int)floor(sqrt(2.0f) * binSize * 5 / 2.0f + 0.5f);
    device const float* g = grad + 2 * w * h * c.level;
    for (int dyi = max(-radius, 1 - yi); dyi <= min(radius, h - yi - 2); dyi++) for (int dxi = max(-radius, 1 - xi); dxi <= min(radius, w - xi - 2); dxi++) {
        int p = 2 * ((yi + dyi) * w + xi + dxi); float mod = g[p], angle = g[p + 1];
        float theta = angle - angle0; while (theta > PI2) theta -= PI2; while (theta < 0) theta += PI2;
        float dx = xi + dxi - x, dy = yi + dyi - y;
        // position (in bins, rotated to the keypoint orientation) and orientation bin
        float nx = (ct0 * dx + st0 * dy) / binSize, ny = (-st0 * dx + ct0 * dy) / binSize, nt = 8 * theta / PI2;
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
    // L2 normalize, clip at 0.2, L2 normalize again, then L1-root
    float nrm = 0; for (int i = 0; i < 128; i++) nrm += descr[i] * descr[i]; nrm = sqrt(nrm) + 1.19209290e-07f;
    for (int i = 0; i < 128; i++) { descr[i] /= nrm; if (descr[i] > 0.2f) descr[i] = 0.2f; }
    nrm = 0; for (int i = 0; i < 128; i++) nrm += descr[i] * descr[i]; nrm = sqrt(nrm) + 1.19209290e-07f;
    float l1 = 0; for (int i = 0; i < 128; i++) { descr[i] /= nrm; l1 += descr[i]; }
    const int ubcOrientation[8] = {0, 7, 6, 5, 4, 3, 2, 1};             // VLFeat -> UBC orientation bin order
    for (int i = 0; i < 16; i++) for (int kk = 0; kk < 8; kk++) {
        float v = round(512.0f * sqrt(descr[8 * i + kk] / l1));
        o[8 * i + ubcOrientation[kk]] = (uchar)clamp(v, 0.f, 255.f);
    }
}
