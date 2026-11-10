
#include <metal_stdlib>
using namespace metal;
constant float NEAR = 0.02f;
constant float C0 = 0.28209479177387814f;
constant float C1 = 0.4886025119029199f;
constant float C20 = 1.0925484305920792f;
constant float C21 = -1.0925484305920792f;
constant float C22 = 0.31539156525252005f;
constant float C23 = -1.0925484305920792f;
constant float C24 = 0.5462742152960396f;
constant float C30 = -0.5900435899266435f;
constant float C31 = 2.890611442640554f;
constant float C32 = -0.4570457994644658f;
constant float C33 = 0.3731763325901154f;
constant float C34 = -0.4570457994644658f;
constant float C35 = 1.445305721320277f;
constant float C36 = -0.5900435899266435f;
constant float BLURV = 0.3f;
// cp: R (9, row-major), t (3), fx, fy, cx, cy, W, H, camera position (3)
//     indices: R 0-8, t 9-11, fx 12, fy 13, cx 14, cy 15, W 16, H 17, camera position 18-20

kernel void cull(constant float* means [[buffer(0)]], constant float* ls [[buffer(1)]], constant float* cp [[buffer(2)]],
                 device char* vis [[buffer(3)]], constant int& n [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if ((int)i >= n) return;
  float p0 = means[3 * i], p1 = means[3 * i + 1], p2 = means[3 * i + 2];
  float X = cp[0] * p0 + cp[1] * p1 + cp[2] * p2 + cp[9];
  float Y = cp[3] * p0 + cp[4] * p1 + cp[5] * p2 + cp[10];
  float Z = cp[6] * p0 + cp[7] * p1 + cp[8] * p2 + cp[11];
  float zc = max(Z, 1e-3f);
  float radius3d = 3.0f * exp(max(max(ls[3 * i], ls[3 * i + 1]), ls[3 * i + 2]));   // 3 sigma of the largest axis
  float u = cp[12] * X / zc + cp[14], v = cp[13] * Y / zc + cp[15];
  float ru = cp[12] * radius3d / zc + 2, rv = cp[13] * radius3d / zc + 2;          // screen radius in pixels (+2 px margin)
  vis[i] = (Z > NEAR) && (u + ru > 0) && (u - ru < cp[16]) && (v + rv > 0) && (v - rv < cp[17]);
}

inline void q2r(float w, float x, float y, float z, thread float* R) {
  R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
  R[3] = 2 * (x * y + w * z); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
  R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = 1 - 2 * (x * x + y * y);
}

// SH basis (in the order of the model's SH coefficients) and its derivatives w.r.t. direction
inline int shb(float x, float y, float z, int deg, thread float* b, thread float* bx, thread float* by, thread float* bz) {
  int nb = 0;
  if (deg >= 1) {
    b[0] = -C1 * y; bx[0] = 0; by[0] = -C1; bz[0] = 0;
    b[1] = C1 * z;  bx[1] = 0; by[1] = 0;   bz[1] = C1;
    b[2] = -C1 * x; bx[2] = -C1; by[2] = 0; bz[2] = 0;
    nb = 3;
  }
  if (deg >= 2) {
    float xx = x * x, yy = y * y, zz = z * z;
    b[3] = C20 * x * y; bx[3] = C20 * y; by[3] = C20 * x; bz[3] = 0;
    b[4] = C21 * y * z; bx[4] = 0; by[4] = C21 * z; bz[4] = C21 * y;
    b[5] = C22 * (2 * zz - xx - yy); bx[5] = -2 * C22 * x; by[5] = -2 * C22 * y; bz[5] = 4 * C22 * z;
    b[6] = C23 * x * z; bx[6] = C23 * z; by[6] = 0; bz[6] = C23 * x;
    b[7] = C24 * (xx - yy); bx[7] = 2 * C24 * x; by[7] = -2 * C24 * y; bz[7] = 0;
    nb = 8;
    if (deg >= 3) {
      b[8] = C30 * y * (3 * xx - yy); bx[8] = C30 * 6 * x * y; by[8] = C30 * (3 * xx - 3 * yy); bz[8] = 0;
      b[9] = C31 * x * y * z; bx[9] = C31 * y * z; by[9] = C31 * x * z; bz[9] = C31 * x * y;
      b[10] = C32 * y * (4 * zz - xx - yy); bx[10] = C32 * (-2 * x * y); by[10] = C32 * (4 * zz - xx - 3 * yy); bz[10] = C32 * 8 * y * z;
      b[11] = C33 * z * (2 * zz - 3 * xx - 3 * yy); bx[11] = C33 * (-6 * x * z); by[11] = C33 * (-6 * y * z); bz[11] = C33 * (6 * zz - 3 * xx - 3 * yy);
      b[12] = C34 * x * (4 * zz - xx - yy); bx[12] = C34 * (4 * zz - 3 * xx - yy); by[12] = C34 * (-2 * x * y); bz[12] = C34 * 8 * x * z;
      b[13] = C35 * z * (xx - yy); bx[13] = C35 * 2 * x * z; by[13] = C35 * (-2 * y * z); bz[13] = C35 * (xx - yy);
      b[14] = C36 * x * (xx - 3 * yy); bx[14] = C36 * (3 * xx - 3 * yy); by[14] = C36 * (-6 * x * y); bz[14] = 0;
      nb = 15;
    }
  }
  return nb;
}

// shared forward computations (called from both kernels)
// p: world mean, Xc: camera-space mean, zc: depth clamped to NEAR, J: 2×3 projection Jacobian at (tx, ty, zc) - Xc clamped to 1.3× the
// field of view (cxv, cyv = tx / zc, ty / zc); qn, qlen: normalized quaternion and its length; Rg: rotation; l, s: log-scales and scales;
// cov: 3D covariance; T = J·R, TC = T·cov; a, b, c: 2D covariance (+ BLURV), det its determinant; Rc = R·Rg (axes in camera space);
// imin: thinnest axis; wq[k] = exp(2·(l_min - l_k)); P = Rc·diag(wq)·Rcᵀ, Am = P·Xc (plane quadric for per-pixel depth);
// sgn: flips the normal towards the camera; d, dn: unit direction camera -> mean and its length (for SH)
struct Fw {
  float p[3], Xc[3], zc, J[6], tx, ty, cxv, cyv, qn[4], qlen, Rg[9], l[3], s[3], cov[9], T[6], TC[6], a, b, c, det, Rc[9], wq[3], P[9], Am[3], sgn, d[3], dn;
  int imin;
};

inline void fw(int g, constant float* means, constant float* ls, constant float* quats, constant float* cp, thread Fw& f) {
  constant float* R = cp;
  for (int k = 0; k < 3; k++) f.p[k] = means[3 * g + k];
  for (int r = 0; r < 3; r++) f.Xc[r] = R[3 * r] * f.p[0] + R[3 * r + 1] * f.p[1] + R[3 * r + 2] * f.p[2] + cp[9 + r];
  float fx = cp[12], fy = cp[13];
  f.zc = max(f.Xc[2], NEAR);
  float lx = 1.3f * (0.5f * cp[16] / fx), ly = 1.3f * (0.5f * cp[17] / fy);
  f.cxv = clamp(f.Xc[0] / f.zc, -lx, lx); f.cyv = clamp(f.Xc[1] / f.zc, -ly, ly);
  f.tx = f.cxv * f.zc; f.ty = f.cyv * f.zc;
  float z2 = f.zc * f.zc;
  f.J[0] = fx / f.zc; f.J[1] = 0; f.J[2] = -fx * f.tx / z2; f.J[3] = 0; f.J[4] = fy / f.zc; f.J[5] = -fy * f.ty / z2;
  float q0 = quats[4 * g], q1 = quats[4 * g + 1], q2 = quats[4 * g + 2], q3 = quats[4 * g + 3];
  f.qlen = max(sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3), 1e-12f);
  f.qn[0] = q0 / f.qlen; f.qn[1] = q1 / f.qlen; f.qn[2] = q2 / f.qlen; f.qn[3] = q3 / f.qlen;
  q2r(f.qn[0], f.qn[1], f.qn[2], f.qn[3], f.Rg);
  for (int k = 0; k < 3; k++) { f.l[k] = ls[3 * g + k]; f.s[k] = exp(f.l[k]); }
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    float sum = 0; for (int k = 0; k < 3; k++) sum += f.Rg[3 * i + k] * f.Rg[3 * j + k] * f.s[k] * f.s[k]; f.cov[3 * i + j] = sum; }
  for (int a = 0; a < 2; a++) for (int j = 0; j < 3; j++) {
    float sum = 0; for (int k = 0; k < 3; k++) sum += f.J[3 * a + k] * R[3 * k + j]; f.T[3 * a + j] = sum; }
  for (int a = 0; a < 2; a++) for (int j = 0; j < 3; j++) {
    float sum = 0; for (int k = 0; k < 3; k++) sum += f.T[3 * a + k] * f.cov[3 * k + j]; f.TC[3 * a + j] = sum; }
  float c00 = 0, c01 = 0, c11 = 0;
  for (int j = 0; j < 3; j++) { c00 += f.TC[j] * f.T[j]; c01 += f.TC[j] * f.T[3 + j]; c11 += f.TC[3 + j] * f.T[3 + j]; }
  f.a = c00 + BLURV; f.b = c01; f.c = c11 + BLURV;
  f.det = f.a * f.c - f.b * f.b;
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    float sum = 0; for (int k = 0; k < 3; k++) sum += R[3 * i + k] * f.Rg[3 * k + j]; f.Rc[3 * i + j] = sum; }
  f.imin = 0; if (f.l[1] < f.l[f.imin]) f.imin = 1; if (f.l[2] < f.l[f.imin]) f.imin = 2;
  for (int k = 0; k < 3; k++) f.wq[k] = exp(2 * (f.l[f.imin] - f.l[k]));
  for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) {
    float sum = 0; for (int k = 0; k < 3; k++) sum += f.Rc[3 * i + k] * f.wq[k] * f.Rc[3 * j + k]; f.P[3 * i + j] = sum; }
  for (int i = 0; i < 3; i++) f.Am[i] = f.P[3 * i] * f.Xc[0] + f.P[3 * i + 1] * f.Xc[1] + f.P[3 * i + 2] * f.Xc[2];
  float nd = f.Rc[f.imin] * f.Xc[0] + f.Rc[3 + f.imin] * f.Xc[1] + f.Rc[6 + f.imin] * f.Xc[2];
  f.sgn = nd > 0 ? -1.0f : 1.0f;
  float v0 = f.p[0] - cp[18], v1 = f.p[1] - cp[19], v2 = f.p[2] - cp[20];
  f.dn = max(sqrt(v0 * v0 + v1 * v1 + v2 * v2), 1e-8f);
  f.d[0] = v0 / f.dn; f.d[1] = v1 / f.dn; f.d[2] = v2 / f.dn;
}

kernel void pfwd(constant float* means [[buffer(0)]], constant float* ls [[buffer(1)]], constant float* quats [[buffer(2)]],
                 constant float* dc [[buffer(3)]], constant float* rest [[buffer(4)]], constant int* sel [[buffer(5)]],
                 constant float* cp [[buffer(6)]], constant int* ip [[buffer(7)]],
                 device float* m2 [[buffer(8)]], device float* con [[buffer(9)]], device float* rad [[buffer(10)]], device float* zo [[buffer(11)]],
                 device char* vis [[buffer(12)]], device float* pl [[buffer(13)]], device float* col [[buffer(14)]], device float* nc [[buffer(15)]],
                 device float* kd [[buffer(16)]], device float* lrx [[buffer(17)]], uint i [[thread_position_in_grid]]) {
  int n = ip[0], deg = ip[1], KR = ip[2], NPL = ip[3];
  if ((int)i >= n) return;
  int g = sel[i];
  Fw f; fw(g, means, ls, quats, cp, f);
  float det = max(f.det, 1e-12f);
  con[3 * i] = f.c / det; con[3 * i + 1] = -f.b / det; con[3 * i + 2] = f.a / det;
  float mid = 0.5f * (f.a + f.c);
  float lam = mid + sqrt(max(mid * mid - det, 0.01f));                                  // larger eigenvalue of the 2D covariance
  float r = ceil(3 * sqrt(lam));                                                        // screen radius: 3 sigma
  float u = cp[12] * f.Xc[0] / f.zc + cp[14], v = cp[13] * f.Xc[1] / f.zc + cp[15];
  m2[2 * i] = u; m2[2 * i + 1] = v; rad[i] = r; zo[i] = f.Xc[2];
  kd[i] = sqrt(f.Xc[0] * f.Xc[0] + f.Xc[1] * f.Xc[1] + f.Xc[2] * f.Xc[2]);            // sort key: radial distance from the camera
  vis[i] = (f.Xc[2] > NEAR) && (u + r > 0) && (u - r < cp[16]) && (v + r > 0) && (v - r < cp[17]);
  device float* q = pl + NPL * i;                      // pl row: upper triangle of P (6), Am (3), camera z, [thinnest scale]
  q[0] = f.P[0]; q[1] = f.P[1]; q[2] = f.P[2]; q[3] = f.P[4]; q[4] = f.P[5]; q[5] = f.P[8];
  q[6] = f.Am[0]; q[7] = f.Am[1]; q[8] = f.Am[2]; q[9] = f.Xc[2];
  if (NPL == 11) q[10] = exp(f.l[f.imin]);
  for (int k = 0; k < 3; k++) nc[3 * i + k] = f.sgn * f.Rc[3 * k + f.imin];
  // needle penalty: ½ log(σ_r² / σ_p²), σ_r = extent along the ray, σ_p² = (tr Σ - σ_r²) / 2
  float sr2 = 0, tr = 0;
  for (int k = 0; k < 3; k++) {
    float lc = f.Rg[k] * f.d[0] + f.Rg[3 + k] * f.d[1] + f.Rg[6 + k] * f.d[2], s2 = f.s[k] * f.s[k];
    sr2 += s2 * lc * lc; tr += s2; }
  lrx[i] = 0.5f * (log(max(sr2, 1e-12f)) - log(max(0.5f * (tr - sr2), 1e-12f)));
  float b[15], bx[15], by[15], bz[15];
  int nb = shb(f.d[0], f.d[1], f.d[2], deg, b, bx, by, bz);
  for (int ch = 0; ch < 3; ch++) {
    float c = C0 * dc[3 * g + ch];
    for (int k = 0; k < nb; k++) c += b[k] * rest[(g * KR + k) * 3 + ch];
    col[3 * i + ch] = max(c + 0.5f, 0.0f);
  }
}

// pbwd writes gradients at the gaussian's row g; with PBWD_COMPACT defined it is compiled as pbwd_c, writing at row i (i-th visible)
#ifdef PBWD_COMPACT
#define PBWD pbwd_c
#define PBWD_ROW i
#else
#define PBWD pbwd
#define PBWD_ROW g
#endif
kernel void PBWD(constant float* means [[buffer(0)]], constant float* ls [[buffer(1)]], constant float* quats [[buffer(2)]],
                 constant float* dc [[buffer(3)]], constant float* rest [[buffer(4)]], constant int* sel [[buffer(5)]],
                 constant float* cp [[buffer(6)]], constant int* ip [[buffer(7)]],
                 constant float* gm2 [[buffer(8)]], constant float* gcon [[buffer(9)]], constant float* gzo [[buffer(10)]],
                 constant float* gpl [[buffer(11)]], constant float* gcol [[buffer(12)]], constant float* gnc [[buffer(13)]],
                 device float* dmeans [[buffer(14)]], device float* dls [[buffer(15)]], device float* dquats [[buffer(16)]],
                 device float* ddc [[buffer(17)]], device float* drest [[buffer(18)]], constant float* glrx [[buffer(19)]],
                 uint i [[thread_position_in_grid]]) {
  int n = ip[0], deg = ip[1], KR = ip[2], NPL = ip[3];
  if ((int)i >= n) return;
  int g = sel[i];
  constant float* R = cp;
  float fx = cp[12], fy = cp[13];
  Fw f; fw(g, means, ls, quats, cp, f);
  float gX[3] = {0, 0, 0}, gzc = 0, gRg[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, gRc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0}, gl[3] = {0, 0, 0};
  float zc2 = f.zc * f.zc;
  // gradients: gX = dL/dXc, gzc = dL/dzc, gRg / gRc = dL/dRg / dL/dRc, gl = dL/d(log-scales)
  // means2d
  float gu = gm2[2 * i], gv = gm2[2 * i + 1];
  gX[0] += gu * fx / f.zc; gX[1] += gv * fy / f.zc; gzc -= (gu * fx * f.Xc[0] + gv * fy * f.Xc[1]) / zc2;
  gX[2] += gzo[i];
  // conic -> a, b, c
  float g0 = gcon[3 * i], g1 = gcon[3 * i + 1], g2 = gcon[3 * i + 2];
  float det = max(f.det, 1e-12f), inv = 1.0f / det;
  float gdet = (f.det >= 1e-12f) ? -(g0 * f.c - g1 * f.b + g2 * f.a) * inv * inv : 0.0f;
  float ga = g2 * inv + gdet * f.c, gb = -g1 * inv - 2 * gdet * f.b, gc = g0 * inv + gdet * f.a;
  float Gs[4] = {ga, 0.5f * gb, 0.5f * gb, gc};
  // c2 = T cov Tᵀ: dT = 2 Gs T cov, dcov = Tᵀ Gs T
  float gT[6];
  for (int a = 0; a < 2; a++) for (int j = 0; j < 3; j++) gT[3 * a + j] = 2 * (Gs[2 * a] * f.TC[j] + Gs[2 * a + 1] * f.TC[3 + j]);
  float Gcov[9];
  for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) {
    float sum = 0; for (int a = 0; a < 2; a++) for (int b2 = 0; b2 < 2; b2++) sum += f.T[3 * a + p] * Gs[2 * a + b2] * f.T[3 * b2 + q];
    Gcov[3 * p + q] = sum; }
  // T = J R: dJ = dT Rᵀ
  float gJ[6];
  for (int a = 0; a < 2; a++) for (int k = 0; k < 3; k++) {
    float sum = 0; for (int j = 0; j < 3; j++) sum += gT[3 * a + j] * R[3 * k + j]; gJ[3 * a + k] = sum; }
  gzc += -gJ[0] * fx / zc2 - gJ[4] * fy / zc2;
  float gtx = -gJ[2] * fx / zc2, gty = -gJ[5] * fy / zc2;
  gzc += 2 * gJ[2] * fx * f.tx / (zc2 * f.zc) + 2 * gJ[5] * fy * f.ty / (zc2 * f.zc);
  float lx = 1.3f * (0.5f * cp[16] / fx), ly = 1.3f * (0.5f * cp[17] / fy);
  float rx = f.Xc[0] / f.zc, ry = f.Xc[1] / f.zc;
  float mx = (rx >= -lx && rx <= lx) ? 1.0f : 0.0f, my = (ry >= -ly && ry <= ly) ? 1.0f : 0.0f;
  gX[0] += gtx * mx; gzc += gtx * (f.cxv - mx * rx);
  gX[1] += gty * my; gzc += gty * (f.cyv - my * ry);
  // cov = Rg S² Rgᵀ
  for (int p = 0; p < 3; p++) for (int k = 0; k < 3; k++) {
    float GcovRg = 0; for (int j = 0; j < 3; j++) GcovRg += Gcov[3 * p + j] * f.Rg[3 * j + k];
    float s2 = f.s[k] * f.s[k];
    gRg[3 * p + k] += 2 * GcovRg * s2;
    gl[k] += 2 * s2 * f.Rg[3 * p + k] * GcovRg;
  }
  // plane: P = Rc W Rcᵀ, Am = P Xc
  constant float* gq = gpl + NPL * i;
  float GP[9] = {gq[0], gq[1], gq[2], 0, gq[3], gq[4], 0, 0, gq[5]};
  float gAm[3] = {gq[6], gq[7], gq[8]};
  for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) GP[3 * p + q] += gAm[p] * f.Xc[q];
  for (int q = 0; q < 3; q++) gX[q] += f.P[q] * gAm[0] + f.P[3 + q] * gAm[1] + f.P[6 + q] * gAm[2];
  gX[2] += gq[9];
  for (int p = 0; p < 3; p++) for (int k = 0; k < 3; k++) {
    float sum = 0; for (int j = 0; j < 3; j++) sum += (GP[3 * p + j] + GP[3 * j + p]) * f.Rc[3 * j + k];
    gRc[3 * p + k] += sum * f.wq[k]; }
  int im = f.imin;
  for (int k = 0; k < 3; k++) {
    if (k == im) continue;
    float gw = 0; for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) gw += f.Rc[3 * p + k] * GP[3 * p + q] * f.Rc[3 * q + k];
    gl[k] -= 2 * f.wq[k] * gw; gl[im] += 2 * f.wq[k] * gw;
  }
  if (NPL == 11) gl[im] += gq[10] * exp(f.l[im]);
  // normal
  for (int p = 0; p < 3; p++) gRc[3 * p + im] += f.sgn * gnc[3 * i + p];
  // Rc = R Rg
  for (int k = 0; k < 3; k++) for (int j = 0; j < 3; j++) {
    float sum = 0; for (int p = 0; p < 3; p++) sum += R[3 * p + k] * gRc[3 * p + j]; gRg[3 * k + j] += sum; }
  // zc -> z
  if (f.Xc[2] >= NEAR) gX[2] += gzc;
  // Xc = R p + t
  float gp[3];
  for (int j = 0; j < 3; j++) gp[j] = R[j] * gX[0] + R[3 + j] * gX[1] + R[6 + j] * gX[2];
  // needle penalty
  float gdx[3] = {0, 0, 0};
  float glr = glrx[i];
  if (glr != 0) {
    float lc[3], s2[3], sr2 = 0, tr = 0;
    for (int k = 0; k < 3; k++) {
      lc[k] = f.Rg[k] * f.d[0] + f.Rg[3 + k] * f.d[1] + f.Rg[6 + k] * f.d[2]; s2[k] = f.s[k] * f.s[k];
      sr2 += s2[k] * lc[k] * lc[k]; tr += s2[k]; }
    float spr = 0.5f * (tr - sr2), sp2 = max(spr, 1e-12f);
    float gsp2 = (spr >= 1e-12f) ? -0.5f / sp2 : 0.0f;
    float gsr2 = ((sr2 >= 1e-12f) ? 0.5f / sr2 : 0.0f) - 0.5f * gsp2, gtr = 0.5f * gsp2;
    gsr2 *= glr; gtr *= glr;
    for (int k = 0; k < 3; k++) {
      float gs2 = gsr2 * lc[k] * lc[k] + gtr, glc = gsr2 * 2 * s2[k] * lc[k];
      gl[k] += 2 * s2[k] * gs2;
      for (int p = 0; p < 3; p++) { gRg[3 * p + k] += glc * f.d[p]; gdx[p] += f.Rg[3 * p + k] * glc; }
    }
  }
  // quaternion
  float w = f.qn[0], x = f.qn[1], y = f.qn[2], z = f.qn[3];
  float G[9]; for (int k = 0; k < 9; k++) G[k] = gRg[k];
  float gqn[4];
  gqn[0] = 2 * (-z * G[1] + y * G[2] + z * G[3] - x * G[5] - y * G[6] + x * G[7]);
  gqn[1] = 2 * (y * G[1] + z * G[2] + y * G[3] - 2 * x * G[4] - w * G[5] + z * G[6] + w * G[7] - 2 * x * G[8]);
  gqn[2] = 2 * (-2 * y * G[0] + x * G[1] + w * G[2] + x * G[3] + z * G[5] - w * G[6] + z * G[7] - 2 * y * G[8]);
  gqn[3] = 2 * (-2 * z * G[0] - w * G[1] + x * G[2] + w * G[3] - 2 * z * G[4] + y * G[5] + x * G[6] + y * G[7]);
  float dq = gqn[0] * w + gqn[1] * x + gqn[2] * y + gqn[3] * z;
  for (int k = 0; k < 4; k++) dquats[4 * PBWD_ROW + k] = (gqn[k] - f.qn[k] * dq) / f.qlen;
  // SH color
  float b[15], bx[15], by[15], bz[15];
  int nb = shb(f.d[0], f.d[1], f.d[2], deg, b, bx, by, bz);
  float graw[3];
  for (int ch = 0; ch < 3; ch++) {
    float c = C0 * dc[3 * g + ch];
    for (int k = 0; k < nb; k++) c += b[k] * rest[(g * KR + k) * 3 + ch];
    graw[ch] = (c + 0.5f >= 0) ? gcol[3 * i + ch] : 0.0f;
    ddc[3 * PBWD_ROW + ch] = C0 * graw[ch];
  }
  float gd[3] = {gdx[0], gdx[1], gdx[2]};
  for (int k = 0; k < nb; k++) {
    float rg = 0;
    for (int ch = 0; ch < 3; ch++) { float rv = rest[(g * KR + k) * 3 + ch]; rg += rv * graw[ch]; drest[(PBWD_ROW * KR + k) * 3 + ch] = b[k] * graw[ch]; }
    gd[0] += bx[k] * rg; gd[1] += by[k] * rg; gd[2] += bz[k] * rg;
  }
  float dd = gd[0] * f.d[0] + gd[1] * f.d[1] + gd[2] * f.d[2];
  float vlen = sqrt((f.p[0] - cp[18]) * (f.p[0] - cp[18]) + (f.p[1] - cp[19]) * (f.p[1] - cp[19]) + (f.p[2] - cp[20]) * (f.p[2] - cp[20]));
  for (int k = 0; k < 3; k++) gp[k] += (vlen >= 1e-8f) ? (gd[k] - f.d[k] * dd) / f.dn : gd[k] / f.dn;
  for (int k = 0; k < 3; k++) { dmeans[3 * PBWD_ROW + k] = gp[k]; dls[3 * PBWD_ROW + k] = gl[k]; }
}
