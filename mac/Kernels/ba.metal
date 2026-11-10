#include <metal_stdlib>
using namespace metal;
struct Par { uint nObs, nPt, nCam; float delta, mu; uint rotFixed, huber, jac; };
constant uint JS = 30;                                                    // per observation: Jc 2×6 | Jp 2×3 | Ji 2×6
inline uint ut(uint m, uint n) { return m * 6 - m * (m - 1) / 2 + (n - m); }   // upper triangle 6×6 (m <= n) -> 0..20

// Observation: residual, Huber weight, cost, Jacobians (OPENCV projection as in COLMAP: x, y = X/Z, distortion, f, principal point).
kernel void lin(device const float* cam [[buffer(0)]], device const float* X [[buffer(1)]], constant float* K [[buffer(2)]],
                device const uint* oc [[buffer(3)]], device const uint* op [[buffer(4)]], device const float2* ox [[buffer(5)]],
                device float2* R [[buffer(6)]], device float* W [[buffer(7)]], device float* J [[buffer(8)]],
                device float* cost [[buffer(9)]], constant Par& P [[buffer(10)]], uint i [[thread_position_in_grid]]) {
    if (i >= P.nObs) return;
    device const float* c = cam + 12 * oc[i]; const uint p = op[i];
    const float3 Xw = float3(X[3 * p], X[3 * p + 1], X[3 * p + 2]);
    const float3 q = float3(c[0] * Xw.x + c[1] * Xw.y + c[2] * Xw.z, c[3] * Xw.x + c[4] * Xw.y + c[5] * Xw.z, c[6] * Xw.x + c[7] * Xw.y + c[8] * Xw.z);
    const float3 Xc = q + float3(c[9], c[10], c[11]);
    device float* j = J + (ulong)JS * i;
    if (Xc.z < 1e-6f) { R[i] = float2(0); W[i] = 0; cost[i] = 0; if (P.jac) for (uint k = 0; k < JS; k++) j[k] = 0; return; }
    const float fx = K[0], fy = K[1], cx = K[2], cy = K[3], k1 = K[4], k2 = K[5], p1 = K[6], p2 = K[7];
    const float invZ = 1 / Xc.z, x = Xc.x * invZ, y = Xc.y * invZ, r2 = x * x + y * y, rad = 1 + k1 * r2 + k2 * r2 * r2;
    const float xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y;   // distorted
    const float2 r = float2(fx * xd + cx, fy * yd + cy) - ox[i];
    float sqErr = dot(r, r), w = 1, rho = sqErr;
    if (P.huber && sqErr > P.delta * P.delta) { float n = sqrt(sqErr); w = P.delta / n; rho = 2 * P.delta * n - P.delta * P.delta; }
    R[i] = r; W[i] = w; cost[i] = 0.5f * rho;
    if (!P.jac) return;
    const float dRad = k1 + 2 * k2 * r2;                                  // d(rad)/d(r2)
    // a = d(u, v)/d(x, y) (2×2), then A = a · d(x, y)/d(Xc) (2×3)
    const float a11 = fx * (rad + 2 * x * x * dRad + 2 * p1 * y + 6 * p2 * x), a12 = fx * (2 * x * y * dRad + 2 * p1 * x + 2 * p2 * y);
    const float a21 = fy * (2 * x * y * dRad + 2 * p1 * x + 2 * p2 * y), a22 = fy * (rad + 2 * y * y * dRad + 6 * p1 * y + 2 * p2 * x);
    const float A[6] = {a11 * invZ, a12 * invZ, -(a11 * x + a12 * y) * invZ, a21 * invZ, a22 * invZ, -(a21 * x + a22 * y) * invZ};   // d(u, v)/d(Xc)
    for (uint k = 0; k < 2; k++) {
        const float b0 = A[3 * k], b1 = A[3 * k + 1], b2 = A[3 * k + 2];
        j[6 * k + 0] = P.rotFixed ? 0 : (-b1 * q.z + b2 * q.y);          // left-multiplied rotation: dXc/dω = -[q]×
        j[6 * k + 1] = P.rotFixed ? 0 : (b0 * q.z - b2 * q.x);
        j[6 * k + 2] = P.rotFixed ? 0 : (-b0 * q.y + b1 * q.x);
        j[6 * k + 3] = b0; j[6 * k + 4] = b1; j[6 * k + 5] = b2;
        for (uint m = 0; m < 3; m++) j[12 + 3 * k + m] = b0 * c[m] + b1 * c[3 + m] + b2 * c[6 + m];   // point: A R
    }
    // lens Jacobian, columns: fx, fy, k1, k2, p1, p2
    j[18] = xd; j[19] = 0; j[20] = fx * x * r2; j[21] = fx * x * r2 * r2; j[22] = fx * 2 * x * y; j[23] = fx * (r2 + 2 * x * x);
    j[24] = 0; j[25] = yd; j[26] = fy * y * r2; j[27] = fy * y * r2 * r2; j[28] = fy * (r2 + 2 * y * y); j[29] = fy * 2 * x * y;
}

// Predicted cost decrease (IRLS model): ½ w (|r|² - |r + JΔ|²) per observation.
kernel void mdl(device const float2* R [[buffer(0)]], device const float* W [[buffer(1)]], device const float* J [[buffer(2)]],
                device const uint* oc [[buffer(3)]], device const uint* op [[buffer(4)]], device const float* x [[buffer(5)]],
                device const float* dp [[buffer(6)]], device float* out [[buffer(7)]], constant Par& P [[buffer(8)]],
                uint i [[thread_position_in_grid]]) {
    if (i >= P.nObs) return;
    const float w = W[i]; if (w == 0) { out[i] = 0; return; }
    device const float* j = J + (ulong)JS * i; device const float* camStep = x + 6 * oc[i]; device const float* lensStep = x + 6 * P.nCam;
    device const float* ptStep = dp + 3 * op[i]; const float2 r = R[i]; float newSq = 0;   // newSq = |r + JΔ|²
    for (uint k = 0; k < 2; k++) {
        float u = k == 0 ? r.x : r.y;
        for (uint m = 0; m < 6; m++) u += j[6 * k + m] * camStep[m] + j[18 + 6 * k + m] * lensStep[m];
        u += j[12 + 3 * k] * ptStep[0] + j[13 + 3 * k] * ptStep[1] + j[14 + 3 * k] * ptStep[2];
        newSq += u * u;
    }
    out[i] = 0.5f * w * (dot(r, r) - newSq);
}
