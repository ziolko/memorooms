#include <metal_stdlib>
using namespace metal;
struct Par { uint nObs, nPt, nCam, fixedObs; float delta, mu; uint jac; };
constant uint JS = 12;                                                    // per observation: B 6 | e 3 | a | ws² | w

// Observation: d = X - c, r = v - s d, Huber weight; with jac: after scale elimination B = w s² (I - w d dᵀ / a), e = w s (r - w d (dᵀr) / a),
// a = w |d|² (+ damping); fixed scale: B = w s² I, e = w s r.
kernel void glin(device const float* C [[buffer(0)]], device const float* X [[buffer(1)]], device const float* S [[buffer(2)]],
                 device const uint* obsCam [[buffer(3)]], device const uint* obsPt [[buffer(4)]], device const float* V [[buffer(5)]],
                 device float* J [[buffer(6)]], device float* cost [[buffer(7)]], constant Par& P [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    if (i >= P.nObs) return;
    const uint c = obsCam[i], p = obsPt[i];
    const float3 d = float3(X[3 * p], X[3 * p + 1], X[3 * p + 2]) - float3(C[3 * c], C[3 * c + 1], C[3 * c + 2]);
    const float s = S[i]; const float3 r = float3(V[3 * i], V[3 * i + 1], V[3 * i + 2]) - s * d;
    const float r2 = dot(r, r); float w = 1, rho = r2;                       // Huber: weight w, loss rho
    if (r2 > P.delta * P.delta) { const float n = sqrt(r2); w = P.delta / n; rho = 2 * P.delta * n - P.delta * P.delta; }
    cost[i] = 0.5f * rho;
    if (!P.jac) return;
    device float* j = J + JS * i;
    const float d2 = dot(d, d), ws2 = w * s * s;
    if (i == P.fixedObs) {
        j[0] = ws2; j[1] = 0; j[2] = 0; j[3] = ws2; j[4] = 0; j[5] = ws2;
        j[6] = w * s * r.x; j[7] = w * s * r.y; j[8] = w * s * r.z; j[9] = 0;
    } else {
        const float a = w * d2 + P.mu * clamp(w * d2, 1e-6f, 1e32f), wOverA = w / a, dr = dot(d, r);
        j[0] = ws2 * (1 - wOverA * d.x * d.x); j[1] = -ws2 * wOverA * d.x * d.y; j[2] = -ws2 * wOverA * d.x * d.z;
        j[3] = ws2 * (1 - wOverA * d.y * d.y); j[4] = -ws2 * wOverA * d.y * d.z; j[5] = ws2 * (1 - wOverA * d.z * d.z);
        const float3 e = w * s * (r - wOverA * d * dr);
        j[6] = e.x; j[7] = e.y; j[8] = e.z; j[9] = a;
    }
    j[10] = ws2; j[11] = w;
}

// Scale step δs = w (dᵀr + s dᵀ(δc - δX)) / a and predicted decrease ½ w (|r|² - |r + s (δc - δX) - d δs|²).
kernel void gds(device const float* C [[buffer(0)]], device const float* X [[buffer(1)]], device const float* S [[buffer(2)]],
                device const uint* obsCam [[buffer(3)]], device const uint* obsPt [[buffer(4)]], device const float* V [[buffer(5)]],
                device const float* J [[buffer(6)]], device const float* dc [[buffer(7)]], device const float* dX [[buffer(8)]],
                device float* ds [[buffer(9)]], device float* pred [[buffer(10)]], constant Par& P [[buffer(11)]], uint i [[thread_position_in_grid]]) {
    if (i >= P.nObs) return;
    const uint c = obsCam[i], p = obsPt[i];
    const float3 d = float3(X[3 * p], X[3 * p + 1], X[3 * p + 2]) - float3(C[3 * c], C[3 * c + 1], C[3 * c + 2]);
    const float s = S[i]; const float3 r = float3(V[3 * i], V[3 * i + 1], V[3 * i + 2]) - s * d;
    device const float* j = J + JS * i; const float w = j[11];
    const float3 dcMinusDX = float3(dc[3 * c], dc[3 * c + 1], dc[3 * c + 2]) - float3(dX[3 * p], dX[3 * p + 1], dX[3 * p + 2]);
    const float dScale = i == P.fixedObs ? 0 : w * (dot(d, r) + s * dot(d, dcMinusDX)) / j[9];
    ds[i] = dScale;
    const float3 rn = r + s * dcMinusDX - d * dScale;
    pred[i] = 0.5f * w * (dot(r, r) - dot(rn, rn));
}
