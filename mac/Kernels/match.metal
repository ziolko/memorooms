#include <metal_stdlib>
using namespace metal;
// start and count of descriptors A, B; start of A row results (na) and partial B column results (A tiles × nb)
struct Pair { uint a, na, b, nb, out, part; };
// Best (index, product) and second product. Order as in COLMAP: indices ascending, replacement only on strict >,
// a tie with the best pushes it to second place (the ratio test then rejects). Merging two results: tie -> smaller index.
struct T2 { float b, s; int i; };                                         // best product, second product, index of best
inline void take(thread T2& t, float v, int i) { if (v > t.b) { t.s = t.b; t.b = v; t.i = i; } else if (v > t.s) t.s = v; }
inline T2 merge(T2 x, T2 y) {
    if (y.i >= 0 && (y.b > x.b || (y.b == x.b && (x.i < 0 || y.i < x.i)))) return T2{y.b, max(x.b, y.s), y.i};
    return T2{x.b, max(x.s, y.b), x.i};
}
inline T2 shuf(T2 t, ushort m) { return T2{simd_shuffle_xor(t.b, m), simd_shuffle_xor(t.s, m), simd_shuffle_xor(t.i, m)}; }

// Group: 64 rows of A (uchar4 -> half in threadgroup memory, then in registers: 8 per SIMD group) against all of B in tiles of 32 columns
// loaded into threadgroup memory. Each tile of products serves both directions: A rows collect their best columns, B columns
// the best rows of this group (a partial result, merged in top2c). Rows/columns beyond the image (zeros) are skipped.
kernel void top2(device const uchar4* D [[buffer(0)]], device const Pair* P [[buffer(1)]], device int* oi [[buffer(2)]],
                 device float2* od [[buffer(3)]], device int* pi [[buffer(4)]], device float2* pd [[buffer(5)]],
                 uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
    const Pair p = P[g.y]; const uint r0 = g.x * 64; if (r0 >= p.na) return;
    threadgroup half S[8][8 * 128], B[32 * 128];                          // S: A rows during loading, then products (float)
    threadgroup float* C = (threadgroup float*)&S[sg][0];
    for (uint i = l; i < 8 * 32; i += 32) {
        uint r = r0 + sg * 8 + i / 32; uchar4 v = r < p.na ? D[(ulong)(p.a + r) * 32 + i % 32] : uchar4(0);
        S[sg][i * 4] = v.x; S[sg][i * 4 + 1] = v.y; S[sg][i * 4 + 2] = v.z; S[sg][i * 4 + 3] = v.w;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 a[16];
    for (uint k = 0; k < 16; k++) simdgroup_load(a[k], &S[sg][k * 8], 128);
    // row direction: lane l scans row myRow (of this SIMD group's 8) over tile columns rowColBegin..+8 (4 lanes per row);
    // column direction: thread t scans tile column myCol over the 8 rows of SIMD group colGroup (8 threads per column)
    T2 row = {0, 0, -1}; const uint myRow = l / 4, rowColBegin = (l % 4) * 8, myCol = t / 8, colGroup = t % 8;
    for (uint c0 = 0; c0 < p.nb; c0 += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = t; i < 32 * 32; i += 256) {
            uint r = c0 + i / 32; uchar4 v = r < p.nb ? D[(ulong)(p.b + r) * 32 + i % 32] : uchar4(0);
            B[i * 4] = v.x; B[i * 4 + 1] = v.y; B[i * 4 + 2] = v.z; B[i * 4 + 3] = v.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc[4];
        for (uint j = 0; j < 4; j++) acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (uint k = 0; k < 16; k++)
            for (uint j = 0; j < 4; j++) {
                simdgroup_half8x8 b; simdgroup_load(b, B + j * 8 * 128 + k * 8, 128, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[j], a[k], b, acc[j]);
            }
        for (uint j = 0; j < 4; j++) simdgroup_store(acc[j], C + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = rowColBegin; c < rowColBegin + 8; c++) take(row, C[myRow * 32 + c], int(c0 + c));
        // column myCol: 8 threads, each 8 rows of SIMD group colGroup (ascending), merged via xor 1, 2, 4
        threadgroup const float* Cs = (threadgroup const float*)&S[colGroup][0];
        T2 col = {0, 0, -1};
        for (uint r = 0; r < 8; r++) take(col, Cs[r * 32 + myCol], int(r0 + colGroup * 8 + r));
        for (ushort m = 1; m <= 4; m <<= 1) col = merge(col, shuf(col, m));
        if (colGroup == 0 && c0 + myCol < p.nb) { ulong o = p.part + (ulong)g.x * p.nb + c0 + myCol; pi[o] = col.i; pd[o] = float2(col.b, col.s); }
    }
    for (ushort m = 1; m <= 2; m <<= 1) row = merge(row, shuf(row, m));   // 4 threads of a row
    const uint r = r0 + sg * 8 + myRow;
    if (l % 4 == 0 && r < p.na) { oi[p.out + r] = row.i; od[p.out + r] = float2(row.b, row.s); }
}

// B columns: merging partial results of A tiles in order (ascending rows) -> result of the B -> A direction after the A rows.
kernel void top2c(device const Pair* P [[buffer(0)]], device int* oi [[buffer(1)]], device float2* od [[buffer(2)]],
                  device const int* pi [[buffer(3)]], device const float2* pd [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const Pair p = P[g.y]; const uint c = g.x; if (c >= p.nb) return;
    T2 t = {0, 0, -1};
    for (uint k = 0; k * 64 < p.na; k++) { ulong o = p.part + (ulong)k * p.nb + c; t = merge(t, T2{pd[o].x, pd[o].y, pi[o]}); }
    oi[p.out + p.na + c] = t.i; od[p.out + p.na + c] = float2(t.b, t.s);
}
