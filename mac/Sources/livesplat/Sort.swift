// Gaussian-to-tile assignment and sorting on the GPU: key = (tile << 32) | bits of the distance
// from the camera (positive float as int: same ordering), radix sort (LSD radix, 8 bits per pass, stable): in each block of
// 1024 keys one SIMD group walks the keys in order (rank within the SIMD group from a ballot over the digit bits), block histograms,
// digit offsets (digit, block) ordered by digit, then by block. Result: gaussian indices in order, starts and counts per tile.
import Foundation
import Metal

enum TileSort {
    static let BLOCK = 1024
    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    // inclusive tile range [x0, x1] × [y0, y1] covered by the square of radius r around screen point (u, v)
    inline void tile_rect(float u, float v, float r, int tw, int th, thread int& x0, thread int& x1, thread int& y0, thread int& y1) {
        x0 = clamp(int(floor((u - r) / 16)), 0, tw - 1); x1 = clamp(int(floor((u + r) / 16)), 0, tw - 1);
        y0 = clamp(int(floor((v - r) / 16)), 0, th - 1); y1 = clamp(int(floor((v + r) / 16)), 0, th - 1);
    }
    // number of tiles in the radius rectangle (0 for invisible ones)
    kernel void tile_count(device const float* m2 [[buffer(0)]], device const float* rad [[buffer(1)]], device const char* vis [[buffer(2)]],
                           device uint* cnt [[buffer(3)]], constant int& tw [[buffer(4)]], constant int& th [[buffer(5)]], constant int& n [[buffer(6)]],
                           uint i [[thread_position_in_grid]]) {
        if ((int)i >= n) return;
        if (!vis[i]) { cnt[i] = 0; return; }
        int x0, x1, y0, y1; tile_rect(m2[2 * i], m2[2 * i + 1], rad[i], tw, th, x0, x1, y0, y1);
        cnt[i] = uint((x1 - x0 + 1) * (y1 - y0 + 1));
    }
    kernel void tile_emit(device const float* m2 [[buffer(0)]], device const float* rad [[buffer(1)]], device const char* vis [[buffer(2)]],
                          device const float* kd [[buffer(3)]], device const uint* off [[buffer(4)]], device ulong* keys [[buffer(5)]],
                          device uint* vals [[buffer(6)]], constant int& tw [[buffer(7)]], constant int& th [[buffer(8)]], constant int& n [[buffer(9)]],
                          uint i [[thread_position_in_grid]]) {
        if ((int)i >= n || !vis[i]) return;
        int x0, x1, y0, y1; tile_rect(m2[2 * i], m2[2 * i + 1], rad[i], tw, th, x0, x1, y0, y1);
        ulong distBits = ulong(as_type<uint>(max(kd[i], 1e-6f)));
        uint o = off[i];                                                       // first output slot of this gaussian
        for (int ty = y0; ty <= y1; ty++) for (int tx = x0; tx <= x1; tx++) { keys[o] = (ulong(ty * tw + tx) << 32) | distBits; vals[o] = i; o++; }
    }
    // exclusive scan in a single group (n up to a few million: loop over chunks of 1024)
    kernel void scan_excl(device const uint* a [[buffer(0)]], device uint* o [[buffer(1)]], constant int& n [[buffer(2)]], device uint* total [[buffer(3)]],
                          uint t [[thread_position_in_threadgroup]], uint s [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
        // simdOffset[s]: first the total of SIMD group s in this chunk, then (after the scan) the sum of all SIMD groups before s
        threadgroup uint simdOffset[32]; threadgroup uint carry; if (t == 0) carry = 0;   // carry: sum of all previous chunks
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int base = 0; base < n; base += 1024) {
            int i = base + int(t); uint x = i < n ? a[i] : 0;
            uint prefixInSimd = simd_prefix_exclusive_sum(x), simdTotal = simd_sum(x);
            if (l == 0) simdOffset[s] = simdTotal;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s == 0) { uint p = simdOffset[l]; uint pe = simd_prefix_exclusive_sum(p); simdOffset[l] = pe; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (i < n) o[i] = carry + simdOffset[s] + prefixInSimd;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 1023) carry += simdOffset[s] + prefixInSimd + x;               // the last thread knows the chunk total
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0) total[0] = carry;
    }
    // block digit histogram: hist[digit * nb + block]
    kernel void rs_hist(device const ulong* keys [[buffer(0)]], device uint* hist [[buffer(1)]], constant int& n [[buffer(2)]], constant int& shift [[buffer(3)]],
                        constant int& nb [[buffer(4)]], uint b [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
        threadgroup atomic_uint h[256];
        for (int d = int(t); d < 256; d += 256) atomic_store_explicit(&h[d], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 4; k++) { int i = int(b) * 1024 + k * 256 + int(t); if (i < n) atomic_fetch_add_explicit(&h[(keys[i] >> shift) & 255], 1, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hist[t * nb + b] = atomic_load_explicit(&h[t], memory_order_relaxed);
    }
    // stable scatter: one SIMD group per block, keys in order
    kernel void rs_scatter(device const ulong* keys [[buffer(0)]], device const uint* vals [[buffer(1)]], device ulong* ko [[buffer(2)]], device uint* vo [[buffer(3)]],
                           device const uint* offs [[buffer(4)]], constant int& n [[buffer(5)]], constant int& shift [[buffer(6)]], constant int& nb [[buffer(7)]],
                           uint b [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
        threadgroup uint base[256];                                            // next output position for each digit
        for (int d = int(l); d < 256; d += 32) base[d] = offs[d * nb + b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 32; k++) {
            int i = int(b) * 1024 + k * 32 + int(l); bool ok = i < n;
            ulong key = ok ? keys[i] : 0; uint d = uint((key >> shift) & 255);
            // sameDigit: bit mask of the lanes (with valid keys) whose digit equals this lane's digit
            simd_vote::vote_t sameDigit = (simd_vote::vote_t)simd_ballot(ok);
            for (int bit = 0; bit < 8; bit++) {
                bool bitSet = (d >> bit) & 1; simd_vote::vote_t lanesWithBit = (simd_vote::vote_t)simd_ballot(bitSet);
                sameDigit &= bitSet ? lanesWithBit : ~lanesWithBit;
            }
            uint sameDigitBefore = popcount(uint(sameDigit & ((simd_vote::vote_t(1) << l) - 1)));   // lanes below this one with the same digit
            uint rank = base[d] + sameDigitBefore;
            if (ok) { ko[rank] = key; vo[rank] = vals[i]; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            bool leader = ok && sameDigitBefore == 0;
            if (leader) base[d] += popcount(uint(sameDigit));
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // tile entry starts and counts from the sorted keys
    kernel void tile_ranges(device const ulong* keys [[buffer(0)]], device uint* starts [[buffer(1)]], device uint* counts [[buffer(2)]], constant int& n [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
        if ((int)i >= n) return;
        uint t = uint(keys[i] >> 32);
        if (i == 0 || uint(keys[i - 1] >> 32) != t) starts[t] = i;
        if ((int)i == n - 1 || uint(keys[i + 1] >> 32) != t) counts[t] = i + 1;          // end for now; count in tile_len
    }
    kernel void tile_len(device const uint* starts [[buffer(0)]], device uint* counts [[buffer(1)]], constant int& nt [[buffer(2)]], uint t [[thread_position_in_grid]]) {
        if ((int)t < nt && counts[t] > 0) counts[t] -= starts[t];
    }
    """
    static var loaded = false
    static var pool = [String: MTLBuffer]()
    static func buf(_ name: String, _ bytes: Int) -> MTLBuffer {                // reusable buffers (grow when needed)
        if let b = pool[name], b.length >= bytes { return b }
        let b = GPU.shared.zeros(max(bytes, 4)); pool[name] = b; return b
    }
    static func load() throws { if !loaded { try GPU.shared.load(src); loaded = true } }

    /// m2, rad, vis, kd: projection buffers (n visible in the selection). -> (gidx, starts, counts) Int32 buffers for rasterization.
    static func bin(_ m2: MTLBuffer, _ rad: MTLBuffer, _ vis: MTLBuffer, _ kd: MTLBuffer, n: Int, W: Int, H: Int) throws -> (MTLBuffer, MTLBuffer, MTLBuffer, Int) {
        let g = GPU.shared
        try load()
        let tw = (W + 15) / 16, th = (H + 15) / 16, nt = tw * th
        let cnt = buf("cnt", n * 4), off = buf("off", n * 4), total = buf("total", 4)
        g.batch { c in
            g.run("tile_count", n, [m2, rad, vis, cnt, Int32(tw), Int32(th), Int32(n)], cmd: c)
            g.run1("scan_excl", [cnt, off, Int32(n), total], cmd: c)
        }
        let numEntries = Int(total.ptr(UInt32.self)[0])                         // (gaussian, tile) pairs
        // ping-pong buffers: keys / values A and B (each radix pass reads one and writes the other)
        var keysA = buf("ka", numEntries * 8), valsA = buf("va", numEntries * 4), keysB = buf("kb", numEntries * 8), valsB = buf("vb", numEntries * 4)
        let starts = buf("starts", nt * 4), counts = buf("counts", nt * 4)
        memset(starts.contents(), 0, nt * 4); memset(counts.contents(), 0, nt * 4)
        if numEntries == 0 { return (valsA, starts, counts, 0) }
        var bits = 32; while (1 << (bits - 32)) < nt { bits += 1 }               // 32 distance bits + enough bits for the tile index
        let numBlocks = (numEntries + BLOCK - 1) / BLOCK
        let hist = buf("hist", 256 * numBlocks * 4), offs = buf("offs", 256 * numBlocks * 4), tot2 = buf("tot2", 4)
        g.batch { c in
            g.run("tile_emit", n, [m2, rad, vis, kd, off, keysA, valsA, Int32(tw), Int32(th), Int32(n)], cmd: c)
            var shift = 0
            while shift < bits {
                g.runGroups("rs_hist", numBlocks, 256, [keysA, hist, Int32(numEntries), Int32(shift), Int32(numBlocks)], cmd: c)
                g.run1("scan_excl", [hist, offs, Int32(256 * numBlocks), tot2], cmd: c)
                g.runGroups("rs_scatter", numBlocks, 32, [keysA, valsA, keysB, valsB, offs, Int32(numEntries), Int32(shift), Int32(numBlocks)], cmd: c)
                swap(&keysA, &keysB); swap(&valsA, &valsB); shift += 8
            }
            g.run("tile_ranges", numEntries, [keysA, starts, counts, Int32(numEntries)], cmd: c)
            g.run("tile_len", nt, [starts, counts, Int32(nt)], cmd: c)
        }
        return (valsA, starts, counts, numEntries)
    }
}
