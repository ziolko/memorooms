// Przydział gaussianów do kafelków i sortowanie na GPU (zamiast bin_tiles z torch.sort): klucz = (kafelek << 32) | bity odległości
// od kamery (dodatni float jako int: ta sama kolejność), sortowanie pozycyjne (LSD radix, 8 bitów na przebieg, stabilne): w każdym bloku
// 1024 kluczy jedna grupa SIMD przechodzi klucze po kolei (ranga w obrębie SIMD z głosowania po bitach cyfry), histogramy bloków,
// przesunięcia cyfr (cyfra, blok) w kolejności cyfr, potem bloków. Wynik: indeksy gaussianów w kolejności, początki i liczby na kafelek.
import Foundation
import Metal

enum TileSort {
    static let BLOCK = 1024
    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    // liczba kafelków prostokąta promienia (0 dla niewidocznych)
    kernel void tile_count(device const float* m2 [[buffer(0)]], device const float* rad [[buffer(1)]], device const char* vis [[buffer(2)]],
                           device uint* cnt [[buffer(3)]], constant int& tw [[buffer(4)]], constant int& th [[buffer(5)]], constant int& n [[buffer(6)]],
                           uint i [[thread_position_in_grid]]) {
        if ((int)i >= n) return;
        if (!vis[i]) { cnt[i] = 0; return; }
        float u = m2[2 * i], v = m2[2 * i + 1], r = rad[i];
        int x0 = clamp(int(floor((u - r) / 16)), 0, tw - 1), x1 = clamp(int(floor((u + r) / 16)), 0, tw - 1);
        int y0 = clamp(int(floor((v - r) / 16)), 0, th - 1), y1 = clamp(int(floor((v + r) / 16)), 0, th - 1);
        cnt[i] = uint((x1 - x0 + 1) * (y1 - y0 + 1));
    }
    kernel void tile_emit(device const float* m2 [[buffer(0)]], device const float* rad [[buffer(1)]], device const char* vis [[buffer(2)]],
                          device const float* kd [[buffer(3)]], device const uint* off [[buffer(4)]], device ulong* keys [[buffer(5)]],
                          device uint* vals [[buffer(6)]], constant int& tw [[buffer(7)]], constant int& th [[buffer(8)]], constant int& n [[buffer(9)]],
                          uint i [[thread_position_in_grid]]) {
        if ((int)i >= n || !vis[i]) return;
        float u = m2[2 * i], v = m2[2 * i + 1], r = rad[i];
        int x0 = clamp(int(floor((u - r) / 16)), 0, tw - 1), x1 = clamp(int(floor((u + r) / 16)), 0, tw - 1);
        int y0 = clamp(int(floor((v - r) / 16)), 0, th - 1), y1 = clamp(int(floor((v + r) / 16)), 0, th - 1);
        ulong kb = ulong(as_type<uint>(max(kd[i], 1e-6f)));
        uint o = off[i];
        for (int ty = y0; ty <= y1; ty++) for (int tx = x0; tx <= x1; tx++) { keys[o] = (ulong(ty * tw + tx) << 32) | kb; vals[o] = i; o++; }
    }
    // skan wyłączny w jednej grupie (n do kilku milionów: pętla po fragmentach po 1024)
    kernel void scan_excl(device const uint* a [[buffer(0)]], device uint* o [[buffer(1)]], constant int& n [[buffer(2)]], device uint* total [[buffer(3)]],
                          uint t [[thread_position_in_threadgroup]], uint s [[simdgroup_index_in_threadgroup]], uint l [[thread_index_in_simdgroup]]) {
        threadgroup uint part[32]; threadgroup uint carry; if (t == 0) carry = 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int base = 0; base < n; base += 1024) {
            int i = base + int(t); uint x = i < n ? a[i] : 0;
            uint ex = simd_prefix_exclusive_sum(x), sm = simd_sum(x);
            if (l == 0) part[s] = sm;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (s == 0) { uint p = part[l]; uint pe = simd_prefix_exclusive_sum(p); part[l] = pe; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (i < n) o[i] = carry + part[s] + ex;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (t == 1023) carry += part[s] + ex + x;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (t == 0) total[0] = carry;
    }
    // histogram cyfr bloku: hist[cyfra * nb + blok]
    kernel void rs_hist(device const ulong* keys [[buffer(0)]], device uint* hist [[buffer(1)]], constant int& n [[buffer(2)]], constant int& shift [[buffer(3)]],
                        constant int& nb [[buffer(4)]], uint b [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]]) {
        threadgroup atomic_uint h[256];
        for (int d = int(t); d < 256; d += 256) atomic_store_explicit(&h[d], 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 4; k++) { int i = int(b) * 1024 + k * 256 + int(t); if (i < n) atomic_fetch_add_explicit(&h[(keys[i] >> shift) & 255], 1, memory_order_relaxed); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        hist[t * nb + b] = atomic_load_explicit(&h[t], memory_order_relaxed);
    }
    // stabilne rozłożenie: jedna grupa SIMD na blok, klucze po kolei
    kernel void rs_scatter(device const ulong* keys [[buffer(0)]], device const uint* vals [[buffer(1)]], device ulong* ko [[buffer(2)]], device uint* vo [[buffer(3)]],
                           device const uint* offs [[buffer(4)]], constant int& n [[buffer(5)]], constant int& shift [[buffer(6)]], constant int& nb [[buffer(7)]],
                           uint b [[threadgroup_position_in_grid]], uint l [[thread_index_in_simdgroup]]) {
        threadgroup uint base[256];
        for (int d = int(l); d < 256; d += 32) base[d] = offs[d * nb + b];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int k = 0; k < 32; k++) {
            int i = int(b) * 1024 + k * 32 + int(l); bool ok = i < n;
            ulong key = ok ? keys[i] : 0; uint d = uint((key >> shift) & 255);
            simd_vote::vote_t same = (simd_vote::vote_t)simd_ballot(ok);
            for (int bit = 0; bit < 8; bit++) { bool v = (d >> bit) & 1; simd_vote::vote_t bv = (simd_vote::vote_t)simd_ballot(v); same &= v ? bv : ~bv; }
            uint below = popcount(uint(same & ((simd_vote::vote_t(1) << l) - 1)));
            uint rank = base[d] + below;
            if (ok) { ko[rank] = key; vo[rank] = vals[i]; }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            bool leader = ok && below == 0;
            if (leader) base[d] += popcount(uint(same));
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    // początki i liczby wpisów kafelków z posortowanych kluczy
    kernel void tile_ranges(device const ulong* keys [[buffer(0)]], device uint* starts [[buffer(1)]], device uint* counts [[buffer(2)]], constant int& n [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
        if ((int)i >= n) return;
        uint t = uint(keys[i] >> 32);
        if (i == 0 || uint(keys[i - 1] >> 32) != t) starts[t] = i;
        if ((int)i == n - 1 || uint(keys[i + 1] >> 32) != t) counts[t] = i + 1;          // na razie koniec; liczność w tile_len
    }
    kernel void tile_len(device const uint* starts [[buffer(0)]], device uint* counts [[buffer(1)]], constant int& nt [[buffer(2)]], uint t [[thread_position_in_grid]]) {
        if ((int)t < nt && counts[t] > 0) counts[t] -= starts[t];
    }
    """
    static var loaded = false
    static var pool = [String: MTLBuffer]()
    static func buf(_ name: String, _ bytes: Int) -> MTLBuffer {                // bufory wielokrotnego użytku (rosną w razie potrzeby)
        if let b = pool[name], b.length >= bytes { return b }
        let b = GPU.shared.zeros(max(bytes, 4)); pool[name] = b; return b
    }
    static func load() throws { if !loaded { try GPU.shared.load(src); loaded = true } }

    /// m2, rad, vis, kd: bufory projekcji (n widocznych w wyborze). -> (gidx, starts, counts) bufory Int32 dla rasteryzacji.
    static func bin(_ m2: MTLBuffer, _ rad: MTLBuffer, _ vis: MTLBuffer, _ kd: MTLBuffer, n: Int, W: Int, H: Int) throws -> (MTLBuffer, MTLBuffer, MTLBuffer, Int) {
        let g = GPU.shared
        try load()
        let tw = (W + 15) / 16, th = (H + 15) / 16, nt = tw * th
        let cnt = buf("cnt", n * 4), off = buf("off", n * 4), total = buf("total", 4)
        g.batch { c in
            g.run("tile_count", n, [m2, rad, vis, cnt, Int32(tw), Int32(th), Int32(n)], cmd: c)
            g.run1("scan_excl", [cnt, off, Int32(n), total], cmd: c)
        }
        let m = Int(total.ptr(UInt32.self)[0])
        var ka = buf("ka", m * 8), va = buf("va", m * 4), kb = buf("kb", m * 8), vb = buf("vb", m * 4)
        let starts = buf("starts", nt * 4), counts = buf("counts", nt * 4)
        memset(starts.contents(), 0, nt * 4); memset(counts.contents(), 0, nt * 4)
        if m == 0 { return (va, starts, counts, 0) }
        var bits = 32; while (1 << (bits - 32)) < nt { bits += 1 }
        let nb = (m + BLOCK - 1) / BLOCK, hist = buf("hist", 256 * nb * 4), offs = buf("offs", 256 * nb * 4), tot2 = buf("tot2", 4)
        g.batch { c in
            g.run("tile_emit", n, [m2, rad, vis, kd, off, ka, va, Int32(tw), Int32(th), Int32(n)], cmd: c)
            var shift = 0
            while shift < bits {
                g.runGroups("rs_hist", nb, 256, [ka, hist, Int32(m), Int32(shift), Int32(nb)], cmd: c)
                g.run1("scan_excl", [hist, offs, Int32(256 * nb), tot2], cmd: c)
                g.runGroups("rs_scatter", nb, 32, [ka, va, kb, vb, offs, Int32(m), Int32(shift), Int32(nb)], cmd: c)
                swap(&ka, &kb); swap(&va, &vb); shift += 8
            }
            g.run("tile_ranges", m, [ka, starts, counts, Int32(m)], cmd: c)
            g.run("tile_len", nt, [starts, counts, Int32(nt)], cmd: c)
        }
        return (va, starts, counts, m)
    }
}
