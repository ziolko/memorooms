// Gaussian-to-tile assignment and sorting on the GPU: key = (tile << 32) | bits of the distance
// from the camera (positive float as int: same ordering), radix sort (LSD radix, 8 bits per pass, stable): in each block of
// 1024 keys one SIMD group walks the keys in order (rank within the SIMD group from a ballot over the digit bits), block histograms,
// digit offsets (digit, block) ordered by digit, then by block. Result: gaussian indices in order, starts and counts per tile.
import Foundation
import Metal

enum TileSort {
    static let BLOCK = 1024
    static var loaded = false
    static var pool = [String: MTLBuffer]()
    static func buf(_ name: String, _ bytes: Int) -> MTLBuffer {                // reusable buffers (grow when needed)
        if let b = pool[name], b.length >= bytes { return b }
        let b = GPU.shared.zeros(max(bytes, 4)); pool[name] = b; return b
    }
    static func load() throws { if !loaded { try GPU.shared.load(Paths.kernel("sort"), library: "sort"); loaded = true } }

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
