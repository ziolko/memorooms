// Gaussian renderer on the training Metal kernels (Kernels/: project.metal - culling, projection,
// plane, SH color; raster.metal - blending in 16×16 tiles with a depth range). Forward only for now (render without gradients):
// culling -> projection of visible ones -> tile assignment and sorting by distance from the camera (CPU) -> rasterization.
// Model: .ply as in 3DGS (write and read).
import Foundation
import Metal

final class Gaussians {
    var n: Int, deg: Int
    var means, ls3, quats, opac, dc, rest: MTLBuffer                         // ls3 = (n, 3): log of the two axes and the thickness (scales3)
    var restK: Int

    /// Model from arrays (SH degree 0): ls (n, 2), lt (n).
    init(means m: [Float], ls logAxes: [Float], quats q: [Float], opac op: [Float], dc c: [Float], lt logThick: [Float]) {
        n = op.count; deg = 0; restK = 0; let gpu = GPU.shared
        var s3 = [Float](repeating: 0, count: 3 * n)
        for i in 0..<n { s3[3 * i] = logAxes[2 * i]; s3[3 * i + 1] = logAxes[2 * i + 1]; s3[3 * i + 2] = logThick[i] }
        means = gpu.buf(m); ls3 = gpu.buf(s3); quats = gpu.buf(q); opac = gpu.buf(op); dc = gpu.buf(c); rest = gpu.buf([Float(0)])
    }

    /// Model from arrays with SH: rest (n, restK, 3) - coefficient-major, channel last.
    init(n: Int, restK: Int, means m: [Float], ls3 s3: [Float], quats q: [Float], opac op: [Float], dc c: [Float], rest r: [Float]) {
        self.n = n; deg = [3: 1, 8: 2, 15: 3][restK] ?? 0; self.restK = deg > 0 ? restK : 0; let gpu = GPU.shared
        means = gpu.buf(m); ls3 = gpu.buf(s3); quats = gpu.buf(q); opac = gpu.buf(op); dc = gpu.buf(c); rest = gpu.buf(self.restK > 0 ? r : [Float(0)])
    }

    /// A splat file: .sog (SOG.swift) or a 3DGS .ply.
    static func load(_ path: String) throws -> Gaussians { path.lowercased().hasSuffix(".sog") ? try SOG.read(path) : try Gaussians(ply: path) }

    /// Buffers for cap gaussians (once; densification then works in place, without allocations).
    func reserve(_ cap: Int) {
        let gpu = GPU.shared
        func grow(_ b: MTLBuffer, _ floatsPerRow: Int) -> MTLBuffer {
            if b.length >= 4 * floatsPerRow * cap { return b }
            let bigger = gpu.zeros(4 * floatsPerRow * cap); memcpy(bigger.contents(), b.contents(), min(b.length, 4 * floatsPerRow * n)); return bigger
        }
        means = grow(means, 3); ls3 = grow(ls3, 3); quats = grow(quats, 4); opac = grow(opac, 1); dc = grow(dc, 3)
        if restK > 0 { rest = grow(rest, restK * 3) }
    }

    func meansHost() -> [Float] { means.floats(3 * n) }
    func opacHost() -> [Float] { opac.floats(n) }
    func lsHost() -> [Float] { let s = ls3.floats(3 * n); return (0..<n).flatMap { [s[3 * $0], s[3 * $0 + 1]] } }

    /// New spherical gaussians (all axes and thickness = ls, identity quaternion) appended at the end (SH degree 0).
    func appending(means m: [Float], ls: Float, opac op: Float, dc c: [Float]) -> Gaussians {
        let k = m.count / 3, s3 = ls3.floats(3 * n)
        let l = (0..<n).flatMap { [s3[3 * $0], s3[3 * $0 + 1]] } + [Float](repeating: ls, count: 2 * k)
        let lt = (0..<n).map { s3[3 * $0 + 2] } + [Float](repeating: ls, count: k)
        return Gaussians(means: meansHost() + m, ls: l, quats: quats.floats(4 * n) + (0..<k).flatMap { _ in [Float(1), 0, 0, 0] },
                         opac: opacHost() + [Float](repeating: op, count: k), dc: dc.floats(3 * n) + c, lt: lt)
    }

    /// Row subset (SH degree 0): gaussians with keep[i] == true.
    func filtered(_ keep: [Bool]) -> Gaussians {
        let s3 = ls3.floats(3 * n), mh = meansHost(), q = quats.floats(4 * n), o = opacHost(), c = dc.floats(3 * n)
        let ix = (0..<n).filter { keep[$0] }
        return Gaussians(means: ix.flatMap { mh[(3 * $0)..<(3 * $0 + 3)] }, ls: ix.flatMap { [s3[3 * $0], s3[3 * $0 + 1]] }, quats: ix.flatMap { q[(4 * $0)..<(4 * $0 + 4)] },
                         opac: ix.map { o[$0] }, dc: ix.flatMap { c[(3 * $0)..<(3 * $0 + 3)] }, lt: ix.map { s3[3 * $0 + 2] })
    }

    /// Writes .ply as in 3DGS (preview, Brush): x y z, f_dc, f_rest (channel-major), opacity, scale_0..2, rot_0..3.
    func save(ply path: String, comments: [String] = []) throws {
        let m = meansHost(), s3 = ls3.floats(3 * n), q = quats.floats(4 * n), o = opacHost(), c = dc.floats(3 * n), r = restK > 0 ? rest.floats(n * restK * 3) : []
        var names = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2"] + (0..<(3 * restK)).map { "f_rest_\($0)" } + ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
        if restK == 0 { names = names.filter { !$0.hasPrefix("f_rest") } }
        let header = "ply\nformat binary_little_endian 1.0\n" + comments.map { "comment \($0)\n" }.joined() + "element vertex \(n)\n"
            + names.map { "property float \($0)\n" }.joined() + "end_header\n"
        var data = Data(header.utf8)
        let nc = names.count; var rows = [Float](repeating: 0, count: nc * n)
        for i in 0..<n {
            var k = i * nc                                                      // next value in the output (fields in `names` order)
            for j in 0..<3 { rows[k] = m[3 * i + j]; k += 1 }
            for j in 0..<3 { rows[k] = c[3 * i + j]; k += 1 }
            for ch in 0..<3 { for j in 0..<restK { rows[k] = r[(i * restK + j) * 3 + ch]; k += 1 } }
            rows[k] = o[i]; k += 1
            for j in 0..<3 { rows[k] = s3[3 * i + j]; k += 1 }
            for j in 0..<4 { rows[k] = q[4 * i + j]; k += 1 }
        }
        rows.withUnsafeBytes { data.append(contentsOf: $0) }
        try data.write(to: URL(fileURLWithPath: path))
    }

    /// Reads a 3DGS .ply (binary_little_endian, float properties; fields by name, other fields skipped - also from other programs).
    /// SH degree from the f_rest_* count (0, 3, 8 or 15 per channel -> 0..3).
    init(ply path: String) throws {
        guard let d = FileManager.default.contents(atPath: path), let headerEnd = d.range(of: Data("end_header\n".utf8)) else { throw Fail("bad model file \(path)") }
        var n = 0, props = [String]()
        for line in String(decoding: d[..<headerEnd.lowerBound], as: UTF8.self).split(separator: "\n") {
            let words = line.split(separator: " ")
            if words.first == "format", words.count > 1, words[1] != "binary_little_endian" { throw Fail("unsupported .ply format (\(words[1])): \(path)") }
            if words.count == 3, words[0] == "element", words[1] == "vertex" { n = Int(words[2]) ?? 0 }
            if words.count == 3, words[0] == "property" {
                guard words[1] == "float" || words[1] == "float32" else { throw Fail("unsupported property type \(words[1]) in \(path)") }
                props.append(String(words[2]))
            }
        }
        let nc = props.count, dataStart = headerEnd.upperBound
        guard n > 0, nc > 0, n <= (d.count - dataStart) / (4 * nc) else { throw Fail("bad model file \(path)") }   // no overflow: n from the file
        func col(_ name: String) throws -> Int { guard let i = props.firstIndex(of: name) else { throw Fail("missing field \(name) in \(path)") }; return i }
        let nRest = props.filter { $0.hasPrefix("f_rest_") }.count / 3
        let deg = [0: 0, 3: 1, 8: 2, 15: 3][nRest] ?? 0, restK = deg > 0 ? nRest : 0
        // column of each field: 0-2 x y z, 3-5 f_dc, 6 opacity, 7-9 scale, 10-13 rot
        let cols = try ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"].map(col)
        let restCols = try (0..<(3 * restK)).map { try col("f_rest_\($0)") }
        var m = [Float](repeating: 0, count: 3 * n), s3 = m, c = m, q = [Float](repeating: 0, count: 4 * n), op = [Float](repeating: 0, count: n)
        var r = [Float](repeating: 0, count: max(1, n * restK * 3))
        d.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: dataStart)
            for i in 0..<n {
                let row = base.advanced(by: 4 * nc * i)
                func value(_ k: Int) -> Float { row.loadUnaligned(fromByteOffset: 4 * k, as: Float.self) }
                for j in 0..<3 { m[3 * i + j] = value(cols[j]); c[3 * i + j] = value(cols[3 + j]); s3[3 * i + j] = value(cols[7 + j]) }
                op[i] = value(cols[6]); for j in 0..<4 { q[4 * i + j] = value(cols[10 + j]) }
                for ch in 0..<3 { for j in 0..<restK { r[(i * restK + j) * 3 + ch] = value(restCols[ch * restK + j]) } }   // f_rest channel-major -> (coefficient, channel)
            }
        }
        self.n = n; self.deg = deg; self.restK = restK
        let gpu = GPU.shared
        means = gpu.buf(m); ls3 = gpu.buf(s3); quats = gpu.buf(q); opac = gpu.buf(op); dc = gpu.buf(c); rest = gpu.buf(r)
    }
}

enum Render {
    static let TILE = 16, RANGE: (Float, Float) = (0.1, 1.5)
    static var loaded = false

    static func kernels() throws {
        if loaded { return }
        try GPU.shared.load(Paths.kernel("gather"), library: "gather")
        for f in ["project", "raster", "util"] { try GPU.shared.load(Paths.kernel(f), library: f) }
        try TileSort.load()
        loaded = true
    }

    /// Diagnostics: GPU vs CPU sort result (the same keys).
    static func checkSort(_ m2: MTLBuffer, _ rad: MTLBuffer, _ vis2: MTLBuffer, _ kd: MTLBuffer, _ ns: Int, _ W: Int, _ H: Int) throws {
        let tw = (W + TILE - 1) / TILE, th = (H + TILE - 1) / TILE
        let mp = m2.ptr(Float.self), rp = rad.ptr(Float.self), kp = kd.ptr(Float.self), v2 = vis2.ptr(Int8.self)
        var keys = [UInt64](), vals = [Int32]()
        func tileOf(_ x: Float, _ numTiles: Int) -> Int { let f = Int(floor(x / Float(TILE))); return min(max(f, 0), numTiles - 1) }
        for i in 0..<ns where v2[i] != 0 {
            let u = mp[2 * i], v = mp[2 * i + 1], r = rp[i]
            let distBits = UInt64(UInt32(bitPattern: Int32(bitPattern: max(kp[i], 1e-6).bitPattern)))
            for ty in tileOf(v - r, th)...tileOf(v + r, th) { for tx in tileOf(u - r, tw)...tileOf(u + r, tw) { keys.append(UInt64(ty * tw + tx) << 32 | distBits); vals.append(Int32(i)) } }
        }
        let order = keys.indices.sorted { keys[$0] < keys[$1] || (keys[$0] == keys[$1] && $0 < $1) }   // stable sort
        let (gpuIdx, _, gpuCounts, gpuEntries) = try TileSort.bin(m2, rad, vis2, kd, n: ns, W: W, H: H)
        let gp = gpuIdx.ptr(UInt32.self); var bad = 0, firstBad = -1
        for j in 0..<min(gpuEntries, order.count) where Int32(gp[j]) != vals[order[j]] { bad += 1; if firstBad < 0 { firstBad = j } }
        var cnt = [Int](repeating: 0, count: tw * th); for k in keys { cnt[Int(k >> 32)] += 1 }
        let cp = gpuCounts.ptr(UInt32.self); var badc = 0; for t in 0..<(tw * th) where Int(cp[t]) != cnt[t] { badc += 1 }
        print("sort check: CPU entries \(keys.count), GPU \(gpuEntries), differing positions \(bad) (first \(firstBad)), wrong tile counts \(badc)")
    }

    struct Out { let rgb: [Float]; let A: [Float]; let D: [Float]; let W: Int; let H: Int }

    /// View: R, t (world -> camera, R row-major), K = (fx, fy, cx, cy) in pixels of the W×H image.
    static func render(_ m: Gaussians, R: [Float], t: [Float], K: [Float], W: Int, H: Int) throws -> Out {
        try kernels(); let g = GPU.shared
        let campos = (0..<3).map { j in -(R[j] * t[0] + R[3 + j] * t[1] + R[6 + j] * t[2]) }
        let cp = g.buf(R + t + K + [Float(W), Float(H)] + campos)
        // culling
        let vis = g.zeros(m.n); g.run("cull", m.n, [m.means, m.ls3, cp, vis, Int32(m.n)])
        let vp = vis.ptr(Int8.self); var sel = [Int32](); sel.reserveCapacity(m.n / 2)
        for i in 0..<m.n where vp[i] != 0 { sel.append(Int32(i)) }
        let ns = sel.count, NPL = 11
        // projection
        let bsel = g.buf(sel), ip = g.buf([Int32(ns), Int32(m.deg > 0 ? m.deg : 0), Int32(m.restK), Int32(NPL)])
        let m2 = g.zeros(ns * 8), con = g.zeros(ns * 12), rad = g.zeros(ns * 4), vis2 = g.zeros(ns), pl = g.zeros(ns * NPL * 4)
        let col = g.zeros(ns * 12), kd = g.zeros(ns * 4), lrx = g.zeros(ns * 4)
        if ns > 0 { g.run("pfwd", ns, [m.means, m.ls3, m.quats, m.dc, m.rest, bsel, cp, ip, m2, con, rad, vis2, pl, col, kd, lrx]) }
        if ProcessInfo.processInfo.environment["LSP_CHECK_SORT"] == "1" && ns > 0 { try checkSort(m2, rad, vis2, kd, ns, W, H) }
        // tiles and sorting on the GPU
        let tw = (W + TILE - 1) / TILE, th = (H + TILE - 1) / TILE
        let (gidx, starts, counts, _) = ns > 0 ? try TileSort.bin(m2, rad, vis2, kd, n: ns, W: W, H: H) : (g.zeros(4), g.zeros(tw * th * 4), g.zeros(tw * th * 4), 0)
        if let dp = ProcessInfo.processInfo.environment["MEMOROOMS_DUMP_RENDER"] {      // diagnostics: projection and tile results
            try Data(bytes: m2.contents(), count: ns * 8).write(to: URL(fileURLWithPath: dp + "_m2.f32"))
            try Data(bytes: con.contents(), count: ns * 12).write(to: URL(fileURLWithPath: dp + "_con.f32"))
            try Data(bytes: col.contents(), count: ns * 12).write(to: URL(fileURLWithPath: dp + "_col.f32"))
        }
        // rasterization
        let op = g.zeros(ns * 4), ft = g.zeros(ns * 12)
        if ns > 0 { g.run("gather", ns, [m.opac, bsel, col, op, ft, Int32(ns)]) }
        let nt = tw * th, F = 3                                                 // features: color
        let out = g.zeros(nt * 256 * F * 4), outz = g.zeros(nt * 256 * 3 * 4), T = g.zeros(nt * 256 * 4), ncon = g.zeros(nt * 256 * 4), imax = g.zeros(nt * 256 * 2 * 4)
        let cam = g.buf(K + [RANGE.0, RANGE.1])
        g.run("fwd4", nt * 256, [m2, con, op, ft, pl, gidx, starts, counts, out, outz, T, ncon, Int32(tw), Int32(F), Float(1e-4), cam, imax])
        // tiles -> image
        var rgb = [Float](repeating: 0, count: W * H * 3), A = [Float](repeating: 0, count: W * H), D = [Float](repeating: 0, count: W * H)
        let o = out.ptr(Float.self), oz = outz.ptr(Float.self), tp = T.ptr(Float.self)
        for y in 0..<H { for x in 0..<W {
            let tile = (y / TILE) * tw + x / TILE, inTile = (y % TILE) * TILE + x % TILE, s = tile * 256 + inTile, d = y * W + x
            for k in 0..<3 { rgb[3 * d + k] = o[s * F + k] }
            let a = max(1 - tp[s], 1e-4); A[d] = a; D[d] = oz[s * 3] / a
        } }
        return Out(rgb: rgb, A: A, D: D, W: W, H: H)
    }
}
