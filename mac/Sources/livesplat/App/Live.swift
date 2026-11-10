// Live render to a texture (preview in the window): the training step path (Trainer.step) - culling and selecting visible ones on the GPU (cull,
// vis_u32, scan_excl, compact), projection pfwd, tiles TileSort, rasterization fwd4 - and the color from the tiles via the to_tex kernel directly into
// the window texture (no CPU, no copy). Scratch buffers from a pool (grow when needed, not allocated every frame).
import Foundation
import Metal

final class LiveRender {
    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    // color from tiles (16×16, F features per pixel) to the texture
    kernel void to_tex(device const float* out [[buffer(0)]], constant int& tw [[buffer(1)]], constant int& F [[buffer(2)]],
                       texture2d<float, access::write> tex [[texture(0)]], uint2 p [[thread_position_in_grid]]) {
        if (p.x >= tex.get_width() || p.y >= tex.get_height()) return;
        // tile layout: 256 consecutive pixels per 16×16 tile, row-major inside the tile
        int tile = int(p.y) / 16 * tw + int(p.x) / 16, inTile = (int(p.y) % 16) * 16 + int(p.x) % 16;
        int s = tile * 256 + inTile;
        tex.write(float4(saturate(out[s * F]), saturate(out[s * F + 1]), saturate(out[s * F + 2]), 1), p);
    }
    """
    let m: Gaussians
    let g = GPU.shared
    private var pool = [String: MTLBuffer]()

    init(_ m: Gaussians) throws {
        self.m = m
        try Render.kernels(); try g.load(Trainer.src); try g.load(LiveRender.src)
    }

    private func buf(_ name: String, _ bytes: Int) -> MTLBuffer {
        if let b = pool[name], b.length >= bytes { return b }
        let b = g.zeros(max(bytes, 4)); pool[name] = b; return b
    }

    /// View (R row-major world -> camera, t, K = fx, fy, cx, cy) to a W×H texture; finish: additional encoding into the command buffer with to_tex (e.g. present).
    /// Returns the number of visible gaussians.
    @discardableResult
    func render(R: [Float], t: [Float], K: [Float], into tex: MTLTexture, finish: (MTLCommandBuffer) -> Void) throws -> Int {
        let W = tex.width, H = tex.height, n = m.n
        let campos = (0..<3).map { j in -(R[j] * t[0] + R[3 + j] * t[1] + R[6 + j] * t[2]) }
        let cp: [Float] = R + t + K + [Float(W), Float(H)] + campos
        let vis = buf("vis", n), visu = buf("visu", 4 * n), off = buf("off", 4 * n), tot = buf("tot", 4)
        g.batch { cb in
            g.run("cull", n, [m.means, m.ls3, cp, vis, Int32(n)], cmd: cb)
            g.run("vis_u32", n, [vis, visu, Int32(n)], cmd: cb)
            g.run1("scan_excl", [visu, off, Int32(n), tot], cmd: cb)
        }
        let ns = Int(tot.ptr(UInt32.self)[0])
        let tw = (W + 15) / 16, th = (H + 15) / 16, nt = tw * th, F = 6
        let out = buf("out", nt * 256 * F * 4)
        if ns > 0 {
            let sel = buf("sel", 4 * ns), NPL = 11, ip: [Int32] = [Int32(ns), Int32(max(m.deg, 0)), Int32(m.restK), Int32(NPL)]
            let m2 = buf("m2", ns * 8), con = buf("con", ns * 12), rad = buf("rad", ns * 4), z = buf("z", ns * 4), vis2 = buf("vis2", ns), pl = buf("pl", ns * NPL * 4)
            let col = buf("col", ns * 12), nc = buf("nc", ns * 12), kd = buf("kd", ns * 4), lrx = buf("lrx", ns * 4), op = buf("op", ns * 4), ft = buf("ft", ns * 24)
            g.batch { cb in
                g.run("compact", n, [vis, off, sel, Int32(n)], cmd: cb)
                g.run("pfwd", ns, [m.means, m.ls3, m.quats, m.dc, m.rest, sel, cp, ip, m2, con, rad, z, vis2, pl, col, nc, kd, lrx], cmd: cb)
                g.run("gather_xyz", ns, [m.opac, sel, col, m.means, op, ft, Int32(ns)], cmd: cb)
            }
            let (gidx, starts, counts, _) = try TileSort.bin(m2, rad, vis2, kd, n: ns, W: W, H: H)
            let outz = buf("outz", nt * 256 * 32), T = buf("T", nt * 256 * 4), ncon = buf("ncon", nt * 256 * 4)
            let imax = buf("imax", nt * 256 * 12), zc = buf("zc", nt * 256 * 4), cam: [Float] = K + [Render.RANGE.0, Render.RANGE.1]
            g.batch { cb in g.run("fwd4", nt * 256, [m2, con, op, ft, pl, gidx, starts, counts, out, outz, T, ncon, Int32(tw), Int32(F), Float(1e-4), cam, zc, imax], cmd: cb) }
        } else { memset(out.contents(), 0, nt * 256 * F * 4) }
        // tiles -> window texture (custom encoding: GPU.run cannot bind textures)
        let cb = g.q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!, p = g.pipeline("to_tex")
        e.setComputePipelineState(p); e.setBuffer(out, offset: 0, index: 0)
        var tw32 = Int32(tw), f32 = Int32(F); e.setBytes(&tw32, length: 4, index: 1); e.setBytes(&f32, length: 4, index: 2); e.setTexture(tex, index: 0)
        e.dispatchThreads(MTLSize(width: W, height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        e.endEncoding()
        finish(cb); cb.commit()
        return ns
    }
}
