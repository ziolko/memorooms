// Live render to a texture (preview in the window): the training step path (Trainer.step) - culling and selecting visible ones on the GPU (cull,
// vis_u32, scan_excl, compact), projection pfwd, tiles TileSort, rasterization fwd4 - and the color from the tiles via the to_tex kernel directly into
// the window texture (no copy), with the automatic white balance and exposure. Scratch buffers from a pool (grow when needed, not allocated every frame).
import Foundation
import Metal

final class LiveRender {
    let m: Gaussians
    let g = GPU.shared
    private var pool = [String: MTLBuffer]()
    /// Automatic white balance and exposure like a camera's, from the current view; off: back to 1.
    /// - white balance: gains (linear R, G, B; luminance kept) making the mean color of the mid-tone, unclipped, not strongly colored
    ///   pixels neutral (gray world), followed with time constant WB_TAU;
    /// - exposure: center-weighted geometric mean of the luminance of the unclipped pixels moved EXPOSURE_STRENGTH of the way to
    ///   EXPOSURE_KEY, at most ±EXPOSURE_MAX stops (the splat holds only what the 8-bit frames held: clipped windows stay clipped,
    ///   lifted shadows show noise), followed with time constant EXPOSURE_TAU.
    var autoAdjust = true
    private(set) var adjustAdapting = false
    private var wb: [Float] = [1, 1, 1], exposure: Float = 1, adjustTime: Date? = nil
    static let WB_TAU = 0.7, WB_RANGE: ClosedRange<Float> = 0.5...2, ADJUST_STEP = 7
    static let EXPOSURE_TAU = 1.2, EXPOSURE_KEY: Float = 0.18, EXPOSURE_STRENGTH: Float = 0.6, EXPOSURE_MAX: Float = 1, CENTER_SIGMA: Float = 0.35

    init(_ m: Gaussians) throws {
        self.m = m
        try Render.kernels(); try g.load(Trainer.kernelSource(), library: "train"); try g.load(Paths.kernel("live"), library: "live")
    }

    private func buf(_ name: String, _ bytes: Int) -> MTLBuffer {
        if let b = pool[name], b.length >= bytes { return b }
        let b = g.zeros(max(bytes, 4)); pool[name] = b; return b
    }

    /// View (R row-major world -> camera, t, K = fx, fy, cx, cy) to a W×H texture; finish: additional encoding into the command buffer with to_tex (e.g. present).
    /// still: a single picture (a link preview) - white balance and exposure for this view at once, the live view's (followed in
    /// time) left as they are. Returns the number of visible gaussians.
    @discardableResult
    func render(R: [Float], t: [Float], K: [Float], into tex: MTLTexture, still: Bool = false, finish: (MTLCommandBuffer) -> Void) throws -> Int {
        let W = tex.width, H = tex.height, n = m.n
        let campos = (0..<3).map { j in -(R[j] * t[0] + R[3 + j] * t[1] + R[6 + j] * t[2]) }
        let cp: [Float] = R + t + K + [Float(W), Float(H)] + campos
        let vis = buf("vis", n), visu = buf("visu", 4 * n), off = buf("off", 4 * n), tot = buf("tot", 4)
        g.batch { cb in
            g.run("cull", n, [m.means, m.ls3, cp, vis, Int32(n)], cmd: cb)
            g.run("vis_u32", n, [vis, visu, Int32(n)], cmd: cb)
            g.scan(visu, off, n, tot, cmd: cb)
        }
        let ns = Int(tot.ptr(UInt32.self)[0])
        let tw = (W + 15) / 16, th = (H + 15) / 16, nt = tw * th, F = 3        // features: color
        let out = buf("out", nt * 256 * F * 4)
        if ns > 0 {
            let sel = buf("sel", 4 * ns), NPL = 11, ip: [Int32] = [Int32(ns), Int32(max(m.deg, 0)), Int32(m.restK), Int32(NPL)]
            let m2 = buf("m2", ns * 8), con = buf("con", ns * 12), rad = buf("rad", ns * 4), vis2 = buf("vis2", ns), pl = buf("pl", ns * NPL * 4)
            let col = buf("col", ns * 12), kd = buf("kd", ns * 4), lrx = buf("lrx", ns * 4), op = buf("op", ns * 4), ft = buf("ft", ns * 12)
            g.batch { cb in
                g.run("compact", n, [vis, off, sel, Int32(n)], cmd: cb)
                g.run("pfwd", ns, [m.means, m.ls3, m.quats, m.dc, m.rest, sel, cp, ip, m2, con, rad, vis2, pl, col, kd, lrx], cmd: cb)
                g.run("gather", ns, [m.opac, sel, col, op, ft, Int32(ns)], cmd: cb)
            }
            let (gidx, starts, counts, _) = try TileSort.bin(m2, rad, vis2, kd, n: ns, W: W, H: H)
            let outz = buf("outz", nt * 256 * 12), T = buf("T", nt * 256 * 4), ncon = buf("ncon", nt * 256 * 4)
            let imax = buf("imax", nt * 256 * 8), cam: [Float] = K + [Render.RANGE.0, Render.RANGE.1]
            g.batch { cb in g.run("fwd4", nt * 256, [m2, con, op, ft, pl, gidx, starts, counts, out, outz, T, ncon, Int32(tw), Int32(F), Float(1e-4), cam, imax], cmd: cb) }
        } else { memset(out.contents(), 0, nt * 256 * F * 4) }
        var gains = adjust(out, tw: tw, W: W, H: H, F: F, still: still)
        // tiles -> window texture (custom encoding: GPU.run cannot bind textures)
        let cb = g.q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!, p = g.pipeline("to_tex")
        e.setComputePipelineState(p); e.setBuffer(out, offset: 0, index: 0)
        var tw32 = Int32(tw), f32 = Int32(F); e.setBytes(&tw32, length: 4, index: 1); e.setBytes(&f32, length: 4, index: 2); e.setTexture(tex, index: 0)
        e.setBytes(&gains, length: 16, index: 3)
        e.dispatchThreads(MTLSize(width: W, height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
        e.endEncoding()
        finish(cb); cb.commit()
        return ns
    }

    /// White balance gains and exposure for this view (on the rendered colors, sRGB-decoded) and the smoothed ones used for display;
    /// the gains to draw with (still: this view's own, the smoothed ones untouched).
    private func adjust(_ out: MTLBuffer, tw: Int, W: Int, H: Int, F: Int, still: Bool) -> SIMD4<Float> {
        var target: [Float] = [1, 1, 1], targetExposure: Float = 1
        if autoAdjust {
            let p = out.ptr(Float.self); var sum: [Double] = [0, 0, 0], n = 0, logSum = 0.0, wSum = 0.0
            func lin(_ x: Float) -> Float { x <= 0.04045 ? x / 12.92 : pow((x + 0.055) / 1.055, 2.4) }
            let cx = Float(W) / 2, cy = Float(H) / 2, sig2 = 2 * pow(Self.CENTER_SIGMA * Float(max(W, H)), 2)
            for s in stride(from: 0, to: ((H + 15) / 16) * tw * 256, by: Self.ADJUST_STEP) {
                let tile = s / 256, inTile = s % 256, x = (tile % tw) * 16 + inTile % 16, y = (tile / tw) * 16 + inTile / 16
                guard x < W, y < H else { continue }
                let r = p[s * F], gr = p[s * F + 1], b = p[s * F + 2]
                guard max(r, gr, b) < 0.95 else { continue }                     // clipped: neither its color nor its brightness is known
                let lr = lin(r), lg = lin(gr), lb = lin(b), lum = 0.2126 * lr + 0.7152 * lg + 0.0722 * lb
                let dx = Float(x) - cx, dy = Float(y) - cy, w = Double(exp(-(dx * dx + dy * dy) / sig2))
                logSum += w * Double(log2(max(lum, 1e-4))); wSum += w
                guard lum > 0.02, lum < 0.8, max(lr, lg, lb) < 3 * max(min(lr, lg, lb), 1e-4) else { continue }   // mid-tones, not strongly colored
                sum[0] += Double(lr); sum[1] += Double(lg); sum[2] += Double(lb); n += 1
            }
            if n > 200, sum[0] > 0, sum[2] > 0 {
                let gR = Float(sum[1] / sum[0]), gB = Float(sum[1] / sum[2]), k = 1 / (0.2126 * gR + 0.7152 + 0.0722 * gB)
                target = [gR * k, k, gB * k].map { min(max($0, Self.WB_RANGE.lowerBound), Self.WB_RANGE.upperBound) }
            } else { target = wb }
            if wSum > 0 {
                let stops = Self.EXPOSURE_STRENGTH * (log2(Self.EXPOSURE_KEY) - Float(logSum / wSum))
                targetExposure = pow(2, min(max(stops, -Self.EXPOSURE_MAX), Self.EXPOSURE_MAX))
            } else { targetExposure = exposure }
        }
        if still { return SIMD4<Float>(target[0] * targetExposure, target[1] * targetExposure, target[2] * targetExposure, 0) }
        let now = Date(), dt = adjustTime.map { min(now.timeIntervalSince($0), 1.0 / 30) } ?? .infinity; adjustTime = now
        let a = Float(1 - exp(-dt / Self.WB_TAU)), ae = Float(1 - exp(-dt / Self.EXPOSURE_TAU))
        wb = (0..<3).map { wb[$0] * pow(target[$0] / wb[$0], a) }                 // in log space
        exposure *= pow(targetExposure / exposure, ae)
        adjustAdapting = (0..<3).contains { abs(log(wb[$0] / target[$0])) > 0.003 } || abs(log(exposure / targetExposure)) > 0.003
        return SIMD4<Float>(wb[0] * exposure, wb[1] * exposure, wb[2] * exposure, 0)
    }
}
