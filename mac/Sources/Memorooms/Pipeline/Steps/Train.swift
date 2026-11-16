// Train step: splat training (recipe rsP3) on the GPU. Starts from the seed splat <place>/splat/init.ply (init step; deleted before the result is saved), STEPS steps at 1280×960,
// one frame per step (SplitMix64 permutations). Loss: photo 0.8·L1 + 0.2·(1 - SSIM) outside the mask, XYZ anchor to the depth
// prior, pixel depth range, free space (FREE), needles - with gradients computed by hand in the kernels. Backward pass:
// raster bwd4 -> opacity (sigmoid), features (color to the projection, position directly to the means), projection pbwd. Adam (eps 1e-15), position lr
// decaying exponentially, quaternion normalization, thickness in [1e-4, longest axis]. Densification on the GPU (DensifyGPU.swift):
// clone small / split large ones with mean gradient > GRAD_THR, prune transparent and oversized ones; SplitMix64 noise.
// Saves <place>/splat/<place name>.ply (steps from the frame count) or splat_<step>.ply (steps given). Lens vignetting G(r) = 1 + a r² + b r⁴ (2 parameters shared by the recording, Adam on the
// CPU) and the per-frame GX×GY gain map (gradient-free fit) multiply the render before the loss - the model keeps colors without vignetting
// and without per-frame exposure; a, b in <out>/train.json, maps in gainmap.f32. Flatness (PLANE_*) evens out smooth surfaces where the DA3 prior undulates.
import Foundation
import ImageIO
import Metal

final class Trainer {
    static var W = 1280, H = 960                                                // training size: 1280×960, smaller for smaller frames (no upscaling)
    static let SH_DEG = 3
    static let LR_MEAN: Float = 5e-5, LR_SCALE: Float = 1e-2, LR_ROT: Float = 1e-3, LR_OPAC: Float = 0.1, LR_DC: Float = 2.5e-3, LR_FINAL: Float = 0.01
    static let XYZC_TOL: Float = 0.01, XYZC_ABS: Float = 0.005, XYZ_RES = 320
    static let RANGE_TOL: Float = 0.015, RANGE_SMOOTH: Float = 0.02, RANGE_WIN = 31, DEXT_RATIO: Float = 1.2
    /// Free space: the pixel's nearest gaussian no closer than FREE × da3c depth - floaters where the XYZ anchor has weight 0
    /// (e.g. background through a door: a blob close in front of the camera against a floor several meters further away).
    static let FREE: Float = 0.5
    /// Step count (when not given): 12 passes over each training frame, 4000..50000 (66 frames -> 4000, 727 -> 8724, 1700 -> 20400, 4167 -> 50000).
    static let PASSES = 12, MIN_STEPS = 4000, MAX_STEPS = 50000
    static func steps(frames n: Int) -> Int { min(MAX_STEPS, max(MIN_STEPS, PASSES * n)) }
    static let DENSIFY_FROM = 500, DENSIFY_EVERY = 200, DENSIFY_MAX_FRAC = 0.03
    static let DENSIFY_UNTIL_FRAC = 0.6                                         // densify until 60 % of steps, the rest: refinement
    static let GRAD_THR: Float = 2e-4, PRUNE_OPAC: Float = 0.005, MAX_SIZE: Float = 0.1, MAX_GAUSS = 6_000_000
    static let LOG_THIN: Float = log(1e-4)
    /// Flatness: second differences of positions P = F/A along x and y at scales PLANE_S px (at 1280), penalty PLANE_W·wsm·max(|e|/D - TOL, 0),
    /// skipped where |e|/D >= CAP (depth edges). The XYZ anchor on smooth areas (wsm ~ 1: no texture / depth only from DA3) has
    /// tolerance XYZC_TOL·(1 + XYZC_SMOOTH·wsm) - the DA3 prior undulates there (on walls by up to a few cm), and flatness is meant to even it out.
    /// A flatness stencil counts only where there is no edge between its points (an occlusion, e.g. a towel roll on a table, is not a
    /// fold): the photo is smooth along the whole segment (min wsm of samples every s/8), no sample of the segment lies on a prior depth edge
    /// (the same edge mask as in the XYZ anchor: jump > EDGE_REL·z + EDGE_ABS in 3×3 with a 2 px band -> confidence XC = 0), and the second difference
    /// of the render does not exceed the same measure EDGE_REL·D + EDGE_ABS. One definition of discontinuity for the anchor and flatness.
    static let PLANE_W: Float = 1.0, PLANE_TOL: Float = 0.003, PLANE_S = [16, 48], XYZC_SMOOTH: Float = 4
    static let EDGE_REL: Float = 0.03, EDGE_ABS: Float = 0.02                   // depth edge: jump > 3 %·z + 0.02 units (XYZ anchor and flatness)
    /// Known limitation: a dark semi-transparent layer a few cm in front of a surface whose brightness in the photos changes while walking past
    /// (the filmer's shadow / sheen). A penalty on Σ of gaussian weights in front of the pixel depth cut does not fix it: with the cut from the dominant
    /// gaussian it is almost inactive on a surface made of small disks; with the cut from the opacity median it erodes the surface itself.
    /// A per-gaussian “center in front of the prior at the center pixel” penalty (per view or averaged over views) does not tell layers in front of
    /// a wall from the wall: the prior with confidence XC > 0 covers only about a third of the frame (walls and ceiling have almost no prior, because
    /// da3c disagrees there between frames), and most gaussians a few cm in front of the wall plane that the prior sees lie “on” it. It needs better prior coverage.
    /// Per-frame GX×GY gain map: log multiplier at the nodes, gradient-free
    /// fit from step GM_START (new = (1-BLEND)·old + BLEND·SHRINK·measurement, |log| <= GM_MAX); absorbs auto exposure and
    /// the iPhone's local tone mapping (the same surface is darker seen from afar than up close), which otherwise shows up as dark gaussians.
    /// One map per RGB channel (GC = 3 maps per frame) - auto white balance shifts B/R between frames by up to ~±9 %, which a luminance
    /// map does not remove; it shows up as color blotches on uniform walls from off-trajectory views.
    /// A finer map (e.g. 12×9 from step 0) lowers the training loss but absorbs frame appearance: the model without the map deviates from
    /// the photos more and the blotches on walls stay - hence a coarse 4×3 map from step GM_START.
    /// Every frame also has a gain known before training, from the brightness of its COLMAP points (session/gains.json,
    /// FrameGains.swift; 0 without it), applied from the first step; the map holds what is left beyond it. A recording made with the
    /// camera's global tone mapping differs between frames by that gain alone - one curve for the whole frame - so it is trained
    /// without the map; the map is for recordings with the default local tone mapping, which also changes across the frame.
    static let GX = 4, GY = 3, GC = 3, GM_START = 2000, GM_BLEND: Float = 0.5, GM_SHRINK: Float = 0.8, GM_MAX: Float = 0.25

    /// Kernels/train.metal with the gain map size as #defines.
    static func kernelSource() throws -> String { try "#define TRAIN_GX \(GX)\n#define TRAIN_GY \(GY)\n#define TRAIN_GN \(GX * GY)\n" + Paths.kernel("train") }
    /// Kernels/project.metal with PBWD_COMPACT defined, which adds the training-only kernel pbwd_c (gradients at compact rows).
    static func compactProjectSource() throws -> String { try "#define PBWD_COMPACT\n" + Paths.kernel("project") }

    struct LP {                                                                 // like struct LP in the kernels (field order = memory layout)
        var tolr, rsm, xtol, xabs, fx, fy, cx, cy: Float
        var R: (Float, Float, Float, Float, Float, Float, Float, Float, Float); var t: (Float, Float, Float); var campos: (Float, Float, Float)
        var hasX: Int32; var l1w, nM, nCov, free, ga, gb, xsm: Float
    }
    static let LR_VIG: Float = 1e-3
    var vig: [Float] = [0, 0], vigM: [Float] = [0, 0], vigV: [Float] = [0, 0]   // vignetting: a, b and Adam state (CPU, 2 parameters)
    var gmap = [Float]()                                                        // frame gain maps: frame × GY·GX (log multiplier)
    var frameGain = [Float](), useMap = true                                    // known log gain per frame; whether the maps are fitted (see GX)

    let gpu = GPU.shared
    var model: Gaussians
    let files: PlaceFiles, cams: [[Double]], names: [String], train: [Int], K: [Float]
    var mBufs: [String: MTLBuffer] = [:], vBufs: [String: MTLBuffer] = [:]
    var gacc: MTLBuffer, gcnt: MTLBuffer
    var photoStream: PhotoStream? = nil
    var cap = 0                                                                 // capacity of the model and Adam buffers (rows)
    let gwin: MTLBuffer
    var pool: [String: MTLBuffer] = [:]
    var hotVals = [Float]()                                                     // GPU densification scratch (capacity grows once)

    func buf(_ name: String, _ bytes: Int, zero: Bool = false) -> MTLBuffer {   // reusable scratch buffers (grow when needed)
        if let b = pool[name], b.length >= bytes { if zero { memset(b.contents(), 0, bytes) }; return b }
        let b = gpu.zeros(max(bytes, 4)); pool[name] = b; return b
    }

    let seedPath: String
    init(placeDir: String) throws {
        files = PlaceFiles(placeDir)
        let idx = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex)))
        cams = idx.images.map { $0.c2w }; names = idx.images.map { String($0.name.dropLast(4)) }
        var train = (try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: files.splitJSON))) as! [String: Any])["train"] as! [Int]
        // evaluation (MEMOROOMS_HOLDOUT=N): training frames whose video frame number (f_/b_<n>) is n ≡ N/2 mod N are left out and listed
        // in splat/holdout.json - the same video frames in every run; renders of the result at those poses against their photos measure
        // new views, not the fit to the training frames
        if let n = Int(ProcessInfo.processInfo.environment["MEMOROOMS_HOLDOUT"] ?? ""), n > 1 {
            func heldOut(_ k: Int) -> Bool { (Int(idx.images[k].src.dropFirst(2).prefix(while: { $0.isNumber })) ?? 0) % n == n / 2 }
            let held = train.filter(heldOut)
            train = train.filter { !heldOut($0) }
            try? FileManager.default.createDirectory(atPath: files.splatDir, withIntermediateDirectories: true)
            try JSONSerialization.data(withJSONObject: held.map { String(idx.images[$0].name.dropLast(4)) }).write(to: URL(fileURLWithPath: files.path("splat/holdout.json")))
            print("evaluation: \(held.count) frames left out of training")
        }
        self.train = train
        if let w = (try? Frames.Video.load(files.videoJSON))?.width {
            Trainer.W = min(1280, w); Trainer.H = Trainer.W * 3 / 4
        }
        K = idx.K.map { Float($0 * Double(Trainer.W) / Double(idx.tex[0])) }
        seedPath = files.initPLY; model = try Gaussians(ply: seedPath)   // seed splat from the init step
        try gpu.load(Trainer.kernelSource(), library: "train"); try gpu.load(Paths.kernel("densify"), library: "densify"); try Render.kernels()
        try gpu.load(Trainer.compactProjectSource(), library: "project")                          // backward projection with compact gradients: pbwd_c
        let g = (0..<11).map { exp(-pow(Double($0) - 5, 2) / (2 * 1.5 * 1.5)) }, gs = g.reduce(0, +)
        gwin = gpu.buf(g.map { Float($0 / gs) })
        gacc = gpu.zeros(4); gcnt = gpu.zeros(4)                                // the real ones (sized to capacity) in run()
    }

    func ensureAdam() {
        for (nm, b) in params() where mBufs[nm] == nil || mBufs[nm]!.length < b.length { mBufs[nm] = gpu.zeros(b.length); vBufs[nm] = gpu.zeros(b.length) }
    }

    func dims() -> [(String, Int)] { [("means", 3), ("ls3", 3), ("quats", 4), ("opac", 1), ("dc", 3), ("rest", model.restK * 3)] }

    func params() -> [(String, MTLBuffer)] { [("means", model.means), ("ls3", model.ls3), ("quats", model.quats), ("opac", model.opac), ("dc", model.dc), ("rest", model.rest)] }

    /// Learning rate of a parameter group; positions decay exponentially from LR_MEAN·ext to LR_MEAN·ext·LR_FINAL.
    @inline(__always) func learningRate(_ name: String, _ it: Int, _ steps: Int, _ ext: Float) -> Float {
        switch name {
        case "means": return Trainer.LR_MEAN * ext * pow(Trainer.LR_FINAL, Float(it) / Float(steps))
        case "ls3": return Trainer.LR_SCALE
        case "quats": return Trainer.LR_ROT
        case "opac": return Trainer.LR_OPAC
        case "dc": return Trainer.LR_DC
        default: return Trainer.LR_DC / 20                                      // "rest": higher SH bands
        }
    }

    /// One step on frame `frame` (iteration `it`): render, losses, gradients, Adam. Returns (L1, SSIM, flatness) for the log.
    func step(_ frame: Int, _ it: Int, _ steps: Int, _ ext: Float) throws -> (Float, Float, Float) {
        let W = Trainer.W, H = Trainer.H, n = model.n, c2w = cams[frame]
        // world -> camera: R = rotation of c2w transposed, t = -R·(camera center)
        let R: [Float] = [c2w[0], c2w[4], c2w[8], c2w[1], c2w[5], c2w[9], c2w[2], c2w[6], c2w[10]].map { Float($0) }
        let t: [Float] = (0..<3).map { i in Float(-(c2w[i] * c2w[3] + c2w[4 + i] * c2w[7] + c2w[8 + i] * c2w[11])) }
        let campos = (0..<3).map { j in -(R[j] * t[0] + R[3 + j] * t[1] + R[6 + j] * t[2]) }
        let cp: [Float] = R + t + K + [Float(W), Float(H)] + campos                // camera constants (setBytes, no buffer)
        // culling and selecting visible ones (scan on the GPU)
        let vis = buf("vis", n), visu = buf("visu", 4 * n), off = buf("off", 4 * n), tot = buf("tot", 4)
        gpu.batch { cb in
            gpu.run("cull", n, [model.means, model.ls3, cp, vis, Int32(n)], cmd: cb)
            gpu.run("vis_u32", n, [vis, visu, Int32(n)], cmd: cb)
            gpu.run1("scan_excl", [visu, off, Int32(n), tot], cmd: cb)
        }
        let ns = Int(tot.ptr(UInt32.self)[0]); let sel = buf("sel", 4 * ns)
        let NPL = 11, ip: [Int32] = [Int32(ns), Int32(model.deg), Int32(model.restK), Int32(NPL)]
        let m2 = buf("m2", ns * 8), con = buf("con", ns * 12), rad = buf("rad", ns * 4), z = buf("z", ns * 4), vis2 = buf("vis2", ns), pl = buf("pl", ns * NPL * 4)
        let col = buf("col", ns * 12), nc = buf("nc", ns * 12), kd = buf("kd", ns * 4), lrx = buf("lrx", ns * 4), op = buf("op", ns * 4), ft = buf("ft", ns * 24)
        gpu.batch { cb in
            gpu.run("compact", n, [vis, off, sel, Int32(n)], cmd: cb)
            gpu.run("pfwd", ns, [model.means, model.ls3, model.quats, model.dc, model.rest, sel, cp, ip, m2, con, rad, z, vis2, pl, col, nc, kd, lrx], cmd: cb)
            gpu.run("gather_xyz", ns, [model.opac, sel, col, model.means, op, ft, Int32(ns)], cmd: cb)
        }
        let (gidx, starts, counts, _) = try TileSort.bin(m2, rad, vis2, kd, n: ns, W: W, H: H)
        let tw = (W + 15) / 16, th = (H + 15) / 16, nt = tw * th, F = 6
        let out = buf("out", nt * 256 * F * 4), outz = buf("outz", nt * 256 * 32), T = buf("T", nt * 256 * 4), ncon = buf("ncon", nt * 256 * 4)
        let imax = buf("imax", nt * 256 * 12), zc = buf("zc", nt * 256 * 4, zero: true), cam: [Float] = K + [0.1, 1.5]
        // photo, mask, frame maps
        let fr = photoStream!.take(it - 1); defer { photoStream!.release() }       // frame prepared in the background (Metal buffers, no copy)
        let gt8 = fr.photo, mb = fr.mask, wsmB = fr.rangeWeights, hasX = fr.hasX, XZ = fr.targetDepth, XC = fr.targetConfidence
        let npx = W * H, Wo = W - 10, Ho = H - 10, nm = Wo * Ho                 // nm: pixels of the SSIM map (11×11 window, no padding)
        // acc (GPU sums): 0 ΣM, 1 Σ covered·M, 2 L1, 3 SSIM, 4 depth range, 5 XYZ anchor, 6 Σ anchor weight, 7 needles, 8 free space,
        // 9-10 dL/d(vignette a, b), 11 flatness, 16.. gain map fit (per cell and channel: Σ log ratio, then per cell: pixel count)
        let X = buf("X", 12 * npx), Y = buf("Y", 12 * npx), Mf = buf("Mf", 4 * npx), acc = buf("acc", 4 * (16 + 4 * Trainer.GX * Trainer.GY), zero: true)
        let gcf = buf("gcf", 36 * nm)
        let dX = buf("dX", 12 * npx)
        let gi = buf("gi", nt * 256 * F * 4), gz = buf("gz", nt * 256 * 32), gT = buf("gT", nt * 256 * 4)
        let vg: [Float] = [vig[0], vig[1], K[2], K[3]], NG = Trainer.GX * Trainer.GY, fitMap = useMap && it >= Trainer.GM_START
        gpu.batch { cb in
            gpu.run("fwd4", nt * 256, [m2, con, op, ft, pl, gidx, starts, counts, out, outz, T, ncon, Int32(tw), Int32(F), Float(1e-4), cam, zc, imax], cmd: cb)
            if fitMap { gpu.run("gfit", npx, [out, gt8, mb, acc, Int32(W), Int32(H), Int32(tw), vg], cmd: cb) }
        }
        let NC = NG * Trainer.GC                                                // gain map floats per frame
        if fitMap {                                                             // per-channel frame gain map: measurement in cells -> blend with the old one
            let sums = acc.floats(16 + 4 * NG), cellPx = Float(npx) / Float(NG)
            for cell in 0..<NG { for ch in 0..<Trainer.GC {
                let cnt = sums[16 + 3 * NG + cell]
                // the measurement is the whole gain; the map keeps its part beyond the frame's known gain
                let fit: Float = cnt > 0.05 * cellPx ? sums[16 + 3 * cell + ch] / cnt - frameGain[frame] : 0, i = frame * NC + 3 * cell + ch
                let blended = (1 - Trainer.GM_BLEND) * gmap[i] + Trainer.GM_BLEND * Trainer.GM_SHRINK * fit
                gmap[i] = min(max(blended, -Trainer.GM_MAX), Trainer.GM_MAX)
            } }
            // gauge: mean of maps over frames = 0 at every node and channel - the maps carry only differences between frames, and the mean
            // brightness and color of the recording is held by the model (without this the model drifts brighter than the photos, and the maps mask it)
            let nf = gmap.count / NC; var mean = [Float](repeating: 0, count: NC)
            for f in 0..<nf { for j in 0..<NC { mean[j] += gmap[f * NC + j] } }
            for j in 0..<NC { mean[j] /= Float(max(nf, 1)) }
            for f in 0..<nf { for j in 0..<NC { gmap[f * NC + j] -= mean[j] } }
        }
        let gm = gmap[(frame * NC)..<(frame * NC + NC)].map { $0 + frameGain[frame] }
        gpu.batch { cb in
            gpu.run("prep", npx, [out, T, gt8, mb, X, Y, Mf, acc, Int32(W), Int32(H), Int32(tw), vg, gm], cmd: cb)
        }
        let maskSums = acc.floats(3); let nM = maskSums[0], nCov = maskSums[1]
        let dLdS = Float(-0.2 / Double(3 * nm)); _ = Ho
        var lp = LP(tolr: Trainer.RANGE_TOL, rsm: Trainer.RANGE_SMOOTH, xtol: Trainer.XYZC_TOL, xabs: Trainer.XYZC_ABS, fx: K[0], fy: K[1], cx: K[2], cy: K[3],
                    R: (R[0], R[1], R[2], R[3], R[4], R[5], R[6], R[7], R[8]), t: (t[0], t[1], t[2]), campos: (campos[0], campos[1], campos[2]), hasX: hasX ? 1 : 0,
                    l1w: 0.8 / (max(nM, 1) * 3), nM: nM, nCov: nCov, free: Trainer.FREE, ga: vig[0], gb: vig[1], xsm: Trainer.XYZC_SMOOTH)
        let lpb = Data(bytes: &lp, count: MemoryLayout<LP>.stride)
        let glrx = buf("glrx", ns * 4), pC = buf("pC", 48 * npx)
        let psc: [Int32] = Trainer.PLANE_S.map { Int32(max(2, $0 * W / 1280)) }, pw = Trainer.PLANE_W / max(nM, 1)
        gpu.batch { cb in
            gpu.run("ssim_fwd", 3 * nm, [X, Y, gcf, acc, gwin, Int32(W), Int32(H), dLdS], cmd: cb)
            gpu.run("ssim_bwd", 3 * npx, [gcf, X, Y, dX, gwin, Int32(W), Int32(H)], cmd: cb)
            gpu.run("grads", npx, [out, outz, T, X, Y, Mf, dX, wsmB, fr.freeSpaceDepth, XZ, XC, gi, gz, gT, acc, lpb, Int32(W), Int32(H), Int32(tw), gm], cmd: cb)
            gpu.run("xyz_norm", nt * 256, [gi, gT, acc, Int32(nt * 256)], cmd: cb)
            gpu.run("plane_c", npx, [out, outz, T, Mf, wsmB, XC, pC, acc, Int32(W), Int32(H), Int32(tw), psc, Trainer.PLANE_TOL, [Trainer.EDGE_REL, Trainer.EDGE_ABS]], cmd: cb)
            gpu.run("plane_g", npx, [pC, out, T, gi, gT, Int32(W), Int32(H), Int32(tw), psc, pw], cmd: cb)
            gpu.run("dext", ns, [lrx, glrx, acc, Int32(ns), Float(log(Trainer.DEXT_RATIO))], cmd: cb)
        }
        // backward
        let dm = buf("dm", ns * 8, zero: true), dcn = buf("dcn", ns * 12, zero: true), dop = buf("dop", ns * 4, zero: true), dft = buf("dft", ns * 24, zero: true)
        let dpl = buf("dpl", ns * NPL * 4, zero: true), dmabs = buf("dmabs", ns * 8, zero: true), tend = buf("tend", nt * 4)
        let gcol = buf("gcol", ns * 12), zero3 = buf("zero3", ns * 12, zero: true), zero1 = buf("zero1", ns * 4, zero: true)
        var grads = [String: MTLBuffer]()
        for (name, width) in dims() { grads[name] = buf("g_" + name, 4 * width * ns) }   // compact gradients: visible only (pbwd_c / post write every row)
        let inv = buf("inv", 4 * n)                                             // model row -> visible row (-1: not visible)
        gpu.batch { cb in
            gpu.run("tend", nt, [ncon, tend, Int32(nt)], cmd: cb)
            gpu.runGroups("bwd4", nt, 256, [m2, con, op, ft, pl, gidx, starts, tend, gi, gz, gT, T, ncon, dm, dcn, dop, dft, dpl, Int32(tw), Int32(F), cam, zc, imax, dmabs], cmd: cb)
            gpu.run("post", ns, [sel, dop, op, dft, gcol, grads["opac"]!, Int32(ns)], cmd: cb)
            gpu.run("inv_fill", n, [inv, Int32(n)], cmd: cb); gpu.run("inv_set", ns, [sel, inv, Int32(ns)], cmd: cb)
            gpu.run("pbwd_c", ns, [model.means, model.ls3, model.quats, model.dc, model.rest, sel, cp, ip, dm, dcn, zero1, dpl, gcol, zero3,
                                 grads["means"]!, grads["ls3"]!, grads["quats"]!, grads["dc"]!, grads["rest"]!, glrx], cmd: cb)
            gpu.run("post2", ns, [sel, dft, grads["means"]!, dm, gacc, gcnt, Int32(ns), Float(W) / 2], cmd: cb)
            // Adam
            let tt = Float(it), bc1 = 1 - pow(Float(0.9), tt), bc2s = sqrt(1 - pow(Float(0.999), tt))
            for (name, b) in params() {
                let width = dims().first { $0.0 == name }!.1
                let lr = learningRate(name, it, steps, ext)
                if width > 0 { gpu.run("adam_s", n * width, [b, grads[name]!, inv, mBufs[name]!, vBufs[name]!, lr, bc1, bc2s, Int32(n), Int32(width)], cmd: cb) }
            }
            gpu.run("qnorm", n, [model.quats, Int32(n)], cmd: cb)
            gpu.run("thick3", n, [model.ls3, Int32(n), Trainer.LOG_THIN], cmd: cb)
        }
        if let dp = ProcessInfo.processInfo.environment["LSP_DUMP_GRADS"], it == 1 {    // diagnostics: first-step gradients
            let sp = sel.ptr(Int32.self)
            for (name, width) in dims() {                                        // compact -> full (n rows)
                var full = [Float](repeating: 0, count: width * n); let gp = grads[name]!.ptr(Float.self)
                for i in 0..<ns { for c in 0..<width { full[Int(sp[i]) * width + c] = gp[i * width + c] } }
                try full.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(dp)_\(name).f32")) }
            }
            try Data(bytes: dm.contents(), count: ns * 8).write(to: URL(fileURLWithPath: "\(dp)_m2.f32"))
            try Data(bytes: gi.contents(), count: nt * 256 * F * 4).write(to: URL(fileURLWithPath: "\(dp)_gi.f32"))
            try Data(bytes: gz.contents(), count: nt * 256 * 32).write(to: URL(fileURLWithPath: "\(dp)_gz.f32"))
            try Data(bytes: gT.contents(), count: nt * 256 * 4).write(to: URL(fileURLWithPath: "\(dp)_gT.f32"))
            try Data(bytes: sel.contents(), count: ns * 4).write(to: URL(fileURLWithPath: "\(dp)_sel.i32"))
            print("step 1 gradients (frame \(frame)) -> \(dp)_*"); exit(0)
        }
        let sums = acc.floats(12)
        do {                                                                    // Adam for vignetting (a, b) on the CPU
            let tt = Float(it), bc1 = 1 - pow(Float(0.9), tt), bc2s = sqrt(1 - pow(Float(0.999), tt))
            for j in 0..<2 {
                let g = sums[9 + j]; vigM[j] = 0.9 * vigM[j] + 0.1 * g; vigV[j] = 0.999 * vigV[j] + 0.001 * g * g
                vig[j] -= Trainer.LR_VIG / bc1 * vigM[j] / (sqrt(vigV[j]) / bc2s + 1e-15)
            }
        }
        return (sums[2] / max(nM, 1) / 3, sums[3] / Float(3 * nm), sums[11] * pw)
    }

    /// Process memory statistics (resident_size = memory in use).
    static func taskInfo() -> mach_task_basic_info {
        var ti = mach_task_basic_info(); var cnt = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
        _ = withUnsafeMutablePointer(to: &ti) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(cnt)) { task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &cnt) } }
        return ti
    }

    /// Training; result <out>/<name>.ply (name nil: splat_<steps>).
    func run(steps: Int, out: String, name: String? = nil, comments: [String] = []) throws {
        let t0 = Date()
        if model.deg < Trainer.SH_DEG {                                         // SH degree 3 (new coefficients 0)
            let newK = (Trainer.SH_DEG + 1) * (Trainer.SH_DEG + 1) - 1, oldK = model.restK, newRest = gpu.zeros(4 * model.n * newK * 3)
            if oldK > 0 {                                                       // copy the existing coefficients to the start of each wider row
                let src = model.rest.ptr(Float.self), dst = newRest.ptr(Float.self)
                for i in 0..<model.n { for k in 0..<(oldK * 3) { dst[i * newK * 3 + k] = src[i * oldK * 3 + k] } }
            }
            model.rest = newRest; model.restK = newK; model.deg = Trainer.SH_DEG
        }
        // capacity: start × 1.25 (up to MAX_GAUSS, but not less than start - the seed splat is sometimes larger than MAX_GAUSS, then no densification),
        // grows ×1.5 when needed (rarely)
        cap = max(model.n, min(Trainer.MAX_GAUSS, Int(Double(model.n) * 1.25)))
        model.reserve(cap); gacc = gpu.zeros(4 * cap); gcnt = gpu.zeros(4 * cap)
        // scene extent: 2 × median distance of the gaussians from their centroid
        let mh = model.meansHost(), n0 = model.n
        var centroid = [0.0, 0.0, 0.0]; for i in 0..<n0 { for c in 0..<3 { centroid[c] += Double(mh[3 * i + c]) } }; centroid = centroid.map { $0 / Double(n0) }
        var dist = [Double](repeating: 0, count: n0)
        for i in 0..<n0 { var s2 = 0.0; for c in 0..<3 { let d = Double(mh[3 * i + c]) - centroid[c]; s2 += d * d }; dist[i] = s2.squareRoot() }
        let ext = Float(median(dist) * 2)
        print("start: \(model.n) gaussians (seed splat)")
        ensureAdam()
        var densT = 0.0, densN = 0
        var rng = SplitMix(0), srng = SplitMix(1), order = [Int](), schedule = [Int]()     // frame order up front (the photo stream reads it in the background)
        for _ in 0..<steps {                                                    // consecutive random permutations of the training frames
            if order.isEmpty { order = rng.permutation(train) }
            schedule.append(order.removeLast())
        }
        photoStream = PhotoStream(files: files, names: names, schedule: schedule, W: Trainer.W, H: Trainer.H, rsm: Trainer.RANGE_SMOOTH,
                                  win: max(3, Int(Double(Trainer.RANGE_WIN) * Double(Trainer.W) / 640) | 1))
        print("training frames \(train.count); frame data prepared in the background")
        gmap = [Float](repeating: 0, count: cams.count * Trainer.GX * Trainer.GY * Trainer.GC)
        frameGain = [Float](repeating: 0, count: cams.count)
        if let saved = FrameGains.load(files.sessionGains), saved.gains.count == cams.count {
            frameGain = saved.gains; useMap = !saved.globalToneMapping
            print("frame gains: \(saved.gains.count) from the session; tone mapping \(saved.globalToneMapping ? "global: no gain maps" : "local: gain maps on top")")
        }
        var tp = Date(); var l1s: Float = 0, sss: Float = 0, pls: Float = 0
        for it in 1...steps {
            let frame = schedule[it - 1]
            let (l1, ss, pl) = try autoreleasepool { try step(frame, it, steps, ext) }; l1s += l1; sss += ss; pls += pl
            if Trainer.DENSIFY_FROM <= it && Double(it) <= Trainer.DENSIFY_UNTIL_FRAC * Double(steps) && it % Trainer.DENSIFY_EVERY == 0 {
                let td = Date()
                let (pruned, clones, splits) = autoreleasepool { densifyGPU(ext, &srng) }   // old buffers freed immediately (otherwise a GB leak every 200 steps)
                densT += Date().timeIntervalSince(td); densN += 1
                if it % (Trainer.DENSIFY_EVERY * 10) == 0 { print("  densification \(it): pruned \(pruned), clones \(clones), splits \(splits) -> \(model.n)") }
            }
            if it % 100 == 0 {
                Progress.report(Double(it) / Double(steps))
                let ti = Trainer.taskInfo()
                let gabs = gmap.reduce(0) { $0 + abs($1) } / Float(max(gmap.count, 1))
                print(String(format: "progress: step %d/%d, %.3f s/step, gaussians %d, L1 %.4f, SSIM %.4f, flatness %.5f, vignette %.4f %.4f, map |log| %.3f; memory: process %.2f GB, GPU %.2f GB",
                             it, steps, Date().timeIntervalSince(tp) / 100, model.n, l1s / 100, sss / 100, pls / 100, vig[0], vig[1], gabs,
                             Double(ti.resident_size) / 1e9, Double(gpu.dev.currentAllocatedSize) / 1e9))
                tp = Date(); l1s = 0; sss = 0; pls = 0
            }
        }
        try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
        let file = name ?? "splat_\(String(format: "%05d", steps))"
        if name != nil { try? FileManager.default.removeItem(atPath: seedPath) }   // pipeline run (result <place name>.ply): seed splat no longer needed - saves disk space
        try model.save(ply: "\(out)/\(file).ply", comments: comments.isEmpty ? [] : comments + Library.eyeComment(Library.eye(model, placeDir: files.dir)))
        if name == nil {                                                        // diagnostics (train <place> <steps>); not needed in a pipeline run - nobody reads them
            try "{\"vignette\": [\(vig[0]), \(vig[1])], \"gainmap\": [\(Trainer.GX), \(Trainer.GY), \(Trainer.GC)]}\n".write(toFile: "\(out)/train.json", atomically: true, encoding: .utf8)
            try gmap.withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: "\(out)/gainmap.f32")) }   // frame × GY·GX × channel log multiplier (diagnostics)
        }
        print(String(format: "densification: %d times, avg %.3f s; vignetting a %.4f b %.4f (frame corner %.3f)", densN, densT / Double(max(densN, 1)), vig[0], vig[1], 1 + vig[0] + vig[1]))
        print(String(format: "DONE: %d gaussians -> %@; %.0f s", model.n, out, Date().timeIntervalSince(t0)))
    }
}
