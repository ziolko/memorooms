// Step 10: photometric calibration of the training frames (recordings with the camera's global tone mapping only). Locked exposure does
// not keep the iPhone's rendering fixed: every frame gets its own global tone curve that follows the scene (a lamp in view darkens the
// mid-tones by up to ~2 stops), plus a small color cast; the lens adds color vignetting. Training on such frames turns the differences
// into geometry (grey layers in front of white walls). Here they are measured from the frames themselves, before training and
// independently of the splat, and the frames are re-rendered onto one shared look:
//   - pairs: a sample pixel of frame i with its consistent depth (da3c) -> world point -> frame j, kept when j's depth there agrees
//     (visible, not occluded); frames i+1..i+16 of the same recording (the end of one recording and the start of the next are not
//     neighbours: the light may differ between them) and up to LOOPS frames far apart in time that see the same surface (they close the loops);
//   - tone curves: g_k(code) = log2 luminance = g0(code) + h_k(code), h_k piecewise linear over NODES; equations g_i(code in i) =
//     g_j(code in j) per 4-code bin (median, both directions); smoothness over time within a recording (LT) and codes (LC), nodes with little data pulled
//     to the shared curve (SUP_MIN), h_k = o_k + d_k with o_k the known level of the frame's recording (-log2 of its locked exposure
//     time × ISO from recording.json, mean 0 over the frames; 0 when unknown) so that the priors pull towards that level and the
//     recordings' different exposure needs no matching points, mean of h over frames = 0 at every node (a nearly hard constraint, GAUGE_WEIGHT); Huber IRLS,
//     Jacobi-preconditioned CGLS;
//   - color: per-frame offsets of log(R/G), log(B/G) from the pairs' median differences on bright surfaces (least squares, mean 0,
//     weak smoothness over time, a prior towards 0, capped at ±CHROMA_MAX); color vignetting log(R/G), log(B/G) = k·r² from the same samples (r² normalized to the corner);
//   - re-rendering: luminance from the frame's curve to the typical curve (median of the curves per code), channel ratios kept, the
//     color casts removed (luminance kept), clipped at 255 (highlights brighter than white in the typical look are white, not masked).
// When many curves come out flat, the step leaves the frames as they are.
// Writes <place>/session/photometric.json (curves, typical curve, color terms) and session/frames_cal/<frame>.jpg (training frames,
// PhotoStream prefers them); with them training uses no frame gains and no gain maps.
import Foundation
import MemoroomsShared

enum Photometric {
    static let NODES: [Int] = Array(stride(from: 0, to: 256, by: 16)) + [255]
    static let LT = 3.0, LC = 1.0, LR = 0.01, SUP_MIN = 20.0, HUBER = 0.1, GAUGE = 10.0
    /// weight of the curves' gauge rows (mean of h over the frames = 0 at every node): a nearly hard constraint - only the differences
    /// between frames are measured, and with a weak gauge flattening every curve at once satisfies every equation (light that changed
    /// during the recording then drove most curves flat)
    static let GAUGE_WEIGHT = 1e6
    static let STRIDE = 4, EDGE: UInt8 = 12, GATE: Float = 0.05, MIN_BIN = 20, MIN_VISIBLE = 500, MIN_SHARE: Float = 0.15
    static let GAPS = [1, 2, 4, 8, 16], LOOPS = 4, LOOP_DT = 2.0, LOOP_OVERLAP: Float = 0.3, LOOP_PROBES = 300
    static let CHROMA_MIN = 200, CHROMA_SMOOTH = 0.3, RADIAL_MAX: Float = 0.15
    /// color offsets: weak prior towards 0 (0.3 of an average pair) and a cap - real casts are a few percent
    static let CHROMA_PRIOR = 0.3, CHROMA_MAX = 0.05
    /// reliability check: more than FLAT_SHARE of the frames with a curve flat over more than FLAT_CODES codes in FLAT_FROM..<FLAT_TO
    /// -> no calibration
    static let FLAT_FROM = 16, FLAT_TO = 240, FLAT_CODES = 24, FLAT_SHARE = 0.1
    static let JPEG_QUALITY = 95

    /// session/photometric.json: per frame (session order) the tone curve as log2 luminance per code, the typical curve, the per-frame
    /// color offsets [log(R/G), log(B/G)] and the color vignetting k (r² normalized by cx² + cy² at the tex size).
    struct Saved: Codable {
        let names: [String]; let curves: [[Float]]; let typical: [Float]; let chroma: [[Float]]; let radial: [Float]; let texW: Int; let cx, cy, r2norm: Float
    }

    /// Known log2 level per frame: -log2(exposure time × ISO) of its recording's locked settings, minus the mean over the frames
    /// (zeros when any recording lacks them: the curves then find the levels from the matched pixels alone).
    static func exposureLevels(placeDir: String, recording: [Int]) -> [Double] {
        let perRecording = Recordings.of(placeDir).map { video -> Double? in
            let folder = (video as NSString).deletingLastPathComponent
            guard let data = FileManager.default.contents(atPath: "\(folder)/\(RecordingInfo.fileName)"),
                  let info = try? JSONDecoder().decode(RecordingInfo.self, from: data),
                  let time = info.exposure, let iso = info.iso, time > 0, iso > 0 else { return nil }
            return -log2(time * iso)
        }
        guard !perRecording.isEmpty, perRecording.allSatisfy({ $0 != nil }), recording.allSatisfy({ $0 < perRecording.count }) else {
            return [Double](repeating: 0, count: recording.count)
        }
        let level = recording.map { perRecording[$0]! }, mean = level.reduce(0, +) / Double(max(level.count, 1))
        return level.map { $0 - mean }
    }

    static func load(_ files: PlaceFiles) -> Saved? {
        guard let d = FileManager.default.contents(atPath: files.photometric) else { return nil }
        return try? JSONDecoder().decode(Saved.self, from: d)
    }

    static func run(placeDir: String) throws {
        let files = PlaceFiles(placeDir), fm = FileManager.default, t0 = Date()
        try? fm.removeItem(atPath: files.photometric); try? fm.removeItem(atPath: files.framesCalDir)
        guard let gains = FrameGains.load(files.sessionGains), gains.globalToneMapping else {
            print("recording without global tone mapping: frames not calibrated (the gain maps handle it in training)"); return
        }
        let index = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex)))
        let W = index.tex[0], H = index.tex[1], NF = index.images.count, names = index.images.map { String($0.name.dropLast(4)) }
        let K = index.K.map(Float.init), times = index.images.map(\.t)
        let recording = index.images.map { Recordings.number($0.src) }   // neighbours in time and time smoothness only within one recording
        let cams: [(R: [Float], C: [Float])] = index.images.map { im in
            let m = im.c2w.map(Float.init); return ([m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10]], [m[3], m[7], m[11]])
        }
        // frames at the tex size (BGR), their gray and 3×3 gradient, consistent depth
        var tex = [[UInt8]](repeating: [], count: NF), gray = tex, grad = tex, depth = [[Float]?](repeating: nil, count: NF)
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: NF) { k in
            guard let im = try? Image8.read(files.sessionTex(names[k])), im.w == W, im.h == H else { return }
            let g = im.gray().px, gr = gradient(g, W, H)
            let z = try? Split.readDepth(files.depthDA3CFile(names[k]), W * H)
            lock.withLock { tex[k] = im.px; gray[k] = g; grad[k] = gr; depth[k] = z }
        }
        let missing = tex.filter(\.isEmpty).count
        print("\(NF) frames (\(missing) unreadable), \(depth.compactMap { $0 }.count) with consistent depth")
        Progress.report(0.1)

        // samples and pairs
        let geo = Geo(W: W, H: H, K: K, cams: cams, depth: depth)
        var perFrame = [FrameResult](repeating: FrameResult(), count: NF)
        DispatchQueue.concurrentPerform(iterations: NF) { i in
            let r = pairsOf(i, geo, tex: tex, gray: gray, grad: grad, times: times, recording: recording, NF: NF)
            lock.withLock { perFrame[i] = r }
        }
        let eqs = perFrame.flatMap(\.curve), chromaPairs = perFrame.flatMap(\.chroma)
        let nPairs = perFrame.reduce(0) { $0 + $1.pairs }, nLoops = perFrame.reduce(0) { $0 + $1.loops }
        print("pairs \(nPairs) (revisits \(nLoops)); curve equations \(eqs.count); color pairs \(chromaPairs.count); connected parts \(connectedParts(eqs, NF).prefix(6))")
        Progress.report(0.4)

        // tone curves
        let NN = NODES.count, g0 = (0..<256).map { c -> Double in
            let e = Double(c) / 255; return log2(max(e < 0.081 ? e / 4.5 : pow((e + 0.099) / 1.099, 1 / 0.45), 1e-5))
        }
        func basis(_ c: Double) -> (Int, Double) {
            let cc = min(max(c, 0), 255); var i0 = 0
            while i0 < NN - 2 && Double(NODES[i0 + 1]) <= cc { i0 += 1 }
            return (i0, (cc - Double(NODES[i0])) / Double(NODES[i0 + 1] - NODES[i0]))
        }
        func g0At(_ c: Double) -> Double { let cc = min(max(c, 0), 255), i = min(Int(cc), 254), f = cc - Double(i); return g0[i] * (1 - f) + g0[i + 1] * f }
        let level = exposureLevels(placeDir: placeDir, recording: recording)
        if let lo = level.min(), let hi = level.max(), hi - lo > 0.01 { print(String(format: "recordings' exposure levels differ by %.2f stop (used as the curves' starting levels)", hi - lo)) }
        var A = Sparse(cols: NF * NN)
        var support = [Double](repeating: 0, count: NF * NN)
        for e in eqs {
            let (a0, fa) = basis(Double(e.ci)), (b0, fb) = basis(Double(e.cj))
            A.add([e.i * NN + a0, e.i * NN + a0 + 1, e.j * NN + b0, e.j * NN + b0 + 1], [1 - fa, fa, -(1 - fb), -fb], g0At(Double(e.cj)) - g0At(Double(e.ci)) - (level[e.i] - level[e.j]), Double(e.w))
            support[e.i * NN + a0] += Double(e.w) * (1 - fa); support[e.i * NN + a0 + 1] += Double(e.w) * fa
            support[e.j * NN + b0] += Double(e.w) * (1 - fb); support[e.j * NN + b0 + 1] += Double(e.w) * fb
        }
        // data rows: residual multiplied by √n / mean √n (weight on the squared residual: its square), as validated (tonegt/calib_depth.py)
        let nData = A.rows, meanW = A.w.reduce(0, +) / Double(max(nData, 1))
        for r in 0..<nData { A.w[r] = (A.w[r] / meanW) * (A.w[r] / meanW) }
        for k in 0..<max(NF - 1, 0) where recording[k] == recording[k + 1] { for n in 0..<NN { A.add([k * NN + n, (k + 1) * NN + n], [LT, -LT], 0, 1) } }
        for k in 0..<NF { for n in 0..<NN { let wr = max(0, 1 - support[k * NN + n] / SUP_MIN); if wr > 0 { A.add([k * NN + n], [wr], 0, 1) } } }
        for k in 0..<NF {
            for n in 1..<(NN - 1) { A.add([k * NN + n - 1, k * NN + n, k * NN + n + 1], [LC, -2 * LC, LC], 0, 1) }
            for n in 0..<NN { A.add([k * NN + n], [LR], 0, 1) }
        }
        for n in 0..<NN { A.add((0..<NF).map { $0 * NN + n }, [Double](repeating: GAUGE / Double(NF), count: NF), 0, GAUGE_WEIGHT) }
        let w0 = A.w; var x = [Double](repeating: 0, count: NF * NN), residual = [Double]()
        for _ in 0..<4 {                                                       // Huber IRLS on the data rows
            x = A.solve(start: x)
            residual = A.residuals(x, rows: nData)
            for r in 0..<nData { A.w[r] = w0[r] * min(1, HUBER / max(abs(residual[r]), 1e-9)) }
        }
        for k in 0..<NF { for n in 0..<NN { x[k * NN + n] += level[k] } }   // h = o + d
        var curves = [[Float]](repeating: [], count: NF)
        for k in 0..<NF {
            var g = (0..<256).map { c -> Double in let (i0, f) = basis(Double(c)); return g0[c] + x[k * NN + i0] * (1 - f) + x[k * NN + i0 + 1] * f }
            for c in 1..<256 { g[c] = max(g[c], g[c - 1]) }                    // monotone: a higher code never means less light
            curves[k] = g.map(Float.init)
        }
        // reliability: a curve that stays flat over many codes means the data could not pin it - then the frames are left as they are
        // (gains in training)
        let flatFrames = curves.filter { g in (FLAT_FROM..<FLAT_TO).filter { g[$0 + 1] - g[$0] < 1e-6 }.count > FLAT_CODES }.count
        if Double(flatFrames) > FLAT_SHARE * Double(NF) {
            print(String(format: "calibration unreliable: %d of %d frame curves flat over more than %d codes - frames not calibrated (training uses frame gains)", flatFrames, NF, FLAT_CODES))
            return
        }
        let typical = (0..<256).map { c in median(curves.map { $0[c] }) }
        let absRes = residual.map(abs).sorted(), shift = curves.map { $0[160] - typical[160] }.sorted()
        print(String(format: "tone curves: data residual median %.3f stop, p90 %.3f; frame shift at code 160 p5 %+.2f, p95 %+.2f stop",
                     pct(absRes, 0.5), pct(absRes, 0.9), pct(shift, 0.05), pct(shift, 0.95)))
        Progress.report(0.55)

        // color: per-frame offsets, then the color vignetting with them removed
        var chroma = [[Float]](repeating: [0, 0], count: NF), radial: [Float] = [0, 0]
        if !chromaPairs.isEmpty {
            let meanCW = chromaPairs.reduce(0.0) { $0 + Double($1.w) } / Double(chromaPairs.count)
            for ch in 0..<2 {
                var C = Sparse(cols: NF)
                for p in chromaPairs { C.add([p.i, p.j], [1, -1], Double(p.d[ch]), Double(p.w * p.w)) }      // weights on squared residuals
                C.add(Array(0..<NF), [Double](repeating: GAUGE / Double(NF), count: NF), 0, meanCW * meanCW)
                for k in 0..<NF { C.add([k], [1], 0, (CHROMA_PRIOR * meanCW) * (CHROMA_PRIOR * meanCW)) }   // pulled to 0 where pairs are few
                for k in 0..<max(NF - 1, 0) where recording[k] == recording[k + 1] { C.add([k, k + 1], [1, -1], 0, (CHROMA_SMOOTH * meanCW) * (CHROMA_SMOOTH * meanCW)) }
                let off = C.solve(start: [Double](repeating: 0, count: NF))
                for k in 0..<NF { chroma[k][ch] = Float(min(max(off[k], -CHROMA_MAX), CHROMA_MAX)) }
                var sxy = 0.0, sxx = 0.0
                for p in chromaPairs { sxy += Double(p.sxy[ch]) - Double(chroma[p.i][ch] - chroma[p.j][ch]) * Double(p.sx[ch]); sxx += Double(p.sxx[ch]) }
                radial[ch] = Float(sxx > 0 ? sxy / sxx : 0)
            }
        }
        let offR = chroma.map { $0[0] }.sorted(), offB = chroma.map { $0[1] }.sorted()
        print(String(format: "color: frame offsets R/G p5 %+.1f %%, p95 %+.1f %%; B/G p5 %+.1f %%, p95 %+.1f %%; vignetting center -> corner R/G %+.2f %%, B/G %+.2f %%",
                     pct(offR, 0.05) * 100, pct(offR, 0.95) * 100, pct(offB, 0.05) * 100, pct(offB, 0.95) * 100, radial[0] * 100, radial[1] * 100))
        let saved = Saved(names: names, curves: curves, typical: typical, chroma: chroma, radial: radial, texW: W, cx: K[2], cy: K[3], r2norm: K[2] * K[2] + K[3] * K[3])
        Progress.report(0.6)

        // re-rendered training frames
        try fm.createDirectory(atPath: files.framesCalDir, withIntermediateDirectories: true)
        var done = 0, failures = 0
        DispatchQueue.concurrentPerform(iterations: NF) { k in
            let ok = (try? rerender(k, saved, files: files)) != nil
            lock.withLock {
                done += 1; if !ok { failures += 1 }
                if done % 20 == 0 { Progress.report(0.6 + 0.4 * Double(done) / Double(NF)) }
            }
        }
        if failures > 0 { throw Fail("\(failures) frames could not be re-rendered") }
        try JSONEncoder().encode(saved).write(to: URL(fileURLWithPath: files.photometric))
        print(String(format: "DONE: %d frames re-rendered to the typical look -> %@; %.0f s", NF, files.framesCalDir, Date().timeIntervalSince(t0)))
    }

    /// Frame k's training photo: from its original (session/frames, 1920×1440) onto the typical curve, color casts removed.
    static func rerender(_ k: Int, _ s: Saved, files: PlaceFiles) throws {
        let name = s.names[k]
        var im = try Image8.read(files.sessionFrame(name))
        let w = im.w, h = im.h, texScale = Float(s.texW) / Float(w)            // tex coordinates per frame pixel (the color terms are at the tex size)
        // luma (1/16 code steps) -> new luma / luma, through the frame's curve and the inverse of the typical curve
        let curve = s.curves[k], typical = strictlyIncreasing(s.typical)
        var ratio = [Float](repeating: 1, count: 255 * 16 + 1)
        for q in 0..<ratio.count {
            let y = Float(q) / 16, l = interp(y, curve), yn = inverseInterp(l, typical)
            ratio[q] = yn / max(y, 1)
        }
        let offR = s.chroma[k][0], offB = s.chroma[k][1], kR = s.radial[0], kB = s.radial[1]
        im.px.withUnsafeMutableBufferPointer { px in
            for yy in 0..<h {
                let ty = (Float(yy) + 0.5) * texScale - s.cy, ty2 = ty * ty
                for xx in 0..<w {
                    let o = 3 * (yy * w + xx)
                    let b = Float(px[o]), g = Float(px[o + 1]), r = Float(px[o + 2])
                    let y = 0.114 * b + 0.587 * g + 0.299 * r, rt = ratio[min(Int(y * 16 + 0.5), ratio.count - 1)]
                    let tx = (Float(xx) + 0.5) * texScale - s.cx, r2 = (tx * tx + ty2) / s.r2norm
                    let gr = exp(-(offR + kR * r2)), gb = exp(-(offB + kB * r2)), gg = 1 / (0.299 * gr + 0.587 + 0.114 * gb)
                    px[o] = UInt8(min(max(b * rt * gb * gg + 0.5, 0), 255))
                    px[o + 1] = UInt8(min(max(g * rt * gg + 0.5, 0), 255))
                    px[o + 2] = UInt8(min(max(r * rt * gr * gg + 0.5, 0), 255))
                }
            }
        }
        try im.writeJPEG(files.frameCal(name), quality: JPEG_QUALITY)
    }

    // MARK: measurement

    struct CurveEq { let i, j: Int; let ci, cj, w: Float }
    struct ChromaPair { let i, j: Int; let d: [Float]; let w: Float; let sx, sxx, sxy: [Float] }
    struct FrameResult { var curve = [CurveEq](), chroma = [ChromaPair](), pairs = 0, loops = 0 }
    struct Geo { let W, H: Int; let K: [Float]; let cams: [(R: [Float], C: [Float])]; let depth: [[Float]?] }

    /// Equations and color pairs of frame i with its later neighbours and revisits.
    static func pairsOf(_ i: Int, _ g: Geo, tex: [[UInt8]], gray: [[UInt8]], grad: [[UInt8]], times: [Double], recording: [Int], NF: Int) -> FrameResult {
        var out = FrameResult()
        guard let zi = g.depth[i], !gray[i].isEmpty else { return out }
        let W = g.W, H = g.H, fx = g.K[0], fy = g.K[1], cx = g.K[2], cy = g.K[3], R = g.cams[i].R, C = g.cams[i].C
        // sample points of frame i in world coordinates (edges and pixels without depth left out)
        var X = [Float](), px = [Int]()
        for y in stride(from: STRIDE / 2, to: H, by: STRIDE) { for x in stride(from: STRIDE / 2, to: W, by: STRIDE) {
            let p = y * W + x, z = zi[p]
            guard z > 0.1, grad[i][p] < EDGE else { continue }
            let rx = (Float(x) + 0.5 - cx) / fx * z, ry = (Float(y) + 0.5 - cy) / fy * z
            X += [C[0] + R[0] * rx + R[1] * ry + R[2] * z, C[1] + R[3] * rx + R[4] * ry + R[5] * z, C[2] + R[6] * rx + R[7] * ry + R[8] * z]; px.append(p)
        } }
        let n = px.count; guard n > 0 else { return out }
        var js = GAPS.map { i + $0 }.filter { $0 < NF && recording[$0] == recording[i] }
        var rng = SplitMix(UInt64(i) &* 0x9E3779B97F4A7C15 &+ 1)
        let probes = rng.distinct(n, min(LOOP_PROBES, n))
        var candidates = [Int]()
        for j in (i + 1)..<max(NF, i + 1) where abs(times[j] - times[i]) > LOOP_DT {
            var seen = 0
            for q in probes { if project(X, q, j, g) != nil { seen += 1 } }
            if Float(seen) / Float(probes.count) > LOOP_OVERLAP { candidates.append(j) }
        }
        let loops = Array(rng.permutation(candidates).prefix(LOOPS)); js += loops
        let r2n = cx * cx + cy * cy
        for j in js where !gray[j].isEmpty {
            var A = [Int](), B = [Int](), cr = [(Float, Float, Float)](), visible = 0  // codes; bright-surface color samples (r² diff, dR, dB)
            for q in 0..<n {
                guard let (xj, yj) = project(X, q, j, g) else { continue }
                visible += 1
                let a = Int(gray[i][px[q]]), bf = bilinear(gray[j], W, xj, yj)
                if a > 3 && a < 250 && bf > 3 && bf < 250 { A.append(a); B.append(Int(bf.rounded())) }
                // color: nearest pixel in j, both bright and unclipped
                let pi = px[q], pj = Int(yj) * W + Int(xj), ti = tex[i], tj = tex[j]
                let bi = Float(ti[3 * pi]), gi = Float(ti[3 * pi + 1]), ri = Float(ti[3 * pi + 2]), bj = Float(tj[3 * pj]), gj = Float(tj[3 * pj + 1]), rj = Float(tj[3 * pj + 2])
                let yi = 0.114 * bi + 0.587 * gi + 0.299 * ri, yjv = 0.114 * bj + 0.587 * gj + 0.299 * rj
                guard yi > 120, yi < 245, yjv > 120, yjv < 245, max(bi, gi, ri) < 250, max(bj, gj, rj) < 250 else { continue }
                let dr = log(max(ri, 1) / max(gi, 1)) - log(max(rj, 1) / max(gj, 1)), db = log(max(bi, 1) / max(gi, 1)) - log(max(bj, 1) / max(gj, 1))
                let xi = Float(pi % W) + 0.5 - cx, yi2 = Float(pi / W) + 0.5 - cy, xjj = Float(Int(xj)) + 0.5 - cx, yjj = Float(Int(yj)) + 0.5 - cy
                cr.append(((xi * xi + yi2 * yi2 - xjj * xjj - yjj * yjj) / r2n, dr, db))
            }
            guard visible >= MIN_VISIBLE, Float(visible) / Float(n) >= MIN_SHARE else { continue }   // overlap, before the code limits
            out.pairs += 1; if loops.contains(j) { out.loops += 1 }
            for (xs, ys, flip) in [(A, B, false), (B, A, true)] {                // per 4-code bin of one frame: median code of the other
                var bins = [[Int]](repeating: [], count: 64)
                for (a, b) in zip(xs, ys) { bins[b / 4].append(a) }
                var sums = [Int](repeating: 0, count: 64)
                for (b, _) in zip(ys, xs) { sums[b / 4] += b }
                for q in 0..<64 where bins[q].count >= MIN_BIN {
                    let m = Float(median(bins[q])), mean = Float(sums[q]) / Float(bins[q].count), w = Float(bins[q].count).squareRoot()
                    out.curve.append(flip ? CurveEq(i: i, j: j, ci: mean, cj: m, w: w) : CurveEq(i: i, j: j, ci: m, cj: mean, w: w))
                }
            }
            if cr.count >= CHROMA_MIN {
                let dR = median(cr.map(\.1)), dB = median(cr.map(\.2))
                var sx: [Float] = [0, 0], sxx: [Float] = [0, 0], sxy: [Float] = [0, 0]
                for (x, r, b) in cr {
                    for (ch, v) in [r, b].enumerated() where abs(v) < RADIAL_MAX { sx[ch] += x; sxx[ch] += x * x; sxy[ch] += x * v }
                }
                out.chroma.append(ChromaPair(i: i, j: j, d: [dR, dB], w: Float(cr.count).squareRoot(), sx: sx, sxx: sxx, sxy: sxy))
            }
        }
        return out
    }

    /// World point q of X in frame j: pixel coordinates when inside (1 px margin) and not occluded by j's depth.
    @inline(__always) static func project(_ X: [Float], _ q: Int, _ j: Int, _ g: Geo) -> (Float, Float)? {
        let R = g.cams[j].R, C = g.cams[j].C, dx = X[3 * q] - C[0], dy = X[3 * q + 1] - C[1], dz = X[3 * q + 2] - C[2]
        let xc = R[0] * dx + R[3] * dy + R[6] * dz, yc = R[1] * dx + R[4] * dy + R[7] * dz, zc = R[2] * dx + R[5] * dy + R[8] * dz
        guard zc > 0.1 else { return nil }
        let x = xc / zc * g.K[0] + g.K[2], y = yc / zc * g.K[1] + g.K[3]
        guard x >= 1, x < Float(g.W - 2), y >= 1, y < Float(g.H - 2) else { return nil }
        if let zj = g.depth[j] {
            let d = zj[Int(y) * g.W + Int(x)]
            guard d > 0.1, abs(zc - d) < GATE * d else { return nil }
        }
        return (x, y)
    }

    @inline(__always) static func bilinear(_ im: [UInt8], _ W: Int, _ x: Float, _ y: Float) -> Float {
        let x0 = Int(x), y0 = Int(y), fx = x - Float(x0), fy = y - Float(y0), o = y0 * W + x0
        return (Float(im[o]) * (1 - fx) + Float(im[o + 1]) * fx) * (1 - fy) + (Float(im[o + W]) * (1 - fx) + Float(im[o + W + 1]) * fx) * fy
    }

    /// Morphological gradient 3×3 (max - min), border pixels 255 (left out).
    static func gradient(_ g: [UInt8], _ W: Int, _ H: Int) -> [UInt8] {
        var out = [UInt8](repeating: 255, count: W * H)
        for y in 1..<(H - 1) { for x in 1..<(W - 1) {
            var lo: UInt8 = 255, hi: UInt8 = 0
            for dy in -1...1 { for dx in -1...1 { let v = g[(y + dy) * W + x + dx]; lo = min(lo, v); hi = max(hi, v) } }
            out[y * W + x] = hi - lo
        } }
        return out
    }

    /// Connected parts of the pair graph: sizes, largest first (one part = all curves on one scale).
    static func connectedParts(_ eqs: [CurveEq], _ n: Int) -> [Int] {
        var parent = Array(0..<n)
        func root(_ u: Int) -> Int { var u = u; while parent[u] != u { parent[u] = parent[parent[u]]; u = parent[u] }; return u }
        for e in eqs { parent[root(e.i)] = root(e.j) }
        var size = [Int: Int](); for k in 0..<n { size[root(k), default: 0] += 1 }
        return size.values.sorted(by: >)
    }

    // MARK: helpers

    static func median(_ a: [Int]) -> Int { let s = a.sorted(); return s[s.count / 2] }
    static func median(_ a: [Float]) -> Float { let s = a.sorted(); return s.isEmpty ? 0 : s[s.count / 2] }
    static func pct(_ sorted: [Double], _ p: Double) -> Double { sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(p * Double(sorted.count)))] }
    static func pct(_ sorted: [Float], _ p: Double) -> Float { sorted.isEmpty ? 0 : sorted[min(sorted.count - 1, Int(p * Double(sorted.count)))] }
    /// value of a per-code table at a fractional code
    @inline(__always) static func interp(_ c: Float, _ t: [Float]) -> Float { let cc = min(max(c, 0), 255), i = min(Int(cc), 254), f = cc - Float(i); return t[i] * (1 - f) + t[i + 1] * f }
    /// fractional code where an increasing per-code table reaches v (clamped to 0...255 outside)
    static func inverseInterp(_ v: Float, _ t: [Float]) -> Float {
        if v <= t[0] { return 0 }; if v >= t[255] { return 255 + (v - t[255]) / max(t[255] - t[254], 1e-6) }   // above white: keeps rising (clipped later)
        var lo = 0, hi = 255
        while hi - lo > 1 { let m = (lo + hi) / 2; if t[m] <= v { lo = m } else { hi = m } }
        return Float(lo) + (v - t[lo]) / max(t[hi] - t[lo], 1e-9)
    }
    static func strictlyIncreasing(_ t: [Float]) -> [Float] { var o = t; for c in 1..<o.count { o[c] = max(o[c], o[c - 1] + 1e-6) }; return o }
}

/// Weighted sparse least squares min Σ w_r (a_r·x - b_r)² by CGLS with Jacobi (column) preconditioning; rows added one at a time.
struct Sparse {
    let cols: Int
    var start = [0], idx = [Int32](), val = [Double](), b = [Double](), w = [Double]()
    var rows: Int { b.count }
    init(cols: Int) { self.cols = cols }
    mutating func add(_ c: [Int], _ v: [Double], _ rhs: Double, _ weight: Double) {
        for (ci, vi) in zip(c, v) { idx.append(Int32(ci)); val.append(vi) }
        start.append(idx.count); b.append(rhs); w.append(weight)
    }
    func residuals(_ x: [Double], rows n: Int) -> [Double] {
        (0..<n).map { r in var s = -b[r]; for e in start[r]..<start[r + 1] { s += val[e] * x[Int(idx[e])] }; return s }
    }
    /// x minimizing the weighted residual, from `start` (CGLS on the column-scaled system; stops at a relative gradient of 1e-9).
    func solve(start x0: [Double], iterations: Int = 8000) -> [Double] {
        let n = rows, sw = w.map { $0.squareRoot() }
        var colNorm = [Double](repeating: 0, count: cols)
        for r in 0..<n { for e in start[r]..<start[r + 1] { colNorm[Int(idx[e])] += (sw[r] * val[e]) * (sw[r] * val[e]) } }
        let d = colNorm.map { $0 > 0 ? 1 / $0.squareRoot() : 1 }
        // y = x / d; A' = W^½ A diag(d)
        var y = (0..<cols).map { x0[$0] / d[$0] }
        func mulA(_ v: [Double]) -> [Double] {
            var out = [Double](repeating: 0, count: n)
            out.withUnsafeMutableBufferPointer { o in
                DispatchQueue.concurrentPerform(iterations: 16) { t in
                    for r in stride(from: t, to: n, by: 16) {
                        var s = 0.0; for e in start[r]..<start[r + 1] { let c = Int(idx[e]); s += val[e] * d[c] * v[c] }; o[r] = s * sw[r]
                    }
                }
            }
            return out
        }
        func mulAt(_ u: [Double]) -> [Double] {
            let chunks = 16, size = (n + chunks - 1) / chunks
            var parts = [[Double]](repeating: [], count: chunks)
            let lock = NSLock()
            DispatchQueue.concurrentPerform(iterations: chunks) { t in
                var acc = [Double](repeating: 0, count: cols)
                for r in (t * size)..<min(n, (t + 1) * size) {
                    let ur = u[r] * sw[r]; if ur == 0 { continue }
                    for e in start[r]..<start[r + 1] { acc[Int(idx[e])] += val[e] * ur }
                }
                lock.withLock { parts[t] = acc }
            }
            var out = [Double](repeating: 0, count: cols)
            for p in parts where !p.isEmpty { for c in 0..<cols { out[c] += p[c] } }
            for c in 0..<cols { out[c] *= d[c] }
            return out
        }
        let ax = mulA(y); var res = (0..<n).map { sw[$0] * b[$0] - ax[$0] }
        var s = mulAt(res), p = s, gamma = s.reduce(0) { $0 + $1 * $1 }; let gamma0 = gamma; var used = 0
        defer { if ProcessInfo.processInfo.environment["MEMOROOMS_CGLS_LOG"] != nil { print(String(format: "CGLS: %d iterations, gradient %.1e of the start", used, (gamma / max(gamma0, 1e-300)).squareRoot())) } }
        for _ in 0..<iterations where gamma > 1e-18 * max(gamma0, 1e-30) {
            used += 1
            let q = mulA(p), qq = q.reduce(0) { $0 + $1 * $1 }; guard qq > 0 else { break }
            let alpha = gamma / qq
            for c in 0..<cols { y[c] += alpha * p[c] }
            for r in 0..<n { res[r] -= alpha * q[r] }
            s = mulAt(res); let g2 = s.reduce(0) { $0 + $1 * $1 }
            let beta = g2 / gamma; gamma = g2
            for c in 0..<cols { p[c] = s[c] + beta * p[c] }
        }
        return (0..<cols).map { y[$0] * d[$0] }
    }
}
