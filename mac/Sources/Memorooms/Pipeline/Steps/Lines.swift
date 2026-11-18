// Straight lines in depth: what looks like a straight line in a photo is a straight line in 3D.
// detect: line segments of a grayscale image (LSD-like: level-line angle regions grown from the strongest gradients, rectangle
// approximation, density check). straighten (one frame, depth step): along a segment, at OFF px on each side, the inverse depth of a
// 3D line is affine in the position along its image -> robust fit 1/z = a + b·t (rejecting > FIT_TOL, accepted when >= FIT_SHARE of the
// samples fit); the fitted samples anchor a smooth log-depth correction (SIGMA px), and pixels next to the line on that side (up to BAND px)
// get the depth of the 3D line exactly, blended into the smooth correction over RAMP px. With an occlusion the two sides fit two
// different lines (or the background side does not fit), at a fold both sides fit the same line.
import Foundation

enum Lines {
    static let MIN_LEN: Float = 40, OFF: Float = 3, FIT_TOL: Float = 0.03, FIT_SHARE: Float = 0.6, SIGMA = 15.0, BAND: Float = 4, RAMP: Float = 10
    static let ANGLE_TOL = Float.pi / 8, GRAD_MIN: Float = 2 / sin(Float.pi / 8), DENSITY = 0.7, MAX_WIDTH: Float = 5

    struct Segment { var x0, y0, x1, y1: Float; var length: Float { hypot(x1 - x0, y1 - y0) } }

    /// Grayscale (0...255) of a BGR image, blurred with σ 0.6 (LSD's anti-aliasing before the gradient).
    static func gray(_ im: Image8) -> [Float] {
        let n = im.w * im.h
        var g = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let bl = Float(im.px[3 * i]), gr = Float(im.px[3 * i + 1]), rd = Float(im.px[3 * i + 2])
            g[i] = 0.114 * bl + 0.587 * gr + 0.299 * rd
        }
        return Depth.gaussBlur(g, im.w, im.h, 0.6)
    }

    /// Line segments at least minLen px long in a pyramid (full, 1/2 and 1/4 resolution): soft low-contrast edges such as wall / ceiling
    /// corners have 2× / 4× the gradient per pixel at the coarser levels. A coarser segment along an already found one is a repeat; a new
    /// one is refined at full resolution (refine), since its position is only known to about a coarse pixel.
    static func detect(_ g: [Float], _ W: Int, _ H: Int, minLen: Float = MIN_LEN) -> [Segment] {
        var segs = detect1(g, W, H, minLen: minLen)
        var level = g, lw = W, lh = H, scale: Float = 1
        for _ in 0..<2 {
            let w2 = lw / 2, h2 = lh / 2; var g2 = [Float](repeating: 0, count: w2 * h2)
            for y in 0..<h2 { for x in 0..<w2 {
                g2[y * w2 + x] = (level[2 * y * lw + 2 * x] + level[2 * y * lw + 2 * x + 1] + level[(2 * y + 1) * lw + 2 * x] + level[(2 * y + 1) * lw + 2 * x + 1]) / 4
            } }
            level = g2; lw = w2; lh = h2; scale *= 2
            let smooth = Depth.gaussBlur(g, W, H, Double(scale) / 2)
            for s in detect1(level, lw, lh, minLen: minLen / scale) {
                let f = Segment(x0: scale * s.x0, y0: scale * s.y0, x1: scale * s.x1, y1: scale * s.y1)
                if segs.contains(where: { along(f, $0) }) { continue }
                if let r = refine(f, smooth, W, H, search: Int(2 * scale)), !segs.contains(where: { along(r, $0) }) { segs.append(r) }
            }
        }
        return segs
    }

    /// Whether segment f lies along segment o (direction within 5°, middle of f within 3 px of o's line, overlapping).
    static func along(_ f: Segment, _ o: Segment) -> Bool {
        let L = f.length, oL = o.length, dx = (f.x1 - f.x0) / L, dy = (f.y1 - f.y0) / L, odx = (o.x1 - o.x0) / oL, ody = (o.y1 - o.y0) / oL
        if abs(dx * odx + dy * ody) < cos(Float.pi / 36) { return false }
        let mx = (f.x0 + f.x1) / 2 - o.x0, my = (f.y0 + f.y1) / 2 - o.y0, t = mx * odx + my * ody
        return abs(mx * ody - my * odx) < 3 && t > -L / 2 && t < oL + L / 2
    }

    /// Segment position refined on a (blurred) full-resolution image: across the segment at 40 places, the largest brightness step within
    /// ±search px (subpixel), a robust 2D line through them; nil unless >= 60 % of the places are within 1 px of it.
    static func refine(_ s: Segment, _ g: [Float], _ W: Int, _ H: Int, search: Int) -> Segment? {
        let L = Double(s.length), d = SIMD2(Double(s.x1 - s.x0), Double(s.y1 - s.y0)) / L, n = SIMD2(-d.y, d.x), a = SIMD2(Double(s.x0), Double(s.y0))
        var pts = [SIMD2<Double>](), sum: Float = 0, profiles = [(SIMD2<Double>, [Float])]()
        for k in 0..<40 {
            let c = a + (0.05 + 0.9 * Double(k) / 39) * L * d, e0 = c - Double(search + 1) * n, e1 = c + Double(search + 1) * n
            if min(e0.x, e1.x) < 1 || max(e0.x, e1.x) > Double(W) - 2 || min(e0.y, e1.y) < 1 || max(e0.y, e1.y) > Double(H) - 2 { continue }
            let prof = (-search...search + 1).map { sample(g, W, H, c.x + Double($0) * n.x, c.y + Double($0) * n.y) }
            sum += prof.last! - prof.first!; profiles.append((c, prof))
        }
        let sg: Float = sum >= 0 ? 1 : -1                                           // brightness rises towards +n (or -n) along the segment
        for (c, prof) in profiles {
            var best = -Float.infinity, j = 0
            for i in 0..<(prof.count - 1) { let gr = (prof[i + 1] - prof[i]) * sg; if gr > best { best = gr; j = i } }
            if best <= 0.5 { continue }
            var sub = 0.0
            if j > 0 && j < prof.count - 2 {
                let gm = Double((prof[j] - prof[j - 1]) * sg), g0 = Double(best), gp = Double((prof[j + 2] - prof[j + 1]) * sg), den = gm - 2 * g0 + gp
                if abs(den) > 1e-6 { sub = 0.5 * (gm - gp) / den }
            }
            pts.append(c + (Double(j - search) + 0.5 + sub) * n)
        }
        if pts.count < 16 { return nil }
        var inl = [Bool](repeating: true, count: pts.count), c0 = SIMD2<Double>(0, 0), dir = d, r = [Double](repeating: 0, count: pts.count)
        for _ in 0..<3 {
            let sel = pts.indices.filter { inl[$0] }; if sel.count < 2 { return nil }
            c0 = SIMD2(0, 0); for i in sel { c0 += pts[i] }; c0 /= Double(sel.count)
            var sxx = 0.0, syy = 0.0, sxy = 0.0
            for i in sel { let q = pts[i] - c0; sxx += q.x * q.x; syy += q.y * q.y; sxy += q.x * q.y }
            let th = 0.5 * atan2(2 * sxy, sxx - syy); dir = SIMD2(cos(th), sin(th)); let nn = SIMD2(-dir.y, dir.x)
            for i in pts.indices { r[i] = abs(((pts[i] - c0) * nn).sum()) }
            let medr = r.sorted()[r.count / 2]; for i in pts.indices { inl[i] = r[i] < max(1.0, 3 * medr) }
        }
        if Double(r.filter { $0 < 1 }.count) < 0.6 * 40 { return nil }
        let b = SIMD2(Double(s.x1), Double(s.y1)), ta = ((a - c0) * dir).sum(), tb = ((b - c0) * dir).sum()
        let p0 = c0 + ta * dir, p1 = c0 + tb * dir
        return Segment(x0: Float(p0.x), y0: Float(p0.y), x1: Float(p1.x), y1: Float(p1.y))
    }

    static func detect1(_ g: [Float], _ W: Int, _ H: Int, minLen: Float) -> [Segment] {
        // gradient on 2×2 blocks (at the block center x + 1, y + 1), level-line angle
        let n = W * H
        var mag = [Float](repeating: 0, count: n), ang = [Float](repeating: 0, count: n)
        for y in 0..<(H - 1) { for x in 0..<(W - 1) {
            let a = g[y * W + x], b = g[y * W + x + 1], c = g[(y + 1) * W + x], d = g[(y + 1) * W + x + 1]
            let gx = (b + d - a - c) / 2, gy = (c + d - a - b) / 2, m = (gx * gx + gy * gy).squareRoot()
            mag[y * W + x] = m; ang[y * W + x] = atan2(gx, -gy)
        } }
        // pixels by decreasing gradient (bucket order), usable above GRAD_MIN
        let maxMag = mag.max() ?? 0
        guard maxMag > GRAD_MIN else { return [] }
        let bins = 1024; var buckets = [[Int32]](repeating: [], count: bins)
        for i in 0..<n where mag[i] > GRAD_MIN { buckets[min(bins - 1, Int(mag[i] / maxMag * Float(bins - 1)))].append(Int32(i)) }
        var used = [Bool](repeating: false, count: n)
        var out = [Segment](); var region = [Int](); region.reserveCapacity(4096)
        func angleDiff(_ a: Float, _ b: Float) -> Float { var d = abs(a - b); if d > .pi { d = 2 * .pi - d }; return d }
        for b in stride(from: bins - 1, through: 0, by: -1) {
            for seed in buckets[b] {
                let s = Int(seed); if used[s] { continue }
                // region growing: 8-neighbors whose angle is within ANGLE_TOL of the region angle (mean direction, updated)
                region.removeAll(keepingCapacity: true); region.append(s); used[s] = true
                var sx = cos(ang[s]), sy = sin(ang[s]), theta = ang[s], k = 0
                while k < region.count {
                    let p = region[k]; k += 1; let px = p % W, py = p / W
                    for dy in -1...1 { for dx in -1...1 {
                        let qx = px + dx, qy = py + dy
                        if qx < 0 || qy < 0 || qx >= W - 1 || qy >= H - 1 { continue }
                        let q = qy * W + qx
                        if used[q] || mag[q] <= GRAD_MIN || angleDiff(ang[q], theta) > ANGLE_TOL { continue }
                        used[q] = true; region.append(q); sx += cos(ang[q]); sy += sin(ang[q]); theta = atan2(sy, sx)
                    } }
                }
                if Float(region.count) < minLen * 0.5 { continue }
                // rectangle: weighted center, principal direction (inertia), extents along and across
                var wsum: Float = 0, cx: Float = 0, cy: Float = 0
                for p in region { let w = mag[p]; wsum += w; cx += w * (Float(p % W) + 1); cy += w * (Float(p / W) + 1) }
                cx /= wsum; cy /= wsum
                var ixx: Float = 0, iyy: Float = 0, ixy: Float = 0
                for p in region {
                    let w = mag[p], dx = Float(p % W) + 1 - cx, dy = Float(p / W) + 1 - cy
                    ixx += w * dy * dy; iyy += w * dx * dx; ixy -= w * dx * dy
                }
                let lambda = 0.5 * (ixx + iyy - ((ixx - iyy) * (ixx - iyy) + 4 * ixy * ixy).squareRoot())   // smaller eigenvalue
                var dirx: Float, diry: Float
                if abs(ixx) > abs(iyy) { dirx = lambda - iyy; diry = ixy } else { dirx = ixy; diry = lambda - ixx }
                let dl = (dirx * dirx + diry * diry).squareRoot()
                if dl < 1e-9 { dirx = cos(theta + .pi / 2); diry = sin(theta + .pi / 2) } else { dirx /= dl; diry /= dl }
                var lmin = Float.infinity, lmax = -Float.infinity, wmin = Float.infinity, wmax = -Float.infinity
                for p in region {
                    let dx = Float(p % W) + 1 - cx, dy = Float(p / W) + 1 - cy
                    let l = dx * dirx + dy * diry, w = -dx * diry + dy * dirx
                    lmin = min(lmin, l); lmax = max(lmax, l); wmin = min(wmin, w); wmax = max(wmax, w)
                }
                let length = lmax - lmin, width = max(1, wmax - wmin)
                if length < minLen || width > MAX_WIDTH || Double(region.count) < DENSITY * Double(length * width) { continue }
                out.append(Segment(x0: cx + lmin * dirx, y0: cy + lmin * diry, x1: cx + lmax * dirx, y1: cy + lmax * diry))
            }
        }
        return out
    }

    /// A side of a segment whose inverse depth is affine along it: 1/z = a + b·t (t = 0..1 from (x0, y0) to (x1, y1)), offset side·OFF px.
    struct Fit { var seg: Segment; var side: Float; var a: Float; var b: Float }

    /// Robust fit of the inverse depth along one side of a segment (nil when the side does not lie on one 3D line).
    static func fitSide(_ z: [Float], _ W: Int, _ H: Int, _ s: Segment, side: Float, off: Float = OFF) -> Fit? {
        let L = s.length, dx = (s.x1 - s.x0) / L, dy = (s.y1 - s.y0) / L, nx = -dy, ny = dx
        let count = max(8, Int(L / 3))
        var t = [Float](), iz = [Float]()
        for k in 0..<count {
            let tt = 0.05 + 0.9 * Float(k) / Float(count - 1)
            let u = Int((s.x0 + tt * L * dx + side * off * nx).rounded(.down)), v = Int((s.y0 + tt * L * dy + side * off * ny).rounded(.down))
            if u < 0 || v < 0 || u >= W || v >= H { continue }
            let zz = z[v * W + u]; if zz > 0 { t.append(tt); iz.append(1 / zz) }
        }
        if t.count < 6 { return nil }
        var inlier = [Bool](repeating: true, count: t.count), a: Float = 0, b: Float = 0
        for _ in 0..<3 {
            var n: Float = 0, st: Float = 0, si: Float = 0, stt: Float = 0, sti: Float = 0
            for k in 0..<t.count where inlier[k] { n += 1; st += t[k]; si += iz[k]; stt += t[k] * t[k]; sti += t[k] * iz[k] }
            if n < 4 { return nil }
            let den = n * stt - st * st; if abs(den) < 1e-12 { return nil }
            b = (n * sti - st * si) / den; a = (si - b * st) / n
            for k in 0..<t.count { inlier[k] = abs(a + b * t[k] - iz[k]) / iz[k] < FIT_TOL }
        }
        let good = inlier.filter { $0 }.count
        if good < 4 || Float(good) < FIT_SHARE * Float(t.count) { return nil }
        return Fit(seg: s, side: side, a: a, b: b)
    }

    /// Depth z (W×H, metres, 0 = none) with the given line fits enforced: a smooth log correction anchored at the samples along each fitted
    /// side, and the exact line depth in a band next to the line (BAND px, blended over RAMP px).
    static func enforce(_ z: [Float], _ W: Int, _ H: Int, _ fits: [Fit]) -> [Float] {
        if fits.isEmpty { return z }
        var num = [Float](repeating: 0, count: W * H), den = [Float](repeating: 0, count: W * H)
        for f in fits {
            let s = f.seg, L = s.length, dx = (s.x1 - s.x0) / L, dy = (s.y1 - s.y0) / L, nx = -dy, ny = dx
            for k in 0..<max(8, Int(L / 3)) {
                let tt = Float(k) / Float(max(8, Int(L / 3)) - 1)
                let u = Int((s.x0 + tt * L * dx + f.side * OFF * nx).rounded(.down)), v = Int((s.y0 + tt * L * dy + f.side * OFF * ny).rounded(.down))
                if u < 0 || v < 0 || u >= W || v >= H { continue }
                let zz = z[v * W + u], iz = f.a + f.b * tt
                if zz > 0 && iz > 1e-3 { num[v * W + u] += log((1 / iz) / zz); den[v * W + u] += 1 }
            }
        }
        num = Depth.gaussBlur(num, W, H, SIGMA); den = Depth.gaussBlur(den, W, H, SIGMA)
        var out = [Float](repeating: 0, count: W * H)
        for i in 0..<(W * H) where z[i] > 0 { out[i] = z[i] * exp(num[i] / (den[i] + 1e-4)) }   // fades to no correction away from lines
        // band next to each line: exact depth of the 3D line on its side
        var acc = [Float](repeating: 0, count: W * H), wsum = [Float](repeating: 0, count: W * H)
        for f in fits {
            let s = f.seg, L = s.length, dx = (s.x1 - s.x0) / L, dy = (s.y1 - s.y0) / L, nx = -dy, ny = dx, reach = BAND + RAMP
            let xa = max(0, Int(min(s.x0, s.x1) - reach)), xb = min(W - 1, Int(max(s.x0, s.x1) + reach) + 1)
            let ya = max(0, Int(min(s.y0, s.y1) - reach)), yb = min(H - 1, Int(max(s.y0, s.y1) + reach) + 1)
            if xb < xa || yb < ya { continue }
            for y in ya...yb { for x in xa...xb {
                let qx = Float(x) + 0.5 - s.x0, qy = Float(y) + 0.5 - s.y0
                let t = (qx * dx + qy * dy) / L, dist = (qx * nx + qy * ny) * f.side
                if t < 0 || t > 1 || dist <= 0.5 { continue }
                let w = min(1, max(0, 1 - (dist - BAND) / RAMP)); if w <= 0 { continue }
                let iz = f.a + f.b * t; if iz <= 1e-3 { continue }
                acc[y * W + x] += w / iz; wsum[y * W + x] += w
            } }
        }
        for i in 0..<(W * H) where wsum[i] > 0 && z[i] > 0 {
            let w = min(1, wsum[i]); out[i] = w * (acc[i] / wsum[i]) + (1 - w) * out[i]
        }
        return out
    }

    /// Step 1 (one frame): segments of the photo, straight inverse depth along each side that lies on one 3D line. -> (depth, segments, fitted sides)
    static func straighten(_ z: [Float], _ g: [Float], _ W: Int, _ H: Int) -> ([Float], Int, Int) {
        let segs = detect(g, W, H)
        var fits = [Fit]()
        for s in segs { for side: Float in [-1, 1] { if let f = fitSide(z, W, H, s, side: side) { fits.append(f) } } }
        return (enforce(z, W, H, fits), segs.count, fits.count)
    }
}

// Step 2 (all frames, depth-cons): one 3D line for all frames that see a straight edge. Candidates from every SEED_EVERY-th frame
// (segments >= SEED_LEN px with a brightness step >= CONTRAST between the sides, lifted to 3D from the frame depth on the bright side),
// without repeats (direction < 5°, distance < 2 cm). Triangulation: in every frame that sees the candidate the edge is found next to its
// projection (largest brightness rise towards the bright surface, ±SEARCH px across, subpixel), a 2D line is fitted and back-projected to
// a plane; the 3D line = robust intersection of the planes (SVD, reweighting), 2 rounds; kept with >= MIN_FRAMES frames and median
// reprojection error < MAX_ERR px. Per frame, a line whose edge is found within VIS_ERR px gives anchors (pixel, depth of the 3D line)
// on each side whose depth agrees with the line within SIDE_TOL (the background side of an occlusion does not).
extension Lines {
    static let SEED_EVERY = 4, SEED_LEN: Float = 60, CONTRAST: Float = 8, SEARCH = 25, NS = 60, MIN_FRAMES = 8
    static let MAX_ERR = 1.0, VIS_ERR = 2.0, SIDE_TOL: Float = 0.05, EDGE_SHARE = 0.6

    struct Cam {                                                    // pinhole camera of a frame (tex resolution)
        let c2w: [Double], fx, fy, cx, cy: Double
        func toCam(_ X: SIMD3<Double>) -> SIMD3<Double> {      // world -> camera (R^T (X - C))
            let d = X - SIMD3(c2w[3], c2w[7], c2w[11])
            return SIMD3(c2w[0] * d.x + c2w[4] * d.y + c2w[8] * d.z, c2w[1] * d.x + c2w[5] * d.y + c2w[9] * d.z, c2w[2] * d.x + c2w[6] * d.y + c2w[10] * d.z)
        }
        func project(_ X: SIMD3<Double>) -> (SIMD2<Double>, Double) { let y = toCam(X); return (SIMD2(fx * y.x / y.z + cx, fy * y.y / y.z + cy), y.z) }
        func world(_ u: Double, _ v: Double, _ z: Double) -> SIMD3<Double> {      // pixel + depth -> world
            let x = (u - cx) / fx * z, y = (v - cy) / fy * z
            return SIMD3(c2w[0] * x + c2w[1] * y + c2w[2] * z + c2w[3], c2w[4] * x + c2w[5] * y + c2w[6] * z + c2w[7], c2w[8] * x + c2w[9] * y + c2w[10] * z + c2w[11])
        }
    }
    struct Line3D { var A, B, Wp: SIMD3<Double> }                       // end points and a point on the bright surface next to the edge

    /// Bilinear sample of a W×H image.
    @inline(__always) static func sample(_ g: [Float], _ W: Int, _ H: Int, _ x: Double, _ y: Double) -> Float {
        let xf = min(max(x - 0.5, 0), Double(W) - 1.001), yf = min(max(y - 0.5, 0), Double(H) - 1.001)
        let x0 = Int(xf), y0 = Int(yf), ax = Float(xf - Double(x0)), ay = Float(yf - Double(y0)), i = y0 * W + x0
        return (1 - ax) * (1 - ay) * g[i] + ax * (1 - ay) * g[i + 1] + (1 - ax) * ay * g[i + W] + ax * ay * g[i + W + 1]
    }

    /// Edge next to the projection of a 3D line in a frame: (2D line (a, b, c) with a² + b² = 1, median offset of the edge from the
    /// projection in px), nil when not found. g: grayscale blurred with σ 1.
    static func edge(_ cam: Cam, _ ln: Line3D, _ g: [Float], _ W: Int, _ H: Int) -> (SIMD3<Double>, Double)? {
        let (a, za) = cam.project(ln.A), (b, zb) = cam.project(ln.B), (w, zw) = cam.project(ln.Wp)
        if za < 0.2 || zb < 0.2 || zw < 0.2 { return nil }
        var d = b - a; let L = (d * d).sum().squareRoot(); if L < 40 { return nil }
        d /= L; let n = SIMD2(-d.y, d.x)
        let sg: Float = ((w - (a + b) / 2) * n).sum() > 0 ? 1 : -1               // bright side towards +n: brightness rises towards it
        var pts = [SIMD2<Double>]()
        for k in 0..<NS {
            let c = a + (0.05 + 0.9 * Double(k) / Double(NS - 1)) * L * d
            let e0 = c - Double(SEARCH) * n, e1 = c + Double(SEARCH) * n
            if min(e0.x, e1.x) < 2 || max(e0.x, e1.x) > Double(W) - 3 || min(e0.y, e1.y) < 2 || max(e0.y, e1.y) > Double(H) - 3 { continue }
            var prof = [Float](); prof.reserveCapacity(2 * SEARCH + 1)
            for o in -SEARCH...SEARCH { let q = c + Double(o) * n; prof.append(sample(g, W, H, q.x, q.y)) }
            var best = -Float.infinity, j = 0
            for i in 0..<(prof.count - 1) { let gr = (prof[i + 1] - prof[i]) * sg; if gr > best { best = gr; j = i } }
            if best < 2 { continue }
            var sub = 0.0
            if j > 0 && j < prof.count - 2 {
                let gm = Double((prof[j] - prof[j - 1]) * sg), g0 = Double(best), gp = Double((prof[j + 2] - prof[j + 1]) * sg)
                let den = gm - 2 * g0 + gp; if abs(den) > 1e-6 { sub = 0.5 * (gm - gp) / den }
            }
            pts.append(c + (Double(j - SEARCH) + 0.5 + sub) * n)
        }
        if Double(pts.count) < Double(NS) * 0.4 { return nil }
        // robust 2D line: 3 passes, rejecting > max(1.5, 3 × median) px
        var inl = [Bool](repeating: true, count: pts.count), l = SIMD3<Double>(0, 0, 0), r = [Double](repeating: 0, count: pts.count)
        for _ in 0..<3 {
            let sel = pts.indices.filter { inl[$0] }; if sel.count < 2 { return nil }
            var c0 = SIMD2<Double>(0, 0); for i in sel { c0 += pts[i] }; c0 /= Double(sel.count)
            var sxx = 0.0, syy = 0.0, sxy = 0.0
            for i in sel { let q = pts[i] - c0; sxx += q.x * q.x; syy += q.y * q.y; sxy += q.x * q.y }
            let th = 0.5 * atan2(2 * sxy, sxx - syy), dir = SIMD2(cos(th), sin(th)), nn = SIMD2(-dir.y, dir.x)
            l = SIMD3(nn.x, nn.y, -(nn * c0).sum())
            for i in pts.indices { r[i] = abs(l.x * pts[i].x + l.y * pts[i].y + l.z) }
            let medr = r.sorted()[r.count / 2]; for i in pts.indices { inl[i] = r[i] < max(1.5, medr * 3) }
        }
        if Double(r.filter { $0 < 1 }.count) < EDGE_SHARE * Double(r.count) { return nil }
        let offs = pts.map { (($0 - a) * n).sum() }.sorted()
        return (l, offs[offs.count / 2])
    }

    /// Plane (n, d), |n| = 1, through the camera center and a 2D image line l of the frame.
    static func plane(_ cam: Cam, _ l: SIMD3<Double>) -> SIMD4<Double> {
        let kl = SIMD3(l.x * cam.fx, l.y * cam.fy, l.x * cam.cx + l.y * cam.cy + l.z)       // K^T l: plane normal in camera coordinates
        let c = cam.c2w, nw = SIMD3(c[0] * kl.x + c[1] * kl.y + c[2] * kl.z, c[4] * kl.x + c[5] * kl.y + c[6] * kl.z, c[8] * kl.x + c[9] * kl.y + c[10] * kl.z)
        let C = SIMD3(c[3], c[7], c[11]), len = (nw * nw).sum().squareRoot()
        return SIMD4(nw.x / len, nw.y / len, nw.z / len, -(nw * C).sum() / len)
    }

    /// 3D line from planes (robust): the two smallest right singular vectors span the line (homogeneous points); end points = A, B projected.
    static func intersect(_ P: [SIMD4<Double>], _ A: SIMD3<Double>, _ B: SIMD3<Double>) -> (SIMD3<Double>, SIMD3<Double>)? {
        var w = [Double](repeating: 1, count: P.count), Ae = A, Be = B
        for _ in 0..<8 {
            var M = [Double](repeating: 0, count: 16)                           // Σ w² p pᵀ (4×4)
            for (k, p) in P.enumerated() { let a = [p.x, p.y, p.z, p.w]; for i in 0..<4 { for j in 0..<4 { M[i * 4 + j] += w[k] * w[k] * a[i] * a[j] } } }
            let vecs = eigSym(M, 4)                                             // eigenvectors as columns, ascending eigenvalues
            let v0 = SIMD4(vecs[0], vecs[4], vecs[8], vecs[12]), v1 = SIMD4(vecs[1], vecs[5], vecs[9], vecs[13])
            if abs(v0.w) < 1e-9 || abs(v1.w) < 1e-9 { return nil }
            let q0 = SIMD3(v0.x, v0.y, v0.z) / v0.w, q1 = SIMD3(v1.x, v1.y, v1.z) / v1.w
            var dv = q1 - q0; let dl = (dv * dv).sum().squareRoot(); if dl < 1e-12 { return nil }; dv /= dl
            Ae = q0 + ((A - q0) * dv).sum() * dv; Be = q0 + ((B - q0) * dv).sum() * dv
            let r = P.map { p in max(abs(p.x * Ae.x + p.y * Ae.y + p.z * Ae.z + p.w), abs(p.x * Be.x + p.y * Be.y + p.z * Be.z + p.w)) }
            let s = r.sorted()[r.count / 2] * 1.4826 + 1e-4
            w = r.map { 1 / max(1, $0 / (2.5 * s)) }
        }
        return (Ae, Be)
    }

    /// Eigenvectors of a symmetric n×n matrix (row-major), Jacobi rotations: columns of the result (row-major n×n), ascending eigenvalues.
    static func eigSym(_ m: [Double], _ n: Int) -> [Double] {
        var a = m, v = [Double](repeating: 0, count: n * n); for i in 0..<n { v[i * n + i] = 1 }
        for _ in 0..<60 {
            var off = 0.0; for i in 0..<n { for j in (i + 1)..<n { off += a[i * n + j] * a[i * n + j] } }
            if off < 1e-30 { break }
            for p in 0..<n { for q in (p + 1)..<n where abs(a[p * n + q]) > 1e-300 {
                let th = (a[q * n + q] - a[p * n + p]) / (2 * a[p * n + q]), t = (th >= 0 ? 1.0 : -1.0) / (abs(th) + (th * th + 1).squareRoot())
                let c = 1 / (t * t + 1).squareRoot(), s = t * c
                for k in 0..<n { let akp = a[k * n + p], akq = a[k * n + q]; a[k * n + p] = c * akp - s * akq; a[k * n + q] = s * akp + c * akq }
                for k in 0..<n { let apk = a[p * n + k], aqk = a[q * n + k]; a[p * n + k] = c * apk - s * aqk; a[q * n + k] = s * apk + c * aqk }
                for k in 0..<n { let vkp = v[k * n + p], vkq = v[k * n + q]; v[k * n + p] = c * vkp - s * vkq; v[k * n + q] = s * vkp + c * vkq }
            } }
        }
        let order = (0..<n).sorted { a[$0 * n + $0] < a[$1 * n + $1] }
        var out = [Double](repeating: 0, count: n * n)
        for (jj, j) in order.enumerated() { for i in 0..<n { out[i * n + jj] = v[i * n + j] } }
        return out
    }

    struct FrameLines { var anchors = [SIMD3<Float>](); var fits = [Fit]() }    // anchors: (u, v, depth of the 3D line)

    /// Step 2: 3D lines of all frames and, per frame, anchors and band fits. depth(i): the frame's depth (W×H), tex(i): its photo.
    static func multiFrame(_ cams: [Cam], _ W: Int, _ H: Int, depth: (Int) -> [Float]?, tex: (Int) -> Image8?) -> ([FrameLines], String) {
        let N = cams.count, t0 = Date(), lock = NSLock()
        func blurred(_ i: Int) -> [Float]? {                                    // grayscale blurred with σ 1 (edges)
            guard let im = tex(i) else { return nil }
            var g = [Float](repeating: 0, count: W * H)
            for k in 0..<(W * H) {
                let bl = Float(im.px[3 * k]), gr = Float(im.px[3 * k + 1]), rd = Float(im.px[3 * k + 2])
                g[k] = 0.114 * bl + 0.587 * gr + 0.299 * rd
            }
            return Depth.gaussBlur(g, W, H, 1.0)
        }
        // 1. candidates from every SEED_EVERY-th frame
        let seeds = Array(stride(from: 0, to: N, by: SEED_EVERY))
        var cand = [(Line3D, Float)]()
        DispatchQueue.concurrentPerform(iterations: seeds.count) { si in
            let k = seeds[si]
            guard let im = tex(k), let z = depth(k), let g1 = blurred(k) else { return }
            var local = [(Line3D, Float)]()
            for s in detect(gray(im), W, H, minLen: SEED_LEN) {
                let L = s.length, d = SIMD2(Double(s.x1 - s.x0), Double(s.y1 - s.y0)) / Double(L), n = SIMD2(-d.y, d.x)
                let P2 = (0..<9).map { SIMD2(Double(s.x0), Double(s.y0)) + (0.1 + 0.1 * Double($0)) * Double(L) * d }
                var means = [Float](), inside = true
                for sd in [-1.0, 1.0] {
                    var m: Float = 0
                    for p in P2 { let q = p + sd * 6 * n; if q.x < 0 || q.y < 0 || q.x >= Double(W) || q.y >= Double(H) { inside = false }; m += sample(g1, W, H, q.x, q.y) }
                    means.append(m / 9)
                }
                if !inside || abs(means[0] - means[1]) < CONTRAST { continue }
                let sd = means[1] > means[0] ? 1.0 : -1.0
                var X = [SIMD3<Double>]()
                for p in P2 {
                    let q = p + sd * 3 * n, u = Int(q.x), v = Int(q.y); if u < 0 || v < 0 || u >= W || v >= H { break }
                    let zz = Double(z[v * W + u]); if zz <= 0 { break }
                    X.append(cams[k].world(Double(u) + 0.5, Double(v) + 0.5, zz))
                }
                if X.count < 9 { continue }
                var qw = P2[4]; for p in P2 { qw += p }; qw = (qw - P2[4]) / 9 + sd * 25 * n
                let uw = Int(qw.x), vw = Int(qw.y)
                if uw < 0 || vw < 0 || uw >= W || vw >= H || z[vw * W + uw] <= 0 { continue }
                let Wp = cams[k].world(Double(uw) + 0.5, Double(vw) + 0.5, Double(z[vw * W + uw]))
                var c0 = SIMD3<Double>(0, 0, 0); for x in X { c0 += x }; c0 /= Double(X.count)
                var cov = [Double](repeating: 0, count: 9)
                for x in X { let e = x - c0, a = [e.x, e.y, e.z]; for i in 0..<3 { for j in 0..<3 { cov[i * 3 + j] += a[i] * a[j] } } }
                let ev = eigSym(cov, 3), dv = SIMD3(ev[2], ev[5], ev[8])          // largest eigenvalue: line direction
                let ts = X.map { (($0 - c0) * dv).sum() }
                local.append((Line3D(A: c0 + ts.min()! * dv * 1.1, B: c0 + ts.max()! * dv * 1.1, Wp: Wp), L))
            }
            lock.lock(); cand += local; lock.unlock()
        }
        // 2. without repeats (direction < 5°, distance < 2 cm), longest first; neighbors via a 5 cm grid along the lines
        cand.sort { $0.1 > $1.1 }
        var lines = [Line3D](), grid = [SIMD3<Int32>: [Int]]()
        func cells(_ l: Line3D) -> [SIMD3<Int32>] {
            let len = ((l.B - l.A) * (l.B - l.A)).sum().squareRoot(), m = max(2, Int(len / 0.05) + 1)
            return (0..<m).map { j -> SIMD3<Int32> in let p = (l.A + Double(j) / Double(m - 1) * (l.B - l.A)) / 0.05; return SIMD3(Int32(floor(p.x)), Int32(floor(p.y)), Int32(floor(p.z))) }
        }
        for (l, _) in cand {
            let dl = l.B - l.A, d = dl / (dl * dl).sum().squareRoot(), mid = (l.A + l.B) / 2
            var near = Set<Int>(); let cs = cells(l)
            for c in cs { for dx in -1...1 { for dy in -1...1 { for dz in -1...1 { near.formUnion(grid[c &+ SIMD3(Int32(dx), Int32(dy), Int32(dz))] ?? []) } } } }
            let dup = near.contains { j in
                let o = lines[j], od = (o.B - o.A) / ((o.B - o.A) * (o.B - o.A)).sum().squareRoot(), r = mid - o.A, perp = r - (r * od).sum() * od
                return abs((d * od).sum()) > cos(5 * Double.pi / 180) && (perp * perp).sum().squareRoot() < 0.02
            }
            if dup { continue }
            lines.append(l); for c in cs { grid[c, default: []].append(lines.count - 1) }
        }
        let nCand = cand.count, nUniq = lines.count
        // 3. triangulation (2 rounds) and the final check; per frame: edges of the lines whose middle is in front of the frame
        func edges(_ ls: [Line3D]) -> [[(Int, SIMD4<Double>, Double)]] {          // per line: (frame, plane, offset)
            var per = [[(Int, SIMD4<Double>, Double)]](repeating: [], count: ls.count)
            DispatchQueue.concurrentPerform(iterations: N) { k in
                guard let g1 = blurred(k) else { return }
                var local = [(Int, (Int, SIMD4<Double>, Double))]()
                for (li, l) in ls.enumerated() {
                    let (uv, q) = cams[k].project((l.A + l.B) / 2)
                    if q < 0.2 || uv.x < -50 || uv.x > Double(W) + 50 || uv.y < -50 || uv.y > Double(H) + 50 { continue }
                    if let (e, off) = edge(cams[k], l, g1, W, H) { local.append((li, (k, plane(cams[k], e), off))) }
                }
                lock.lock(); for (li, o) in local { per[li].append(o) }; lock.unlock()
            }
            return per
        }
        for _ in 0..<2 {
            let per = edges(lines); var next = [Line3D]()
            for (li, l) in lines.enumerated() where per[li].count >= MIN_FRAMES {
                if let (a, b) = intersect(per[li].map { $0.1 }, l.A, l.B) { next.append(Line3D(A: a, B: b, Wp: l.Wp)) }
            }
            lines = next
        }
        let final = edges(lines)
        var keep = [Int](), errs = [Double](), seen = [Double]()
        for li in lines.indices {
            let e = final[li].map { abs($0.2) }.sorted()
            if e.count >= MIN_FRAMES && e[e.count / 2] < MAX_ERR { keep.append(li); errs.append(e[e.count / 2]); seen.append(Double(e.count)) }
        }
        // 4. anchors per frame: lines whose edge is found within VIS_ERR px, sides whose depth agrees with the line
        var visible = [[Int]](repeating: [], count: N)
        for li in keep { for (k, _, off) in final[li] where abs(off) <= VIS_ERR { visible[k].append(li) } }
        var out = [FrameLines](repeating: FrameLines(), count: N)
        DispatchQueue.concurrentPerform(iterations: N) { k in
            guard !visible[k].isEmpty, let z = depth(k) else { return }
            var fl = FrameLines()
            for li in visible[k] {
                let l = lines[li]
                var uv = [SIMD2<Double>](), q = [Double]()
                for j in 0..<60 {
                    let (p, zq) = cams[k].project(l.A + (0.03 + 0.94 * Double(j) / 59) * (l.B - l.A))
                    if zq > 0.1 && p.x > 4 && p.x < Double(W - 5) && p.y > 4 && p.y < Double(H - 5) { uv.append(p); q.append(zq) }
                }
                if uv.count < 5 { continue }
                let dd = uv.last! - uv.first!, len = (dd * dd).sum().squareRoot(); if len < 10 { continue }
                let d = dd / len, n = SIMD2(-d.y, d.x)
                for sd in [-1.0, 1.0] {
                    var on = [SIMD3<Float>]()
                    for (p0, zq) in zip(uv, q) {
                        let p = p0 + sd * Double(OFF) * n, u = Int(p.x), v = Int(p.y)
                        let zz = z[min(max(v, 0), H - 1) * W + min(max(u, 0), W - 1)]
                        if zz > 0 && abs(Double(zz) / zq - 1) < Double(SIDE_TOL) { on.append(SIMD3(Float(p.x), Float(p.y), Float(zq))) }
                    }
                    if Double(on.count) < 0.5 * Double(uv.count) { continue }   // background side of an occlusion
                    fl.anchors += on
                    let seg = Segment(x0: Float(uv.first!.x), y0: Float(uv.first!.y), x1: Float(uv.last!.x), y1: Float(uv.last!.y))
                    fl.fits.append(Fit(seg: seg, side: Float(sd), a: Float(1 / q.first!), b: Float(1 / q.last! - 1 / q.first!)))
                }
            }
            out[k] = fl
        }
        let nA = out.map { Double($0.anchors.count) }.sorted()
        let log = String(format: "3D lines: candidates %d, without repeats %d, triangulated %d (median error %.2f px, frames per line %.0f); anchors per frame median %.0f; %.0f s",
                         nCand, nUniq, keep.count, errs.isEmpty ? .nan : errs.sorted()[errs.count / 2], seen.isEmpty ? 0 : seen.sorted()[seen.count / 2],
                         nA.isEmpty ? 0 : nA[nA.count / 2], Date().timeIntervalSince(t0))
        return (out, log)
    }

    /// Diagnostics: waviness of depth along photo lines in a depth directory (every 5th good frame, segments >= MIN_LEN px, both sides at
    /// OFF px): per side the mean |relative deviation| of 1/z from a trimmed affine fit (worst 20 % of samples dropped); median and p90 over sides.
    static func straightnessReport(placeDir: String, dir: String) throws {
        let files = PlaceFiles(placeDir)
        let index = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex)))
        let good = Set(try JSONDecoder().decode(Split.GoodFrames.self, from: Data(contentsOf: URL(fileURLWithPath: files.goodFrames))).good)
        let ims = index.images.filter { good.contains($0.name) }, W = index.tex[0], H = index.tex[1]
        let pick = Array(stride(from: 0, to: ims.count, by: 5)), lock = NSLock(); var dev = [Double]()
        DispatchQueue.concurrentPerform(iterations: pick.count) { j in
            let base = ims[pick[j]].name.dropLast(4)
            guard let im = try? Image8.read(files.sessionTex(base)), let z = try? Split.readDepth("\(placeDir)/session/depth/\(dir)/\(base).bin", W * H) else { return }
            var local = [Double]()
            for sg in detect(gray(im), W, H) { for side: Float in [-1, 1] {
                let L = sg.length, dx = (sg.x1 - sg.x0) / L, dy = (sg.y1 - sg.y0) / L
                var t = [Float](), iz = [Float]()
                for k in 0..<max(8, Int(L / 3)) {
                    let tt = 0.05 + 0.9 * Float(k) / Float(max(8, Int(L / 3)) - 1)
                    let u = Int(sg.x0 + tt * L * dx - side * OFF * dy), v = Int(sg.y0 + tt * L * dy + side * OFF * dx)
                    if u < 0 || v < 0 || u >= W || v >= H { continue }
                    if z[v * W + u] > 0 { t.append(tt); iz.append(1 / z[v * W + u]) }
                }
                if t.count < 8 { continue }
                var use = [Bool](repeating: true, count: t.count), r = [Float](repeating: 0, count: t.count)
                for _ in 0..<3 {
                    var n: Float = 0, st: Float = 0, si: Float = 0, stt: Float = 0, sti: Float = 0
                    for k in t.indices where use[k] { n += 1; st += t[k]; si += iz[k]; stt += t[k] * t[k]; sti += t[k] * iz[k] }
                    let den = n * stt - st * st; if abs(den) < 1e-12 { break }
                    let b = (n * sti - st * si) / den, a = (si - b * st) / n
                    for k in t.indices { r[k] = abs(a + b * t[k] - iz[k]) / iz[k] }
                    let cut = r.sorted()[Int(0.8 * Float(r.count - 1))]; for k in t.indices { use[k] = r[k] <= cut }
                }
                let kept = t.indices.filter { use[$0] }.map { Double(r[$0]) }
                if !kept.isEmpty { local.append(kept.reduce(0, +) / Double(kept.count)) }
            } }
            lock.lock(); dev += local; lock.unlock()
        }
        dev.sort()
        print(String(format: "%@: %d line sides in %d frames; deviation of 1/z from a straight 3D line: median %.3f %%, p75 %.3f %%, p90 %.3f %%",
                     dir, dev.count, pick.count, dev[dev.count / 2] * 100, dev[Int(0.75 * Double(dev.count))] * 100, dev[Int(0.9 * Double(dev.count))] * 100))
    }
}
