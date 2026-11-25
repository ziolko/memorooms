// Step 9: mirrors that collide with the real rooms. A mirror shows a phantom world behind its wall; when the recording also saw that
// space directly (the room behind the wall), the two contradict each other: camera tracking puts rooms in wrong places, frame evaluation
// throws away real frames, depth fusion takes the scale of reflected points. A mirror whose phantom world lies only in space never seen
// directly is left alone (it renders as a view through a window and does not pull the reconstruction apart).
// First pass (after split):
//  A. faces (Apple Vision landmarks on every session frame turned upright, frontal: pupil distance >= FRONTAL × face box width): the
//     reflected eyes are at Dv = f·IPD/ipd_px along the ray to them; mirror normal = that ray made horizontal (mirrors hang vertically),
//     plane at (Dv - DELTA)/2. Faces are grouped (normal, offset). A group is the operator's own reflection when it follows the camera
//     like a mirror image: the horizontal positions of the reflected eyes against the camera positions mirrored in the plane have
//     slope b ~ 1 (a real person stands where they stand: b ~ 0; one walking the same way as the camera can give any b); b within
//     FOLLOW, with the camera moving at least FOLLOW_MOVE m (rms, horizontal: lifting the phone by hand does not move the head). Sideways movement does not depend on the operator's pupil distance.
//  B. the plane is snapped to the wall: the densest layer of surface points within SNAP m of the face estimate, beside the reflection,
//     at the height of the reflected eyes.
//  C. outline: in every face frame, pixels whose surface lies behind the plane, not confirmed by a camera behind the plane, connected to
//     the reflected person; put on the plane (CELL grid), kept where enough face frames agree; openings where the camera walked through
//     the plane are removed; holes filled. An outline under MIN_AREA m² is no mirror (one that shows the operator's face is larger).
//  D. collision: rays of frames without any mirror in view carve free space and give surfaces; phantom points (rays through the
//     outline, more than 0.5 m behind the plane) that land in that free space or on those surfaces; share >= COLLIDE = a collision.
//  E. colliding mirrors: mirror pixels are added to the keyframe masks (a frame filled by a mirror more than DROP_SHARE is masked whole:
//     too little is left to place it), mirrors/pass1.json (planes, outlines, pass-1 camera centres) and the pass-1 session masks are kept,
//     and the steps colmap .. split are run again (their markers deleted; Pipeline.run starts over).
// Second pass (mirrors/pass1.json present): the mirror as a picture on the wall: mirror pixels of every frame (outlines carried over by
// the similarity between the two passes' camera centres) get the plane's depth in session/depth/da3p, the session masks go back to the
// pass-1 ones (people and bands only, the mirror is trained), and the frame evaluation (split) is redone on the new depth.
// Writes session/depth/da3p and session/masks on the second pass.
import CoreGraphics
import Foundation
import simd
import Vision

enum Mirrors {
    static let IPD: Float = 0.063, DELTA: Float = 0.25, FRONTAL: Float = 0.33, SNAP: Float = 0.30, VOX: Float = 0.08, CELL: Float = 0.10, SPAN: Float = 3.0
    static let FOLLOW_MOVE: Float = 0.1, FOLLOW: ClosedRange<Float> = 0.5...1.5, MIN_AREA: Float = 0.2, COLLIDE = 0.05, DROP_SHARE = 0.3
    static let UP = 1                                                          // session world: y up

    typealias F3 = SIMD3<Float>
    struct Mirror: Codable { let n: [Float]; let d: Float; let tang: [Float]; let c0: [Float]; let span: Float; let cell: Float; let nc: Int; let outline: [UInt8]; let collision: Double }
    struct Pass1: Codable { let mirrors: [Mirror]; let centers: [String: [Float]] }   // centers: pass-1 camera centre by source frame

    // MARK: geometry of a session
    struct Scene {
        let files: PlaceFiles; let index: Session.Index; let W: Int, H: Int; let fx: Float, fy: Float, cx: Float, cy: Float
        let R: [simd_float3x3]; let C: [F3]; let T: [Float]; let sane: [Bool]
        init(_ placeDir: String) throws {
            files = PlaceFiles(placeDir)
            index = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: files.sessionIndex)))
            W = index.tex[0]; H = index.tex[1]; fx = Float(index.K[0]); fy = Float(index.K[1]); cx = Float(index.K[2]); cy = Float(index.K[3])
            R = index.images.map { i in let m = i.c2w.map { Float($0) }
                return simd_float3x3(rows: [F3(m[0], m[1], m[2]), F3(m[4], m[5], m[6]), F3(m[8], m[9], m[10])]) }
            C = index.images.map { i in F3(Float(i.c2w[3]), Float(i.c2w[7]), Float(i.c2w[11])) }
            T = index.images.map { Float($0.t) }
            // wild registrations (far from everything) are left out
            var med = F3(0, 0, 0); for a in 0..<3 { let v = C.map { $0[a] }.sorted(); med[a] = v[v.count / 2] }
            let rad = C.map { simd_length($0 - med) }, mr = rad.sorted()[rad.count / 2]
            sane = rad.map { $0 < 8 * mr }
        }
        var N: Int { index.images.count }
        func depth(_ k: Int) throws -> [Float] { try Split.readDepth(files.depthDA3PFile(index.images[k].name.dropLast(4)), W * H) }
        /// Unit ray (world) and distance factor of pixel (x, y) of frame k: point = C + ray · z · norm.
        @inline(__always) func ray(_ k: Int, _ x: Float, _ y: Float) -> (F3, Float) {
            let r = R[k] * F3((x - cx) / fx, (y - cy) / fy, 1); let l = simd_length(r); return (r / l, l)
        }
    }

    static func median(_ a: [Float]) -> Float { let s = a.sorted(); return s[s.count / 2] }
    static func horizontal(_ v: F3) -> F3 { var h = v; h[UP] = 0; return simd_normalize(h) }
    static func tangent(_ n: F3) -> F3 { F3(-n.z, 0, n.x) }

    // MARK: binary image helpers (8-connectivity, like OpenCV)
    static func components(_ m: [Bool], _ w: Int, _ h: Int) -> [Int32] {
        var lab = [Int32](repeating: 0, count: w * h), next: Int32 = 0, stack = [Int]()
        for s in 0..<(w * h) where m[s] && lab[s] == 0 {
            next += 1; lab[s] = next; stack.append(s)
            while let p = stack.popLast() {
                let x = p % w, y = p / w
                for dy in -1...1 { for dx in -1...1 {
                    let xx = x + dx, yy = y + dy; guard xx >= 0, yy >= 0, xx < w, yy < h else { continue }
                    let q = yy * w + xx; if m[q] && lab[q] == 0 { lab[q] = next; stack.append(q) }
                } }
            }
        }
        return lab
    }
    /// Square dilation / erosion by a (2r+1)² box; outside the image counts as neither set (dilate) nor unset (erode), like OpenCV.
    static func box(_ m: [Bool], _ w: Int, _ h: Int, _ r: Int, dilate: Bool) -> [Bool] {
        var rows = [Bool](repeating: false, count: w * h), out = rows
        for y in 0..<h { for x in 0..<w {
            var v = !dilate
            for xx in max(0, x - r)...min(w - 1, x + r) { if m[y * w + xx] == dilate { v = dilate; break } }
            rows[y * w + x] = v
        } }
        for y in 0..<h { for x in 0..<w {
            var v = !dilate
            for yy in max(0, y - r)...min(h - 1, y + r) { if rows[yy * w + x] == dilate { v = dilate; break } }
            out[y * w + x] = v
        } }
        return out
    }
    /// Fills holes: unset regions not connected to the border become set.
    static func fillHoles(_ m: [Bool], _ w: Int, _ h: Int) -> [Bool] {
        var outside = [Bool](repeating: false, count: w * h), stack = [Int]()
        for x in 0..<w { stack.append(x); stack.append((h - 1) * w + x) }
        for y in 0..<h { stack.append(y * w); stack.append(y * w + w - 1) }
        while let p = stack.popLast() {
            if m[p] || outside[p] { continue }
            outside[p] = true; let x = p % w, y = p / w
            if x > 0 { stack.append(p - 1) }; if x < w - 1 { stack.append(p + 1) }; if y > 0 { stack.append(p - w) }; if y < h - 1 { stack.append(p + w) }
        }
        return (0..<(w * h)).map { !outside[$0] }
    }

    // MARK: A. faces
    struct Face { let k: Int; let n: F3; let off: Float; let Dv: Float; let Q: F3; let X: F3; let px: (Float, Float) }

    /// Faces with both pupils in a full-resolution session frame (BGR, sensor orientation), turned upright by quarter turns from up_cam
    /// (as Masks.personMask): (pupil midpoint, pupil distance in px, face box width in px), in sensor pixels.
    static func faces(_ x: Image8, up: [Double]) throws -> [(mid: (Float, Float), ipd: Float, box: Float)] {
        let W = x.w, H = x.h
        let ux = up.count > 1 ? up[0] : 0, uy = up.count > 1 ? up[1] : -1
        let turn = abs(ux) > abs(uy) ? (ux < 0 ? 1 : 3) : (uy < 0 ? 0 : 2)
        let (UW, UH) = turn % 2 == 1 ? (H, W) : (W, H)
        var rgba = [UInt8](repeating: 255, count: UW * UH * 4)
        x.px.withUnsafeBufferPointer { src in
            for sy in 0..<H { for sx in 0..<W {
                let u: Int
                switch turn { case 1: u = sx * UW + (H - 1 - sy); case 3: u = (W - 1 - sx) * UW + sy; case 2: u = (H - 1 - sy) * UW + (W - 1 - sx); default: u = sy * UW + sx }
                let i = 3 * (sy * W + sx), o = 4 * u
                rgba[o] = src[i + 2]; rgba[o + 1] = src[i + 1]; rgba[o + 2] = src[i]
            } }
        }
        let image: CGImage = try rgba.withUnsafeMutableBytes { bytes in
            guard let ctx = CGContext(data: bytes.baseAddress, width: UW, height: UH, bitsPerComponent: 8, bytesPerRow: UW * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
                  let image = ctx.makeImage() else { throw Fail("could not prepare the frame for face detection") }
            return image
        }
        let request = VNDetectFaceLandmarksRequest(); request.revision = VNDetectFaceLandmarksRequestRevision3
        try VNImageRequestHandler(cgImage: image).perform([request])
        // upright pixel (ux, uy) -> sensor pixel
        func sensor(_ px: Float, _ py: Float) -> (Float, Float) {
            switch turn {
            case 1: return (py, Float(H - 1) - px)
            case 3: return (Float(W - 1) - py, px)
            case 2: return (Float(W - 1) - px, Float(H - 1) - py)
            default: return (px, py)
            }
        }
        var out = [(mid: (Float, Float), ipd: Float, box: Float)]()
        for f in request.results ?? [] {
            guard let l = f.landmarks?.leftPupil?.normalizedPoints.first, let r = f.landmarks?.rightPupil?.normalizedPoints.first else { continue }
            let b = f.boundingBox
            func p(_ q: CGPoint) -> (Float, Float) {
                let xn = Float(b.origin.x + q.x * b.width), yn = Float(b.origin.y + q.y * b.height)
                return sensor(xn * Float(UW), (1 - yn) * Float(UH))
            }
            let pl = p(l), pr = p(r); let ex = pl.0 - pr.0, ey = pl.1 - pr.1; let ipd = (ex * ex + ey * ey).squareRoot()
            out.append((((pl.0 + pr.0) / 2, (pl.1 + pr.1) / 2), ipd, Float(b.width) * Float(UW)))
        }
        return out
    }

    // MARK: run
    static func run(placeDir: String) throws {
        let files = PlaceFiles(placeDir), dir = files.path("mirrors"), pass1Path = "\(dir)/pass1.json"
        try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        if FileManager.default.fileExists(atPath: pass1Path) { try second(placeDir: placeDir); return }
        let t0 = Date(), sc = try Scene(placeDir), N = sc.N, W = sc.W, H = sc.H
        let video = try Frames.Video.load(files.videoJSON)

        // A. faces in every frame (in parallel; Vision is thread safe per request)
        var found = [[Face]](repeating: [], count: N); let lock = NSLock(); var done = 0
        DispatchQueue.concurrentPerform(iterations: N) { k in
            guard sc.sane[k], let im = try? Image8.read(files.sessionFrame(sc.index.images[k].name.dropLast(4))),
                  let fs = try? autoreleasepool(invoking: { try faces(im, up: video.up_cam) }) else { return }
            let s = Float(im.w) / Float(W)                                       // full-resolution frame / tex
            var mine = [Face]()
            for f in fs where f.ipd >= FRONTAL * f.box && f.ipd > 0 {           // turned head: pupil distance foreshortened
                let (ray, _) = sc.ray(k, f.mid.0 / s, f.mid.1 / s)
                let Dv = s * sc.fx * IPD / f.ipd, n = horizontal(ray), c = (Dv - DELTA) / 2 * simd_dot(ray, n)
                mine.append(Face(k: k, n: n, off: simd_dot(n, sc.C[k]) + c, Dv: Dv, Q: sc.C[k] + ray * (Dv - DELTA) / 2, X: sc.C[k] + ray * Dv, px: (f.mid.0 / s, f.mid.1 / s)))
            }
            lock.withLock { found[k] = mine; done += 1; if done % 50 == 0 { Progress.report(0.6 * Double(done) / Double(N)) } }
        }
        let all = found.flatMap { $0 }
        var groups = [(n: F3, f: [Face])]()
        for f in all {
            var placed = false
            for g in groups.indices where simd_dot(groups[g].n, f.n) > cos(15 * Float.pi / 180) && abs(f.off - median(groups[g].f.map { $0.off })) < 0.5 {
                groups[g].f.append(f); groups[g].n = horizontal(groups[g].f.reduce(F3(0, 0, 0)) { $0 + $1.n } / Float(groups[g].f.count)); placed = true; break
            }
            if !placed { groups.append((f.n, [f])) }
        }
        print("frontal faces: \(all.count) in \(found.filter { !$0.isEmpty }.count) frames; groups \(groups.count) (\(Int(Date().timeIntervalSince(t0))) s)")
        var reflections = [(n: F3, d: Float, Q: F3, faces: [Face])]()
        for g in groups where g.f.count >= 4 {
            // the reflected eyes X (horizontal) against the camera mirrored in the plane, M·C (horizontal): X - X̄ = b (M·C - M·C̄)
            let Y = g.f.map { let c = sc.C[$0.k]; var y = c - 2 * simd_dot(c, g.n) * g.n; y[UP] = 0; return y }
            let X = g.f.map { var x = $0.X; x[UP] = 0; return x }
            let my = Y.reduce(F3(0, 0, 0), +) / Float(Y.count), mx = X.reduce(F3(0, 0, 0), +) / Float(X.count)
            var sxy: Float = 0, syy: Float = 0
            for (x, y) in zip(X, Y) { sxy += simd_dot(x - mx, y - my); syy += simd_length_squared(y - my) }
            let spread = (syy / Float(Y.count)).squareRoot(), b = sxy / max(syy, 1e-9), ts = g.f.map { sc.T[$0.k] }
            guard spread >= FOLLOW_MOVE else {
                print(String(format: "  group: %d faces, t %.0f..%.0f s: the camera moved too little to tell (%.2f m)", g.f.count, ts.min()!, ts.max()!, spread)); continue
            }
            let isReflection = FOLLOW.contains(b)
            print(String(format: "  group: %d faces, t %.0f..%.0f s: follows the camera %.2f (camera moved %.2f m) -> %@", g.f.count, ts.min()!, ts.max()!, b, spread,
                         isReflection ? "reflection" : b > FOLLOW.upperBound ? "not a reflection (moves on its own)" : "a real person"))
            if isReflection {
                var Q = F3(0, 0, 0); for a in 0..<3 { Q[a] = median(g.f.map { $0.Q[a] }) }
                reflections.append((g.n, median(g.f.map { $0.off }), Q, g.f))
            }
        }
        var mirrors = [Mirror]()
        if !reflections.isEmpty { mirrors = try find(sc, reflections) }
        Progress.report(0.9)
        let colliding = mirrors.filter { $0.collision >= COLLIDE }
        guard !colliding.isEmpty else {
            print(String(format: "DONE: mirrors %d, colliding with the rooms 0 - nothing to do (%.0f s)", mirrors.count, Date().timeIntervalSince(t0))); return
        }
        // E. masks for the second pass
        var written = 0, dropped = 0
        for k in 0..<N where sc.sane[k] {
            let z = try sc.depth(k); let mk = mask(sc, k, z, colliding); let share = Double(mk.filter { $0 }.count) / Double(W * H)
            guard share > 0 else { continue }
            let path = files.mask(sc.index.images[k].src); guard var m = try? Image8.read(path, channels: 1) else { continue }
            if share > DROP_SHARE { for i in m.px.indices { m.px[i] = 0 }; dropped += 1 }
            else { for y in 0..<m.h { for x in 0..<m.w where mk[(y * H / m.h) * W + x * W / m.w] { m.px[y * m.w + x] = 0 } } }
            try m.write(path); written += 1
        }
        let keep = "\(dir)/masks"; try? FileManager.default.removeItem(atPath: keep); try FileManager.default.createDirectory(atPath: keep, withIntermediateDirectories: true)
        for im in sc.index.images { try? FileManager.default.copyItem(atPath: files.sessionMask(im.name.dropLast(4)), toPath: "\(keep)/\(im.src.dropLast(4)).png") }
        var centers = [String: [Float]](); for (k, im) in sc.index.images.enumerated() where sc.sane[k] { centers[im.src] = [sc.C[k].x, sc.C[k].y, sc.C[k].z] }
        try JSONEncoder().encode(Pass1(mirrors: colliding, centers: centers)).write(to: URL(fileURLWithPath: pass1Path))
        for step: Pipeline.Step in [.colmap, .scale, .session, .depth, .split] { try? FileManager.default.removeItem(atPath: files.marker(step)) }
        print(String(format: "DONE: %d mirror(s) collide with the rooms: mirror pixels added to %d keyframe masks (%d masked whole); camera tracking .. frame evaluation will run again (%.0f s)",
                     colliding.count, written, dropped, Date().timeIntervalSince(t0)))
    }

    /// Mirror pixels of frame k (tex resolution): rays crossing an outline before reaching their surface (or with no depth).
    static func mask(_ sc: Scene, _ k: Int, _ z: [Float], _ ms: [Mirror], C: F3? = nil, R: simd_float3x3? = nil, planeT: UnsafeMutablePointer<Float>? = nil) -> [Bool] {
        let W = sc.W, H = sc.H, Ck = C ?? sc.C[k], Rk = R ?? sc.R[k]; var out = [Bool](repeating: false, count: W * H)
        for m in ms {
            let n = F3(m.n[0], m.n[1], m.n[2]), tang = F3(m.tang[0], m.tang[1], m.tang[2]); let side = simd_dot(Ck, n)
            if side > m.d - 0.05 { continue }
            for y in 0..<H { for x in 0..<W {
                let r = Rk * F3((Float(x) + 0.5 - sc.cx) / sc.fx, (Float(y) + 0.5 - sc.cy) / sc.fy, 1); let l = simd_length(r); let dd = r / l
                let den = simd_dot(dd, n); guard den > 1e-3 else { continue }
                let t = (m.d - side) / den; guard t > 0.2 else { continue }
                let zz = z[y * W + x]; guard zz <= 0.3 || t < zz * l + 0.05 else { continue }
                let q = Ck + dd * t; let u = Int(((simd_dot(q, tang) - m.c0[0] + m.span) / m.cell).rounded(.down)), v = Int(((q[UP] - m.c0[1] + m.span) / m.cell).rounded(.down))
                guard u >= 0, v >= 0, u < m.nc, v < m.nc, m.outline[u * m.nc + v] != 0 else { continue }
                let i = y * W + x
                if let p = planeT { let along = t / l; if !out[i] || along < p[i] { p[i] = along } }   // depth along the optical axis
                out[i] = true
            } }
        }
        return out
    }

    // MARK: B-D. plane, outline, collision
    static func find(_ sc: Scene, _ reflections: [(n: F3, d: Float, Q: F3, faces: [Face])]) throws -> [Mirror] {
        let N = sc.N, W = sc.W, H = sc.H
        // cloud: every 2nd frame, every 8th pixel, with the frame of each point
        var P = [F3](), PK = [Int32]()
        for k in stride(from: 0, to: N, by: 2) where sc.sane[k] {
            let z = try sc.depth(k)
            for y in stride(from: 4, to: H, by: 8) { for x in stride(from: 4, to: W, by: 8) {
                let zz = z[y * W + x]; guard zz > 0.3 else { continue }
                let (r, l) = sc.ray(k, Float(x) + 0.5, Float(y) + 0.5); P.append(sc.C[k] + r * zz * l); PK.append(Int32(k))
            } }
        }
        guard P.count > 1000 else { return [] }
        var lo = F3(0, 0, 0), hi = F3(0, 0, 0)
        for a in 0..<3 { let v = P.map { $0[a] }.sorted(); lo[a] = v[Int(0.005 * Double(v.count - 1))] - 1; hi[a] = v[Int(0.995 * Double(v.count - 1))] + 1 }
        let dims = (0..<3).map { Int(((hi[$0] - lo[$0]) / VOX).rounded(.up)) }, G = dims[0] * dims[1] * dims[2]
        @inline(__always) func vox(_ X: F3) -> Int? {
            let i = Int(((X.x - lo.x) / VOX).rounded(.down)), j = Int(((X.y - lo.y) / VOX).rounded(.down)), k = Int(((X.z - lo.z) / VOX).rounded(.down))
            guard i >= 0, j >= 0, k >= 0, i < dims[0], j < dims[1], k < dims[2] else { return nil }
            return (i * dims[1] + j) * dims[2] + k
        }
        var mirrors = [Mirror]()
        for refl in reflections {
            let n = refl.n, Q = refl.Q, tang = tangent(n)
            // B. snap to the wall
            var hist = [Int](repeating: 0, count: Int((2 * SNAP / 0.02).rounded()) + 1), near = 0
            for p in P where abs(simd_dot(p - Q, tang)) < 1.2 && abs(p[UP] - Q[UP]) < 0.4 {
                let s = simd_dot(p, n) - (refl.d - SNAP); guard s >= 0, s < 2 * SNAP else { continue }
                hist[min(hist.count - 1, Int(s / 0.02))] += 1; near += 1
            }
            let d = near > 50 ? refl.d - SNAP + Float(hist.indices.max { hist[$0] < hist[$1] }!) * 0.02 + 0.01 : refl.d
            let side = sc.C.map { simd_dot($0, n) - d }, front = side.map { $0 < -0.1 }, back = side.map { $0 > 0.1 }
            guard PK.filter({ front[Int($0)] }).count >= 100 else { continue }
            // surfaces seen from behind the plane (voxels with >= 2 points, grown by one voxel)
            var cnt = [UInt8](repeating: 0, count: G)
            for (p, k) in zip(P, PK) where back[Int(k)] { if let v = vox(p) { cnt[v] = min(255, cnt[v] + 1) } }
            var backG = [Bool](repeating: false, count: G)
            for i in 0..<dims[0] { for j in 0..<dims[1] { for k in 0..<dims[2] where cnt[(i * dims[1] + j) * dims[2] + k] >= 2 {
                for (a, b, c) in [(0, 0, 0), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)] {
                    let ii = i + a, jj = j + b, kk = k + c; if ii >= 0, jj >= 0, kk >= 0, ii < dims[0], jj < dims[1], kk < dims[2] { backG[(ii * dims[1] + jj) * dims[2] + kk] = true }
                }
            } } }
            // C. outline from the face frames
            let c0 = [simd_dot(Q, tang), Q[UP]], nc = Int(2 * SPAN / CELL); var acc = [Float](repeating: 0, count: nc * nc), used = 0
            for f in refl.faces where front[f.k] {
                let k = f.k, z = try sc.depth(k), Ck = sc.C[k]; let sideK = simd_dot(Ck, n)
                var cand = [Bool](repeating: false, count: W * H), tt = [Float](repeating: .infinity, count: W * H)
                var dirs = [F3](repeating: F3(0, 0, 0), count: W * H)
                for y in 0..<H { for x in 0..<W {
                    let i = y * W + x; let (dd, l) = sc.ray(k, Float(x) + 0.5, Float(y) + 0.5); dirs[i] = dd
                    let den = simd_dot(dd, n); guard den > 1e-3 else { continue }
                    let t = (d - sideK) / den; tt[i] = t
                    let zz = z[i]; guard zz > 0.3 else { continue }
                    let dist = zz * l; guard t > 0.2, t < dist - 0.1 - 0.03 * dist else { continue }
                    if let v = vox(Ck + dd * dist), backG[v] { continue }
                    cand[i] = true
                }
                }
                cand = box(box(cand, W, H, 2, dilate: false), W, H, 2, dilate: true)          // open 5×5
                let sx = min(max(Int(f.px.0), 0), W - 1), sy = min(max(Int(f.px.1), 0), H - 1)
                var body = [Bool](repeating: false, count: W * H)
                if z[sy * W + sx] <= 0.3 {                                        // the reflected person has no depth
                    let unknown = z.map { $0 <= 0.3 }; let ul = components(unknown, W, H); let id = ul[sy * W + sx]
                    for i in 0..<(W * H) where ul[i] == id { body[i] = true }
                }
                for y in max(sy - 3, 0)...min(sy + 3, H - 1) { for x in max(sx - 3, 0)...min(sx + 3, W - 1) { body[y * W + x] = true } }
                let ring = box(body, W, H, 3, dilate: true)
                let lab = components(cand, W, H); var ids = Set<Int32>()
                for i in 0..<(W * H) where ring[i] && lab[i] > 0 { ids.insert(lab[i]) }
                if ids.isEmpty { continue }
                var one = [Bool](repeating: false, count: nc * nc)
                for i in 0..<(W * H) where lab[i] > 0 && ids.contains(lab[i]) && tt[i].isFinite {
                    let q = Ck + dirs[i] * tt[i]
                    let u = Int(((simd_dot(q, tang) - c0[0] + SPAN) / CELL).rounded(.down)), v = Int(((q[UP] - c0[1] + SPAN) / CELL).rounded(.down))
                    if u >= 0, v >= 0, u < nc, v < nc { one[u * nc + v] = true }
                }
                for i in 0..<(nc * nc) where one[i] { acc[i] += 1 }; used += 1
            }
            // openings: where the camera walked through the plane there is no mirror
            var crossings = 0
            for i in 0..<(N - 1) where sc.sane[i] && sc.sane[i + 1] && (side[i] < 0) != (side[i + 1] < 0) && simd_length(sc.C[i + 1] - sc.C[i]) < 0.5 {
                let u = Int((simd_dot((sc.C[i] + sc.C[i + 1]) / 2, tang) - c0[0] + SPAN) / CELL); crossings += 1
                let a = max(u - 3, 0), b = min(u + 3, nc - 1); if a <= b { for uu in a...b { for v in 0..<nc { acc[uu * nc + v] = 0 } } }
            }
            var outline = acc.map { $0 >= max(2, 0.25 * Float(used)) }
            outline = box(box(outline, nc, nc, 1, dilate: true), nc, nc, 1, dilate: false)  // close 3×3
            let lab = components(outline, nc, nc), sd = nc / 2; var ids = Set<Int32>()
            for u in (sd - 3)...(sd + 3) { for v in (sd - 3)...(sd + 3) where lab[u * nc + v] > 0 { ids.insert(lab[u * nc + v]) } }
            outline = fillHoles(lab.map { $0 > 0 && ids.contains($0) }, nc, nc)
            let cells = outline.filter { $0 }.count
            let us = (0..<(nc * nc)).filter { outline[$0] }.map { $0 / nc }, vs = (0..<(nc * nc)).filter { outline[$0] }.map { $0 % nc }
            print(String(format: "  mirror: plane face %.2f m -> wall %.2f m; outline %.2f m² (%.1f × %.1f m) from %d face frames; walked through the plane %d times",
                         refl.d, d, Float(cells) * CELL * CELL, us.isEmpty ? 0 : Float(us.max()! - us.min()! + 1) * CELL, vs.isEmpty ? 0 : Float(vs.max()! - vs.min()! + 1) * CELL, used, crossings))
            guard Float(cells) * CELL * CELL >= MIN_AREA else {
                if cells > 0 { print(String(format: "    too small for a mirror (under %.2f m²)", MIN_AREA)) }
                continue
            }
            mirrors.append(Mirror(n: [n.x, n.y, n.z], d: d, tang: [tang.x, tang.y, tang.z], c0: c0, span: SPAN, cell: CELL, nc: nc, outline: outline.map { $0 ? 1 : 0 }, collision: 0))
        }
        guard !mirrors.isEmpty else { return [] }
        // D. collision: every 4th frame, every 16th pixel
        var free = [UInt8](repeating: 0, count: G), surf = [UInt8](repeating: 0, count: G); var phantom = [[F3]](repeating: [], count: mirrors.count)
        for k in stride(from: 0, to: N, by: 4) where sc.sane[k] {
            let z = try sc.depth(k); var rays = [(F3, Float, Int)]()                 // (direction, distance, mirror crossed or -1)
            var nRays = 0, crossed = 0
            for y in stride(from: 8, to: H, by: 16) { for x in stride(from: 8, to: W, by: 16) {
                nRays += 1; let zz = z[y * W + x]; guard zz > 0.3 else { continue }
                let (dd, l) = sc.ray(k, Float(x) + 0.5, Float(y) + 0.5); let dist = zz * l; var hit = -1
                for (mi, m) in mirrors.enumerated() {
                    let n = F3(m.n[0], m.n[1], m.n[2]), tang = F3(m.tang[0], m.tang[1], m.tang[2]); let side = simd_dot(sc.C[k], n)
                    guard side <= m.d - 0.05 else { continue }
                    let den = simd_dot(dd, n); guard den > 1e-3 else { continue }
                    let t = (m.d - side) / den; guard t > 0.2, t < dist + 0.05 else { continue }
                    let q = sc.C[k] + dd * t; let u = Int(((simd_dot(q, tang) - m.c0[0] + m.span) / m.cell).rounded(.down)), v = Int(((q[UP] - m.c0[1] + m.span) / m.cell).rounded(.down))
                    if u >= 0, v >= 0, u < m.nc, v < m.nc, m.outline[u * m.nc + v] != 0 { hit = mi; break }
                }
                if hit >= 0 { crossed += 1 }
                rays.append((dd, dist, hit))
            } }
            let evidence = Double(crossed) < 0.01 * Double(nRays)                // frames with no mirror in view
            for (dd, dist, hit) in rays {
                if hit >= 0 { phantom[hit].append(sc.C[k] + dd * dist); continue }
                guard evidence else { continue }
                if let v = vox(sc.C[k] + dd * dist) { surf[v] = min(255, surf[v] + 1) }
                var s: Float = 0.3
                while s < min(12, dist - 0.15) { if let v = vox(sc.C[k] + dd * s) { free[v] = min(255, free[v] + 1) }; s += VOX }
            }
        }
        for mi in mirrors.indices {
            let m = mirrors[mi], n = F3(m.n[0], m.n[1], m.n[2]); var total = 0, seen = 0
            for X in phantom[mi] where simd_dot(X, n) - m.d > 0.5 { guard let v = vox(X) else { continue }; total += 1; if free[v] >= 2 || surf[v] >= 2 { seen += 1 } }
            let collision = total >= 50 ? Double(seen) / Double(total) : 0
            print(String(format: "  mirror %d: phantom points %d, in space seen directly %.2f -> %@", mi + 1, total, collision, collision >= COLLIDE ? "collides with the rooms" : "no collision"))
            mirrors[mi] = Mirror(n: m.n, d: m.d, tang: m.tang, c0: m.c0, span: m.span, cell: m.cell, nc: m.nc, outline: m.outline, collision: collision)
        }
        return mirrors
    }

    // MARK: second pass
    static func second(placeDir: String) throws {
        let t0 = Date(), files = PlaceFiles(placeDir), dir = files.path("mirrors"), sc = try Scene(placeDir), W = sc.W, H = sc.H
        let p1 = try JSONDecoder().decode(Pass1.self, from: Data(contentsOf: URL(fileURLWithPath: "\(dir)/pass1.json")))
        // similarity this pass -> pass 1 from the camera centres of the same video frames (wild poses out, refit on the agreeing ones)
        var B = [F3](), A = [F3]()
        for (k, im) in sc.index.images.enumerated() where sc.sane[k] { if let a = p1.centers[im.src] { B.append(sc.C[k]); A.append(F3(a[0], a[1], a[2])) } }
        guard B.count >= 20 else { throw Fail("mirrors: too few frames in common with the first pass (\(B.count))") }
        var keep = [Bool](repeating: true, count: B.count), s: Float = 1, Rab = matrix_identity_float3x3, tr = F3(0, 0, 0), res = [Float]()
        for _ in 0..<4 {
            let ib = B.indices.filter { keep[$0] }; let mb = ib.reduce(F3(0, 0, 0)) { $0 + B[$1] } / Float(ib.count), ma = ib.reduce(F3(0, 0, 0)) { $0 + A[$1] } / Float(ib.count)
            var Sm = simd_double3x3(0); var vb: Double = 0
            for i in ib { let xa = SIMD3<Double>(A[i] - ma), xb = SIMD3<Double>(B[i] - mb); Sm += simd_double3x3(columns: (xa * xb.x, xa * xb.y, xa * xb.z)); vb += simd_length_squared(xb) }
            let (U, sv, Vt) = svd3(Sm); var Dg = SIMD3<Double>(1, 1, 1); if simd_determinant(U * Vt) < 0 { Dg.z = -1 }
            let Rd = U * simd_double3x3(diagonal: Dg) * Vt; s = Float(simd_dot(sv, Dg) / vb)
            Rab = simd_float3x3(columns: (SIMD3<Float>(Rd[0]), SIMD3<Float>(Rd[1]), SIMD3<Float>(Rd[2]))); tr = ma - s * (Rab * mb)
            res = B.indices.map { simd_length(s * (Rab * B[$0]) + tr - A[$0]) }
            let rk = ib.map { res[$0] }.sorted(); let thr = max(0.15, rk[Int(0.8 * Double(rk.count - 1))]); keep = res.map { $0 < thr }
        }
        let rs = res.sorted()
        print(String(format: "this pass -> first pass: scale %.4f, camera centre residual median %.3f m (%d common frames)", s, rs[rs.count / 2], B.count))
        var changed = 0, restored = 0
        for (k, im) in sc.index.images.enumerated() {
            let base = im.name.dropLast(4), path = files.depthDA3PFile(base)
            guard let raw = FileManager.default.contents(atPath: path) else { continue }
            var dm = raw.withUnsafeBytes { b in (0..<(W * H)).map { b.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self) } }
            var src = [UInt8](raw[(2 * W * H)...])
            let Ca = s * (Rab * sc.C[k]) + tr, Ra = Rab * sc.R[k]
            var planeT = [Float](repeating: .infinity, count: W * H)
            let z = dm.map { Float($0) / 1000 * s }                              // in pass-1 units
            let mir = planeT.withUnsafeMutableBufferPointer { mask(sc, k, z, p1.mirrors, C: Ca, R: Ra, planeT: $0.baseAddress) }
            // session mask: the pass-1 one (people and bands; the mirror is trained); frames new in this pass: mirror pixels used
            let kept = "\(dir)/masks/\(im.src.dropLast(4)).png"
            if FileManager.default.fileExists(atPath: kept) { try? FileManager.default.removeItem(atPath: files.sessionMask(base)); try FileManager.default.copyItem(atPath: kept, toPath: files.sessionMask(base)); restored += 1 }
            else if mir.contains(true), var m = try? Image8.read(files.sessionMask(base), channels: 1), m.w == W, m.h == H { for i in 0..<(W * H) where mir[i] { m.px[i] = 255 }; try m.write(files.sessionMask(base)) }
            guard mir.contains(true) else { continue }
            for i in 0..<(W * H) where mir[i] {
                let zp = planeT[i] / s                                          // this pass's units
                if dm[i] == 0 || Float(dm[i]) / 1000 > zp - 0.05 { dm[i] = UInt16(min(65535, max(0, (zp * 1000).rounded()))); src[i] = 1 }   // only the reflected room
            }
            var out = Data(capacity: 3 * W * H); dm.withUnsafeBytes { out.append(contentsOf: $0) }; out.append(contentsOf: src)
            try out.write(to: URL(fileURLWithPath: path)); changed += 1
        }
        try FileManager.default.moveItem(atPath: "\(dir)/pass1.json", toPath: "\(dir)/applied.json")
        print(String(format: "mirror pixels set to the plane in %d of %d frames; session masks from the first pass: %d; frame evaluation again", changed, sc.N, restored))
        try Split.run(placeDir: placeDir)
        print(String(format: "DONE: mirrors as pictures on the wall (%.0f s)", Date().timeIntervalSince(t0)))
    }

    /// SVD of a 3×3 matrix (U, singular values, Vᵀ) from the symmetric eigen decomposition of MᵀM.
    static func svd3(_ M: simd_double3x3) -> (simd_double3x3, SIMD3<Double>, simd_double3x3) {
        var V = matrix_identity_double3x3, S = M.transpose * M
        for _ in 0..<50 {                                                        // Jacobi sweeps
            for (p, q) in [(0, 1), (0, 2), (1, 2)] {
                let apq = S[q][p]; if abs(apq) < 1e-15 { continue }
                let theta = (S[q][q] - S[p][p]) / (2 * apq), t = (theta >= 0 ? 1 : -1) / (abs(theta) + (theta * theta + 1).squareRoot())
                let c = 1 / (t * t + 1).squareRoot(), sn = t * c
                var J = matrix_identity_double3x3; J[p][p] = c; J[q][q] = c; J[q][p] = sn; J[p][q] = -sn
                S = J.transpose * S * J; V = V * J
            }
        }
        var ev = SIMD3<Double>(S[0][0], S[1][1], S[2][2]); var order = [0, 1, 2].sorted { ev[$0] > ev[$1] }
        let Vs = simd_double3x3(columns: (V[order[0]], V[order[1]], V[order[2]])); ev = SIMD3(ev[order[0]], ev[order[1]], ev[order[2]]); order = []
        let sv = SIMD3<Double>(ev.x.squareRoot(), max(ev.y, 0).squareRoot(), max(ev.z, 0).squareRoot())
        var U = simd_double3x3(0)
        for i in 0..<3 { let u = M * Vs[i]; U[i] = sv[i] > 1e-12 ? u / sv[i] : SIMD3(0, 0, 0) }
        if sv.z <= 1e-12 { U[2] = simd_cross(U[0], U[1]) }
        return (U, sv, Vs.transpose)
    }
}
