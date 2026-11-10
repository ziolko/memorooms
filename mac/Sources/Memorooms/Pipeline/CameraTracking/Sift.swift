// SIFT feature extraction on the GPU (Metal) - the same algorithm as VLFeat vl_sift, which colmap feature_extractor (CPU) uses:
// Gaussian pyramid (first octave -1 = 2× linear upsampling, incremental smoothing, border by replication), DoG, extrema
// 3×3×3 with quadratic refinement (up to 5 shifts), peak and edge thresholds, orientations (36 bins bilinear, 6 smoothings,
// peaks >= 0.8 max, first 2 like COLMAP), descriptor 4×4×8 (trilinear, Gaussian window σ = 2 bins, magnif 3),
// L2 normalization -> clip 0.2 -> L2 -> L1-root (COLMAP) -> ×512 uint8 -> UBC permutation. Level selection up to max features and masks
// as in COLMAP (feature/sift.cc, controllers/feature_extraction.cc). Grayscale like COLMAP: 0.2126 R + 0.7152 G + 0.0722 B (+0.5).
// Differences from VLFeat: exact atan2/sqrt/exp instead of table approximations; floating-point computations in a different order.
// No downscaling of large images (COLMAP: max_image_size 3200) - frames from step 1 are at most 1920×1440 (Frames.W × H).
// Check on the same files (test-sift): 99.9 % of the same points, position error 0.000 px, descriptor distance 4.5 (random 440).
import Foundation
import Metal
import SQLite3

enum Sift {
    struct Opts { var octaves = 4, levels = 3, firstOctave = -1; var peak = 0.02 / 3, edge = 10.0; var maxOrient = 2, maxFeatures = 8192 }
    /// Point in image pixels (COLMAP convention: pixel center +0.5), scale, orientation (rad).
    struct Key { var x: Float, y: Float, scale: Float, ori: Float }
    struct Features { var keys: [Key]; var desc: [UInt8] }                      // desc: keys.count × 128 (UBC)

    /// Candidate from the GPU (layout matching the `detect` kernel): position and scale in the image and in the octave, DoG level, octave.
    struct Cand { var x: Float, y: Float, sigma: Float, s: Float; var level: Int32; var ox: Float, oy: Float, osig: Float; var o: Int32 }

    static let gpu = GPU.shared
    static var loaded = false
    static let MAX_CANDIDATES = 1 << 17                                          // candidates per octave

    /// GPU buffers for the largest octave (base dimensions w, h after upsampling).
    final class Work {
        var w = 0, h = 0
        var gaussLevels = [MTLBuffer](), tmp: MTLBuffer, dog: MTLBuffer, grad: MTLBuffer, cand: MTLBuffer, count: MTLBuffer, ang: MTLBuffer, nang: MTLBuffer, desc: MTLBuffer, gray: MTLBuffer
        init(w: Int, h: Int, levels: Int, maxo: Int) {
            self.w = w; self.h = h; let n = w * h
            for _ in 0..<(levels + 3) { gaussLevels.append(gpu.zeros(4 * n)) }
            tmp = gpu.zeros(4 * n); dog = gpu.zeros(4 * n * (levels + 2)); grad = gpu.zeros(8 * n * levels)
            cand = gpu.zeros(MemoryLayout<Cand>.stride * MAX_CANDIDATES); count = gpu.zeros(4)
            ang = gpu.zeros(4 * MAX_CANDIDATES * maxo); nang = gpu.zeros(4 * MAX_CANDIDATES); desc = gpu.zeros(128 * MAX_CANDIDATES * maxo); gray = gpu.zeros(4 * n)
        }
    }

    /// Image size (width or height) at octave o (o = -1: doubled).
    static func octaveSize(_ size: Int, _ o: Int) -> Int { o < 0 ? size << (-o) : size >> o }
    static var work: Work? = nil

    static func gaussKernel(_ sigma: Double) -> [Float] {
        let r = max(Int(ceil(4 * sigma)), 1); var k = [Float](repeating: 0, count: 2 * r + 1), acc: Float = 0
        for j in 0...(2 * r) { let d = Float(j - r) / Float(sigma); k[j] = exp(-0.5 * d * d); acc += k[j] }
        return k.map { $0 / acc }
    }

    /// Features of a grayscale image (float 0..1, w × h); mask: 0 = skip (like COLMAP, after level selection).
    static func extract(_ gray: [Float], w: Int, h: Int, mask: Image8? = nil, _ opt: Opts = Opts()) -> Features {
        if !loaded { try! gpu.load(Paths.kernel("sift"), library: "sift"); loaded = true }
        let S = opt.levels, oMin = opt.firstOctave, sigmak = pow(2.0, 1.0 / Double(S)), sigma0 = 1.6 * sigmak
        let dsigma0 = sigma0 * (1 - 1 / (sigmak * sigmak)).squareRoot()
        let baseW = octaveSize(w, oMin), baseH = octaveSize(h, oMin)
        if work == nil || work!.w * work!.h < baseW * baseH { work = Work(w: baseW, h: baseH, levels: S, maxo: opt.maxOrient) }
        let wk = work!
        memcpy(wk.gray.contents(), gray, 4 * w * h)
        var levelKeys = [[(Key, [UInt8])]]()                                     // per level (octave, DoG): keys with orientations + descriptors
        var levelCount = [Int]()                                                 // number of points per level (without duplication by orientations)
        let numDoG = S + 2, numGauss = S + 3
        for oi in 0..<opt.octaves {
            let o = oMin + oi, ow = octaveSize(w, o), oh = octaveSize(h, o), n = ow * oh
            let cmd = gpu.q.makeCommandBuffer()!
            // level 0 of the octave: from the image (first octave) or downsampled from the previous octave, then smoothed up to sigma0 / sigmak
            if oi == 0 {
                precondition(o == -1 || o == 0, "first octave only -1 or 0")
                if o < 0 { gpu.run("sift_up2", n, [wk.gray, wk.gaussLevels[0], Int32(w), Int32(h)], cmd: cmd) } else { memcpyGPU(wk.gray, wk.gaussLevels[0], 4 * n, cmd) }
                let targetSigma = sigma0 * pow(sigmak, -1.0), currentSigma = 0.5 * pow(2.0, Double(-oMin))
                if targetSigma > currentSigma { smooth(wk, 0, 0, ow, oh, (targetSigma * targetSigma - currentSigma * currentSigma).squareRoot(), cmd) }
            } else {
                let pw = ow * 2, ph = oh * 2
                gpu.run("sift_down2", n, [wk.gaussLevels[S], wk.tmp, Int32(pw), Int32(ph)], cmd: cmd)   // level s_best = min(s_min + S, s_max) = S - 1 (index S)
                memcpyGPU(wk.tmp, wk.gaussLevels[0], 4 * n, cmd)
                let targetSigma = sigma0 * pow(sigmak, -1.0), currentSigma = sigma0 * pow(sigmak, Double(S - 1 - S))
                if targetSigma > currentSigma { smooth(wk, 0, 0, ow, oh, (targetSigma * targetSigma - currentSigma * currentSigma).squareRoot(), cmd) }
            }
            for g in 1..<numGauss { smooth(wk, g - 1, g, ow, oh, dsigma0 * pow(sigmak, Double(g - 1)), cmd) }   // s = g - 1 (s_min = -1)
            for d in 0..<numDoG { gpu.run("sift_dog", n, [wk.gaussLevels[d], wk.gaussLevels[d + 1], wk.dog, Int32(n), Int32(n * d)], cmd: cmd) }
            for g in 1...S { gpu.run("sift_grad", n, [wk.gaussLevels[g], wk.grad, Int32(ow), Int32(oh), Int32(2 * n * (g - 1))], cmd: cmd) }
            memset(wk.count.contents(), 0, 4)
            gpu.run("sift_detect", (numDoG - 2) * n, [wk.dog, Int32(ow), Int32(oh), Int32(numDoG), Float(opt.peak), Float(opt.edge), Float(sigma0), Int32(S), Int32(o),
                                                     wk.count, wk.cand, UInt32(MAX_CANDIDATES)], cmd: cmd)
            cmd.commit(); cmd.waitUntilCompleted()
            let numCand = min(Int(wk.count.contents().load(as: UInt32.self)), MAX_CANDIDATES)
            if ProcessInfo.processInfo.environment["MEMOROOMS_SIFT_DEBUG"] != nil { print("  octave \(o): \(ow)×\(oh), candidates \(wk.count.contents().load(as: UInt32.self)) (limit \(MAX_CANDIDATES))") }
            var perLevel = [[(Key, [UInt8])]](repeating: [], count: S), perLevelCount = [Int](repeating: 0, count: S)
            if numCand > 0 {
                let cmd2 = gpu.q.makeCommandBuffer()!
                gpu.run("sift_orient", numCand, [wk.cand, wk.grad, Int32(ow), Int32(oh), Int32(opt.maxOrient), wk.ang, wk.nang, UInt32(numCand)], cmd: cmd2)
                gpu.run("sift_descr", numCand * opt.maxOrient, [wk.cand, wk.grad, Int32(ow), Int32(oh), Int32(opt.maxOrient), wk.ang, wk.nang, wk.desc, UInt32(numCand)], cmd: cmd2)
                cmd2.commit(); cmd2.waitUntilCompleted()
                let cands = UnsafeBufferPointer(start: wk.cand.contents().assumingMemoryBound(to: Cand.self), count: numCand)
                let numAngles = wk.nang.contents().assumingMemoryBound(to: Int32.self), ang = wk.ang.contents().assumingMemoryBound(to: Float.self)
                let desc = wk.desc.contents().assumingMemoryBound(to: UInt8.self)
                for i in 0..<numCand {
                    let c = cands[i], lv = Int(c.level); perLevelCount[lv] += 1
                    for k in 0..<Int(numAngles[i]) {
                        let j = opt.maxOrient * i + k                           // slot of orientation k of candidate i
                        let key = Key(x: c.x + 0.5, y: c.y + 0.5, scale: c.sigma, ori: ang[j])
                        perLevel[lv].append((key, Array(UnsafeBufferPointer(start: desc + 128 * j, count: 128))))
                    }
                }
            }
            levelKeys.append(contentsOf: perLevel); levelCount.append(contentsOf: perLevelCount)
        }
        // levels from the coarsest until max features is exceeded (like COLMAP: the whole exceeding level is kept)
        var firstLevel = 0, total = 0
        for i in stride(from: levelKeys.count - 1, through: 0, by: -1) { total += levelCount[i]; if total > opt.maxFeatures { firstLevel = i; break } }
        @inline(__always) func masked(_ k: Key) -> Bool {
            guard let m = mask else { return false }
            let x = Int(k.x), y = Int(k.y)
            return x >= 0 && x < m.w && y >= 0 && y < m.h && m.px[y * m.w * m.c + x * m.c] == 0
        }
        var keys = [Key](), desc = [UInt8]()
        for i in firstLevel..<levelKeys.count {
            for (k, d) in levelKeys[i] where !masked(k) { keys.append(k); desc.append(contentsOf: d) }
        }
        return Features(keys: keys, desc: desc)
    }

    static func memcpyGPU(_ src: MTLBuffer, _ dst: MTLBuffer, _ bytes: Int, _ cmd: MTLCommandBuffer) {
        let e = cmd.makeBlitCommandEncoder()!
        e.copy(from: src, sourceOffset: 0, to: dst, destinationOffset: 0, size: bytes); e.endEncoding()
    }
    /// Separable Gaussian blur of level `from` into level `to` (through wk.tmp).
    static func smooth(_ wk: Work, _ from: Int, _ to: Int, _ w: Int, _ h: Int, _ sigma: Double, _ cmd: MTLCommandBuffer) {
        let k = gaussKernel(sigma), r = Int32(k.count / 2), n = w * h
        gpu.run("sift_gauss", n, [wk.gaussLevels[from], wk.tmp, k, r, Int32(w), Int32(h), Int32(0)], cmd: cmd)
        gpu.run("sift_gauss", n, [wk.tmp, wk.gaussLevels[to], k, r, Int32(w), Int32(h), Int32(1)], cmd: cmd)
    }

    // MARK: images and database

    /// Grayscale like COLMAP (Bitmap::CloneAsGrey): 0.2126 R + 0.7152 G + 0.0722 B + 0.5 -> uint8 -> /255.
    static func gray(_ path: String) throws -> ([Float], Int, Int) {
        let im = try Image8.read(path, channels: 3)                               // BGR
        var g = [Float](repeating: 0, count: im.w * im.h)
        for i in 0..<(im.w * im.h) {
            let b = Float(im.px[3 * i]), gg = Float(im.px[3 * i + 1]), r = Float(im.px[3 * i + 2])
            g[i] = Float(UInt8(min(255, 0.2126 * r + 0.7152 * gg + 0.0722 * b + 0.5))) / 255
        }
        return (g, im.w, im.h)
    }

    /// Features of all images from the images table -> keypoints, descriptors (replaces existing ones); masks <masks>/<name>.png (0 = skip).
    /// Mask <masks>/<name>.png if it exists.
    static func loadMask(_ masks: String?, _ name: String) throws -> Image8? {
        guard let dir = masks, FileManager.default.fileExists(atPath: "\(dir)/\(name).png") else { return nil }
        return try Image8.read("\(dir)/\(name).png", channels: 1)
    }

    static func runDB(db path: String, images: String, masks: String?, _ opt: Opts = Opts(), progress: ((Double) -> Void)? = nil, log: ((String) -> Void)? = nil) throws {
        let t0 = Date(), database = try Match.DB(path)
        var imageList = [(UInt32, String)]()
        try database.rows("SELECT image_id, name FROM images ORDER BY image_id") { s in imageList.append((UInt32(sqlite3_column_int64(s, 0)), String(cString: sqlite3_column_text(s, 1)))) }
        try database.exec("DELETE FROM keypoints; DELETE FROM descriptors; BEGIN")
        var insertKeypoints: OpaquePointer?, insertDescriptors: OpaquePointer?
        guard sqlite3_prepare_v2(database.db, "INSERT INTO keypoints (image_id, rows, cols, data) VALUES (?, ?, 6, ?)", -1, &insertKeypoints, nil) == SQLITE_OK,
              sqlite3_prepare_v2(database.db, "INSERT INTO descriptors (image_id, type, rows, cols, data) VALUES (?, 0, ?, 128, ?)", -1, &insertDescriptors, nil) == SQLITE_OK
        else { throw database.sqliteError() }
        defer { sqlite3_finalize(insertKeypoints); sqlite3_finalize(insertDescriptors) }
        let transient = Match.DB.transient
        var total = 0, tGPU = 0.0
        for (k, (id, name)) in imageList.enumerated() {
            let (g, w, h) = try gray("\(images)/\(name)")
            let mask = try loadMask(masks, name)
            let t = Date(); let f = extract(g, w: w, h: h, mask: mask, opt); tGPU += Date().timeIntervalSince(t)
            // keypoint rows in COLMAP layout: x, y, affine shape a11 a12 a21 a22 (= scale · rotation)
            var kp = [Float](); kp.reserveCapacity(6 * f.keys.count)
            for q in f.keys { let c = q.scale * cos(q.ori), sn = q.scale * sin(q.ori); kp += [q.x, q.y, c, -sn, sn, c] }
            sqlite3_bind_int64(insertKeypoints, 1, Int64(id)); sqlite3_bind_int64(insertKeypoints, 2, Int64(f.keys.count))
            kp.withUnsafeBytes { _ = sqlite3_bind_blob(insertKeypoints, 3, $0.baseAddress, Int32($0.count), transient) }
            guard sqlite3_step(insertKeypoints) == SQLITE_DONE else { throw database.sqliteError() }; sqlite3_reset(insertKeypoints)
            sqlite3_bind_int64(insertDescriptors, 1, Int64(id)); sqlite3_bind_int64(insertDescriptors, 2, Int64(f.keys.count))
            f.desc.withUnsafeBytes { _ = sqlite3_bind_blob(insertDescriptors, 3, $0.baseAddress, Int32($0.count), transient) }
            guard sqlite3_step(insertDescriptors) == SQLITE_DONE else { throw database.sqliteError() }; sqlite3_reset(insertDescriptors)
            total += f.keys.count
            if (k + 1) % 100 == 0 || k + 1 == imageList.count { log?("features: \(k + 1) / \(imageList.count) images, \(total / (k + 1)) per image") }
            if (k + 1) % 10 == 0 { progress?(Double(k + 1) / Double(imageList.count)) }
        }
        try database.exec("COMMIT")
        print(String(format: "DONE: %d images, %d features (%.0f per image); extraction %.1f s, total %.1f s", imageList.count, total, Double(total) / Double(max(1, imageList.count)), tGPU, Date().timeIntervalSince(t0)))
    }

    /// Euclidean distance between descriptor i of `a` and descriptor j of `b` (128 bytes each).
    static func descriptorDistance(_ a: [UInt8], _ i: Int, _ b: [UInt8], _ j: Int) -> Double {
        var s2 = 0.0
        for k in 0..<128 { let u = Double(a[128 * i + k]) - Double(b[128 * j + k]); s2 += u * u }
        return s2.squareRoot()
    }

    /// Upper median (0 for an empty array).
    static func upperMedian(_ a: [Double]) -> Double { a.isEmpty ? 0 : a.sorted()[a.count / 2] }

    /// Agreement check against COLMAP features in the database: first n images; repeatability (our point within 1 px, scale 10 %, angle 10°),
    /// descriptor distance of matched points vs random ones.
    static func compare(db path: String, images: String, masks: String?, n: Int, _ opt: Opts = Opts()) throws {
        let database = try Match.DB("file:\(path)?immutable=1")
        var imageList = [(UInt32, String)]()
        try database.rows("SELECT image_id, name FROM images ORDER BY image_id LIMIT \(n)") { s in imageList.append((UInt32(sqlite3_column_int64(s, 0)), String(cString: sqlite3_column_text(s, 1)))) }
        let (colmapDesc, descOffset) = try database.descriptors()
        var colmapKeypoints = [UInt32: [Float]]()
        try database.rows("SELECT image_id, rows, data FROM keypoints") { s in let id = UInt32(sqlite3_column_int64(s, 0)), m = Int(sqlite3_column_int64(s, 1))
            if let b = sqlite3_column_blob(s, 2) { colmapKeypoints[id] = Array(UnsafeBufferPointer(start: b.assumingMemoryBound(to: Float.self), count: 6 * m)) } }
        /// octave index 0...5 of a keypoint scale (o + 1 for scale 1.6 · 2^o)
        func octaveBin(_ scale: Float) -> Int { max(0, min(5, Int(floor(log2(Double(scale) / 1.6)) + 1))) }
        var g = SplitMix(5)
        for (id, name) in imageList {
            let (gr, w, h) = try gray("\(images)/\(name)")
            let mask = try loadMask(masks, name)
            let t = Date(); let f = extract(gr, w: w, h: h, mask: mask, opt); let dt = Date().timeIntervalSince(t)
            let c = colmapKeypoints[id] ?? [], nc = c.count / 6, (off, _) = descOffset[id] ?? (0, 0)
            // grid of our points (4 px cells)
            var grid = [Int: [Int]](); func cell(_ x: Float, _ y: Float) -> Int { Int(y / 4) * 100000 + Int(x / 4) }
            for (i, q) in f.keys.enumerated() { grid[cell(q.x, q.y), default: []].append(i) }
            var hit = 0, dpos = [Double](), ddesc = [Double](), drand = [Double](), octHit = [Int: Int](), octAll = [Int: Int](), octOurs = [Int: Int]()
            for q in f.keys { octOurs[octaveBin(q.scale), default: 0] += 1 }
            for i in 0..<nc {
                let x = c[6 * i], y = c[6 * i + 1], a11 = c[6 * i + 2], a21 = c[6 * i + 4], sc = (a11 * a11 + a21 * a21).squareRoot(), ori = atan2(a21, a11)
                octAll[octaveBin(sc), default: 0] += 1
                // our nearest point in the 3×3 neighboring cells with a similar scale and orientation
                var best = -1, bestDist = Float(1)
                for dy in -1...1 { for dx in -1...1 { for j in grid[cell(x, y) + dy * 100000 + dx] ?? [] {
                    let q = f.keys[j], e = ((q.x - x) * (q.x - x) + (q.y - y) * (q.y - y)).squareRoot()
                    var da = abs(q.ori - ori); if da > .pi { da = 2 * .pi - da }
                    if e < bestDist && abs(log(q.scale / sc)) < 0.1 && da < 10 * .pi / 180 { bestDist = e; best = j }
                } } }
                if best < 0 { continue }
                hit += 1; dpos.append(Double(bestDist))
                ddesc.append(descriptorDistance(colmapDesc, off + i, f.desc, best))
                let r = Int(g.next() % UInt64(f.keys.count))
                drand.append(descriptorDistance(colmapDesc, off + i, f.desc, r))
                octHit[octaveBin(sc), default: 0] += 1
            }
            let med = upperMedian
            print(String(format: "%@: COLMAP %d features, ours %d; matched %d (%.1f %%), median position error %.3f px, median descriptor distance %.1f (random %.1f); %.0f ms",
                         name, nc, f.keys.count, hit, 100 * Double(hit) / Double(max(1, nc)), med(dpos), med(ddesc), med(drand), dt * 1000))
            print("   by octave (scale 1.6·2^o): " + (0...5).map { "o\($0 - 1): COLMAP \(octAll[$0] ?? 0) ours \(octOurs[$0] ?? 0) common \(octHit[$0] ?? 0)" }.joined(separator: "; "))
        }
    }

    // MARK: checks

    static func test() throws {
        var g = SplitMix(44), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("FAILED: \(what)") }; ok += 1; print("  ok: \(what)") }
        func u() -> Double { Double(g.next() >> 11) / Double(1 << 53) }
        // 1. Gaussian blobs of known scales on a uniform background -> a point at the center of each, scales in proportion
        let W = 256, H = 256
        var im = [Float](repeating: 0.5, count: W * H)
        let blobs: [(Double, Double, Double)] = [(60.3, 60.2, 2.5), (180.4, 70.1, 5), (100.2, 180.3, 10)]   // (x, y, σ); off the pixel grid (a tie of 4 pixels at the center = no extremum, as in VLFeat)
        for y in 0..<H { for x in 0..<W { for (bx, by, bs) in blobs {
            let d2 = (Double(x) + 0.5 - bx) * (Double(x) + 0.5 - bx) + (Double(y) + 0.5 - by) * (Double(y) + 0.5 - by)
            im[y * W + x] -= Float(0.4 * exp(-d2 / (2 * bs * bs))) } } }
        let f = extract(im, w: W, h: H, mask: nil, Opts(peak: 0.002))
        var found = [Key]()
        for (bx, by, bs) in blobs {
            let near = f.keys.filter { abs(Double($0.x) - bx) < 1.5 && abs(Double($0.y) - by) < 1.5 }
            guard let best = near.max(by: { $0.scale < $1.scale }) else {
                print("  points (\(f.keys.count)): " + f.keys.prefix(12).map { String(format: "(%.1f, %.1f, σ %.2f)", $0.x, $0.y, $0.scale) }.joined(separator: " "))
                throw Fail("FAILED: no point in blob \((bx, by, bs))") }
            found.append(best)
        }
        let ratios = (1..<blobs.count).map { Double(found[$0].scale / found[$0 - 1].scale) / (blobs[$0].2 / blobs[$0 - 1].2) }
        try expect(ratios.allSatisfy { abs($0 - 1) < 0.15 } && found.allSatisfy { Double($0.scale) > 0.5 * 1.0 },
                   String(format: "blobs σ 2.5/5/10: points at centers, scales %.2f/%.2f/%.2f (ratios %.2f, %.2f)", found[0].scale, found[1].scale, found[2].scale, ratios[0], ratios[1]))
        // 2. random texture rotated by 90°: point repeatability and descriptor agreement
        var noise = [Float](repeating: 0, count: W * H); for i in 0..<(W * H) { noise[i] = Float(u()) }
        let k = gaussKernel(1.5), r = k.count / 2
        var tmp = noise, tex = noise
        for y in 0..<H { for x in 0..<W { var a: Float = 0; for i in -r...r { a += k[i + r] * noise[y * W + min(max(x + i, 0), W - 1)] }; tmp[y * W + x] = a } }
        for y in 0..<H { for x in 0..<W { var a: Float = 0; for i in -r...r { a += k[i + r] * tmp[min(max(y + i, 0), H - 1) * W + x] }; tex[y * W + x] = a } }
        let lo = tex.min()!, hi = tex.max()!; tex = tex.map { ($0 - lo) / (hi - lo) }
        var rot = [Float](repeating: 0, count: W * H)                            // 90° counterclockwise rotation: new(x', y') = old(W-1-y', x')
        for yy in 0..<W { for xx in 0..<H { rot[yy * H + xx] = tex[xx * W + (W - 1 - yy)] } }
        let fa = extract(tex, w: W, h: H, mask: nil, Opts(peak: 0.002)), fb = extract(rot, w: H, h: W, mask: nil, Opts(peak: 0.002))
        var hit = 0, dd = [Double](), dr = [Double]()
        for (i, a) in fa.keys.enumerated() {
            let tx = a.y, ty = Float(W) - a.x                                        // (u, v) -> (v, W - u)
            var best = -1, bestDist: Float = 1
            for (j, b) in fb.keys.enumerated() {
                let e = ((b.x - tx) * (b.x - tx) + (b.y - ty) * (b.y - ty)).squareRoot()
                if e < bestDist && abs(log(b.scale / a.scale)) < 0.2 { bestDist = e; best = j }
            }
            if best < 0 { continue }
            hit += 1
            dd.append(descriptorDistance(fa.desc, i, fb.desc, best))
            let rj = Int(g.next() % UInt64(fb.keys.count))
            dr.append(descriptorDistance(fa.desc, i, fb.desc, rj))
        }
        let med = upperMedian
        let rep = Double(hit) / Double(max(1, fa.keys.count))
        try expect(fa.keys.count > 200 && rep > 0.8 && med(dd) < 0.4 * med(dr),
                   String(format: "texture rotated by 90°: %d points, repeatability %.0f %%, descriptor distance %.0f vs random %.0f", fa.keys.count, 100 * rep, med(dd), med(dr)))
        // 3. mask: left half excluded; feature limit: whole levels from the coarsest
        var mask = Image8(w: W, h: H, c: 1, fill: 255); for y in 0..<H { for x in 0..<(W / 2) { mask.px[y * W + x] = 0 } }
        let fm = extract(tex, w: W, h: H, mask: mask, Opts(peak: 0.002))
        try expect(fm.keys.allSatisfy { $0.x >= Float(W / 2) } && fm.keys.count > fa.keys.count / 4, "mask: \(fm.keys.count) points, all in the right half")
        let fl = extract(tex, w: W, h: H, mask: nil, Opts(peak: 0.002, maxFeatures: 100))
        try expect(fl.keys.count < fa.keys.count && fl.keys.map { $0.scale }.min()! > fa.keys.map { $0.scale }.min()!,
                   "limit 100 features: \(fl.keys.count) points (without limit \(fa.keys.count)), smallest scale \(String(format: "%.2f", fl.keys.map { $0.scale }.min()!)) > \(String(format: "%.2f", fa.keys.map { $0.scale }.min()!))")
        print("SIFT checks: \(ok) ok")
    }
}
