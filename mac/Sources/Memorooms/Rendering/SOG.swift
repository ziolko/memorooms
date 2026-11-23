// SOG (PlayCanvas "Spatially Ordered Gaussians", version 3): a memory's splat on disk. A ZIP (Zip.swift) of lossless WebP textures
// (WebP.swift, libwebp) plus meta.json; every texture holds one texel per gaussian, in Morton order (neighbours in space are neighbours in the
// image, which is what the WebP prediction compresses):
//   means_l / means_u  position per axis: sign(v)·ln(|v|+1), 16 bits between meta mins and maxs (low byte, high byte)
//   scales             log scale per axis: index into a 256-entry codebook
//   quats              rotation as an exponential map: p = axis·θ/(π/2) (θ = half angle, w ≥ 0), round(p·127+128) per component
//   sh0                SH DC per channel: index into a 256-entry codebook; alpha = round(204·√opacity) (opacity linear)
//   shN_labels         index of the gaussian's SH vector in a palette (24 bits)
//   shN_centroids      the palette: 64 entries per row, one texel per coefficient (R, G, B channel), values as indices into a codebook
// Codebooks: optimal 1-D quantization of a 1024-bin histogram (dynamic programming). Palette: weighted k-means on the GPU, grown until
// the colour error it adds (view-averaged, 8-bit levels, weighted by how much each gaussian shows) is at most SH_COLOR_ERROR.
// meta.json "extras" holds {"memorooms": {key: value}} (the memory's metadata; Library). Reading also takes version 2 files
// (other programs) and "memorooms.<key> <value>" lines in "comments" (a PLY with our header comments converted by other tools).
import Accelerate
import Foundation
import Metal

enum SOG {
    static let VERSION = 3
    /// colour error the SH palette may add, in 8-bit levels (view-averaged RMS per channel, weighted by visibility)
    static let SH_COLOR_ERROR = 2.0
    /// palette search: k-means on a sample of SAMPLE vectors, starting with START_K entries (LLOYD rounds), growing by at most 2× per
    /// step (LLOYD_GROW rounds) up to PALETTE_MAX; then one round over all vectors and the final assignment
    static let SAMPLE = 1 << 20, START_K = 4096, LLOYD = 4, LLOYD_GROW = 3, PALETTE_MAX = 262144
    static let SH_C0 = 0.28209479177387814
    /// largest file read: a hostile count must not make the reader allocate tens of gigabytes
    static let MAX_GAUSSIANS = 1 << 24

    // MARK: writing

    /// Writes `model` as a .sog file with `meta` in meta.json extras ("memorooms").
    static func write(_ model: Gaussians, path: String, meta: [String: String]) throws {
        let n = model.n, t0 = Date()
        guard n > 0 else { throw Fail("SOG: empty splat") }
        let m = model.meansHost(), s3 = model.ls3.floats(3 * n), q = model.quats.floats(4 * n), op = model.opacHost(), dc = model.dc.floats(3 * n)
        let restK = model.restK, D = 3 * restK, rest = restK > 0 ? model.rest.floats(n * D) : []
        var stages = [String](), stageStart = Date()
        func stage(_ name: String) { stages.append(String(format: "%@ %.1f s", name, Date().timeIntervalSince(stageStart))); stageStart = Date() }
        let order = morton(m, n); stage("order")
        let w = (Int((Double(n).squareRoot() / 4).rounded(.up)) * 4), h = Int((Double(n) / Double(w) / 4).rounded(.up)) * 4
        guard w <= 16383, h <= 16383 else { throw Fail("SOG: too many gaussians (\(n))") }
        func texture() -> [UInt8] { [UInt8](repeating: 0, count: w * h * 4) }
        // positions
        var mins = [Double](repeating: .infinity, count: 3), maxs = [Double](repeating: -.infinity, count: 3)
        func logT(_ v: Double) -> Double { v < 0 ? -log(-v + 1) : log(v + 1) }
        for i in 0..<n { for a in 0..<3 { let v = logT(Double(m[3 * i + a])); mins[a] = min(mins[a], v); maxs[a] = max(maxs[a], v) } }
        var meansL = texture(), meansU = texture(), quats = texture(), scales = texture(), sh0 = texture()
        // codebooks (over all gaussians; order does not matter)
        let scaleBook = quantize1d(s3, alpha: 0.5, gamma: 0.25), colorBook = quantize1d(dc, alpha: 0.5, gamma: 0); stage("codebooks")
        meansL.withUnsafeMutableBufferPointer { ml in meansU.withUnsafeMutableBufferPointer { mu in quats.withUnsafeMutableBufferPointer { qt in
        scales.withUnsafeMutableBufferPointer { sc in sh0.withUnsafeMutableBufferPointer { c0 in
            DispatchQueue.concurrentPerform(iterations: 16) { part in
                let lo = part * n / 16, hi = (part + 1) * n / 16
                for i in lo..<hi {
                    let g = order[i], o = 4 * i
                    for a in 0..<3 {
                        let range = maxs[a] - mins[a], u = range > 0 ? Int(((logT(Double(m[3 * g + a])) - mins[a]) / range * 65535).rounded()) : 0
                        ml[o + a] = UInt8(u & 0xFF); mu[o + a] = UInt8((u >> 8) & 0xFF)
                        sc[o + a] = label(s3[3 * g + a], scaleBook); c0[o + a] = label(dc[3 * g + a], colorBook)
                    }
                    ml[o + 3] = 255; mu[o + 3] = 255; sc[o + 3] = 255
                    // rotation (w, x, y, z): unit, w ≥ 0, exponential map
                    var qw = Double(q[4 * g]), qx = Double(q[4 * g + 1]), qy = Double(q[4 * g + 2]), qz = Double(q[4 * g + 3])
                    let len = (qw * qw + qx * qx + qy * qy + qz * qz).squareRoot()
                    if len > 0 {
                        let s = (qw < 0 ? -1 : 1) / len; qw *= s; qx *= s; qy *= s; qz *= s
                        let sv = (qx * qx + qy * qy + qz * qz).squareRoot(), k = sv > 1e-12 ? atan2(sv, qw) / sv / (Double.pi / 2) : 1 / (Double.pi / 2)
                        func byte(_ v: Double) -> UInt8 { UInt8(min(max((v * 127 + 128).rounded(), 0), 255)) }
                        qt[o] = byte(qx * k); qt[o + 1] = byte(qy * k); qt[o + 2] = byte(qz * k)
                    } else { qt[o] = 128; qt[o + 1] = 128; qt[o + 2] = 128 }
                    qt[o + 3] = 255
                    let a = 1 / (1 + exp(-Double(op[g])))                     // linear opacity
                    c0[o + 3] = a > 0 ? UInt8(min(255, (a.squareRoot() * 204).rounded())) : 0
                }
            }
        } } } } }
        var files: [(String, [UInt8], Int, Int)] = [("means_l.webp", meansL, w, h), ("means_u.webp", meansU, w, h), ("quats.webp", quats, w, h),
                                                     ("scales.webp", scales, w, h), ("sh0.webp", sh0, w, h)]
        var json: [String: Any] = [
            "version": VERSION, "asset": ["generator": "Memorooms"], "count": n,
            "means": ["mins": mins, "maxs": maxs, "files": ["means_l.webp", "means_u.webp"]],
            "scales": ["codebook": scaleBook.map(Double.init), "files": ["scales.webp"]],
            "quats": ["files": ["quats.webp"]],
            "sh0": ["codebook": colorBook.map(Double.init), "files": ["sh0.webp"]],
            "extras": ["memorooms": meta]]
        var paletteNote = ""
        if restK > 0 {
            stage("textures")
            let (centroids, labels, error) = try palette(rest, n: n, D: D, opacity: op, logScales: s3); stage("palette")
            let K = centroids.count / D, shBook = quantize1d(centroids, alpha: 0.5, gamma: 0)
            let cw = 64 * restK, ch = (K + 63) / 64
            var cen = [UInt8](repeating: 0, count: cw * ch * 4), lab = texture()
            for e in 0..<K { for j in 0..<restK {
                let o = (e * restK + j) * 4
                for c in 0..<3 { cen[o + c] = label(centroids[e * D + j * 3 + c], shBook) }
                cen[o + 3] = 255
            } }
            for i in 0..<n { let l = labels[order[i]], o = 4 * i; lab[o] = UInt8(l & 0xFF); lab[o + 1] = UInt8((l >> 8) & 0xFF); lab[o + 2] = UInt8((l >> 16) & 0xFF); lab[o + 3] = 255 }
            files += [("shN_centroids.webp", cen, cw, ch), ("shN_labels.webp", lab, w, h)]
            json["shN"] = ["count": K, "bands": [3: 1, 8: 2, 15: 3, 24: 4][restK] ?? 0, "codebook": shBook.map(Double.init),
                           "files": ["shN_centroids.webp", "shN_labels.webp"]]
            paletteNote = String(format: ", SH palette %d (colour error %.2f levels)", K, error)
        }
        var encoded = [Data](repeating: Data(), count: files.count)
        let lock = NSLock()
        var failure: Error? = nil
        DispatchQueue.concurrentPerform(iterations: files.count) { k in
            do { let f = files[k], webp = try WebP.encodeLossless(rgba: f.1, width: f.2, height: f.3); lock.lock(); encoded[k] = webp; lock.unlock() }
            catch { lock.lock(); failure = error; lock.unlock() }
        }
        if let failure { throw failure }
        stage("webp")
        let metaData = try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys])
        let archive = try Zip.write((0..<files.count).map { (files[$0].0, encoded[$0]) } + [("meta.json", metaData)])
        try archive.write(to: URL(fileURLWithPath: path))
        print(String(format: "SOG: %d gaussians -> %.1f MB%@; %.1f s (%@)", n, Double(archive.count) / 1e6, paletteNote, Date().timeIntervalSince(t0), stages.joined(separator: ", ")))
    }

    /// Morton (Z-order) of the positions: 10 bits per axis over the bounding box; runs of more than 256 equal codes ordered again within
    /// their own box.
    static func morton(_ m: [Float], _ n: Int) -> [Int] {
        var order = Array(0..<n)
        func spread(_ v: UInt32) -> UInt64 {
            var x = UInt64(v & 0x3FF)
            x = (x ^ (x << 16)) & 0xFF0000FF; x = (x ^ (x << 8)) & 0x0300F00F; x = (x ^ (x << 4)) & 0x030C30C3; x = (x ^ (x << 2)) & 0x09249249
            return x
        }
        func sort(_ lo: Int, _ hi: Int) {
            var mn = [Float](repeating: .infinity, count: 3), mx = [Float](repeating: -.infinity, count: 3)
            for i in lo..<hi { let g = order[i]; for a in 0..<3 { mn[a] = min(mn[a], m[3 * g + a]); mx[a] = max(mx[a], m[3 * g + a]) } }
            let len = (0..<3).map { mx[$0] - mn[$0] }
            guard len.allSatisfy({ $0.isFinite }), len.contains(where: { $0 > 0 }) else { return }
            let mul = len.map { $0 > 0 ? 1024 / $0 : 0 }
            var keys = (lo..<hi).map { i -> UInt64 in
                let g = order[i]
                let c = (0..<3).map { a in UInt32(min(1023, max(0, (m[3 * g + a] - mn[a]) * mul[a]))) }
                return (spread(c[2]) << 2 | spread(c[1]) << 1 | spread(c[0])) << 32 | UInt64(i - lo)   // stable: ties keep their order
            }
            keys.sort()
            let slice = Array(order[lo..<hi])
            for (k, key) in keys.enumerated() { order[lo + k] = slice[Int(key & 0xFFFFFFFF)] }
            var start = 0
            while start < keys.count {
                var end = start + 1
                while end < keys.count && keys[end] >> 32 == keys[start] >> 32 { end += 1 }
                if end - start > 256 { sort(lo + start, lo + end) }
                start = end
            }
        }
        sort(0, n)
        return order
    }

    /// 256-entry codebook of `values` (ascending): optimal partition of a 1024-bin histogram into at most 256 groups by dynamic
    /// programming, bins weighted by count^alpha · exp(gamma · (center - max)) (gamma > 0: finer steps for large values).
    static func quantize1d(_ values: [Float], alpha: Double, gamma: Double) -> [Float] {
        var s = values.filter { $0.isFinite }
        guard !s.isEmpty else { return [Float](repeating: 0, count: 256) }
        vDSP.sort(&s, sortOrder: .ascending)
        let N = s.count, vMin = Double(s[0]), vMax = Double(s[N - 1]), range = vMax - vMin
        guard range >= 1e-20 else { return [Float](repeating: s[0], count: 256) }
        let H = min(1024, N), iqr = Double(s[min(N - 1, 3 * N / 4)] - s[N / 4]), beta = min(max(1 - iqr / range, 0.5), 0.999)
        var counts = [Double](repeating: 0, count: H), sums = counts
        for i in 0..<N {
            let v = Double(s[i]), b = min(H - 1, Int(Double(H) * (beta * Double(i) / Double(N) + (1 - beta) * (v - vMin) / range)))
            counts[b] += 1; sums[b] += v
        }
        var centers = [Double](repeating: 0, count: H), weights = centers
        for b in 0..<H {
            centers[b] = counts[b] > 0 ? sums[b] / counts[b] : vMin + (Double(b) + 0.5) / Double(H) * range
            weights[b] = counts[b] > 0 ? pow(counts[b], alpha) * exp(gamma * (centers[b] - vMax)) : 0
        }
        var pw = [Double](repeating: 0, count: H + 1), pwc = pw, pwc2 = pw
        for b in 0..<H { pw[b + 1] = pw[b] + weights[b]; pwc[b + 1] = pwc[b] + weights[b] * centers[b]; pwc2[b + 1] = pwc2[b] + weights[b] * centers[b] * centers[b] }
        func cost(_ a: Int, _ b: Int) -> Double { let w = pw[b + 1] - pw[a]; guard w > 0 else { return 0 }; let c = pwc[b + 1] - pwc[a]; return pwc2[b + 1] - pwc2[a] - c * c / w }
        func mean(_ a: Int, _ b: Int) -> Double { let w = pw[b + 1] - pw[a]; return w > 0 ? (pwc[b + 1] - pwc[a]) / w : (centers[a] + centers[b]) / 2 }
        let K = min(256, counts.filter { $0 > 0 }.count)
        var prev = (0..<H).map { cost(0, $0) }, cur = prev
        var arg = [Int32](repeating: 0, count: K * H)
        for k in 1..<max(K, 1) {                                               // k + 1 groups ending at bin j
            prev.withUnsafeBufferPointer { pv in cur.withUnsafeMutableBufferPointer { cv in arg.withUnsafeMutableBufferPointer { ag in
                DispatchQueue.concurrentPerform(iterations: 16) { part in
                    let lo = k + (H - k) * part / 16, hi = k + (H - k) * (part + 1) / 16
                    for j in lo..<hi {
                        var best = Double.infinity, bestS = k - 1
                        for s in (k - 1)..<j { let c = pv[s] + cost(s + 1, j); if c < best { best = c; bestS = s } }
                        cv[j] = best; ag[k * H + j] = Int32(bestS)
                    }
                }
            } } }
            swap(&prev, &cur)
        }
        var book = [Float](), j = H - 1
        for k in stride(from: K - 1, through: 1, by: -1) { let s = Int(arg[k * H + j]); book.append(Float(mean(s + 1, j))); j = s }
        book.append(Float(mean(0, j)))
        book.sort()
        while book.count < 256 { book.append(book.last!) }
        return book
    }

    /// Index of the codebook entry nearest to v (codebook ascending).
    @inline(__always) static func label(_ v: Float, _ book: [Float]) -> UInt8 {
        var lo = 0, hi = 255
        while lo < hi { let mid = (lo + hi) >> 1; if v < (book[mid] + book[mid + 1]) * 0.5 { hi = mid } else { lo = mid + 1 } }
        return UInt8(lo)
    }

    /// SH palette: centroids (K, D) in the model's layout (coefficient, channel), the label of every gaussian, and the colour error.
    /// Weight of a gaussian: opacity × exp(0.25 · (log area - median log area)) (log area = sum of its two largest log scales).
    static func palette(_ rest: [Float], n: Int, D: Int, opacity: [Float], logScales s3: [Float]) throws -> ([Float], [Int], Double) {
        let gpu = GPU.shared
        try gpu.load("#define SOG_D \(D)\n" + Paths.kernel("sog"), library: "sog")
        let logArea = (0..<n).map { g -> Float in
            let a = s3[3 * g], b = s3[3 * g + 1], c = s3[3 * g + 2]
            return max(a, b) + max(min(a, b), c)
        }
        var sortedArea = logArea; vDSP.sort(&sortedArea, sortOrder: .ascending)
        let median = sortedArea[n / 2]
        var weight = (0..<n).map { g -> Float in
            let v = min(max(1 / (1 + exp(-opacity[g])), 0), 1) * exp(0.25 * (logArea[g] - median))
            return v.isFinite ? v : 0
        }
        let meanW = weight.reduce(0, +) / Float(n)
        weight = meanW > 0 ? weight.map { $0 / meanW } : [Float](repeating: 1, count: n)
        let maxK = min(PALETTE_MAX, n)
        if n <= START_K { return (rest, Array(0..<n), 0) }                     // every gaussian its own entry
        var rng = SplitMix(0x50C)
        // sample of the vectors (half precision on the GPU)
        let sampleIx = n <= SAMPLE ? Array(0..<n) : rng.permutation(Array(0..<n)).prefix(SAMPLE).sorted()
        let S = sampleIx.count
        func half(_ rows: [Int]) -> MTLBuffer {
            var h = [Float16](repeating: 0, count: rows.count * D)
            for (r, g) in rows.enumerated() { for d in 0..<D { h[r * D + d] = Float16(rest[g * D + d]) } }
            return gpu.buf(h)
        }
        let samplePts = half(sampleIx)
        let sampleW = sampleIx.map { weight[$0] }, sampleWSum = sampleW.reduce(0, +)
        func assign(_ pts: MTLBuffer, _ count: Int, _ centroids: [Float]) -> ([Int], [Float]) {
            let K = centroids.count / D, cen = gpu.buf(centroids.map { Float16($0) })
            let labels = gpu.zeros(4 * count), dist = gpu.zeros(4 * count)
            gpu.run("sog_nearest", count, [pts, cen, labels, dist, Int32(count), Int32(K)])
            let l = labels.contents().bindMemory(to: UInt32.self, capacity: count), d = dist.contents().bindMemory(to: Float.self, capacity: count)
            return ((0..<count).map { Int(l[$0]) }, Array(UnsafeBufferPointer(start: d, count: count)))
        }
        // weighted means of the assigned vectors; an empty entry takes a random vector of the set
        func update(_ rows: [Int], _ w: [Float], _ labels: [Int], _ K: Int) -> [Float] {
            var sum = [Double](repeating: 0, count: K * D), wsum = [Double](repeating: 0, count: K)
            for (r, g) in rows.enumerated() {
                let k = labels[r], wr = Double(w[r]); wsum[k] += wr
                for d in 0..<D { sum[k * D + d] += wr * Double(rest[g * D + d]) }
            }
            var out = [Float](repeating: 0, count: K * D)
            for k in 0..<K {
                if wsum[k] > 0 { for d in 0..<D { out[k * D + d] = Float(sum[k * D + d] / wsum[k]) } }
                else { let g = rows[Int(rng.next() % UInt64(rows.count))]; for d in 0..<D { out[k * D + d] = rest[g * D + d] } }
            }
            return out
        }
        func error(_ dist: [Float], _ w: [Float], _ wsum: Float) -> Double {
            var e = 0.0; for r in 0..<dist.count { e += Double(w[r] * dist[r]) }
            return 255 * (e / Double(wsum) / 3 / (4 * Double.pi)).squareRoot()
        }
        var K = min(START_K, maxK)
        var centroids = rng.distinct(S, K).flatMap { r in (0..<D).map { rest[sampleIx[r] * D + $0] } }
        var (labels, dist) = assign(samplePts, S, centroids)
        for _ in 0..<LLOYD { centroids = update(sampleIx, sampleW, labels, K); (labels, dist) = assign(samplePts, S, centroids) }
        var err = error(dist, sampleW, sampleWSum)
        while err > SH_COLOR_ERROR && K < maxK && K < S / 2 {
            // grow: the entries with the largest weighted error each get a new entry at their worst vector
            let newK = min(maxK, S / 2, Int(Double(K) * min(2, max(1.1, pow(err / SH_COLOR_ERROR, 1 / 0.3)))) / 64 * 64)
            guard newK > K else { break }
            var sse = [Double](repeating: 0, count: K), worst = [Int](repeating: -1, count: K), worstE = [Float](repeating: -1, count: K)
            for r in 0..<S { let k = labels[r], e = sampleW[r] * dist[r]; sse[k] += Double(e); if e > worstE[k] { worstE[k] = e; worst[k] = r } }
            for k in (0..<K).sorted(by: { sse[$0] > sse[$1] }).prefix(newK - K) where worst[k] >= 0 {
                centroids += (0..<D).map { rest[sampleIx[worst[k]] * D + $0] }
            }
            K = centroids.count / D
            (labels, dist) = assign(samplePts, S, centroids)
            for _ in 0..<LLOYD_GROW { centroids = update(sampleIx, sampleW, labels, K); (labels, dist) = assign(samplePts, S, centroids) }
            err = error(dist, sampleW, sampleWSum)
        }
        // all vectors: one round of means, then the final labels
        let all = Array(0..<n), allPts = n == S ? samplePts : half(all)
        (labels, _) = n == S ? (labels, dist) : assign(allPts, n, centroids)
        centroids = update(all, weight, labels, K)
        (labels, dist) = assign(allPts, n, centroids)
        return (centroids, labels, error(dist, weight, Float(n)))
    }

    // MARK: reading

    /// The model in a .sog file (version 2 or 3).
    static func read(_ path: String) throws -> Gaussians {
        let zip = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped), entries = try Zip.entries(zip)
        guard let metaEntry = entries["meta.json"], let json = try JSONSerialization.jsonObject(with: Zip.read(zip, metaEntry, name: "meta.json")) as? [String: Any]
        else { throw Fail("SOG: no meta.json in \(path)") }
        guard let version = json["version"] as? Int, version == 2 || version == 3 else { throw Fail("SOG: unsupported version in \(path)") }
        guard let n = json["count"] as? Int, n > 0, n <= MAX_GAUSSIANS else { throw Fail("SOG: no count, or too many gaussians, in \(path)") }
        func obj(_ k: String) throws -> [String: Any] { guard let o = json[k] as? [String: Any] else { throw Fail("SOG: no \(k) in \(path)") }; return o }
        func files(_ o: [String: Any]) throws -> [String] { guard let f = o["files"] as? [String], !f.isEmpty else { throw Fail("SOG: no files in \(path)") }; return f }
        func book(_ o: [String: Any]) throws -> [Float] {
            guard let raw = o["codebook"] as? [Any], raw.count == 256 else { throw Fail("SOG: bad codebook in \(path)") }
            var b = raw.map { ($0 as? NSNumber).map { Float(truncating: $0) } ?? .nan }
            if b[0].isNaN { b[0] = b[1] + (b[1] - b[255]) / 255 }            // older writers: -Infinity written as null
            return b
        }
        let means = try obj("means"), scalesO = try obj("scales"), quatsO = try obj("quats"), sh0O = try obj("sh0"), shN = json["shN"] as? [String: Any]
        guard let mins = means["mins"] as? [Double], let maxs = means["maxs"] as? [Double], mins.count == 3, maxs.count == 3 else { throw Fail("SOG: bad means in \(path)") }
        let scaleBook = try book(scalesO), colorBook = try book(sh0O)
        var names = try files(means).prefix(2) + files(scalesO).prefix(1) + files(quatsO).prefix(1) + files(sh0O).prefix(1)
        if let shN { names += try files(shN).prefix(2) }
        guard names.count >= 5 else { throw Fail("SOG: missing textures in \(path)") }
        var images = [(rgba: [UInt8], width: Int, height: Int)?](repeating: nil, count: names.count), failure: Error? = nil
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: names.count) { k in
            do {
                guard let e = entries[names[k]] else { throw Fail("SOG: no \(names[k]) in \(path)") }
                let image = try WebP.decode(Zip.read(zip, e, name: names[k]))
                lock.lock(); images[k] = image; lock.unlock()
            } catch { lock.lock(); failure = error; lock.unlock() }
        }
        if let failure { throw failure }
        let tex = images.map { $0! }
        for k in 0..<5 where tex[k].width * tex[k].height < n { throw Fail("SOG: \(names[k]) too small in \(path)") }
        // SH palette
        var restK = 0, shBook = [Float](), shCount = 0
        if let shN, tex.count == 7 {
            // bands: from meta.json, which must match the palette's width (64 entries × coefficients per row): every texel read is in the image
            let fromWidth = [192: 1, 512: 2, 960: 3, 1536: 4][tex[5].width] ?? 0, bands = (shN["bands"] as? Int) ?? fromWidth
            guard bands == fromWidth, bands > 0 else { throw Fail("SOG: SH palette width \(tex[5].width) does not match \(bands) bands in \(path)") }
            restK = [1: 3, 2: 8, 3: 15][min(bands, 3)] ?? 0                       // band 4: not rendered, dropped
            shBook = try book(shN); shCount = (shN["count"] as? Int) ?? 64 * tex[5].height
            guard tex[6].width * tex[6].height >= n else { throw Fail("SOG: shN labels too small in \(path)") }
        }
        let fileCoeffs = tex.count == 7 ? tex[5].width / 64 : 0, D = 3 * restK
        var m = [Float](repeating: 0, count: 3 * n), s3 = m, c = m, q = [Float](repeating: 0, count: 4 * n), op = [Float](repeating: 0, count: n)
        var r = [Float](repeating: 0, count: n * D)
        let ranges = (0..<3).map { maxs[$0] - mins[$0] == 0 ? 1 : maxs[$0] - mins[$0] }
        m.withUnsafeMutableBufferPointer { mp in s3.withUnsafeMutableBufferPointer { sp in c.withUnsafeMutableBufferPointer { cp in
        q.withUnsafeMutableBufferPointer { qp in op.withUnsafeMutableBufferPointer { opp in r.withUnsafeMutableBufferPointer { rp in
            DispatchQueue.concurrentPerform(iterations: 16) { part in
                let lo = part * n / 16, hi = (part + 1) * n / 16
                for i in lo..<hi {
                    let o = 4 * i
                    for a in 0..<3 {
                        let u = Double(Int(tex[0].rgba[o + a]) | Int(tex[1].rgba[o + a]) << 8), t = mins[a] + ranges[a] * u / 65535
                        mp[3 * i + a] = Float(t < 0 ? -(exp(-t) - 1) : exp(t) - 1)
                        sp[3 * i + a] = scaleBook[Int(tex[2].rgba[o + a])]; cp[3 * i + a] = colorBook[Int(tex[4].rgba[o + a])]
                    }
                    let qb = tex[3].rgba
                    if version == 3 {
                        let px = (Double(qb[o]) - 128) / 127, py = (Double(qb[o + 1]) - 128) / 127, pz = (Double(qb[o + 2]) - 128) / 127
                        let len = (px * px + py * py + pz * pz).squareRoot(), th = Double.pi / 2 * len, k = len > 1e-12 ? sin(th) / len : Double.pi / 2
                        qp[4 * i] = Float(cos(th)); qp[4 * i + 1] = Float(px * k); qp[4 * i + 2] = Float(py * k); qp[4 * i + 3] = Float(pz * k)
                    } else {                                                     // version 2: the three smaller components and the largest's index
                        let tag = Int(qb[o + 3])
                        if tag < 252 { qp[4 * i] = 1; qp[4 * i + 1] = 0; qp[4 * i + 2] = 0; qp[4 * i + 3] = 0 }
                        else {
                            let big = tag - 252, others = [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]][big]
                            var sq = 0.0
                            for k in 0..<3 { let v = (Double(qb[o + k]) / 255 * 2 - 1) / 2.0.squareRoot(); qp[4 * i + others[k]] = Float(v); sq += v * v }
                            qp[4 * i + big] = Float(max(0, 1 - sq).squareRoot())
                        }
                    }
                    let ab = Double(tex[4].rgba[o + 3]), a = version == 3 ? (ab / 204) * (ab / 204) : ab / 255
                    let ac = min(max(a, 1e-6), 1 - 1e-6); opp[i] = Float(log(ac / (1 - ac)))
                    if D > 0 {
                        let lb = tex[6].rgba, l = Int(lb[o]) | Int(lb[o + 1]) << 8 | (version == 3 ? Int(lb[o + 2]) << 16 : 0)
                        guard l < shCount else { continue }
                        let cw = tex[5].width, row = l / 64, x0 = (l % 64) * fileCoeffs, cb = tex[5].rgba
                        guard row < tex[5].height else { continue }
                        for j in 0..<restK {
                            let t = (row * cw + x0 + j) * 4
                            for ch in 0..<3 { rp[(i * restK + j) * 3 + ch] = shBook[Int(cb[t + ch])] }
                        }
                    }
                }
            }
        } } } } } }
        return Gaussians(n: n, restK: restK, means: m, ls3: s3, quats: q, opac: op, dc: c, rest: r)
    }

    /// The memory's metadata in a .sog file: meta.json extras "memorooms", otherwise "memorooms.<key> <value>" lines in comments.
    /// Reads only the archive's directory and meta.json.
    static func meta(_ path: String) -> [String: String] {
        guard let zip = try? Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped),
              let data = try? Zip.file(zip, "meta.json"), let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return [:] }
        if let extras = json["extras"] as? [String: Any], let ours = extras["memorooms"] as? [String: String] { return ours }
        var out = [String: String]()
        for line in (json["comments"] as? [String]) ?? [] where line.hasPrefix("memorooms.") {
            let kv = line.dropFirst("memorooms.".count).split(separator: " ", maxSplits: 1)
            if kv.count == 2 { out[String(kv[0])] = String(kv[1]) }
        }
        return out
    }

    /// Metadata keys a shared copy keeps (shareCopy): what the web viewer uses - start pose, field of view, eye height - and the sample
    /// credit (license attribution); title is set from the memory's name.
    static let SHARED_KEYS = ["start", "fov", "eye", "credit"]

    /// A copy of a .sog file to share as a public link (Sharing.swift): the textures as they are, meta.json with only SHARED_KEYS of the
    /// memory's metadata and `title` - none of its ids, dates or recording names - written like `write` (the sharing service takes only
    /// that layout). Splats in an older SOG version (other programs) can't be shared.
    static func shareCopy(_ path: String, title: String, to out: URL) throws {
        let zip = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped), entries = try Zip.entries(zip)
        guard var json = try JSONSerialization.jsonObject(with: Zip.file(zip, "meta.json")) as? [String: Any] else { throw Fail("SOG: bad meta.json in \(path)") }
        guard json["version"] as? Int == VERSION else { throw Fail("This splat was made by another program and can't be shared.") }
        let ours = meta(path)
        var shared = ["title": title]
        for key in SHARED_KEYS { if let value = ours[key] { shared[key] = value } }
        json["extras"] = ["memorooms": shared]; json["asset"] = ["generator": "Memorooms"]; json.removeValue(forKey: "comments")
        let order = entries.sorted { $0.value.offset < $1.value.offset }.map(\.key).filter { $0 != "meta.json" }
        let files = try order.map { ($0, try Zip.read(zip, entries[$0]!, name: $0)) } + [("meta.json", try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]))]
        try Zip.write(files).write(to: out)
    }

    /// Changes metadata keys of a .sog file (meta.json rewritten, textures copied as they are); the file is replaced via a copy next to it.
    static func setMeta(_ path: String, _ values: [String: String]) throws {
        let zip = try Data(contentsOf: URL(fileURLWithPath: path), options: .alwaysMapped), entries = try Zip.entries(zip)
        guard var json = try JSONSerialization.jsonObject(with: Zip.file(zip, "meta.json")) as? [String: Any] else { throw Fail("SOG: bad meta.json in \(path)") }
        var ours = meta(path)
        for (k, v) in values { ours[k] = v }
        var extras = (json["extras"] as? [String: Any]) ?? [:]
        extras["memorooms"] = ours; json["extras"] = extras
        let order = entries.sorted { $0.value.offset < $1.value.offset }.map(\.key).filter { $0 != "meta.json" }
        let files = try order.map { ($0, try Zip.read(zip, entries[$0]!, name: $0)) } + [("meta.json", try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]))]
        let tmp = path + ".part"
        try Zip.write(files).write(to: URL(fileURLWithPath: tmp))
        _ = try FileManager.default.replaceItemAt(URL(fileURLWithPath: path), withItemAt: URL(fileURLWithPath: tmp))
    }
}
