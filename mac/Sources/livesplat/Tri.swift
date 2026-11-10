// Retriangulation (the “iterative retriangulation and refinement” stage of COLMAP's global_mapper) - a faithful port of
// GlobalMapper::IterativeRetriangulateAndRefine: all points removed, IncrementalTriangulator::TriangulateImage for every
// image (match graph from the database's two_view_geometries, LO-RANSAC over observation pairs - combination sampling, deterministic),
// IncrementalMapper::IterativeGlobalRefinement (track completion and merging, retriangulation of weak pairs, up to 5 BA rounds with a fixed
// lens and a 4 px / 1.5° filter), finally two BAs with the lens, filters and normalization. BA on the GPU (BA.swift).
import Foundation
import SQLite3

enum Tri {
    struct Opts {                                                             // GlobalMapperOptions::retriangulation
        var createMaxAngle = 2.0, continueMaxAngle = 2.0, mergeMaxReproj = 15.0, completeMaxReproj = 15.0, completeMaxTransitivity = 5
        var reMaxAngle = 5.0, reMinRatio = 0.2, reMaxTrials = 1, minAngle = 1.0, ignoreTwoViewTracks = true
    }

    /// Match graph (like CorrespondenceGraph): for each image and feature a list of (image, feature); pairs added in pair_id order.
    final class Graph {
        var featureStart = [UInt32: [Int]](), correspondences = [UInt32: [(UInt32, UInt32)]](), pairs = [(Int64, UInt32, UInt32, Int)]()   // pair_id, a, b, match count
        /// From pair match lists (pair_id, a, b, [(feature a, feature b)]): like CorrespondenceGraph::AddTwoViewGeometry - pairs with fewer than
        /// minMatches matches skipped (UseInlierMatchesCheck), duplicates and out-of-image indices rejected.
        init(model m: BA.Model, matches: [(Int64, UInt32, UInt32, [(UInt32, UInt32)])], minMatches: Int = 15) {
            var lists = [UInt32: [[(UInt32, UInt32)]]]()
            for (id, im) in m.images { lists[id] = [[(UInt32, UInt32)]](repeating: [], count: im.xy.count) }
            for (pid, a, b, ms) in matches {
                if ms.count < minMatches { continue }
                guard lists[a] != nil, lists[b] != nil, a != b else { continue }
                var cnt = 0
                for (i1, i2) in ms {
                    guard Int(i1) < lists[a]!.count, Int(i2) < lists[b]!.count else { continue }
                    if lists[a]![Int(i1)].contains(where: { $0.0 == b && $0.1 == i2 }) { continue }   // duplicate
                    lists[a]![Int(i1)].append((b, i2)); lists[b]![Int(i2)].append((a, i1)); cnt += 1
                }
                pairs.append((pid, a, b, cnt))
            }
            for (id, l) in lists {
                var bg = [Int](repeating: 0, count: l.count + 1), c = [(UInt32, UInt32)]()
                for (k, x) in l.enumerated() { bg[k] = c.count; c += x }
                bg[l.count] = c.count; featureStart[id] = bg; correspondences[id] = c
            }
        }
        /// From the two_view_geometries table of a COLMAP database (config 0 and 1 = undefined/degenerate are skipped).
        convenience init(db path: String, model m: BA.Model) throws {
            let d = try Match.DB("file:\(path)?immutable=1")
            var rows = [(Int64, UInt32, UInt32, [(UInt32, UInt32)])]()
            try d.rows("SELECT pair_id, rows, config, data FROM two_view_geometries ORDER BY pair_id") { s in
                let pid = sqlite3_column_int64(s, 0), n = Int(sqlite3_column_int64(s, 1)), config = sqlite3_column_int64(s, 2)
                if config == 0 || config == 1 || n == 0 { return }
                let u = sqlite3_column_blob(s, 3)!.assumingMemoryBound(to: UInt32.self)
                rows.append((pid, UInt32(UInt64(pid) / Match.DB.MAXIMG), UInt32(UInt64(pid) % Match.DB.MAXIMG), (0..<n).map { (u[2 * $0], u[2 * $0 + 1]) }))
            }
            self.init(model: m, matches: rows)
        }
        @inline(__always) func find(_ img: UInt32, _ idx: UInt32) -> ArraySlice<(UInt32, UInt32)> {
            let b = featureStart[img]!; return correspondences[img]![b[Int(idx)]..<b[Int(idx) + 1]]
        }
        func isTwoView(_ img: UInt32, _ idx: UInt32) -> Bool {
            let r = find(img, idx); if r.count != 1 { return false }
            return find(r.first!.0, r.first!.1).count == 1
        }
    }

    /// State: model (poses, lens) + points in arrays (index = point id), rays of undistorted observations.
    final class State {
        var m: BA.Model
        let g: Graph
        var R = [UInt32: [Double]](), C = [UInt32: [Double]](), ray = [UInt32: [(Double, Double, Double)?]]()
        var X = [[Double]](), track = [[(UInt32, UInt32)]](), alive = [Bool]()
        var pid = [UInt32: [Int]]()                                           // feature -> point (-1)
        var reTrials = [Int64: Int]()

        init(_ m: BA.Model, _ g: Graph) {
            self.m = m; self.g = g
            for (id, im) in m.images { R[id] = BA.rot(im.q); pid[id] = [Int](repeating: -1, count: im.xy.count) }
            let ids = Array(m.images.keys)
            var rays = [[(Double, Double, Double)?]](repeating: [], count: ids.count)
            DispatchQueue.concurrentPerform(iterations: ids.count) { k in
                rays[k] = m.images[ids[k]]!.xy.map { Tri.unitRay(m.K, $0) }
            }
            for (k, id) in ids.enumerated() { ray[id] = rays[k] }
            updateCenters()
        }
        func updateCenters() {
            for (id, im) in m.images { let Rm = R[id]!; C[id] = (0..<3).map { k in -(Rm[k] * im.t[0] + Rm[3 + k] * im.t[1] + Rm[6 + k] * im.t[2]) } }
        }
        func reloadPoses() { for (id, im) in m.images { R[id] = BA.rot(im.q) }; updateCenters() }

        @inline(__always) func cam(_ img: UInt32, _ X: [Double]) -> (Double, Double, Double) {
            let Rm = R[img]!, t = m.images[img]!.t
            return (Rm[0] * X[0] + Rm[1] * X[1] + Rm[2] * X[2] + t[0], Rm[3] * X[0] + Rm[4] * X[1] + Rm[5] * X[2] + t[1], Rm[6] * X[0] + Rm[7] * X[1] + Rm[8] * X[2] + t[2])
        }
        /// Angle (rad) between the observation ray and the direction to the point (CalculateAngularReprojectionError; π without undistortion).
        func angularError(_ img: UInt32, _ idx: UInt32, _ X: [Double]) -> Double {
            guard let r = ray[img]![Int(idx)] else { return .pi }
            let c = cam(img, X), n = (c.0 * c.0 + c.1 * c.1 + c.2 * c.2).squareRoot()
            return acos(min(1, max(-1, (r.0 * c.0 + r.1 * c.1 + r.2 * c.2) / n)))
        }
        /// Squared reprojection error in pixels (CalculateSquaredReprojectionError; max behind the camera).
        func squaredPixelError(_ img: UInt32, _ idx: UInt32, _ X: [Double]) -> Double {
            let c = cam(img, X); if c.2 < Double.ulpOfOne { return .greatestFiniteMagnitude }
            let K = m.K, x = c.0 / c.2, y = c.1 / c.2, r2 = x * x + y * y, rad = 1 + K[4] * r2 + K[5] * r2 * r2
            let u = K[0] * (x * rad + 2 * K[6] * x * y + K[7] * (r2 + 2 * x * x)) + K[2], v = K[1] * (y * rad + K[6] * (r2 + 2 * y * y) + 2 * K[7] * x * y) + K[3]
            let xy = m.images[img]!.xy[Int(idx)]
            return (u - xy.0) * (u - xy.0) + (v - xy.1) * (v - xy.1)
        }
        func addPoint(_ x: [Double], _ tr: [(UInt32, UInt32)]) -> Int {
            let k = X.count; X.append(x); track.append(tr); alive.append(true)
            for (img, idx) in tr { pid[img]![Int(idx)] = k }
            return k
        }
        func addObs(_ p: Int, _ img: UInt32, _ idx: UInt32) { track[p].append((img, idx)); pid[img]![Int(idx)] = p }
        func deletePoint(_ p: Int) { for (img, idx) in track[p] { pid[img]![Int(idx)] = -1 }; track[p] = []; alive[p] = false }
        /// DeleteObservation: the point is removed when its track has <= 2 observations.
        func deleteObs(_ img: UInt32, _ idx: UInt32) {
            let p = pid[img]![Int(idx)]; if p < 0 { return }
            if track[p].count <= 2 { deletePoint(p); return }
            track[p].removeAll { $0.0 == img && $0.1 == idx }; pid[img]![Int(idx)] = -1
        }
        func merge(_ a: Int, _ b: Int, _ x: [Double]) -> Int {
            let tr = track[a] + track[b]; deletePoint(a); deletePoint(b); return addPoint(x, tr)
        }
        var numObs: Int { track.reduce(0) { $0 + $1.count } }
        var numPoints: Int { alive.reduce(0) { $0 + ($1 ? 1 : 0) } }
    }

    // MARK: triangulation (estimators/triangulation.cc, geometry/triangulation.cc)

    /// Unit ray (camera frame) of an undistorted pixel; nil when undistortion does not converge.
    @inline(__always) static func unitRay(_ K: [Double], _ p: (Double, Double)) -> (Double, Double, Double)? {
        guard let u = BA.undistort(K, p) else { return nil }
        let n = (u.0 * u.0 + u.1 * u.1 + 1).squareRoot(); return (u.0 / n, u.1 / n, 1 / n)
    }

    /// Smallest eigenvector of a symmetric 4×4 matrix (Jacobi).
    static func minEig4(_ A0: [Double]) -> [Double]? {
        var A = A0, V = [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
        for _ in 0..<50 {
            var offDiagSq = 0.0; for p in 0..<4 { for q in (p + 1)..<4 { offDiagSq += A[4 * p + q] * A[4 * p + q] } }
            var diagSq = 0.0; for k in 0..<4 { diagSq += A[5 * k] * A[5 * k] }      // A[5 k] = A[k][k]
            if offDiagSq < 1e-30 * max(1e-300, diagSq) { break }
            // Jacobi rotation (c, s) in the (p, q) plane that zeroes A[p][q]
            for p in 0..<4 { for q in (p + 1)..<4 where A[4 * p + q] != 0 {
                let theta = (A[4 * q + q] - A[4 * p + p]) / (2 * A[4 * p + q])
                let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot()), c = 1 / (t * t + 1).squareRoot(), s = t * c
                for k in 0..<4 { let akp = A[4 * k + p], akq = A[4 * k + q]; A[4 * k + p] = c * akp - s * akq; A[4 * k + q] = s * akp + c * akq }
                for k in 0..<4 { let apk = A[4 * p + k], aqk = A[4 * q + k]; A[4 * p + k] = c * apk - s * aqk; A[4 * q + k] = s * apk + c * aqk }
                for k in 0..<4 { let vkp = V[4 * k + p], vkq = V[4 * k + q]; V[4 * k + p] = c * vkp - s * vkq; V[4 * k + q] = s * vkp + c * vkq }
            } }
        }
        let i = (0..<4).min { A[5 * $0] < A[5 * $1] }!
        let v = (0..<4).map { V[4 * $0 + i] }
        return v[3] == 0 ? nil : [v[0] / v[3], v[1] / v[3], v[2] / v[3]]
    }

    struct Obs { let img: UInt32; let idx: UInt32 }

    /// Triangulation estimator (TriangulationEstimator::Estimate): 2 observations - DLT from the rays' x/z, more - DLT from the rays;
    /// positive depth in all of them, triangulation angle >= minTri for some pair.
    static func estimate(_ s: State, _ o: [Obs], _ minTri: Double) -> [Double]? {
        var xyz: [Double]?
        func P(_ img: UInt32) -> [Double] {                                   // projection matrix [R | t] (3×4, row-major)
            let Rm = s.R[img]!, t = s.m.images[img]!.t
            return [Rm[0], Rm[1], Rm[2], t[0], Rm[3], Rm[4], Rm[5], t[1], Rm[6], Rm[7], Rm[8], t[2]]
        }
        if o.count == 2 {
            let r1 = s.ray[o[0].img]![Int(o[0].idx)] ?? (0, 0, 1), r2 = s.ray[o[1].img]![Int(o[1].idx)] ?? (0, 0, 1)   // value_or(UnitZ)
            let P1 = P(o[0].img), P2 = P(o[1].img), p1 = (r1.0 / r1.2, r1.1 / r1.2), p2 = (r2.0 / r2.2, r2.1 / r2.2)
            var A = [Double](repeating: 0, count: 16)                         // rows of A, then AᵀA (smallest singular vector = eigenvector of AᵀA)
            let rows = [(0..<4).map { p1.0 * P1[8 + $0] - P1[$0] }, (0..<4).map { p1.1 * P1[8 + $0] - P1[4 + $0] },
                        (0..<4).map { p2.0 * P2[8 + $0] - P2[$0] }, (0..<4).map { p2.1 * P2[8 + $0] - P2[4 + $0] }]
            for r in rows { for a in 0..<4 { for b in 0..<4 { A[4 * a + b] += r[a] * r[b] } } }
            xyz = minEig4(A)
        } else {
            var A = [Double](repeating: 0, count: 16)
            for ob in o {
                let r = s.ray[ob.img]![Int(ob.idx)] ?? (0, 0, 1), Pm = P(ob.img), b = [r.0, r.1, r.2]
                var T = [Double](repeating: 0, count: 12)                     // P - b bᵀ P
                for k in 0..<4 {
                    let bP = b[0] * Pm[k] + b[1] * Pm[4 + k] + b[2] * Pm[8 + k]      // (bᵀ P)[k]
                    for a in 0..<3 { T[4 * a + k] = Pm[4 * a + k] - b[a] * bP }
                }
                for x in 0..<4 { for y in 0..<4 { A[4 * x + y] += T[x] * T[y] + T[4 + x] * T[4 + y] + T[8 + x] * T[8 + y] } }
            }
            xyz = minEig4(A)
        }
        guard let X = xyz else { return nil }
        for ob in o { if s.cam(ob.img, X).2 < Double.ulpOfOne { return nil } }
        for i in 0..<o.count { for j in 0..<i where triAngle(s.C[o[i].img]!, s.C[o[j].img]!, X) >= minTri { return X } }
        return nil
    }

    static func triAngle(_ c1: [Double], _ c2: [Double], _ X: [Double]) -> Double {
        let a = (0..<3).map { X[$0] - c1[$0] }, b = (0..<3).map { X[$0] - c2[$0] }
        let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).squareRoot(), nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).squareRoot()
        let ang = acos(min(1, max(-1, (a[0] * b[0] + a[1] * b[1] + a[2] * b[2]) / (na * nb))))
        return min(ang, .pi - ang)
    }

    static func numTrials(_ numInliers: Int, _ n: Int, _ conf: Double, _ mult: Double) -> Int {
        let pFail = 1 - conf
        let pBothInliers = Double(numInliers) / Double(n) * Double(numInliers - 1) / Double(n - 1), pSomeOutlier = 1 - pBothInliers
        if pSomeOutlier <= 0 { return 1 }
        if pSomeOutlier == 1 { return Int.max }
        return Int(ceil(log(pFail) / log(pSomeOutlier) * mult))
    }

    /// LO-RANSAC like EstimateTriangulation (samples: consecutive pairs (0,1), (0,2), … - CombinationSampler; confidence 0.9999, min. inlier
    /// ratio 0.02 -> up to 10000 trials; for <= 15 observations all pairs); residual angular² or pixel². Returns the point and the mask.
    static func ransac(_ s: State, _ o: [Obs], angular: Bool, maxErr: Double, minTri: Double) -> ([Double], [Bool])? {
        let n = o.count; if n < 2 { return nil }
        let maxRes = maxErr * maxErr, nPairs = n * (n - 1) / 2
        let minTrials = n <= 15 ? nPairs : 0, maxTrials = min(10000, nPairs)
        /// Squared residual of every observation: angular (rad²) or pixel (px²).
        func res(_ X: [Double]) -> [Double] {
            o.map { ob in
                if angular { let e = s.angularError(ob.img, ob.idx, X); return e * e }
                return s.squaredPixelError(ob.img, ob.idx, X)
            }
        }
        /// (inlier count, sum of inlier residuals): more inliers wins, then the smaller sum.
        func support(_ r: [Double]) -> (count: Int, sum: Double) { var k = 0, sum = 0.0; for v in r where v <= maxRes { k += 1; sum += v }; return (k, sum) }
        func better(_ a: (count: Int, sum: Double), _ b: (count: Int, sum: Double)) -> Bool { a.count > b.count || (a.count == b.count && a.sum < b.sum) }
        var best = (count: 0, sum: Double.greatestFiniteMagnitude), bestX: [Double]? = nil, dynamicTrials = maxTrials, trial = 0
        var sampleA = 0, sampleB = 1                                          // next pair of observations (all pairs in order)
        while trial < maxTrials {
            let trialIndex = trial; trial += 1
            let sample = [o[sampleA], o[sampleB]]
            sampleB += 1; if sampleB == n { sampleA += 1; sampleB = sampleA + 1 }
            if let X = estimate(s, sample, minTri) {
                var r = res(X); let sampleSupport = support(r)
                if better(sampleSupport, best) {
                    // local optimization: re-estimate from all inliers while that improves the support
                    var localBest = sampleSupport, localX = X
                    if sampleSupport.count > 2 {
                        for _ in 0..<10 {
                            let inliers = (0..<n).filter { r[$0] <= maxRes }.map { o[$0] }
                            if inliers.count < 2 { break }
                            guard let Xl = estimate(s, inliers, minTri) else { break }
                            let rl = res(Xl), sl = support(rl)
                            if better(sl, localBest) { localBest = sl; localX = Xl; r = rl } else { break }
                        }
                    }
                    if better(localBest, best) { best = localBest; bestX = localX; dynamicTrials = numTrials(best.count, n, 0.9999, 3) }
                }
                if trialIndex >= dynamicTrials && trialIndex >= minTrials { break }   // like COLMAP: checked only when the sample yields a model
            }
        }
        guard let X = bestX, best.count >= 2 else { return nil }
        return (X, res(X).map { $0 <= maxRes })
    }

    // MARK: IncrementalTriangulator

    /// Find (transitivity 1): correspondences of a feature in images with a pose; count of those already triangulated.
    static func posedCorrespondences(_ s: State, _ img: UInt32, _ idx: UInt32) -> ([Obs], Int) {
        var out = [Obs](), k = 0
        for (ci, cx) in s.g.find(img, idx) where s.m.images[ci] != nil { out.append(Obs(img: ci, idx: cx)); if s.pid[ci]![Int(cx)] >= 0 { k += 1 } }
        return (out, k)
    }

    /// Creates points from the not yet triangulated observations (RANSAC); recurses on the outliers while >= 3 remain.
    static func create(_ s: State, _ o: Opts, _ corrs: [Obs]) -> Int {
        let cc = corrs.filter { s.pid[$0.img]![Int($0.idx)] < 0 }
        if cc.count < 2 { return 0 }
        if o.ignoreTwoViewTracks && cc.count == 2 && s.g.isTwoView(cc[0].img, cc[0].idx) { return 0 }
        guard let (X, mask) = ransac(s, cc, angular: true, maxErr: o.createMaxAngle * .pi / 180, minTri: o.minAngle * .pi / 180) else { return 0 }
        let inlierTrack = (0..<cc.count).filter { mask[$0] }.map { (cc[$0].img, cc[$0].idx) }
        _ = s.addPoint(X, inlierTrack)
        if cc.count - inlierTrack.count >= 3 { return inlierTrack.count + create(s, o, cc) }
        return inlierTrack.count
    }

    /// Adds ref to the existing point (among corrs) with the smallest angular error, if within maxAngleDeg.
    static func continueTrack(_ s: State, _ maxAngleDeg: Double, _ ref: Obs, _ corrs: [Obs]) -> Int {
        if s.pid[ref.img]![Int(ref.idx)] >= 0 { return 0 }
        var bestE = Double.greatestFiniteMagnitude, bestP = -1
        for c in corrs {
            let p = s.pid[c.img]![Int(c.idx)]; if p < 0 { continue }
            let e = s.angularError(ref.img, ref.idx, s.X[p]); if e < bestE { bestE = e; bestP = p }
        }
        if bestP >= 0 && bestE <= maxAngleDeg * .pi / 180 { s.addObs(bestP, ref.img, ref.idx); return 1 }
        return 0
    }

    static func triangulateImage(_ s: State, _ o: Opts, _ img: UInt32) -> Int {
        var n = 0
        for idx in 0..<UInt32(s.m.images[img]!.xy.count) {
            let (corrs, numTriangulated) = posedCorrespondences(s, img, idx)
            if corrs.isEmpty { continue }
            let ref = Obs(img: img, idx: idx)
            if numTriangulated == 0 { n += create(s, o, corrs + [ref]) }
            else { n += continueTrack(s, o.continueMaxAngle, ref, corrs); n += create(s, o, corrs + [ref]) }
        }
        return n
    }

    /// Track completion: adds untriangulated correspondences (up to completeMaxTransitivity hops) that reproject well.
    static func complete(_ s: State, _ o: Opts, _ p: Int) -> Int {
        if !s.alive[p] { return 0 }
        let maxSq = o.completeMaxReproj * o.completeMaxReproj
        var curr = s.track[p], next = [(UInt32, UInt32)](), visited = Set<UInt64>(curr.map { UInt64($0.0) << 32 | UInt64($0.1) }), n = 0
        for depth in 1...o.completeMaxTransitivity {
            while let e = curr.popLast() {
                for (ci, cx) in s.g.find(e.0, e.1) {
                    if !visited.insert(UInt64(ci) << 32 | UInt64(cx)).inserted { continue }
                    if s.m.images[ci] == nil || s.pid[ci]![Int(cx)] >= 0 { continue }
                    if s.squaredPixelError(ci, cx, s.X[p]) > maxSq { continue }
                    s.addObs(p, ci, cx); if depth < o.completeMaxTransitivity { next.append((ci, cx)) }; n += 1
                }
            }
            if next.isEmpty { break }
            swap(&curr, &next); next.removeAll()
        }
        return n
    }

    /// Merges p with a corresponding point when the track-size-weighted mean position reprojects well in both tracks; recurses on the result.
    static func merge(_ s: State, _ o: Opts, _ p: Int, _ trials: inout Set<UInt64>) -> Int {
        if !s.alive[p] { return 0 }
        let maxSq = o.mergeMaxReproj * o.mergeMaxReproj
        for (img, idx) in s.track[p] {
            for (ci, cx) in s.g.find(img, idx) {
                guard s.m.images[ci] != nil else { continue }
                let q = s.pid[ci]![Int(cx)]; if q < 0 || q == p { continue }
                let key = UInt64(min(p, q)) << 32 | UInt64(max(p, q))
                if !trials.insert(key).inserted { continue }
                let wp = Double(s.track[p].count), wq = Double(s.track[q].count)
                let Xm = (0..<3).map { (wp * s.X[p][$0] + wq * s.X[q][$0]) / (wp + wq) }
                if (s.track[p] + s.track[q]).allSatisfy({ s.squaredPixelError($0.0, $0.1, Xm) <= maxSq }) {
                    let num = s.track[p].count + s.track[q].count
                    let merged = s.merge(p, q, Xm)
                    let further = merge(s, o, merged, &trials)
                    return further > 0 ? further : num
                }
            }
        }
        return 0
    }

    static func completeAndMerge(_ s: State, _ o: Opts) -> Int {
        var n = 0
        for p in 0..<s.X.count where s.alive[p] { n += complete(s, o, p) }
        var trials = Set<UInt64>()
        let np = s.X.count
        for p in 0..<np where s.alive[p] { n += merge(s, o, p, &trials) }
        return n
    }

    static func retriangulate(_ s: State, _ o: Opts) -> Int {
        var n = 0
        for (pairId, a, b, total) in s.g.pairs {
            guard s.m.images[a] != nil, s.m.images[b] != nil, total > 0 else { continue }
            // the pair's matches (features of a ascending) and the count triangulated in both
            var matches = [(UInt32, UInt32)]()
            for i in 0..<UInt32(s.m.images[a]!.xy.count) { for (ci, cx) in s.g.find(a, i) where ci == b { matches.append((i, cx)) } }
            var bothTriangulated = 0
            let pa = s.pid[a]!, pb = s.pid[b]!
            for (i1, i2) in matches where pa[Int(i1)] >= 0 && pa[Int(i1)] == pb[Int(i2)] { bothTriangulated += 1 }
            if Double(bothTriangulated) / Double(total) >= o.reMinRatio { continue }
            if reTrialsInc(s, pairId) > o.reMaxTrials { continue }
            for (i1, i2) in matches {
                let has1 = s.pid[a]![Int(i1)] >= 0, has2 = s.pid[b]![Int(i2)] >= 0   // already in a point
                if has1 && has2 { continue }
                let c1 = Obs(img: a, idx: i1), c2 = Obs(img: b, idx: i2)
                if has1 { n += continueTrack(s, o.reMaxAngle, c2, [c1]) }
                else if has2 { n += continueTrack(s, o.reMaxAngle, c1, [c2]) }
                else { n += create(s, o, [c1, c2]) }
            }
        }
        return n
    }
    static func reTrialsInc(_ s: State, _ pid: Int64) -> Int { let v = (s.reTrials[pid] ?? 0) + 1; s.reTrials[pid] = v; return v }

    // MARK: filters and BA on the state

    /// FilterPoints3DWithLargeReprojectionError (PIXEL) + FilterPoints3DWithSmallTriangulationAngle = FilterAllPoints3D.
    static func filterPx(_ s: State, _ maxPx: Double) -> Int {
        var n = 0
        for p in 0..<s.X.count where s.alive[p] {
            let del = s.track[p].filter { s.squaredPixelError($0.0, $0.1, s.X[p]).squareRoot() > maxPx }
            if del.isEmpty { continue }
            if del.count >= s.track[p].count - 1 { n += s.track[p].count; s.deletePoint(p) }
            else {
                n += del.count
                for (img, idx) in del { s.track[p].removeAll { $0.0 == img && $0.1 == idx }; s.pid[img]![Int(idx)] = -1 }
            }
        }
        return n
    }
    static func filterTri(_ s: State, _ minDeg: Double) -> Int {
        var n = 0; let mr = minDeg * .pi / 180
        for p in 0..<s.X.count where s.alive[p] {
            let t = s.track[p]; var ok = false
            outer: for i in 0..<t.count { for j in 0..<i where triAngle(s.C[t[i].0]!, s.C[t[j].0]!, s.X[p]) >= mr { ok = true; break outer } }
            if !ok { n += t.count; s.deletePoint(p) }
        }
        return n
    }
    static func filterNegDepth(_ s: State) -> Int {
        var del = [(UInt32, UInt32)]()
        for img in s.m.images.keys.sorted() { for (idx, p) in s.pid[img]!.enumerated() where p >= 0 && s.cam(img, s.X[p]).2 < Double.ulpOfOne { del.append((img, UInt32(idx))) } }
        for (img, idx) in del { s.deleteObs(img, idx) }
        return del.count
    }

    /// State -> model (points: only live ones, id = index + 1), BA, model -> state (poses, lens, points).
    static func toModel(_ s: State) {
        var pts = [Int64: BA.Pt]()
        for (id, _) in s.m.images { s.m.images[id]!.pid = s.pid[id]!.map { $0 >= 0 ? Int64($0 + 1) : -1 } }
        for p in 0..<s.X.count where s.alive[p] { pts[Int64(p + 1)] = BA.Pt(X: s.X[p], rgb: [0, 0, 0], err: 0, track: s.track[p]) }
        s.m.points = pts
    }
    /// Point positions and poses from the model (tracks unchanged); rays recomputed when the lens changed.
    static func fromModel(_ s: State, rays: Bool) {
        for p in 0..<s.X.count where s.alive[p] { if let q = s.m.points[Int64(p + 1)] { s.X[p] = q.X } }
        s.reloadPoses()
        if rays {
            let ids = Array(s.m.images.keys), K = s.m.K, imgs = s.m.images
            var out = [[(Double, Double, Double)?]](repeating: [], count: ids.count)
            DispatchQueue.concurrentPerform(iterations: ids.count) { k in
                out[k] = imgs[ids[k]]!.xy.map { unitRay(K, $0) }
            }
            for (k, id) in ids.enumerated() { s.ray[id] = out[k] }
        }
    }
    static func ba(_ s: State, refineK: Bool, _ tag: String) throws {
        toModel(s)
        var o = BA.Opts(); o.refineK = refineK
        let t = Date(), pr = try BA.Problem(s.m, minTrack: BA.MIN_TRACK)
        let tInit = Date().timeIntervalSince(t)
        let (c0, c1, it, cg) = pr.solve(rotFixed: false, fixed: 0, o: o); pr.write(into: &s.m)
        let tSolve = Date().timeIntervalSince(t) - tInit
        fromModel(s, rays: refineK)
        if BA.debug { print(String(format: "    time: setup %.2f s, LM %.2f s, rest %.2f s", tInit, tSolve, Date().timeIntervalSince(t) - tInit - tSolve)) }
        print(String(format: "  %@: %d points, %d observations; cost %.4g -> %.4g, LM %d, CG %d; %.1f s", tag, pr.nPt, pr.nObs, c0, c1, it, cg, Date().timeIntervalSince(t)))
    }
    static func normalize(_ s: State) { toModel(s); BA.normalize(&s.m); fromModel(s, rays: false) }
    static func filterNorm(_ s: State, _ maxN: Double) -> Int { toModel(s); let n = BA.filterReproj(&s.m, maxN); syncFromModelTracks(s); return n }
    static func syncFromModelTracks(_ s: State) {
        for p in 0..<s.X.count where s.alive[p] {
            guard let q = s.m.points[Int64(p + 1)] else { s.deletePoint(p); continue }   // point removed by the model filter
            if q.track.count == s.track[p].count { continue }
            // some observations were removed: unlink them, then take the model's track
            let keep = Set(q.track.map { UInt64($0.0) << 32 | UInt64($0.1) })
            for (img, idx) in s.track[p] where !keep.contains(UInt64(img) << 32 | UInt64(idx)) { s.pid[img]![Int(idx)] = -1 }
            s.track[p] = q.track
        }
    }

    // MARK: stage like GlobalMapper::IterativeRetriangulateAndRefine

    static func run(_ m: inout BA.Model, db: String, o: Opts = Opts()) throws {
        let t0 = Date(), g = try Graph(db: db, model: m)
        print(String(format: "  graph: %d pairs; %.1f s", g.pairs.count, Date().timeIntervalSince(t0)))
        try run(&m, graph: g, o: o)
    }
    static func run(_ m: inout BA.Model, graph g: Graph, o: Opts = Opts()) throws {
        let t0 = Date()
        m.points = [:]; for id in m.images.keys { m.images[id]!.pid = m.images[id]!.pid.map { _ in -1 } }
        let s = State(m, g)
        var t = Date(), n = 0
        for img in s.m.images.keys.sorted() { n += triangulateImage(s, o, img) }
        print(String(format: "  triangulation: %d points, %d observations; %.1f s", s.numPoints, s.numObs, Date().timeIntervalSince(t)))
        // IterativeGlobalRefinement(5, 0.0005)
        t = Date()
        let cm = completeAndMerge(s, o), re = retriangulate(s, o)
        print(String(format: "  completion and merging %d, retriangulation %d; %.1f s", cm, re, Date().timeIntervalSince(t)))
        for i in 0..<5 {
            let nobs = s.numObs
            let neg = filterNegDepth(s)
            try ba(s, refineK: false, "BA \(i + 1)/5 (fixed lens, behind camera \(neg))")
            t = Date()
            let ch = completeAndMerge(s, o) + filterPx(s, 4) + filterTri(s, 1.5)
            let r = nobs == 0 ? 0 : Double(ch) / Double(nobs)
            print(String(format: "    changed observations %.5f; %.1f s", r, Date().timeIntervalSince(t)))
            if r < 0.0005 { break }
        }
        // final filters and BA
        _ = filterNorm(s, BA.MAX_NORM_ERR)
        try ba(s, refineK: true, "final BA 1")
        _ = filterNorm(s, BA.MAX_NORM_ERR)
        try ba(s, refineK: true, "final BA 2")
        normalize(s)
        _ = filterNorm(s, BA.MAX_NORM_ERR)
        _ = filterTri(s, BA.MIN_TRI_DEG)
        toModel(s)
        for p in 0..<s.X.count where s.alive[p] {                             // like Reconstruction::UpdatePoint3DErrors: mean reprojection error in px
            let t = s.track[p]
            let errSum = t.reduce(0.0) { $0 + s.squaredPixelError($1.0, $1.1, s.X[p]).squareRoot() }
            s.m.points[Int64(p + 1)]!.err = errSum / Double(t.count)
        }
        m = s.m
        print(String(format: "  retriangulation: %d points, %d observations; %.0f s", s.numPoints, s.numObs, Date().timeIntervalSince(t0)))
    }

    /// livesplat tri <database> <model after BA> <output>
    static func runCLI(db: String, input: String, output: String) throws {
        let t = Date()
        var m = try BA.load(input)
        print("model: \(m.images.count) images, \(m.points.count) points")
        try run(&m, db: db)
        try BA.save(m, output, rigs: "\(input)/rigs.bin")
        print(String(format: "DONE: %.0f s", Date().timeIntervalSince(t)))
    }

    // MARK: checks (modeled on sfm/incremental_triangulator_test.cc and sfm/global_mapper_test.cc: synthetic scene, matches from tracks)

    /// Pair matches from the model's tracks (all observation pairs of a point, like SynthesizeExhaustiveMatches) mixed with random
    /// wrong ones: a fraction outlierRatio of each pair's matches (like inlier_match_ratio = 1 - outlierRatio).
    static func matchesFromTracks(_ m: BA.Model, outlierRatio: Double, _ g: inout SplitMix) -> [(Int64, UInt32, UInt32, [(UInt32, UInt32)])] {
        var mp = [Int64: [(UInt32, UInt32)]]()
        for pid in m.points.keys.sorted() { let t = m.points[pid]!.track
            for i in 0..<t.count { for j in (i + 1)..<t.count {
                let (a, ia) = t[i], (b, ib) = t[j]; if a == b { continue }
                mp[Match.DB.pairId(a, b), default: []].append(a < b ? (ia, ib) : (ib, ia)) } } }
        return mp.keys.sorted().map { key in
            var ms = mp[key]!; let a = UInt32(UInt64(key) / Match.DB.MAXIMG), b = UInt32(UInt64(key) % Match.DB.MAXIMG)
            let na = UInt64(m.images[a]!.xy.count), nb = UInt64(m.images[b]!.xy.count)
            for _ in 0..<Int(Double(ms.count) * outlierRatio / (1 - outlierRatio)) { ms.append((UInt32(g.next() % na), UInt32(g.next() % nb))) }
            return (key, a, b, ms)
        }
    }

    /// State from a model with points (for the completion and merging checks).
    static func state(_ m: BA.Model, _ g: Graph) -> State {
        var e = m; e.points = [:]; for id in e.images.keys { e.images[id]!.pid = e.images[id]!.pid.map { _ in -1 } }
        let s = State(e, g)
        for pid in m.points.keys.sorted() { let p = m.points[pid]!; _ = s.addPoint(p.X, p.track) }
        return s
    }

    /// Error of reconstructed points vs. ground truth: true point -> the state point that received most of its observations
    /// (with wrong matches a single feature may end up in a false track); (max error, how many points within tol, how many found).
    static func pointError(_ s: State, _ truth: BA.Model, tol: Double = 1e-6) -> (max: Double, within: Int, found: Int) {
        var mx = 0.0, within = 0, found = 0
        for p in truth.points.values {
            var votes = [Int: Int]()
            for (img, idx) in p.track { let k = s.pid[img]![Int(idx)]; if k >= 0 { votes[k, default: 0] += 1 } }
            guard let k = votes.max(by: { $0.value < $1.value || ($0.value == $1.value && $0.key > $1.key) })?.key else { continue }
            found += 1
            let e = (0..<3).map { s.X[k][$0] - p.X[$0] }.map { $0 * $0 }.reduce(0, +).squareRoot()
            mx = max(mx, e); if e <= tol { within += 1 }
        }
        return (mx, within, found)
    }

    static func test() throws {
        var g = SplitMix(11), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("FAILED: \(what)") }; ok += 1; print("  ok: \(what)") }
        let o = Opts()
        // 1. TriangulateImage: 6 images, 40 points, no noise - all points and observations recovered, positions exact
        let truth = BA.synthetic(nc: 6, np: 40, noise: 0, drop: 0, &g), nObs = truth.points.values.reduce(0) { $0 + $1.track.count }
        let gr = Graph(model: truth, matches: matchesFromTracks(truth, outlierRatio: 0, &g), minMatches: 1)
        var s = state(truth, gr); for p in 0..<s.X.count { s.deletePoint(p) }
        var n = 0; for img in truth.images.keys.sorted() { n += triangulateImage(s, o, img) }
        var e = pointError(s, truth)
        try expect(s.numPoints == truth.points.count && n == nObs && s.numObs == nObs && e.max < 1e-6,
                   "triangulation: \(s.numPoints)/\(truth.points.count) points, \(n)/\(nObs) observations, error \(String(format: "%.1e", e.max))")
        // 2. Complete: the last observation of each track removed -> completion restores all of them
        s = state(truth, gr); for p in 0..<s.X.count { let (img, idx) = s.track[p].removeLast(); s.pid[img]![Int(idx)] = -1 }
        n = 0; for p in 0..<s.X.count { n += complete(s, o, p) }
        try expect(n == truth.points.count && s.numObs == nObs, "track completion: \(n) observations restored, total \(s.numObs)/\(nObs)")
        // 3. Merge: each track split into two points -> merging yields one again
        var half = truth
        for pid in truth.points.keys.sorted() { let p = truth.points[pid]!, k = p.track.count / 2
            half.points[pid]!.track = Array(p.track.prefix(k)); half.points[pid + 100000] = BA.Pt(X: p.X, rgb: p.rgb, err: 0, track: Array(p.track.suffix(from: k))) }
        s = state(half, gr); n = completeAndMerge(s, o)
        try expect(s.numPoints == truth.points.count && s.numObs == nObs, "track merging: \(s.numPoints)/\(truth.points.count) points, \(s.numObs)/\(nObs) observations")
        // 4. Retriangulate: no points -> weak pairs (all of them) triangulated from two views and continued
        s = state(truth, gr); for p in 0..<s.X.count { s.deletePoint(p) }
        n = retriangulate(s, o); e = pointError(s, truth)
        try expect(s.numPoints == truth.points.count && e.max < 1e-6, "pair retriangulation: \(s.numPoints)/\(truth.points.count) points, \(n) observations, error \(String(format: "%.1e", e.max))")
        // 5. RANSAC: 0.5 px noise and 30 % wrong matches - all points recovered close to ground truth
        let noisy = BA.synthetic(nc: 12, np: 300, noise: 0.5, drop: 0.3, &g)
        let grn = Graph(model: noisy, matches: matchesFromTracks(noisy, outlierRatio: 0.3, &g), minMatches: 1)
        s = state(noisy, grn); for p in 0..<s.X.count { s.deletePoint(p) }
        for img in noisy.images.keys.sorted() { _ = triangulateImage(s, o, img) }
        e = pointError(s, noisy, tol: 0.02)
        try expect(e.within >= noisy.points.count * 95 / 100, "noise 0.5 px + 30 % wrong: \(e.within)/\(noisy.points.count) points within 0.02 (scene ~2), found \(e.found)")
        // 6. The full mapper on this scene: true rotations, global positions -> BA -> retriangulation; poses vs. ground truth (like GlobalMapper.WithNoiseAndOutliers: 0.1°, 0.1)
        var m = noisy
        try GP.solve(&m, seed: 3); GP.postFilter(&m)
        try BA.iterative(&m)
        try run(&m, graph: grn)
        let (rot, cen) = BA.poseError(m, noisy)
        try expect(rot < 0.1 && cen < 0.01, "mapper (GP, BA, retriangulation): rotations max \(String(format: "%.4f", rot))°, centers max \(String(format: "%.4f", cen)) (scene ~8)")
        print("retriangulation checks: \(ok) ok")
    }
}
