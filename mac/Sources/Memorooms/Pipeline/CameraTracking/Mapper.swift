// Start of the mapper (counterpart of COLMAP's geometric_verifier, view_graph_calibrator and the first part of global_mapper): from features
// and matches to a model with rotations and tracks; continued in GP.swift, BA.swift, Tri.swift.
// 1. Geometric verification of every pair (Geom.swift) without a known focal length: F and H, configuration, inliers; saved to the database.
// 2. Focal length calibration from the view graph (Fetzer; like view_graph_calibrator): residuals from each pair's F, Cauchy loss 0.01,
//    one camera -> one unknown, minimum found globally (log grid + golden-section search) instead of locally like Ceres;
//    pairs with calibration error > 2 are degenerate, the rest calibrated (E = KᵀFK) and re-estimated with the known camera (threshold 1 px,
//    >= 30 inliers, ratio >= 0.25, with relative pose).
// 3. Pose graph (pairs with a pose); with the phone's motion sensors (iPhone recording) pair rotations checked first (imuCheck): replaced
//    by the gyroscope's for pairs close in time, dropped when they contradict gravity. Largest connected component, rotation averaging like RotationEstimator: start from a maximum spanning
//    tree (weights = inlier count), L1 (ADMM, up to 5 rounds) and IRLS (Geman-McClure, σ 5°, up to 100 rounds), gauge fixed
//    by the first image; filter pairs with rotation error > 10°, largest component again and refinement without initialization.
// 4. Tracks: union-find over inliers of valid pairs, in-image consistency 10 px, >= 3 and <= 100 images; model: rotations, positions 0, points 0.
import Accelerate
import Foundation
import SQLite3

enum Mapper {
    typealias M3 = Geom.M3
    typealias V3 = Geom.V3
    typealias P2 = Geom.P2
    struct Pair { let a: UInt32, b: UInt32; var matches: [(UInt32, UInt32)]; var g: Geom.TwoViewGeometry }

    static let MIN_INLIERS = 15, MAX_CALIB_ERR = 2.0, CAUCHY = 0.01, MAX_ROT_ERR_DEG = 10.0, MIN_MODEL = 3
    static let TRACK_CONSISTENCY = 10.0, TRACK_MIN_VIEWS = 3, TRACK_MAX_VIEWS = 100

    // MARK: 1. verification

    /// Geometry of every pair in parallel (seed = pair_id: reproducible result). calibrated: with a known camera (E) instead of F.
    static func verify(_ pairs: [(UInt32, UInt32, [(UInt32, UInt32)])], kp: [UInt32: [P2]], lens: Geom.Lens, calibrated: Bool, opts: Geom.Opts = Geom.Opts()) -> [Pair] {
        let gs = Geom.verifyBatch(pairs.map { (kp[$0.0]!, kp[$0.1]!, $0.2) }, lens: lens, calibrated: calibrated, opts, seeds: pairs.map { UInt64(Match.DB.pairId($0.0, $0.1)) })
        return (0..<pairs.count).map { Pair(a: pairs[$0].0, b: pairs[$0].1, matches: pairs[$0].2, g: gs[$0]) }
    }

    // MARK: 2. focal length calibration (estimators/cost_functions/calibration.h)

    /// Fetzer coefficients of a pair from F and the principal point: (d01, d12).
    static func fetzer(_ F: M3, _ cx: Double, _ cy: Double) -> ([Double], [Double]) {
        let K: M3 = [1, 0, cx, 0, 1, cy, 0, 0, 1], G = Mat3.mul(Mat3.mul(Mat3.tr(K), F), K)
        let (U, s, V) = Mat3.svd3(G)
        let v0 = (V[0], V[3], V[6]), v1 = (V[1], V[4], V[7]), u0 = (U[0], U[3], U[6]), u1 = (U[1], U[4], U[7])
        let ai = [s[0] * s[0] * (v0.0 * v0.0 + v0.1 * v0.1), s[0] * s[1] * (v0.0 * v1.0 + v0.1 * v1.1), s[1] * s[1] * (v1.0 * v1.0 + v1.1 * v1.1)]
        let aj = [u1.0 * u1.0 + u1.1 * u1.1, -(u0.0 * u1.0 + u0.1 * u1.1), u0.0 * u0.0 + u0.1 * u0.1]
        let bi = [s[0] * s[0] * v0.2 * v0.2, s[0] * s[1] * v0.2 * v1.2, s[1] * s[1] * v1.2 * v1.2]
        let bj = [u1.2 * u1.2, -(u0.2 * u1.2), u0.2 * u0.2]
        func d(_ u: Int, _ v: Int) -> [Double] { [ai[u] * aj[v] - ai[v] * aj[u], ai[u] * bj[v] - ai[v] * bj[u], bi[u] * aj[v] - bi[v] * aj[u], bi[u] * bj[v] - bi[v] * bj[u]] }
        return (d(1, 0), d(2, 1))
    }
    /// Fetzer residuals (r1, r2) for a shared focal length f (f2 = f²): relative differences between f² and the two
    /// estimates of the other camera's f² implied by the pair.
    @inline(__always) static func fetzerRes(_ d01: [Double], _ d12: [Double], _ f2: Double) -> (Double, Double) {
        var den1 = f2 * d01[0] + d01[1]; if den1 == 0 { den1 = 1e-6 }
        let f2Estimate1 = -(f2 * d01[2] + d01[3]) / den1
        var den2 = f2 * d12[0] + d12[2]; if den2 == 0 { den2 = 1e-6 }
        let f2Estimate2 = -(f2 * d12[1] + d12[3]) / den2
        return ((f2 - f2Estimate1) / f2, (f2 - f2Estimate2) / f2)
    }

    /// Focal length from all uncalibrated pairs with F: minimum of Σ Cauchy(r1² + r2²) (scale 0.01) over f in [f0/10, 10 f0]
    /// (600-point grid on a log scale, then golden-section search); returns f and the pairs' calibration errors (r1² + r2²).
    static func calibrateFocal(_ pairs: [Pair], f0: Double, cx: Double, cy: Double) -> (f: Double, errors: [Int: Double]) {
        var coef = [(pair: Int, d01: [Double], d12: [Double])]()
        for (i, p) in pairs.enumerated() where p.g.config == .uncalibrated {
            if let F = p.g.F { let (d01, d12) = fetzer(F, cx, cy); coef.append((i, d01, d12)) }
        }
        guard !coef.isEmpty else { return (f0, [:]) }
        let a2 = CAUCHY * CAUCHY
        func cost(_ f: Double) -> Double {
            let f2 = f * f; var c = 0.0
            for (_, d01, d12) in coef { let (r1, r2) = fetzerRes(d01, d12, f2); c += a2 * log(1 + (r1 * r1 + r2 * r2) / a2) }
            return c
        }
        // search in log(f)
        let logMin = log(f0 / 10), logMax = log(f0 * 10), gridSteps = 600
        func gridPoint(_ k: Int) -> Double { logMin + (logMax - logMin) * Double(k) / Double(gridSteps) }
        var best = (index: 0, cost: Double.greatestFiniteMagnitude)
        for k in 0...gridSteps { let c = cost(exp(gridPoint(k))); if c < best.cost { best = (k, c) } }
        // golden-section search between the grid neighbors of the best grid point
        var left = gridPoint(max(best.index - 1, 0)), right = gridPoint(min(best.index + 1, gridSteps))
        let invPhi = (5.0.squareRoot() - 1) / 2
        var xa = right - invPhi * (right - left), xb = left + invPhi * (right - left), costA = cost(exp(xa)), costB = cost(exp(xb))
        for _ in 0..<60 {
            if costA < costB { right = xb; xb = xa; costB = costA; xa = right - invPhi * (right - left); costA = cost(exp(xa)) }
            else { left = xa; xa = xb; costA = costB; xb = left + invPhi * (right - left); costB = cost(exp(xb)) }
        }
        let f = exp((left + right) / 2), f2 = f * f
        var errors = [Int: Double]()
        for (i, d01, d12) in coef { let (r1, r2) = fetzerRes(d01, d12, f2); errors[i] = r1 * r1 + r2 * r2 }
        return (f, errors)
    }

    /// Calibration like CalibrateViewGraph: focal length, pairs with error > 2 degenerate, the rest calibrated and re-estimated
    /// with the known camera (threshold 1 px, >= 30 inliers, ratio >= 0.25) with relative pose. Returns the new lens.
    static func calibrate(_ pairs: inout [Pair], kp: [UInt32: [P2]], lens: Geom.Lens, log: (String) -> Void) -> Geom.Lens {
        let (f, errors) = calibrateFocal(pairs, f0: lens.f, cx: lens.K[2], cy: lens.K[3])
        var newLens = lens; newLens.K[0] = f; newLens.K[1] = f
        var invalid = 0, valid = [Int]()
        for (i, e) in errors { if e > MAX_CALIB_ERR * MAX_CALIB_ERR { pairs[i].g.config = .degenerate; invalid += 1 } else { valid.append(i) } }
        log(String(format: "focal length from view graph: %.1f px (start %.1f, %d pairs); invalid pairs %d / %d", f, lens.f, errors.count, invalid, errors.count))
        var o = Geom.Opts(); o.ransac.maxError = 1; o.minNumInliers = 30; o.minInlierRatio = 0.25; o.computePose = true
        let toRedo = valid.sorted()
        let inputs = toRedo.map { (kp[pairs[$0].a]!, kp[pairs[$0].b]!, pairs[$0].matches) }
        let seeds = toRedo.map { UInt64(Match.DB.pairId(pairs[$0].a, pairs[$0].b)) &+ 7 }
        let geometries = Geom.verifyBatch(inputs, lens: newLens, calibrated: true, o, seeds: seeds)
        for (k, i) in toRedo.enumerated() { pairs[i].g = geometries[k] }
        return newLens
    }

    /// Poses for pairs that lack them (like MaybeDecomposeRelativePoses in global_mapper): calibrated/uncalibrated from E or F -> E,
    /// planar/panoramic from H (which also decides planar vs. panoramic); t normalized. Returns (succeeded, failed).
    static func decomposePoses(_ pairs: inout [Pair], kp: [UInt32: [P2]], lens: Geom.Lens) -> (Int, Int) {
        let withPose: [Geom.Config] = [.calibrated, .uncalibrated, .planar, .panoramic, .planarOrPanoramic]
        let todo = pairs.indices.filter { pairs[$0].g.R == nil && withPose.contains(pairs[$0].g.config) && !pairs[$0].g.inliers.isEmpty }
        var okFlags = [Bool](repeating: false, count: todo.count)
        okFlags.withUnsafeMutableBufferPointer { flags in
            pairs.withUnsafeMutableBufferPointer { ps in
                DispatchQueue.concurrentPerform(iterations: todo.count) { k in
                    let i = todo[k]; var g = ps[i].g
                    guard Geom.relativePose(&g, lens: lens, kp[ps[i].a]!, kp[ps[i].b]!), let tt = g.t else { return }
                    let n = Mat3.norm(tt); if n > 1e-12 { g.t = (tt.0 / n, tt.1 / n, tt.2 / n) }
                    ps[i].g = g; flags[k] = true
                }
            }
        }
        let ok = okFlags.filter { $0 }.count
        return (ok, todo.count - ok)
    }

    // MARK: 3. rotations

    /// log: rotation -> axis-angle vector (via quaternion, w >= 0).
    static func logRot(_ R: M3) -> V3 {
        let q = Mat3.rotToQuat(R), n = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot()
        if n < 1e-15 { return (0, 0, 0) }
        let a = 2 * atan2(n, q[0]); return (q[1] / n * a, q[2] / n * a, q[3] / n * a)
    }
    static func expRot(_ w: V3) -> M3 { BA.leftRot([w.0, w.1, w.2], Mat3.I3) }
    /// Angle between two rotations in degrees (from the trace of Aᵀ B).
    static func angleDeg(_ A: M3, _ B: M3) -> Double { let M = Mat3.mul(Mat3.tr(A), B); return Mat3.acosClamped((M[0] + M[4] + M[8] - 1) / 2) * 180 / .pi }

    /// Pose graph edge: i < j (node indices), R = cam_j_from_cam_i, weight = inlier count.
    struct Edge { let i: Int, j: Int; let R: M3; let w: Double }

    static func components(_ n: Int, _ edges: [Edge], valid: [Bool]) -> [[Int]] {
        var adj = [[Int]](repeating: [], count: n)
        for (e, ed) in edges.enumerated() where valid[e] { adj[ed.i].append(ed.j); adj[ed.j].append(ed.i) }
        var seen = [Bool](repeating: false, count: n), out = [[Int]]()
        for s in 0..<n where !seen[s] && !adj[s].isEmpty {
            var comp = [s], q = 0; seen[s] = true
            while q < comp.count { for v in adj[comp[q]] where !seen[v] { seen[v] = true; comp.append(v) }; q += 1 }
            out.append(comp)
        }
        return out.sorted { $0.count > $1.count }
    }

    /// Rotation averaging on a component (active nodes): returns cam_from_world for the active ones (nil for the rest).
    static func rotationAveraging(_ n: Int, _ edges: [Edge], valid: [Bool], active: [Int], initial: [M3?], skipInit: Bool, log: (String) -> Void) -> [M3?] {
        let activeSet = Set(active), ids = active.sorted(), localIndex = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        let m = ids.count
        // valid edges between active nodes, re-indexed to local node indices 0..<m
        let localEdges = edges.enumerated().filter { valid[$0.offset] && activeSet.contains($0.element.i) && activeSet.contains($0.element.j) }
            .map { (i: localIndex[$0.element.i]!, j: localIndex[$0.element.j]!, R: $0.element.R, w: $0.element.w) }
        if m == 0 || localEdges.isEmpty { return initial }
        // start: maximum spanning tree (Kruskal), BFS from the root
        var R = [M3](repeating: Mat3.I3, count: m)
        if skipInit { for (k, id) in ids.enumerated() { R[k] = initial[id] ?? Mat3.I3 } } else {
            var parent = Array(0..<m)
            func find(_ x: Int) -> Int { var x = x; while parent[x] != x { parent[x] = parent[parent[x]]; x = parent[x] }; return x }
            var adj = [[(Int, M3)]](repeating: [], count: m)                  // (neighbor, R_neighbor_from_this)
            for e in localEdges.sorted(by: { $0.w > $1.w }) {
                let a = find(e.i), b = find(e.j); if a == b { continue }; parent[a] = b
                adj[e.i].append((e.j, e.R)); adj[e.j].append((e.i, Mat3.tr(e.R)))
            }
            let root = (0..<m).max { adj[$0].count < adj[$1].count }!
            var seen = [Bool](repeating: false, count: m), queue = [root], head = 0; seen[root] = true
            while head < queue.count {
                let u = queue[head]; head += 1
                for (v, Rvu) in adj[u] where !seen[v] { seen[v] = true; R[v] = Mat3.mul(Rvu, R[u]); queue.append(v) }
            }
        }
        let gaugeNode = 0, gaugeR = R[0]
        let numRes = 3 * localEdges.count + 3                                    // residuals: 3 per edge + 3 for the gauge
        func residuals() -> [Double] {
            var r = [Double](repeating: 0, count: numRes)
            for (e, ed) in localEdges.enumerated() {
                let v = logRot(Mat3.mul(Mat3.mul(Mat3.tr(R[ed.j]), ed.R), R[ed.i]))
                r[3 * e] = -v.0; r[3 * e + 1] = -v.1; r[3 * e + 2] = -v.2
            }
            let g = logRot(Mat3.mul(Mat3.tr(gaugeR), R[gaugeNode])); r[numRes - 3] = g.0; r[numRes - 2] = g.1; r[numRes - 1] = g.2
            return r
        }
        func applyA(_ x: [Double]) -> [Double] {                                // A x: edge: x_j - x_i; gauge: x_gauge
            var y = [Double](repeating: 0, count: numRes)
            for (e, ed) in localEdges.enumerated() { for k in 0..<3 { y[3 * e + k] = x[3 * ed.j + k] - x[3 * ed.i + k] } }
            for k in 0..<3 { y[numRes - 3 + k] = x[3 * gaugeNode + k] }
            return y
        }
        func applyAtW(_ y: [Double], _ w: [Double]?) -> [Double] {              // Aᵀ W y (W = per-edge weights, nil = 1)
            var x = [Double](repeating: 0, count: 3 * m)
            for (e, ed) in localEdges.enumerated() {
                let we = w?[e] ?? 1
                for k in 0..<3 { let v = we * y[3 * e + k]; x[3 * ed.j + k] += v; x[3 * ed.i + k] -= v }
            }
            for k in 0..<3 { x[3 * gaugeNode + k] += y[numRes - 3 + k] }
            return x
        }
        // Weighted Laplacian (AᵀWA) in CSC (lower triangle, scalar); fixed structure
        var neighbors = [[Int]](repeating: [], count: m)
        for ed in localEdges { neighbors[ed.i].append(ed.j); neighbors[ed.j].append(ed.i) }
        var colStart = [Int](), rowIdx = [Int32](), offDiagPos = [[Int: Int]](repeating: [:], count: m)
        for a in 0..<m {
            colStart.append(rowIdx.count); rowIdx.append(Int32(a))
            for b in Set(neighbors[a]).sorted() where b > a { offDiagPos[a][b] = rowIdx.count; rowIdx.append(Int32(b)) }
        }
        colStart.append(rowIdx.count)
        func laplacian(_ w: [Double]?, ridge: Double) -> [Double] {
            var V = [Double](repeating: 0, count: rowIdx.count)
            for a in 0..<m { V[colStart[a]] = ridge }
            V[colStart[gaugeNode]] += 1
            for (e, ed) in localEdges.enumerated() {
                let we = w?[e] ?? 1
                V[colStart[ed.i]] += we; V[colStart[ed.j]] += we
                let (a, b) = ed.i < ed.j ? (ed.i, ed.j) : (ed.j, ed.i); V[offDiagPos[a][b]!] -= we
            }
            return V
        }
        /// Solves L x = b for 3 coordinates at once (b, x: 3m, coordinate k in x[3i+k]).
        func solve(_ Vals: [Double], _ b: [Double]) -> [Double]? {
            var V = Vals, cs = colStart, ri = rowIdx, x = [Double](repeating: 0, count: 3 * m), ok = true
            cs.withUnsafeMutableBufferPointer { csp in ri.withUnsafeMutableBufferPointer { rip in V.withUnsafeMutableBufferPointer { vp in
                var attr = SparseAttributes_t(); attr.kind = SparseSymmetric; attr.triangle = SparseLowerTriangle
                let st = SparseMatrixStructure(rowCount: Int32(m), columnCount: Int32(m), columnStarts: csp.baseAddress!, rowIndices: rip.baseAddress!, attributes: attr, blockSize: 1)
                let sym = SparseFactor(SparseFactorizationCholesky, st), A = SparseMatrix_Double(structure: st, data: vp.baseAddress!), f = SparseFactor(sym, A)
                defer { SparseCleanup(f); SparseCleanup(sym) }
                if f.status != SparseStatusOK { ok = false; return }
                for k in 0..<3 {
                    var bk = (0..<m).map { b[3 * $0 + k] }, xk = [Double](repeating: 0, count: m)
                    bk.withUnsafeMutableBufferPointer { bp in xk.withUnsafeMutableBufferPointer { xp in
                        SparseSolve(f, DenseVector_Double(count: Int32(m), data: bp.baseAddress!), DenseVector_Double(count: Int32(m), data: xp.baseAddress!)) } }
                    for i in 0..<m { x[3 * i + k] = xk[i] }
                }
            } } }
            return ok ? x : nil
        }
        /// Applies the step (R_i ← R_i exp(-step_i)); returns the mean step length.
        func applyStep(_ step: [Double]) -> Double {
            var total = 0.0
            for i in 0..<m {
                let s = (step[3 * i], step[3 * i + 1], step[3 * i + 2])
                R[i] = Mat3.mul(R[i], expRot((-s.0, -s.1, -s.2))); total += Mat3.norm(s)
            }
            return total / Double(m)
        }
        func norm(_ v: [Double]) -> Double { v.reduce(0) { $0 + $1 * $1 }.squareRoot() }
        // L1 (ADMM on |A x - r|₁; AᵀA once)
        let ridge = 1e-9, L1 = laplacian(nil, ridge: ridge)
        var admmIters = 10, prevNorm = 0.0
        for _ in 0..<5 {
            let r = residuals()
            var z = [Double](repeating: 0, count: numRes), u = [Double](repeating: 0, count: numRes), x = [Double](repeating: 0, count: 3 * m)
            let rNorm = norm(r), epsPri = Double(numRes).squareRoot() * 1e-4, epsDual = Double(3 * m).squareRoot() * 1e-4
            var failed = false
            for _ in 0..<admmIters {
                var v = [Double](repeating: 0, count: numRes); for i in 0..<numRes { v[i] = r[i] + z[i] - u[i] }
                guard let xs = solve(L1, applyAtW(v, nil)) else { failed = true; break }
                x = xs
                let Ax = applyA(x); var zChange = z                             // holds the previous z until updated below
                for i in 0..<numRes { let a = Ax[i] - r[i] + u[i]; z[i] = min(a + 1, 0) + max(a - 1, 0) }   // shrinkage, κ = 1/ρ = 1
                for i in 0..<numRes { u[i] += Ax[i] - z[i] - r[i] }
                // stopping criterion (Boyd et al.): primal residual Ax - z - r, dual residual Aᵀ (z - zPrev)
                var primalSq = 0.0, dualSq = 0.0
                for i in 0..<numRes { primalSq += (Ax[i] - z[i] - r[i]) * (Ax[i] - z[i] - r[i]); zChange[i] = z[i] - zChange[i] }
                for v in applyAtW(zChange, nil) { dualSq += v * v }
                let AxNorm = norm(Ax), zNorm = norm(z), AtuNorm = norm(applyAtW(u, nil))
                if primalSq.squareRoot() < epsPri + 1e-2 * max(rNorm, max(AxNorm, zNorm)) && dualSq.squareRoot() < epsDual + 1e-2 * AtuNorm { break }
            }
            if failed { log("rotation averaging: L1 factorization failed"); break }
            let curNorm = norm(x), avg = applyStep(x)
            if avg < 0.001 || abs(prevNorm - curNorm) < 1e-12 { break }
            prevNorm = curNorm; admmIters = min(admmIters * 2, 100)
        }
        // IRLS (Geman-McClure)
        let sigma = 5.0 * .pi / 180
        for _ in 0..<100 {
            let r = residuals()
            var w = [Double](repeating: 0, count: localEdges.count)
            for e in 0..<localEdges.count {
                let errSq = r[3 * e] * r[3 * e] + r[3 * e + 1] * r[3 * e + 1] + r[3 * e + 2] * r[3 * e + 2]
                let t = errSq + sigma * sigma
                w[e] = sigma * sigma / (t * t)
            }
            guard let x = solve(laplacian(w, ridge: ridge), applyAtW(r, w)) else { log("rotation averaging: IRLS factorization failed"); break }
            if applyStep(x) < 0.001 { break }
        }
        var out = initial
        for (k, id) in ids.enumerated() { out[id] = R[k] }
        return out
    }

    /// The full rotation pass (like GlobalMapper::RotationAveraging + component decomposition): largest component, averaging,
    /// filter > 10°, largest component of valid pairs, refinement. Returns rotations of the registered images and a mask of valid edges.
    static func rotations(_ n: Int, _ edges: [Edge], log: (String) -> Void) -> ([M3?], [Bool]) {
        var valid = [Bool](repeating: true, count: edges.count)
        var rot = [M3?](repeating: nil, count: n)
        for pass in 0..<2 {
            let comps = components(n, edges, valid: valid)
            guard let active = comps.first, active.count >= MIN_MODEL else { log("rotation averaging: no component"); return (rot, valid) }
            let activeSet = Set(active)
            if pass == 0 { for i in 0..<n where !activeSet.contains(i) { rot[i] = nil } }
            rot = rotationAveraging(n, edges, valid: valid, active: active, initial: rot, skipInit: false, log: log)   // like COLMAP: both passes start from the spanning tree
            for i in 0..<n where !activeSet.contains(i) { rot[i] = nil }
            var bad = 0
            for (e, ed) in edges.enumerated() where valid[e] {
                guard let Ri = rot[ed.i], let Rj = rot[ed.j] else { valid[e] = false; continue }
                if angleDeg(Mat3.mul(Rj, Mat3.tr(Ri)), ed.R) > MAX_ROT_ERR_DEG { valid[e] = false; bad += 1 }
            }
            log("rotation averaging \(pass + 1): \(active.count) images, pairs with rotation error > \(Int(MAX_ROT_ERR_DEG))°: \(bad)")
        }
        let comps = components(n, edges, valid: valid)
        if let active = comps.first { let act = Set(active); for i in 0..<n where !act.contains(i) { rot[i] = nil } }
        return (rot, valid)
    }

    /// The phone's motion sensors at the images (iPhone recording): gravity (unit, phone axes) per image, image times and the gyroscope
    /// (rotation rate, rad/s, phone axes) on the same clock.
    struct IMU { let gravity: [UInt32: V3]; let time: [UInt32: Double]; let ts: [Double]; let rate: [V3] }

    /// Pose graph check with the phone's motion sensors; P = phone axes -> camera axes (a signed permutation: the one under which the
    /// gravity fits the pair rotations best).
    /// - gyroscope: for pairs at most GYRO_MAX_S apart the integrated rotation rate gives the relative rotation (drift ~0.01°/s); a pair
    ///   rotation off from it by more than GYRO_MAX_DEG is wrong (blur, few or degenerate matches at doorways and quick turns) and is
    ///   replaced by the gyroscope's - the pair is kept, so its points still tie the two sides together.
    /// - gravity: every pair rotation R (cam_b from cam_a) must carry camera a's gravity onto camera b's: P g_b ≈ R P g_a. It is independent
    ///   of the images, so it catches wrong pair rotations that agree with each other - the ones that tilt a whole room. Edges off by more
    ///   than GRAV_MAX_DEG are dropped. Yaw (rotation about gravity) is checked only by the gyroscope.
    /// Used only when the gravity fits most pairs (median error <= GRAV_FIT_DEG). Returns the edges (some rotations replaced) and a keep mask.
    static let GRAV_MAX_DEG = 5.0, GRAV_FIT_DEG = 2.0, GYRO_MAX_S = 2.0, GYRO_MAX_DEG = 3.0
    /// Phone axes -> camera axes: the signed permutation under which the phone's gravity fits the pair rotations best; nil when even the
    /// best one does not fit most pairs (median error > GRAV_FIT_DEG) or there are too few pairs with gravity.
    static func phoneToCamera(_ edges: [Edge], ids: [UInt32], imu: IMU, log: (String) -> Void) -> M3? {
        let g: [V3?] = ids.map { imu.gravity[$0].map { Mat3.unit($0) } }
        var best: (M3, Double)? = nil
        for perm in [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]] {
            for sx in [1.0, -1.0] { for sy in [1.0, -1.0] { for sz in [1.0, -1.0] {
                var P: M3 = [0, 0, 0, 0, 0, 0, 0, 0, 0]; P[perm[0]] = sx; P[3 + perm[1]] = sy; P[6 + perm[2]] = sz
                guard abs(Mat3.det(P) - 1) < 1e-9 else { continue }
                let err = gravityErrors(edges, g, P).compactMap { $0 }; guard err.count >= 100 else { continue }
                let med = median(err); if best == nil || med < best!.1 { best = (P, med) }
            } } }
        }
        guard let (P, med) = best else { log("imu check: too few pairs with gravity"); return nil }
        guard med <= GRAV_FIT_DEG else { log(String(format: "imu check: the phone's gravity does not fit the pairs (median %.1f°) - not used", med)); return nil }
        return P
    }
    static func gravityErrors(_ edges: [Edge], _ g: [V3?], _ P: M3) -> [Double?] {
        edges.map { e -> Double? in
            guard let ga = g[e.i], let gb = g[e.j] else { return nil }
            let a = Mat3.mulv(e.R, Mat3.mulv(P, ga)), b = Mat3.mulv(P, gb)
            return Mat3.acosClamped(max(-1, min(1, Mat3.dot(a, b)))) * 180 / .pi
        }
    }
    /// Relative rotation cam_b from cam_a from the gyroscope (images at most GYRO_MAX_S apart): D_aᵀ D_b = Π exp([ω] dt) from t_a to t_b
    /// (D = world from phone), cam_b from cam_a = P (D_aᵀ D_b)ᵀ Pᵀ.
    static func gyroRotation(_ imu: IMU, _ P: M3, _ a: UInt32, _ b: UInt32) -> M3? {
        guard let ta = imu.time[a], let tb = imu.time[b], abs(tb - ta) <= GYRO_MAX_S else { return nil }
        func integrate(_ t0: Double, _ t1: Double) -> M3 {
            var M = Mat3.I3; var lo = 0, hi = imu.ts.count - 1
            while lo < hi { let mid = (lo + hi) / 2; if imu.ts[mid] < t0 { lo = mid + 1 } else { hi = mid } }
            var k = max(lo - 1, 0)
            while k < imu.ts.count - 1 && imu.ts[k] < t1 {
                let s = max(imu.ts[k], t0), e = min(imu.ts[k + 1], t1)
                if e > s { let w = imu.rate[k], dt = e - s; M = Mat3.mul(M, expRot((w.0 * dt, w.1 * dt, w.2 * dt))) }
                k += 1
            }
            return M
        }
        let M = ta <= tb ? integrate(ta, tb) : Mat3.tr(integrate(tb, ta))
        return Mat3.mul(Mat3.mul(P, Mat3.tr(M)), Mat3.tr(P))
    }
    /// Pairs close in time that failed verification (blur at doorways and quick turns: too few inliers for F/E/H): with the rotation
    /// known from the gyroscope only the direction of the translation is left (2 points per RANSAC sample), so GYRO_MIN_INLIERS
    /// matches consistent with it (epipolar error < 2 px) are enough. Panoramic when the matches fit the rotation alone.
    /// Returns the indices of the pairs it verified.
    static let GYRO_MIN_INLIERS = 8
    static func gyroVerify(_ pairs: inout [Pair], kp: [UInt32: [P2]], lens: Geom.Lens, imu: IMU, P: M3) -> [Int] {
        let tau = 2 / lens.f; var verified = [Int]()
        for k in pairs.indices where pairs[k].g.R == nil || pairs[k].g.inliers.count < MIN_INLIERS {
            guard let R = gyroRotation(imu, P, pairs[k].a, pairs[k].b), let ka = kp[pairs[k].a], let kb = kp[pairs[k].b] else { continue }
            var ms = [(UInt32, UInt32)](), C = [V3](), A = [V3](), B = [V3]()
            for (ia, ib) in pairs[k].matches {
                guard let xa = lens.ray(ka[Int(ia)]), let xb = lens.ray(kb[Int(ib)]) else { continue }
                let ra = Mat3.mulv(R, xa); ms.append((ia, ib)); A.append(ra); B.append(xb); C.append(Mat3.cross(ra, xb))
            }
            guard ms.count >= GYRO_MIN_INLIERS else { continue }
            let rotationOnly = C.indices.filter { Mat3.norm(C[$0]) < tau }
            var inl = [Int](), t: V3? = nil
            if Double(rotationOnly.count) >= 0.7 * Double(ms.count) { inl = rotationOnly } else {
                let moving = C.indices.filter { Mat3.norm(C[$0]) > 3 * tau }; guard moving.count >= 2 else { continue }
                var rng = SplitMix(UInt64(Match.DB.pairId(pairs[k].a, pairs[k].b)))
                for _ in 0..<200 {
                    let i = moving[Int(rng.next() % UInt64(moving.count))], j = moving[Int(rng.next() % UInt64(moving.count))]; if i == j { continue }
                    let n = Mat3.cross(C[i], C[j]), ln = Mat3.norm(n); if ln < 1e-12 { continue }
                    let cand = Mat3.smul(n, 1 / ln), these = C.indices.filter { abs(Mat3.dot(cand, C[$0])) < tau }
                    if these.count > inl.count { inl = these; t = cand }
                }
                // sign of the translation: points in front of both cameras (λa R xa + t = λb xb)
                if var tt = t {
                    var front = 0
                    for q in inl { let a = A[q], b = B[q], ab = Mat3.dot(a, b), den = 1 - ab * ab; if den < 1e-9 { continue }
                        let la = (Mat3.dot(tt, a) - ab * Mat3.dot(tt, b)) / -den, lb = (Mat3.dot(tt, b) - ab * Mat3.dot(tt, a)) / den
                        if la > 0 && lb > 0 { front += 1 } else if la < 0 && lb < 0 { front -= 1 } }
                    if front < 0 { tt = Mat3.smul(tt, -1) }; t = tt
                }
            }
            guard inl.count >= GYRO_MIN_INLIERS, Double(inl.count) >= 0.25 * Double(ms.count) else { continue }
            pairs[k].g.config = t == nil ? .panoramic : .calibrated; pairs[k].g.R = R; pairs[k].g.t = t; pairs[k].g.inliers = inl.map { ms[$0] }
            verified.append(k)
        }
        return verified
    }
    static func imuCheck(_ edges: [Edge], ids: [UInt32], imu: IMU, P: M3, log: (String) -> Void) -> ([Edge], [Bool]) {
        var edges = edges
        let g: [V3?] = ids.map { imu.gravity[$0].map { Mat3.unit($0) } }
        let all = [Bool](repeating: true, count: edges.count)
        let med = median(gravityErrors(edges, g, P).compactMap { $0 })
        func gyro(_ e: Edge) -> M3? { gyroRotation(imu, P, ids[e.i], ids[e.j]) }
        let near = edges.indices.compactMap { k in gyro(edges[k]).map { (k, $0) } }
        let diffs = near.map { angleDeg(edges[$0.0].R, $0.1) }
        var replaced = 0
        if near.count >= 50, median(diffs) <= GRAV_FIT_DEG {
            for ((k, R), d) in zip(near, diffs) where d > GYRO_MAX_DEG { edges[k] = Edge(i: edges[k].i, j: edges[k].j, R: R, w: edges[k].w); replaced += 1 }
            let sd = diffs.sorted()
            log(String(format: "imu check: gyroscope vs pair rotation (%d pairs <= %.0f s apart): median %.2f°, p90 %.2f°; replaced %d (> %.0f°)",
                       near.count, GYRO_MAX_S, median(diffs), sd[Int(0.9 * Double(sd.count - 1))], replaced, GYRO_MAX_DEG))
        } else {
            log(String(format: "imu check: the gyroscope does not fit the pairs (%d pairs, median %.1f°) - not used", near.count, diffs.isEmpty ? 0 : median(diffs)))
        }
        let err = gravityErrors(edges, g, P), usable = err.compactMap { $0 }.sorted()
        var keep = all, dropped = 0
        for (k, e) in err.enumerated() where (e ?? 0) > GRAV_MAX_DEG { keep[k] = false; dropped += 1 }
        log(String(format: "imu check: pair rotation vs gravity median %.2f°, p90 %.2f°; dropped %d of %d edges (> %.0f°)", med,
                   usable[Int(0.9 * Double(usable.count - 1))], dropped, edges.count, GRAV_MAX_DEG))
        return (edges, keep)
    }

    // MARK: 4. tracks (GlobalMapper::EstablishTracks)

    static func tracks(_ pairs: [Pair], valid: [Bool], kp: [UInt32: [P2]], registered: Set<UInt32>) -> [[(UInt32, UInt32)]] {
        // union-find over observations (image, feature), keyed as image << 32 | feature
        var parent = [UInt64: UInt64]()
        func key(_ i: UInt32, _ f: UInt32) -> UInt64 { UInt64(i) << 32 | UInt64(f) }
        func find(_ x: UInt64) -> UInt64 { var x = x; while let p = parent[x], p != x { x = p }; return x }
        func union(_ a: UInt64, _ b: UInt64) {
            let ra = find(a), rb = find(b); if ra == rb { return }
            if ra < rb { parent[rb] = ra } else { parent[ra] = rb }
        }
        for (e, p) in pairs.enumerated() where valid[e] && registered.contains(p.a) && registered.contains(p.b) {
            for (x, y) in p.g.inliers {
                let ka = key(p.a, x), kb = key(p.b, y)
                if parent[ka] == nil { parent[ka] = ka }
                if parent[kb] == nil { parent[kb] = kb }
                union(ka, kb)
            }
        }
        var groups = [UInt64: [(UInt32, UInt32)]]()
        for k in parent.keys { groups[find(k), default: []].append((UInt32(k >> 32), UInt32(k & 0xffffffff))) }
        var out = [[(UInt32, UInt32)]]()
        let maxDistSq = TRACK_CONSISTENCY * TRACK_CONSISTENCY
        for (_, obs) in groups {
            // inconsistent when two features of the same image are farther apart than TRACK_CONSISTENCY
            var perImage = [UInt32: [P2]](), ok = true
            for (img, f) in obs {
                let xy = kp[img]![Int(f)]
                if let prev = perImage[img] {
                    for q in prev where (q.0 - xy.0) * (q.0 - xy.0) + (q.1 - xy.1) * (q.1 - xy.1) > maxDistSq { ok = false; break }
                    if !ok { break }
                }
                perImage[img, default: []].append(xy)
            }
            if !ok || perImage.count < TRACK_MIN_VIEWS || perImage.count > TRACK_MAX_VIEWS { continue }
            out.append(obs.sorted { $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) })
        }
        return out.sorted { $0.count > $1.count }
    }

    // MARK: pipeline

    /// Empty model with the single OPENCV camera (id 1) of the lens.
    static func emptyModel(_ lens: Geom.Lens) -> BA.Model {
        var m = BA.Model(); m.camId = 1; m.camModel = 4; m.w = UInt64(lens.w); m.h = UInt64(lens.h); m.K = lens.K
        return m
    }
    /// Model image with rotation R, zero translation and no observed points.
    static func image(_ id: UInt32, R: M3, kp: [UInt32: [P2]], names: [UInt32: String]) -> BA.Img {
        BA.Img(q: Mat3.rotToQuat(R), t: [0, 0, 0], cam: 1, name: names[id] ?? "\(id)", xy: kp[id]!, pid: [Int64](repeating: -1, count: kp[id]!.count))
    }
    static func countConfigs(_ pairs: [Pair]) -> [Geom.Config: Int] {
        var counts = [Geom.Config: Int](); for p in pairs { counts[p.g.config, default: 0] += 1 }
        return counts
    }

    /// From features, matches and camera (without a known focal length) to a model with rotations and tracks; pairs after verification and calibration
    /// (for saving to the database and for the retriangulation graph).
    /// verified: after pair verification (step progress is tracked by the caller; the log is for humans only).
    /// imu: the phone's motion sensors at the images, when the recording has them: pair rotations checked and fixed (see imuCheck).
    static func front(kp: [UInt32: [P2]], names: [UInt32: String], matches: [(UInt32, UInt32, [(UInt32, UInt32)])], lens: Geom.Lens, log: (String) -> Void,
                      imu: IMU? = nil, verified: () -> Void = {}) throws -> (BA.Model, [Pair], Geom.Lens) {
        var t = Date()
        var pairs = verify(matches.filter { $0.2.count >= MIN_INLIERS }, kp: kp, lens: lens, calibrated: false)
        verified()
        var cfg = countConfigs(pairs)
        log(String(format: "verification: %d pairs: uncalibrated %d, planar/panoramic %d, watermark %d, degenerate %d; %.0f s", pairs.count,
                   cfg[.uncalibrated] ?? 0, cfg[.planarOrPanoramic] ?? 0, cfg[.watermark] ?? 0, cfg[.degenerate] ?? 0, Date().timeIntervalSince(t)))
        t = Date()
        let newLens = calibrate(&pairs, kp: kp, lens: lens, log: log)
        cfg = countConfigs(pairs)
        log(String(format: "after calibration: calibrated %d, planar %d, panoramic %d, degenerate %d, with pose %d; %.0f s",
                   cfg[.calibrated] ?? 0, cfg[.planar] ?? 0, cfg[.panoramic] ?? 0, cfg[.degenerate] ?? 0, pairs.filter { $0.g.R != nil }.count, Date().timeIntervalSince(t)))
        t = Date()
        let (decomposed, failed) = decomposePoses(&pairs, kp: kp, lens: newLens)
        log("pose decomposition for pairs without a pose (from H or F): \(decomposed) succeeded, \(failed) failed")
        let ids = kp.keys.sorted(), nodeOf = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        var edges = [Edge](), edgePair = [Int]()                                // edgePair[e] = index in pairs of edge e
        for (k, p) in pairs.enumerated() {
            guard let R = p.g.R, p.g.inliers.count >= MIN_INLIERS else { continue }
            edges.append(Edge(i: nodeOf[p.a]!, j: nodeOf[p.b]!, R: R, w: Double(p.g.inliers.count))); edgePair.append(k)
        }
        if let imu, let P = phoneToCamera(edges, ids: ids, imu: imu, log: log) {
            let added = gyroVerify(&pairs, kp: kp, lens: newLens, imu: imu, P: P)
            for k in added { let p = pairs[k]; edges.append(Edge(i: nodeOf[p.a]!, j: nodeOf[p.b]!, R: p.g.R!, w: Double(p.g.inliers.count))); edgePair.append(k) }
            log("imu check: pairs verified with the gyroscope's rotation (failed before): \(added.count)")
            let (checked, keep) = imuCheck(edges, ids: ids, imu: imu, P: P, log: log)
            edgePair = edgePair.indices.filter { keep[$0] }.map { edgePair[$0] }; edges = checked.indices.filter { keep[$0] }.map { checked[$0] }
        }
        let (rot, valid) = rotations(ids.count, edges, log: log)
        let registered = Set(ids.enumerated().filter { rot[$0.offset] != nil }.map { $0.element })
        log(String(format: "rotations: %d / %d images in the largest component, edges %d (valid %d); %.0f s", registered.count, ids.count, edges.count, valid.filter { $0 }.count, Date().timeIntervalSince(t)))
        t = Date()
        var pairValid = [Bool](repeating: false, count: pairs.count)
        for (e, k) in edgePair.enumerated() where valid[e] { pairValid[k] = true }
        let trackList = tracks(pairs, valid: pairValid, kp: kp, registered: registered)
        var m = emptyModel(newLens)
        for id in ids where registered.contains(id) { m.images[id] = image(id, R: rot[nodeOf[id]!]!, kp: kp, names: names) }
        for (k, track) in trackList.enumerated() {
            let pid = Int64(k + 1); m.points[pid] = BA.Pt(X: [0, 0, 0], rgb: [0, 0, 0], err: 0, track: track)
            for (img, f) in track { m.images[img]!.pid[Int(f)] = pid }
        }
        m.frames = BA.framesData(m)
        log(String(format: "tracks: %d with %d observations; %.0f s", trackList.count, trackList.reduce(0) { $0 + $1.count }, Date().timeIntervalSince(t)))
        return (m, pairs, newLens)
    }

    /// Rotations only, from the database's existing geometries (after COLMAP's view_graph_calibrator) -> <output>: a check of rotation averaging
    /// on the same edges as global_mapper (pairs without a pose get one from H or F as in MaybeDecomposeRelativePoses).
    static func rotDB(db path: String, out: String) throws {
        let t0 = Date()
        func log(_ s: String) { print("\(s); \(Int(Date().timeIntervalSince(t0))) s") }
        let d = try Match.DB(path)
        let (kp, names) = try d.keypoints(), cam = try d.camera()
        let lens = Geom.Lens(K: cam.params, w: Double(cam.w), h: Double(cam.h))
        var pairs = try d.geometries().filter { $0.g.inliers.count >= MIN_INLIERS && $0.g.config != .undefined && $0.g.config != .degenerate }
        let (decomposed, failed) = decomposePoses(&pairs, kp: kp, lens: lens)
        log("pairs \(pairs.count), with pose in database \(pairs.count - decomposed - failed), decomposed \(decomposed) (failed \(failed)), focal length \(Int(lens.f)) px")
        let ids = kp.keys.sorted(), nodeOf = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        var edges = [Edge]()
        for p in pairs {
            guard let R = p.g.R, p.g.config != .watermark, p.g.config != .multiple else { continue }
            edges.append(Edge(i: nodeOf[p.a]!, j: nodeOf[p.b]!, R: R, w: Double(p.g.inliers.count)))
        }
        let (rot, valid) = rotations(ids.count, edges, log: log)
        log("rotations: \(rot.filter { $0 != nil }.count) / \(ids.count) images, edges \(edges.count) (valid \(valid.filter { $0 }.count))")
        var m = emptyModel(lens)
        for id in ids { if let R = rot[nodeOf[id]!] { m.images[id] = image(id, R: R, kp: kp, names: names) } }
        m.frames = BA.framesData(m)
        try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
        try BA.save(m, out, rigs: nil)
        print(String(format: "DONE: %d images; %.1f s", m.images.count, Date().timeIntervalSince(t0)))
    }

    /// The full mapper on a database with features and matches (`Memorooms mapper <database> <output>`): verification -> database, calibration,
    /// rotations, tracks -> <output>/rot; global positions, BA, retriangulation -> <output>/model.
    static func run(db path: String, out: String, f0: Double? = nil) throws {
        let t0 = Date(), fm = FileManager.default
        func log(_ s: String) { print("\(s); \(Int(Date().timeIntervalSince(t0))) s") }
        let d = try Match.DB(path)
        let (kp, names) = try d.keypoints(), cam = try d.camera()
        var lens = Geom.Lens(K: cam.params, w: Double(cam.w), h: Double(cam.h))
        if let f0 { lens.K[0] = f0; lens.K[1] = f0 }
        lens.K[4] = 0; lens.K[5] = 0; lens.K[6] = 0; lens.K[7] = 0
        let matches = try d.matches()
        log("images \(kp.count), pairs with matches \(matches.count), initial focal length \(Int(lens.f)) px")
        let (m, pairs, newLens) = try front(kp: kp, names: names, matches: matches, lens: lens, log: log)
        try d.writeGeometries(pairs); try d.updateCamera(newLens)
        try fm.createDirectory(atPath: "\(out)/rot", withIntermediateDirectories: true)
        try BA.save(m, "\(out)/rot", rigs: nil)
        var model = m
        log("global positions"); try GP.solve(&model); GP.postFilter(&model)
        log("bundle adjustment"); try BA.iterative(&model)
        log("retriangulation")
        let graph = Tri.Graph(model: model, matches: pairs.filter { $0.g.config != .degenerate && $0.g.config != .undefined }.map { (Match.DB.pairId($0.a, $0.b), $0.a, $0.b, $0.g.inliers) })
        try Tri.run(&model, graph: graph)
        try BA.save(model, "\(out)/model", rigs: nil)
        print(String(format: "DONE: %d images, %d points, lens %@; %.0f s", model.images.count, model.points.count, model.K.map { String(format: "%.4g", $0) }.joined(separator: " "), Date().timeIntervalSince(t0)))
    }

    // MARK: checks

    static func test() throws {
        var g = SplitMix(33), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("FAILED: \(what)") }; ok += 1; print("  ok: \(what)") }
        func u() -> Double { Double(g.next() >> 11) / Double(1 << 53) }
        func randRot(_ deg: Double) -> M3 { let a = Mat3.unit((2 * u() - 1, 2 * u() - 1, 2 * u() - 1)), s = deg * .pi / 180 * (deg > 20 ? u() : 1); return expRot((a.0 * s, a.1 * s, a.2 * s)) }
        // 1. rotation averaging: 80 cameras, edges i..i+6 with 0.5° noise, 15 % of edges wrong (random rotation 20–180°)
        let n = 80, truth = (0..<n).map { _ in randRot(180) }
        var edges = [Edge](), isBad = [Bool]()
        for i in 0..<n { for j in (i + 1)..<min(n, i + 7) {
            let bad = u() < 0.15, Rji = Mat3.mul(truth[j], Mat3.tr(truth[i]))
            edges.append(Edge(i: i, j: j, R: bad ? Mat3.mul(randRot(180), Rji) : Mat3.mul(randRot(0.5), Rji), w: Double(50 + Int(u() * 100)))); isBad.append(bad) } }
        var logs = [String]()
        let (rot, valid) = rotations(n, edges, log: { logs.append($0) })
        try expect(rot.allSatisfy { $0 != nil }, "rotation averaging: registered \(rot.filter { $0 != nil }.count) / \(n) cameras")
        // error vs. ground truth after aligning the gauge (R_est = R_true · G, G = chordal mean)
        var S = [Double](repeating: 0, count: 9)
        for i in 0..<n { let M = Mat3.mul(Mat3.tr(truth[i]), rot[i]!); for k in 0..<9 { S[k] += M[k] } }
        let (U, _, V) = Mat3.svd3(S), G = Mat3.mul(U, Mat3.tr(V))
        var worst = 0.0, sum = 0.0
        for i in 0..<n { let e = angleDeg(Mat3.mul(truth[i], G), rot[i]!); worst = max(worst, e); sum += e }
        try expect(sum / Double(n) < 0.3 && worst < 0.8, String(format: "rotation averaging: mean error %.3f°, max %.3f° (edge noise 0.5°, 15 %% wrong)", sum / Double(n), worst))
        // wrong edges with true error > 12° must be dropped, good ones (0.5°) kept (wrong ones near the 10° threshold may or may not be dropped)
        func trueErr(_ e: Int) -> Double { angleDeg(Mat3.mul(truth[edges[e].j], Mat3.tr(truth[edges[e].i])), edges[e].R) }
        let badKept = (0..<edges.count).filter { isBad[$0] && valid[$0] && trueErr($0) > 12 }.count, goodDropped = (0..<edges.count).filter { !isBad[$0] && !valid[$0] }.count
        try expect(badKept == 0 && goodDropped == 0, "edge filter > \(Int(MAX_ROT_ERR_DEG))°: wrong (> 12°) kept \(badKept) / \(isBad.filter { $0 }.count), good dropped \(goodDropped)")
        // 2. two components: the larger (60) stays, the smaller (20) does not
        var e2 = edges.filter { $0.j < 60 }; for i in 60..<n { for j in (i + 1)..<min(n, i + 4) { e2.append(Edge(i: i, j: j, R: Mat3.mul(truth[j], Mat3.tr(truth[i])), w: 10)) } }
        let (rot2, _) = rotations(n, e2, log: { _ in })
        try expect((0..<60).allSatisfy { rot2[$0] != nil } && (60..<n).allSatisfy { rot2[$0] == nil }, "components: 60 registered, 20 skipped")
        // 3. focal length calibration (Fetzer): f = 900, cx 640, cy 480; F from true poses; start 500
        let f = 900.0, cx = 640.0, cy = 480.0, Kt = Geom.K(f, f, cx, cy), Kti = Geom.Kinv(f, f, cx, cy)
        var pairs = [Pair]()
        for k in 0..<60 {
            let R = randRot(40), t = Mat3.unit((2 * u() - 1, 2 * u() - 1, 2 * u() - 1))
            let F = Mat3.mul(Mat3.mul(Mat3.tr(Kti), Mat3.mul(Mat3.crossMat(t), R)), Kti)
            var tvg = Geom.TwoViewGeometry(); tvg.config = .uncalibrated; tvg.F = F
            pairs.append(Pair(a: UInt32(k), b: UInt32(k + 1), matches: [], g: tvg))
        }
        _ = Kt
        let (fc, errs) = calibrateFocal(pairs, f0: 500, cx: cx, cy: cy)
        try expect(abs(fc - f) < 0.01 * f && errs.values.allSatisfy { $0 < 1e-6 }, String(format: "focal length from F (Fetzer): %.1f px (truth %.0f, start 500), max pair error %.1e", fc, f, errs.values.max() ?? 0))
        // 4. tracks: 5 images, features 0..9 on each; pairs link feature k of image a with feature k of image b
        var kp = [UInt32: [P2]](); for i in 0..<5 { kp[UInt32(i)] = (0..<10).map { (Double($0) * 50, Double(i)) } }
        func pair(_ a: Int, _ b: Int, _ m: [(Int, Int)]) -> Pair { var t = Geom.TwoViewGeometry(); t.config = .calibrated; t.inliers = m.map { (UInt32($0.0), UInt32($0.1)) }; return Pair(a: UInt32(a), b: UInt32(b), matches: [], g: t) }
        let tp = [pair(0, 1, [(0, 0), (1, 1), (2, 2), (3, 3)]), pair(1, 2, [(0, 0), (1, 1), (3, 5)]), pair(2, 3, [(0, 0), (5, 3)]), pair(0, 4, [(0, 0), (2, 2)]), pair(3, 4, [(3, 4)])]
        // track 0: images 0,1,2,3,4 (5 views); track 1: 0,1,2 (3); track 2: 0,1,4 (3); track 3: 0:3,1:3,2:5,3:3,4:4 -> features 3 and 4 in image 4? no: 3:3 and 4:4 are different images -> 5 views
        var tr = tracks(tp, valid: [Bool](repeating: true, count: tp.count), kp: kp, registered: [0, 1, 2, 3, 4])
        try expect(tr.count == 4 && tr[0].count == 5 && tr[1].count == 5 && tr[2].count == 3 && tr[3].count == 3, "tracks: \(tr.map { $0.count }) (expected [5, 5, 3, 3])")
        // inconsistent track: image 1 feature 1 and feature 9 (400 px) in the same track -> rejected; unregistered pair (image 5) skipped
        var kp2 = kp; kp2[5] = kp[0]
        var tq = tp; tq.append(pair(2, 1, [(1, 9)])); tq.append(pair(0, 5, [(2, 2), (0, 0)]))
        tr = tracks(tq, valid: [Bool](repeating: true, count: tq.count), kp: kp2, registered: [0, 1, 2, 3, 4])
        try expect(tr.count == 3 && tr.map { $0.count } == [5, 5, 3], "tracks: inconsistent rejected, unregistered image skipped: \(tr.map { $0.count })")
        tr = tracks(tq, valid: tq.indices.map { $0 != 5 }, kp: kp2, registered: [0, 1, 2, 3, 4, 5])
        try expect(tr.count == 4 && tr[2].count == 4, "tracks: invalid pair skipped, image 5 included: \(tr.map { $0.count })")
        print("mapper checks: \(ok) ok")
    }
}
