// Two-view geometry (counterpart of COLMAP's geometric_verifier): for an image pair with matches, the fundamental matrix F
// (7-point in RANSAC, 8-point in local optimization), homography H (DLT), and for a known camera the matrix E (8-point on
// rays); LO-RANSAC with random sampling and an M-estimator measure (sum of truncated residuals), configuration choice (calibrated,
// uncalibrated, planar/panoramic, watermark, degenerate) with COLMAP's thresholds (estimators/two_view_geometry.cc), relative
// pose from E (decomposition + cheirality) or from H (Malis-Vargas decomposition). 3×3 algebra and Jacobi eigendecompositions instead of LAPACK.
import Foundation

enum Geom {
    typealias M3 = [Double]                                                   // 3×3 row-major
    typealias V3 = (Double, Double, Double)
    typealias P2 = (Double, Double)

    // MARK: algebra

    static let I3: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    static func mul(_ a: M3, _ b: M3) -> M3 {
        var c = [Double](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j] } }
        return c
    }
    static func tr(_ a: M3) -> M3 { [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]] }
    static func mulv(_ a: M3, _ v: V3) -> V3 { (a[0] * v.0 + a[1] * v.1 + a[2] * v.2, a[3] * v.0 + a[4] * v.1 + a[5] * v.2, a[6] * v.0 + a[7] * v.1 + a[8] * v.2) }
    static func det(_ a: M3) -> Double { a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]) }
    static func scale(_ a: M3, _ s: Double) -> M3 { a.map { $0 * s } }
    static func dot(_ a: V3, _ b: V3) -> Double { a.0 * b.0 + a.1 * b.1 + a.2 * b.2 }
    static func cross(_ a: V3, _ b: V3) -> V3 { (a.1 * b.2 - a.2 * b.1, a.2 * b.0 - a.0 * b.2, a.0 * b.1 - a.1 * b.0) }
    static func norm(_ a: V3) -> Double { dot(a, a).squareRoot() }
    static func unit(_ a: V3) -> V3 { let n = norm(a); return n > 0 ? (a.0 / n, a.1 / n, a.2 / n) : a }
    static func sub(_ a: V3, _ b: V3) -> V3 { (a.0 - b.0, a.1 - b.1, a.2 - b.2) }
    static func add(_ a: V3, _ b: V3) -> V3 { (a.0 + b.0, a.1 + b.1, a.2 + b.2) }
    static func smul(_ a: V3, _ s: Double) -> V3 { (a.0 * s, a.1 * s, a.2 * s) }
    static func crossMat(_ t: V3) -> M3 { [0, -t.2, t.1, t.2, 0, -t.0, -t.1, t.0, 0] }
    /// Calibration matrix [f, 0, cx; 0, f, cy; 0, 0, 1].
    static func K(_ fx: Double, _ fy: Double, _ cx: Double, _ cy: Double) -> M3 { [fx, 0, cx, 0, fy, cy, 0, 0, 1] }
    static func Kinv(_ fx: Double, _ fy: Double, _ cx: Double, _ cy: Double) -> M3 { [1 / fx, 0, -cx / fx, 0, 1 / fy, -cy / fy, 0, 0, 1] }
    /// acos with the argument clamped to [-1, 1] (guards against rounding just outside the domain).
    @inline(__always) static func acosClamped(_ x: Double) -> Double { acos(min(1, max(-1, x))) }

    /// Eigendecomposition of a symmetric n×n matrix (cyclic Jacobi; A row-major): values ascending, vectors in columns (vecs[n * i + k] = i-th
    /// component of the k-th vector).
    static func symEig(_ A0: [Double], _ n: Int) -> (vals: [Double], vecs: [Double]) {
        var A = A0, V = [Double](repeating: 0, count: n * n)
        for i in 0..<n { V[n * i + i] = 1 }
        for _ in 0..<60 {
            var offDiagSq = 0.0, diagSq = 0.0
            for p in 0..<n { diagSq += A[n * p + p] * A[n * p + p]; for q in (p + 1)..<n { offDiagSq += A[n * p + q] * A[n * p + q] } }
            if offDiagSq <= 1e-30 * max(diagSq, 1e-300) { break }
            // Jacobi rotation (c, s) in the (p, q) plane that zeroes A[p][q]; applied to columns, rows and the eigenvectors
            for p in 0..<n { for q in (p + 1)..<n where A[n * p + q] != 0 {
                let theta = (A[n * q + q] - A[n * p + p]) / (2 * A[n * p + q])
                let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot()), c = 1 / (t * t + 1).squareRoot(), s = t * c
                for k in 0..<n { let akp = A[n * k + p], akq = A[n * k + q]; A[n * k + p] = c * akp - s * akq; A[n * k + q] = s * akp + c * akq }
                for k in 0..<n { let apk = A[n * p + k], aqk = A[n * q + k]; A[n * p + k] = c * apk - s * aqk; A[n * q + k] = s * apk + c * aqk }
                for k in 0..<n { let vkp = V[n * k + p], vkq = V[n * k + q]; V[n * k + p] = c * vkp - s * vkq; V[n * k + q] = s * vkp + c * vkq }
            } }
        }
        let order = (0..<n).sorted { A[n * $0 + $0] < A[n * $1 + $1] }
        var vals = [Double](repeating: 0, count: n), vecs = [Double](repeating: 0, count: n * n)
        for (k, j) in order.enumerated() { vals[k] = A[n * j + j]; for i in 0..<n { vecs[n * i + k] = V[n * i + j] } }
        return (vals, vecs)
    }

    /// SVD 3×3: A = U diag(s) Vᵀ, s descending; from the eigendecomposition of AᵀA, U from A V / s (third column from the cross product when s₃ ≈ 0).
    static func svd3(_ A: M3) -> (U: M3, s: [Double], V: M3) {
        let AtA = mul(tr(A), A), e = symEig(AtA, 3)
        var V = [Double](repeating: 0, count: 9), s = [Double](repeating: 0, count: 3)
        for k in 0..<3 { let j = 2 - k; s[k] = max(e.vals[j], 0).squareRoot(); for i in 0..<3 { V[3 * i + k] = e.vecs[3 * i + j] } }
        var U = [Double](repeating: 0, count: 9)
        var cols = [V3]()
        for k in 0..<3 {
            let v = (V[k], V[3 + k], V[6 + k]), Av = mulv(A, v)
            if k == 2 {                                                       // third column from the cross product (s₃ can be ~0: E, F)
                var u = unit(cross(cols[0], cols[1]))
                if s[2] > 1e-6 * s[0] && dot(u, Av) < 0 { u = smul(u, -1) }
                cols.append(u)
            } else if s[k] > 1e-9 * max(s[0], 1e-300) {
                cols.append(smul(Av, 1 / s[k]))
            } else if k == 1 {                                                // s₂ ≈ 0: any unit vector orthogonal to the first column
                let helper: V3 = abs(cols[0].0) < 0.9 ? (1, 0, 0) : (0, 1, 0)
                cols.append(unit(cross(cols[0], helper)))
            } else {
                cols.append(unit((1, 0, 0)))
            }
        }
        for k in 0..<3 { U[k] = cols[k].0; U[3 + k] = cols[k].1; U[6 + k] = cols[k].2 }
        return (U, s, V)
    }

    /// The k smallest eigenvectors of AᵀA for A with rows `rows` (DLT: null space).
    static func nullSpace(_ rows: [[Double]], _ n: Int, k: Int) -> [[Double]] {
        var AtA = [Double](repeating: 0, count: n * n)
        for r in rows { for i in 0..<n { for j in i..<n { AtA[n * i + j] += r[i] * r[j] } } }
        for i in 0..<n { for j in 0..<i { AtA[n * i + j] = AtA[n * j + i] } }
        let e = symEig(AtA, n)
        return (0..<k).map { c in (0..<n).map { e.vecs[n * $0 + c] } }
    }

    /// Real roots of x³ + c2 x² + c1 x + c0 (like FindCubicPolynomialRoots, with one Newton iteration).
    static func cubicRoots(_ c2: Double, _ c1: Double, _ c0: Double) -> [Double] {
        // Cardano: substitute x = t - c2/3 to get the depressed cubic t³ + a t + b = 0; c is its discriminant
        let shift = c2 / 3, a = c1 - c2 * shift
        var b = (2 * c2 * c2 * c2 - 9 * c2 * c1) / 27 + c0, c = b * b / 4 + a * a * a / 27
        var real = [Double]()
        if c > 0 {                                                            // one real root
            c = c.squareRoot(); b *= -0.5; real = [cbrt(b + c) + cbrt(b - c) - shift]
        } else {                                                              // three real roots (trigonometric form)
            c = 3 * b / (2 * a) * (-3 / a).squareRoot()
            let amplitude = 2 * (-a / 3).squareRoot(), angle = acosClamped(c) / 3
            real = [amplitude * cos(angle) - shift, amplitude * cos(angle - 2 * .pi / 3) - shift, amplitude * cos(angle - 4 * .pi / 3) - shift]
        }
        // polish each root with one Newton step
        return real.map { x in
            let x2 = x * x
            let derivative = 3 * x2 + 2 * c2 * x + c1
            return derivative != 0 ? x - (x2 * x + c2 * x2 + c1 * x + c0) / derivative : x
        }
    }

    /// Squared Sampson error of a pair (x1, x2) for F (x2ᵀ F x1); max when the denominator is zero.
    @inline(__always) static func sampsonSq(_ x1: V3, _ x2: V3, _ F: M3) -> Double {
        let line2 = mulv(F, x1), num = dot(x2, line2)                       // epipolar line of x1 in image 2
        // first two components of Fᵀ x2 (epipolar line of x2 in image 1)
        let line1x = x2.0 * F[0] + x2.1 * F[3] + x2.2 * F[6], line1y = x2.0 * F[1] + x2.1 * F[4] + x2.2 * F[7]
        let den = line1x * line1x + line1y * line1y + line2.0 * line2.0 + line2.1 * line2.1
        return den == 0 ? .greatestFiniteMagnitude : num * num / den
    }

    /// Hartley normalization: centroid at 0, mean distance √2; returns the points and matrix T (p' = T p).
    static func normalize(_ p: [P2]) -> ([P2], M3) {
        let n = Double(p.count); var cx = 0.0, cy = 0.0
        for q in p { cx += q.0; cy += q.1 }
        cx /= n; cy /= n
        var rms = 0.0
        for q in p { rms += (q.0 - cx) * (q.0 - cx) + (q.1 - cy) * (q.1 - cy) }
        rms = (rms / n).squareRoot()
        let scale = rms > 0 ? 2.0.squareRoot() / rms : 1
        return (p.map { (scale * ($0.0 - cx), scale * ($0.1 - cy)) }, [scale, 0, -scale * cx, 0, scale, -scale * cy, 0, 0, 1])
    }

    // MARK: estimators

    /// 7-point F (like FundamentalMatrixSevenPointEstimator): 2-dimensional null space, det(λ f1 + f2) = 0.
    static func f7(_ p1: [P2], _ p2: [P2]) -> [M3] {
        // constraints: e indexed column-major (F(r, c) = e[3c + r]), row i: x1 ⊗ x2h
        var rows = [[Double]]()
        for i in 0..<7 { let (x1, y1) = p1[i], (x2, y2) = p2[i]; rows.append([x1 * x2, x1 * y2, x1, y1 * x2, y1 * y2, y1, x2, y2, 1]) }
        let nullVecs = nullSpace(rows, 9, k: 2)
        var f1 = nullVecs[0]; let f2 = nullVecs[1]
        for k in 0..<9 { f1[k] -= f2[k] }
        // det(λ f1 + f2) = c0 λ³ + c1 λ² + c2 λ + c3, expanded with the 2×2 minors of rows 1-2 of f1 (f1Minor*) and f2 (f2Minor*)
        let f1Minor0 = f1[4] * f1[8] - f1[5] * f1[7], f1Minor1 = f1[3] * f1[8] - f1[5] * f1[6], f1Minor2 = f1[3] * f1[7] - f1[4] * f1[6]
        let f2Minor0 = f2[4] * f2[8] - f2[5] * f2[7], f2Minor1 = f2[3] * f2[8] - f2[5] * f2[6], f2Minor2 = f2[3] * f2[7] - f2[4] * f2[6]
        let c0 = f1[0] * f1Minor0 - f1[1] * f1Minor1 + f1[2] * f1Minor2
        if abs(c0) < 1e-16 { return [] }
        let c1 = f2[0] * f1Minor0 - f2[1] * f1Minor1 + f2[2] * f1Minor2 - f2[3] * (f1[1] * f1[8] - f1[2] * f1[7]) + f2[4] * (f1[0] * f1[8] - f1[2] * f1[6])
            - f2[5] * (f1[0] * f1[7] - f1[1] * f1[6]) + f2[6] * (f1[1] * f1[5] - f1[2] * f1[4]) - f2[7] * (f1[0] * f1[5] - f1[2] * f1[3]) + f2[8] * (f1[0] * f1[4] - f1[1] * f1[3])
        let c2 = f1[0] * f2Minor0 - f1[1] * f2Minor1 + f1[2] * f2Minor2 - f1[3] * (f2[1] * f2[8] - f2[2] * f2[7]) + f1[4] * (f2[0] * f2[8] - f2[2] * f2[6])
            - f1[5] * (f2[0] * f2[7] - f2[1] * f2[6]) + f1[6] * (f2[1] * f2[5] - f2[2] * f2[4]) - f1[7] * (f2[0] * f2[5] - f2[2] * f2[3]) + f1[8] * (f2[0] * f2[4] - f2[1] * f2[3])
        let c3 = f2[0] * f2Minor0 - f2[1] * f2Minor1 + f2[2] * f2Minor2
        return cubicRoots(c1 / c0, c2 / c0, c3 / c0).map { lambda in
            let f = (0..<9).map { f1[$0] * lambda + f2[$0] }, norm = f.reduce(0) { $0 + $1 * $1 }.squareRoot()
            return [f[0], f[3], f[6], f[1], f[4], f[7], f[2], f[5], f[8]].map { $0 / norm }   // column-major -> row-major
        }
    }

    /// 8-point F (normalized, rank 2) for n >= 8 points.
    static func f8(_ p1: [P2], _ p2: [P2]) -> [M3] {
        let (n1, T1) = normalize(p1), (n2, T2) = normalize(p2)
        var rows = [[Double]]()
        for i in 0..<p1.count { let (x1, y1) = n1[i], (x2, y2) = n2[i]; rows.append([x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, 1]) }
        let fNormalized = nullSpace(rows, 9, k: 1)[0]
        let (U, s, V) = svd3(fNormalized)
        let F = mul(mul(U, [s[0], 0, 0, 0, s[1], 0, 0, 0, 0]), tr(V))      // enforce rank 2 (s₃ = 0)
        return [mul(mul(tr(T2), F), T1)]                                      // undo the normalization
    }

    /// DLT homography (like HomographyMatrixEstimator): for 4 points rejects collinear triples; |det H| < 1e-8 is rejected.
    static func hDLT(_ p1: [P2], _ p2: [P2]) -> [M3] {
        func collinear(_ p: [P2]) -> Bool {
            func tripleCollinear(_ i: Int, _ j: Int, _ k: Int) -> Bool {
                let d1 = (p[j].0 - p[i].0, p[j].1 - p[i].1), d2 = (p[k].0 - p[i].0, p[k].1 - p[i].1)
                let lenSqProduct = (d1.0 * d1.0 + d1.1 * d1.1) * (d2.0 * d2.0 + d2.1 * d2.1), cross = d1.0 * d2.1 - d1.1 * d2.0
                return lenSqProduct == 0 || cross * cross <= 1e-24 * lenSqProduct   // sin² of the angle between d1 and d2 ≈ 0
            }
            return tripleCollinear(0, 1, 2) || tripleCollinear(0, 1, 3) || tripleCollinear(0, 2, 3) || tripleCollinear(1, 2, 3)
        }
        if p1.count == 4 && (collinear(p1) || collinear(p2)) { return [] }
        var rows = [[Double]]()
        for i in 0..<p1.count {
            let (x1, y1) = p1[i], (x2, y2) = p2[i]
            rows.append([x1, y1, 1, 0, 0, 0, -x2 * x1, -x2 * y1, -x2]); rows.append([0, 0, 0, x1, y1, 1, -y2 * x1, -y2 * y1, -y2])
        }
        let H = nullSpace(rows, 9, k: 1)[0]
        let normSq = H.reduce(0) { $0 + $1 * $1 }
        if abs(det(H)) < 1e-8 * pow(normSq, 1.5) { return [] }               // scale of H is arbitrary: relative to norm³
        return [H]
    }
    /// Squared transfer error p2 - H p1 (like HomographyMatrixEstimator::Residuals).
    @inline(__always) static func hResidual(_ p1: P2, _ p2: P2, _ H: M3) -> Double {
        let w = H[6] * p1.0 + H[7] * p1.1 + H[8], invW = 1 / w
        let dx = p2.0 - (H[0] * p1.0 + H[1] * p1.1 + H[2]) * invW, dy = p2.1 - (H[3] * p1.0 + H[4] * p1.1 + H[5]) * invW
        return dx * dx + dy * dy
    }

    /// 8-point E on rays (like EssentialMatrixEightPointEstimator): rank 2 (s₃ = 0).
    static func e8(_ r1: [V3], _ r2: [V3]) -> [M3] {
        var rows = [[Double]]()
        for i in 0..<r1.count {
            let a = r1[i], b = r2[i]                                          // row = b ⊗ a (constraint bᵀ E a = 0)
            rows.append([b.0 * a.0, b.0 * a.1, b.0 * a.2, b.1 * a.0, b.1 * a.1, b.1 * a.2, b.2 * a.0, b.2 * a.1, b.2 * a.2])
        }
        let eVec = nullSpace(rows, 9, k: 1)[0], (U, s, V) = svd3(eVec)
        return [mul(mul(U, [s[0], 0, 0, 0, s[1], 0, 0, 0, 0]), tr(V))]
    }

    // MARK: LO-RANSAC (optim/loransac.h with RandomSampler and MEstimatorSupportMeasurer)

    struct RansacOpts { var maxError = 4.0, confidence = 0.999, minInlierRatio = 0.25, dynMult = 3.0; var minTrials = 100, maxTrials = 10000 }
    struct Report<M> { var model: M? = nil; var numInliers = 0; var score = Double.greatestFiniteMagnitude; var mask = [Bool](); var trials = 0; var success: Bool { model != nil } }

    /// Number of trials so that a sample of k inliers is drawn with probability conf (× mult), given numInliers of n.
    static func numTrials(_ numInliers: Int, _ n: Int, _ k: Int, _ conf: Double, _ mult: Double) -> Int {
        var pAllInliers = 1.0
        for i in 0..<k { pAllInliers *= Double(numInliers - i) / Double(n - i) }
        let pSomeOutlier = 1 - pAllInliers
        if pSomeOutlier <= 0 { return 1 }
        if pSomeOutlier >= 1 { return .max }
        return Int(min(ceil(log(1 - conf) / log(pSomeOutlier) * mult), 1e9))
    }

    /// LO-RANSAC: minimal samples of minSamples (random, without repetition), a result is better when the sum of truncated residuals is smaller;
    /// on improvement up to 10 local optimization steps on the inliers (local estimator, >= localMin samples); stops when trials >=
    /// the dynamic count (from the inlier ratio) and >= minTrials. estimate/local return 0..n models, residuals - squared errors.
    static func loransac<M>(_ n: Int, minSamples: Int, localMin: Int, opts: RansacOpts, seed: UInt64,
                            estimate: ([Int]) -> [M], residuals: (M) -> [Double], local: ([Int]) -> [M]) -> Report<M> {
        var best = Report<M>()
        if n < minSamples { return best }
        let maxRes = opts.maxError * opts.maxError
        let maxTrials = min(opts.maxTrials, numTrials(Int(opts.minInlierRatio * 100000), 100000, minSamples, opts.confidence, opts.dynMult))
        var dynamicTrials = maxTrials, rng = SplitMix(seed), trial = 0, stop = false
        while trial < maxTrials && !stop {
            let trialIndex = trial; trial += 1
            let sample = rng.distinct(n, minSamples)
            for m in estimate(sample) {
                let res = residuals(m)
                let sampleSupport = support(res, maxRes)
                if !(sampleSupport.score < best.score) { continue }
                let refined = localSteps(m, res, sampleSupport, n: n, minSamples: minSamples, localMin: localMin, maxRes: maxRes, residuals: residuals, local: local)
                if refined.support.score < best.score {
                    best.model = refined.model; best.numInliers = refined.support.numInliers; best.score = refined.support.score
                    dynamicTrials = numTrials(best.numInliers, n, minSamples, opts.confidence, opts.dynMult)
                }
                if trialIndex >= dynamicTrials && trialIndex >= opts.minTrials { stop = true; break }
            }
        }
        best.trials = trial
        guard let m = best.model, best.numInliers >= minSamples else { best.model = nil; return best }
        best.mask = residuals(m).map { $0 <= maxRes }
        return best
    }
    /// Local optimization (up to 10 steps of the local estimator on the inliers; a step is kept only if support improves).
    static func localSteps<M>(_ m: M, _ res0: [Double], _ initial: Support, n: Int, minSamples: Int, localMin: Int, maxRes: Double,
                              residuals: (M) -> [Double], local: ([Int]) -> [M]) -> (model: M, support: Support) {
        var bestSupport = initial, bestModel = m, res = res0
        if initial.numInliers > minSamples && initial.numInliers >= localMin {
            for _ in 0..<10 {
                let inliers = (0..<n).filter { res[$0] <= maxRes }
                if inliers.count < localMin { break }
                var improved = false, bestRes = res
                for candidate in local(inliers) {
                    let r = residuals(candidate), s = support(r, maxRes)
                    if s.score < bestSupport.score { bestSupport = s; bestModel = candidate; improved = true; bestRes = r }
                }
                if !improved { break }
                res = bestRes
            }
        }
        return (bestModel, bestSupport)
    }
    /// Finishes LO-RANSAC after sampling on the GPU (Ransac.swift): local optimization of the best model and the inlier mask.
    static func localOpt(_ raw: Ransac.Raw, n: Int, minSamples: Int, localMin: Int, opts: RansacOpts,
                         residuals: (M3) -> [Double], local: ([Int]) -> [M3]) -> Report<M3> {
        var best = Report<M3>(); best.trials = raw.trials
        guard let m = raw.model, n >= minSamples else { return best }
        let maxRes = opts.maxError * opts.maxError, res = residuals(m)
        let refined = localSteps(m, res, support(res, maxRes), n: n, minSamples: minSamples, localMin: localMin, maxRes: maxRes, residuals: residuals, local: local)
        guard refined.support.numInliers >= minSamples else { return best }
        best.model = refined.model; best.numInliers = refined.support.numInliers; best.score = refined.support.score
        best.mask = residuals(refined.model).map { $0 <= maxRes }
        return best
    }
    /// Inlier count and M-estimator score (sum of residuals truncated at maxRes; lower is better).
    typealias Support = (numInliers: Int, score: Double)
    @inline(__always) static func support(_ r: [Double], _ maxRes: Double) -> Support {
        var numInliers = 0, score = 0.0
        for v in r { if v <= maxRes { numInliers += 1; score += v } else { score += maxRes } }
        return (numInliers, score)
    }

    /// F from LO-RANSAC (7-point, 8-point locally; like EstimateFundamentalMatrix without Sampson refinement).
    static func ransacF(_ p1: [P2], _ p2: [P2], _ o: RansacOpts, seed: UInt64) -> Report<M3> {
        let h1 = p1.map { ($0.0, $0.1, 1.0) }, h2 = p2.map { ($0.0, $0.1, 1.0) }
        return loransac(p1.count, minSamples: 7, localMin: 8, opts: o, seed: seed,
                        estimate: { s in f7(s.map { p1[$0] }, s.map { p2[$0] }) },
                        residuals: { F in (0..<p1.count).map { sampsonSq(h1[$0], h2[$0], F) } },
                        local: { s in f8(s.map { p1[$0] }, s.map { p2[$0] }) })
    }
    static func ransacH(_ p1: [P2], _ p2: [P2], _ o: RansacOpts, seed: UInt64) -> Report<M3> {
        loransac(p1.count, minSamples: 4, localMin: 4, opts: o, seed: seed,
                 estimate: { s in hDLT(s.map { p1[$0] }, s.map { p2[$0] }) },
                 residuals: { H in (0..<p1.count).map { hResidual(p1[$0], p2[$0], H) } },
                 local: { s in hDLT(s.map { p1[$0] }, s.map { p2[$0] }) })
    }
    /// E from LO-RANSAC on rays (8-point; COLMAP: 5-point); Sampson residuals in ray units × f (≈ pixels).
    static func ransacE(_ r1: [V3], _ r2: [V3], f: Double, _ o: RansacOpts, seed: UInt64) -> Report<M3> {
        var op = o; op.maxError = o.maxError / f
        return loransac(r1.count, minSamples: 8, localMin: 8, opts: op, seed: seed,
                        estimate: { s in e8(s.map { r1[$0] }, s.map { r2[$0] }) },
                        residuals: { E in (0..<r1.count).map { sampsonSq(r1[$0], r2[$0], E) } },
                        local: { s in e8(s.map { r1[$0] }, s.map { r2[$0] }) })
    }

    // MARK: relative poses

    /// Decomposes E into (R1, R2, t) like DecomposeEssentialMatrix.
    static func decomposeE(_ E: M3) -> (M3, M3, V3) {
        var (U, _, V) = svd3(E); var Vt = tr(V)
        if det(U) < 0 { U = scale(U, -1) }
        if det(Vt) < 0 { Vt = scale(Vt, -1) }
        let W: M3 = [0, 1, 0, -1, 0, 0, 0, 0, 1]
        return (mul(mul(U, W), Vt), mul(mul(U, tr(W)), Vt), unit((U[2], U[5], U[8])))
    }
    /// Indices of rays in front of both cameras (like CheckCheirality, unit rays).
    static func cheirality(_ R: M3, _ t: V3, _ r1: [V3], _ r2: [V3]) -> [Int] {
        var inFront = [Int]()
        for i in 0..<r1.count {
            // closest points of the two rays: both depths (up to a common positive factor) must be positive
            let r1in2 = mulv(R, r1[i]), a = -dot(r1in2, r2[i]), b1 = -dot(r1in2, t), b2 = dot(r2[i], t)
            if b1 - a * b2 > 0 && b2 - a * b1 > 0 { inFront.append(i) }
        }
        return inFront
    }
    /// Pose (R, t) from E and the inlier rays: of the four candidates, the one with the most points in front of the cameras.
    static func poseFromE(_ E: M3, _ r1: [V3], _ r2: [V3]) -> (R: M3, t: V3, valid: [Int]) {
        let (R1, R2, t) = decomposeE(E)
        var best: (R: M3, t: V3, valid: [Int]) = (R1, t, [])
        for (R, tCandidate) in [(R1, t), (R2, t), (R1, smul(t, -1)), (R2, smul(t, -1))] {
            let valid = cheirality(R, tCandidate, r1, r2)
            if valid.count >= best.valid.count { best = (R, tCandidate, valid) }
        }
        return best
    }

    /// Midpoint triangulation (like TriangulateMidPoint) in camera 1's frame; nil when degenerate.
    static func midPoint(_ R: M3, _ t: V3, _ r1: V3, _ r2: V3) -> V3? {
        let Rt = tr(R), r2in1 = mulv(Rt, r2), c2 = mulv(Rt, smul(t, -1))
        let A: M3 = [r1.0, -r2in1.0, -c2.0, r1.1, -r2in1.1, -c2.1, r1.2, -r2in1.2, -c2.2]
        let (_, _, V) = svd3(A)
        let v = (V[2], V[5], V[8]); if v.2 == 0 { return nil }
        let depth1 = v.0 / v.2, depth2 = v.1 / v.2                           // along r1 and along r2 (from camera 2's center)
        if depth1 <= 0 || depth2 <= 0 { return nil }
        let p1 = smul(r1, depth1), p2 = add(c2, smul(r2in1, depth2))
        return smul(add(p1, p2), 0.5)
    }

    /// Homography decomposition (Malis, Vargas; like DecomposeHomographyMatrix): four (R, t, n) or a pure rotation.
    static func decomposeH(_ H: M3, _ K1: M3, _ K2inv: M3) -> [(M3, V3, V3)] {
        var Hn = mul(mul(K2inv, H), K1)
        let s = svd3(Hn).s; Hn = scale(Hn, 1 / s[1])
        if det(Hn) < 0 { Hn = scale(Hn, -1) }
        var S = mul(tr(Hn), Hn); for k in 0..<3 { S[4 * k] -= 1 }            // S = Hnᵀ Hn - I
        if S.map({ abs($0) }).max()! < 1e-3 { return [(Hn, (0, 0, 0), (0, 0, 0))] }   // pure rotation
        func negMinor(_ r: Int, _ c: Int) -> Double {                         // minus the (r, c) minor of S
            let c1 = c == 0 ? 1 : 0, c2 = c == 2 ? 1 : 2, r1 = r == 0 ? 1 : 0, r2 = r == 2 ? 1 : 2
            return S[3 * r1 + c2] * S[3 * r2 + c1] - S[3 * r1 + c1] * S[3 * r2 + c2]
        }
        let M00 = negMinor(0, 0), M11 = negMinor(1, 1), M22 = negMinor(2, 2)
        let sqrtM00 = max(M00, 0).squareRoot(), sqrtM11 = max(M11, 0).squareRoot(), sqrtM22 = max(M22, 0).squareRoot()
        func sgn(_ x: Double) -> Double { x > 0 ? 1 : (x < 0 ? -1 : 0) }
        let sign12 = sgn(negMinor(1, 2)), sign02 = sgn(negMinor(0, 2)), sign01 = sgn(negMinor(0, 1))
        // the two plane-normal candidates, built from the row of S with the largest |diagonal| (numerically most stable)
        let absDiag = [abs(S[0]), abs(S[4]), abs(S[8])], pivot = absDiag.firstIndex(of: absDiag.max()!)!
        var nPrime1: V3, nPrime2: V3
        if pivot == 0 {
            nPrime1 = (S[0], S[1] + sqrtM22, S[2] + sign12 * sqrtM11); nPrime2 = (S[0], S[1] - sqrtM22, S[2] - sign12 * sqrtM11)
        } else if pivot == 1 {
            nPrime1 = (S[1] + sqrtM22, S[4], S[5] - sign02 * sqrtM00); nPrime2 = (S[1] - sqrtM22, S[4], S[5] + sign02 * sqrtM00)
        } else {
            nPrime1 = (S[2] + sign01 * sqrtM11, S[5] + sqrtM00, S[8]); nPrime2 = (S[2] - sign01 * sqrtM11, S[5] - sqrtM00, S[8])
        }
        let trS = S[0] + S[4] + S[8], v = 2 * max(1 + trS - M00 - M11 - M22, 0).squareRoot(), signSii = sgn(S[4 * pivot])
        let rho = max(2 + trS + v, 0).squareRoot(), tNorm = max(2 + trS - v, 0).squareRoot()
        let n1 = unit(nPrime1), n2 = unit(nPrime2), half = 0.5 * tNorm, signedRho = signSii * rho
        let t1s = smul(sub(smul(n2, signedRho), smul(n1, tNorm)), half), t2s = smul(sub(smul(n1, signedRho), smul(n2, tNorm)), half)
        func rot(_ ts: V3, _ n: V3) -> M3 {                                    // Hn (I - (2/v) ts nᵀ)
            let tsArr = [ts.0, ts.1, ts.2], nArr = [n.0, n.1, n.2]
            var M = I3; for i in 0..<3 { for j in 0..<3 { M[3 * i + j] -= 2 / v * tsArr[i] * nArr[j] } }
            return mul(Hn, M)
        }
        let R1 = rot(t1s, n1), R2 = rot(t2s, n2), t1 = mulv(R1, t1s), t2 = mulv(R2, t2s)
        return [(R1, t1, smul(n1, -1)), (R1, smul(t1, -1), n1), (R2, t2, smul(n2, -1)), (R2, smul(t2, -1), n2)]
    }
    /// Pose from H (like PoseFromHomographyMatrix): the candidate with the most points in front of the cameras; on a tie, the one with the smallest error.
    static func poseFromH(_ H: M3, _ K1: M3, _ K2inv: M3, _ r1: [V3], _ r2: [V3]) -> (R: M3, t: V3, points: [V3]) {
        var best: (R: M3, t: V3, points: [V3], err: Double) = (I3, (0, 0, 0), [], .greatestFiniteMagnitude)
        for (R, t, _) in decomposeH(H, K1, K2inv) {
            var pts = [V3](), err = 0.0
            for i in 0..<r1.count {
                guard let p = midPoint(R, t, r1[i], r2[i]) else { continue }
                let p2 = add(mulv(R, p), t)
                // 1 - cos(angle between observed ray and direction to the point), in both cameras
                let err1 = 1 - min(1, max(-1, dot(r1[i], unit(p)))), err2 = 1 - min(1, max(-1, dot(r2[i], unit(p2))))
                err += err1 + err2
                pts.append(p)
            }
            if pts.count > best.points.count || (pts.count == best.points.count && err < best.err) { best = (R, t, pts, err) }
        }
        return (best.R, best.t, best.points)
    }

    // MARK: pair geometry

    enum Config: Int { case undefined = 0, degenerate = 1, calibrated = 2, uncalibrated = 3, planar = 4, panoramic = 5, planarOrPanoramic = 6, watermark = 7, multiple = 8 }
    struct TVG {
        var config = Config.undefined
        var F: M3? = nil, E: M3? = nil, H: M3? = nil
        var inliers = [(UInt32, UInt32)]()
        var R: M3? = nil, t: V3? = nil                                         // cam2_from_cam1
        var triAngle = 0.0
    }
    struct Opts {
        var minNumInliers = 15, minInlierRatio = 0.0, minEF = 0.95, maxH = 0.8, detectWatermark = true
        var wmMinInlierRatio = 0.7, wmBorder = 0.1, wmMaxError = 4.0, computePose = false
        var ransac = RansacOpts()
    }
    /// OPENCV lens (fx, fy, cx, cy, k1, k2, p1, p2) and image dimensions.
    struct Lens { var K: [Double]; var w: Double, h: Double
        var f: Double { (K[0] + K[1]) / 2 }
        var Kmat: M3 { Geom.K(K[0], K[1], K[2], K[3]) }
        var Kinv: M3 { Geom.Kinv(K[0], K[1], K[2], K[3]) }
        /// Unit ray (undistorted); nil if undistortion did not converge.
        func ray(_ p: P2) -> V3? { guard let u = BA.undistort(K, p) else { return nil }; return unit((u.0, u.1, 1)) }
    }

    static func extract(_ p1: [P2], _ p2: [P2], _ m: [(UInt32, UInt32)]) -> ([P2], [P2]) { (m.map { p1[Int($0.0)] }, m.map { p2[Int($0.1)] }) }

    /// Watermark (like DetectWatermarkMatches): inliers on the border of both images explained by a pure translation.
    static func watermark(_ q1: [P2], _ q2: [P2], _ mask: [Bool], lens: Lens, _ o: Opts, seed: UInt64) -> Bool {
        let diag = (lens.w * lens.w + lens.h * lens.h).squareRoot(), margin = o.wmBorder * diag
        func inside(_ p: P2) -> Bool { p.0 >= margin && p.0 <= lens.w - margin && p.1 >= margin && p.1 <= lens.h - margin }
        var inl1 = [P2](), inl2 = [P2](), numOnBorder = 0
        for i in 0..<mask.count where mask[i] {
            inl1.append(q1[i]); inl2.append(q2[i])
            if !inside(q1[i]) && !inside(q2[i]) { numOnBorder += 1 }
        }
        if inl1.isEmpty || Double(numOnBorder) / Double(inl1.count) < o.wmMinInlierRatio { return false }
        var ransacOpts = o.ransac; ransacOpts.maxError = o.wmMaxError; ransacOpts.minInlierRatio = o.wmMinInlierRatio
        // RANSAC for a single 2D translation: model = shift, minimal sample = one match, local fit = mean shift of the inliers
        let shifts = (0..<inl1.count).map { (inl2[$0].0 - inl1[$0].0, inl2[$0].1 - inl1[$0].1) }
        func meanShift(_ s: [Int]) -> [P2] {
            var x = 0.0, y = 0.0
            for i in s { x += shifts[i].0; y += shifts[i].1 }
            return [(x / Double(s.count), y / Double(s.count))]
        }
        let report = loransac(inl1.count, minSamples: 1, localMin: 1, opts: ransacOpts, seed: seed, estimate: { s in [shifts[s[0]]] },
                              residuals: { t in shifts.map { ($0.0 - t.0) * ($0.0 - t.0) + ($0.1 - t.1) * ($0.1 - t.1) } }, local: meanShift)
        return report.success && Double(report.numInliers) / Double(inl1.count) >= o.wmMinInlierRatio
    }

    static func inlierMatches(_ m: [(UInt32, UInt32)], _ mask: [Bool]) -> [(UInt32, UInt32)] { (0..<m.count).filter { mask[$0] }.map { m[$0] } }

    /// Relative pose from the geometry (like EstimateTwoViewGeometryPose): E (calibrated), F -> E (uncalibrated), H (planar/panoramic).
    static func relativePose(_ g: inout TVG, lens: Lens, _ p1: [P2], _ p2: [P2]) -> Bool {
        if g.inliers.isEmpty { return false }
        var r1 = [V3](), r2 = [V3]()
        for (a, b) in g.inliers { r1.append(lens.ray(p1[Int(a)]) ?? (0, 0, 0)); r2.append(lens.ray(p2[Int(b)]) ?? (0, 0, 0)) }
        switch g.config {
        case .calibrated, .uncalibrated:
            let E = g.config == .calibrated ? g.E! : mul(mul(tr(lens.Kmat), g.F!), lens.Kmat)
            let (R, t, valid) = poseFromE(E, r1, r2); if valid.isEmpty { return false }
            g.R = R; g.t = t
            let Rt = tr(R)
            var angles = valid.map { i -> Double in
                let a = acosClamped(dot(unit(r1[i]), unit(mulv(Rt, r2[i])))); return min(a, .pi - a)   // a and π - a count the same
            }
            angles.sort(); g.triAngle = angles[angles.count / 2]              // median
        case .planar, .panoramic, .planarOrPanoramic:
            let (R, t, pts) = poseFromH(g.H!, lens.Kmat, lens.Kinv, r1, r2)
            if g.config == .planarOrPanoramic { g.config = dot(t, t) < 1e-12 ? .panoramic : .planar }
            if g.config == .planar && pts.isEmpty { return false }
            g.R = R; g.t = t; g.triAngle = 0
            if g.config == .planar {
                let c2 = mulv(tr(R), smul(t, -1))
                var angles = pts.map { p -> Double in let a = acosClamped(dot(unit(p), unit(sub(p, c2)))); return min(a, .pi - a) }
                angles.sort(); g.triAngle = angles[angles.count / 2]          // median
            }
        default: return false
        }
        return true
    }

    /// Pair without a known focal length (like EstimateUncalibratedTwoViewGeometry): F and H, configuration, inliers, watermark, pose.
    static func uncalibrated(_ p1: [P2], _ p2: [P2], matches: [(UInt32, UInt32)], lens: Lens, _ o: Opts, seed: UInt64) -> TVG {
        var g = TVG()
        if matches.count < o.minNumInliers { g.config = .degenerate; return g }
        let (q1, q2) = extract(p1, p2, matches)
        let ro = ransacOpts(o)
        let Fr = ransacF(q1, q2, ro, seed: seed)
        let Hr = ransacH(q1, q2, hOpts(ro, o, Fr.numInliers, matches.count), seed: seed &+ 1)
        return uncalibratedFrom(p1, p2, q1, q2, matches: matches, lens: lens, o, Fr: Fr, Hr: Hr, seed: seed)
    }
    /// RANSAC options of a pair: o.ransac, with o.minInlierRatio overriding the minimum inlier ratio when set.
    static func ransacOpts(_ o: Opts) -> RansacOpts { var ro = o.ransac; if o.minInlierRatio > 0 { ro.minInlierRatio = o.minInlierRatio }; return ro }
    /// Homography RANSAC options: minimum inlier ratio from the planarity threshold and the inliers of F (or E).
    static func hOpts(_ ro: RansacOpts, _ o: Opts, _ nF: Int, _ n: Int) -> RansacOpts { var ho = ro; ho.minInlierRatio = max(ro.minInlierRatio, o.maxH * Double(nF) / Double(n)); return ho }
    static func uncalibratedFrom(_ p1: [P2], _ p2: [P2], _ q1: [P2], _ q2: [P2], matches: [(UInt32, UInt32)], lens: Lens, _ o: Opts, Fr: Report<M3>, Hr: Report<M3>, seed: UInt64) -> TVG {
        var g = TVG(); g.F = Fr.model; g.H = Hr.model
        let okF = Fr.success && Fr.numInliers >= o.minNumInliers, okH = Hr.success && Hr.numInliers >= o.minNumInliers
        if !okF && !okH { g.config = .degenerate; return g }
        var mask = Fr.mask, n = Fr.numInliers
        if Fr.numInliers > 0 && Double(Hr.numInliers) / Double(Fr.numInliers) > o.maxH {
            g.config = .planarOrPanoramic
            if Hr.numInliers >= Fr.numInliers { n = Hr.numInliers; mask = Hr.mask }
        } else if Fr.numInliers == 0 {
            g.config = .planarOrPanoramic; n = Hr.numInliers; mask = Hr.mask
        } else {
            g.config = .uncalibrated
        }
        return finishPair(g, mask: mask, numInliers: n, p1, p2, q1, q2, matches: matches, lens: lens, o, seed: seed)
    }
    /// Common end of uncalibratedFrom / calibratedFrom: inlier matches, minimum inlier ratio, watermark check, optional relative pose.
    @inline(__always) static func finishPair(_ g0: TVG, mask: [Bool], numInliers n: Int, _ p1: [P2], _ p2: [P2], _ q1: [P2], _ q2: [P2],
                           matches: [(UInt32, UInt32)], lens: Lens, _ o: Opts, seed: UInt64) -> TVG {
        var g = g0
        g.inliers = inlierMatches(matches, mask)
        if o.minInlierRatio > 0 && Double(n) / Double(matches.count) < o.minInlierRatio { g.config = .degenerate; return g }
        if o.detectWatermark && watermark(q1, q2, mask, lens: lens, o, seed: seed &+ 2) { g.config = .watermark }
        if o.computePose { _ = relativePose(&g, lens: lens, p1, p2) }
        return g
    }

    /// Pair with a known camera (like EstimateCalibratedTwoViewGeometry): E on rays, F, H; choice of E/F/H with thresholds 0.95 and 0.8.
    static func calibrated(_ p1: [P2], _ p2: [P2], matches: [(UInt32, UInt32)], lens: Lens, _ o: Opts, seed: UInt64) -> TVG {
        var g = TVG()
        if matches.count < o.minNumInliers { g.config = .degenerate; return g }
        let (q1, q2) = extract(p1, p2, matches)
        let r1 = q1.map { lens.ray($0) ?? (0, 0, 0) }, r2 = q2.map { lens.ray($0) ?? (0, 0, 0) }
        let ro = ransacOpts(o)
        let Er = ransacE(r1, r2, f: lens.f, ro, seed: seed)
        let Fr = ransacF(q1, q2, ro, seed: seed &+ 3)
        let Hr = ransacH(q1, q2, hOpts(ro, o, min(Er.numInliers, Fr.numInliers), matches.count), seed: seed &+ 1)
        return calibratedFrom(p1, p2, q1, q2, matches: matches, lens: lens, o, Er: Er, Fr: Fr, Hr: Hr, seed: seed)
    }
    static func calibratedFrom(_ p1: [P2], _ p2: [P2], _ q1: [P2], _ q2: [P2], matches: [(UInt32, UInt32)], lens: Lens, _ o: Opts, Er: Report<M3>, Fr: Report<M3>, Hr: Report<M3>, seed: UInt64) -> TVG {
        var g = TVG(); g.E = Er.model; g.F = Fr.model; g.H = Hr.model
        let okE = Er.success && Er.numInliers >= o.minNumInliers, okF = Fr.success && Fr.numInliers >= o.minNumInliers, okH = Hr.success && Hr.numInliers >= o.minNumInliers
        if !okE && !okF && !okH { g.config = .degenerate; return g }
        var mask: [Bool], n: Int
        // in each case: when H explains most of the reference model's inliers (ratio > maxH), the pair is planar/panoramic
        // and takes H's inliers if it has more
        if okE && Fr.numInliers > 0 && Double(Er.numInliers) / Double(Fr.numInliers) > o.minEF {
            if Er.numInliers >= Fr.numInliers { n = Er.numInliers; mask = Er.mask } else { n = Fr.numInliers; mask = Fr.mask }
            if Double(Hr.numInliers) / Double(Er.numInliers) > o.maxH {
                g.config = .planarOrPanoramic
                if Hr.numInliers > n { n = Hr.numInliers; mask = Hr.mask }
            } else { g.config = .calibrated }
        } else if okE && Fr.numInliers == 0 {
            n = Er.numInliers; mask = Er.mask
            if Double(Hr.numInliers) / Double(Er.numInliers) > o.maxH {
                g.config = .planarOrPanoramic
                if Hr.numInliers > n { n = Hr.numInliers; mask = Hr.mask }
            } else { g.config = .calibrated }
        } else if okF {
            n = Fr.numInliers; mask = Fr.mask
            if Double(Hr.numInliers) / Double(Fr.numInliers) > o.maxH {
                g.config = .planarOrPanoramic
                if Hr.numInliers > n { n = Hr.numInliers; mask = Hr.mask }
            } else { g.config = .uncalibrated }
        } else {
            n = Hr.numInliers; mask = Hr.mask; g.config = .planarOrPanoramic
        }
        return finishPair(g, mask: mask, numInliers: n, p1, p2, q1, q2, matches: matches, lens: lens, o, seed: seed)
    }

    /// Geometry of many pairs at once: RANSAC sampling on the GPU (Ransac.swift), the rest like uncalibrated / calibrated, in parallel.
    /// pairs[i] = (points of image a, of image b, matches); seeds[i] like the pair's seed.
    static func verifyBatch(_ pairs: [([P2], [P2], [(UInt32, UInt32)])], lens: Lens, calibrated: Bool, _ o: Opts, seeds: [UInt64]) -> [TVG] {
        let np = pairs.count
        let ro = ransacOpts(o)
        // matched points of each pair (empty when there are too few matches)
        let q = pairs.map { $0.2.count < o.minNumInliers ? ([P2](), [P2]()) : extract($0.0, $0.1, $0.2) }
        let Fr = Ransac.F(q, opts: [RansacOpts](repeating: ro, count: np), seeds: calibrated ? seeds.map { $0 &+ 3 } : seeds)
        var Er = [Report<M3>](repeating: Report<M3>(), count: np), rays = [([V3], [V3])]()
        if calibrated {
            rays = q.map { ($0.0.map { lens.ray($0) ?? (0, 0, 0) }, $0.1.map { lens.ray($0) ?? (0, 0, 0) }) }
            Er = Ransac.E(rays, f: lens.f, opts: [RansacOpts](repeating: ro, count: np), seeds: seeds)
        }
        let hOptsPerPair = (0..<np).map { i in
            let refInliers = calibrated ? min(Er[i].numInliers, Fr[i].numInliers) : Fr[i].numInliers
            return hOpts(ro, o, refInliers, max(1, pairs[i].2.count))
        }
        let Hr = Ransac.H(q, opts: hOptsPerPair, seeds: seeds.map { $0 &+ 1 })
        var out = [TVG](repeating: TVG(), count: np)
        out.withUnsafeMutableBufferPointer { outPtr in
            DispatchQueue.concurrentPerform(iterations: np) { i in
                let (p1, p2, m) = pairs[i]
                if m.count < o.minNumInliers { var g = TVG(); g.config = .degenerate; outPtr[i] = g; return }
                outPtr[i] = calibrated ? calibratedFrom(p1, p2, q[i].0, q[i].1, matches: m, lens: lens, o, Er: Er[i], Fr: Fr[i], Hr: Hr[i], seed: seeds[i])
                                       : uncalibratedFrom(p1, p2, q[i].0, q[i].1, matches: m, lens: lens, o, Fr: Fr[i], Hr: Hr[i], seed: seeds[i])
            }
        }
        return out
    }

    // MARK: check (like estimators/two_view_geometry_test.cc: synthetic scene, noise, wrong matches)

    static func test() throws {
        var g = SplitMix(21), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("FAILED: \(what)") }; ok += 1; print("  ok: \(what)") }
        func u() -> Double { Double(g.next() >> 11) / Double(1 << 53) }
        let lens = Lens(K: [800, 800, 640, 480, 0, 0, 0, 0], w: 1280, h: 960)
        func rotY(_ a: Double) -> M3 { [cos(a), 0, sin(a), 0, 1, 0, -sin(a), 0, cos(a)] }
        func project(_ X: V3, _ R: M3, _ t: V3) -> P2? {
            let c = add(mulv(R, X), t); if c.2 <= 0.1 { return nil }
            let p = (800 * c.0 / c.2 + 640, 800 * c.1 / c.2 + 480); return p.0 >= 0 && p.0 < 1280 && p.1 >= 0 && p.1 < 960 ? p : nil
        }
        // 3D scene: points in a cube in front of the cameras; camera 2 rotated by 10° and translated
        let R2 = rotY(10 * .pi / 180), t2: V3 = (-0.6, 0.1, 0.2)
        func scene(planar: Bool, noise: Double, outlier: Double, n: Int) -> ([P2], [P2], [(UInt32, UInt32)], Int) {
            var p1 = [P2](), p2 = [P2](), m = [(UInt32, UInt32)]()
            while p1.count < n {
                let X: V3 = (2 * u() - 1, 2 * u() - 1, planar ? 4 : 3 + 2 * u())
                guard let a = project(X, I3, (0, 0, 0)), let b = project(X, R2, t2) else { continue }
                p1.append((a.0 + noise * (2 * u() - 1), a.1 + noise * (2 * u() - 1))); p2.append((b.0 + noise * (2 * u() - 1), b.1 + noise * (2 * u() - 1)))
                m.append((UInt32(p1.count - 1), UInt32(p2.count - 1)))
            }
            let nIn = m.count
            for _ in 0..<Int(Double(n) * outlier / (1 - outlier)) { m.append((UInt32(g.next() % UInt64(n)), UInt32(g.next() % UInt64(n)))) }   // random wrong pairs
            return (p1, p2, m, nIn)
        }
        let (p1, p2, m, nIn) = scene(planar: false, noise: 0.5, outlier: 0.3, n: 300)
        var o = Opts(); o.computePose = true
        let gu = uncalibrated(p1, p2, matches: m, lens: lens, o, seed: 1)
        let inSet = Set(m.prefix(nIn).map { UInt64($0.0) << 32 | UInt64($0.1) }), good = gu.inliers.filter { inSet.contains(UInt64($0.0) << 32 | UInt64($0.1)) }.count
        try expect(gu.config == .uncalibrated && good >= nIn * 95 / 100 && gu.inliers.count - good <= nIn / 50,
                   "uncalibrated, 30 % wrong: configuration \(gu.config), inliers \(gu.inliers.count) (true \(good)/\(nIn))")
        func angDeg(_ A: M3, _ B: M3) -> Double { let M = mul(tr(A), B); return acos(min(1, max(-1, (M[0] + M[4] + M[8] - 1) / 2))) * 180 / .pi }
        let tdeg = acos(min(1, max(-1, dot(unit(gu.t!), unit(t2))))) * 180 / .pi
        try expect(angDeg(gu.R!, R2) < 0.3 && tdeg < 1.5, String(format: "pose from F -> E: rotation %.3f°, t direction %.2f° from truth", angDeg(gu.R!, R2), tdeg))
        let gc = calibrated(p1, p2, matches: m, lens: lens, o, seed: 2)
        let tdegc = acos(min(1, max(-1, dot(unit(gc.t!), unit(t2))))) * 180 / .pi
        try expect(gc.config == .calibrated && angDeg(gc.R!, R2) < 0.3 && tdegc < 1.5,
                   String(format: "calibrated: %@, inliers %d, rotation %.3f°, t direction %.2f°", "\(gc.config)", gc.inliers.count, angDeg(gc.R!, R2), tdegc))
        // planar scene -> homography, pose from H
        let (q1, q2, mq, _) = scene(planar: true, noise: 0.5, outlier: 0.2, n: 200)
        let gp = calibrated(q1, q2, matches: mq, lens: lens, o, seed: 3)
        try expect(gp.config == .planar && angDeg(gp.R!, R2) < 0.5, String(format: "planar scene: %@, rotation from H %.3f°", "\(gp.config)", gp.R.map { angDeg($0, R2) } ?? -1))
        // pure rotation -> panoramic
        var r1 = [P2](), r2 = [P2](), mr = [(UInt32, UInt32)]()
        while r1.count < 150 { let X: V3 = (2 * u() - 1, 2 * u() - 1, 3 + 2 * u())
            guard let a = project(X, I3, (0, 0, 0)), let b = project(X, rotY(8 * .pi / 180), (0, 0, 0)) else { continue }
            r1.append(a); r2.append(b); mr.append((UInt32(r1.count - 1), UInt32(r2.count - 1))) }
        let gr = calibrated(r1, r2, matches: mr, lens: lens, o, seed: 4)
        try expect(gr.config == .panoramic, "pure rotation: \(gr.config)")
        // watermark: inliers only on the border with a uniform translation
        var w1 = [P2](), w2 = [P2](), mw = [(UInt32, UInt32)]()
        for i in 0..<60 { let p: P2 = i % 2 == 0 ? (20 + 40 * u(), 20 + 900 * u()) : (1200 + 60 * u(), 20 + 900 * u()); w1.append(p); w2.append((p.0 + 1, p.1 + 1)); mw.append((UInt32(i), UInt32(i))) }
        let gw = uncalibrated(w1, w2, matches: mw, lens: lens, o, seed: 5)
        try expect(gw.config == .watermark, "watermark: \(gw.config)")
        // the same in batch with sampling on the GPU (Ransac.swift): same configurations and poses
        let gb = verifyBatch([(p1, p2, m), (q1, q2, mq), (r1, r2, mr), (w1, w2, mw)], lens: lens, calibrated: false, o, seeds: [1, 3, 4, 5])
        let gc2 = verifyBatch([(p1, p2, m), (q1, q2, mq), (r1, r2, mr)], lens: lens, calibrated: true, o, seeds: [2, 3, 4])
        let goodB = gb[0].inliers.filter { inSet.contains(UInt64($0.0) << 32 | UInt64($0.1)) }.count
        try expect(gb[0].config == .uncalibrated && goodB >= nIn * 95 / 100 && gb[0].inliers.count - goodB <= nIn / 50 && angDeg(gb[0].R!, R2) < 0.3
                   && gb[1].config == .planar && gb[2].config == .panoramic && gb[3].config == .watermark,   // with pose: planar/panoramic resolved
                   "GPU, uncalibrated: \(gb.map { "\($0.config)" }), inliers \(gb[0].inliers.count) (true \(goodB)/\(nIn)), rotation \(String(format: "%.3f", angDeg(gb[0].R!, R2)))°")
        try expect(gc2[0].config == .calibrated && angDeg(gc2[0].R!, R2) < 0.3 && gc2[1].config == .planar && gc2[2].config == .panoramic,
                   "GPU, calibrated: \(gc2.map { "\($0.config)" }), rotation \(String(format: "%.3f", angDeg(gc2[0].R!, R2)))°")
        print("geometry checks: \(ok) ok")
    }
}
