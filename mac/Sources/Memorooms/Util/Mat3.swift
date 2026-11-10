// Small 3×3 algebra in Double: matrices as 9 values row-major ([Double]), vectors as tuples; products, transpose, determinant,
// cross-product matrix, quaternion <-> rotation, Jacobi eigendecompositions of symmetric matrices, a 3×3 SVD built on them (no LAPACK) and the minimal
// rotation taking one vector onto another.
import Foundation

enum Mat3 {
    typealias M3 = [Double]                                                   // 3×3 row-major
    typealias V3 = (Double, Double, Double)

    static let I3: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    static func mul(_ a: M3, _ b: M3) -> M3 {
        var c = [Double](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { c[3 * i + j] = a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j] } }
        return c
    }
    /// Product with each entry summed from zero (0 + p₀ + p₁ + p₂): differs from mul only in the sign of a zero entry.
    static func mulAcc(_ a: M3, _ b: M3) -> M3 {
        var c = [Double](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { c[3 * i + j] = 0 + a[3 * i] * b[j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j] } }
        return c
    }
    static func tr(_ a: M3) -> M3 { [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]] }
    @inline(__always) static func mulv(_ a: M3, _ v: V3) -> V3 { (a[0] * v.0 + a[1] * v.1 + a[2] * v.2, a[3] * v.0 + a[4] * v.1 + a[5] * v.2, a[6] * v.0 + a[7] * v.1 + a[8] * v.2) }
    static func det(_ a: M3) -> Double { a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]) }
    static func scale(_ a: M3, _ s: Double) -> M3 { a.map { $0 * s } }
    @inline(__always) static func dot(_ a: V3, _ b: V3) -> Double { a.0 * b.0 + a.1 * b.1 + a.2 * b.2 }
    @inline(__always) static func cross(_ a: V3, _ b: V3) -> V3 { (a.1 * b.2 - a.2 * b.1, a.2 * b.0 - a.0 * b.2, a.0 * b.1 - a.1 * b.0) }
    @inline(__always) static func norm(_ a: V3) -> Double { dot(a, a).squareRoot() }
    static func unit(_ a: V3) -> V3 { let n = norm(a); return n > 0 ? (a.0 / n, a.1 / n, a.2 / n) : a }
    @inline(__always) static func sub(_ a: V3, _ b: V3) -> V3 { (a.0 - b.0, a.1 - b.1, a.2 - b.2) }
    @inline(__always) static func add(_ a: V3, _ b: V3) -> V3 { (a.0 + b.0, a.1 + b.1, a.2 + b.2) }
    @inline(__always) static func smul(_ a: V3, _ s: Double) -> V3 { (a.0 * s, a.1 * s, a.2 * s) }
    /// Vector from the first three values of an array (JSON data).
    @inline(__always) static func vec(_ a: [Double]) -> V3 { (a[0], a[1], a[2]) }
    @inline(__always) static func array(_ a: V3) -> [Double] { [a.0, a.1, a.2] }
    /// i-th component (0, 1, 2) of a vector.
    @inline(__always) static func comp(_ a: V3, _ i: Int) -> Double { i == 0 ? a.0 : i == 1 ? a.1 : a.2 }
    static func crossMat(_ t: V3) -> M3 { [0, -t.2, t.1, t.2, 0, -t.0, -t.1, t.0, 0] }
    /// acos with the argument clamped to [-1, 1] (guards against rounding just outside the domain).
    @inline(__always) static func acosClamped(_ x: Double) -> Double { acos(min(1, max(-1, x))) }

    /// Rotation matrix of a quaternion (w, x, y, z), normalized first (COLMAP qvec: world -> camera).
    /// Match.DB.geometries converts stored two-view qvecs without normalizing (a different formula, kept there).
    static func quatToRot(_ q: [Double]) -> M3 {
        let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot(), w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n
        return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    }
    /// Quaternion (w, x, y, z) of a rotation matrix (branch on the largest of trace / diagonal), sign chosen so that w >= 0.
    static func rotToQuat(_ R: M3) -> [Double] {
        let tr = R[0] + R[4] + R[8]; var q: [Double]
        if tr > 0 { let s = (tr + 1).squareRoot() * 2; q = [0.25 * s, (R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s] }
        else if R[0] > R[4] && R[0] > R[8] { let s = (1 + R[0] - R[4] - R[8]).squareRoot() * 2; q = [(R[7] - R[5]) / s, 0.25 * s, (R[1] + R[3]) / s, (R[2] + R[6]) / s] }
        else if R[4] > R[8] { let s = (1 + R[4] - R[0] - R[8]).squareRoot() * 2; q = [(R[2] - R[6]) / s, (R[1] + R[3]) / s, 0.25 * s, (R[5] + R[7]) / s] }
        else { let s = (1 + R[8] - R[0] - R[4]).squareRoot() * 2; q = [(R[3] - R[1]) / s, (R[2] + R[6]) / s, (R[5] + R[7]) / s, 0.25 * s] }
        if q[0] < 0 { q = q.map { -$0 } }
        return q
    }

    /// Eigendecomposition of a symmetric n×n matrix (cyclic Jacobi; A row-major): values ascending, vectors in columns (vecs[n * i + k] = i-th
    /// component of the k-th vector). Sweeps over all (p, q) pairs, at most 60, stop when Σ off-diagonal² <= 1e-30 · Σ diagonal².
    /// For any n and the full spectrum: DLT null spaces (Geom.nullSpace) and svd3. Not interchangeable with eigSym3 or Tri.minEig4
    /// (other rotation order, iteration limit and stop test: values agree to rounding, eigenvector signs may differ).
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

    /// Eigendecomposition of a symmetric 3×3 matrix (classical Jacobi: each rotation zeroes the largest off-diagonal element, at most 100,
    /// stop when it is < 1e-300): values ascending, vecs.k = k-th vector, no arrays in the result. For 3×3 covariances and normal
    /// estimates (Session plane normal, Depth singular values, Init splat normals), whose byte-identical outputs depend on its exact results.
    static func eigSym3(_ a0: M3) -> (vals: V3, vecs: (V3, V3, V3)) {
        var a = a0, v: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1]
        for _ in 0..<100 {
            var p = 0, q = 1; var big = abs(a[1])                              // largest off-diagonal element (p, q)
            if abs(a[2]) > big { big = abs(a[2]); p = 0; q = 2 }
            if abs(a[5]) > big { big = abs(a[5]); p = 1; q = 2 }
            if big < 1e-300 { break }
            // Jacobi rotation (c, s) zeroing a[p][q]
            let th = (a[4 * q] - a[4 * p]) / (2 * a[3 * p + q]); let t = (th >= 0 ? 1.0 : -1.0) / (abs(th) + (th * th + 1).squareRoot())
            let c = 1 / (t * t + 1).squareRoot(), s = t * c
            for k in 0..<3 { let akp = a[3 * k + p], akq = a[3 * k + q]; a[3 * k + p] = c * akp - s * akq; a[3 * k + q] = s * akp + c * akq }
            for k in 0..<3 { let apk = a[3 * p + k], aqk = a[3 * q + k]; a[3 * p + k] = c * apk - s * aqk; a[3 * q + k] = s * apk + c * aqk }
            for k in 0..<3 { let vkp = v[3 * k + p], vkq = v[3 * k + q]; v[3 * k + p] = c * vkp - s * vkq; v[3 * k + q] = s * vkp + c * vkq }
        }
        let order = [0, 1, 2].sorted { a[4 * $0] < a[4 * $1] }, o0 = order[0], o1 = order[1], o2 = order[2]
        return ((a[4 * o0], a[4 * o1], a[4 * o2]), ((v[o0], v[3 + o0], v[6 + o0]), (v[o1], v[3 + o1], v[6 + o1]), (v[o2], v[3 + o2], v[6 + o2])))
    }

    /// Smallest-angle rotation taking unit vector a to b (Rodrigues).
    static func alignRot(from a: V3, to b: V3) -> M3 {
        let axis = cross(a, b), s = norm(axis), c = dot(a, b)                  // s = sin, c = cos of the angle
        if s < 1e-15 { return c > 0 ? [1, 0, 0, 0, 1, 0, 0, 0, 1] : [1, 0, 0, 0, -1, 0, 0, 0, -1] }   // parallel / opposite
        let k = smul(axis, 1 / s), angle = atan2(s, c), K = crossMat(k)        // K = [k]×
        let K2 = mulAcc(K, K)
        var R: M3 = [1, 0, 0, 0, 1, 0, 0, 0, 1]                                 // R = I + sin θ K + (1 - cos θ) K²
        for i in 0..<9 { R[i] += sin(angle) * K[i] + (1 - cos(angle)) * K2[i] }
        return R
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
}

// MARK: self-test against the nested-array reference

extension Mat3 {
    /// Reference: 3×3 algebra on nested arrays ([[Double]] matrices, [Double] vectors), the operation order the ported functions must match.
    private enum Ref {
        static func dot(_ a: [Double], _ b: [Double]) -> Double { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
        static func cross(_ a: [Double], _ b: [Double]) -> [Double] { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
        static func norm(_ a: [Double]) -> Double { dot(a, a).squareRoot() }
        static func sub(_ a: [Double], _ b: [Double]) -> [Double] { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
        static func add(_ a: [Double], _ b: [Double]) -> [Double] { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
        static func scale(_ a: [Double], _ s: Double) -> [Double] { [a[0] * s, a[1] * s, a[2] * s] }
        static func mv(_ m: [[Double]], _ v: [Double]) -> [Double] { [dot(m[0], v), dot(m[1], v), dot(m[2], v)] }
        static func mm(_ a: [[Double]], _ b: [[Double]]) -> [[Double]] {
            var o: [[Double]] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            for i in 0..<3 { for j in 0..<3 { var s = 0.0; for k in 0..<3 { s += a[i][k] * b[k][j] }; o[i][j] = s } }
            return o
        }
        static func tr(_ m: [[Double]]) -> [[Double]] { (0..<3).map { i in (0..<3).map { j in m[j][i] } } }
        static func eigSym(_ a0: [[Double]]) -> (vals: [Double], vecs: [[Double]]) {
            var a = a0; var v: [[Double]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            for _ in 0..<100 {
                var p = 0, q = 1; var big = abs(a[0][1])
                if abs(a[0][2]) > big { big = abs(a[0][2]); p = 0; q = 2 }
                if abs(a[1][2]) > big { big = abs(a[1][2]); p = 1; q = 2 }
                if big < 1e-300 { break }
                let th = (a[q][q] - a[p][p]) / (2 * a[p][q]); let t = (th >= 0 ? 1.0 : -1.0) / (abs(th) + (th * th + 1).squareRoot())
                let c = 1 / (t * t + 1).squareRoot(), s = t * c
                for k in 0..<3 { let akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq }
                for k in 0..<3 { let apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk }
                for k in 0..<3 { let vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq }
            }
            let order = [0, 1, 2].sorted { a[$0][$0] < a[$1][$1] }
            return (order.map { a[$0][$0] }, order.map { j in [v[0][j], v[1][j], v[2][j]] })
        }
        static func alignRot(from a: [Double], to b: [Double]) -> [[Double]] {
            let axis = cross(a, b), s = norm(axis), c = dot(a, b)
            if s < 1e-15 { return c > 0 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]] : [[1, 0, 0], [0, -1, 0], [0, 0, -1]] }
            let k = scale(axis, 1 / s), angle = atan2(s, c), K: [[Double]] = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]
            let K2 = mm(K, K)
            var R: [[Double]] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            for i in 0..<3 { for j in 0..<3 { R[i][j] += sin(angle) * K[i][j] + (1 - cos(angle)) * K2[i][j] } }
            return R
        }
    }

    /// Ported functions vs the nested-array reference on seeded random and edge-case inputs: results must be bit-identical
    /// (sign of zero included).
    static func testLegacy() throws {
        var g = SplitMix(2024)
        func u() -> Double { Double(g.next() >> 11) / Double(1 << 53) }
        func value() -> Double {                                                // mostly continuous over 7 decades, sometimes ±0 / ±1
            switch g.next() % 12 {
            case 0: return 0
            case 1: return -0.0
            case 2: return 1
            case 3: return -1
            default: return (2 * u() - 1) * pow(10, Double(Int(g.next() % 7)) - 3)
            }
        }
        func vec() -> [Double] { [value(), value(), value()] }
        func mat() -> [[Double]] { [vec(), vec(), vec()] }
        func unitVec() -> [Double] { let a = [2 * u() - 1, 2 * u() - 1, 2 * u() - 1]; return Ref.scale(a, 1 / max(Ref.norm(a), 1e-300)) }
        func randRot() -> [[Double]] { let k = unitVec(); return Ref.alignRot(from: [0, 0, 1], to: k) }
        func flat(_ m: [[Double]]) -> [Double] { m.flatMap { $0 } }
        func t(_ a: [Double]) -> V3 { (a[0], a[1], a[2]) }
        func arr(_ a: V3) -> [Double] { [a.0, a.1, a.2] }
        func check(_ what: String, _ n: Int, _ pair: (Int) -> (ref: [Double], new: [Double])) throws {
            var maxDiff = 0.0, bad = 0
            for i in 0..<n {
                let (r, x) = pair(i)
                guard r.count == x.count else { throw Fail("FAILED: \(what): length \(x.count) vs \(r.count)") }
                for (a, b) in zip(r, x) where a.bitPattern != b.bitPattern { bad += 1; maxDiff = max(maxDiff, abs(a - b)) }
            }
            guard bad == 0 else { throw Fail("FAILED: \(what): \(bad) values differ, max |difference| \(maxDiff)") }
            print("  ok: \(what): \(n) cases bit-identical (max |difference| \(maxDiff))")
        }
        let N = 20000
        try check("dot", N) { _ in let a = vec(), b = vec(); return ([Ref.dot(a, b)], [dot(t(a), t(b))]) }
        try check("cross", N) { _ in let a = vec(), b = vec(); return (Ref.cross(a, b), arr(cross(t(a), t(b)))) }
        try check("norm", N) { _ in let a = vec(); return ([Ref.norm(a)], [norm(t(a))]) }
        try check("sub", N) { _ in let a = vec(), b = vec(); return (Ref.sub(a, b), arr(sub(t(a), t(b)))) }
        try check("add", N) { _ in let a = vec(), b = vec(); return (Ref.add(a, b), arr(add(t(a), t(b)))) }
        try check("scale -> smul", N) { _ in let a = vec(), s = value(); return (Ref.scale(a, s), arr(smul(t(a), s))) }
        try check("mv -> mulv", N) { _ in let m = mat(), v = vec(); return (Ref.mv(m, v), arr(mulv(flat(m), t(v)))) }
        try check("mm -> mulAcc", N) { _ in let a = mat(), b = mat(); return (flat(Ref.mm(a, b)), mulAcc(flat(a), flat(b))) }
        try check("tr", N) { _ in let m = mat(); return (flat(Ref.tr(m)), tr(flat(m))) }
        var zeroSign = 0                                                        // where mul (no leading 0 +) differs from mm
        for _ in 0..<N { let a = mat(), b = mat(); if flat(Ref.mm(a, b)).map(\.bitPattern) != mul(flat(a), flat(b)).map(\.bitPattern) { zeroSign += 1 } }
        print("  info: mul differs from mm in \(zeroSign) of \(N) products (zero sign only), hence mulAcc")
        // symmetric matrices: identity, zero, diagonal (with repeats), repeated eigenvalues R diag Rᵀ, covariances of points, tiny off-diagonals, random
        func symmetric(_ i: Int) -> [[Double]] {
            switch i {
            case 0: return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            case 1: return [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            case 2..<50:
                let d = [value(), value(), value()], e = i % 3 == 0 ? [d[0], d[0], d[2]] : i % 3 == 1 ? [d[0], d[0], d[0]] : d
                return [[e[0], 0, 0], [0, e[1], 0], [0, 0, e[2]]]
            case 50..<1000:
                let a = value(), b = i % 2 == 0 ? a : value(), R = randRot()
                return Ref.mm(Ref.mm(R, [[a, 0, 0], [0, a, 0], [0, 0, b]]), Ref.tr(R))
            case 1000..<4000:
                var C: [[Double]] = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
                for _ in 0..<(3 + Int(g.next() % 30)) {
                    let d = [value(), value(), i % 3 == 0 ? 1e-9 * value() : value()], w = u()
                    for r in 0..<3 { for s in 0..<3 { C[r][s] += w * d[r] * d[s] } }
                }
                return C
            case 4000..<4100:
                let x = 1e-305 * value(), y = 1e-310 * value()
                return [[value(), x, y], [x, value(), 0], [y, 0, value()]]
            default:
                let a = value(), b = value(), c = value()
                return [[value(), a, b], [a, value(), c], [b, c, value()]]
            }
        }
        try check("eigSym -> eigSym3", N) { i in
            let A = symmetric(i), r = Ref.eigSym(A), x = eigSym3(flat(A))
            return (r.vals + r.vecs.flatMap { $0 }, arr(x.vals) + arr(x.vecs.0) + arr(x.vecs.1) + arr(x.vecs.2))
        }
        // unit vector pairs: equal, opposite, axes, the session target (0, 1, 0), nearly parallel / opposite, random
        func pairs(_ i: Int) -> ([Double], [Double]) {
            let a = unitVec()
            switch i % 8 {
            case 0: return (a, a)
            case 1: return (a, Ref.scale(a, -1))
            case 2: let e = [[1.0, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]]; return (e[i / 8 % 6], e[i / 48 % 6])
            case 3: return (a, [0, 1, 0])
            case 4: let b = Ref.add(a, Ref.scale(unitVec(), 1e-16 * pow(10, Double(i / 8 % 4)))); return (a, Ref.scale(b, 1 / Ref.norm(b)))
            case 5: let b = Ref.add(Ref.scale(a, -1), Ref.scale(unitVec(), 1e-16 * pow(10, Double(i / 8 % 4)))); return (a, Ref.scale(b, 1 / Ref.norm(b)))
            default: return (a, unitVec())
            }
        }
        try check("alignRot", N) { i in let (a, b) = pairs(i); return (flat(Ref.alignRot(from: a, to: b)), alignRot(from: t(a), to: t(b))) }
    }
}
