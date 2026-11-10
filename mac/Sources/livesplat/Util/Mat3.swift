// Small 3×3 algebra in Double: matrices as 9 values row-major ([Double]), vectors as tuples; products, transpose, determinant,
// cross-product matrix, Jacobi eigendecomposition of symmetric matrices and a 3×3 SVD built on it (no LAPACK).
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
}
