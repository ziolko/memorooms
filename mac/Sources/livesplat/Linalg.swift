// Small 3×3 algebra in Double (matrices as [[Double]], vectors [Double]): products, rotation inverse, eigenvectors of a
// symmetric matrix (Jacobi), minimal rotation taking one vector onto another.
import Foundation

typealias V3 = [Double]
typealias M3 = [[Double]]

@inline(__always) func dot(_ a: V3, _ b: V3) -> Double { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] }
@inline(__always) func cross(_ a: V3, _ b: V3) -> V3 { [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]] }
@inline(__always) func norm(_ a: V3) -> Double { dot(a, a).squareRoot() }
@inline(__always) func sub(_ a: V3, _ b: V3) -> V3 { [a[0] - b[0], a[1] - b[1], a[2] - b[2]] }
@inline(__always) func add(_ a: V3, _ b: V3) -> V3 { [a[0] + b[0], a[1] + b[1], a[2] + b[2]] }
@inline(__always) func scale(_ a: V3, _ s: Double) -> V3 { [a[0] * s, a[1] * s, a[2] * s] }
func mv(_ m: M3, _ v: V3) -> V3 { [dot(m[0], v), dot(m[1], v), dot(m[2], v)] }
func mm(_ a: M3, _ b: M3) -> M3 {
    var o: M3 = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for i in 0..<3 { for j in 0..<3 { var s = 0.0; for k in 0..<3 { s += a[i][k] * b[k][j] }; o[i][j] = s } }
    return o
}
func tr(_ m: M3) -> M3 { (0..<3).map { i in (0..<3).map { j in m[j][i] } } }

/// Eigenvalues and eigenvectors of a symmetric 3×3 matrix (Jacobi), ascending; vectors as columns -> here rows of the result.
func eigSym(_ a0: M3) -> (vals: V3, vecs: [V3]) {
    var a = a0; var v: M3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    for _ in 0..<100 {
        var p = 0, q = 1; var big = abs(a[0][1])                              // largest off-diagonal element (p, q)
        if abs(a[0][2]) > big { big = abs(a[0][2]); p = 0; q = 2 }
        if abs(a[1][2]) > big { big = abs(a[1][2]); p = 1; q = 2 }
        if big < 1e-300 { break }
        // Jacobi rotation (c, s) zeroing a[p][q]
        let th = (a[q][q] - a[p][p]) / (2 * a[p][q]); let t = (th >= 0 ? 1.0 : -1.0) / (abs(th) + (th * th + 1).squareRoot())
        let c = 1 / (t * t + 1).squareRoot(), s = t * c
        for k in 0..<3 { let akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq }
        for k in 0..<3 { let apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk }
        for k in 0..<3 { let vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq }
    }
    let order = [0, 1, 2].sorted { a[$0][$0] < a[$1][$1] }
    return (order.map { a[$0][$0] }, order.map { j in [v[0][j], v[1][j], v[2][j]] })
}

/// Smallest-angle rotation taking unit vector a to b (Rodrigues).
func alignRot(from a: V3, to b: V3) -> M3 {
    let axis = cross(a, b), s = norm(axis), c = dot(a, b)                      // s = sin, c = cos of the angle
    if s < 1e-15 { return c > 0 ? [[1, 0, 0], [0, 1, 0], [0, 0, 1]] : [[1, 0, 0], [0, -1, 0], [0, 0, -1]] }   // parallel / opposite
    let k = scale(axis, 1 / s), angle = atan2(s, c), K: M3 = [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]   // K = [k]×
    let K2 = mm(K, K)
    var R: M3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]                             // R = I + sin θ K + (1 - cos θ) K²
    for i in 0..<3 { for j in 0..<3 { R[i][j] += sin(angle) * K[i][j] + (1 - cos(angle)) * K2[i][j] } }
    return R
}

/// Median (mean of the two middle values for an even count).
func median(_ a: [Double]) -> Double {
    let s = a.sorted(), n = s.count
    return n % 2 == 1 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2
}
