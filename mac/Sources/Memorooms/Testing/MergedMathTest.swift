// Merged math helpers (Mat3.quatToRot / rotToQuat, BA.toCam / pixel / center) bit-identical to the copies they replaced,
// kept here verbatim as references (BA.rot, Colmap.Model.rot, BA.quat, BA.reproj, Tri.State.cam / squaredPixelError, BA.synthetic).
import Foundation

enum MergedMathTest {
    enum Ref {
        static func rotBA(_ q: [Double]) -> [Double] {
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot(), w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n
            return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
        }
        static func rotColmap(_ q: [Double]) -> Mat3.M3 {
            let n = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot()
            let w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n
            return [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                    2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                    2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
        }
        static func quat(_ R: [Double]) -> [Double] {
            let tr = R[0] + R[4] + R[8]; var q: [Double]
            if tr > 0 { let s = (tr + 1).squareRoot() * 2; q = [0.25 * s, (R[7] - R[5]) / s, (R[2] - R[6]) / s, (R[3] - R[1]) / s] }
            else if R[0] > R[4] && R[0] > R[8] { let s = (1 + R[0] - R[4] - R[8]).squareRoot() * 2; q = [(R[7] - R[5]) / s, 0.25 * s, (R[1] + R[3]) / s, (R[2] + R[6]) / s] }
            else if R[4] > R[8] { let s = (1 + R[4] - R[0] - R[8]).squareRoot() * 2; q = [(R[2] - R[6]) / s, (R[1] + R[3]) / s, 0.25 * s, (R[5] + R[7]) / s] }
            else { let s = (1 + R[8] - R[0] - R[4]).squareRoot() * 2; q = [(R[3] - R[1]) / s, (R[2] + R[6]) / s, (R[5] + R[7]) / s, 0.25 * s] }
            if q[0] < 0 { q = q.map { -$0 } }
            return q
        }
        static func reproj(_ m: BA.Model, _ img: UInt32, _ X: [Double], _ xy: (Double, Double)) -> Double {
            let im = m.images[img]!, R = rotBA(im.q)
            let Xc = (0..<3).map { R[3 * $0] * X[0] + R[3 * $0 + 1] * X[1] + R[3 * $0 + 2] * X[2] + im.t[$0] }
            if Xc[2] <= 1e-9 { return .infinity }
            let K = m.K, x = Xc[0] / Xc[2], y = Xc[1] / Xc[2], r2 = x * x + y * y, rad = 1 + K[4] * r2 + K[5] * r2 * r2
            let u = K[0] * (x * rad + 2 * K[6] * x * y + K[7] * (r2 + 2 * x * x)) + K[2], v = K[1] * (y * rad + K[6] * (r2 + 2 * y * y) + 2 * K[7] * x * y) + K[3]
            return ((u - xy.0) * (u - xy.0) + (v - xy.1) * (v - xy.1)).squareRoot()
        }
        static func cam(_ Rm: [Double], _ t: [Double], _ X: [Double]) -> (Double, Double, Double) {
            (Rm[0] * X[0] + Rm[1] * X[1] + Rm[2] * X[2] + t[0], Rm[3] * X[0] + Rm[4] * X[1] + Rm[5] * X[2] + t[1], Rm[6] * X[0] + Rm[7] * X[1] + Rm[8] * X[2] + t[2])
        }
        static func squaredPixelError(_ K: [Double], _ c: (Double, Double, Double), _ xy: (Double, Double)) -> Double {
            if c.2 < Double.ulpOfOne { return .greatestFiniteMagnitude }
            let x = c.0 / c.2, y = c.1 / c.2, r2 = x * x + y * y, rad = 1 + K[4] * r2 + K[5] * r2 * r2
            let u = K[0] * (x * rad + 2 * K[6] * x * y + K[7] * (r2 + 2 * x * x)) + K[2], v = K[1] * (y * rad + K[6] * (r2 + 2 * y * y) + 2 * K[7] * x * y) + K[3]
            return (u - xy.0) * (u - xy.0) + (v - xy.1) * (v - xy.1)
        }
        static func center(_ R: [Double], _ t: [Double]) -> [Double] { (0..<3).map { k in -(R[k] * t[0] + R[3 + k] * t[1] + R[6 + k] * t[2]) } }
        static func synthetic(nc: Int, np: Int, noise: Double, drop: Double = 0.3, _ g: inout SplitMix) -> BA.Model {
            var m = BA.Model(); m.camId = 1; m.camModel = 4; m.w = 1280; m.h = 960
            m.K = [800, 805, 640, 480, -0.05, 0.01, 0.001, -0.0005]
            func u() -> Double { Double(g.next() % 1_000_000) / 1_000_000 }
            func gauss() -> Double { (-2 * log(max(u(), 1e-12))).squareRoot() * cos(2 * .pi * u()) }
            var Rs = [[Double]](), ts = [[Double]]()
            for k in 0..<nc {
                let a = 2 * Double.pi * Double(k) / Double(nc) * 0.5, C = [4 * sin(a), 0.3 * sin(3 * a), -4 * cos(a)]
                let z = C.map { -$0 / 4.0 }, zn = (z[0] * z[0] + z[1] * z[1] + z[2] * z[2]).squareRoot(), axisZ = z.map { $0 / zn }
                let up = [0.0, 1, 0], x0 = [up[1] * axisZ[2] - up[2] * axisZ[1], up[2] * axisZ[0] - up[0] * axisZ[2], up[0] * axisZ[1] - up[1] * axisZ[0]]
                let xn = (x0[0] * x0[0] + x0[1] * x0[1] + x0[2] * x0[2]).squareRoot(), axisX = x0.map { $0 / xn }
                let axisY = [axisZ[1] * axisX[2] - axisZ[2] * axisX[1], axisZ[2] * axisX[0] - axisZ[0] * axisX[2], axisZ[0] * axisX[1] - axisZ[1] * axisX[0]]
                let R = axisX + axisY + axisZ, t = (0..<3).map { r in -(R[3 * r] * C[0] + R[3 * r + 1] * C[1] + R[3 * r + 2] * C[2]) }
                Rs.append(R); ts.append(t)
                m.images[UInt32(k + 1)] = BA.Img(q: quat(R), t: t, cam: 1, name: "s\(k)", xy: [], pid: [])
            }
            for j in 0..<np {
                let X = [2 * u() - 1, 2 * u() - 1, 2 * u() - 1]; var track = [(UInt32, UInt32)]()
                for k in 0..<nc {
                    var xy = (0.0, 0.0)
                    let R = Rs[k], t = ts[k], Xc = (0..<3).map { R[3 * $0] * X[0] + R[3 * $0 + 1] * X[1] + R[3 * $0 + 2] * X[2] + t[$0] }
                    let K = m.K, x = Xc[0] / Xc[2], y = Xc[1] / Xc[2], r2 = x * x + y * y, rad = 1 + K[4] * r2 + K[5] * r2 * r2
                    xy = (K[0] * (x * rad + 2 * K[6] * x * y + K[7] * (r2 + 2 * x * x)) + K[2] + noise * gauss(),
                          K[1] * (y * rad + K[6] * (r2 + 2 * y * y) + 2 * K[7] * x * y) + K[3] + noise * gauss())
                    if xy.0 < 0 || xy.0 > 1280 || xy.1 < 0 || xy.1 > 960 || u() < drop { continue }
                    let id = UInt32(k + 1); track.append((id, UInt32(m.images[id]!.xy.count)))
                    m.images[id]!.xy.append(xy); m.images[id]!.pid.append(Int64(j + 1))
                }
                if track.count >= 3 { m.points[Int64(j + 1)] = BA.Pt(X: X, rgb: [0, 0, 0], err: 0, track: track) }
                else { for (id, idx) in track { m.images[id]!.pid[Int(idx)] = -1 } }
            }
            return m
        }
    }

    static func test() throws {
        var g = SplitMix(77)
        func u() -> Double { Double(g.next() >> 11) / Double(1 << 53) }
        func value() -> Double { (2 * u() - 1) * pow(10, Double(Int(g.next() % 5)) - 2) }
        func check(_ what: String, _ n: Int, _ pair: (Int) -> (ref: [Double], new: [Double])) throws {
            var bad = 0
            for i in 0..<n {
                let (r, x) = pair(i)
                if r.count != x.count || zip(r, x).contains(where: { $0.bitPattern != $1.bitPattern }) { bad += 1 }
            }
            guard bad == 0 else { throw Fail("FAILED: merged math: \(what): \(bad) of \(n) cases differ") }
            print("  ok: merged math: \(what): \(n) cases bit-identical")
        }
        func quatValue() -> [Double] {                                          // random, axis-aligned and half-turn quaternions (all quat branches)
            switch g.next() % 6 {
            case 0: var q = [0.0, 0, 0, 0]; q[Int(g.next() % 4)] = g.next() % 2 == 0 ? 1 : -1; return q
            case 1: return [1e-3 * value(), value(), value(), value()]
            default: return [value(), value(), value(), value()]
            }
        }
        func arr(_ v: (Double, Double, Double)) -> [Double] { [v.0, v.1, v.2] }
        let N = 20000
        try check("quatToRot vs BA.rot", N) { _ in let q = quatValue(); return (Ref.rotBA(q), Mat3.quatToRot(q)) }
        try check("quatToRot vs Colmap.Model.rot", N) { _ in let q = quatValue(); return (Ref.rotColmap(q), Mat3.quatToRot(q)) }
        try check("rotToQuat vs BA.quat", N) { _ in let R = Ref.rotBA(quatValue()); return (Ref.quat(R), Mat3.rotToQuat(R)) }
        // projection: random poses, points in front of / behind the camera, distorted lens
        let K = [800 + 100 * u(), 805 + 100 * u(), 640 + value(), 480 + value(), 0.1 * value(), 0.01 * value(), 1e-3 * value(), 1e-3 * value()]
        func pose() -> ([Double], [Double]) { (Ref.rotBA(quatValue()), [value(), value(), value()]) }
        try check("toCam vs Tri.State.cam", N) { _ in let (R, t) = pose(), X = [value(), value(), value()]; return (arr(Ref.cam(R, t, X)), arr(BA.toCam(R, t, X))) }
        try check("center vs BA / Tri camera centers", N) { _ in let (R, t) = pose(); return (Ref.center(R, t), BA.center(R, t)) }
        try check("pixel vs Tri.squaredPixelError", N) { _ in
            let (R, t) = pose(), c = BA.toCam(R, t, [value(), value(), value()]), xy = (1280 * u(), 960 * u())
            let new: Double
            if c.2 < Double.ulpOfOne { new = .greatestFiniteMagnitude } else { let (pu, pv) = BA.pixel(K, c); new = (pu - xy.0) * (pu - xy.0) + (pv - xy.1) * (pv - xy.1) }
            return ([Ref.squaredPixelError(K, c, xy)], [new])
        }
        var m = BA.Model(); m.K = K
        for id in 1...50 { let (R, t) = pose(); m.images[UInt32(id)] = BA.Img(q: Mat3.rotToQuat(R), t: t, cam: 1, name: "", xy: [], pid: []) }
        try check("reproj vs BA.reproj", N) { _ in
            let img = UInt32(1 + g.next() % 50), X = [value(), value(), value()], xy = (1280 * u(), 960 * u())
            return ([Ref.reproj(m, img, X, xy)], [BA.reproj(m, img, X, xy)])
        }
        // synthetic scene: same random sequence, same observations
        for seed: UInt64 in [1, 2, 3] {
            var g1 = SplitMix(seed), g2 = SplitMix(seed)
            let a = Ref.synthetic(nc: 12, np: 400, noise: 0.5, &g1), b = BA.synthetic(nc: 12, np: 400, noise: 0.5, &g2)
            func flat(_ m: BA.Model) -> [Double] {
                var out = [Double]()
                for id in m.images.keys.sorted() {
                    let im = m.images[id]!; out += im.q + im.t + im.xy.flatMap { [$0.0, $0.1] } + im.pid.map { Double($0) }
                }
                for pid in m.points.keys.sorted() { let p = m.points[pid]!; out += [Double(pid)] + p.X + p.track.flatMap { [Double($0.0), Double($0.1)] } }
                return out
            }
            try check("synthetic (seed \(seed)) vs BA.synthetic", 1) { _ in (flat(a) + [Double(bitPattern: g1.s)], flat(b) + [Double(bitPattern: g2.s)]) }
        }
    }
}
