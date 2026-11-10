// Global positioning (GPU counterpart of GlobalPositioner in COLMAP's global_mapper, which runs Ceres on a single CPU core).
// Like GLOMAP / COLMAP: fixed rotations (from rotation averaging), for each observation the BATA residual r = v - s (X - c): v = ray
// direction in the world (Rᵀ · undistorted observation, unit), c = camera center, X = point, s = observation scale (>= 1e-5).
// Huber loss 0.1 (camera with known focal length), random start 100 · U(-1, 1), scales 1, one scale fixed; LM up to 100 iterations,
// a decrease < 1e-5 terminates. Step like Ceres SPARSE_NORMAL_CHOLESKY: scales eliminated analytically (1×1 per observation, on the GPU),
// points in 3×3 blocks, the camera-center system (3 per image) assembled in double on the CPU and solved with sparse Cholesky (Accelerate),
// damping and trust radius as in BA.swift. After solving, filters like GlobalMapper::GlobalPositioning: angle > 2°, angle > 1°
// (known focal length), triangulation angle < 1°, normalized error > 0.1, normalization.
import Accelerate
import Foundation
import Metal

enum GP {
    static let src = """
    #include <metal_stdlib>
    using namespace metal;
    struct Par { uint nObs, nPt, nCam, fixedObs; float delta, mu; uint jac; };
    constant uint JS = 12;                                                    // per observation: B 6 | e 3 | a | ws² | w

    // Observation: d = X - c, r = v - s d, Huber weight; with jac: after scale elimination B = w s² (I - w d dᵀ / a), e = w s (r - w d (dᵀr) / a),
    // a = w |d|² (+ damping); fixed scale: B = w s² I, e = w s r.
    kernel void glin(device const float* C [[buffer(0)]], device const float* X [[buffer(1)]], device const float* S [[buffer(2)]],
                     device const uint* oc [[buffer(3)]], device const uint* op [[buffer(4)]], device const float* V [[buffer(5)]],
                     device float* J [[buffer(6)]], device float* cost [[buffer(7)]], constant Par& P [[buffer(8)]], uint i [[thread_position_in_grid]]) {
        if (i >= P.nObs) return;
        const uint c = oc[i], p = op[i];
        const float3 d = float3(X[3 * p], X[3 * p + 1], X[3 * p + 2]) - float3(C[3 * c], C[3 * c + 1], C[3 * c + 2]);
        const float s = S[i]; const float3 r = float3(V[3 * i], V[3 * i + 1], V[3 * i + 2]) - s * d;
        const float s2 = dot(r, r); float w = 1, rho = s2;
        if (s2 > P.delta * P.delta) { const float n = sqrt(s2); w = P.delta / n; rho = 2 * P.delta * n - P.delta * P.delta; }
        cost[i] = 0.5f * rho;
        if (!P.jac) return;
        device float* j = J + JS * i;
        const float dd = dot(d, d), ws2 = w * s * s;
        if (i == P.fixedObs) {
            j[0] = ws2; j[1] = 0; j[2] = 0; j[3] = ws2; j[4] = 0; j[5] = ws2;
            j[6] = w * s * r.x; j[7] = w * s * r.y; j[8] = w * s * r.z; j[9] = 0;
        } else {
            const float a = w * dd + P.mu * clamp(w * dd, 1e-6f, 1e32f), k = w / a, dr = dot(d, r);
            j[0] = ws2 * (1 - k * d.x * d.x); j[1] = -ws2 * k * d.x * d.y; j[2] = -ws2 * k * d.x * d.z;
            j[3] = ws2 * (1 - k * d.y * d.y); j[4] = -ws2 * k * d.y * d.z; j[5] = ws2 * (1 - k * d.z * d.z);
            const float3 e = w * s * (r - k * d * dr);
            j[6] = e.x; j[7] = e.y; j[8] = e.z; j[9] = a;
        }
        j[10] = ws2; j[11] = w;
    }

    // Scale step δs = w (dᵀr + s dᵀ(δc - δX)) / a and predicted decrease ½ w (|r|² - |r + s (δc - δX) - d δs|²).
    kernel void gds(device const float* C [[buffer(0)]], device const float* X [[buffer(1)]], device const float* S [[buffer(2)]],
                    device const uint* oc [[buffer(3)]], device const uint* op [[buffer(4)]], device const float* V [[buffer(5)]],
                    device const float* J [[buffer(6)]], device const float* dc [[buffer(7)]], device const float* dX [[buffer(8)]],
                    device float* ds [[buffer(9)]], device float* pred [[buffer(10)]], constant Par& P [[buffer(11)]], uint i [[thread_position_in_grid]]) {
        if (i >= P.nObs) return;
        const uint c = oc[i], p = op[i];
        const float3 d = float3(X[3 * p], X[3 * p + 1], X[3 * p + 2]) - float3(C[3 * c], C[3 * c + 1], C[3 * c + 2]);
        const float s = S[i]; const float3 r = float3(V[3 * i], V[3 * i + 1], V[3 * i + 2]) - s * d;
        device const float* j = J + JS * i; const float w = j[11];
        const float3 dd = float3(dc[3 * c], dc[3 * c + 1], dc[3 * c + 2]) - float3(dX[3 * p], dX[3 * p + 1], dX[3 * p + 2]);
        const float st = i == P.fixedObs ? 0 : w * (dot(d, r) + s * dot(d, dd)) / j[9];
        ds[i] = st;
        const float3 rn = r + s * dd - d * st;
        pred[i] = 0.5f * w * (dot(r, r) - dot(rn, rn));
    }
    """

    static let DELTA: Float = 0.1, MAX_ITER = 100, FTOL = 1e-5, MIN_VIEWS = 3

    /// Global positioning for a model with rotations and tracks (positions and points arbitrary); modifies the model in place.
    static func solve(_ m: inout BA.Model, seed: UInt64 = 0) throws {
        let gpu = GPU.shared; try gpu.load(src)
        let t0 = Date()
        let imgIds = m.images.keys.sorted(), nCam = imgIds.count, ci = Dictionary(uniqueKeysWithValues: imgIds.enumerated().map { ($1, $0) })
        let Rs = imgIds.map { BA.rot(m.images[$0]!.q) }
        let und = Dictionary(uniqueKeysWithValues: imgIds.map { id in (id, m.images[id]!.xy.map { BA.undistort(m.K, $0) }) })
        var ptIds = [Int64](), oc = [UInt32](), op = [UInt32](), V = [Float]()
        for pid in m.points.keys.sorted() {
            let p = m.points[pid]!; if p.track.count < MIN_VIEWS { continue }
            let k = UInt32(ptIds.count); var any = false
            for (img, idx) in p.track {
                guard let u = und[img]![Int(idx)] else { continue }            // like COLMAP: feature without undistortion skipped
                let n = (u.0 * u.0 + u.1 * u.1 + 1).squareRoot(), ray = [u.0 / n, u.1 / n, 1 / n], R = Rs[ci[img]!]
                for a in 0..<3 { V.append(Float(R[a] * ray[0] + R[3 + a] * ray[1] + R[6 + a] * ray[2])) }   // Rᵀ · ray
                oc.append(UInt32(ci[img]!)); op.append(k); any = true
            }
            if any { ptIds.append(pid) }
        }
        let nPt = ptIds.count, nObs = oc.count
        // observation order by image (ranges for gcam/gsx2), point observation lists
        let order = (0..<nObs).sorted { oc[$0] < oc[$1] || (oc[$0] == oc[$1] && op[$0] < op[$1]) }
        let ocs = order.map { oc[$0] }, ops = order.map { op[$0] }, Vs = order.flatMap { [V[3 * $0], V[3 * $0 + 1], V[3 * $0 + 2]] }
        var cOff = [UInt32](repeating: 0, count: nCam + 1), pOff = [UInt32](repeating: 0, count: nPt + 1)
        for i in 0..<nObs { cOff[Int(ocs[i]) + 1] += 1; pOff[Int(ops[i]) + 1] += 1 }
        for i in 0..<nCam { cOff[i + 1] += cOff[i] }
        for i in 0..<nPt { pOff[i + 1] += pOff[i] }
        var fill = Array(pOff.prefix(nPt)), pObs = [UInt32](repeating: 0, count: nObs)
        for i in 0..<nObs { pObs[Int(fill[Int(ops[i])])] = UInt32(i); fill[Int(ops[i])] += 1 }
        let fixedObs = Int(pObs[Int(pOff[0])])                                // first scale of the first point fixed (like COLMAP)
        // start: centers and points 100 · U(-1, 1), scales 1
        var g = SplitMix(seed)
        func u() -> Double { 2 * Double(g.next() >> 11) / Double(1 << 53) - 1 }
        var Cd = (0..<(3 * nCam)).map { _ in 100 * u() }, Xd = (0..<(3 * nPt)).map { _ in 100 * u() }, Sd = [Double](repeating: 1, count: nObs)
        let bOC = gpu.buf(ocs), bOP = gpu.buf(ops), bV = gpu.buf(Vs), bCOff = gpu.buf(cOff), bPOff = gpu.buf(pOff), bPObs = gpu.buf(pObs)
        let bC = gpu.zeros(12 * nCam), bX = gpu.zeros(12 * nPt), bS = gpu.zeros(4 * nObs), bJ = gpu.zeros(4 * 12 * nObs), bCost = gpu.zeros(4 * nObs)
        let bXv = gpu.zeros(12 * nCam), bDX = gpu.zeros(12 * nPt), bDS = gpu.zeros(4 * nObs), bPred = gpu.zeros(4 * nObs)
        func par(_ mu: Double, _ jac: Bool) -> Data {
            var d = [UInt32(nObs), UInt32(nPt), UInt32(nCam), UInt32(fixedObs)].withUnsafeBytes { Data($0) }
            withUnsafeBytes(of: DELTA) { d.append(contentsOf: $0) }; withUnsafeBytes(of: Float(mu)) { d.append(contentsOf: $0) }
            withUnsafeBytes(of: UInt32(jac ? 1 : 0)) { d.append(contentsOf: $0) }
            return d
        }
        func upload(_ C: [Double], _ X: [Double], _ S: [Double]) {
            let c = bC.contents().assumingMemoryBound(to: Float.self), x = bX.contents().assumingMemoryBound(to: Float.self), s = bS.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<C.count { c[i] = Float(C[i]) }; for i in 0..<X.count { x[i] = Float(X[i]) }; for i in 0..<S.count { s[i] = Float(S[i]) }
        }
        func sum(_ b: MTLBuffer, _ n: Int) -> Double { let p = b.contents().assumingMemoryBound(to: Float.self); var s = 0.0; for i in 0..<n { s += Double(p[i]) }; return s }
        func cost(_ mu: Double, _ jac: Bool) -> Double {
            gpu.run("glin", nObs, [bC, bX, bS, bOC, bOP, bV, bJ, bCost, par(mu, jac)]); return sum(bCost, nObs)
        }
        // structure of S (3×3 camera-center blocks, lower triangle, block columns): column a - row a and images cf > a sharing a point
        var colStart = [Int](), rowIdx = [Int32]()
        let T = 16, chunkC = (nCam + T - 1) / T, chunkP = (nPt + T - 1) / T, cOffL = cOff
        do {
            var col = [[Int32]](repeating: [], count: nCam)
            col.withUnsafeMutableBufferPointer { cp in ocs.withUnsafeBufferPointer { oc in ops.withUnsafeBufferPointer { op in
            pOff.withUnsafeBufferPointer { po in pObs.withUnsafeBufferPointer { pO in
                DispatchQueue.concurrentPerform(iterations: T) { t in
                    var tmp = [Int32]()
                    for a in min(nCam, t * chunkC)..<min(nCam, (t + 1) * chunkC) {
                        tmp.removeAll(keepingCapacity: true)
                        for o in Int(cOffL[a])..<Int(cOffL[a + 1]) { let q = Int(op[o])
                            for e in Int(po[q])..<Int(po[q + 1]) { let cf = Int32(oc[Int(pO[e])]); if cf > Int32(a) { tmp.append(cf) } } }
                        tmp.sort(); var u = [Int32](); u.reserveCapacity(tmp.count); var last: Int32 = -1
                        for v in tmp where v != last { u.append(v); last = v }
                        cp[a] = u
                    }
                }
            } } } } }
            colStart = [0]
            for a in 0..<nCam { rowIdx.append(Int32(a)); rowIdx += col[a]; colStart.append(rowIdx.count) }
        }
        /// LM step: observation blocks from the GPU (B 3×3 symmetric, e, ws²), on the CPU in double: inverses of point blocks A = Σ B + μ D,
        /// h = A⁻¹ g, Schur complement S = Hcc - Σ B A⁻¹ B (parallel over columns), Jacobi scaling, sparse Cholesky, points
        /// δX = -h + A⁻¹ Σ B δc. nil when the factorization failed (matrix nearly singular at very small damping - as in Ceres).
        func directStep(_ mu: Double) -> (x: [Double], dX: [Double])? {
            let J = bJ.contents().assumingMemoryBound(to: Float.self), nv = 3 * nCam, nb = rowIdx.count
            let damp = { (d: Double) in mu * min(max(d, 1e-6), 1e32) }
            var Ai = [Double](repeating: 0, count: 9 * nPt), h = [Double](repeating: 0, count: 3 * nPt), okP = [Bool](repeating: false, count: nPt)
            Ai.withUnsafeMutableBufferPointer { aip in h.withUnsafeMutableBufferPointer { hp in okP.withUnsafeMutableBufferPointer { okp in
            pOff.withUnsafeBufferPointer { po in pObs.withUnsafeBufferPointer { pO in
                DispatchQueue.concurrentPerform(iterations: T) { t in
                    var H = [Double](repeating: 0, count: 9)
                    for p in min(nPt, t * chunkP)..<min(nPt, (t + 1) * chunkP) {
                        for k in 0..<9 { H[k] = 0 }
                        var g = (0.0, 0.0, 0.0), D = 0.0
                        for e in Int(po[p])..<Int(po[p + 1]) {
                            let j = J + 12 * Int(pO[e])
                            H[0] += Double(j[0]); H[1] += Double(j[1]); H[2] += Double(j[2]); H[4] += Double(j[3]); H[5] += Double(j[4]); H[8] += Double(j[5])
                            g.0 -= Double(j[6]); g.1 -= Double(j[7]); g.2 -= Double(j[8]); D += Double(j[10])
                        }
                        H[3] = H[1]; H[6] = H[2]; H[7] = H[5]
                        let dm = damp(D); H[0] += dm; H[4] += dm; H[8] += dm
                        let inv = inv3(H); if inv[0] == 0 && inv[4] == 0 && inv[8] == 0 { continue }
                        for k in 0..<9 { aip[9 * p + k] = inv[k] }
                        for q in 0..<3 { hp[3 * p + q] = inv[3 * q] * g.0 + inv[3 * q + 1] * g.1 + inv[3 * q + 2] * g.2 }
                        okp[p] = true
                    }
                }
            } } } } }
            var V = [Double](repeating: 0, count: 9 * nb), b = [Double](repeating: 0, count: nv), Dc = [Double](repeating: 0, count: nv)
            V.withUnsafeMutableBufferPointer { vp in b.withUnsafeMutableBufferPointer { bp in Dc.withUnsafeMutableBufferPointer { dcp in
            Ai.withUnsafeBufferPointer { aip in h.withUnsafeBufferPointer { hp in okP.withUnsafeBufferPointer { okp in
            ocs.withUnsafeBufferPointer { oc in ops.withUnsafeBufferPointer { op in pOff.withUnsafeBufferPointer { po in pObs.withUnsafeBufferPointer { pO in
            colStart.withUnsafeBufferPointer { cst in rowIdx.withUnsafeBufferPointer { rix in
                DispatchQueue.concurrentPerform(iterations: T) { t in
                    var M = [Double](repeating: 0, count: 9), B = [Double](repeating: 0, count: 9), Bf = [Double](repeating: 0, count: 9)
                    for a in min(nCam, t * chunkC)..<min(nCam, (t + 1) * chunkC) {
                        let dpos = cst[a]
                        for o in Int(cOffL[a])..<Int(cOffL[a + 1]) {
                            let j = J + 12 * o, p = Int(op[o])
                            B[0] = Double(j[0]); B[1] = Double(j[1]); B[2] = Double(j[2]); B[3] = B[1]; B[4] = Double(j[3]); B[5] = Double(j[4]); B[6] = B[2]; B[7] = B[5]; B[8] = Double(j[5])
                            let e = (Double(j[6]), Double(j[7]), Double(j[8]))
                            for k in 0..<3 { dcp[3 * a + k] += Double(j[10]); for n in 0..<3 { vp[9 * dpos + 3 * n + k] += B[3 * k + n] } }
                            bp[3 * a] -= e.0; bp[3 * a + 1] -= e.1; bp[3 * a + 2] -= e.2
                            if !okp[p] { continue }
                            let A = aip.baseAddress! + 9 * p, hh = hp.baseAddress! + 3 * p
                            for k in 0..<3 { bp[3 * a + k] -= B[3 * k] * hh[0] + B[3 * k + 1] * hh[1] + B[3 * k + 2] * hh[2] }
                            for r in 0..<3 { for n in 0..<3 { M[3 * r + n] = A[3 * r] * B[n] + A[3 * r + 1] * B[3 + n] + A[3 * r + 2] * B[6 + n] } }   // A⁻¹ B
                            for ee in Int(po[p])..<Int(po[p + 1]) {                 // blocks (cf, a), cf >= a (cf == a: diagonal, also f == o)
                                let f = Int(pO[ee]), cf = Int(oc[f]); if cf < a { continue }
                                let jf = J + 12 * f
                                Bf[0] = Double(jf[0]); Bf[1] = Double(jf[1]); Bf[2] = Double(jf[2]); Bf[3] = Bf[1]; Bf[4] = Double(jf[3]); Bf[5] = Double(jf[4]); Bf[6] = Bf[2]; Bf[7] = Bf[5]; Bf[8] = Double(jf[5])
                                var pos = dpos
                                if cf != a {
                                    var lo = cst[a] + 1, hi = cst[a + 1] - 1
                                    while lo < hi { let mid = (lo + hi) / 2; if rix[mid] < Int32(cf) { lo = mid + 1 } else { hi = mid } }
                                    pos = lo
                                }
                                for m in 0..<3 { for n in 0..<3 { vp[9 * pos + 3 * n + m] -= Bf[3 * m] * M[n] + Bf[3 * m + 1] * M[3 + n] + Bf[3 * m + 2] * M[6 + n] } }
                            }
                        }
                    }
                }
            } } } } } } } } } } } }
            // damping, Jacobi scaling, sparse Cholesky
            for a in 0..<nCam { for k in 0..<3 { V[9 * colStart[a] + 4 * k] += damp(Dc[3 * a + k]) } }
            var sc = [Double](repeating: 1, count: nv)
            for a in 0..<nCam { for k in 0..<3 { let d = V[9 * colStart[a] + 4 * k]; sc[3 * a + k] = d > 0 ? 1 / d.squareRoot() : 1 } }
            for a in 0..<nCam { for pos in colStart[a]..<colStart[a + 1] { let r = Int(rowIdx[pos])
                for m in 0..<3 { for n in 0..<3 { V[9 * pos + 3 * n + m] *= sc[3 * r + m] * sc[3 * a + n] } } } }
            for i in 0..<nv { b[i] *= sc[i] }
            var x = [Double](repeating: 0, count: nv)
            let ok: Bool = colStart.withUnsafeMutableBufferPointer { cs in rowIdx.withUnsafeMutableBufferPointer { ri in V.withUnsafeMutableBufferPointer { vp in
                var attr = SparseAttributes_t(); attr.kind = SparseSymmetric; attr.triangle = SparseLowerTriangle
                let st = SparseMatrixStructure(rowCount: Int32(nCam), columnCount: Int32(nCam), columnStarts: cs.baseAddress!, rowIndices: ri.baseAddress!, attributes: attr, blockSize: 3)
                let sym = SparseFactor(SparseFactorizationCholesky, st), A = SparseMatrix_Double(structure: st, data: vp.baseAddress!), f = SparseFactor(sym, A)
                defer { SparseCleanup(f); SparseCleanup(sym) }
                if f.status != SparseStatusOK { if BA.debug { print("    GP Cholesky: status \(f.status.rawValue), μ \(mu)") }; return false }
                b.withUnsafeMutableBufferPointer { bp in x.withUnsafeMutableBufferPointer { xp in
                    SparseSolve(f, DenseVector_Double(count: Int32(nv), data: bp.baseAddress!), DenseVector_Double(count: Int32(nv), data: xp.baseAddress!)) } }
                return true
            } } }
            if !ok || x.contains(where: { !$0.isFinite }) { return nil }
            for i in 0..<nv { x[i] *= sc[i] }
            var dX = [Double](repeating: 0, count: 3 * nPt)
            dX.withUnsafeMutableBufferPointer { dxp in Ai.withUnsafeBufferPointer { aip in h.withUnsafeBufferPointer { hp in okP.withUnsafeBufferPointer { okp in
            ocs.withUnsafeBufferPointer { oc in pOff.withUnsafeBufferPointer { po in pObs.withUnsafeBufferPointer { pO in x.withUnsafeBufferPointer { xp in
                DispatchQueue.concurrentPerform(iterations: T) { t in
                    for p in min(nPt, t * chunkP)..<min(nPt, (t + 1) * chunkP) where okp[p] {
                        var s = (0.0, 0.0, 0.0)
                        for e in Int(po[p])..<Int(po[p + 1]) {
                            let o = Int(pO[e]), c = Int(oc[o]), j = J + 12 * o, xc = (xp[3 * c], xp[3 * c + 1], xp[3 * c + 2])
                            s.0 += Double(j[0]) * xc.0 + Double(j[1]) * xc.1 + Double(j[2]) * xc.2
                            s.1 += Double(j[1]) * xc.0 + Double(j[3]) * xc.1 + Double(j[4]) * xc.2
                            s.2 += Double(j[2]) * xc.0 + Double(j[4]) * xc.1 + Double(j[5]) * xc.2
                        }
                        let A = aip.baseAddress! + 9 * p
                        for q in 0..<3 { dxp[3 * p + q] = -hp[3 * p + q] + A[3 * q] * s.0 + A[3 * q + 1] * s.1 + A[3 * q + 2] * s.2 }
                    }
                }
            } } } } } } } }
            return (x, dX)
        }
        var radius = 1e4, vfac = 2.0, it = 0, needLin = true, cost0 = 0.0, first = -1.0
        while it < MAX_ITER {
            it += 1
            let mu = 1 / radius
            if needLin { upload(Cd, Xd, Sd); cost0 = cost(mu, true); if first < 0 { first = cost0 }; needLin = false }
            else { _ = cost(mu, true) }                                       // damping changes a (scale elimination)
            guard let (x, dXd) = directStep(mu) else { radius /= vfac; vfac *= 2; if radius < 1e-32 { break }; continue }
            let xv = bXv.contents().assumingMemoryBound(to: Float.self); for i in 0..<(3 * nCam) { xv[i] = Float(x[i]) }
            let dX = bDX.contents().assumingMemoryBound(to: Float.self); for i in 0..<(3 * nPt) { dX[i] = Float(dXd[i]) }
            gpu.run("gds", nObs, [bC, bX, bS, bOC, bOP, bV, bJ, bXv, bDX, bDS, bPred, par(mu, true)])
            let pred = sum(bPred, nObs), dsp = bDS.contents().assumingMemoryBound(to: Float.self)
            var C1 = Cd, X1 = Xd, S1 = Sd
            for i in 0..<(3 * nCam) { C1[i] += x[i] }
            for i in 0..<(3 * nPt) { X1[i] += dXd[i] }
            for i in 0..<nObs { S1[i] = max(1e-5, Sd[i] + Double(dsp[i])) }
            upload(C1, X1, S1)
            let cost1 = cost(mu, false)
            let rho = pred > 0 ? (cost0 - cost1) / pred : -1
            if BA.debug { print(String(format: "    GP LM %d: μ %.3g, cost %.6g -> %.6g, ρ %.3f", it, mu, cost0, cost1, rho)) }
            if rho > 1e-3 {
                let dec = cost0 - cost1
                Cd = C1; Xd = X1; Sd = S1; needLin = true
                radius = min(1e16, radius / max(1.0 / 3, 1 - pow(2 * rho - 1, 3))); vfac = 2
                cost0 = cost1
                if dec <= FTOL * (cost0 + dec) { break }
            } else {
                radius /= vfac; vfac *= 2; upload(Cd, Xd, Sd)
                if radius < 1e-32 { break }
            }
        }
        // back into the model: t = -R c, points
        for (i, id) in imgIds.enumerated() {
            let R = Rs[i], c = Array(Cd[(3 * i)..<(3 * i + 3)])
            m.images[id]!.t = (0..<3).map { -(R[3 * $0] * c[0] + R[3 * $0 + 1] * c[1] + R[3 * $0 + 2] * c[2]) }
        }
        for (k, pid) in ptIds.enumerated() { m.points[pid]!.X = Array(Xd[(3 * k)..<(3 * k + 3)]) }
        print(String(format: "  global positioning: %d images, %d points, %d observations; cost %.4g -> %.4g, LM %d; %.1f s",
                     nCam, nPt, nObs, first, cost0, it, Date().timeIntervalSince(t0)))
    }

    static func inv3(_ A: [Double]) -> [Double] {
        let a = A[0], b = A[1], c = A[2], d = A[3], e = A[4], f = A[5], g = A[6], h = A[7], k = A[8]
        let det = a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g)
        if abs(det) < 1e-300 { return [Double](repeating: 0, count: 9) }
        let i = 1 / det
        return [(e * k - f * h) * i, (c * h - b * k) * i, (b * f - c * e) * i, (f * g - d * k) * i, (a * k - c * g) * i, (c * d - a * f) * i,
                (d * h - e * g) * i, (b * g - a * h) * i, (a * e - b * d) * i]
    }

    // MARK: post-positioning filters (like GlobalMapper::GlobalPositioning)

    /// Angular error of an observation (rad) like CalculateAngularReprojectionError: angle between the ray and the point direction (π when there is no undistortion).
    static func filterAngular(_ m: inout BA.Model, _ maxDeg: Double, deletePoints: Bool) -> Int {
        var removed = 0, R = [UInt32: [Double]](), und = [UInt32: [(Double, Double)?]]()
        for (id, im) in m.images { R[id] = BA.rot(im.q); und[id] = im.xy.map { BA.undistort(m.K, $0) } }
        let maxR = maxDeg * .pi / 180
        for pid in Array(m.points.keys) {
            var p = m.points[pid]!; var keep = [(UInt32, UInt32)](), del = [(UInt32, UInt32)]()
            for (img, idx) in p.track {
                let Rm = R[img]!, t = m.images[img]!.t
                let Xc = (0..<3).map { Rm[3 * $0] * p.X[0] + Rm[3 * $0 + 1] * p.X[1] + Rm[3 * $0 + 2] * p.X[2] + t[$0] }
                var e = Double.pi
                if let u = und[img]![Int(idx)] {
                    let n = (u.0 * u.0 + u.1 * u.1 + 1).squareRoot(), nx = (Xc[0] * Xc[0] + Xc[1] * Xc[1] + Xc[2] * Xc[2]).squareRoot()
                    e = acos(min(1, max(-1, (u.0 * Xc[0] + u.1 * Xc[1] + Xc[2]) / (n * nx))))
                }
                if e > maxR { del.append((img, idx)) } else { keep.append((img, idx)) }
            }
            if del.isEmpty { continue }
            // as FilterPoints3DWithLargeReprojectionError: point removed when < 2 would remain; as DeleteObservation one by one: the same
            if keep.count < 2 || (deletePoints && del.count >= p.track.count - 1) {
                removed += p.track.count; for (img, idx) in p.track { m.images[img]!.pid[Int(idx)] = -1 }; m.points[pid] = nil
            } else {
                removed += del.count; for (img, idx) in del { m.images[img]!.pid[Int(idx)] = -1 }; p.track = keep; m.points[pid] = p
            }
        }
        return removed
    }

    static func postFilter(_ m: inout BA.Model) {
        let a = filterAngular(&m, 2 * 1.0, deletePoints: true)
        let b = filterAngular(&m, 1.0, deletePoints: false)                  // camera with known focal length
        let c = BA.filterAngle(&m, BA.MIN_TRI_DEG)
        let d = BA.filterReproj(&m, 10 * BA.MAX_NORM_ERR)
        BA.normalize(&m)
        print("  post-positioning filters: angle > 2° \(a), > 1° \(b), small triangulation angle \(c) points, normalized error \(d); \(m.points.count) points remain")
    }

    /// livesplat gp <model with rotations and tracks> <output>
    static func run(input: String, output: String, seed: UInt64 = 0) throws {
        let t = Date()
        var m = try BA.load(input)
        print("model: \(m.images.count) images, \(m.points.count) tracks")
        try solve(&m, seed: seed)
        postFilter(&m)
        try BA.save(m, output, rigs: "\(input)/rigs.bin")
        print(String(format: "DONE: %.0f s", Date().timeIntervalSince(t)))
    }

    // MARK: check (modeled on estimators/global_positioning_test.cc: true rotations, positions recovered from a random start)

    static func test() throws {
        var g = SplitMix(5), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("FAILED: \(what)") }; ok += 1; print("  ok: \(what)") }
        for (noise, tol) in [(0.0, 1e-4), (0.5, 0.02)] {
            let truth = BA.synthetic(nc: 30, np: 2000, noise: noise, &g); var m = truth
            for id in m.images.keys { m.images[id]!.t = [0, 0, 0] }           // as in the COLMAP test: only rotations are kept
            let t = Date(); try solve(&m, seed: 42)
            let (rot, cen) = BA.poseError(m, truth)
            try expect(rot < 1e-5 && cen < tol, String(format: "noise %.1f px: camera centers max %.2e (threshold %.0e, scene ~8), %.1f s", noise, cen, tol, Date().timeIntervalSince(t)))
        }
        print("global positioning checks: \(ok) ok")
    }
}
