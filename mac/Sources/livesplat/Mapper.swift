// Początek mappera (6.11, zamiast colmap geometric_verifier, view_graph_calibrator i pierwszej części global_mapper): z cech
// i dopasowań do modelu z obrotami i śladami, dalej GP.swift, BA.swift, Tri.swift.
// 1. Weryfikacja geometryczna każdej pary (Geom.swift) bez znanej ogniskowej: F i H, konfiguracja, inliery; zapis do bazy.
// 2. Kalibracja ogniskowej z grafu widoków (Fetzer; jak view_graph_calibrator): residua z F każdej pary, strata Cauchy 0.01,
//    jedna kamera -> jedna niewiadoma, minimum znajdowane globalnie (siatka log + złoty podział) zamiast lokalnie jak Ceres;
//    pary z błędem kalibracji > 2 zdegenerowane, reszta skalibrowana (E = KᵀFK) i re-estymowana ze znaną kamerą (próg 1 px,
//    >= 30 inlierów, udział >= 0.25, z pozą względną).
// 3. Graf póz (pary z pozą), największa spójna składowa, uśrednianie obrotów jak RotationEstimator: start z maksymalnego drzewa
//    rozpinającego (wagi = liczba inlierów), L1 (ADMM, do 5 rund) i IRLS (Geman-McClure, σ 5°, do 100 rund), cechowanie
//    pierwszym zdjęciem; filtr par o błędzie obrotu > 10°, znów największa składowa i doprecyzowanie bez inicjalizacji.
// 4. Ślady: find-union po inlierach ważnych par, spójność w zdjęciu 10 px, >= 3 i <= 100 zdjęć; model: obroty, pozycje 0, punkty 0.
import Accelerate
import Foundation
import SQLite3

enum Mapper {
    typealias M3 = Geom.M3
    typealias V3 = Geom.V3
    typealias P2 = Geom.P2
    struct Pair { let a: UInt32, b: UInt32; var matches: [(UInt32, UInt32)]; var g: Geom.TVG }

    static let MIN_INLIERS = 15, MAX_CALIB_ERR = 2.0, CAUCHY = 0.01, MAX_ROT_ERR_DEG = 10.0, MIN_MODEL = 3
    static let TRACK_CONSISTENCY = 10.0, TRACK_MIN_VIEWS = 3, TRACK_MAX_VIEWS = 100

    // MARK: 1. weryfikacja

    /// Geometria każdej pary równolegle (ziarno = pair_id: wynik powtarzalny). calibrated: ze znaną kamerą (E) zamiast F.
    static func verify(_ pairs: [(UInt32, UInt32, [(UInt32, UInt32)])], kp: [UInt32: [P2]], lens: Geom.Lens, calibrated: Bool, opts: Geom.Opts = Geom.Opts()) -> [Pair] {
        let gs = Geom.verifyBatch(pairs.map { (kp[$0.0]!, kp[$0.1]!, $0.2) }, lens: lens, calibrated: calibrated, opts, seeds: pairs.map { UInt64(Match.DB.pairId($0.0, $0.1)) })
        return (0..<pairs.count).map { Pair(a: pairs[$0].0, b: pairs[$0].1, matches: pairs[$0].2, g: gs[$0]) }
    }

    // MARK: 2. kalibracja ogniskowej (estimators/cost_functions/calibration.h)

    /// Współczynniki Fetzera pary z F i punktu głównego: (d01, d12).
    static func fetzer(_ F: M3, _ cx: Double, _ cy: Double) -> ([Double], [Double]) {
        let K: M3 = [1, 0, cx, 0, 1, cy, 0, 0, 1], G = Geom.mul(Geom.mul(Geom.tr(K), F), K)
        let (U, s, V) = Geom.svd3(G)
        let v0 = (V[0], V[3], V[6]), v1 = (V[1], V[4], V[7]), u0 = (U[0], U[3], U[6]), u1 = (U[1], U[4], U[7])
        let ai = [s[0] * s[0] * (v0.0 * v0.0 + v0.1 * v0.1), s[0] * s[1] * (v0.0 * v1.0 + v0.1 * v1.1), s[1] * s[1] * (v1.0 * v1.0 + v1.1 * v1.1)]
        let aj = [u1.0 * u1.0 + u1.1 * u1.1, -(u0.0 * u1.0 + u0.1 * u1.1), u0.0 * u0.0 + u0.1 * u0.1]
        let bi = [s[0] * s[0] * v0.2 * v0.2, s[0] * s[1] * v0.2 * v1.2, s[1] * s[1] * v1.2 * v1.2]
        let bj = [u1.2 * u1.2, -(u0.2 * u1.2), u0.2 * u0.2]
        func d(_ u: Int, _ v: Int) -> [Double] { [ai[u] * aj[v] - ai[v] * aj[u], ai[u] * bj[v] - ai[v] * bj[u], bi[u] * aj[v] - bi[v] * aj[u], bi[u] * bj[v] - bi[v] * bj[u]] }
        return (d(1, 0), d(2, 1))
    }
    /// Residua Fetzera (r1, r2) dla wspólnej ogniskowej f.
    @inline(__always) static func fetzerRes(_ d01: [Double], _ d12: [Double], _ f2: Double) -> (Double, Double) {
        var den1 = f2 * d01[0] + d01[1]; if den1 == 0 { den1 = 1e-6 }
        let K1 = -(f2 * d01[2] + d01[3]) / den1
        var den2 = f2 * d12[0] + d12[2]; if den2 == 0 { den2 = 1e-6 }
        let K2 = -(f2 * d12[1] + d12[3]) / den2
        return ((f2 - K1) / f2, (f2 - K2) / f2)
    }

    /// Ogniskowa ze wszystkich par nieskalibrowanych z F: minimum Σ Cauchy(r1² + r2²) (skala 0.01) po f w [f0/10, 10 f0]
    /// (siatka 600 punktów w skali log, potem złoty podział); zwraca f i błędy kalibracji par (r1² + r2²).
    static func calibrateFocal(_ pairs: [Pair], f0: Double, cx: Double, cy: Double) -> (f: Double, errors: [Int: Double]) {
        var coef = [(Int, [Double], [Double])]()
        for (i, p) in pairs.enumerated() where p.g.config == .uncalibrated { if let F = p.g.F { let (d01, d12) = fetzer(F, cx, cy); coef.append((i, d01, d12)) } }
        guard !coef.isEmpty else { return (f0, [:]) }
        let a2 = CAUCHY * CAUCHY
        func cost(_ f: Double) -> Double {
            let f2 = f * f; var c = 0.0
            for (_, d01, d12) in coef { let (r1, r2) = fetzerRes(d01, d12, f2); c += a2 * log(1 + (r1 * r1 + r2 * r2) / a2) }
            return c
        }
        let lo = log(f0 / 10), hi = log(f0 * 10), N = 600
        var best = (0, Double.greatestFiniteMagnitude)
        for k in 0...N { let c = cost(exp(lo + (hi - lo) * Double(k) / Double(N))); if c < best.1 { best = (k, c) } }
        var x1 = lo + (hi - lo) * Double(max(best.0 - 1, 0)) / Double(N), x2 = lo + (hi - lo) * Double(min(best.0 + 1, N)) / Double(N)
        let gr = (5.0.squareRoot() - 1) / 2
        var xa = x2 - gr * (x2 - x1), xb = x1 + gr * (x2 - x1), ca = cost(exp(xa)), cb = cost(exp(xb))
        for _ in 0..<60 {
            if ca < cb { x2 = xb; xb = xa; cb = ca; xa = x2 - gr * (x2 - x1); ca = cost(exp(xa)) }
            else { x1 = xa; xa = xb; ca = cb; xb = x1 + gr * (x2 - x1); cb = cost(exp(xb)) }
        }
        let f = exp((x1 + x2) / 2), f2 = f * f
        var errors = [Int: Double]()
        for (i, d01, d12) in coef { let (r1, r2) = fetzerRes(d01, d12, f2); errors[i] = r1 * r1 + r2 * r2 }
        return (f, errors)
    }

    /// Kalibracja jak CalibrateViewGraph: ogniskowa, pary z błędem > 2 zdegenerowane, reszta skalibrowana i re-estymowana
    /// ze znaną kamerą (próg 1 px, >= 30 inlierów, udział >= 0.25) z pozą względną. Zwraca nowy obiektyw.
    static func calibrate(_ pairs: inout [Pair], kp: [UInt32: [P2]], lens: Geom.Lens, log: (String) -> Void) -> Geom.Lens {
        let (f, errors) = calibrateFocal(pairs, f0: lens.f, cx: lens.K[2], cy: lens.K[3])
        var newLens = lens; newLens.K[0] = f; newLens.K[1] = f
        var invalid = 0, valid = [Int]()
        for (i, e) in errors { if e > MAX_CALIB_ERR * MAX_CALIB_ERR { pairs[i].g.config = .degenerate; invalid += 1 } else { valid.append(i) } }
        log(String(format: "ogniskowa z grafu widoków: %.1f px (start %.1f, %d par); nieprawidłowych par %d / %d", f, lens.f, errors.count, invalid, errors.count))
        var o = Geom.Opts(); o.ransac.maxError = 1; o.minNumInliers = 30; o.minInlierRatio = 0.25; o.computePose = true
        let vs = valid.sorted()
        let gs = Geom.verifyBatch(vs.map { (kp[pairs[$0].a]!, kp[pairs[$0].b]!, pairs[$0].matches) }, lens: newLens, calibrated: true, o, seeds: vs.map { UInt64(Match.DB.pairId(pairs[$0].a, pairs[$0].b)) &+ 7 })
        for (k, i) in vs.enumerated() { pairs[i].g = gs[k] }
        return newLens
    }

    /// Pozy par, które ich nie mają (jak MaybeDecomposeRelativePoses w global_mapper): skalibrowane/nieskalibrowane z E lub F -> E,
    /// płaskie/panoramiczne z H (przy okazji rozstrzyga płaska/panoramiczna); t unormowane. Zwraca (udane, nieudane).
    static func decomposePoses(_ pairs: inout [Pair], kp: [UInt32: [P2]], lens: Geom.Lens) -> (Int, Int) {
        let todo = pairs.indices.filter { pairs[$0].g.R == nil && [.calibrated, .uncalibrated, .planar, .panoramic, .planarOrPanoramic].contains(pairs[$0].g.config) && !pairs[$0].g.inliers.isEmpty }
        var okFlags = [Bool](repeating: false, count: todo.count)
        okFlags.withUnsafeMutableBufferPointer { flags in
            pairs.withUnsafeMutableBufferPointer { ps in
                DispatchQueue.concurrentPerform(iterations: todo.count) { k in
                    let i = todo[k]; var g = ps[i].g
                    guard Geom.relativePose(&g, lens: lens, kp[ps[i].a]!, kp[ps[i].b]!), let tt = g.t else { return }
                    let n = Geom.norm(tt); if n > 1e-12 { g.t = (tt.0 / n, tt.1 / n, tt.2 / n) }
                    ps[i].g = g; flags[k] = true
                }
            }
        }
        let ok = okFlags.filter { $0 }.count
        return (ok, todo.count - ok)
    }

    // MARK: 3. obroty

    static func quat(_ R: M3) -> [Double] { BA.quat(R) }
    /// log: obrót -> wektor osi i kąta (przez kwaternion, w >= 0).
    static func logRot(_ R: M3) -> V3 {
        let q = BA.quat(R), n = (q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).squareRoot()
        if n < 1e-15 { return (0, 0, 0) }
        let a = 2 * atan2(n, q[0]); return (q[1] / n * a, q[2] / n * a, q[3] / n * a)
    }
    static func expRot(_ w: V3) -> M3 { BA.leftRot([w.0, w.1, w.2], Geom.I3) }
    static func angleDeg(_ A: M3, _ B: M3) -> Double { let M = Geom.mul(Geom.tr(A), B); return acos(min(1, max(-1, (M[0] + M[4] + M[8] - 1) / 2))) * 180 / .pi }

    /// Krawędź grafu póz: i < j (indeksy węzłów), R = cam_j_from_cam_i, waga = liczba inlierów.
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

    /// Uśrednianie obrotów na składowej (węzły active): zwraca cam_from_world dla aktywnych (nil dla pozostałych).
    static func rotationAveraging(_ n: Int, _ edges: [Edge], valid: [Bool], active: [Int], initial: [M3?], skipInit: Bool, log: (String) -> Void) -> [M3?] {
        let act = Set(active), ids = active.sorted(), local = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        let m = ids.count
        let E = edges.enumerated().filter { valid[$0.offset] && act.contains($0.element.i) && act.contains($0.element.j) }
            .map { (i: local[$0.element.i]!, j: local[$0.element.j]!, R: $0.element.R, w: $0.element.w) }
        if m == 0 || E.isEmpty { return initial }
        // start: maksymalne drzewo rozpinające (Kruskal), BFS od korzenia
        var R = [M3](repeating: Geom.I3, count: m)
        if skipInit { for (k, id) in ids.enumerated() { R[k] = initial[id] ?? Geom.I3 } } else {
            var parent = Array(0..<m)
            func find(_ x: Int) -> Int { var x = x; while parent[x] != x { parent[x] = parent[parent[x]]; x = parent[x] }; return x }
            var adj = [[(Int, M3)]](repeating: [], count: m)                  // (sąsiad, R_sąsiad_from_this)
            for e in E.sorted(by: { $0.w > $1.w }) {
                let a = find(e.i), b = find(e.j); if a == b { continue }; parent[a] = b
                adj[e.i].append((e.j, e.R)); adj[e.j].append((e.i, Geom.tr(e.R)))
            }
            let root = (0..<m).max { adj[$0].count < adj[$1].count }!
            var seen = [Bool](repeating: false, count: m), queue = [root], q = 0; seen[root] = true
            while q < queue.count { let u = queue[q]; q += 1
                for (v, Rvu) in adj[u] where !seen[v] { seen[v] = true; R[v] = Geom.mul(Rvu, R[u]); queue.append(v) } }
        }
        let fixed = 0, fixedR = R[0]
        let nr = 3 * E.count + 3                                                  // residua: 3 na krawędź + 3 cechowania
        func residuals() -> [Double] {
            var r = [Double](repeating: 0, count: nr)
            for (e, ed) in E.enumerated() {
                let v = logRot(Geom.mul(Geom.mul(Geom.tr(R[ed.j]), ed.R), R[ed.i]))
                r[3 * e] = -v.0; r[3 * e + 1] = -v.1; r[3 * e + 2] = -v.2
            }
            let g = logRot(Geom.mul(Geom.tr(fixedR), R[fixed])); r[nr - 3] = g.0; r[nr - 2] = g.1; r[nr - 1] = g.2
            return r
        }
        func Amul(_ x: [Double]) -> [Double] {                                  // A x: krawędź: x_j - x_i; cechowanie: x_fixed
            var y = [Double](repeating: 0, count: nr)
            for (e, ed) in E.enumerated() { for k in 0..<3 { y[3 * e + k] = x[3 * ed.j + k] - x[3 * ed.i + k] } }
            for k in 0..<3 { y[nr - 3 + k] = x[3 * fixed + k] }
            return y
        }
        func Atmul(_ y: [Double], _ w: [Double]?) -> [Double] {                 // Aᵀ W y
            var x = [Double](repeating: 0, count: 3 * m)
            for (e, ed) in E.enumerated() { let we = w?[e] ?? 1; for k in 0..<3 { let v = we * y[3 * e + k]; x[3 * ed.j + k] += v; x[3 * ed.i + k] -= v } }
            for k in 0..<3 { x[3 * fixed + k] += y[nr - 3 + k] }
            return x
        }
        // Laplasjan ważony (AᵀWA) w CSC (dolny trójkąt, skalarny); struktura stała
        var nbr = [[Int]](repeating: [], count: m)
        for ed in E { nbr[ed.i].append(ed.j); nbr[ed.j].append(ed.i) }
        var colStart = [Int](), rowIdx = [Int32](), posOf = [[Int: Int]](repeating: [:], count: m)
        for a in 0..<m {
            colStart.append(rowIdx.count); rowIdx.append(Int32(a))
            for b in Set(nbr[a]).sorted() where b > a { posOf[a][b] = rowIdx.count; rowIdx.append(Int32(b)) }
        }
        colStart.append(rowIdx.count)
        func laplacian(_ w: [Double]?, ridge: Double) -> [Double] {
            var V = [Double](repeating: 0, count: rowIdx.count)
            for a in 0..<m { V[colStart[a]] = ridge }
            V[colStart[fixed]] += 1
            for (e, ed) in E.enumerated() {
                let we = w?[e] ?? 1
                V[colStart[ed.i]] += we; V[colStart[ed.j]] += we
                let (a, b) = ed.i < ed.j ? (ed.i, ed.j) : (ed.j, ed.i); V[posOf[a][b]!] -= we
            }
            return V
        }
        /// Rozwiązanie L x = b dla 3 współrzędnych naraz (b, x: 3m, współrzędna k w x[3i+k]).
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
        func update(_ step: [Double]) -> Double {
            var total = 0.0
            for i in 0..<m { let s = (step[3 * i], step[3 * i + 1], step[3 * i + 2]); R[i] = Geom.mul(R[i], expRot((-s.0, -s.1, -s.2))); total += Geom.norm(s) }
            return total / Double(m)
        }
        // L1 (ADMM na |A x - r|₁; AᵀA raz)
        let ridge = 1e-9, L1 = laplacian(nil, ridge: ridge)
        var admmIters = 10, prevNorm = 0.0
        for it in 0..<5 {
            let r = residuals()
            var z = [Double](repeating: 0, count: nr), u = [Double](repeating: 0, count: nr), x = [Double](repeating: 0, count: 3 * m)
            let bn = r.reduce(0) { $0 + $1 * $1 }.squareRoot(), epsPri = Double(nr).squareRoot() * 1e-4, epsDual = Double(3 * m).squareRoot() * 1e-4
            var failed = false
            for _ in 0..<admmIters {
                var v = [Double](repeating: 0, count: nr); for i in 0..<nr { v[i] = r[i] + z[i] - u[i] }
                guard let xs = solve(L1, Atmul(v, nil)) else { failed = true; break }
                x = xs
                let Ax = Amul(x); var zOld = z
                for i in 0..<nr { let a = Ax[i] - r[i] + u[i]; z[i] = min(a + 1, 0) + max(a - 1, 0) }   // shrinkage, κ = 1/ρ = 1
                for i in 0..<nr { u[i] += Ax[i] - z[i] - r[i] }
                var rn = 0.0, sn = 0.0; for i in 0..<nr { rn += (Ax[i] - z[i] - r[i]) * (Ax[i] - z[i] - r[i]); zOld[i] = z[i] - zOld[i] }
                let sv = Atmul(zOld, nil); for v in sv { sn += v * v }
                let axn = Ax.reduce(0) { $0 + $1 * $1 }.squareRoot(), zn = z.reduce(0) { $0 + $1 * $1 }.squareRoot()
                let atu = Atmul(u, nil).reduce(0) { $0 + $1 * $1 }.squareRoot()
                if rn.squareRoot() < epsPri + 1e-2 * max(bn, max(axn, zn)) && sn.squareRoot() < epsDual + 1e-2 * atu { break }
            }
            if failed { log("uśrednianie obrotów: rozkład L1 nieudany"); break }
            let curNorm = x.reduce(0) { $0 + $1 * $1 }.squareRoot(), avg = update(x)
            if avg < 0.001 || abs(prevNorm - curNorm) < 1e-12 { break }
            prevNorm = curNorm; admmIters = min(admmIters * 2, 100); _ = it
        }
        // IRLS (Geman-McClure)
        let sigma = 5.0 * .pi / 180
        for _ in 0..<100 {
            let r = residuals()
            var w = [Double](repeating: 0, count: E.count)
            for e in 0..<E.count { let e2 = r[3 * e] * r[3 * e] + r[3 * e + 1] * r[3 * e + 1] + r[3 * e + 2] * r[3 * e + 2]; let t = e2 + sigma * sigma; w[e] = sigma * sigma / (t * t) }
            guard let x = solve(laplacian(w, ridge: ridge), Atmul(r, w)) else { log("uśrednianie obrotów: rozkład IRLS nieudany"); break }
            if update(x) < 0.001 { break }
        }
        var out = initial
        for (k, id) in ids.enumerated() { out[id] = R[k] }
        return out
    }

    /// Cały przebieg obrotów (jak GlobalMapper::RotationAveraging + dekompozycja składowych): największa składowa, uśrednianie,
    /// filtr > 10°, największa składowa ważnych par, doprecyzowanie. Zwraca obroty zarejestrowanych i maskę ważnych krawędzi.
    static func rotations(_ n: Int, _ edges: [Edge], log: (String) -> Void) -> ([M3?], [Bool]) {
        var valid = [Bool](repeating: true, count: edges.count)
        var rot = [M3?](repeating: nil, count: n)
        for pass in 0..<2 {
            let comps = components(n, edges, valid: valid)
            guard let active = comps.first, active.count >= MIN_MODEL else { log("uśrednianie obrotów: brak składowej"); return (rot, valid) }
            if pass == 0 { for i in 0..<n where !Set(active).contains(i) { rot[i] = nil } }
            rot = rotationAveraging(n, edges, valid: valid, active: active, initial: rot, skipInit: false, log: log)   // jak COLMAP: oba przebiegi od drzewa rozpinającego
            let act = Set(active); for i in 0..<n where !act.contains(i) { rot[i] = nil }
            var bad = 0
            for (e, ed) in edges.enumerated() where valid[e] {
                guard let Ri = rot[ed.i], let Rj = rot[ed.j] else { valid[e] = false; continue }
                if angleDeg(Geom.mul(Rj, Geom.tr(Ri)), ed.R) > MAX_ROT_ERR_DEG { valid[e] = false; bad += 1 }
            }
            log("uśrednianie obrotów \(pass + 1): \(active.count) zdjęć, par z błędem obrotu > \(Int(MAX_ROT_ERR_DEG))°: \(bad)")
        }
        let comps = components(n, edges, valid: valid)
        if let active = comps.first { let act = Set(active); for i in 0..<n where !act.contains(i) { rot[i] = nil } }
        return (rot, valid)
    }

    // MARK: 4. ślady (GlobalMapper::EstablishTracks)

    static func tracks(_ pairs: [Pair], valid: [Bool], kp: [UInt32: [P2]], registered: Set<UInt32>) -> [[(UInt32, UInt32)]] {
        var parent = [UInt64: UInt64]()
        func key(_ i: UInt32, _ f: UInt32) -> UInt64 { UInt64(i) << 32 | UInt64(f) }
        func find(_ x: UInt64) -> UInt64 { var x = x; while let p = parent[x], p != x { x = p }; return x }
        func union(_ a: UInt64, _ b: UInt64) {
            let ra = find(a), rb = find(b); if ra == rb { return }
            if ra < rb { parent[rb] = ra } else { parent[ra] = rb }
        }
        for (e, p) in pairs.enumerated() where valid[e] && registered.contains(p.a) && registered.contains(p.b) {
            for (x, y) in p.g.inliers { let ka = key(p.a, x), kb = key(p.b, y)
                if parent[ka] == nil { parent[ka] = ka }; if parent[kb] == nil { parent[kb] = kb }; union(ka, kb) }
        }
        var groups = [UInt64: [(UInt32, UInt32)]]()
        for k in parent.keys { groups[find(k), default: []].append((UInt32(k >> 32), UInt32(k & 0xffffffff))) }
        var out = [[(UInt32, UInt32)]]()
        let th2 = TRACK_CONSISTENCY * TRACK_CONSISTENCY
        for (_, obs) in groups {
            var perImage = [UInt32: [P2]](), ok = true
            for (img, f) in obs {
                let xy = kp[img]![Int(f)]
                if let prev = perImage[img] { for q in prev where (q.0 - xy.0) * (q.0 - xy.0) + (q.1 - xy.1) * (q.1 - xy.1) > th2 { ok = false; break }; if !ok { break } }
                perImage[img, default: []].append(xy)
            }
            if !ok || perImage.count < TRACK_MIN_VIEWS || perImage.count > TRACK_MAX_VIEWS { continue }
            out.append(obs.sorted { $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) })
        }
        return out.sorted { $0.count > $1.count }
    }

    // MARK: przebieg

    /// Z cech, dopasowań i kamery (bez znanej ogniskowej) do modelu z obrotami i śladami; pary po weryfikacji i kalibracji
    /// (do zapisu w bazie i grafu retriangulacji).
    /// verified: po weryfikacji par (postęp kroku u wywołującego; log służy tylko ludziom).
    static func front(kp: [UInt32: [P2]], names: [UInt32: String], matches: [(UInt32, UInt32, [(UInt32, UInt32)])], lens: Geom.Lens, log: (String) -> Void,
                      verified: () -> Void = {}) throws -> (BA.Model, [Pair], Geom.Lens) {
        var t = Date()
        var pairs = verify(matches.filter { $0.2.count >= MIN_INLIERS }, kp: kp, lens: lens, calibrated: false)
        verified()
        var cfg = [Geom.Config: Int](); for p in pairs { cfg[p.g.config, default: 0] += 1 }
        log(String(format: "verification: %d pairs: uncalibrated %d, planar/panoramic %d, watermark %d, degenerate %d; %.0f s", pairs.count,
                   cfg[.uncalibrated] ?? 0, cfg[.planarOrPanoramic] ?? 0, cfg[.watermark] ?? 0, cfg[.degenerate] ?? 0, Date().timeIntervalSince(t)))
        t = Date()
        let newLens = calibrate(&pairs, kp: kp, lens: lens, log: log)
        cfg = [:]; for p in pairs { cfg[p.g.config, default: 0] += 1 }
        log(String(format: "po kalibracji: skalibrowane %d, płaskie %d, panoramiczne %d, zdegenerowane %d, z pozą %d; %.0f s",
                   cfg[.calibrated] ?? 0, cfg[.planar] ?? 0, cfg[.panoramic] ?? 0, cfg[.degenerate] ?? 0, pairs.filter { $0.g.R != nil }.count, Date().timeIntervalSince(t)))
        t = Date()
        let dec = decomposePoses(&pairs, kp: kp, lens: newLens)
        log("rozkład póz par bez pozy (z H lub F): \(dec.0) udanych, \(dec.1) nieudanych")
        let ids = kp.keys.sorted(), idx = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        var edges = [Edge](), edgePair = [Int]()
        for (k, p) in pairs.enumerated() { guard let R = p.g.R, p.g.inliers.count >= MIN_INLIERS else { continue }
            edges.append(Edge(i: idx[p.a]!, j: idx[p.b]!, R: R, w: Double(p.g.inliers.count))); edgePair.append(k) }
        let (rot, valid) = rotations(ids.count, edges, log: log)
        let registered = Set(ids.enumerated().filter { rot[$0.offset] != nil }.map { $0.element })
        log(String(format: "obroty: %d / %d zdjęć w największej składowej, krawędzi %d (ważnych %d); %.0f s", registered.count, ids.count, edges.count, valid.filter { $0 }.count, Date().timeIntervalSince(t)))
        t = Date()
        var pairValid = [Bool](repeating: false, count: pairs.count)
        for (e, k) in edgePair.enumerated() where valid[e] { pairValid[k] = true }
        let tr = tracks(pairs, valid: pairValid, kp: kp, registered: registered)
        var m = BA.Model(); m.camId = 1; m.camModel = 4; m.w = UInt64(newLens.w); m.h = UInt64(newLens.h); m.K = newLens.K
        for id in ids where registered.contains(id) {
            m.images[id] = BA.Img(q: quat(rot[idx[id]!]!), t: [0, 0, 0], cam: 1, name: names[id] ?? "\(id)", xy: kp[id]!, pid: [Int64](repeating: -1, count: kp[id]!.count))
        }
        for (k, track) in tr.enumerated() {
            let pid = Int64(k + 1); m.points[pid] = BA.Pt(X: [0, 0, 0], rgb: [0, 0, 0], err: 0, track: track)
            for (img, f) in track { m.images[img]!.pid[Int(f)] = pid }
        }
        m.frames = BA.framesData(m)
        log(String(format: "ślady: %d z %d obserwacjami; %.0f s", tr.count, tr.reduce(0) { $0 + $1.count }, Date().timeIntervalSince(t)))
        return (m, pairs, newLens)
    }

    /// Same obroty z gotowych geometrii bazy (po COLMAP-owym view_graph_calibrator) -> <wyjście>: sprawdzian uśredniania obrotów
    /// na identycznych krawędziach co global_mapper (pary bez pozy dostają ją z H lub F jak w MaybeDecomposeRelativePoses).
    static func rotDB(db path: String, out: String) throws {
        let t0 = Date()
        func log(_ s: String) { print("\(s); \(Int(Date().timeIntervalSince(t0))) s") }
        let d = try Match.DB(path)
        let (kp, names) = try d.keypoints(), cam = try d.camera()
        let lens = Geom.Lens(K: cam.params, w: Double(cam.w), h: Double(cam.h))
        var pairs = try d.geometries().filter { $0.g.inliers.count >= MIN_INLIERS && $0.g.config != .undefined && $0.g.config != .degenerate }
        let dec = decomposePoses(&pairs, kp: kp, lens: lens)
        log("par \(pairs.count), z pozą w bazie \(pairs.count - dec.0 - dec.1), rozłożonych \(dec.0) (nieudanych \(dec.1)), ogniskowa \(Int(lens.f)) px")
        let ids = kp.keys.sorted(), idx = Dictionary(uniqueKeysWithValues: ids.enumerated().map { ($1, $0) })
        var edges = [Edge]()
        for p in pairs { guard let R = p.g.R, p.g.config != .watermark, p.g.config != .multiple else { continue }
            edges.append(Edge(i: idx[p.a]!, j: idx[p.b]!, R: R, w: Double(p.g.inliers.count))) }
        let (rot, valid) = rotations(ids.count, edges, log: log)
        log("obroty: \(rot.filter { $0 != nil }.count) / \(ids.count) zdjęć, krawędzi \(edges.count) (ważnych \(valid.filter { $0 }.count))")
        var m = BA.Model(); m.camId = 1; m.camModel = 4; m.w = UInt64(lens.w); m.h = UInt64(lens.h); m.K = lens.K
        for id in ids { if let R = rot[idx[id]!] { m.images[id] = BA.Img(q: quat(R), t: [0, 0, 0], cam: 1, name: names[id] ?? "\(id)", xy: kp[id]!, pid: [Int64](repeating: -1, count: kp[id]!.count)) } }
        m.frames = BA.framesData(m)
        try FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
        try BA.save(m, out, rigs: nil)
        print(String(format: "GOTOWE: %d zdjęć; %.1f s", m.images.count, Date().timeIntervalSince(t0)))
    }

    /// Cały mapper na bazie z cechami i dopasowaniami (`livesplat mapper <baza> <wyjście>`): weryfikacja -> baza, kalibracja,
    /// obroty, ślady -> <wyjście>/rot; pozycje globalne, BA, retriangulacja -> <wyjście>/model.
    static func run(db path: String, out: String, f0: Double? = nil) throws {
        let t0 = Date(), fm = FileManager.default
        func log(_ s: String) { print("\(s); \(Int(Date().timeIntervalSince(t0))) s") }
        let d = try Match.DB(path)
        let (kp, names) = try d.keypoints(), cam = try d.camera()
        var lens = Geom.Lens(K: cam.params, w: Double(cam.w), h: Double(cam.h))
        if let f0 { lens.K[0] = f0; lens.K[1] = f0 }
        lens.K[4] = 0; lens.K[5] = 0; lens.K[6] = 0; lens.K[7] = 0
        let matches = try d.matches()
        log("zdjęć \(kp.count), par z dopasowaniami \(matches.count), start ogniskowej \(Int(lens.f)) px")
        let (m, pairs, newLens) = try front(kp: kp, names: names, matches: matches, lens: lens, log: log)
        try d.writeGeometries(pairs); try d.updateCamera(newLens)
        try fm.createDirectory(atPath: "\(out)/rot", withIntermediateDirectories: true)
        try BA.save(m, "\(out)/rot", rigs: nil)
        var model = m
        log("pozycje globalne"); try GP.solve(&model); GP.postFilter(&model)
        log("bundle adjustment"); try BA.iterative(&model)
        log("retriangulacja")
        let graph = Tri.Graph(model: model, matches: pairs.filter { $0.g.config != .degenerate && $0.g.config != .undefined }.map { (Match.DB.pairId($0.a, $0.b), $0.a, $0.b, $0.g.inliers) })
        try Tri.run(&model, graph: graph)
        try BA.save(model, "\(out)/model", rigs: nil)
        print(String(format: "GOTOWE: %d zdjęć, %d punktów, obiektyw %@; %.0f s", model.images.count, model.points.count, model.K.map { String(format: "%.4g", $0) }.joined(separator: " "), Date().timeIntervalSince(t0)))
    }

    // MARK: sprawdziany

    static func test() throws {
        var g = SplitMix(33), ok = 0
        func expect(_ c: Bool, _ what: String) throws { guard c else { throw Fail("NIE: \(what)") }; ok += 1; print("  ok: \(what)") }
        func u() -> Double { Double(g.next() >> 11) / Double(1 << 53) }
        func randRot(_ deg: Double) -> M3 { let a = Geom.unit((2 * u() - 1, 2 * u() - 1, 2 * u() - 1)), s = deg * .pi / 180 * (deg > 20 ? u() : 1); return expRot((a.0 * s, a.1 * s, a.2 * s)) }
        // 1. uśrednianie obrotów: 80 kamer, krawędzie i..i+6 z szumem 0.5°, 15 % krawędzi błędnych (obrót losowy 20–180°)
        let n = 80, truth = (0..<n).map { _ in randRot(180) }
        var edges = [Edge](), isBad = [Bool]()
        for i in 0..<n { for j in (i + 1)..<min(n, i + 7) {
            let bad = u() < 0.15, Rji = Geom.mul(truth[j], Geom.tr(truth[i]))
            edges.append(Edge(i: i, j: j, R: bad ? Geom.mul(randRot(180), Rji) : Geom.mul(randRot(0.5), Rji), w: Double(50 + Int(u() * 100)))); isBad.append(bad) } }
        var logs = [String]()
        let (rot, valid) = rotations(n, edges, log: { logs.append($0) })
        try expect(rot.allSatisfy { $0 != nil }, "uśrednianie obrotów: zarejestrowane \(rot.filter { $0 != nil }.count) / \(n) kamer")
        // błąd względem prawdy po dopasowaniu cechowania (R_est = R_true · G, G = średnia chordalna)
        var S = [Double](repeating: 0, count: 9)
        for i in 0..<n { let M = Geom.mul(Geom.tr(truth[i]), rot[i]!); for k in 0..<9 { S[k] += M[k] } }
        let (U, _, V) = Geom.svd3(S), G = Geom.mul(U, Geom.tr(V))
        var worst = 0.0, sum = 0.0
        for i in 0..<n { let e = angleDeg(Geom.mul(truth[i], G), rot[i]!); worst = max(worst, e); sum += e }
        try expect(sum / Double(n) < 0.3 && worst < 0.8, String(format: "uśrednianie obrotów: błąd średni %.3f°, największy %.3f° (szum krawędzi 0.5°, 15 %% błędnych)", sum / Double(n), worst))
        // błędne krawędzie o prawdziwym błędzie > 12° muszą wypaść, dobre (0.5°) zostać (błędne w pobliżu progu 10° mogą wypaść lub nie)
        func trueErr(_ e: Int) -> Double { angleDeg(Geom.mul(truth[edges[e].j], Geom.tr(truth[edges[e].i])), edges[e].R) }
        let badKept = (0..<edges.count).filter { isBad[$0] && valid[$0] && trueErr($0) > 12 }.count, goodDropped = (0..<edges.count).filter { !isBad[$0] && !valid[$0] }.count
        try expect(badKept == 0 && goodDropped == 0, "filtr krawędzi > \(Int(MAX_ROT_ERR_DEG))°: błędnych (> 12°) zostawionych \(badKept) / \(isBad.filter { $0 }.count), dobrych odrzuconych \(goodDropped)")
        // 2. dwie składowe: większa (60) zostaje, mniejsza (20) nie
        var e2 = edges.filter { $0.j < 60 }; for i in 60..<n { for j in (i + 1)..<min(n, i + 4) { e2.append(Edge(i: i, j: j, R: Geom.mul(truth[j], Geom.tr(truth[i])), w: 10)) } }
        let (rot2, _) = rotations(n, e2, log: { _ in })
        try expect((0..<60).allSatisfy { rot2[$0] != nil } && (60..<n).allSatisfy { rot2[$0] == nil }, "składowe: 60 zarejestrowanych, 20 pominiętych")
        // 3. kalibracja ogniskowej (Fetzer): f = 900, cx 640, cy 480; F z prawdziwych póz; start 500
        let f = 900.0, cx = 640.0, cy = 480.0, Kt = Geom.K(f, f, cx, cy), Kti = Geom.Kinv(f, f, cx, cy)
        var pairs = [Pair]()
        for k in 0..<60 {
            let R = randRot(40), t = Geom.unit((2 * u() - 1, 2 * u() - 1, 2 * u() - 1))
            let F = Geom.mul(Geom.mul(Geom.tr(Kti), Geom.mul(Geom.crossMat(t), R)), Kti)
            var tvg = Geom.TVG(); tvg.config = .uncalibrated; tvg.F = F
            pairs.append(Pair(a: UInt32(k), b: UInt32(k + 1), matches: [], g: tvg))
        }
        _ = Kt
        let (fc, errs) = calibrateFocal(pairs, f0: 500, cx: cx, cy: cy)
        try expect(abs(fc - f) < 0.01 * f && errs.values.allSatisfy { $0 < 1e-6 }, String(format: "ogniskowa z F (Fetzer): %.1f px (prawda %.0f, start 500), błędy par max %.1e", fc, f, errs.values.max() ?? 0))
        // 4. ślady: 5 zdjęć, cechy 0..9 na każdym; pary łączą cechę k zdjęcia a z cechą k zdjęcia b
        var kp = [UInt32: [P2]](); for i in 0..<5 { kp[UInt32(i)] = (0..<10).map { (Double($0) * 50, Double(i)) } }
        func pair(_ a: Int, _ b: Int, _ m: [(Int, Int)]) -> Pair { var t = Geom.TVG(); t.config = .calibrated; t.inliers = m.map { (UInt32($0.0), UInt32($0.1)) }; return Pair(a: UInt32(a), b: UInt32(b), matches: [], g: t) }
        let tp = [pair(0, 1, [(0, 0), (1, 1), (2, 2), (3, 3)]), pair(1, 2, [(0, 0), (1, 1), (3, 5)]), pair(2, 3, [(0, 0), (5, 3)]), pair(0, 4, [(0, 0), (2, 2)]), pair(3, 4, [(3, 4)])]
        // ślad 0: zdjęcia 0,1,2,3,4 (5 widoków); ślad 1: 0,1,2 (3); ślad 2: 0,1,4 (3); ślad 3: 0:3,1:3,2:5,3:3,4:4 -> cecha 3 i 4 w zdjęciu 4? nie: 3:3 i 4:4 to różne zdjęcia -> 5 widoków
        var tr = tracks(tp, valid: [Bool](repeating: true, count: tp.count), kp: kp, registered: [0, 1, 2, 3, 4])
        try expect(tr.count == 4 && tr[0].count == 5 && tr[1].count == 5 && tr[2].count == 3 && tr[3].count == 3, "ślady: \(tr.map { $0.count }) (oczekiwane [5, 5, 3, 3])")
        // niespójny ślad: zdjęcie 1 cecha 1 i cecha 9 (400 px) w tym samym śladzie -> odrzucony; para niezarejestrowana (zdjęcie 5) pomijana
        var kp2 = kp; kp2[5] = kp[0]
        var tq = tp; tq.append(pair(2, 1, [(1, 9)])); tq.append(pair(0, 5, [(2, 2), (0, 0)]))
        tr = tracks(tq, valid: [Bool](repeating: true, count: tq.count), kp: kp2, registered: [0, 1, 2, 3, 4])
        try expect(tr.count == 3 && tr.map { $0.count } == [5, 5, 3], "ślady: niespójny odrzucony, niezarejestrowane zdjęcie pominięte: \(tr.map { $0.count })")
        tr = tracks(tq, valid: tq.indices.map { $0 != 5 }, kp: kp2, registered: [0, 1, 2, 3, 4, 5])
        try expect(tr.count == 4 && tr[2].count == 4, "ślady: para nieważna pominięta, zdjęcie 5 dołączone: \(tr.map { $0.count })")
        print("sprawdziany mappera: \(ok) ok")
    }
}
