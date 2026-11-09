// Tryb chodzenia w podglądzie (7.11): siatka zajętości z gaussianów splata (komórki VOX m; komórka zajęta, gdy suma krycia gaussianów
// o środku w niej >= OCC - pojedyncze „floatery” nie liczą się jako przeszkoda), kamera na wysokości oczu nad podłożem, chodzenie po
// przeszkodach (stopień do STEP w górę, zejście do FALL), blokuje tylko przeszkoda na wysokości oczu (9.11: meble poniżej się przechodzi):
// walec głowy o promieniu R od HEAD do czubka głowy (HEIGHT) musi mieć mniej niż BLOCK zajętych komórek; zablokowany krok próbuje ślizgu
// wzdłuż jednej osi. Stopień STEP niski (schody tak, krzesła i kanapy nie), żeby przejście przez meble nie podnosiło kamery. Świat sesji: y w górę,
// metry - ale skala metryczna z heurystyki bywa 0,4-1,5× za duża/mała, więc wymiary ciała są w jednostkach wysokości nagrania
// (calibrate: mediana wysokości kamery nad podłogą = oczy na EYE), nie w sztywnych metrach.
import Foundation

final class Walker {
    static let VOX = 0.05, OCC: Float = 1.0, MAXS = 0.5                        // komórka, próg zajętości, największy brany gaussian (m)
    static let EYE = 1.6, HEIGHT = 1.75, HEAD = 1.3, KNEE = 0.35, STEP = 0.25, FALL = 3.0, R = 0.3, FOOT = 0.15, BLOCK = 6   // wymiary przy oczach na 1,6 m
    let vox: Double, o: [Double], nx: Int, ny: Int, nz: Int
    let occ: [Bool]
    let floor: Double                                                            // globalna podłoga: 5. percentyl y zajętych komórek
    let cells: Int
    var unit = 1.0                                                               // jednostki świata na metr rzeczywisty (calibrate)
    var eye: Double { Walker.EYE * unit }
    var height: Double { Walker.HEIGHT * unit }
    var knee: Double { Walker.KNEE * unit }
    var head: Double { Walker.HEAD * unit }
    var step: Double { Walker.STEP * unit }
    var fall: Double { Walker.FALL * unit }
    var r: Double { Walker.R * unit }
    var foot: Double { Walker.FOOT * unit }

    init(means: [Float], opac: [Float], ls: [Float]) {
        let n = opac.count
        var keep = [Int](); keep.reserveCapacity(n)
        var a = [Float](repeating: 0, count: n)                                  // krycie (w modelu logit)
        for i in 0..<n { a[i] = 1 / (1 + exp(-opac[i])) }
        for i in 0..<n where a[i] >= 0.3 && Double(exp(max(ls[2 * i], ls[2 * i + 1]))) <= Walker.MAXS { keep.append(i) }
        // zasięg siatki: 1.-99. percentyl położeń (bez odległych gaussianów tła) + 1 m marginesu; komórka rośnie, gdy siatka za duża
        var lo = [0.0, 0.0, 0.0], hi = [0.0, 0.0, 0.0]
        for a in 0..<3 {
            var v = stride(from: 0, to: keep.count, by: max(1, keep.count / 200_000)).map { Double(means[3 * keep[$0] + a]) }
            v.sort(); lo[a] = v.isEmpty ? -1 : v[v.count / 100] - 1; hi[a] = v.isEmpty ? 1 : v[v.count - 1 - v.count / 100] + 1
        }
        var vox = Walker.VOX
        while (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]) / (vox * vox * vox) > 40e6 { vox *= 1.25 }
        self.vox = vox; o = lo
        nx = max(1, Int((hi[0] - lo[0]) / vox) + 1); ny = max(1, Int((hi[1] - lo[1]) / vox) + 1); nz = max(1, Int((hi[2] - lo[2]) / vox) + 1)
        var sum = [Float](repeating: 0, count: nx * ny * nz)
        for i in keep {
            let x = Int((Double(means[3 * i]) - lo[0]) / vox), y = Int((Double(means[3 * i + 1]) - lo[1]) / vox), z = Int((Double(means[3 * i + 2]) - lo[2]) / vox)
            if x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz { sum[(y * nz + z) * nx + x] += a[i] }
        }
        occ = sum.map { $0 >= Walker.OCC }
        cells = occ.reduce(0) { $0 + ($1 ? 1 : 0) }
        var ys = [Int](); ys.reserveCapacity(cells)
        for y in 0..<ny { let c = occ[(y * nz * nx)..<((y + 1) * nz * nx)].reduce(0) { $0 + ($1 ? 1 : 0) }; ys.append(contentsOf: repeatElement(y, count: c)) }
        floor = ys.isEmpty ? lo[1] : lo[1] + (Double(ys[ys.count / 20]) + 0.5) * vox
    }

    /// Skala ciała z nagrania: mediana wysokości kamery nad podłożem pod nią (najwyższa zajęta komórka poniżej kamery; mediana po klatkach
    /// pomija stoły i piętra) = oczy (EYE); zwraca wysokość oczu w jednostkach świata.
    @discardableResult func calibrate(poses: [[Double]]) -> Double {
        unit = 1
        let h = poses.map { p in p[7] - (support(x: p[3], z: p[11], yLo: p[7] - 5, yHi: p[7] - 0.1) ?? floor) }.filter { $0 > 0 }.sorted()
        if !h.isEmpty { unit = min(2.5, max(0.25, h[h.count / 2] / Walker.EYE)) }
        return eye
    }

    @inline(__always) func at(_ x: Int, _ y: Int, _ z: Int) -> Bool {
        x >= 0 && x < nx && y >= 0 && y < ny && z >= 0 && z < nz && occ[(y * nz + z) * nx + x]
    }
    func ix(_ v: Double, _ a: Int) -> Int { Int(((v - o[a]) / vox).rounded(.down)) }

    /// Najwyższa zajęta komórka w stopie o promieniu FOOT z y w [yLo, yHi] (górna krawędź komórki); nil = brak.
    func support(x: Double, z: Double, yLo: Double, yHi: Double) -> Double? {
        let cx = ix(x, 0), cz = ix(z, 2), rf = Int((foot / vox).rounded(.up))
        let yTop = min(ix(yHi, 1), ny - 1), yBot = max(0, ix(yLo, 1))
        guard yTop >= yBot else { return nil }
        for y in stride(from: yTop, through: yBot, by: -1) {
            for dz in -rf...rf { for dx in -rf...rf where dx * dx + dz * dz <= rf * rf && at(cx + dx, y, cz + dz) { return o[1] + (Double(y) + 1) * vox } }
        }
        return nil
    }
    /// Podłoże pod (x, z) przy stopach feet w chodzeniu: w zasięgu stopnia w górę (STEP) i w dół (FALL), pełna powierzchnia pod stopą
    /// i wolne miejsce nad nią (do kolan) - wnętrze ściany czy szafy i rozproszone gaussiany nie są podłożem, więc przejście przez nie
    /// nie wspina kamery w górę (9.11).
    func ground(x: Double, z: Double, feet: Double) -> Double? {
        let cx = ix(x, 0), cz = ix(z, 2), rf = Int((foot / vox).rounded(.up)), clear = max(1, Int((knee / vox).rounded()))
        let yTop = min(ix(feet + step, 1), ny - 1), yBot = max(0, ix(feet - fall, 1))   // w dół do FALL: po zejściu z łóżka z powrotem na podłogę
        guard yTop >= yBot else { return nil }
        var disk = [(Int, Int)]()
        for dz in -rf...rf { for dx in -rf...rf where dx * dx + dz * dz <= rf * rf { disk.append((dx, dz)) } }
        for y in stride(from: yTop, through: yBot, by: -1) {                      // pełna powierzchnia (połowa stopy w warstwie y lub tuż pod),
            let n = disk.filter { at(cx + $0.0, y, cz + $0.1) || at(cx + $0.0, y - 1, cz + $0.1) }.count   // nie pojedyncze „floatery”
            guard 2 * n >= disk.count else { continue }
            if (1...clear).filter({ at(cx, y + $0, cz) }).count <= 1 { return o[1] + (Double(y) + 1) * vox }
        }
        return nil
    }

    /// Zajęte komórki w walcu głowy (promień R, od feet + HEAD do feet + HEIGHT); liczenie kończy się przy BLOCK.
    func body(x: Double, z: Double, feet: Double) -> Int {
        let cx = ix(x, 0), cz = ix(z, 2), rb = Int((r / vox).rounded(.up))
        let y0 = max(0, ix(feet + head, 1)), y1 = min(ny - 1, ix(feet + height, 1))
        var n = 0
        guard y1 >= y0 else { return 0 }
        for y in y0...y1 { for dz in -rb...rb { for dx in -rb...rb where dx * dx + dz * dz <= rb * rb && at(cx + dx, y, cz + dz) { n += 1; if n >= Walker.BLOCK { return n } } } }
        return n
    }

    /// Krok do (x, z) ze stopami na feet: nowe stopy (podłoże, albo bez zmiany nad dziurą), nil gdy głowa wchodzi w przeszkodę.
    func tryStep(x: Double, z: Double, feet: Double) -> Double? {
        let f = ground(x: x, z: z, feet: feet) ?? feet
        return body(x: x, z: z, feet: f) < Walker.BLOCK ? f : nil
    }

    /// Stopy pod kamerą na starcie trybu (z pozy nagrania): najwyższe podłoże poniżej kamery albo globalna podłoga.
    func feet(under C: [Double]) -> Double { support(x: C[0], z: C[2], yLo: C[1] - fall, yHi: C[1] - 0.5 * knee) ?? floor }

    /// Diagnostyka: rozmiar siatki, skala ciała, podłoga, podłoże i ciało w punkcie, odległość do ściany na wprost.
    func stats(at C: [Double], yaw: Double) -> String {
        let f = feet(under: C)
        var d = 0.0, x = C[0], z = C[2], ft = f
        while d < 20 { x += 0.05 * sin(yaw); z += 0.05 * cos(yaw); guard let nf = tryStep(x: x, z: z, feet: ft) else { break }; ft = nf; d += 0.05 }
        return String(format: "siatka %d×%d×%d po %.3f m, zajętych %d; jednostka %.2f (oczy %.2f, ciało do %.2f); podłoga %.2f; stopy pod kamerą %.2f (kamera y %.2f), ciało %d komórek; ściana na wprost za %.2f",
                      nx, ny, nz, vox, cells, unit, eye, height, floor, f, C[1], body(x: C[0], z: C[2], feet: f), d) + "\n  zajęte komórki wg y (co 0,2 m): " + yHistogram()
    }

    /// Udział zajętych komórek w warstwach 0,2 m (piki = podłoga, blaty, sufit) - sprawdzian skali.
    func yHistogram() -> String {
        var h = [Int](repeating: 0, count: Int(Double(ny) * vox / 0.2) + 1)
        for y in 0..<ny { let c = occ[(y * nz * nx)..<((y + 1) * nz * nx)].reduce(0) { $0 + ($1 ? 1 : 0) }; h[Int(Double(y) * vox / 0.2)] += c }
        let tot = max(1, h.reduce(0, +))
        return h.enumerated().filter { $0.element * 100 / tot >= 2 }.map { String(format: "%.1f:%d%%", o[1] + Double($0.offset) * 0.2, $0.element * 100 / tot) }.joined(separator: " ")
    }
}
