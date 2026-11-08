// Najbliżsi sąsiedzi punktów 3D (zamiast scipy cKDTree): siatka kubełków, k najbliższych w promieniu albo bez ograniczenia
// (pierścienie kubełków aż do pewności). Wynik jak cKDTree.query: odległości rosnąco, brak sąsiada = (inf, n).
import Foundation

struct Grid {
    let cell: Double, P: [Float]                                                // punkty (n, 3) płasko
    var head = [Int64: [Int32]]()

    init(_ P: [Float], cell: Double) {
        self.P = P; self.cell = cell
        for i in 0..<(P.count / 3) { head[key(cellOf(i)), default: []].append(Int32(i)) }
    }

    @inline(__always) func cellOf(_ i: Int) -> (Int, Int, Int) { cellOf(Double(P[3 * i]), Double(P[3 * i + 1]), Double(P[3 * i + 2])) }
    @inline(__always) func cellOf(_ x: Double, _ y: Double, _ z: Double) -> (Int, Int, Int) { (Int(floor(x / cell)), Int(floor(y / cell)), Int(floor(z / cell))) }
    @inline(__always) func key(_ c: (Int, Int, Int)) -> Int64 { (Int64(c.0 + (1 << 20)) << 42) | (Int64(c.1 + (1 << 20)) << 21) | Int64(c.2 + (1 << 20)) }

    /// k najbliższych punktów do q (w promieniu bound, jeśli podany): (odległości, indeksy) długości k.
    func query(_ q: (Double, Double, Double), k: Int, bound: Double = .infinity) -> ([Double], [Int]) {
        let c = cellOf(q.0, q.1, q.2); var best = [(Double, Int)](); best.reserveCapacity(4 * k)
        var ring = 0
        while true {
            for dx in -ring...ring { for dy in -ring...ring { for dz in -ring...ring where max(abs(dx), abs(dy), abs(dz)) == ring {
                guard let l = head[key((c.0 + dx, c.1 + dy, c.2 + dz))] else { continue }
                for j in l {
                    let jj = Int(j), ex = Double(P[3 * jj]) - q.0, ey = Double(P[3 * jj + 1]) - q.1, ez = Double(P[3 * jj + 2]) - q.2
                    let d = (ex * ex + ey * ey + ez * ez).squareRoot()
                    if d < bound { best.append((d, jj)) }
                }
            } } }
            // pewność: punkty poza przejrzanymi pierścieniami są dalej niż ring·cell
            let reach = Double(ring) * cell
            if reach >= bound { break }
            if best.count >= k { let kth = best.sorted { $0.0 < $1.0 }[k - 1].0; if kth <= reach { break } }
            ring += 1
            if bound.isFinite && Double(ring - 1) * cell > bound { break }
        }
        best.sort { $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
        var d = [Double](repeating: .infinity, count: k), ix = [Int](repeating: P.count / 3, count: k)
        for i in 0..<min(k, best.count) { d[i] = best[i].0; ix[i] = best[i].1 }
        return (d, ix)
    }
}
