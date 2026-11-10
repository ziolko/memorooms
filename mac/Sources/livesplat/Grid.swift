// Nearest neighbors of 3D points: bucket grid, k nearest within a radius or unbounded
// (rings of buckets until certain). Result: distances ascending, missing neighbor = (inf, n).
import Foundation

struct Grid {
    let cell: Double, P: [Float]                                                // points (n, 3) flat
    var buckets = [Int64: [Int32]]()                                            // packed cell key -> indices of the points in that cell

    init(_ P: [Float], cell: Double) {
        self.P = P; self.cell = cell
        for i in 0..<(P.count / 3) { buckets[key(cellOf(i)), default: []].append(Int32(i)) }
    }

    @inline(__always) func cellOf(_ i: Int) -> (Int, Int, Int) { cellOf(Double(P[3 * i]), Double(P[3 * i + 1]), Double(P[3 * i + 2])) }
    @inline(__always) func cellOf(_ x: Double, _ y: Double, _ z: Double) -> (Int, Int, Int) { (Int(floor(x / cell)), Int(floor(y / cell)), Int(floor(z / cell))) }
    /// Packs a cell coordinate into one Int64: 21 bits per axis, each offset by 2^20 so negative coordinates stay positive.
    @inline(__always) func key(_ c: (Int, Int, Int)) -> Int64 { (Int64(c.0 + (1 << 20)) << 42) | (Int64(c.1 + (1 << 20)) << 21) | Int64(c.2 + (1 << 20)) }

    /// k nearest points to q (within radius bound, if given): (distances, indices) of length k.
    func query(_ q: (Double, Double, Double), k: Int, bound: Double = .infinity) -> ([Double], [Int]) {
        let c = cellOf(q.0, q.1, q.2); var best = [(Double, Int)](); best.reserveCapacity(4 * k)   // (distance, point index)
        var ring = 0
        while true {
            // visit only the cells on the surface of the cube of radius `ring` around c (inner cells were visited in earlier rings)
            for dx in -ring...ring { for dy in -ring...ring { for dz in -ring...ring where max(abs(dx), abs(dy), abs(dz)) == ring {
                guard let bucket = buckets[key((c.0 + dx, c.1 + dy, c.2 + dz))] else { continue }
                for j in bucket {
                    let idx = Int(j), ex = Double(P[3 * idx]) - q.0, ey = Double(P[3 * idx + 1]) - q.1, ez = Double(P[3 * idx + 2]) - q.2
                    let d = (ex * ex + ey * ey + ez * ez).squareRoot()
                    if d < bound { best.append((d, idx)) }
                }
            } } }
            // certainty: points outside the scanned rings are farther than ring·cell
            let reach = Double(ring) * cell
            if reach >= bound { break }
            if best.count >= k { let kth = best.sorted { $0.0 < $1.0 }[k - 1].0; if kth <= reach { break } }
            ring += 1
            if bound.isFinite && Double(ring - 1) * cell > bound { break }
        }
        best.sort { $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
        var dists = [Double](repeating: .infinity, count: k), indices = [Int](repeating: P.count / 3, count: k)
        for i in 0..<min(k, best.count) { dists[i] = best[i].0; indices[i] = best[i].1 }
        return (dists, indices)
    }
}
