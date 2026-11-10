// Walk mode in the preview (2026-11-07): occupancy grid from the splat's gaussians (VOX m cells; a cell is occupied when the summed opacity of gaussians
// centered in it is >= OCC - single “floaters” don't count as obstacles), camera at eye height above the ground, walking over
// obstacles (step up to STEP, step down to FALL), only an obstacle at eye height blocks (2026-11-09: furniture below is walked through):
// the head cylinder of radius R from HEAD to the top of the head (HEIGHT) must have fewer than BLOCK occupied cells; a blocked step tries sliding
// along one axis. STEP is low (stairs yes, chairs and sofas no), so walking through furniture doesn't lift the camera. Session world: y up,
// meters - but the metric scale from the heuristic is often 0.4-1.5× too large/small, so body dimensions are in units of the recording's height
// (calibrate: median camera height above the floor = eyes at EYE), not fixed meters.
import Foundation

final class Walker {
    static let VOX = 0.05, OCC: Float = 1.0, MAXS = 0.5                        // cell, occupancy threshold, largest gaussian counted (m)
    static let EYE = 1.6, HEIGHT = 1.75, HEAD = 1.3, KNEE = 0.35, STEP = 0.25, FALL = 3.0, R = 0.3, FOOT = 0.15, BLOCK = 6   // dimensions with eyes at 1.6 m
    let vox: Double, o: [Double], nx: Int, ny: Int, nz: Int
    let occ: [Bool]
    let floor: Double                                                            // global floor: 5th percentile of y of occupied cells
    let cells: Int
    var unit = 1.0                                                               // world units per real meter (calibrate)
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
        var a = [Float](repeating: 0, count: n)                                  // opacity (logit in the model)
        for i in 0..<n { a[i] = 1 / (1 + exp(-opac[i])) }
        for i in 0..<n where a[i] >= 0.3 && Double(exp(max(ls[2 * i], ls[2 * i + 1]))) <= Walker.MAXS { keep.append(i) }
        // grid extent: 1st-99th percentile of positions (without distant background gaussians) + 1 m margin; the cell grows when the grid is too large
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

    /// Body scale from the recording: median camera height above the ground below it (highest occupied cell below the camera; the median over frames
    /// ignores tables and floors) = eyes (EYE); returns eye height in world units.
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

    /// Highest occupied cell in a foot of radius FOOT with y in [yLo, yHi] (top edge of the cell); nil = none.
    func support(x: Double, z: Double, yLo: Double, yHi: Double) -> Double? {
        let cx = ix(x, 0), cz = ix(z, 2), rf = Int((foot / vox).rounded(.up))
        let yTop = min(ix(yHi, 1), ny - 1), yBot = max(0, ix(yLo, 1))
        guard yTop >= yBot else { return nil }
        for y in stride(from: yTop, through: yBot, by: -1) {
            for dz in -rf...rf { for dx in -rf...rf where dx * dx + dz * dz <= rf * rf && at(cx + dx, y, cz + dz) { return o[1] + (Double(y) + 1) * vox } }
        }
        return nil
    }
    /// Ground under (x, z) with feet at feet while walking: within step range up (STEP) and down (FALL), a full surface under the foot
    /// and free space above it (up to the knees) - the inside of a wall or wardrobe and scattered gaussians are not ground, so walking through them
    /// doesn't climb the camera up (2026-11-09).
    func ground(x: Double, z: Double, feet: Double) -> Double? {
        let cx = ix(x, 0), cz = ix(z, 2), rf = Int((foot / vox).rounded(.up)), clear = max(1, Int((knee / vox).rounded()))
        let yTop = min(ix(feet + step, 1), ny - 1), yBot = max(0, ix(feet - fall, 1))   // down to FALL: after stepping off a bed back onto the floor
        guard yTop >= yBot else { return nil }
        var disk = [(Int, Int)]()
        for dz in -rf...rf { for dx in -rf...rf where dx * dx + dz * dz <= rf * rf { disk.append((dx, dz)) } }
        for y in stride(from: yTop, through: yBot, by: -1) {                      // full surface (half the foot in layer y or just below),
            let n = disk.filter { at(cx + $0.0, y, cz + $0.1) || at(cx + $0.0, y - 1, cz + $0.1) }.count   // not single “floaters”
            guard 2 * n >= disk.count else { continue }
            if (1...clear).filter({ at(cx, y + $0, cz) }).count <= 1 { return o[1] + (Double(y) + 1) * vox }
        }
        return nil
    }

    /// Occupied cells in the head cylinder (radius R, from feet + HEAD to feet + HEIGHT); counting stops at BLOCK.
    func body(x: Double, z: Double, feet: Double) -> Int {
        let cx = ix(x, 0), cz = ix(z, 2), rb = Int((r / vox).rounded(.up))
        let y0 = max(0, ix(feet + head, 1)), y1 = min(ny - 1, ix(feet + height, 1))
        var n = 0
        guard y1 >= y0 else { return 0 }
        for y in y0...y1 { for dz in -rb...rb { for dx in -rb...rb where dx * dx + dz * dz <= rb * rb && at(cx + dx, y, cz + dz) { n += 1; if n >= Walker.BLOCK { return n } } } }
        return n
    }

    /// Step to (x, z) with feet at feet: new feet (the ground, or unchanged over a hole), nil when the head runs into an obstacle.
    func tryStep(x: Double, z: Double, feet: Double) -> Double? {
        let f = ground(x: x, z: z, feet: feet) ?? feet
        return body(x: x, z: z, feet: f) < Walker.BLOCK ? f : nil
    }

    /// Feet under the camera when the mode starts (from the recording pose): the highest ground below the camera or the global floor.
    func feet(under C: [Double]) -> Double { support(x: C[0], z: C[2], yLo: C[1] - fall, yHi: C[1] - 0.5 * knee) ?? floor }

    /// Diagnostics: grid size, body scale, floor, ground and body at a point, distance to the wall straight ahead.
    func stats(at C: [Double], yaw: Double) -> String {
        let f = feet(under: C)
        var d = 0.0, x = C[0], z = C[2], ft = f
        while d < 20 { x += 0.05 * sin(yaw); z += 0.05 * cos(yaw); guard let nf = tryStep(x: x, z: z, feet: ft) else { break }; ft = nf; d += 0.05 }
        return String(format: "grid %d×%d×%d of %.3f m, occupied %d; unit %.2f (eyes %.2f, body up to %.2f); floor %.2f; feet under camera %.2f (camera y %.2f), body %d cells; wall straight ahead at %.2f",
                      nx, ny, nz, vox, cells, unit, eye, height, floor, f, C[1], body(x: C[0], z: C[2], feet: f), d) + "\n  occupied cells by y (every 0.2 m): " + yHistogram()
    }

    /// Share of occupied cells in 0.2 m layers (peaks = floor, countertops, ceiling) - a scale check.
    func yHistogram() -> String {
        var h = [Int](repeating: 0, count: Int(Double(ny) * vox / 0.2) + 1)
        for y in 0..<ny { let c = occ[(y * nz * nx)..<((y + 1) * nz * nx)].reduce(0) { $0 + ($1 ? 1 : 0) }; h[Int(Double(y) * vox / 0.2)] += c }
        let tot = max(1, h.reduce(0, +))
        return h.enumerated().filter { $0.element * 100 / tot >= 2 }.map { String(format: "%.1f:%d%%", o[1] + Double($0.offset) * 0.2, $0.element * 100 / tot) }.joined(separator: " ")
    }
}
