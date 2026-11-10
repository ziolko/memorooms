// Comparisons for the regression test (mac/tests/regression.sh) of steps whose output is not bit-reproducible between runs:
// camera poses from the colmap step and consistent depth maps from the depth-cons step.
import Foundation

enum Compare {
    /// Camera poses of two COLMAP models (`livesplat compare-poses <modelA> <modelB>`): model B is aligned to A with a similarity
    /// transform (Umeyama on camera centers), then per image: center distance in % of the scene size (RMS distance of centers from
    /// their mean) and rotation difference in degrees. Prints one line: images, median/max position, median/max rotation.
    static func poses(_ dirA: String, _ dirB: String) throws {
        let a = try Colmap.load(dirA), b = try Colmap.load(dirB)
        let posesA = cameras(a), posesB = cameras(b)
        let names = posesA.keys.filter { posesB[$0] != nil }.sorted()
        guard names.count >= 3 else { throw Fail("too few common images: \(names.count)") }
        let n = Double(names.count)
        var meanA: Mat3.V3 = (0, 0, 0), meanB: Mat3.V3 = (0, 0, 0)
        for name in names { meanA = Mat3.add(meanA, posesA[name]!.center); meanB = Mat3.add(meanB, posesB[name]!.center) }
        meanA = Mat3.smul(meanA, 1 / n); meanB = Mat3.smul(meanB, 1 / n)
        // cross-covariance H = Σ (a - meanA)(b - meanB)ᵀ; rotation taking A onto B from its SVD
        var H = [Double](repeating: 0, count: 9), spreadA = 0.0, spreadB = 0.0
        for name in names {
            let da = Mat3.sub(posesA[name]!.center, meanA), db = Mat3.sub(posesB[name]!.center, meanB)
            let va = [da.0, da.1, da.2], vb = [db.0, db.1, db.2]
            for r in 0..<3 { for c in 0..<3 { H[3 * r + c] += vb[r] * va[c] } }
            spreadA += Mat3.dot(da, da); spreadB += Mat3.dot(db, db)
        }
        let (U, s, V) = Mat3.svd3(H)
        var D = Mat3.I3; if Mat3.det(Mat3.mul(U, Mat3.tr(V))) < 0 { D[8] = -1 }
        let rotationAB = Mat3.mul(Mat3.mul(U, D), Mat3.tr(V))                 // maps A's frame onto B's
        let scaleAB = (s[0] * D[0] + s[1] * D[4] + s[2] * D[8]) / spreadA
        let sceneSize = (spreadB / n).squareRoot()
        var positionPercent = [Double](), rotationDegrees = [Double]()
        for name in names {
            let pa = posesA[name]!, pb = posesB[name]!
            let mapped = Mat3.smul(Mat3.mulv(rotationAB, Mat3.sub(pa.center, meanA)), scaleAB)
            positionPercent.append(Mat3.norm(Mat3.sub(mapped, Mat3.sub(pb.center, meanB))) / sceneSize * 100)
            // camera rotations are world -> camera: compare R_B with R_A · rotationABᵀ
            let delta = Mat3.mul(pb.rotation, Mat3.tr(Mat3.mul(pa.rotation, Mat3.tr(rotationAB))))
            rotationDegrees.append(Mat3.acosClamped((delta[0] + delta[4] + delta[8] - 1) / 2) * 180 / .pi)
        }
        print(String(format: "poses: %d common images (%d / %d), position median %.4f%% max %.4f%% of scene size, rotation median %.4f° max %.4f°",
                     names.count, posesA.count, posesB.count, median(positionPercent), positionPercent.max()!,
                     median(rotationDegrees), rotationDegrees.max()!))
    }

    /// Camera center and world -> camera rotation per image name.
    private static func cameras(_ model: Colmap.Model) -> [String: (center: Mat3.V3, rotation: Mat3.M3)] {
        var out = [String: (center: Mat3.V3, rotation: Mat3.M3)]()
        for image in model.images.values {
            let R = Colmap.Model.rot(image.q), t: Mat3.V3 = (image.t[0], image.t[1], image.t[2])
            out[image.name] = (Mat3.smul(Mat3.mulv(Mat3.tr(R), t), -1), R)
        }
        return out
    }

    /// Consistent depth maps of two runs (`livesplat compare-depth <da3cA> <da3cB>`): for every frame file present in both folders,
    /// the depth (first 640×480 UInt16 values, mm) of pixels valid in both; prints the share of differing pixels and the mean/max
    /// absolute difference in mm.
    static func depth(_ dirA: String, _ dirB: String) throws {
        let fm = FileManager.default
        let files = try fm.contentsOfDirectory(atPath: dirA).filter { $0.hasSuffix(".bin") && fm.fileExists(atPath: "\(dirB)/\($0)") }.sorted()
        guard !files.isEmpty else { throw Fail("no common depth files in \(dirA) and \(dirB)") }
        let pixels = 640 * 480
        var compared = 0, differing = 0, sumAbs = 0.0, maxAbs = 0
        for file in files {
            let da = try Data(contentsOf: URL(fileURLWithPath: "\(dirA)/\(file)")), db = try Data(contentsOf: URL(fileURLWithPath: "\(dirB)/\(file)"))
            guard da.count >= 2 * pixels, db.count >= 2 * pixels else { continue }
            da.withUnsafeBytes { ra in db.withUnsafeBytes { rb in
                for p in 0..<pixels {
                    let za = Int(ra.loadUnaligned(fromByteOffset: 2 * p, as: UInt16.self)), zb = Int(rb.loadUnaligned(fromByteOffset: 2 * p, as: UInt16.self))
                    guard za > 0, zb > 0 else { continue }
                    compared += 1
                    let diff = abs(za - zb)
                    if diff > 0 { differing += 1; sumAbs += Double(diff); maxAbs = max(maxAbs, diff) }
                }
            } }
        }
        print(String(format: "depth: %d frames, %d pixels, differing %.3f%%, mean |diff| %.3f mm, max |diff| %d mm",
                     files.count, compared, 100 * Double(differing) / Double(max(compared, 1)), sumAbs / Double(max(compared, 1)), maxAbs))
    }
}
