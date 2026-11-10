// Step 4: metric scale. Recording from the iPhone app: from LiDAR or IMU (ScaleSources.swift); otherwise from the typical filming
// distance DIST (median over images of the median depth of COLMAP points from colmap/points_colmap.json).
// (The distance assumption can be off by ~2× in cramped rooms; a metric depth network is not more reliable there.)
// Writes <place>/colmap/metric_scale.json.
import Foundation

enum Scale {
    static let MIN_PTS = 30

    static let DIST = 2.5

    static func run(placeDir: String) throws {
        let files = PlaceFiles(placeDir)
        let pts = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: files.colmapPoints)))
        // median point depth of each image with enough points
        let perImage = pts.keys.sorted().compactMap { n -> Double? in let p = pts[n]!; return p.count >= MIN_PTS ? median(p.map { $0[2] }) : nil }
        guard !perImage.isEmpty else { throw Fail("scale: no images with COLMAP points") }
        let med = median(perImage), distanceScale = DIST / med
        // recording from the iPhone app: LiDAR or IMU (ScaleSources.swift); otherwise the assumed filming distance
        if let (s, src, all) = fromRecording(placeDir) {
            var j: [String: Any] = ["scale": s, "source": src, "sources": all, "distance_guess": distanceScale]; j["median_depth"] = med
            try JSONSerialization.data(withJSONObject: j, options: .prettyPrinted).write(to: URL(fileURLWithPath: files.metricScale))
            print(String(format: "DONE: scale %.4f m/COLMAP unit from %@ (the assumed filming distance would give %.4f, %.2f×)", s, src, distanceScale, distanceScale / s))
            return
        }
        try JSONSerialization.data(withJSONObject: ["scale": distanceScale, "source": "distance", "median_depth": med, "dist": DIST, "images": perImage.count], options: .prettyPrinted)
            .write(to: URL(fileURLWithPath: files.metricScale))
        print(String(format: "DONE: scale %.4f m/COLMAP unit (median filming distance %.3f units = %.1f m, %d images)", distanceScale, med, DIST, perImage.count))
    }
}
