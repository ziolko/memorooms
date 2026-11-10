// Step 4: metric scale. Recording from the iPhone app: from LiDAR or IMU (ScaleSources.swift); otherwise from the typical filming
// distance DIST (median over images of the median depth of COLMAP points from colmap/points_colmap.json).
// (2026-11-05: the distance was off by 1.9× in the cramped ARKitScenes apartment 43828272, but the metric Depth Anything V2 network was even worse, 2.14× -
// the network variant was removed 2026-11-08.)
// Writes <D>/colmap/metric_scale.json.
import Foundation

enum Scale {
    static let MIN_PTS = 30

    static let DIST = 2.5

    static func run(D: String) throws {
        let pts = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/colmap/points_colmap.json")))
        let per = pts.keys.sorted().compactMap { n -> Double? in let p = pts[n]!; return p.count >= MIN_PTS ? median(p.map { $0[2] }) : nil }
        guard !per.isEmpty else { throw Fail("scale: no images with COLMAP points") }
        let med = median(per), sd = DIST / med
        // recording from the iPhone app: LiDAR or IMU (ScaleSources.swift); otherwise the assumed filming distance
        if let (s, src, all) = fromRecording(D) {
            var j: [String: Any] = ["scale": s, "source": src, "sources": all, "distance_guess": sd]; j["median_depth"] = med
            try JSONSerialization.data(withJSONObject: j, options: .prettyPrinted).write(to: URL(fileURLWithPath: "\(D)/colmap/metric_scale.json"))
            print(String(format: "DONE: scale %.4f m/COLMAP unit from %@ (the assumed filming distance would give %.4f, %.2f×)", s, src, sd, sd / s))
            return
        }
        try JSONSerialization.data(withJSONObject: ["scale": sd, "source": "distance", "median_depth": med, "dist": DIST, "images": per.count], options: .prettyPrinted)
            .write(to: URL(fileURLWithPath: "\(D)/colmap/metric_scale.json"))
        print(String(format: "DONE: scale %.4f m/COLMAP unit (median filming distance %.3f units = %.1f m, %d images)", sd, med, DIST, per.count))
    }
}
