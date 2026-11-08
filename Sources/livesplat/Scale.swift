// Krok 4: skala metryczna. Nagranie z aplikacji iPhone'a: z LiDAR-u albo IMU (ScaleSources.swift); inaczej z typowej odległości
// filmowania DIST (mediana po zdjęciach z median głębi punktów COLMAP z colmap/points_colmap.json).
// (5.11: odległość myliła się 1,9× w ciasnym mieszkaniu ARKitScenes 43828272, ale metryczna sieć Depth Anything V2 jeszcze bardziej, 2,14× -
// wariant z siecią usunięty 8.11.)
// Zapis <D>/colmap/metric_scale.json.
import Foundation

enum Scale {
    static let MIN_PTS = 30

    static let DIST = 2.5

    static func run(D: String) throws {
        let pts = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/colmap/points_colmap.json")))
        let per = pts.keys.sorted().compactMap { n -> Double? in let p = pts[n]!; return p.count >= MIN_PTS ? median(p.map { $0[2] }) : nil }
        guard !per.isEmpty else { throw Fail("skala: brak zdjęć z punktami COLMAP") }
        let med = median(per), sd = DIST / med
        // nagranie z aplikacji iPhone'a: LiDAR albo IMU (ScaleSources.swift); inaczej założona odległość filmowania
        if let (s, src, all) = fromRecording(D) {
            var j: [String: Any] = ["scale": s, "source": src, "sources": all, "distance_guess": sd]; j["median_depth"] = med
            try JSONSerialization.data(withJSONObject: j, options: .prettyPrinted).write(to: URL(fileURLWithPath: "\(D)/colmap/metric_scale.json"))
            print(String(format: "GOTOWE: skala %.4f m/jedn. COLMAP z %@ (założona odległość filmowania dałaby %.4f, %.2f×)", s, src, sd, sd / s))
            return
        }
        try JSONSerialization.data(withJSONObject: ["scale": sd, "source": "distance", "median_depth": med, "dist": DIST, "images": per.count], options: .prettyPrinted)
            .write(to: URL(fileURLWithPath: "\(D)/colmap/metric_scale.json"))
        print(String(format: "GOTOWE: skala %.4f m/jedn. COLMAP (mediana odległości filmowania %.3f jedn. = %.1f m, %d zdjęć)", sd, med, DIST, per.count))
    }
}
