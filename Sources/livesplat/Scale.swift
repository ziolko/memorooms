// Krok 4: skala metryczna (film bez IMU). Domyślnie z typowej odległości filmowania; wariant DA2 (runDA2): głębia punktów COLMAP (colmap/points_colmap.json) kontra metryczna głębia monokularna
// Depth Anything V2 Metric Indoor Small w CoreML (mac/convert/depth_metric.py: wejście 924×518 po normalizacji ImageNet, wyjście
// w górę do 1920×1080) na co EVERY-tym zdjęciu: kadr bez pasów (valid_rows) dwusześciennie do 924×518, punkt (x, y) klatki W×H ->
// piksel wyjścia (x·1920/W, (y - r0)·1080/(r1 - r0)). Skala = mediana po zdjęciach z median d_metr / z_colmap.
// (5.11: zamiast założonej odległości filmowania 2,5 m - ta myliła się 1,9× w ciasnym mieszkaniu ARKitScenes 43828272.)
// Zapis <D>/colmap/metric_scale.json.
import CoreML
import Foundation

enum Scale {
    static let EVERY = 4, IN_H = 518, IN_W = 924, OUT_H = 1080, OUT_W = 1920, MIN_PTS = 30

    static let DIST = 2.5

    /// Domyślnie: typowa odległość filmowania DIST m (mediana po zdjęciach z median głębi punktów COLMAP); LSP_SCALE=da2 - DA2 Metric
    /// (5.11: na ARKitScenes 43828272 DA2 2,14× za duża skala, odległość 1,92×; na IMG_0912 obie zgodne - na razie odległość).
    static func run(D: String) throws {
        if ProcessInfo.processInfo.environment["LSP_SCALE"] == "da2" { try runDA2(D: D); return }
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

    static func runDA2(D: String) throws {
        let video = try JSONDecoder().decode(Frames.Video.self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json")))
        let r0 = video.valid_rows[0], r1 = video.valid_rows[1], W = video.width
        let pts = try JSONDecoder().decode([String: [[Double]]].self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/colmap/points_colmap.json")))
        let model = try Masks.loadModel("DepthMetric")
        let mean: [Float] = [0.485, 0.456, 0.406], std: [Float] = [0.229, 0.224, 0.225]
        let inp = try MLMultiArray(shape: [1, 3, NSNumber(value: IN_H), NSNumber(value: IN_W)], dataType: .float32)
        let sx = Double(OUT_W) / Double(W), sy = Double(OUT_H) / Double(r1 - r0)
        var per = [Double]()
        let names = pts.keys.sorted()
        for (j, n) in stride(from: 0, to: names.count, by: EVERY).map({ names[$0] }).enumerated() {
            let p = pts[n]!.filter { $0[1] >= Double(r0) && $0[1] < Double(r1 - 1) && $0[0] >= 0 && $0[0] < Double(W) }
            if p.count < MIN_PTS { continue }
            let im = try Image8.read("\(D)/colmap/images/\(n)").rows(r0, r1)
            let x = Resample.resize(im, IN_W, IN_H, .bicubic)
            let ip = inp.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(IN_H * IN_W) { for c in 0..<3 { ip[c * IN_H * IN_W + i] = (Float(x.px[3 * i + 2 - c]) / 255 - mean[c]) / std[c] } }
            let r: Double = try autoreleasepool {                                 // wynik sieci zwalniany od razu
                let d = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["pixels": inp])).featureValue(for: "depth")!.multiArrayValue!
                let dp = Depth.floats(d)
                return median(p.map { q in
                    let ox = min(OUT_W - 1, Int(q[0] * sx)), oy = min(OUT_H - 1, Int((q[1] - Double(r0)) * sy))
                    return Double(dp[oy * OUT_W + ox]) / q[2]
                })
            }
            per.append(r)
            if j % 20 == 0 { Progress.report(Double(j * EVERY) / Double(names.count)) }
        }
        guard !per.isEmpty else { throw Fail("skala: brak zdjęć z punktami COLMAP") }
        let s = median(per)
        try JSONSerialization.data(withJSONObject: ["scale": s, "per_image": per, "model": "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"],
                                   options: .prettyPrinted).write(to: URL(fileURLWithPath: "\(D)/colmap/metric_scale.json"))
        print(String(format: "GOTOWE: skala %.4f m/jedn. COLMAP (%d zdjęć; rozrzut p10/p90 %.3f/%.3f)", s, per.count,
                     per.sorted()[per.count / 10], per.sorted()[per.count * 9 / 10]))
    }
}
