// Brightness of the training frames against each other, from the COLMAP points: a scene point seen in several frames should have
// the same brightness in all of them, so the frames' differences at their common points measure how the camera's tone mapping
// (a global curve that follows the scene, even under locked exposure) changed between them. One log gain per frame, in the photos'
// encoded values - what training multiplies the render by before comparing it with the frame's photo. The recording's median frame
// has gain 0 (all recordings of the place together: their exposure differences are gains too), so the model keeps the brightness most frames have and only the frames that differ are corrected.
import Foundation
import MemoroomsShared

enum FrameGains {
    /// The brightness (log of the encoded luminance) of COLMAP point `point` in frame `image`.
    struct Sample { let image: Int, point: Int, value: Float }
    /// session/gains.json: the frames' log gains (session frame order) and whether the whole recording was made with the camera's
    /// global tone mapping (recording.json "toneMapping": "global") - then the gains are all that differs between its frames.
    struct Saved: Codable { let globalToneMapping: Bool; let gains: [Float] }

    static func load(_ path: String) -> Saved? {
        guard let data = FileManager.default.contents(atPath: path) else { return nil }
        return try? JSONDecoder().decode(Saved.self, from: data)
    }

    /// Whether the place's recordings (recording.json next to each video, Recordings.swift) say every frame was taken with global tone mapping.
    static func recordedWithGlobalToneMapping(placeDir: String) -> Bool {
        let all = Recordings.of(placeDir)
        return !all.isEmpty && all.allSatisfy { video in
            let folder = (video as NSString).deletingLastPathComponent
            guard let data = FileManager.default.contents(atPath: "\(folder)/\(RecordingInfo.fileName)"),
                  let recording = try? JSONDecoder().decode(RecordingInfo.self, from: data) else { return false }
            return recording.toneMapping == "global"
        }
    }
    static let MIN_SAMPLES = 20, ROUNDS = 30

    /// Log gain per frame: value ≈ gain(image) + level(point), least absolute deviations by alternating medians. Frames with
    /// fewer than MIN_SAMPLES usable points take their neighbours' gains (linear in frame order).
    static func solve(images: Int, samples all: [Sample]) -> [Float] {
        var perPoint = [Int: Int]()
        for s in all { perPoint[s.point, default: 0] += 1 }
        let samples = all.filter { perPoint[$0.point]! >= 2 }
        var byImage = [[Int]](repeating: [], count: images), byPoint = [Int: [Int]]()
        for (i, s) in samples.enumerated() { byImage[s.image].append(i); byPoint[s.point, default: []].append(i) }
        func median(_ values: [Float]) -> Float { let sorted = values.sorted(); return sorted[sorted.count / 2] }
        var gain = [Float](repeating: 0, count: images), level = [Int: Float]()
        let solved = (0..<images).map { byImage[$0].count >= MIN_SAMPLES }
        for _ in 0..<ROUNDS {
            for (point, indices) in byPoint { level[point] = median(indices.map { samples[$0].value - gain[samples[$0].image] }) }
            for image in 0..<images where solved[image] { gain[image] = median(byImage[image].map { samples[$0].value - level[samples[$0].point]! }) }
            let typical = median((0..<images).filter { solved[$0] }.map { gain[$0] } + [0])
            for image in 0..<images where solved[image] { gain[image] -= typical }
        }
        // frames without enough points: between the nearest solved frames
        let known = (0..<images).filter { solved[$0] }
        if let first = known.first, let last = known.last {
            for image in 0..<images where !solved[image] {
                if image < first { gain[image] = gain[first] } else if image > last { gain[image] = gain[last] } else {
                    let before = known.last { $0 < image }!, after = known.first { $0 > image }!
                    gain[image] = gain[before] + (gain[after] - gain[before]) * Float(image - before) / Float(after - before)
                }
            }
        }
        let left = samples.map { abs($0.value - gain[$0.image] - (level[$0.point] ?? 0)) }.sorted()
        let sortedGains = gain.sorted()
        print(String(format: "frame gains: %d samples of %d points in %d of %d frames; gains x%.2f..x%.2f (5%%..95%%); a point's brightness differs between frames by %.3f (median, log) after them",
                     samples.count, byPoint.count, known.count, images, exp(sortedGains[images / 20]), exp(sortedGains[images - 1 - images / 20]), left.isEmpty ? 0 : left[left.count / 2]))
        return gain
    }
}
