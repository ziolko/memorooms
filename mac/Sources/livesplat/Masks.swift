// Step 2 (stage3/steps/s02_masks.py): keyframe selection and person masks.
// - keyframes: in each window of STEP consecutive frames the sharpest one, unless it is among the blurriest (sharpness >= quantile
//   SHARP_Q over ±1 s) - frames blurred by rotation are dropped;
// - person mask: Mask2Former COCO panoptic swin-tiny in CoreML (mac/convert/mask2former.py; image as in Python: 640×480 bicubic,
//   384×384 bilinear, ImageNet normalization), “person” class share > 0.5 or person = top-scoring class, dilated by a DIL px ellipse;
//   padding bands are cut out too. Mirrors are not cut out (decision 2026-10-28).
// Writes <D>/keyframes.json ({"key": [...]}), <D>/masks/f_<n>.png (640×480, 255 = pixel used).
import CoreML
import Foundation

enum Masks {
    static let STEP = 3, SHARP_Q = 0.25, KEY_RATE = 5.0, WIN_S = 2.0           // STEP and sharpness window at 15 frames/s
    /// Selection window (in frames) from the frame rate in video.json: ~KEY_RATE keyframes/s (15 fps -> 3, 10 -> 2), sharpness window ±WIN_S s.
    static func steps(_ fr: [Frames.FrameRec]) -> (Int, Int) {
        guard fr.count > 1, let t = fr.last?.time, t > 0 else { return (STEP, 30) }
        let rate = Double(fr.count - 1) / t
        return (max(1, Int((rate / KEY_RATE).rounded())), max(1, Int((rate * WIN_S).rounded())))
    }
    static let THR = 0.5, DIL = 19
    /// All frames are keyframes, no selection (2026-11-10): explicitly in place.json ("allFrames": Zip-NeRF examples, photo folders) or the source
    /// is a photo folder - instead of relying on the frame rate (5 fps gives step 1 only by accident; a video made from photos at 8 fps would lose half).
    static func allFrames(_ D: String, _ video: Frames.Video) -> Bool {
        let j = (try? JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/place.json")))) as? [String: Any]
        if j?["allFrames"] as? Bool == true { return true }
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: Paths.relocate(video.source, D: D), isDirectory: &isDir) && isDir.boolValue
    }

    struct Keyframes: Codable { let key: [Int] }

    /// Quantile like numpy (linear interpolation between sorted values).
    static func quantile(_ a: ArraySlice<Double>, _ q: Double) -> Double {
        let s = a.sorted(); let pos = q * Double(s.count - 1); let i = Int(pos.rounded(.down)), f = pos - Double(i)
        return i + 1 < s.count ? s[i] + (s[i + 1] - s[i]) * f : s[i]
    }

    static func select(_ sh: [Double], step: Int = STEP, win: Int = 30) -> [Int] {
        if step <= 1 { return Array(sh.indices) }                                // rate <= KEY_RATE (photo sequence): no neighbors to choose from, all frames (2026-11-07)
        var key = [Int]()
        for k in stride(from: 0, to: sh.count, by: step) {
            var k2 = k
            for j in k..<min(k + step, sh.count) where sh[j] > sh[k2] { k2 = j }
            if sh[k2] >= quantile(sh[max(0, k2 - win)..<min(sh.count, k2 + win + 1)], SHARP_Q) { key.append(k2) }
        }
        return key
    }

    /// Ellipse structuring element like cv2.getStructuringElement(MORPH_ELLIPSE, (n, n)): half-width of row dy.
    static func ellipseHalfWidths(_ n: Int) -> [Int] {
        let r = n / 2, c = n / 2; let inv = 1.0 / Double(r * r)
        return (0..<n).map { i in let dy = i - r; return Int((Double(c) * (Double(r * r - dy * dy) * inv).squareRoot()).rounded(.toNearestOrEven)) }
    }

    /// Dilation of a binary mask with an ellipse (adds nothing outside the image, like cv2.dilate).
    static func dilate(_ m: [Bool], _ w: Int, _ h: Int, _ n: Int) -> [Bool] {
        let hw = ellipseHalfWidths(n), r = n / 2
        var hor = [Int: [Bool]]()                                               // horizontal dilation by dx (from prefix sums)
        for dx in Set(hw) {
            var o = [Bool](repeating: false, count: w * h)
            for y in 0..<h {
                var pre = [Int](repeating: 0, count: w + 1)
                for x in 0..<w { pre[x + 1] = pre[x] + (m[y * w + x] ? 1 : 0) }
                for x in 0..<w { o[y * w + x] = pre[min(w, x + dx + 1)] - pre[max(0, x - dx)] > 0 }
            }
            hor[dx] = o
        }
        var out = [Bool](repeating: false, count: w * h)
        for i in 0..<n {
            let dy = i - r, row = hor[hw[i]]!
            for y in max(0, -dy)..<min(h, h - dy) {
                let s = (y + dy) * w, d = y * w
                for x in 0..<w where row[s + x] { out[d + x] = true }
            }
        }
        return out
    }

    /// Compiled model <models>/<name>.mlmodelc (the app doesn't compile models: compilation is a preparation step, mac/convert/README.md).
    static func loadModel(_ name: String, units: MLComputeUnits = .cpuAndGPU) throws -> MLModel {
        let compiled = URL(fileURLWithPath: "\(Paths.models)/\(name).mlmodelc")
        guard FileManager.default.fileExists(atPath: compiled.path) else { throw Fail("missing model \(compiled.path)") }
        let cfg = MLModelConfiguration(); cfg.computeUnits = units
        return try MLModel(contentsOf: compiled, configuration: cfg)
    }

    static func run(D: String) throws {
        let data = try Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))
        let video = try JSONDecoder().decode(Frames.Video.self, from: data); let fr = video.frames
        let all = allFrames(D, video), (step, win) = all ? (1, 1) : steps(fr), key = select(fr.map { $0.sharp }, step: step, win: win)
        try JSONEncoder().encode(Keyframes(key: key)).write(to: URL(fileURLWithPath: "\(D)/keyframes.json"))
        print("keyframes: \(key.count) of \(fr.count)" + (all ? " (all: example or photos)" : ""))
        try FileManager.default.createDirectory(atPath: "\(D)/masks", withIntermediateDirectories: true)
        let valid = try Image8.read("\(D)/valid.png", channels: 1)
        var padN = [Bool](repeating: false, count: 640 * 480)                   // cv2.INTER_NEAREST: pixel (3x, 3y)
        for y in 0..<480 { for x in 0..<640 { padN[y * 640 + x] = valid.px[(y * valid.h / 480) * valid.w + x * valid.w / 640] < 128 } }
        let model = try loadModel("Mask2FormerPerson")
        let mean = [0.485, 0.456, 0.406].map { Float($0) }, std = [0.229, 0.224, 0.225].map { Float($0) }
        let todo = key; let t0 = Date(); var cov = 0.0
        let inp = try MLMultiArray(shape: [1, 3, 384, 384], dataType: .float32)
        for (n, k) in todo.enumerated() {
            let im = try Image8.read("\(D)/video/\(fr[k].file)")
            let x = Resample.resize(Resample.resize(im, 640, 480, .bicubic), 384, 384, .bilinear)
            let p = inp.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(384 * 384) {
                for c in 0..<3 { p[c * 384 * 384 + i] = (Float(x.px[3 * i + 2 - c]) / 255 - mean[c]) / std[c] }   // BGR -> RGB
            }
            if let dump = ProcessInfo.processInfo.environment["LIVESPLAT_DUMP"], fr[k].file.hasPrefix(dump) {   // diagnostics: network input
                try Data(bytes: p, count: 3 * 384 * 384 * 4).write(to: URL(fileURLWithPath: "\(D)/dump_\(dump).f32"))
            }
            let m: [Bool] = try autoreleasepool {                              // network output (IOSurface) released immediately, not at process end
                let out = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: ["pixels": inp]))
                let share = out.featureValue(for: "share")!.multiArrayValue!, top = out.featureValue(for: "top")!.multiArrayValue!
                let sp = share.dataPointer.assumingMemoryBound(to: Float.self), tp = top.dataPointer.assumingMemoryBound(to: Float.self)
                var m = [Bool](repeating: false, count: 640 * 480)
                for i in 0..<(640 * 480) {
                    let b = tp[i] > 0.5 ? 255.0 : (Double(sp[i]) * 255).rounded(.toNearestOrEven)   // like torch: round(share·255) as a byte
                    m[i] = b > THR * 255
                }
                return m
            }
            var d = dilate(m, 640, 480, DIL)
            for i in 0..<(640 * 480) where padN[i] { d[i] = true }
            var o = Image8(w: 640, h: 480, c: 1)
            for i in 0..<(640 * 480) { o.px[i] = d[i] ? 0 : 255 }
            try o.write("\(D)/masks/\(fr[k].file.dropLast(4)).png")
            cov += Double(d.filter { $0 }.count) / Double(640 * 480)
            if n % 20 == 0 { Progress.report(Double(n) / Double(todo.count)) }
            if n % 500 == 0 { print("\(n)/\(todo.count); \(Int(Date().timeIntervalSince(t0))) s") }
        }
        // non-key frames are not needed in later steps (COLMAP, session, depth, training, slideshow) - deleted (disk space)
        let keep = Set(key.map { fr[$0].file }); var freed = 0
        for f in fr where !keep.contains(f.file) { if (try? FileManager.default.removeItem(atPath: "\(D)/video/\(f.file)")) != nil { freed += 1 } }
        print(String(format: "DONE: mask (person + bands) on average %.1f %% of frame; deleted non-key frames: %d; %.0f s", cov / Double(todo.count) * 100,
                     freed, Date().timeIntervalSince(t0)))
    }
}
