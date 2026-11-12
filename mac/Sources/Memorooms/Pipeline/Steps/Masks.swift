// Step 2: keyframe selection and person masks.
// - keyframes: in each window of STEP consecutive frames the sharpest one, unless it is among the blurriest (sharpness >= quantile
//   SHARP_Q over ±1 s) - frames blurred by rotation are dropped;
// - person mask: Apple Vision person segmentation (VNGeneratePersonSegmentationRequest, accurate) on the 640×480 bicubic frame turned
//   upright (up_cam), matte >= 0.5, mapped back to the sensor orientation and dilated by a DIL px ellipse; padding bands are cut out
//   too. Mirrors are not cut out;
// - person scan: when a person is found in more than SCAN_SHARE of the keyframes, the person is what the recording is of - the
//   person masks are dropped and only the padding bands stay cut out.
// Writes <place>/keyframes.json ({"key": [...]}), <place>/masks/f_<n>.png (640×480, 255 = pixel used).
import CoreGraphics
import CoreML
import CoreVideo
import Foundation
import Vision

enum Masks {
    static let STEP = 3, SHARP_Q = 0.25, KEYFRAME_RATE = 5.0, WIN_S = 2.0           // STEP and sharpness window at 15 frames/s
    /// Selection window (in frames) from the frame rate in video.json: ~KEYFRAME_RATE keyframes/s (15 fps -> 3, 10 -> 2), sharpness window ±WIN_S s.
    static func steps(_ fr: [Frames.FrameRec]) -> (Int, Int) {
        guard fr.count > 1, let t = fr.last?.time, t > 0 else { return (STEP, 30) }
        let rate = Double(fr.count - 1) / t
        return (max(1, Int((rate / KEYFRAME_RATE).rounded())), max(1, Int((rate * WIN_S).rounded())))
    }
    static let THR = 0.5, DIL = 19
    /// A keyframe shows a person when the segmentation covers at least PERSON_MIN of it; a recording with a person in more than
    /// SCAN_SHARE of its keyframes is a scan of that person.
    static let PERSON_MIN = 0.01, SCAN_SHARE = 0.9
    /// All frames are keyframes, no selection: explicitly in place.json ("allFrames": Zip-NeRF examples, photo folders) or the source
    /// is a photo folder - instead of relying on the frame rate (5 fps gives step 1 only by accident; a video made from photos at 8 fps would lose half).
    static func allFrames(_ placeDir: String, _ video: Frames.Video) -> Bool {
        if PlaceInfo.load(placeDir)?.allFrames == true { return true }
        var isDir: ObjCBool = false
        return FileManager.default.fileExists(atPath: Paths.relocate(video.source, placeDir: placeDir), isDirectory: &isDir) && isDir.boolValue
    }

    struct Keyframes: Codable { let key: [Int] }

    /// Quantile (linear interpolation between sorted values).
    static func quantile(_ a: ArraySlice<Double>, _ q: Double) -> Double {
        let s = a.sorted(); let pos = q * Double(s.count - 1); let i = Int(pos.rounded(.down)), f = pos - Double(i)
        return i + 1 < s.count ? s[i] + (s[i + 1] - s[i]) * f : s[i]
    }

    static func select(_ sharpness: [Double], step: Int = STEP, win: Int = 30) -> [Int] {
        if step <= 1 { return Array(sharpness.indices) }                         // rate <= KEYFRAME_RATE (photo sequence): no neighbors to choose from, all frames
        var key = [Int]()
        for start in stride(from: 0, to: sharpness.count, by: step) {
            var sharpest = start
            for j in start..<min(start + step, sharpness.count) where sharpness[j] > sharpness[sharpest] { sharpest = j }
            let around = sharpness[max(0, sharpest - win)..<min(sharpness.count, sharpest + win + 1)]
            if sharpness[sharpest] >= quantile(around, SHARP_Q) { key.append(sharpest) }
        }
        return key
    }

    /// Ellipse structuring element like OpenCV getStructuringElement(MORPH_ELLIPSE, (n, n)): half-width of row dy.
    static func ellipseHalfWidths(_ n: Int) -> [Int] {
        let r = n / 2, c = n / 2; let inv = 1.0 / Double(r * r)
        return (0..<n).map { i in
            let dy = i - r
            let halfWidth = Double(c) * (Double(r * r - dy * dy) * inv).squareRoot()
            return Int(halfWidth.rounded(.toNearestOrEven))
        }
    }

    /// Dilation of a binary mask with an ellipse (adds nothing outside the image, like OpenCV dilate).
    static func dilate(_ m: [Bool], _ w: Int, _ h: Int, _ n: Int) -> [Bool] {
        let hw = ellipseHalfWidths(n), r = n / 2
        var horizontal = [Int: [Bool]]()                                        // mask dilated horizontally by ±dx (from per-row prefix sums)
        for dx in Set(hw) {
            var o = [Bool](repeating: false, count: w * h)
            for y in 0..<h {
                var prefix = [Int](repeating: 0, count: w + 1)
                for x in 0..<w { prefix[x + 1] = prefix[x] + (m[y * w + x] ? 1 : 0) }
                for x in 0..<w { o[y * w + x] = prefix[min(w, x + dx + 1)] - prefix[max(0, x - dx)] > 0 }
            }
            horizontal[dx] = o
        }
        // row y of the result = OR over dy of row y + dy dilated by the ellipse half-width at dy
        var out = [Bool](repeating: false, count: w * h)
        for i in 0..<n {
            let dy = i - r, row = horizontal[hw[i]]!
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

    /// Person pixels of a 640×480 frame (BGR, sensor orientation) from Apple Vision: the frame is turned upright by quarter turns from
    /// up_cam (image “up” direction in the camera frame: (0,-1) none, (-1,0) clockwise, (1,0) counterclockwise, (0,1) half), segmented,
    /// and the matte (>= 0.5) mapped back to the sensor orientation.
    static func personMask(_ x: Image8, up: [Double]) throws -> [Bool] {
        let W = 640, H = 480
        let ux = up.count > 1 ? up[0] : 0, uy = up.count > 1 ? up[1] : -1
        let turn = abs(ux) > abs(uy) ? (ux < 0 ? 1 : 3) : (uy < 0 ? 0 : 2)
        let (UW, UH) = turn % 2 == 1 ? (H, W) : (W, H)
        @inline(__always) func upright(_ sx: Int, _ sy: Int) -> Int {          // index into the upright image
            switch turn {
            case 1: return sx * UW + (H - 1 - sy)
            case 3: return (W - 1 - sx) * UW + sy
            case 2: return (H - 1 - sy) * UW + (W - 1 - sx)
            default: return sy * UW + sx
            }
        }
        var rgba = [UInt8](repeating: 255, count: UW * UH * 4)
        x.px.withUnsafeBufferPointer { src in
            for sy in 0..<H { for sx in 0..<W {
                let i = 3 * (sy * W + sx), o = 4 * upright(sx, sy)
                rgba[o] = src[i + 2]; rgba[o + 1] = src[i + 1]; rgba[o + 2] = src[i]   // BGR -> RGB
            } }
        }
        let image: CGImage = try rgba.withUnsafeMutableBytes { bytes in
            guard let ctx = CGContext(data: bytes.baseAddress, width: UW, height: UH, bitsPerComponent: 8, bytesPerRow: UW * 4,
                                      space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue),
                  let image = ctx.makeImage() else { throw Fail("could not prepare the frame for person segmentation") }
            return image
        }
        let request = VNGeneratePersonSegmentationRequest()
        request.qualityLevel = .accurate; request.outputPixelFormat = kCVPixelFormatType_OneComponent8
        try VNImageRequestHandler(cgImage: image).perform([request])
        var person = [Bool](repeating: false, count: W * H)
        guard let matte = request.results?.first?.pixelBuffer else { return person }
        CVPixelBufferLockBaseAddress(matte, .readOnly); defer { CVPixelBufferUnlockBaseAddress(matte, .readOnly) }
        let mw = CVPixelBufferGetWidth(matte), mh = CVPixelBufferGetHeight(matte), stride = CVPixelBufferGetBytesPerRow(matte)
        let p = CVPixelBufferGetBaseAddress(matte)!.assumingMemoryBound(to: UInt8.self)
        for sy in 0..<H { for sx in 0..<W {
            let u = upright(sx, sy), ux = u % UW, uy = u / UW
            person[sy * W + sx] = p[(uy * mh / UH) * stride + ux * mw / UW] >= 128
        } }
        return person
    }

    static func run(placeDir: String) throws {
        let files = PlaceFiles(placeDir)
        let video = try Frames.Video.load(files.videoJSON); let frames = video.frames
        let all = allFrames(placeDir, video), (step, win) = all ? (1, 1) : steps(frames), key = select(frames.map { $0.sharp }, step: step, win: win)
        try JSONEncoder().encode(Keyframes(key: key)).write(to: URL(fileURLWithPath: files.keyframesJSON))
        print("keyframes: \(key.count) of \(frames.count)" + (all ? " (all: example or photos)" : ""))
        try FileManager.default.createDirectory(atPath: files.masksDir, withIntermediateDirectories: true)
        let valid = try Image8.read(files.validPNG, channels: 1)
        var isBand = [Bool](repeating: false, count: 640 * 480)                 // nearest neighbor: pixel (3x, 3y)
        for y in 0..<480 { for x in 0..<640 { isBand[y * 640 + x] = valid.px[(y * valid.h / 480) * valid.w + x * valid.w / 640] < 128 } }
        let t0 = Date(); var maskedShareSum = 0.0, withPerson = 0
        for (n, k) in key.enumerated() {
            let im = try Image8.read(files.frame(frames[k].file))
            let person = try autoreleasepool { try personMask(Resample.resize(im, 640, 480, .bicubic), up: video.up_cam) }
            if Double(person.filter { $0 }.count) >= PERSON_MIN * Double(640 * 480) { withPerson += 1 }
            var masked = dilate(person, 640, 480, DIL)
            for i in 0..<(640 * 480) where isBand[i] { masked[i] = true }
            var o = Image8(w: 640, h: 480, c: 1)
            for i in 0..<(640 * 480) { o.px[i] = masked[i] ? 0 : 255 }
            try o.write(files.mask(frames[k].file))
            maskedShareSum += Double(masked.filter { $0 }.count) / Double(640 * 480)
            if n % 20 == 0 { Progress.report(Double(n) / Double(key.count)) }
            if n % 500 == 0 { print("\(n)/\(key.count); \(Int(Date().timeIntervalSince(t0))) s") }
        }
        let personScan = Double(withPerson) > SCAN_SHARE * Double(key.count)
        if personScan {                                                         // the same mask for every keyframe: the bands alone
            var bands = Image8(w: 640, h: 480, c: 1)
            for i in 0..<(640 * 480) { bands.px[i] = isBand[i] ? 0 : 255 }
            for k in key { try bands.write(files.mask(frames[k].file)) }
            maskedShareSum = Double(isBand.filter { $0 }.count) / Double(640 * 480) * Double(key.count)
        }
        print(String(format: "a person in %d of %d keyframes (%.0f %%): %@", withPerson, key.count, Double(withPerson) / Double(max(key.count, 1)) * 100,
                     personScan ? "a person scan - person masks dropped" : "person masks kept"))
        // non-key frames are not needed in later steps (COLMAP, session, depth, training, slideshow) - deleted (disk space)
        let keep = Set(key.map { frames[$0].file }); var freed = 0
        for f in frames where !keep.contains(f.file) { if (try? FileManager.default.removeItem(atPath: files.frame(f.file))) != nil { freed += 1 } }
        print(String(format: "DONE: mask (\(personScan ? "bands only" : "person + bands")) on average %.1f %% of frame; deleted non-key frames: %d; %.0f s", maskedShareSum / Double(key.count) * 100,
                     freed, Date().timeIntervalSince(t0)))
    }
}
