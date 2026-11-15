// Step 1: frames from the video, every EVERY-th. AVFoundation decoding to BGRA in Rec.709 space (HDR video
// mapped to SDR during decoding), rotated like the displayed image, portrait additionally rotated left (image top = left side of the frame),
// width 1920, black padding bands to 4:3 (1920×1440); valid.png = image area (255). Frame sharpness = variance of the
// grayscale Laplacian (640 px, without bands) - for keyframe selection in step 2.
// Instead of a video there can be a photo directory (runPhotos): each photo is a frame, ordered by name.
// The lens the calibration starts from (video.json f, cx, cy): the intrinsics the iPhone recorded with the video (recording.json), otherwise
// a HFOV° field of view around the image center.
// Writes <place>/video/f_<n>.jpg, <place>/valid.png, <place>/video.json (frames: file, time, sharpness; up_cam = image “up” direction in the camera frame).
import Accelerate
import AVFoundation
import CoreVideo
import Foundation
import ImageIO
import MemoroomsShared

enum Frames {
    static let W = 1920, H = 1440                                               // largest frame size (video at least 1920 wide)
    static let RATE = 15.0                                                      // target frames/s (30 fps: every second one)
    /// Which video frames to take (every n-th): ~RATE frames/s regardless of the video fps (30 -> 2, 60 -> 4, 10 -> 1).
    static func every(_ fps: Double) -> Int { max(1, Int((fps / RATE).rounded())) }
    /// Frame width: a multiple of 640 (session textures 640×480 = integer downscale), at most W; the video may be upscaled
    /// by at most UPSCALE (AVFoundation multiplies width by the pixel aspect ratio, so e.g. a 1918 px video still gets 1920, not 1280).
    static let UPSCALE = 0.05
    static func width(_ srcW: Int) -> Int { 640 * max(1, min(W / 640, Int((Double(srcW) / 640 * (1 + UPSCALE)).rounded(.down)))) }
    static let HFOV = 95.0                                                      // initial horizontal field of view (iPhone 0.5×) when the recording has no intrinsics; COLMAP determines the focal length

    struct FrameRec: Codable { let file: String; let time: Double; let sharp: Double }
    struct Video: Codable {
        let source: String; let fps: Double; let width: Int; let height: Int; let valid_rows: [Int]; let up_cam: [Double]
        let f: Double; let cx: Double; let cy: Double; let frames: [FrameRec]
        /// video.json at the given path (PlaceFiles.videoJSON).
        static func load(_ path: String) throws -> Video { try JSONDecoder().decode(Video.self, from: Data(contentsOf: URL(fileURLWithPath: path))) }
    }
    /// Frame crop and “up”: view.json, or the same keys in video.json.
    struct View: Codable { var valid_rows: [Int]? = nil; var up_cam: [Double]? = nil }

    /// Frame crop and “up” right at step start (<place>/view.json): the window preview shows frames upright before video.json exists.
    static func writeView(_ files: PlaceFiles, rows: [Int], up: [Double]) throws {
        try JSONSerialization.data(withJSONObject: ["valid_rows": rows, "up_cam": up]).write(to: URL(fileURLWithPath: files.viewJSON))
    }

    /// Rotate a frame clockwise by a multiple of 90° (BGR).
    static func rotate(_ im: Image8, cw: Int) -> Image8 {
        let r = ((cw % 360) + 360) % 360                                        // 0, 90, 180 or 270
        if r == 0 { return im }
        let ow = r == 180 ? im.w : im.h, oh = r == 180 ? im.h : im.w
        var o = Image8(w: ow, h: oh, c: 3)
        @inline(__always) func target(_ x: Int, _ y: Int) -> (Int, Int) {
            switch r {
            case 90: return (im.h - 1 - y, x)
            case 180: return (im.w - 1 - x, im.h - 1 - y)
            default: return (y, im.w - 1 - x)                               // 270
            }
        }
        for y in 0..<im.h {
            for x in 0..<im.w {
                let (nx, ny) = target(x, y)
                for ch in 0..<3 { o.px[(ny * ow + nx) * 3 + ch] = im.px[(y * im.w + x) * 3 + ch] }
            }
        }
        return o
    }

    /// High-quality resize (vImage, Lanczos).
    static func resize(_ im: Image8, _ w: Int, _ h: Int) -> Image8 {
        if im.w == w && im.h == h { return im }
        var argb = [UInt8](repeating: 255, count: im.w * im.h * 4)              // BGR -> ARGB for vImage
        for i in 0..<(im.w * im.h) { argb[4 * i + 1] = im.px[3 * i + 2]; argb[4 * i + 2] = im.px[3 * i + 1]; argb[4 * i + 3] = im.px[3 * i] }
        var out = [UInt8](repeating: 0, count: w * h * 4)
        argb.withUnsafeMutableBytes { s in
            out.withUnsafeMutableBytes { d in
                var src = vImage_Buffer(data: s.baseAddress, height: vImagePixelCount(im.h), width: vImagePixelCount(im.w), rowBytes: im.w * 4)
                var dst = vImage_Buffer(data: d.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
                vImageScale_ARGB8888(&src, &dst, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }
        var o = Image8(w: w, h: h, c: 3)                                        // ARGB -> BGR
        for i in 0..<(w * h) { o.px[3 * i] = out[4 * i + 3]; o.px[3 * i + 1] = out[4 * i + 2]; o.px[3 * i + 2] = out[4 * i + 1] }
        return o
    }

    /// Empty <place>/video (created if missing).
    static func clearVideoDir(_ files: PlaceFiles) throws {
        let fm = FileManager.default
        try fm.createDirectory(atPath: files.framesDir, withIntermediateDirectories: true)
        for f in try fm.contentsOfDirectory(atPath: files.framesDir) { try fm.removeItem(atPath: files.frame(f)) }
    }

    /// <place>/valid.png: 255 in rows top..<top + imageH (the image), 0 in the padding bands.
    static func writeValid(_ files: PlaceFiles, W: Int, H: Int, top: Int, imageH: Int) throws {
        var valid = Image8(w: W, h: H, c: 1)
        for y in top..<(top + imageH) { for x in 0..<W { valid.px[y * W + x] = 255 } }
        try valid.write(files.validPNG)
    }

    /// Image (W wide) placed in a black W × H frame from row top.
    static func padToFrame(_ img: Image8, W: Int, H: Int, top: Int) -> Image8 {
        var full = Image8(w: W, h: H, c: 3)
        full.px.replaceSubrange((top * W * 3)..<((top + img.h) * W * 3), with: img.px)
        return full
    }

    /// Initial focal length in pixels for frame width W (from HFOV).
    static func initialFocal(_ W: Int) -> Double { Double(W) / 2 / tan(HFOV * .pi / 180 / 2) }

    /// Initial focal length and principal point in frame pixels from the intrinsics the iPhone recorded for the video (recording.json
    /// next to it; median over the frames), or nil without them. A start far from the real lens (the HFOV guess with the 1× camera) can
    /// make the calibration settle on a wrong focal length / distortion pair, which bends the whole reconstruction.
    /// lw×lh: landscape size of the video image, shown W wide starting at row `top`; turned: the frames are the sensor image rotated by 180°.
    static func recordedIntrinsics(videoPath: String, lw: Int, lh: Int, W: Int, H: Int, top: Int, turned: Bool) -> (f: Double, cx: Double, cy: Double)? {
        let folder = (videoPath as NSString).deletingLastPathComponent
        guard let data = FileManager.default.contents(atPath: "\(folder)/\(RecordingInfo.fileName)"),
              let recording = try? JSONDecoder().decode(RecordingInfo.self, from: data), let frames = recording.frames,
              let rw = recording.width, let rh = recording.height, rw > 0, rh > 0 else { return nil }
        // intrinsics are in recording pixels of the sensor image: the video must be that image (same shape), possibly resized;
        // a stretched recording (stretched16x9) has them for the 16:9 image it was made from
        let recW = Double(max(rw, rh)), recH = stretched16x9(videoPath: videoPath) ? recW * 9 / 16 : Double(min(rw, rh))
        guard abs(recW / recH - Double(lw) / Double(lh)) < 0.01 else { return nil }
        func med(_ value: (RecordingInfo.Frame) -> Double?) -> Double? { let v = frames.compactMap(value).sorted(); return v.isEmpty ? nil : v[v.count / 2] }
        guard let fx = med({ $0.fx }), let fy = med({ $0.fy }), let cx = med({ $0.cx }), let cy = med({ $0.cy }) else { return nil }
        let scale = Double(W) / recW, f = (fx + fy) / 2 * scale
        guard f > 0.3 * Double(W), f < 3 * Double(W) else { return nil }
        // intrinsics of another image format than the video's (seen: a 16:9 principal point with a 4:3 video): not this image
        guard abs(cx / recW - 0.5) < 0.1, abs(cy / recH - 0.5) < 0.1 else { return nil }
        let x = turned ? recW - cx : cx, y = turned ? recH - cy : cy
        return (f, x * scale, Double(top) + y * scale)
    }

    /// A recording of the iPhone app made while the camera delivered 16:9 frames that the video writer stretched to the 4:3 size it
    /// expected (first recording after launch, fixed in the app since): the intrinsics it recorded have their principal point in the
    /// middle of a 16:9 image (cy ≈ 9/32 of the width) instead of a 4:3 one. Such a video is squeezed back to 16:9 (bands above and below).
    static func stretched16x9(videoPath: String) -> Bool {
        let folder = (videoPath as NSString).deletingLastPathComponent
        guard let data = FileManager.default.contents(atPath: "\(folder)/\(RecordingInfo.fileName)"),
              let recording = try? JSONDecoder().decode(RecordingInfo.self, from: data), let frames = recording.frames,
              let rw = recording.width, let rh = recording.height, rw > 0, rh > 0 else { return false }
        let recW = Double(max(rw, rh)), recH = Double(min(rw, rh))
        guard abs(recW / recH - 4.0 / 3) < 0.01 else { return false }
        let cy = frames.compactMap { $0.cy }.sorted(); guard !cy.isEmpty else { return false }
        let mid = cy[cy.count / 2]
        return abs(mid / recH - 0.5) > 0.1 && abs(mid / (recW * 9 / 16) - 0.5) < 0.05
    }

    static func run(src: String, placeDir: String) async throws {
        let fm = FileManager.default, files = PlaceFiles(placeDir)
        var isDir: ObjCBool = false
        if fm.fileExists(atPath: src, isDirectory: &isDir), isDir.boolValue { try runPhotos(dir: src, placeDir: placeDir); return }
        try clearVideoDir(files)
        let asset = AVURLAsset(url: URL(fileURLWithPath: src))
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Fail("no video track in \(src)") }
        let (transform, size, fpsF) = try await track.load(.preferredTransform, .naturalSize, .nominalFrameRate)
        let fps = Double(fpsF), total = max(1, Int(try await asset.load(.duration).seconds * fps))
        // display rotation from the matrix (multiple of 90°), then portrait image rotated left
        let displayRot = Int((atan2(Double(transform.b), Double(transform.a)) * 180 / .pi).rounded())
        let sideways = abs(displayRot) % 180 == 90
        let displayW = sideways ? Int(size.height) : Int(size.width), displayH = sideways ? Int(size.width) : Int(size.height)
        let portrait = displayH > displayW
        let rot = displayRot - (portrait ? 90 : 0)
        let upCam: [Double] = portrait ? [-1, 0, 0] : [0, -1, 0]
        let absPath = (src as NSString).standardizingPath.hasPrefix("/") ? src : fm.currentDirectoryPath + "/" + src
        let stretched = stretched16x9(videoPath: absPath)
        var (lw, lh) = portrait ? (displayH, displayW) : (displayW, displayH)   // landscape size of the image
        if stretched { lh = lw * 9 / 16; print("the video is a 16:9 picture stretched to 4:3 (recorded that way by the phone): squeezed back to 16:9") }
        let W = Frames.width(lw), H = W * 3 / 4, EVERY = Frames.every(fps)          // (shadow the constants: size and step from this video)
        let imageH = Int((Double(lh) * Double(W) / Double(lw) / 2).rounded()) * 2, top = (H - imageH) / 2   // even height, centered
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                        AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]])
        out.alwaysCopiesSampleData = false
        reader.add(out)
        guard reader.startReading() else { throw Fail("decoding failed: \(String(describing: reader.error))") }
        try writeValid(files, W: W, H: H, top: top, imageH: imageH)
        try writeView(files, rows: [top, top + imageH], up: upCam)
        let recs = decodeFrames(out, total: total, every: EVERY, rot: rot, W: W, H: H, imageH: imageH, top: top, files: files)
        let saved = recs.count
        if reader.status == .failed {
            // a recording interrupted on the iPhone ends in a partly written movie fragment: keep the frames read before it
            guard saved >= MIN_FRAMES_IF_CUT else { throw Fail("decoding interrupted: \(String(describing: reader.error))") }
            print("warning: the video ends early (interrupted recording?), using the first \(saved) frames: \(String(describing: reader.error))")
        }
        let absSource = (src as NSString).standardizingPath.hasPrefix("/") ? src : fm.currentDirectoryPath + "/" + src
        let recorded = recordedIntrinsics(videoPath: absSource, lw: lw, lh: lh, W: W, H: H, top: top, turned: abs(rot) % 360 == 180)
        let v = Video(source: absSource, fps: fps, width: W, height: H, valid_rows: [top, top + imageH], up_cam: upCam,
                      f: recorded?.f ?? initialFocal(W), cx: recorded?.cx ?? Double(W) / 2, cy: recorded?.cy ?? Double(H) / 2, frames: recs)
        try JSONEncoder().encode(v).write(to: URL(fileURLWithPath: files.videoJSON))
        print(String(format: "start lens: focal length %.0f px, principal point (%.1f, %.1f) - %@", v.f, v.cx, v.cy,
                     recorded != nil ? "recorded by the iPhone" : "assumed \(Int(HFOV))° field of view, image center"))
        print("DONE: \(saved) frames \(W)×\(H) (image \(W)×\(imageH), bands \(top) px; video \(lw)×\(lh)\(W > lw ? ", upscaled" : "")), \(String(format: "%.2f", fps)) fps -> \(placeDir)")
    }

    /// Decodes every `every`-th video frame and writes the JPEGs (encoded on a concurrent queue, at most 8 frames in flight).
    /// Synchronous on purpose: the reader, the in-flight semaphore and the final wait all block.
    /// Fewest frames worth keeping from a video whose end can't be decoded.
    static let MIN_FRAMES_IF_CUT = 30
    private static func decodeFrames(_ out: AVAssetReaderTrackOutput, total: Int, every EVERY: Int, rot: Int, W: Int, H: Int, imageH: Int, top: Int,
                                     files: PlaceFiles) -> [FrameRec] {
        var recs = [FrameRec?](); let lock = NSLock(); let group = DispatchGroup(); let jpegQueue = DispatchQueue(label: "jpeg", attributes: .concurrent)
        let inFlight = DispatchSemaphore(value: 8)                              // at most 8 frames being encoded
        var videoFrame = 0, saved = 0; var t0: Double? = nil
        while let sample = out.copyNextSampleBuffer() {
            defer { videoFrame += 1; if videoFrame % 60 == 0 { Progress.report(Double(videoFrame) / Double(total)) } }
            guard videoFrame % EVERY == 0, let pixels = CMSampleBufferGetImageBuffer(sample) else { continue }
            CVPixelBufferLockBaseAddress(pixels, .readOnly)
            let bw = CVPixelBufferGetWidth(pixels), bh = CVPixelBufferGetHeight(pixels), rowBytes = CVPixelBufferGetBytesPerRow(pixels)
            let base = CVPixelBufferGetBaseAddress(pixels)!.assumingMemoryBound(to: UInt8.self)
            var raw = Image8(w: bw, h: bh, c: 3)                                 // BGRA -> BGR
            for y in 0..<bh { for x in 0..<bw { for ch in 0..<3 { raw.px[(y * bw + x) * 3 + ch] = base[y * rowBytes + 4 * x + ch] } } }
            CVPixelBufferUnlockBaseAddress(pixels, .readOnly)
            let pts = CMSampleBufferGetPresentationTimeStamp(sample).seconds; if t0 == nil { t0 = pts }
            let time = pts - t0!                                                // time from the frame timestamp (not from the rounded frames-per-second)
            let idx = saved; saved += 1
            lock.withLock { recs.append(nil) }
            inFlight.wait(); group.enter()
            jpegQueue.async {
                defer { inFlight.signal(); group.leave() }
                let img = resize(rotate(raw, cw: rot), W, imageH)
                let full = padToFrame(img, W: W, H: H, top: top)
                let name = String(format: "f_%05d.jpg", idx)
                do { try full.writeJPEG(files.frame(name)) } catch { fatalError("\(error)") }
                let sharp = (img.shrink(W / 640).laplacianVar() * 10).rounded() / 10
                lock.withLock { recs[idx] = FrameRec(file: name, time: time, sharp: sharp) }
            }
        }
        group.wait()
        return recs.map { $0! }
    }

    // MARK: photo directory (e.g. an unpacked Zip-NeRF dataset instead of a video)

    static let PHOTO_EXT: Set<String> = ["jpg", "jpeg", "png", "heic", "heif", "tif", "tiff"]
    /// Directory photos in name order (like Finder: 2 before 10); order = shot order (neighbor matching in step 3).
    static func photos(_ dir: String) -> [String] {
        ((try? FileManager.default.contentsOfDirectory(atPath: dir)) ?? [])
            .filter { !$0.hasPrefix(".") && PHOTO_EXT.contains(($0 as NSString).pathExtension.lowercased()) }
            .sorted { $0.localizedStandardCompare($1) == .orderedAscending }
            .map { "\(dir)/\($0)" }
    }

    /// Photo as BGR, rotated per EXIF, longer side at most maxSide (ImageIO decodes directly at the smaller size).
    static func loadPhoto(_ path: String, maxSide: Int) throws -> Image8 {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let im = CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true,
                                                                    kCGImageSourceCreateThumbnailWithTransform: true,
                                                                    kCGImageSourceThumbnailMaxPixelSize: maxSide] as CFDictionary)
        else { throw Fail("cannot read \(path)") }
        let w = im.width, h = im.height
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ctx = CGContext(data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(im, in: CGRect(x: 0, y: 0, width: w, height: h))
        var o = Image8(w: w, h: h, c: 3)
        for i in 0..<(w * h) { o.px[3 * i] = rgba[4 * i + 2]; o.px[3 * i + 1] = rgba[4 * i + 1]; o.px[3 * i + 2] = rgba[4 * i] }
        return o
    }

    /// Step 1 for a photo directory: each photo = a frame (like a video), the same bands/rotation/width as for a video, based on the first photo;
    /// time of the i-th photo = i / Masks.KEYFRAME_RATE, so step 2 takes all photos (no picking of the sharpest in a window).
    static func runPhotos(dir: String, placeDir: String) throws {
        let files = PlaceFiles(placeDir)
        try clearVideoDir(files)
        let photoPaths = photos(dir)
        guard photoPaths.count >= 10 else { throw Fail("too few photos in \(dir): \(photoPaths.count)") }
        let first = try loadPhoto(photoPaths[0], maxSide: 100_000)            // photo size and orientation from the first one
        let portrait = first.h > first.w
        let (lw, lh) = portrait ? (first.h, first.w) : (first.w, first.h)
        let W = Frames.width(lw), H = W * 3 / 4
        let imageH = min(H, Int((Double(lh) * Double(W) / Double(lw) / 2).rounded()) * 2), top = (H - imageH) / 2
        let upCam: [Double] = portrait ? [-1, 0, 0] : [0, -1, 0]
        try writeValid(files, W: W, H: H, top: top, imageH: imageH)
        try writeView(files, rows: [top, top + imageH], up: upCam)
        var recs = [FrameRec?](repeating: nil, count: photoPaths.count), bad = [String]()
        let lock = NSLock(), rate = Masks.KEYFRAME_RATE
        DispatchQueue.concurrentPerform(iterations: photoPaths.count) { i in
            do {
                var im = try loadPhoto(photoPaths[i], maxSide: 2 * W)
                if (im.h > im.w) != portrait { throw Fail("orientation differs from the first photo") }
                if portrait { im = rotate(im, cw: -90) }
                if abs(Double(im.h) / Double(im.w) - Double(lh) / Double(lw)) > 0.01 { throw Fail("aspect ratio differs from the first photo") }
                let img = resize(im, W, imageH)
                let full = padToFrame(img, W: W, H: H, top: top)
                let name = String(format: "f_%05d.jpg", i)
                try full.writeJPEG(files.frame(name))
                let sharp = (img.shrink(W / 640).laplacianVar() * 10).rounded() / 10
                lock.lock(); recs[i] = FrameRec(file: name, time: Double(i) / rate, sharp: sharp); lock.unlock()
            } catch {
                lock.lock(); bad.append("\((photoPaths[i] as NSString).lastPathComponent): \(error)"); lock.unlock()
            }
            if i % 20 == 0 { Progress.report(Double(i) / Double(photoPaths.count)) }
        }
        if !bad.isEmpty { throw Fail("\(bad.count) photos don't match or cannot be read, e.g. \(bad.sorted()[0])") }
        let v = Video(source: dir, fps: rate, width: W, height: H, valid_rows: [top, top + imageH], up_cam: upCam, f: initialFocal(W),
                      cx: Double(W) / 2, cy: Double(H) / 2, frames: recs.map { $0! })
        try JSONEncoder().encode(v).write(to: URL(fileURLWithPath: files.videoJSON))
        print("DONE: \(photoPaths.count) photos -> frames \(W)×\(H) (image \(W)×\(imageH), bands \(top) px; photos \(lw)×\(lh)\(W > lw ? ", upscaled" : "")) -> \(placeDir)")
    }
}
