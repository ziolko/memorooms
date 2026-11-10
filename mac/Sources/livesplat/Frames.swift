// Step 1 (stage3/steps/s01_frames.py): frames from the video, every EVERY-th. AVFoundation decoding to BGRA in Rec.709 space (HDR video
// mapped to SDR during decoding), rotated like the displayed image, portrait additionally rotated left (image top = left side of the frame),
// width 1920, black padding bands to 4:3 (1920×1440); valid.png = image area (255). Frame sharpness = variance of the
// grayscale Laplacian (640 px, without bands) - for keyframe selection in step 2.
// Instead of a video there can be a photo directory (runPhotos): each photo is a frame, ordered by name.
// Writes <D>/video/f_<n>.jpg, <D>/valid.png, <D>/video.json (frames: file, time, sharpness; up_cam = image “up” direction in the camera frame).
import Accelerate
import AVFoundation
import CoreVideo
import Foundation
import ImageIO

enum Frames {
    static let W = 1920, H = 1440                                               // largest frame size (video at least 1920 wide)
    static let RATE = 15.0                                                      // target frames/s (30 fps: every second one)
    /// Which video frames to take (every n-th): ~RATE frames/s regardless of the video fps (30 -> 2, 60 -> 4, 10 -> 1).
    static func every(_ fps: Double) -> Int { max(1, Int((fps / RATE).rounded())) }
    /// Frame width: a multiple of 640 (session textures 640×480 = integer downscale), at most W; the video may be upscaled
    /// by at most UPSCALE (2026-11-07: a 1918 px video, because AVFoundation multiplies width by the pixel aspect ratio, dropped to 1280 instead of 1920).
    static let UPSCALE = 0.05
    static func width(_ srcW: Int) -> Int { 640 * max(1, min(W / 640, Int((Double(srcW) / 640 * (1 + UPSCALE)).rounded(.down)))) }
    static let HFOV = 95.0                                                      // initial horizontal field of view (iPhone 0.5×); COLMAP determines the focal length

    struct FrameRec: Codable { let file: String; let time: Double; let sharp: Double }
    struct Video: Codable {
        let source: String; let fps: Double; let width: Int; let height: Int; let valid_rows: [Int]; let up_cam: [Double]
        let f: Double; let cx: Double; let cy: Double; let frames: [FrameRec]
    }

    /// Frame crop and “up” right at step start (<D>/view.json): the window preview shows frames upright before video.json exists.
    static func writeView(_ D: String, rows: [Int], up: [Double]) throws {
        try JSONSerialization.data(withJSONObject: ["valid_rows": rows, "up_cam": up]).write(to: URL(fileURLWithPath: "\(D)/view.json"))
    }

    /// Rotate a frame clockwise by a multiple of 90° (BGR).
    static func rotate(_ im: Image8, cw: Int) -> Image8 {
        let r = ((cw % 360) + 360) % 360
        if r == 0 { return im }
        let ow = r == 180 ? im.w : im.h, oh = r == 180 ? im.h : im.w
        var o = Image8(w: ow, h: oh, c: 3)
        for y in 0..<im.h {
            for x in 0..<im.w {
                let (nx, ny): (Int, Int) = r == 90 ? (im.h - 1 - y, x) : r == 180 ? (im.w - 1 - x, im.h - 1 - y) : (y, im.w - 1 - x)
                for ch in 0..<3 { o.px[(ny * ow + nx) * 3 + ch] = im.px[(y * im.w + x) * 3 + ch] }
            }
        }
        return o
    }

    /// High-quality resize (vImage, Lanczos).
    static func resize(_ im: Image8, _ w: Int, _ h: Int) -> Image8 {
        if im.w == w && im.h == h { return im }
        var argb = [UInt8](repeating: 255, count: im.w * im.h * 4)
        for i in 0..<(im.w * im.h) { argb[4 * i + 1] = im.px[3 * i + 2]; argb[4 * i + 2] = im.px[3 * i + 1]; argb[4 * i + 3] = im.px[3 * i] }
        var out = [UInt8](repeating: 0, count: w * h * 4)
        argb.withUnsafeMutableBytes { s in
            out.withUnsafeMutableBytes { d in
                var src = vImage_Buffer(data: s.baseAddress, height: vImagePixelCount(im.h), width: vImagePixelCount(im.w), rowBytes: im.w * 4)
                var dst = vImage_Buffer(data: d.baseAddress, height: vImagePixelCount(h), width: vImagePixelCount(w), rowBytes: w * 4)
                vImageScale_ARGB8888(&src, &dst, nil, vImage_Flags(kvImageHighQualityResampling))
            }
        }
        var o = Image8(w: w, h: h, c: 3)
        for i in 0..<(w * h) { o.px[3 * i] = out[4 * i + 3]; o.px[3 * i + 1] = out[4 * i + 2]; o.px[3 * i + 2] = out[4 * i + 1] }
        return o
    }

    static func run(src: String, D: String) async throws {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        if fm.fileExists(atPath: src, isDirectory: &isDir), isDir.boolValue { try runPhotos(dir: src, D: D); return }
        try fm.createDirectory(atPath: "\(D)/video", withIntermediateDirectories: true)
        for f in try fm.contentsOfDirectory(atPath: "\(D)/video") { try fm.removeItem(atPath: "\(D)/video/\(f)") }
        let asset = AVURLAsset(url: URL(fileURLWithPath: src))
        guard let track = try await asset.loadTracks(withMediaType: .video).first else { throw Fail("no video track in \(src)") }
        let (tf, size, fpsF) = try await track.load(.preferredTransform, .naturalSize, .nominalFrameRate)
        let fps = Double(fpsF), total = max(1, Int(try await asset.load(.duration).seconds * fps))
        // display rotation from the matrix (multiple of 90°), then portrait image rotated left
        let disp = Int((atan2(Double(tf.b), Double(tf.a)) * 180 / .pi).rounded())
        let dw = abs(disp) % 180 == 90 ? Int(size.height) : Int(size.width), dh = abs(disp) % 180 == 90 ? Int(size.width) : Int(size.height)
        let portrait = dh > dw
        let rot = disp - (portrait ? 90 : 0)
        let upCam: [Double] = portrait ? [-1, 0, 0] : [0, -1, 0]
        let (lw, lh) = portrait ? (dh, dw) : (dw, dh)
        let W = Frames.width(lw), H = W * 3 / 4, EVERY = Frames.every(fps)          // (shadow the constants: size and step from this video)
        let hs = Int((Double(lh) * Double(W) / Double(lw) / 2).rounded()) * 2, top = (H - hs) / 2
        let reader = try AVAssetReader(asset: asset)
        let out = AVAssetReaderTrackOutput(track: track, outputSettings: [
            kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
            AVVideoColorPropertiesKey: [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2,
                                        AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2,
                                        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]])
        out.alwaysCopiesSampleData = false
        reader.add(out)
        guard reader.startReading() else { throw Fail("decoding failed: \(String(describing: reader.error))") }
        var valid = Image8(w: W, h: H, c: 1)
        for y in top..<(top + hs) { for x in 0..<W { valid.px[y * W + x] = 255 } }
        try valid.write("\(D)/valid.png")
        try writeView(D, rows: [top, top + hs], up: upCam)
        var recs = [FrameRec?](); let lock = NSLock(); let group = DispatchGroup(); let q = DispatchQueue(label: "jpeg", attributes: .concurrent)
        let sem = DispatchSemaphore(value: 8)
        var n = 0, k = 0; var t0: Double? = nil
        while let sb = out.copyNextSampleBuffer() {
            defer { n += 1; if n % 60 == 0 { Progress.report(Double(n) / Double(total)) } }
            guard n % EVERY == 0, let pb = CMSampleBufferGetImageBuffer(sb) else { continue }
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            let bw = CVPixelBufferGetWidth(pb), bh = CVPixelBufferGetHeight(pb), rb = CVPixelBufferGetBytesPerRow(pb)
            let base = CVPixelBufferGetBaseAddress(pb)!.assumingMemoryBound(to: UInt8.self)
            var raw = Image8(w: bw, h: bh, c: 3)
            for y in 0..<bh { for x in 0..<bw { for ch in 0..<3 { raw.px[(y * bw + x) * 3 + ch] = base[y * rb + 4 * x + ch] } } }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
            let pts = CMSampleBufferGetPresentationTimeStamp(sb).seconds; if t0 == nil { t0 = pts }
            let time = pts - t0!                                                // time from the frame timestamp (not from the rounded frames-per-second)
            let idx = k; k += 1
            lock.lock(); recs.append(nil); lock.unlock()
            sem.wait(); group.enter()
            q.async {
                defer { sem.signal(); group.leave() }
                let img = resize(rotate(raw, cw: rot), W, hs)
                var full = Image8(w: W, h: H, c: 3)
                full.px.replaceSubrange((top * W * 3)..<((top + hs) * W * 3), with: img.px)
                let name = String(format: "f_%05d.jpg", idx)
                do { try full.writeJPEG("\(D)/video/\(name)") } catch { fatalError("\(error)") }
                let sharp = (img.shrink(W / 640).laplacianVar() * 10).rounded() / 10
                lock.lock(); recs[idx] = FrameRec(file: name, time: time, sharp: sharp); lock.unlock()
            }
        }
        group.wait()
        if reader.status == .failed { throw Fail("decoding interrupted: \(String(describing: reader.error))") }
        let fx = Double(W) / 2 / tan(HFOV * .pi / 180 / 2)
        let v = Video(source: (src as NSString).standardizingPath.hasPrefix("/") ? src : fm.currentDirectoryPath + "/" + src, fps: fps, width: W, height: H,
                      valid_rows: [top, top + hs], up_cam: upCam, f: fx, cx: Double(W) / 2, cy: Double(H) / 2, frames: recs.map { $0! })
        try JSONEncoder().encode(v).write(to: URL(fileURLWithPath: "\(D)/video.json"))
        print("DONE: \(k) frames \(W)×\(H) (image \(W)×\(hs), bands \(top) px; video \(lw)×\(lh)\(W > lw ? ", upscaled" : "")), \(String(format: "%.2f", fps)) fps -> \(D)")
    }

    // MARK: photo directory (2026-11-08: e.g. unpacked Zip-NeRF instead of a video)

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
    /// time of the i-th photo = i / Masks.KEY_RATE, so step 2 takes all photos (no picking of the sharpest in a window).
    static func runPhotos(dir: String, D: String) throws {
        let fm = FileManager.default
        try fm.createDirectory(atPath: "\(D)/video", withIntermediateDirectories: true)
        for f in try fm.contentsOfDirectory(atPath: "\(D)/video") { try fm.removeItem(atPath: "\(D)/video/\(f)") }
        let files = photos(dir)
        guard files.count >= 10 else { throw Fail("too few photos in \(dir): \(files.count)") }
        let first = try loadPhoto(files[0], maxSide: 100_000)                 // photo size and orientation from the first one
        let portrait = first.h > first.w
        let (lw, lh) = portrait ? (first.h, first.w) : (first.w, first.h)
        let W = Frames.width(lw), H = W * 3 / 4
        let hs = min(H, Int((Double(lh) * Double(W) / Double(lw) / 2).rounded()) * 2), top = (H - hs) / 2
        let upCam: [Double] = portrait ? [-1, 0, 0] : [0, -1, 0]
        var valid = Image8(w: W, h: H, c: 1)
        for y in top..<(top + hs) { for x in 0..<W { valid.px[y * W + x] = 255 } }
        try valid.write("\(D)/valid.png")
        try writeView(D, rows: [top, top + hs], up: upCam)
        var recs = [FrameRec?](repeating: nil, count: files.count), bad = [String]()
        let lock = NSLock(), rate = Masks.KEY_RATE
        DispatchQueue.concurrentPerform(iterations: files.count) { i in
            do {
                var im = try loadPhoto(files[i], maxSide: 2 * W)
                if (im.h > im.w) != portrait { throw Fail("orientation differs from the first photo") }
                if portrait { im = rotate(im, cw: -90) }
                if abs(Double(im.h) / Double(im.w) - Double(lh) / Double(lw)) > 0.01 { throw Fail("aspect ratio differs from the first photo") }
                let img = resize(im, W, hs)
                var full = Image8(w: W, h: H, c: 3)
                full.px.replaceSubrange((top * W * 3)..<((top + hs) * W * 3), with: img.px)
                let name = String(format: "f_%05d.jpg", i)
                try full.writeJPEG("\(D)/video/\(name)")
                let sharp = (img.shrink(W / 640).laplacianVar() * 10).rounded() / 10
                lock.lock(); recs[i] = FrameRec(file: name, time: Double(i) / rate, sharp: sharp); lock.unlock()
            } catch {
                lock.lock(); bad.append("\((files[i] as NSString).lastPathComponent): \(error)"); lock.unlock()
            }
            if i % 20 == 0 { Progress.report(Double(i) / Double(files.count)) }
        }
        if !bad.isEmpty { throw Fail("\(bad.count) photos don't match or cannot be read, e.g. \(bad.sorted()[0])") }
        let fx = Double(W) / 2 / tan(HFOV * .pi / 180 / 2)
        let v = Video(source: dir, fps: rate, width: W, height: H, valid_rows: [top, top + hs], up_cam: upCam, f: fx,
                      cx: Double(W) / 2, cy: Double(H) / 2, frames: recs.map { $0! })
        try JSONEncoder().encode(v).write(to: URL(fileURLWithPath: "\(D)/video.json"))
        print("DONE: \(files.count) photos -> frames \(W)×\(H) (image \(W)×\(hs), bands \(top) px; photos \(lw)×\(lh)\(W > lw ? ", upscaled" : "")) -> \(D)")
    }
}
