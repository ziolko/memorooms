// Training frame data on the fly, instead of keeping the whole set in memory: the frame order is known in advance, WORKERS background threads
// (worker w: steps w, w + WORKERS, ...) prepare the next frames into a ring of SLOTS sets of Metal buffers (shared memory - the GPU reads directly, no copy):
// RGB photo W×H (ImageIO + downscaling like cv2.INTER_AREA), mask (bits, like np.packbits), weight map for the depth range loss
// (photo smoothness 7×7: 1 / (1 + (σ / RANGE_SMOOTH)²), at least the share of pixels with da3c-interpolated depth in a win window), XYZ anchor
// target 320×240 (prior depth and confidence without depth edges, Float16). A set's buffer returns to the ring after the step (release).
import Foundation
import ImageIO
import Metal

final class PhotoStream {
    static let WORKERS = 4, SLOTS = 2 * WORKERS                                // SLOTS a multiple of WORKERS: every slot belongs to one worker
    /// Depth inputs (da3c, prior, prior_conf) are DEPTH_W×DEPTH_H; the XYZ target and free-space depth are TARGET_W×TARGET_H (every 2nd pixel).
    private static let DEPTH_W = 640, DEPTH_H = 480, TARGET_W = 320, TARGET_H = 240
    /// photo: RGB, mask: person mask bits, rangeWeights: range loss weights, targetDepth/targetConfidence: XYZ target, freeSpaceDepth: da3c depth.
    struct Slot { let photo: MTLBuffer, mask: MTLBuffer, rangeWeights: MTLBuffer, targetDepth: MTLBuffer, targetConfidence: MTLBuffer, freeSpaceDepth: MTLBuffer; var hasX = false }
    let W: Int, H: Int
    var slots: [Slot]
    let free = (0..<PhotoStream.SLOTS).map { _ in DispatchSemaphore(value: 1) }, ready = (0..<PhotoStream.SLOTS).map { _ in DispatchSemaphore(value: 0) }
    var threads = [Thread]()

    init(files: PlaceFiles, names: [String], schedule: [Int], W: Int, H: Int, rsm: Float, win: Int) {
        self.W = W; self.H = H; let gpu = GPU.shared
        let targetPixels = PhotoStream.TARGET_W * PhotoStream.TARGET_H
        slots = (0..<PhotoStream.SLOTS).map { _ in
            Slot(photo: gpu.zeros(W * H * 3), mask: gpu.zeros((W * H + 7) / 8), rangeWeights: gpu.zeros(4 * W * H),
                 targetDepth: gpu.zeros(targetPixels * 2), targetConfidence: gpu.zeros(targetPixels * 2), freeSpaceDepth: gpu.zeros(targetPixels * 4))
        }
        // producers: worker w fills slot (step % SLOTS) for its steps once the slot is free
        prepTimes = [Double](repeating: 0, count: PhotoStream.WORKERS)
        for w in 0..<PhotoStream.WORKERS {
            let thread = Thread { [unowned self] in
                for step in stride(from: w, to: schedule.count, by: PhotoStream.WORKERS) {
                    let slot = step % PhotoStream.SLOTS
                    self.free[slot].wait()
                    let t0 = Date(); self.slots[slot].hasX = PhotoStream.prepare(files, names[schedule[step]], self.slots[slot], W, H, rsm, win)
                    self.prepTimes[w] += Date().timeIntervalSince(t0)
                    self.ready[slot].signal()
                }
            }
            threads.append(thread); thread.start()
        }
    }

    /// The set for step t (waits if not ready yet). After the step finishes: release().
    func take(_ t: Int) -> Slot { let t0 = Date(); ready[t % PhotoStream.SLOTS].wait(); waited += Date().timeIntervalSince(t0); return slots[t % PhotoStream.SLOTS] }
    func release(_ t: Int) { free[t % PhotoStream.SLOTS].signal() }
    var waited = 0.0, prepTimes = [Double]()                                   // training time spent waiting for frames; per-worker time preparing them

    /// Prepares a frame into a set; returns whether there is an XYZ target.
    static func prepare(_ files: PlaceFiles, _ name: String, _ slot: Slot, _ W: Int, _ H: Int, _ rangeSmooth: Float, _ win: Int) -> Bool {
        let n = W * H
        let rgb = slot.photo.ptr(UInt8.self)
        let calibrated = files.frameCal(name)                                   // frames re-rendered to one look (Photometric), when present
        loadPhoto(FileManager.default.fileExists(atPath: calibrated) ? calibrated : files.sessionFrame(name), into: rgb, W, H)
        loadMask(files.sessionMask(name), into: slot.mask.ptr(UInt8.self), W, H)
        var weights = smoothnessWeights(rgb, W, H, rangeSmooth)
        let freeDepth = slot.freeSpaceDepth.ptr(Float.self); memset(freeDepth, 0, TARGET_W * TARGET_H * 4)
        // da3c file: DEPTH_W×DEPTH_H UInt16 depth in mm, then DEPTH_W×DEPTH_H bytes (1 = interpolated pixel)
        let depthPixels = DEPTH_W * DEPTH_H
        if let da3c = FileManager.default.contents(atPath: files.depthDA3CFile(name)), da3c.count >= depthPixels * 3 {
            da3c.withUnsafeBytes { bytes in                                     // da3c depth (including uncertain) for the free-space penalty, 320×240
                for y in 0..<TARGET_H { for x in 0..<TARGET_W {
                    let src = (y * 2) * DEPTH_W + x * 2
                    freeDepth[y * TARGET_W + x] = Float(bytes.loadUnaligned(fromByteOffset: 2 * src, as: UInt16.self)) / 1000
                } }
            }
            var interpolated = [Float](repeating: 0, count: n)                  // 1 where da3c depth was interpolated, resized to W×H (nearest)
            da3c.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                let bytes = raw.bindMemory(to: UInt8.self)
                for y in 0..<H { for x in 0..<W {
                    interpolated[y * W + x] = bytes[depthPixels * 2 + (y * DEPTH_H / H) * DEPTH_W + x * DEPTH_W / W] == 1 ? 1 : 0
                } }
            }
            let interpolatedShare = box(interpolated, W, H, win / 2)
            for i in 0..<n { weights[i] = max(weights[i], interpolatedShare[i]) }
        }
        weights.withUnsafeBytes { _ = memcpy(slot.rangeWeights.contents(), $0.baseAddress!, $0.count) }
        // XYZ target: prior depth + confidence (16-bit PNG alpha), depth edges excluded, 320×240
        guard let prior = FileManager.default.contents(atPath: files.depthPriorFile(name)) else { return false }
        let z = prior.withUnsafeBytes { b in (0..<depthPixels).map { Float(b.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) / 1000 } }
        let confidence = loadConfidence(files.depthPriorConfFile(name))
        let edge = depthEdges(z)
        let targetZ = slot.targetDepth.ptr(Float16.self), targetConf = slot.targetConfidence.ptr(Float16.self)
        for y in 0..<TARGET_H { for x in 0..<TARGET_W {
            let q = (y * 2) * DEPTH_W + x * 2, ok = !(edge[q] || z[q] <= 0 || confidence[q] < 0.05)
            targetZ[y * TARGET_W + x] = Float16(z[q]); targetConf[y * TARGET_W + x] = Float16(ok ? confidence[q] : 0)
        } }
        return true
    }

    /// Photo resized to W×H (like cv2.INTER_AREA), BGR -> RGB; black if the file can't be read.
    private static func loadPhoto(_ path: String, into rgb: UnsafeMutablePointer<UInt8>, _ W: Int, _ H: Int) {
        let n = W * H
        guard let image = try? Image8.read(path) else { memset(rgb, 0, 3 * n); return }
        let resized = Depth.resizeArea(image, W, H)
        resized.px.withUnsafeBufferPointer { bgr in
            for i in 0..<n { rgb[3 * i] = bgr[3 * i + 2]; rgb[3 * i + 1] = bgr[3 * i + 1]; rgb[3 * i + 2] = bgr[3 * i] }
        }
    }

    /// Mask (640×480) -> W×H nearest, packed 8 pixels per byte, most significant bit first (like np.packbits); all zero without a mask file.
    private static func loadMask(_ path: String, into bits: UnsafeMutablePointer<UInt8>, _ W: Int, _ H: Int) {
        memset(bits, 0, (W * H + 7) / 8)
        guard let mask = try? Image8.read(path, channels: 1) else { return }
        for y in 0..<H {
            let row = (y * mask.h / H) * mask.w
            for x in 0..<W where mask.px[row + x * mask.w / W] > 0 {
                let p = y * W + x
                bits[p >> 3] |= UInt8(0x80 >> (p & 7))
            }
        }
    }

    /// Range loss weight from photo smoothness: 1 / (1 + (σ / rangeSmooth)²), σ = brightness standard deviation in a 7×7 window.
    private static func smoothnessWeights(_ rgb: UnsafeMutablePointer<UInt8>, _ W: Int, _ H: Int, _ rangeSmooth: Float) -> [Float] {
        let n = W * H
        var gray = [Float](repeating: 0, count: n), graySquared = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let v = (Float(rgb[3 * i]) / 255 + Float(rgb[3 * i + 1]) / 255 + Float(rgb[3 * i + 2]) / 255) / 3
            gray[i] = v; graySquared[i] = v * v
        }
        let mean = box(gray, W, H, 3), meanOfSquares = box(graySquared, W, H, 3)
        var weights = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let sd = max(meanOfSquares[i] - mean[i] * mean[i], 0).squareRoot()
            weights[i] = 1 / (1 + (sd / rangeSmooth) * (sd / rangeSmooth))
        }
        return weights
    }

    /// Prior depth confidence 0...1 from the alpha channel of a 16-bit RGBA PNG (640×480); all zero if missing or in another format.
    private static func loadConfidence(_ path: String) -> [Float] {
        var confidence = [Float](repeating: 0, count: DEPTH_W * DEPTH_H)
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
              let data = image.dataProvider?.data as Data?, image.bitsPerComponent == 16, image.bitsPerPixel == 64 else { return confidence }
        let littleEndian = (image.bitmapInfo.rawValue & CGBitmapInfo.byteOrderMask.rawValue) == CGBitmapInfo.byteOrder16Little.rawValue
        data.withUnsafeBytes { b in
            for p in 0..<(DEPTH_W * DEPTH_H) {
                let alpha = b.loadUnaligned(fromByteOffset: 8 * p + 6, as: UInt16.self)
                confidence[p] = Float(littleEndian ? alpha : alpha.byteSwapped) / 65535
            }
        }
        return confidence
    }

    /// Depth edges of a 640×480 depth map: jump within 3×3 > EDGE_REL·z + EDGE_ABS (the same measure as in flatness), widened by 2 px.
    private static func depthEdges(_ z: [Float]) -> [Bool] {
        let w = DEPTH_W, h = DEPTH_H
        var edge = [Bool](repeating: false, count: w * h)
        for y in 0..<h { for x in 0..<w {
            var maxZ: Float = 0, minZ: Float = 1e9                             // minZ: valid (> 0) depths only
            for dy in -1...1 { for dx in -1...1 {
                let v = z[min(max(y + dy, 0), h - 1) * w + min(max(x + dx, 0), w - 1)]
                maxZ = max(maxZ, v); minZ = min(minZ, v > 0 ? v : 1e9)
            } }
            if maxZ - minZ > Trainer.EDGE_REL * max(z[y * w + x], 0.1) + Trainer.EDGE_ABS { edge[y * w + x] = true }
        } }
        for _ in 0..<2 {                                                        // dilate by 1 px, twice
            var widened = edge
            for y in 0..<h { for x in 0..<w where !edge[y * w + x] {
                neighbors: for dy in -1...1 { for dx in -1...1 {
                    let ny = y + dy, nx = x + dx
                    if ny >= 0 && ny < h && nx >= 0 && nx < w && edge[ny * w + nx] { widened[y * w + x] = true; break neighbors }
                } }
            } }
            edge = widened
        }
        return edge
    }

    /// Mean over a (2k+1)² window computed only from in-image pixels (like avg_pool2d with count_include_pad = False); running sums in Double.
    static func box(_ values: [Float], _ W: Int, _ H: Int, _ k: Int) -> [Float] {
        // separable: horizontal pass into `rowMeans`, then vertical pass into `out`
        var rowMeans = [Float](repeating: 0, count: W * H), out = [Float](repeating: 0, count: W * H)
        for y in 0..<H {
            var sum = 0.0; let row = y * W
            for x in 0..<min(k, W) { sum += Double(values[row + x]) }
            for x in 0..<W {                                                    // sum covers x-k...x+k (clipped to the image)
                if x + k < W { sum += Double(values[row + x + k]) }
                if x - k - 1 >= 0 { sum -= Double(values[row + x - k - 1]) }
                rowMeans[row + x] = Float(sum / Double(min(W - 1, x + k) - max(0, x - k) + 1))
            }
        }
        for x in 0..<W {
            var sum = 0.0
            for y in 0..<min(k, H) { sum += Double(rowMeans[y * W + x]) }
            for y in 0..<H {
                if y + k < H { sum += Double(rowMeans[(y + k) * W + x]) }
                if y - k - 1 >= 0 { sum -= Double(rowMeans[(y - k - 1) * W + x]) }
                out[y * W + x] = Float(sum / Double(min(H - 1, y + k) - max(0, y - k) + 1))
            }
        }
        return out
    }
}
