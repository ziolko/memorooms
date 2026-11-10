// Training frame data on the fly (2026-11-05), instead of keeping the whole set in memory: the frame order is known in advance, a background thread
// prepares the next frames into a ring of SLOTS sets of Metal buffers (shared memory - the GPU reads directly, no copy):
// RGB photo W×H (ImageIO + downscaling like cv2.INTER_AREA), mask (bits, like np.packbits), weight map for the depth range loss
// (photo smoothness 7×7: 1 / (1 + (σ / RANGE_SMOOTH)²), at least the share of pixels with da3c-interpolated depth in a win window), XYZ anchor
// target 320×240 (prior depth and confidence without depth edges, Float16 as in Python). A set's buffer returns to the ring after the step (release).
import Foundation
import ImageIO
import Metal

final class PhotoStream {
    static let SLOTS = 4
    struct Slot { let gt: MTLBuffer, mask: MTLBuffer, wsm: MTLBuffer, xz: MTLBuffer, xc: MTLBuffer, fz: MTLBuffer; var hasX = false }
    let W: Int, H: Int
    var slots: [Slot]
    let free = DispatchSemaphore(value: PhotoStream.SLOTS), ready = DispatchSemaphore(value: 0)
    var thread: Thread? = nil

    init(S: String, names: [String], schedule: [Int], W: Int, H: Int, rsm: Float, win: Int) {
        self.W = W; self.H = H; let g = GPU.shared
        slots = (0..<PhotoStream.SLOTS).map { _ in Slot(gt: g.zeros(W * H * 3), mask: g.zeros((W * H + 7) / 8), wsm: g.zeros(4 * W * H), xz: g.zeros(320 * 240 * 2), xc: g.zeros(320 * 240 * 2), fz: g.zeros(320 * 240 * 4)) }
        thread = Thread { [unowned self] in
            for (t, k) in schedule.enumerated() {
                self.free.wait()
                self.slots[t % PhotoStream.SLOTS].hasX = PhotoStream.prepare(S, names[k], self.slots[t % PhotoStream.SLOTS], W, H, rsm, win)
                self.ready.signal()
            }
        }
        thread!.start()
    }

    /// The set for step t (waits if not ready yet). After the step finishes: release().
    func take(_ t: Int) -> Slot { ready.wait(); return slots[t % PhotoStream.SLOTS] }
    func release() { free.signal() }

    /// Prepares a frame into a set; returns whether there is an XYZ target.
    static func prepare(_ S: String, _ name: String, _ s: Slot, _ W: Int, _ H: Int, _ rsm: Float, _ win: Int) -> Bool {
        let n = W * H
        // photo
        let gt = s.gt.ptr(UInt8.self)
        if let im = try? Image8.read("\(S)/frames/\(name).jpg") {
            let r = Depth.resizeArea(im, W, H)
            r.px.withUnsafeBufferPointer { p in for i in 0..<n { gt[3 * i] = p[3 * i + 2]; gt[3 * i + 1] = p[3 * i + 1]; gt[3 * i + 2] = p[3 * i] } }   // BGR -> RGB
        } else { memset(gt, 0, 3 * n) }
        // mask 640×480 -> W×H nearest, bits from the most significant
        let mb = s.mask.ptr(UInt8.self); memset(mb, 0, (n + 7) / 8)
        if let m = try? Image8.read("\(S)/masks/\(name).png", channels: 1) {
            for y in 0..<H { let sy = (y * m.h / H) * m.w; for x in 0..<W where m.px[sy + x * m.w / W] > 0 { let p = y * W + x; mb[p >> 3] |= UInt8(0x80 >> (p & 7)) } }
        }
        // range weight map: photo brightness smoothness (7×7 window, mean over in-image pixels) and share of interpolated pixels (win window)
        var gray = [Float](repeating: 0, count: n), g2 = [Float](repeating: 0, count: n)
        for i in 0..<n { let v = (Float(gt[3 * i]) / 255 + Float(gt[3 * i + 1]) / 255 + Float(gt[3 * i + 2]) / 255) / 3; gray[i] = v; g2[i] = v * v }
        let mu = box(gray, W, H, 3), m2 = box(g2, W, H, 3)
        var wsm = [Float](repeating: 0, count: n)
        for i in 0..<n { let sd = max(m2[i] - mu[i] * mu[i], 0).squareRoot(); wsm[i] = 1 / (1 + (sd / rsm) * (sd / rsm)) }
        let fzp = s.fz.ptr(Float.self); memset(fzp, 0, 320 * 240 * 4)
        if let d = FileManager.default.contents(atPath: "\(S)/depth/da3c/\(name).bin"), d.count >= 640 * 480 * 3 {
            d.withUnsafeBytes { b in                                            // da3c depth (including uncertain) for the free-space penalty, 320×240
                for y in 0..<240 { for x in 0..<320 { fzp[y * 320 + x] = Float(b.loadUnaligned(fromByteOffset: 2 * ((y * 2) * 640 + x * 2), as: UInt16.self)) / 1000 } }
            }
            var fi = [Float](repeating: 0, count: n)
            d.withUnsafeBytes { (b: UnsafeRawBufferPointer) in
                let src = b.bindMemory(to: UInt8.self)
                for y in 0..<H { for x in 0..<W { fi[y * W + x] = src[640 * 480 * 2 + (y * 480 / H) * 640 + x * 640 / W] == 1 ? 1 : 0 } }
            }
            let bi = box(fi, W, H, win / 2); for i in 0..<n { wsm[i] = max(wsm[i], bi[i]) }
        }
        wsm.withUnsafeBytes { _ = memcpy(s.wsm.contents(), $0.baseAddress!, $0.count) }
        // XYZ target: prior depth + confidence (16-bit PNG alpha), depth edges (jump within 3×3 > 3 %·z + 2 cm) with a 2 px band excluded, 320×240
        guard let pd = FileManager.default.contents(atPath: "\(S)/depth/prior/\(name).bin") else { return false }
        let z = pd.withUnsafeBytes { b in (0..<(640 * 480)).map { Float(b.loadUnaligned(fromByteOffset: 2 * $0, as: UInt16.self)) / 1000 } }
        var cf = [Float](repeating: 0, count: 640 * 480)
        if let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: "\(S)/depth/prior_conf/\(name).png") as CFURL, nil), let im = CGImageSourceCreateImageAtIndex(src, 0, nil),
           let d = im.dataProvider?.data as Data?, im.bitsPerComponent == 16, im.bitsPerPixel == 64 {
            let le = (im.bitmapInfo.rawValue & CGBitmapInfo.byteOrderMask.rawValue) == CGBitmapInfo.byteOrder16Little.rawValue
            d.withUnsafeBytes { b in for p in 0..<(640 * 480) { let v = b.loadUnaligned(fromByteOffset: 8 * p + 6, as: UInt16.self); cf[p] = Float(le ? v : v.byteSwapped) / 65535 } }
        }
        var e = [Bool](repeating: false, count: 640 * 480)
        for y in 0..<480 { for x in 0..<640 {
            var mx: Float = 0, mn: Float = 1e9
            for dy in -1...1 { for dx in -1...1 { let v = z[min(max(y + dy, 0), 479) * 640 + min(max(x + dx, 0), 639)]; mx = max(mx, v); mn = min(mn, v > 0 ? v : 1e9) } }
            if mx - mn > Trainer.EDGE_REL * max(z[y * 640 + x], 0.1) + Trainer.EDGE_ABS { e[y * 640 + x] = true }   // the same measure as in flatness
        } }
        for _ in 0..<2 {
            var e2 = e
            for y in 0..<480 { for x in 0..<640 where !e[y * 640 + x] {
                outer: for dy in -1...1 { for dx in -1...1 { let yy = y + dy, xx = x + dx; if yy >= 0 && yy < 480 && xx >= 0 && xx < 640 && e[yy * 640 + xx] { e2[y * 640 + x] = true; break outer } } }
            } }
            e = e2
        }
        let xz = s.xz.ptr(Float16.self), xc = s.xc.ptr(Float16.self)
        for y in 0..<240 { for x in 0..<320 {
            let q = (y * 2) * 640 + x * 2, ok = !(e[q] || z[q] <= 0 || cf[q] < 0.05)
            xz[y * 320 + x] = Float16(z[q]); xc[y * 320 + x] = Float16(ok ? cf[q] : 0)
        } }
        return true
    }

    /// Mean over a (2k+1)² window computed only from in-image pixels (like avg_pool2d with count_include_pad = False); running sums in Double.
    static func box(_ a: [Float], _ W: Int, _ H: Int, _ k: Int) -> [Float] {
        var h = [Float](repeating: 0, count: W * H), o = [Float](repeating: 0, count: W * H)
        for y in 0..<H {
            var s = 0.0; let r = y * W
            for x in 0..<min(k, W) { s += Double(a[r + x]) }
            for x in 0..<W {
                if x + k < W { s += Double(a[r + x + k]) }
                if x - k - 1 >= 0 { s -= Double(a[r + x - k - 1]) }
                h[r + x] = Float(s / Double(min(W - 1, x + k) - max(0, x - k) + 1))
            }
        }
        for x in 0..<W {
            var s = 0.0
            for y in 0..<min(k, H) { s += Double(h[y * W + x]) }
            for y in 0..<H {
                if y + k < H { s += Double(h[(y + k) * W + x]) }
                if y - k - 1 >= 0 { s -= Double(h[(y - k - 1) * W + x]) }
                o[y * W + x] = Float(s / Double(min(H - 1, y + k) - max(0, y - k) + 1))
            }
        }
        return o
    }
}
