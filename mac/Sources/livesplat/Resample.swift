// Resizing like Pillow (Image.resize): separable convolution filter, filter support × scale when downscaling, weights normalized
// and rounded to fixed point (22 bits), horizontal first, then vertical, 8-bit result after each pass.
// Used for the network input (step 2), to match the model's reference preprocessing (PIL: resize 640×480 bicubic, HF processor: 384×384 bilinear).
import Foundation

enum Resample {
    enum Filter { case bilinear, bicubic }
    static let PREC = 22

    /// For each output pixel: the first input pixel it reads (starts) and fixed-point weights of the following input pixels (ks).
    static func weights(_ inSize: Int, _ outSize: Int, _ f: Filter) -> (starts: [Int], ks: [[Int32]]) {
        let scale = Double(inSize) / Double(outSize), filterScale = max(scale, 1.0)
        let support = (f == .bilinear ? 1.0 : 2.0) * filterScale
        func filterWeight(_ x0: Double) -> Double {
            let x = abs(x0)
            switch f {
            case .bilinear: return x < 1 ? 1 - x : 0
            case .bicubic:                                                      // a = -0.5
                let a = -0.5
                if x < 1 { return ((a + 2) * x - (a + 3)) * x * x + 1 }
                if x < 2 { return (((x - 5) * x + 8) * x - 4) * a }
                return 0
            }
        }
        @inline(__always) func roundHalfAwayFromZero(_ t: Double) -> Double { t < 0 ? (t - 0.5).rounded(.towardZero) : (t + 0.5).rounded(.towardZero) }
        var starts = [Int](), ks = [[Int32]]()
        for outX in 0..<outSize {
            let center = (Double(outX) + 0.5) * scale
            let xmin = max(Int(center - support + 0.5), 0), count = min(Int(center + support + 0.5), inSize) - xmin
            var k = [Double](repeating: 0, count: count); var weightSum = 0.0
            for j in 0..<count { let w = filterWeight((Double(j + xmin) - center + 0.5) / filterScale); k[j] = w; weightSum += w }
            let fixedPoint = k.map { v -> Int32 in
                let normalized = weightSum != 0 ? v / weightSum : 0
                return Int32(roundHalfAwayFromZero(normalized * Double(1 << PREC)))
            }
            starts.append(xmin); ks.append(fixedPoint)
        }
        return (starts, ks)
    }

    /// Fixed-point sum -> 8-bit value clamped to 0...255.
    @inline(__always) static func clip8(_ s: Int64) -> UInt8 {
        let v = s >> Int64(PREC)
        if v < 0 { return 0 }
        if v > 255 { return 255 }
        return UInt8(v)
    }

    static func resize(_ im: Image8, _ ow: Int, _ oh: Int, _ f: Filter) -> Image8 {
        var cur = im
        if ow != im.w {
            let (st, ks) = weights(im.w, ow, f); var o = Image8(w: ow, h: im.h, c: im.c)
            for y in 0..<im.h {
                for x in 0..<ow {
                    for ch in 0..<im.c {
                        var sum = Int64(1 << (PREC - 1))                       // + 0.5 for rounding
                        for (j, k) in ks[x].enumerated() { sum += Int64(cur.px[(y * im.w + st[x] + j) * im.c + ch]) * Int64(k) }
                        o.px[(y * ow + x) * im.c + ch] = clip8(sum)
                    }
                }
            }
            cur = o
        }
        if oh != im.h {
            let (st, ks) = weights(im.h, oh, f); var o = Image8(w: cur.w, h: oh, c: cur.c)
            for y in 0..<oh {
                for x in 0..<cur.w {
                    for ch in 0..<cur.c {
                        var sum = Int64(1 << (PREC - 1))
                        for (j, k) in ks[y].enumerated() { sum += Int64(cur.px[((st[y] + j) * cur.w + x) * cur.c + ch]) * Int64(k) }
                        o.px[(y * cur.w + x) * cur.c + ch] = clip8(sum)
                    }
                }
            }
            cur = o
        }
        return cur
    }
}
