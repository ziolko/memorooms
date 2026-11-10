// 8-bit in-memory images (BGR like OpenCV, row by row) and basic step operations: JPEG and PNG write / read (ImageIO),
// grayscale, downscaling by block averaging (INTER_AREA at an integer scale), variance of the Laplacian (sharpness).
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

struct Image8 {
    var w: Int, h: Int, c: Int                                                  // c = 1 (grayscale) or 3 (BGR)
    var px: [UInt8]

    init(w: Int, h: Int, c: Int, fill: UInt8 = 0) {
        self.w = w; self.h = h; self.c = c; px = [UInt8](repeating: fill, count: w * h * c)
    }

    /// Grayscale like cv2.cvtColor(BGR2GRAY): Y = 0.299 R + 0.587 G + 0.114 B (fixed point, 14 bits).
    func gray() -> Image8 {
        if c == 1 { return self }
        var g = Image8(w: w, h: h, c: 1)
        px.withUnsafeBufferPointer { s in
            g.px.withUnsafeMutableBufferPointer { d in
                for i in 0..<(w * h) {
                    let b = Int(s[3 * i]), gg = Int(s[3 * i + 1]), r = Int(s[3 * i + 2])
                    d[i] = UInt8((b * 1868 + gg * 9617 + r * 4899 + 8192) >> 14)
                }
            }
        }
        return g
    }

    /// Rows y0..<y1.
    func rows(_ y0: Int, _ y1: Int) -> Image8 {
        var o = Image8(w: w, h: y1 - y0, c: c)
        o.px = Array(px[(y0 * w * c)..<(y1 * w * c)])
        return o
    }

    /// Downscale by an integer factor f: mean of each f×f block with rounding (like cv2.INTER_AREA at an integer scale).
    func shrink(_ f: Int) -> Image8 {
        let ow = w / f, oh = h / f, n = f * f
        var o = Image8(w: ow, h: oh, c: c)
        for y in 0..<oh {
            for x in 0..<ow {
                for ch in 0..<c {
                    var s = 0
                    for dy in 0..<f { for dx in 0..<f { s += Int(px[((y * f + dy) * w + x * f + dx) * c + ch]) } }
                    o.px[(y * ow + x) * c + ch] = UInt8((s + n / 2) / n)
                }
            }
        }
        return o
    }

    /// Variance of the grayscale Laplacian (kernel [0 1 0; 1 -4 1; 0 1 0], border reflected without repetition like cv2.BORDER_REFLECT_101).
    func laplacianVar() -> Double {
        let g = gray(); var s = 0.0, s2 = 0.0
        func at(_ x: Int, _ y: Int) -> Double {
            let xx = x < 0 ? -x : (x >= g.w ? 2 * g.w - 2 - x : x), yy = y < 0 ? -y : (y >= g.h ? 2 * g.h - 2 - y : y)
            return Double(g.px[yy * g.w + xx])
        }
        for y in 0..<g.h {
            for x in 0..<g.w {
                let l = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4 * at(x, y)
                s += l; s2 += l * l
            }
        }
        let n = Double(g.w * g.h); let m = s / n
        return s2 / n - m * m
    }

    func cgImage() -> CGImage {
        let space = c == 1 ? CGColorSpaceCreateDeviceGray() : CGColorSpace(name: CGColorSpace.sRGB)!
        var data = px
        if c == 3 {                                                             // BGR -> RGB
            for i in 0..<(w * h) { data.swapAt(3 * i, 3 * i + 2) }
        }
        let prov = CGDataProvider(data: Data(data) as CFData)!
        return CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 8 * c, bytesPerRow: w * c, space: space,
                       bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue), provider: prov, decode: nil,
                       shouldInterpolate: false, intent: .defaultIntent)!
    }

    func write(_ path: String, quality: Double = 0.95) throws {
        let png = path.hasSuffix(".png")
        guard let dst = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL,
                                                        (png ? UTType.png : UTType.jpeg).identifier as CFString, 1, nil) else {
            throw Fail("cannot write \(path)")
        }
        CGImageDestinationAddImage(dst, cgImage(), png ? nil : [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        if !CGImageDestinationFinalize(dst) { throw Fail("writing \(path) failed") }
    }

    /// Reads an image file (JPEG, PNG, ...) via ImageIO as BGR (c = 3) or grayscale (c = 1).
    /// (2026-11-08: JPEG previously via libjpeg-turbo, bit-for-bit like OpenCV / Pillow in stage3; ImageIO differs by ±1-2 levels.)
    static func read(_ path: String, channels: Int = 3) throws -> Image8 {
        guard let src = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let im = CGImageSourceCreateImageAtIndex(src, 0, nil) else { throw Fail("cannot read \(path)") }
        let w = im.width, h = im.height
        if channels == 1 {
            var o = Image8(w: w, h: h, c: 1)
            let ctx = CGContext(data: &o.px, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(),
                                bitmapInfo: CGImageAlphaInfo.none.rawValue)!
            ctx.draw(im, in: CGRect(x: 0, y: 0, width: w, height: h))
            return o
        }
        var rgba = [UInt8](repeating: 0, count: w * h * 4)
        let ctx = CGContext(data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 4 * w, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.draw(im, in: CGRect(x: 0, y: 0, width: w, height: h))
        var o = Image8(w: w, h: h, c: 3)
        for i in 0..<(w * h) { o.px[3 * i] = rgba[4 * i + 2]; o.px[3 * i + 1] = rgba[4 * i + 1]; o.px[3 * i + 2] = rgba[4 * i] }
        return o
    }
}

extension Image8 {
    /// Writes JPEG via ImageIO, quality 0-100.
    func writeJPEG(_ path: String, quality: Int = 95) throws { try write(path, quality: Double(quality) / 100) }
}

struct Fail: Error, CustomStringConvertible {
    let description: String
    init(_ m: String) { description = m }
}
