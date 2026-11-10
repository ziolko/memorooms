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
        var out = Image8(w: w, h: h, c: 1)
        px.withUnsafeBufferPointer { src in
            out.px.withUnsafeMutableBufferPointer { dst in
                for i in 0..<(w * h) {
                    let b = Int(src[3 * i]), g = Int(src[3 * i + 1]), r = Int(src[3 * i + 2])
                    dst[i] = UInt8((b * 1868 + g * 9617 + r * 4899 + 8192) >> 14)
                }
            }
        }
        return out
    }

    /// Rows y0..<y1.
    func rows(_ y0: Int, _ y1: Int) -> Image8 {
        var o = Image8(w: w, h: y1 - y0, c: c)
        o.px = Array(px[(y0 * w * c)..<(y1 * w * c)])
        return o
    }

    /// Downscale by an integer factor f: mean of each f×f block with rounding (like cv2.INTER_AREA at an integer scale).
    func shrink(_ f: Int) -> Image8 {
        let ow = w / f, oh = h / f, blockArea = f * f
        var o = Image8(w: ow, h: oh, c: c)
        for y in 0..<oh {
            for x in 0..<ow {
                for ch in 0..<c {
                    var sum = 0
                    for dy in 0..<f { for dx in 0..<f { sum += Int(px[((y * f + dy) * w + x * f + dx) * c + ch]) } }
                    o.px[(y * ow + x) * c + ch] = UInt8((sum + blockArea / 2) / blockArea)
                }
            }
        }
        return o
    }

    /// Variance of the grayscale Laplacian (kernel [0 1 0; 1 -4 1; 0 1 0], border reflected without repetition like cv2.BORDER_REFLECT_101).
    func laplacianVar() -> Double {
        let g = gray(); var sum = 0.0, sumSq = 0.0
        @inline(__always) func reflect101(_ i: Int, _ size: Int) -> Int {                         // -1 -> 1, size -> size - 2
            if i < 0 { return -i }
            if i >= size { return 2 * size - 2 - i }
            return i
        }
        func at(_ x: Int, _ y: Int) -> Double { Double(g.px[reflect101(y, g.h) * g.w + reflect101(x, g.w)]) }
        for y in 0..<g.h {
            for x in 0..<g.w {
                let lap = at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4 * at(x, y)
                sum += lap; sumSq += lap * lap
            }
        }
        let n = Double(g.w * g.h); let mean = sum / n
        return sumSq / n - mean * mean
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
    /// (ImageIO's JPEG decoding can differ from libjpeg-turbo / OpenCV / Pillow by ±1-2 levels.)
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

/// A failure that loses data but does not stop the caller: one line to stderr (the window's log; in a pipeline step: output.log).
func logError(_ message: String) {
    FileHandle.standardError.write(Data("ERROR: \(message)\n".utf8))
}
