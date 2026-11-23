// Lossless WebP through libwebp (Vendor/libwebp): the data textures of SOG files. Every byte of every texel is data, so the encoder
// keeps the RGB under alpha 0 (exact) and the decoder returns straight, non-premultiplied RGBA (ImageIO would premultiply).
import CWebP
import Foundation

enum WebP {
    /// libwebp lossless effort 0-9 (WebPConfigLosslessPreset): size vs time
    static let LEVEL: Int32 = 4
    /// largest image decoded (texels): a hostile file must not make the decoder allocate gigabytes (SOG: one texel per gaussian)
    static let MAX_TEXELS = 1 << 26

    /// Lossless WebP of straight RGBA8 (row-major, 4 bytes per texel).
    static func encodeLossless(rgba: [UInt8], width: Int, height: Int) throws -> Data {
        var config = WebPConfig(), picture = WebPPicture(), writer = WebPMemoryWriter()
        guard WebPConfigInit(&config) != 0, WebPConfigLosslessPreset(&config, LEVEL) != 0, WebPPictureInit(&picture) != 0 else { throw Fail("WebP: init failed") }
        config.exact = 1; config.thread_level = 1
        picture.use_argb = 1; picture.width = Int32(width); picture.height = Int32(height)
        WebPMemoryWriterInit(&writer)
        defer { WebPPictureFree(&picture); WebPMemoryWriterClear(&writer) }
        guard rgba.withUnsafeBufferPointer({ WebPPictureImportRGBA(&picture, $0.baseAddress, Int32(width * 4)) }) != 0 else { throw Fail("WebP: import failed") }
        picture.writer = WebPMemoryWrite
        try withUnsafeMutablePointer(to: &writer) { w in
            picture.custom_ptr = UnsafeMutableRawPointer(w)
            guard WebPEncode(&config, &picture) != 0 else { throw Fail("WebP: encoding failed (error \(picture.error_code.rawValue))") }
        }
        return Data(bytes: writer.mem, count: writer.size)
    }

    /// Straight RGBA8 of a WebP image.
    static func decode(_ data: Data) throws -> (rgba: [UInt8], width: Int, height: Int) {
        var w: Int32 = 0, h: Int32 = 0
        let ok = data.withUnsafeBytes { WebPGetInfo($0.bindMemory(to: UInt8.self).baseAddress, data.count, &w, &h) }
        guard ok != 0, w > 0, h > 0 else { throw Fail("WebP: not a WebP image") }
        guard Int(w) * Int(h) <= MAX_TEXELS else { throw Fail("WebP: image too large (\(w)×\(h))") }
        var rgba = [UInt8](repeating: 0, count: Int(w) * Int(h) * 4)
        let out = rgba.withUnsafeMutableBufferPointer { dst in
            data.withUnsafeBytes { WebPDecodeRGBAInto($0.bindMemory(to: UInt8.self).baseAddress, data.count, dst.baseAddress, dst.count, w * 4) }
        }
        guard out != nil else { throw Fail("WebP: decoding failed") }
        return (rgba, Int(w), Int(h))
    }
}
