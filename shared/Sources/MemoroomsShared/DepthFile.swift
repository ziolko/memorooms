// depth.bin: LiDAR depth written by the iPhone app (one frame per depth callback, ~30 fps), read by the Mac app (scale).
// File header: "LIDR", version UInt32 = 1. Then per frame a 60-byte header: t Float64 (host clock, same as recording.json),
// w, h Int32, intrinsics 3×3 Float32 (column-major), intrinsics reference width, height Float32 (all zero without calibration);
// then w × h Float16 depths [m], row-major. All little-endian.
import Foundation
import simd

public enum DepthFile {
    public static let fileName = "depth.bin"
    public static let magic = "LIDR"
    public static let version: UInt32 = 1
    public static let fileHeaderSize = 8, frameHeaderSize = 60, intrinsicsCount = 11

    /// Magic + version: the start of every depth.bin.
    public static var fileHeader: Data { Data(magic.utf8) + withUnsafeBytes(of: version.littleEndian) { Data($0) } }

    /// The file starts with the magic (the version is not checked) and has data after the file header.
    public static func hasMagic(_ data: Data) -> Bool {
        data.count > fileHeaderSize && data.prefix(4).elementsEqual(magic.utf8)
    }

    /// Bytes of one frame: header + depths.
    public static func frameSize(width: Int, height: Int) -> Int { frameHeaderSize + width * height * 2 }

    /// Appends a frame header to `record` (no allocations beyond the record's own growth).
    /// calibration: intrinsics and their reference size; nil writes zeros.
    public static func appendFrameHeader(to record: inout Data, t: Double, width: Int, height: Int,
                                         calibration: (matrix: simd_float3x3, referenceWidth: Float, referenceHeight: Float)?) {
        func put<T: FixedWidthInteger>(_ value: T) {
            withUnsafeBytes(of: value.littleEndian) { record.append($0.baseAddress!.assumingMemoryBound(to: UInt8.self), count: $0.count) }
        }
        put(t.bitPattern); put(Int32(width)); put(Int32(height))
        if let calibration {
            let m = calibration.matrix
            put(m.columns.0.x.bitPattern); put(m.columns.0.y.bitPattern); put(m.columns.0.z.bitPattern)
            put(m.columns.1.x.bitPattern); put(m.columns.1.y.bitPattern); put(m.columns.1.z.bitPattern)
            put(m.columns.2.x.bitPattern); put(m.columns.2.y.bitPattern); put(m.columns.2.z.bitPattern)
            put(calibration.referenceWidth.bitPattern); put(calibration.referenceHeight.bitPattern)
        } else {
            for _ in 0..<intrinsicsCount { put(UInt32(0)) }
        }
    }

    public struct FrameHeader: Sendable, Equatable {
        public let t: Double, width: Int, height: Int
        public let intrinsics: [Float]                              // 3×3 column-major + reference width, height
    }

    /// Frame header at `offset` (the caller checks that frameHeaderSize bytes are there).
    public static func readFrameHeader(_ bytes: UnsafeRawBufferPointer, at offset: Int) -> FrameHeader {
        let t = Double(bitPattern: UInt64(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt64.self)))
        let w = Int32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset + 8, as: Int32.self))
        let h = Int32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset + 12, as: Int32.self))
        let k = (0..<intrinsicsCount).map {
            Float(bitPattern: UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset + 16 + 4 * $0, as: UInt32.self)))
        }
        return FrameHeader(t: t, width: Int(w), height: Int(h), intrinsics: k)
    }
}
