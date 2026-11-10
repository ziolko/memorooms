import Foundation
import simd
import Testing
@testable import MemoroomsShared

struct DepthFileTests {
    /// File header + first frame header of a real depth.bin (iPhone, 320×240 depth, 640×480 reference).
    static let real = "4c494452010000007d97522750c8f54040010000f000000038b1de4300000000000000000000000038b1de43000000006142a143308b6f430000803f000020440000f043"
    /// Frame headers written by the old iPhone code: with calibration, and without (zeros).
    static let golden = "97473e3cfd2ad34000010000c00000000058b1440000000000000000000000009a59b1440000000000106844009806440000803f0000f0440000b444"
    static let goldenZero = "000000000000294040010000f0000000" + String(repeating: "0", count: 88)

    @Test func fileHeader() {
        #expect(DepthFile.fileHeader.hex == "4c49445201000000")
        #expect(DepthFile.hasMagic(Data(hex: Self.real)))
        #expect(!DepthFile.hasMagic(DepthFile.fileHeader))                     // nothing after the header
        #expect(!DepthFile.hasMagic(Data("LIDX".utf8) + Data(count: 70)))
    }

    @Test func writerGoldenBytes() {
        var record = Data(capacity: 128)
        let m = simd_float3x3(columns: (SIMD3(1418.75, 0, 0), SIMD3(0, 1418.8, 0), SIMD3(928.25, 538.375, 1)))
        DepthFile.appendFrameHeader(to: &record, t: 19627.956801958, width: 256, height: 192,
                                    calibration: (m, 1920, 1440))
        #expect(record.hex == Self.golden)
        var zero = Data()
        DepthFile.appendFrameHeader(to: &zero, t: 12.5, width: 320, height: 240, calibration: nil)
        #expect(zero.hex == Self.goldenZero)
        #expect(record.count == DepthFile.frameHeaderSize && zero.count == DepthFile.frameHeaderSize)
    }

    @Test func realFileReadsAndRewrites() {
        let data = Data(hex: Self.real)
        let header = data.withUnsafeBytes { DepthFile.readFrameHeader($0, at: DepthFile.fileHeaderSize) }
        #expect(header.width == 320 && header.height == 240)
        #expect(header.intrinsics == [445.38452, 0, 0, 0, 445.38452, 0, 322.51859, 239.54370, 1, 640, 480])
        let k = header.intrinsics
        let m = simd_float3x3(columns: (SIMD3(k[0], k[1], k[2]), SIMD3(k[3], k[4], k[5]), SIMD3(k[6], k[7], k[8])))
        var record = DepthFile.fileHeader
        DepthFile.appendFrameHeader(to: &record, t: header.t, width: header.width, height: header.height, calibration: (m, k[9], k[10]))
        #expect(record == data)
        #expect(DepthFile.frameSize(width: 320, height: 240) == 60 + 320 * 240 * 2)
    }

    @Test func readerRoundTrip() {
        var record = Data()
        DepthFile.appendFrameHeader(to: &record, t: -1.25, width: 7, height: 3, calibration: nil)
        let header = record.withUnsafeBytes { DepthFile.readFrameHeader($0, at: 0) }
        #expect(header == .init(t: -1.25, width: 7, height: 3, intrinsics: Array(repeating: 0, count: 11)))
    }
}
