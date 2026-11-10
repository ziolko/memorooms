import Foundation
import Testing
@testable import MemoroomsShared

struct RecordingTests {
    /// The iPhone's RecordingInfo before the shared package (writer side).
    struct OldPhoneInfo: Codable {
        struct Frame: Codable {
            let i: Int; let t: Double; let fx: Float?, fy: Float?, cx: Float?, cy: Float?
            var exposure: Double? = nil
        }
        let camera: String
        let width: Int, height: Int
        let rotation: Int
        let gravity: [Double]
        let exposure: Double, iso: Float, whiteBalance: [Float]
        let lidar: String
        let lidarToCamera: [Float]?
        var lidarToCameraFrom: String? = nil
        var intrinsics: String? = nil
        let depthFrames: Int
        let frames: [Frame]
    }

    /// The Mac's Scale.Recording before the shared package (reader side).
    struct OldMacRecording: Codable {
        struct Frame: Codable { var i: Int?; var t: Double?; var fx: Double?, fy: Double?, cx: Double?, cy: Double?; var exposure: Double? }
        var camera: String?
        var width: Int?, height: Int?
        var rotation: Int?
        var gravity: [Double]?
        var exposure: Double?, iso: Double?, whiteBalance: [Double]?
        var lidar: String?
        var lidarToCamera: [Double]?
        var lidarToCameraFrom: String?
        var intrinsics: String?
        var depthFrames: Int?
        var frames: [Frame]?
    }

    /// Exactly what the old iPhone code wrote for `sample` (one run; key order varies between runs).
    static let golden = #"{"iso":640.5,"width":1920,"lidar":"recorded","lidarToCameraFrom":"wide","whiteBalance":[1.5583496,1,1.7590332],"rotation":90,"frames":[{"fy":1418.7552,"t":19627.956801958,"cx":928.2584,"cy":538.3874,"exposure":0.00199203187250996,"i":0,"fx":1418.7552},{"t":19627.990119375,"fy":1418.8296,"fx":1418.8296,"cx":928.2692,"cy":538.43677,"i":1},{"t":19628.023437125,"i":2}],"camera":"ultrawide","lidarToCamera":[0.99,0.01,0,0,-0.01,0.99,0,0,0,0,1,0,0.012,-0.003,0.001,1],"exposure":0.002,"intrinsics":"delivered (2\/3 frames)","height":1080,"gravity":[0.0123,-0.998,0.05],"depthFrames":3}"#
    static let golden2 = #"{"camera":"wide","rotation":0,"frames":[],"lidar":"No LiDAR on this iPhone: depth is not recorded.","width":1920,"gravity":[0,-1,0],"exposure":0.004,"height":1440,"iso":100,"intrinsics":"missing (connection: off)","whiteBalance":[2,1,1.5],"depthFrames":0}"#

    static let sample = RecordingInfo(
        camera: "ultrawide", width: 1920, height: 1080, rotation: 90, gravity: [0.0123, -0.998, 0.05], exposure: 0.002, iso: 640.5,
        whiteBalance: [1.5583496, 1, 1.7590332], lidar: "recorded",
        lidarToCamera: [0.99, 0.01, 0, 0, -0.01, 0.99, 0, 0, 0, 0, 1, 0, 0.012, -0.003, 0.001, 1], lidarToCameraFrom: "wide",
        intrinsics: "delivered (2/3 frames)", depthFrames: 3,
        frames: [.init(i: 0, t: 19627.956801958, fx: 1418.7552, fy: 1418.7552, cx: 928.2584, cy: 538.3874, exposure: 0.00199203187250996),
                 .init(i: 1, t: 19627.990119375, fx: 1418.8296, fy: 1418.8296, cx: 928.2692, cy: 538.43677),
                 .init(i: 2, t: 19628.023437125, fx: nil, fy: nil, cx: nil, cy: nil)])
    static let sample2 = RecordingInfo(
        camera: "wide", width: 1920, height: 1440, rotation: 0, gravity: [0, -1, 0], exposure: 0.004, iso: 100, whiteBalance: [2, 1, 1.5],
        lidar: "No LiDAR on this iPhone: depth is not recorded.", lidarToCamera: nil, intrinsics: "missing (connection: off)", depthFrames: 0, frames: [])

    static let realFiles = ["recording-intrinsics.json", "recording-oldest.json", "recording-lidar.json"]
    static func resource(_ name: String) throws -> Data {
        let url = try #require(Bundle.module.url(forResource: "Resources/\(name)", withExtension: nil))
        return try Data(contentsOf: url)
    }

    @Test func goldenEncoding() throws {
        #expect(CanonicalJSON.of(try JSONEncoder().encode(Self.sample)) == CanonicalJSON.of(Self.golden))
        #expect(CanonicalJSON.of(try JSONEncoder().encode(Self.sample2)) == CanonicalJSON.of(Self.golden2))
    }

    /// Real recordings (frames trimmed to three) re-encode to the same text: what the iPhone writes is unchanged.
    @Test func realRecordingsRoundTrip() throws {
        for name in Self.realFiles {
            let data = try Self.resource(name)
            let info = try JSONDecoder().decode(RecordingInfo.self, from: data)
            #expect(CanonicalJSON.of(try JSONEncoder().encode(info)) == CanonicalJSON.of(data), "\(name)")
        }
    }

    /// The Mac reads the same values as with its old mirror type, also from older and partial files.
    @Test func macReadsLikeBefore() throws {
        let partial = [#"{}"#, #"{"frames":[{"t":1.5}]}"#, #"{"width":1920,"frames":[{"i":0,"t":2,"fx":1000.25}],"lidarToCamera":[1,0,0]}"#]
        let inputs = try Self.realFiles.map(Self.resource) + partial.map { Data($0.utf8) } + [Self.golden, Self.golden2].map { Data($0.utf8) }
        for data in inputs {
            let old = try JSONDecoder().decode(OldMacRecording.self, from: data)
            let new = try JSONDecoder().decode(RecordingInfo.self, from: data)
            #expect(old.camera == new.camera && old.width == new.width && old.height == new.height && old.rotation == new.rotation)
            #expect(old.gravity == new.gravity && old.exposure == new.exposure && old.iso == new.iso && old.whiteBalance == new.whiteBalance)
            #expect(old.lidar == new.lidar && old.lidarToCamera == new.lidarToCamera && old.lidarToCameraFrom == new.lidarToCameraFrom)
            #expect(old.intrinsics == new.intrinsics && old.depthFrames == new.depthFrames && old.frames?.count == new.frames?.count)
            for (a, b) in zip(old.frames ?? [], new.frames ?? []) {
                #expect(a.i == b.i && a.t == b.t && a.fx == b.fx && a.fy == b.fy && a.cx == b.cx && a.cy == b.cy && a.exposure == b.exposure)
            }
        }
        // a real file: spot values
        let info = try JSONDecoder().decode(RecordingInfo.self, from: try Self.resource("recording-intrinsics.json"))
        #expect(info.width == 1920 && info.height == 1440 && info.rotation == 90 && info.camera == "wide")
        #expect(info.frames?.first?.fx == 1418.7552 && info.frames?.first?.t == 19627.956801958)
        #expect(info.lidarToCamera == nil && info.lidarToCameraFrom == nil)
    }

    /// The new type writes what the old iPhone type wrote for the same values.
    @Test func phoneWritesLikeBefore() throws {
        let old = OldPhoneInfo(camera: "ultrawide", width: 4032, height: 3024, rotation: -90, gravity: [0.1, -0.9, 0.3], exposure: 1.0 / 500, iso: 1285.6388,
                               whiteBalance: [2.0195312, 1, 1.9904785], lidar: "recorded", lidarToCamera: [Float.pi, 1e-7, -3.4e38, 0.1],
                               lidarToCameraFrom: "lidar", intrinsics: nil, depthFrames: 12,
                               frames: [.init(i: 0, t: 89221.046051083, fx: 0.1, fy: 1e-30, cx: 3e30, cy: -0, exposure: 0.001996007984031936),
                                        .init(i: 1, t: 1e-9, fx: nil, fy: 2, cx: nil, cy: 3)])
        let new = RecordingInfo(camera: old.camera, width: old.width, height: old.height, rotation: old.rotation, gravity: old.gravity, exposure: old.exposure,
                                iso: old.iso, whiteBalance: old.whiteBalance, lidar: old.lidar, lidarToCamera: old.lidarToCamera,
                                lidarToCameraFrom: old.lidarToCameraFrom, intrinsics: old.intrinsics, depthFrames: old.depthFrames,
                                frames: old.frames.map { .init(i: $0.i, t: $0.t, fx: $0.fx, fy: $0.fy, cx: $0.cx, cy: $0.cy, exposure: $0.exposure) })
        #expect(CanonicalJSON.of(try JSONEncoder().encode(new)) == CanonicalJSON.of(try JSONEncoder().encode(old)))
    }

    @Test func motionColumns() {
        #expect(MotionFile.columns == ["t", "ax", "ay", "az", "gx", "gy", "gz", "rx", "ry", "rz"])
        #expect(MotionFile.columns[MotionFile.acceleration] == "ax" && MotionFile.columns[MotionFile.gravity] == "gx")
        #expect(MotionFile.columns[MotionFile.rotationRate] == "rx" && MotionFile.columns[MotionFile.time] == "t")
        #expect(MotionFile.units == "s (host clock), g, g, rad/s; device axes (CoreMotion)")
    }
}
