// recording.json: written by the iPhone app next to video.mov, read by the Mac app (scale from LiDAR / IMU, vertical).
import Foundation

/// Recording description. Every field is optional when reading: older recordings lack some (e.g. intrinsics, frame exposure).
/// Values the iPhone measures as Float (intrinsics, iso, white balance, lidarToCamera) are kept as Double (exact) and written
/// as Float, so the file keeps the Float text the app always wrote and the Mac reads the same Doubles as before.
public struct RecordingInfo: Codable, Sendable {
    public static let fileName = "recording.json"

    public struct Frame: Codable, Sendable {
        public var i: Int?
        public var t: Double?                                       // frame time in the host clock (same as in depth.bin)
        public var fx: Double?, fy: Double?, cx: Double?, cy: Double?   // intrinsics in recording pixels (Float on the iPhone)
        public var exposure: Double?                                // actual frame exposure time [s] (lock check)

        public init(i: Int, t: Double, fx: Float?, fy: Float?, cx: Float?, cy: Float?, exposure: Double? = nil) {
            self.i = i; self.t = t
            self.fx = fx.map(Double.init); self.fy = fy.map(Double.init); self.cx = cx.map(Double.init); self.cy = cy.map(Double.init)
            self.exposure = exposure
        }

        enum CodingKeys: String, CodingKey { case i, t, fx, fy, cx, cy, exposure }
        public func encode(to encoder: Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encodeIfPresent(i, forKey: .i)
            try c.encodeIfPresent(t, forKey: .t)
            try c.encodeIfPresent(fx.map(Float.init), forKey: .fx)
            try c.encodeIfPresent(fy.map(Float.init), forKey: .fy)
            try c.encodeIfPresent(cx.map(Float.init), forKey: .cx)
            try c.encodeIfPresent(cy.map(Float.init), forKey: .cy)
            try c.encodeIfPresent(exposure, forKey: .exposure)
        }
    }

    public var camera: String?                  // "ultrawide" (0.5×) or "wide" (1×, when there is no 0.5×)
    public var width: Int?, height: Int?        // frames in sensor orientation
    public var rotation: Int?                   // display rotation (°, as in the file) from gravity at start
    public var gravity: [Double]?               // gravity in the phone's frame at start (CoreMotion)
    public var exposure: Double?, iso: Double?, whiteBalance: [Double]?   // locked settings
    public var lidar: String?                   // "recorded" or the reason it is missing
    public var lidarToCamera: [Double]?         // 4×3 matrix (column-major) LiDAR -> recording camera, if iOS provides it
    public var lidarToCameraFrom: String?       // source: "lidar" (direct) or "wide" (the 1× camera that iOS aligns LiDAR depth to)
    public var intrinsics: String?              // frame intrinsics: "delivered" or the reason they are missing (diagnostics)
    public var depthFrames: Int?
    public var frames: [Frame]?

    public init(camera: String, width: Int, height: Int, rotation: Int, gravity: [Double], exposure: Double, iso: Float, whiteBalance: [Float],
                lidar: String, lidarToCamera: [Float]?, lidarToCameraFrom: String? = nil, intrinsics: String? = nil, depthFrames: Int, frames: [Frame]) {
        self.camera = camera; self.width = width; self.height = height; self.rotation = rotation; self.gravity = gravity
        self.exposure = exposure; self.iso = Double(iso); self.whiteBalance = whiteBalance.map(Double.init)
        self.lidar = lidar; self.lidarToCamera = lidarToCamera?.map(Double.init); self.lidarToCameraFrom = lidarToCameraFrom
        self.intrinsics = intrinsics; self.depthFrames = depthFrames; self.frames = frames
    }

    enum CodingKeys: String, CodingKey {
        case camera, width, height, rotation, gravity, exposure, iso, whiteBalance, lidar, lidarToCamera, lidarToCameraFrom, intrinsics, depthFrames, frames
    }
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encodeIfPresent(camera, forKey: .camera)
        try c.encodeIfPresent(width, forKey: .width)
        try c.encodeIfPresent(height, forKey: .height)
        try c.encodeIfPresent(rotation, forKey: .rotation)
        try c.encodeIfPresent(gravity, forKey: .gravity)
        try c.encodeIfPresent(exposure, forKey: .exposure)
        try c.encodeIfPresent(iso.map(Float.init), forKey: .iso)
        try c.encodeIfPresent(whiteBalance?.map(Float.init), forKey: .whiteBalance)
        try c.encodeIfPresent(lidar, forKey: .lidar)
        try c.encodeIfPresent(lidarToCamera?.map(Float.init), forKey: .lidarToCamera)
        try c.encodeIfPresent(lidarToCameraFrom, forKey: .lidarToCameraFrom)
        try c.encodeIfPresent(intrinsics, forKey: .intrinsics)
        try c.encodeIfPresent(depthFrames, forKey: .depthFrames)
        try c.encodeIfPresent(frames, forKey: .frames)
    }
}
