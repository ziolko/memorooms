import AVFoundation
import CoreMotion
import ImageIO
import UIKit

/// Recording description (recording.json, sent together with the video).
struct RecordingInfo: Codable {
    struct Frame: Codable {
        let i: Int; let t: Double; let fx: Float?, fy: Float?, cx: Float?, cy: Float?
        var exposure: Double? = nil         // actual frame exposure time [s] (lock check)
    }
    let camera: String                      // "ultrawide" (0.5×) or "wide" (1×, when there is no 0.5×)
    let width: Int, height: Int             // frames in sensor orientation
    let rotation: Int                       // display rotation (°, as in the file) from gravity at start
    let gravity: [Double]                   // gravity in the phone's frame at start (CoreMotion)
    let exposure: Double, iso: Float, whiteBalance: [Float]   // locked settings
    let lidar: String                       // "recorded" or the reason it is missing
    let lidarToCamera: [Float]?             // 4×3 matrix (column-major) LiDAR -> recording camera, if iOS provides it
    var lidarToCameraFrom: String? = nil    // source: "lidar" (direct) or "wide" (the 1× camera that iOS aligns LiDAR depth to)
    var intrinsics: String? = nil           // frame intrinsics: "delivered" or the reason they are missing (diagnostics)
    let depthFrames: Int
    let frames: [Frame]                     // t: frame time in the host clock (same as in depth.bin)
}

/// The app's only mode: a video of the room with the 0.5× camera (if missing, 1× with a warning) with locked exposure, white balance
/// and focus, plus LiDAR depth (when the phone has it and allows combining it with 0.5×), then sent to Memorooms on the Mac (Peer.swift):
/// recording.json, depth.bin, video.mov, done. No ARKit (ARKit only uses the 1× camera); vertical from CoreMotion gravity -> rotation in the file.
/// Phone without 0.5×: 1× camera (same AVFoundation path). ARKit removed 2026-11-08 (scale: LiDAR or IMU in Memorooms).
/// motion.json: always, 100 Hz IMU in the host clock (same as the frames): t, user acceleration [g], gravity [g], rotation rate [rad/s]
/// in the phone's frame (CoreMotion: x to the right, y up the screen, z toward the viewer).
/// depth.bin: "LIDR", version UInt32 = 1, then frames: t Float64, w, h Int32, intrinsics 3×3 Float32 (column-major), intrinsics
/// reference dimensions 2×Float32, depth w×h Float16 [m] row-major.
/// Former modes (photos, cube, two cameras, top-up capture, Python server, ARKit) are in ios/legacy-2026-11-08.tar.gz.
final class RoomRecorder: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureDepthDataOutputDelegate,
                          @unchecked Sendable {
    enum Phase: Equatable { case idle, preparing, recording, waitingForMac, sending, sent, failed }

    static let exposure = CMTime(value: 1, timescale: 500)        // short: the phone is constantly moving
    static let darkExposure = CMTime(value: 1, timescale: 250)    // when ISO is insufficient at 1/500
    static let maxBlur = 1.5                                      // predicted frame blur [px]; above this, “slower”
    static let minSeconds = 10.0
    static let maxWidth: Int32 = 1920
    static let bitRate = 25_000_000

    // hardware (constant for the phone)
    static let ultraWide = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back)
    static let lidarDevice = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
    /// Whether the phone can record 0.5× and LiDAR at once (multi-camera session device set).
    static var lidarWithUltraWide: Bool {
        guard AVCaptureMultiCamSession.isMultiCamSupported, ultraWide != nil, lidarDevice != nil else { return false }
        let ds = AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInUltraWideCamera, .builtInLiDARDepthCamera], mediaType: .video, position: .back)
        return ds.supportedMultiCamDeviceSets.contains { s in
            s.contains { $0.deviceType == .builtInUltraWideCamera } && s.contains { $0.deviceType == .builtInLiDARDepthCamera }
        }
    }
    /// Warning (no 0.5×) and LiDAR note for the start screen.
    static var cameraWarning: String? {
        ultraWide == nil ? "This iPhone has no 0.5× (ultra wide) camera, so the 1× camera is used. It sees less of the room at once: keep a bit further from the walls and film more slowly." : nil
    }
    static var lidarNote: String {
        lidarDevice == nil ? "No LiDAR on this iPhone: depth is not recorded."
            : lidarWithUltraWide ? "LiDAR depth is recorded too."
            : "This iPhone cannot record LiDAR together with the 0.5× camera, so depth is not recorded."
    }

    @Published var phase = Phase.idle
    @Published var hint = ""
    @Published var clock = "0:00"
    @Published var progress = 0.0
    @Published var message = ""
    @Published var macName = ""
    @Published var badge = ""                                     // “0.5× · LiDAR” etc. on the recording screen
    @Published var startError: String? = nil                      // camera failed to start (message on the start screen)

    weak var finder: MacFinder?
    var preferredMac = ""
    let preview = AVCaptureVideoPreviewLayer()
    private var motionSamples: [[Double]] = []

    private var session: AVCaptureSession?
    private var camera: AVCaptureDevice?
    private var lidar: AVCaptureDevice?
    private let videoOut = AVCaptureVideoDataOutput(), depthOut = AVCaptureDepthDataOutput()
    private let videoQ = DispatchQueue(label: "video", qos: .userInitiated), depthQ = DispatchQueue(label: "depth", qos: .userInitiated)
    private let sessionQ = DispatchQueue(label: "session")
    private let motion = CMMotionManager()
    private let lock = NSLock()
    // under the lock (video and depth queues)
    private var recording = false
    private var writer: AVAssetWriter?, input: AVAssetWriterInput?
    private var frames: [RecordingInfo.Frame] = []
    private var t0: Double?
    private var depthFile: FileHandle?, depthCount = 0
    private var rotationDeg = 0, gravity: [Double] = [0, -1, 0]
    private var peakRate = 0.0                                    // largest |rotation rate| since the last check (jerks)
    private let haptic = UINotificationFeedbackGenerator()       // vibration on blur (the text is easy to miss)
    private var lastBuzz = 0.0
    private var lastUI = 0.0
    // result
    private var dir: URL?
    private var info: RecordingInfo?
    private var settings: (exposure: Double, iso: Float, wb: [Float]) = (0, 0, [])
    private var sessionId = ""
    private var width = 0, height = 0
    private var intrinsicsNote = ""

    // MARK: flow

    func start() {
        let f = DateFormatter(); f.dateFormat = "yyyyMMdd-HHmm"
        sessionId = "ios-" + f.string(from: Date())
        let d = FileManager.default.temporaryDirectory.appendingPathComponent(sessionId + "-" + UUID().uuidString.prefix(6))
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true); dir = d
        info = nil; clock = "0:00"; progress = 0; message = ""
        locked = nil; offFrames = 0; relocks = 0; lastRelock = 0; lockTries = 0
        lock.withLock { frames = []; t0 = nil; depthCount = 0; writer = nil; input = nil; recording = false; motionSamples = []; }
        do { try configure() } catch { startError = "Could not start the camera: \(error.localizedDescription)"; return }
        phase = .preparing
        hint = "Point at the room, about 2 m away, and hold still…"
        motion.deviceMotionUpdateInterval = 1 / 100
        motion.startDeviceMotionUpdates(to: OperationQueue()) { [weak self] m, _ in
            guard let self, let m else { return }
            let r = m.rotationRate, g = m.gravity, a = m.userAcceleration
            self.lock.withLock {
                self.peakRate = max(self.peakRate, (r.x * r.x + r.y * r.y + r.z * r.z).squareRoot())
                if self.recording { self.motionSamples.append([m.timestamp, a.x, a.y, a.z, g.x, g.y, g.z, r.x, r.y, r.z]) } else { self.gravity = [g.x, g.y, g.z] }
            }
        }
        sessionQ.async { [weak self] in self?.session?.startRunning() }
        focusWait = Date()
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in self?.lockCamera() }
    }

    func cancel() {
        stopCapture()
        lock.withLock { recording = false; writer?.cancelWriting(); writer = nil; try? depthFile?.close(); depthFile = nil }
        if let dir { try? FileManager.default.removeItem(at: dir) }
        phase = .idle; hint = ""
    }

    var canStop: Bool { lock.withLock { (frames.last?.t ?? 0) - (t0 ?? frames.last?.t ?? 0) } >= Self.minSeconds }

    func stop() {
        guard phase == .recording else { return }
        phase = .sending; message = ""; progress = 0
        let (w, i, fr, dc, rot, g, ms) = lock.withLock { () -> (AVAssetWriter?, AVAssetWriterInput?, [RecordingInfo.Frame], Int, Int, [Double], [[Double]]) in
            recording = false; try? depthFile?.close(); depthFile = nil
            return (writer, input, frames, depthCount, rotationDeg, gravity, motionSamples)
        }
        if let dir, let d = try? JSONSerialization.data(withJSONObject: ["columns": ["t", "ax", "ay", "az", "gx", "gy", "gz", "rx", "ry", "rz"],
                                                                   "units": "s (host clock), g, g, rad/s; device axes (CoreMotion)", "samples": ms]) {
            try? d.write(to: dir.appendingPathComponent("motion.json"))
        }
        stopCapture()
        Task {
            if let w, let i {
                await withCheckedContinuation { (c: CheckedContinuation<Void, Never>) in
                    videoQ.async { [self] in
                        i.markAsFinished(); w.finishWriting { c.resume() }
                    }
                }
            }
            let lid = self.lidar != nil
            // LiDAR -> recording camera: direct (iOS usually returns nil for the LiDAR device) or via the 1× camera, to which iOS
            // aligns the depth maps (depth field of view = 1×)
            var ext: [Float]? = nil, extFrom: String? = nil
            if lid, let l = self.lidar, let c = self.camera {
                let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
                for (name, from) in [("lidar", l), ("wide", wide)] {
                    guard let from, from.uniqueID != c.uniqueID, let d = AVCaptureDevice.extrinsicMatrix(from: from, to: c) else { continue }
                    ext = d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }; extFrom = name; break
                }
                if ext == nil { extFrom = "unavailable" }
            }
            let withK = fr.filter { $0.fx != nil }.count
            let kNote = withK > 0 ? "delivered (\(withK)/\(fr.count) frames)" : "missing (connection: \(self.intrinsicsNote))"
            self.info = RecordingInfo(camera: Self.ultraWide != nil ? "ultrawide" : "wide", width: self.width, height: self.height, rotation: rot,
                                      gravity: g, exposure: self.settings.exposure, iso: self.settings.iso, whiteBalance: self.settings.wb,
                                      lidar: lid ? "recorded" : Self.lidarNote, lidarToCamera: ext, lidarToCameraFrom: extFrom,
                                      intrinsics: kNote, depthFrames: dc, frames: fr)
            await self.send()
        }
    }

    /// Sending (also a retry after an error): waits for a Mac with Memorooms, then description, depth, video, done. Files are deleted on success.
    func send() async {
        guard let dir, let info else { return }
        await MainActor.run { self.finder?.start() }                         // “Not now” on the welcome screen: search (and the network prompt) only now
        var mac: MacFinder.Mac? = nil
        while mac == nil {
            mac = await MainActor.run { () -> MacFinder.Mac? in
                let l = self.finder?.macs ?? []
                return self.preferredMac.isEmpty ? l.first : l.first { $0.name == self.preferredMac }   // chosen one: only that one
            }
            if mac == nil {
                await MainActor.run { if self.phase != .waitingForMac { self.phase = .waitingForMac } }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                if await MainActor.run(body: { self.phase }) != .waitingForMac { return }   // abandoned
            }
        }
        guard let mac else { return }
        await MainActor.run { self.phase = .sending; self.macName = mac.name; self.progress = 0 }
        let up = PeerUploader(endpoint: mac.endpoint, session: sessionId)
        let video = dir.appendingPathComponent("video.mov"), depth = dir.appendingPathComponent("depth.bin")
        let hasDepth = FileManager.default.fileExists(atPath: depth.path), motionFile = dir.appendingPathComponent("motion.json")
        let vs = Double((try? FileManager.default.attributesOfItem(atPath: video.path)[.size] as? Int) ?? 1)
        let ds = hasDepth ? Double((try? FileManager.default.attributesOfItem(atPath: depth.path)[.size] as? Int) ?? 0) : 0
        do {
            try await up.post(path: "recording.json", body: try JSONEncoder().encode(info))
            if let m = try? Data(contentsOf: motionFile) { try await up.post(path: "motion.json", body: m) }
            if hasDepth {
                try await up.postFile(path: "depth.bin", file: depth) { p in DispatchQueue.main.async { self.progress = p * ds / (vs + ds) } }
            }
            try await up.postFile(path: "video.mov", file: video) { p in DispatchQueue.main.async { self.progress = (ds + p * vs) / (vs + ds) } }
            let st = try await up.post(path: "done", body: Data())
            await up.close()
            try? FileManager.default.removeItem(at: dir)
            await MainActor.run { self.dir = nil; self.message = st.stage; self.phase = .sent }
        } catch {
            await up.close()
            await MainActor.run { self.message = error.localizedDescription; self.phase = .failed }
        }
    }

    func discard() {
        if let dir { try? FileManager.default.removeItem(at: dir) }
        dir = nil; info = nil; phase = .idle
    }

    // MARK: cameras

    private func stopCapture() {
        motion.stopDeviceMotionUpdates()
        let s = session
        sessionQ.async { s?.stopRunning() }
    }

    /// Session: 0.5× camera (or 1×) -> video and preview; LiDAR -> depth (multi-camera session), when the phone allows it.
    private func configure() throws {
        guard let cam = Self.ultraWide ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw NSError(domain: "Memorooms", code: 1, userInfo: [NSLocalizedDescriptionKey: "no back camera"])
        }
        if let old = session {
            // the outputs (videoOut, depthOut) are shared across recordings: while attached to the old session they can't be added to a new one
            // (canAddOutput false) - second recording had no frames, the timer stuck at 0:00 (2026-11-09). The old session is fully torn down - on the
            // session queue, after any earlier startRunning/stopRunning (2026-11-10: previously on the main thread concurrently with them; TestFlight crash)
            sessionQ.sync {
                if old.isRunning { old.stopRunning() }
                old.beginConfiguration()
                for c in old.connections { old.removeConnection(c) }
                for i in old.inputs { old.removeInput(i) }
                for o in old.outputs { old.removeOutput(o) }
                old.commitConfiguration()
            }
            session = nil
        }
        let useLidar = Self.lidarWithUltraWide
        let s: AVCaptureSession = useLidar ? AVCaptureMultiCamSession() : AVCaptureSession()
        s.automaticallyConfiguresCaptureDeviceForWideColor = false                       // we set the color space ourselves (below)
        s.beginConfiguration(); defer { s.commitConfiguration() }
        // 4:3 format with width <= 1920 (the largest), 30 fps; in a multi-camera session only formats that support it
        let fmts = cam.formats.filter { f in
            let d = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            return d.width <= Self.maxWidth && d.width * 3 == d.height * 4 && (!useLidar || f.isMultiCamSupported)
                && f.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 30 }
        }
        try cam.lockForConfiguration()
        if let f = fmts.max(by: { CMVideoFormatDescriptionGetDimensions($0.formatDescription).width < CMVideoFormatDescriptionGetDimensions($1.formatDescription).width }) {
            cam.activeFormat = f
        }
        cam.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30); cam.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
        // focus: continuous autofocus on the frame center until locking (lockCamera waits until it stops adjusting)
        if cam.isFocusPointOfInterestSupported { cam.focusPointOfInterest = CGPoint(x: 0.5, y: 0.5) }
        if cam.isFocusModeSupported(.continuousAutoFocus) { cam.focusMode = .continuousAutoFocus }
        if cam.isSmoothAutoFocusSupported { cam.isSmoothAutoFocusEnabled = false }
        // no video HDR (tone mapping varying over time and across the frame = blotches on walls) and a fixed sRGB color space
        if cam.activeFormat.isVideoHDRSupported { cam.automaticallyAdjustsVideoHDREnabled = false; cam.isVideoHDREnabled = false }
        if cam.activeFormat.supportedColorSpaces.contains(.sRGB) { cam.activeColorSpace = .sRGB }
        if cam.isLowLightBoostSupported { cam.automaticallyEnablesLowLightBoostWhenAvailable = false }   // without the check: exception on the 16e (2026-11-08)
        if cam.isGeometricDistortionCorrectionSupported { cam.isGeometricDistortionCorrectionEnabled = true }   // 0.5×: image close to the pinhole model
        cam.unlockForConfiguration()
        let dims = CMVideoFormatDescriptionGetDimensions(cam.activeFormat.formatDescription); width = Int(dims.width); height = Int(dims.height)
        let ci = try AVCaptureDeviceInput(device: cam)
        guard s.canAddInput(ci) else { throw NSError(domain: "Memorooms", code: 2, userInfo: [NSLocalizedDescriptionKey: "camera busy"]) }
        s.addInputWithNoConnections(ci)
        videoOut.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]   // full range 0-255
        videoOut.alwaysDiscardsLateVideoFrames = false
        videoOut.setSampleBufferDelegate(self, queue: videoQ)
        guard s.canAddOutput(videoOut) else { throw NSError(domain: "Memorooms", code: 4, userInfo: [NSLocalizedDescriptionKey: "video output busy"]) }
        s.addOutputWithNoConnections(videoOut)
        guard let vp = ci.ports(for: .video, sourceDeviceType: cam.deviceType, sourceDevicePosition: .back).first else { throw NSError(domain: "Memorooms", code: 3) }
        let vc = AVCaptureConnection(inputPorts: [vp], output: videoOut)
        guard s.canAddConnection(vc) else { throw NSError(domain: "Memorooms", code: 5, userInfo: [NSLocalizedDescriptionKey: "video connection refused"]) }
        s.addConnection(vc)
        // only after adding to the session: before that the connection reports it as unsupported and intrinsics never arrived (until 2026-11-10)
        if vc.isVideoStabilizationSupported { vc.preferredVideoStabilizationMode = .off }    // stabilization shifts the frame: wrong intrinsics
        if vc.isCameraIntrinsicMatrixDeliverySupported { vc.isCameraIntrinsicMatrixDeliveryEnabled = true }
        intrinsicsNote = vc.isCameraIntrinsicMatrixDeliveryEnabled ? "enabled" : "unsupported by the connection"
        preview.setSessionWithNoConnection(s); preview.videoGravity = .resizeAspectFill
        let pc = AVCaptureConnection(inputPort: vp, videoPreviewLayer: preview)
        if pc.isVideoRotationAngleSupported(90) { pc.videoRotationAngle = 90 }               // portrait preview (the app is portrait only)
        if s.canAddConnection(pc) { s.addConnection(pc) }
        lidar = nil
        if useLidar, let l = Self.lidarDevice {
            try l.lockForConfiguration()
            // format: multi-camera session, 30 fps, largest Float16/Float32 depth map (smallest image on a tie - less work)
            func depthW(_ f: AVCaptureDevice.Format) -> Int32 { CMVideoFormatDescriptionGetDimensions(f.formatDescription).width }
            func depthOK(_ f: AVCaptureDevice.Format) -> Bool {
                let t = CMFormatDescriptionGetMediaSubType(f.formatDescription); return t == kCVPixelFormatType_DepthFloat16 || t == kCVPixelFormatType_DepthFloat32
            }
            let cands = l.formats.filter { f in f.isMultiCamSupported && f.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 30 } && f.supportedDepthDataFormats.contains(where: depthOK) }
            if let f = cands.max(by: { a, b in
                let da = a.supportedDepthDataFormats.filter(depthOK).map(depthW).max() ?? 0, db = b.supportedDepthDataFormats.filter(depthOK).map(depthW).max() ?? 0
                return da != db ? da < db : depthW(a) > depthW(b)
            }) {
                l.activeFormat = f
                if let df = f.supportedDepthDataFormats.filter(depthOK).max(by: { depthW($0) < depthW($1) }) { l.activeDepthDataFormat = df }
                l.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            }
            l.unlockForConfiguration()
            let li = try AVCaptureDeviceInput(device: l)
            if s.canAddInput(li) {
                s.addInputWithNoConnections(li)
                depthOut.isFilteringEnabled = false                                           // raw depth (no smoothing)
                depthOut.setDelegate(self, callbackQueue: depthQ)
                if s.canAddOutput(depthOut) { s.addOutputWithNoConnections(depthOut) }
                if let dp = li.ports(for: .depthData, sourceDeviceType: l.deviceType, sourceDevicePosition: .back).first {
                    let dc = AVCaptureConnection(inputPorts: [dp], output: depthOut)
                    if s.canAddConnection(dc) { s.addConnection(dc); lidar = l }
                }
            }
        }
        camera = cam; session = s
        badge = (Self.ultraWide != nil ? "0.5×" : "1×") + (lidar != nil ? " · LiDAR" : "")
    }

    /// Fixed focus and white balance, short exposure time, ISO set so brightness stays the same; recording starts when the camera
    /// confirms the new settings (completionHandler).
    private var focusWait = Date()

    private func lockCamera() {
        guard phase == .preparing, let d = camera else { return }
        // autofocus is still searching: locking now would freeze the blur for the whole recording - we wait (at most 6 s from start)
        if d.isAdjustingFocus && Date().timeIntervalSince(focusWait) < 6 {
            if hint != "Focusing…" { hint = "Focusing…" }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { [weak self] in self?.lockCamera() }
            return
        }
        do {
            try d.lockForConfiguration()
            let fmt = d.activeFormat
            let range = CMTimeRange(start: fmt.minExposureDuration, end: fmt.maxExposureDuration)
            var t = Self.exposure
            if Float(d.exposureDuration.seconds / t.seconds) * d.iso > fmt.maxISO { t = Self.darkExposure }
            let target = CMTimeClampToRange(t, range: range)
            let wanted = Float(d.exposureDuration.seconds / target.seconds) * d.iso, iso = min(max(wanted, fmt.minISO), fmt.maxISO)
            if d.isWhiteBalanceModeSupported(.locked) { d.whiteBalanceMode = .locked }
            if d.isFocusModeSupported(.locked) { d.focusMode = .locked }
            let wb = d.deviceWhiteBalanceGains
            settings = (target.seconds, iso, [wb.redGain, wb.greenGain, wb.blueGain])
            locked = (target, iso, wb, d.lensPosition)
            lockDark = wanted > fmt.maxISO
            // start recording once the camera confirms the settings; without confirmation, lock again after 1.5 s, start after 3 attempts
            d.setExposureModeCustom(duration: target, iso: iso) { [weak self] _ in
                guard let self else { return }
                DispatchQueue.main.async { self.beginRecording(dark: self.lockDark) }
            }
            d.unlockForConfiguration()
            lockTries += 1
            lock.withLock { confirmFrames = 0 }
            let tries = lockTries
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
                guard let self, self.phase == .preparing, self.lockTries == tries else { return }
                if tries < 3 { self.lockCamera() } else { self.beginRecording(dark: self.lockDark) }
            }
        } catch {
            hint = "Could not lock the camera. Retrying…"
            DispatchQueue.main.asyncAfter(deadline: .now() + 1) { [weak self] in self?.lockCamera() }
        }
    }

    // MARK: exposure lock monitoring

    private var locked: (duration: CMTime, iso: Float, wb: AVCaptureDevice.WhiteBalanceGains, lens: Float)?
    private var offFrames = 0, lastRelock = 0.0, relocks = 0
    private var lockTries = 0, lockDark = false, confirmFrames = 0

    /// A frame whose exposure time differs from the locked one by > 10 %: after 5 such frames in a row we re-lock the same settings
    /// (at most once per second). Called from the frame queue.
    private func checkLock(_ exposure: Double, _ t: Double) {
        guard let L = locked, exposure > 0 else { return }
        offFrames = abs(exposure - L.duration.seconds) / L.duration.seconds > 0.1 ? offFrames + 1 : 0
        guard offFrames >= 5, t - lastRelock > 1 else { return }
        lastRelock = t; offFrames = 0; relocks += 1
        DispatchQueue.main.async { [self] in
            guard let d = camera,
                  (try? d.lockForConfiguration()) != nil else { return }
            let g = d.maxWhiteBalanceGain
            if d.isWhiteBalanceModeSupported(.locked) {
                d.setWhiteBalanceModeLocked(with: .init(redGain: min(max(L.wb.redGain, 1), g), greenGain: min(max(L.wb.greenGain, 1), g), blueGain: min(max(L.wb.blueGain, 1), g)))
            }
            if d.isLockingFocusWithCustomLensPositionSupported { d.setFocusModeLocked(lensPosition: L.lens) }
            d.setExposureModeCustom(duration: L.duration, iso: L.iso, completionHandler: nil)
            d.unlockForConfiguration()
        }
    }

    private func beginRecording(dark: Bool) {
        guard phase == .preparing, let dir else { return }
        // display rotation from gravity (phone frame: x to the right, y up the screen): portrait is 90° like regular iPhone video
        let g = lock.withLock { gravity }
        let rot = abs(g[1]) >= abs(g[0]) ? (g[1] <= 0 ? 90 : -90) : (g[0] < 0 ? 0 : 180)
        if lidar != nil { FileManager.default.createFile(atPath: dir.appendingPathComponent("depth.bin").path, contents: Data("LIDR".utf8) + Data([1, 0, 0, 0])) }
        lock.withLock {
            rotationDeg = rot
            if lidar != nil, let h = FileHandle(forWritingAtPath: dir.appendingPathComponent("depth.bin").path) { h.seekToEndOfFile(); depthFile = h }
            recording = true
        }
        phase = .recording
        haptic.prepare()
        hint = dark ? "The room is dark: switch on the lights for a sharper result." : "Walk slowly along the walls."
    }

    /// The video file starts at the first recorded frame (time = its timestamp in the host clock).
    private func makeWriter(_ dir: URL, _ pts: CMTime) -> Bool {
        guard let w = try? AVAssetWriter(outputURL: dir.appendingPathComponent("video.mov"), fileType: .mov) else { return false }
        let i = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: Self.bitRate, AVVideoExpectedSourceFrameRateKey: 30,
                                              AVVideoMaxKeyFrameIntervalKey: 30]])
        i.expectsMediaDataInRealTime = true
        i.transform = CGAffineTransform(rotationAngle: CGFloat(lock.withLock { rotationDeg }) * .pi / 180)
        w.add(i)
        let date = AVMutableMetadataItem()                                     // recording date in the file (Mac: memory date on the tile)
        date.identifier = .commonIdentifierCreationDate; date.value = ISO8601DateFormatter().string(from: Date()) as NSString
        w.metadata = [date]
        guard w.startWriting() else { return false }
        w.startSession(atSourceTime: pts)
        lock.withLock { writer = w; input = i }
        return true
    }

    // MARK: frames

    func captureOutput(_ output: AVCaptureOutput, didOutput sb: CMSampleBuffer, from connection: AVCaptureConnection) {
        guard lock.withLock({ recording }), let dir else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(sb)
        if writer == nil && !makeWriter(dir, pts) { return }
        guard let input, input.isReadyForMoreMediaData, input.append(sb) else { return }
        var K: [Float]? = nil
        if let a = CMGetAttachment(sb, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data, a.count >= 48 {
            K = a.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }                     // matrix_float3x3 column-major (padded to 4)
        }
        let exif = CMGetAttachment(sb, key: kCGImagePropertyExifDictionary, attachmentModeOut: nil) as? [String: Any]
        let exp = exif?[kCGImagePropertyExifExposureTime as String] as? Double
        written(.init(i: 0, t: pts.seconds, fx: K?[0], fy: K?[5], cx: K?[8], cy: K?[9], exposure: exp))
        if let exp { checkLock(exp, pts.seconds) }
    }

    /// Common steps after writing a frame: frame list, timer, hint and vibration on blur.
    private func written(_ f0: RecordingInfo.Frame) {
        let t = f0.t
        let (n, start, rate) = lock.withLock { () -> (Int, Double, Double) in
            if t0 == nil { t0 = t }
            var f = f0; f = .init(i: frames.count, t: f.t, fx: f.fx, fy: f.fy, cx: f.cx, cy: f.cy, exposure: f.exposure)
            frames.append(f)
            return (frames.count, t0!, peakRate)
        }
        let K: [Float]? = f0.fx.map { [$0] }
        guard t - lastUI > 0.5 else { return }
        lastUI = t
        lock.withLock { peakRate = 0 }
        let s = Int(t - start), fx = Double(K?[0] ?? Float(width) * 0.45)
        let blur = rate * settings.exposure * fx                                               // rotation · exposure time · focal length [px]
        let buzz = blur > Self.maxBlur && t - lastBuzz > 1.0
        if buzz { lastBuzz = t }
        DispatchQueue.main.async {
            self.clock = String(format: "%d:%02d", s / 60, s % 60)
            if buzz { self.haptic.notificationOccurred(.warning) }
            let h = blur > Self.maxBlur ? "Slower, please: the picture is getting blurry." : n > 0 ? "Walk slowly along the walls." : self.hint
            if h != self.hint { self.hint = h }
        }
    }

    func depthDataOutput(_ output: AVCaptureDepthDataOutput, didOutput depthData: AVDepthData, timestamp: CMTime, connection: AVCaptureConnection) {
        guard lock.withLock({ recording && depthFile != nil }) else { return }
        let d = depthData.depthDataType == kCVPixelFormatType_DepthFloat16 ? depthData : depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat16)
        let pb = d.depthDataMap
        CVPixelBufferLockBaseAddress(pb, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), rb = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return }
        var out = Data(capacity: 8 + 8 + 44 + w * h * 2)
        var t = timestamp.seconds; out.append(Data(bytes: &t, count: 8))
        var wh = [Int32(w), Int32(h)]; out.append(Data(bytes: &wh, count: 8))
        var k = [Float](repeating: 0, count: 11)
        if let c = d.cameraCalibrationData {
            let m = c.intrinsicMatrix, r = c.intrinsicMatrixReferenceDimensions
            k = [m.columns.0.x, m.columns.0.y, m.columns.0.z, m.columns.1.x, m.columns.1.y, m.columns.1.z, m.columns.2.x, m.columns.2.y, m.columns.2.z,
                 Float(r.width), Float(r.height)]
        }
        out.append(Data(bytes: &k, count: 44))
        for y in 0..<h { out.append(Data(bytes: base.advanced(by: y * rb), count: w * 2)) }
        lock.withLock { try? depthFile?.write(contentsOf: out); depthCount += 1 }
    }
}
