import AVFoundation
import VideoToolbox
import CoreMotion
import ImageIO
import MemoroomsShared
import UIKit

/// The app's only mode: a video of the room with the 0.5× camera (if missing, 1×, with an extra tip before recording) with locked exposure, white balance
/// and focus, plus LiDAR depth (when the phone has it and allows combining it with 0.5×), saved on the iPhone and sent to Memorooms on the
/// Mac when the user taps Send (Peer.swift): recording.json, motion.json, depth.bin, video.mov, done. No ARKit (ARKit only uses the 1× camera); vertical from CoreMotion gravity -> rotation in the file.
/// Each recording is a folder in RecordingStore (Application Support), kept on the iPhone until it is sent or deleted.
/// Phone without 0.5×: 1× camera (same AVFoundation path). Scale comes from LiDAR or the IMU (resolved in Memorooms).
/// motion.json: always, 100 Hz IMU in the host clock (same as the frames). depth.bin: LiDAR depth per depth frame, when recorded.
/// File formats (RecordingInfo, MotionFile, DepthFile) and the peer protocol live in shared/ (MemoroomsShared), also used by the Mac.
final class RoomRecorder: NSObject, ObservableObject, AVCaptureVideoDataOutputSampleBufferDelegate, AVCaptureDepthDataOutputDelegate,
                          @unchecked Sendable {
    enum Phase: Equatable { case idle, preparing, recording, saving }

    static let exposure = CMTime(value: 1, timescale: 500)        // short: the phone is constantly moving
    static let darkExposure = CMTime(value: 1, timescale: 250)    // when ISO is insufficient at 1/500
    /// Exposure times that cover whole pulses of mains-powered light (100 pulses a second on 50 Hz mains, 120 on 60 Hz), tried
    /// when the short exposure shows the light flickering (see the light check).
    static let flickerExposures = [CMTime(value: 1, timescale: 100), CMTime(value: 1, timescale: 120)]
    /// The light check's stages: (exposure measured - nil: the short one, frame rate). The short exposure at the recording's rate (30:
    /// the bands of 100-pulse light wander between frames, as they will in the recording) and at lightCheckRate (the bands of 120-pulse
    /// light, which stand still at 30); each pulse-long exposure at the rate where the bands of its own pulses wander.
    static let lightStages: [(exposure: CMTime?, rate: Int32)] = [(nil, 30), (nil, lightCheckRate), (flickerExposures[0], 30), (flickerExposures[1], lightCheckRate)]
    static let maxBlur = 1.5                                      // predicted frame blur [px]; above this, “slower”
    static let minSeconds = 10.0
    static let maxWidth: Int32 = 1920
    static let bitRate = 25_000_000
    static let snapshotEvery = 2.0                               // [s] recording.json and motion.json rewritten while recording

    // hardware (constant for the phone)
    static let ultraWide = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back)
    static let lidarDevice = AVCaptureDevice.default(.builtInLiDARDepthCamera, for: .video, position: .back)
    /// Whether the phone can record 0.5× and LiDAR at once (multi-camera session device set).
    static var lidarWithUltraWide: Bool {
        guard AVCaptureMultiCamSession.isMultiCamSupported, ultraWide != nil, lidarDevice != nil else { return false }
        let discovery = AVCaptureDevice.DiscoverySession(deviceTypes: [.builtInUltraWideCamera, .builtInLiDARDepthCamera], mediaType: .video, position: .back)
        return discovery.supportedMultiCamDeviceSets.contains { deviceSet in
            deviceSet.contains { $0.deviceType == .builtInUltraWideCamera } && deviceSet.contains { $0.deviceType == .builtInLiDARDepthCamera }
        }
    }
    static var lidarNote: String {
        if lidarDevice == nil { return "No LiDAR on this iPhone: depth is not recorded." }
        if lidarWithUltraWide { return "LiDAR depth is recorded too." }
        return "This iPhone cannot record LiDAR together with the 0.5× camera, so depth is not recorded."
    }

    @Published var phase = Phase.idle
    @Published var hint = ""
    @Published var clock = "0:00"
    @Published var badge = ""                                     // “0.5× · LiDAR” etc. on the recording screen
    @Published var startError: String? = nil                      // camera failed to start (message on the start screen)
    @Published var saveError: String? = nil                       // finishing the recording failed (message on the main screen)
    @Published var saved: [SavedRecording] = []                   // recordings on this iPhone, not sent yet (main screen)
    @Published var justSaved: String? = nil                       // id of the recording just finished (the send sheet opens for it)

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
    private let storeQ = DispatchQueue(label: "store", qos: .utility)   // scanning the saved recordings (in order)
    private let snapshotQ = DispatchQueue(label: "snapshot", qos: .utility)
    private var snapshotTimer: DispatchSourceTimer?                // main thread; writes on snapshotQ while recording
    // under the lock (main thread, video, depth and motion queues). The writer and its input are only used (created, appended to,
    // finished, cancelled) on the video queue; the lock only hands the references over. A writer is installed only while `recording`.
    private var recording = false
    private var writer: AVAssetWriter?, input: AVAssetWriterInput?
    private var videoURL: URL?                                    // video.mov of the current recording (set in beginRecording)
    private var frames: [RecordingInfo.Frame] = []
    private var firstFrameTime: Double?
    private var depthFile: FileHandle?, depthCount = 0
    private var rotationDeg = 0, gravity: [Double] = [0, -1, 0]
    private var peakRate = 0.0                                    // largest |rotation rate| since the last check (jerks)
    private let haptic = UINotificationFeedbackGenerator()       // vibration on blur (the text is easy to miss)
    private var lastBuzz = 0.0
    private var lastUIUpdate = 0.0
    // result
    private var dir: URL?                                         // folder of the recording being recorded, saved or sent
    private var settings: (exposure: Double, iso: Float, wb: [Float]) = (0, 0, [])
    private var sessionId = ""
    private var width = 0, height = 0
    private var intrinsicsNote = "", formatsNote = ""

    override init() {
        super.init()
        refreshSaved()
    }

    // MARK: flow

    func start() {
        let formatter = DateFormatter(); formatter.dateFormat = "yyyyMMdd-HHmm"
        sessionId = "ios-" + formatter.string(from: Date())
        let recordingDir: URL
        do { recordingDir = try RecordingStore.makeFolder(sessionId: sessionId) } catch {
            print("RoomRecorder: could not create the recording folder: \(error)")
            startError = "Could not prepare the recording: \(error.localizedDescription)"; return
        }
        dir = recordingDir
        clock = "0:00"; justSaved = nil
        locked = nil; offFrames = 0; relocks = 0; lastRelock = 0; lockTries = 0; lockConfirmed = 0; lockRetries = 0
        lightStage = 0; lightBands = []; steadyExposure = nil; flickerNote = nil
        lock.withLock { bandsDone = nil; bandProfiles = [] }
        lock.withLock { frames = []; firstFrameTime = nil; depthCount = 0; writer = nil; input = nil; videoURL = nil; recording = false; motionSamples = [] }
        do { try configure() } catch {
            try? FileManager.default.removeItem(at: recordingDir); dir = nil
            startError = "Could not start the camera: \(error.localizedDescription)"; return
        }
        phase = .preparing
        hint = "Point at the room, about 2 m away, and hold still…"
        motion.deviceMotionUpdateInterval = 1 / 100
        motion.startDeviceMotionUpdates(to: OperationQueue()) { [weak self] deviceMotion, _ in
            guard let self, let deviceMotion else { return }
            let rate = deviceMotion.rotationRate, g = deviceMotion.gravity, accel = deviceMotion.userAcceleration
            self.lock.withLock {
                self.peakRate = max(self.peakRate, (rate.x * rate.x + rate.y * rate.y + rate.z * rate.z).squareRoot())
                if self.recording {
                    // same column order as "columns" in motion.json (see stop())
                    self.motionSamples.append([deviceMotion.timestamp, accel.x, accel.y, accel.z, g.x, g.y, g.z, rate.x, rate.y, rate.z])
                } else {
                    self.gravity = [g.x, g.y, g.z]                     // before recording: latest gravity, used for the video rotation
                }
            }
        }
        sessionQ.async { [weak self] in self?.session?.startRunning() }
        focusWaitStart = Date()
        DispatchQueue.main.asyncAfter(deadline: .now() + 2.5) { [weak self] in self?.lockCamera() }
    }

    func cancel() {
        stopSnapshots()
        stopCapture()
        let cancelledWriter = lock.withLock { () -> AVAssetWriter? in
            recording = false; try? depthFile?.close(); depthFile = nil
            let current = writer; writer = nil; input = nil
            return current
        }
        // on the video queue: after a frame append that may be in progress (the writer must not be cancelled during one)
        if let cancelledWriter { videoQ.sync { cancelledWriter.cancelWriting() } }
        if let dir { try? FileManager.default.removeItem(at: dir) }
        dir = nil; phase = .idle; hint = ""
        refreshSaved()
    }

    /// The recording is at least `minSeconds` long.
    var canStop: Bool {
        let duration = lock.withLock { () -> Double in
            guard let lastFrameTime = frames.last?.t else { return 0 }
            return lastFrameTime - (firstFrameTime ?? lastFrameTime)
        }
        return duration >= Self.minSeconds
    }

    func stop() {
        guard phase == .recording, let folder = dir else { return }
        phase = .saving
        let (finishedWriter, finishedInput, recordedFrames, depthFrameCount, rotation, startGravity, samples) =
            lock.withLock { () -> (AVAssetWriter?, AVAssetWriterInput?, [RecordingInfo.Frame], Int, Int, [Double], [[Double]]) in
                recording = false; try? depthFile?.close(); depthFile = nil
                return (writer, input, frames, depthCount, rotationDeg, gravity, motionSamples)
            }
        stopSnapshots()
        writeMotionFile(samples, to: folder.appendingPathComponent(MotionFile.fileName))
        stopCapture()
        Task {
            if let finishedWriter, let finishedInput {
                let handoff = FinishingWriter(writer: finishedWriter, input: finishedInput)
                await withCheckedContinuation { (continuation: CheckedContinuation<Void, Never>) in
                    videoQ.async {
                        handoff.input.markAsFinished(); handoff.writer.finishWriting { continuation.resume() }
                    }
                }
            }
            let hasLidar = self.lidar != nil
            var lidarToCamera: [Float]? = nil, lidarToCameraFrom: String? = nil
            if hasLidar {
                (lidarToCamera, lidarToCameraFrom) = self.lidarToCameraExtrinsics()
            }
            let info = self.makeInfo(base: self.infoBase(lidarToCamera: lidarToCamera, lidarToCameraFrom: lidarToCameraFrom), rotation: rotation,
                                     gravity: startGravity, depthFrames: depthFrameCount, frames: recordedFrames)
            // saved on this iPhone; sent only when the user taps Send
            let failure: String?
            do { try RecordingStore.finish(folder, info: JSONEncoder().encode(info)); failure = nil } catch {
                print("RoomRecorder: could not save \(RecordingInfo.fileName): \(error)")
                failure = "Could not finish saving the recording: \(error.localizedDescription). What was recorded is kept and listed as interrupted."
            }
            await MainActor.run {
                self.dir = nil; self.phase = .idle
                if let failure { self.saveError = failure } else { self.justSaved = folder.lastPathComponent }
            }
            self.refreshSaved()
        }
    }

    /// Recording description fields that stay the same during a recording (captured on the main thread).
    private struct InfoBase: Sendable {
        let width: Int, height: Int, exposure: Double, iso: Float, wb: [Float], hasLidar: Bool, intrinsicsNote: String
        let lidarToCamera: [Float]?, lidarToCameraFrom: String?, globalToneSupported: Bool, flicker: String?, formats: String
    }

    private func infoBase(lidarToCamera: [Float]?, lidarToCameraFrom: String?) -> InfoBase {
        InfoBase(width: width, height: height, exposure: settings.exposure, iso: settings.iso, wb: settings.wb, hasLidar: lidar != nil,
                 intrinsicsNote: intrinsicsNote, lidarToCamera: lidarToCamera, lidarToCameraFrom: lidarToCameraFrom,
                 globalToneSupported: camera?.activeFormat.isGlobalToneMappingSupported ?? false, flicker: flickerNote, formats: formatsNote)
    }

    private func makeInfo(base: InfoBase, rotation: Int, gravity: [Double], depthFrames: Int, frames: [RecordingInfo.Frame]) -> RecordingInfo {
        let framesWithIntrinsics = frames.filter { $0.fx != nil }.count
        let intrinsicsStatus = framesWithIntrinsics > 0
            ? "delivered (\(framesWithIntrinsics)/\(frames.count) frames)"
            : "missing (connection: \(base.intrinsicsNote))"
        // tone mapping as the camera reported it frame by frame
        let globalFrames = frames.filter { $0.globalTone == true }.count
        let toneMapping = !base.globalToneSupported ? "local (the format has no global tone mapping)"
            : globalFrames == frames.count ? "global"
            : globalFrames == 0 ? (Self.globalToneMapping ? "local (the camera did not take the setting)" : "local") : "global in \(globalFrames) of \(frames.count) frames"
        return RecordingInfo(camera: Self.ultraWide != nil ? "ultrawide" : "wide", width: base.width, height: base.height, rotation: rotation,
                             gravity: gravity, exposure: base.exposure, iso: base.iso, whiteBalance: base.wb,
                             lidar: base.hasLidar ? "recorded" : Self.lidarNote, lidarToCamera: base.lidarToCamera,
                             lidarToCameraFrom: base.lidarToCameraFrom, intrinsics: intrinsicsStatus, depthFrames: depthFrames, frames: frames,
                             toneMapping: toneMapping, flicker: base.flicker, formats: base.formats, device: Self.deviceModel)
    }

    /// Hardware model identifier of this iPhone (utsname.machine, e.g. "iPhone17,1").
    static let deviceModel: String = {
        var u = utsname(); uname(&u)
        return withUnsafeBytes(of: &u.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
    }()

    /// While recording: every `snapshotEvery` s, recording.json and motion.json up to now (atomic replace), so a recording
    /// interrupted by an app kill keeps its metadata up to about the same point as its video (movie fragments, see makeWriter).
    private func startSnapshots(_ folder: URL) {
        let extrinsics = lidar != nil ? lidarToCameraExtrinsics() : (matrix: nil, source: nil)
        let base = infoBase(lidarToCamera: extrinsics.matrix, lidarToCameraFrom: extrinsics.source)
        let timer = DispatchSource.makeTimerSource(queue: snapshotQ)
        timer.schedule(deadline: .now() + Self.snapshotEvery, repeating: Self.snapshotEvery)
        timer.setEventHandler { [weak self] in
            guard let self else { return }
            let snapshot = self.lock.withLock { () -> (Bool, Int, [Double], Int, [RecordingInfo.Frame], [[Double]]) in
                (self.recording, self.rotationDeg, self.gravity, self.depthCount, self.frames, self.motionSamples)
            }
            let (isRecording, rotation, startGravity, depthFrames, recordedFrames, samples) = snapshot
            guard isRecording else { return }
            self.writeMotionFile(samples, to: folder.appendingPathComponent(MotionFile.fileName))
            let info = self.makeInfo(base: base, rotation: rotation, gravity: startGravity, depthFrames: depthFrames, frames: recordedFrames)
            do { try JSONEncoder().encode(info).write(to: folder.appendingPathComponent(RecordingInfo.fileName), options: .atomic) } catch {
                print("RoomRecorder: could not write the \(RecordingInfo.fileName) snapshot: \(error)")
            }
        }
        snapshotTimer = timer
        timer.resume()
    }

    /// Ends the snapshots and waits for one in progress, so it cannot overwrite the final files or write into a deleted folder.
    private func stopSnapshots() {
        guard let timer = snapshotTimer else { return }
        timer.cancel(); snapshotTimer = nil
        snapshotQ.sync {}
    }

    /// The stopped recording's writer, handed to the video queue to be finished there (nothing else uses it after stop()).
    private struct FinishingWriter: @unchecked Sendable { let writer: AVAssetWriter, input: AVAssetWriterInput }

    private func writeMotionFile(_ samples: [[Double]], to url: URL) {
        let json: [String: Any] = [MotionFile.columnsKey: MotionFile.columns, MotionFile.unitsKey: MotionFile.units, MotionFile.samplesKey: samples]
        do { try JSONSerialization.data(withJSONObject: json).write(to: url, options: .atomic) } catch {
            print("RoomRecorder: could not write \(url.lastPathComponent), the recording is sent without it: \(error)")
        }
    }

    /// LiDAR -> recording camera transform (4×3 floats, column-major) and where it came from: direct (iOS usually returns nil
    /// for the LiDAR device) or via the 1× camera, to which iOS aligns the depth maps (depth field of view = 1×).
    private func lidarToCameraExtrinsics() -> (matrix: [Float]?, source: String?) {
        guard let lidar, let camera else { return (nil, nil) }
        let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back)
        for (name, source) in [("lidar", lidar), ("wide", wide)] {
            guard let source, source.uniqueID != camera.uniqueID,
                  let matrixData = AVCaptureDevice.extrinsicMatrix(from: source, to: camera) else { continue }
            return (matrixData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }, name)
        }
        return (nil, "unavailable")
    }

    /// Sends a recording folder (finished or interrupted) to `mac`: description, motion, depth, video, done. Returns the Mac's reply
    /// message. The folder is deleted on success; on failure (or when the calling task is cancelled) it stays among the saved recordings.
    /// `progress` (0…1, by file size: depth.bin first, then video.mov) is called on the main thread.
    func send(_ folder: URL, to mac: MacFinder.Mac, progress: @escaping @MainActor @Sendable (Double) -> Void) async throws -> String {
        defer { refreshSaved() }
        let uploader = PeerUploader(endpoint: mac.endpoint, session: RecordingStore.sessionId(of: folder))
        let video = folder.appendingPathComponent("video.mov"), depth = folder.appendingPathComponent(DepthFile.fileName)
        let hasDepth = FileManager.default.fileExists(atPath: depth.path), motionFile = folder.appendingPathComponent(MotionFile.fileName)
        let videoSize = Double(Self.fileSize(video) ?? 1)
        let depthSize = hasDepth ? Double(Self.fileSize(depth) ?? 0) : 0
        let totalSize = videoSize + depthSize
        return try await withTaskCancellationHandler {
            do {
                let infoData = try Data(contentsOf: folder.appendingPathComponent(RecordingInfo.fileName))
                try await uploader.post(path: RecordingInfo.fileName, body: infoData)
                if let motionData = try? Data(contentsOf: motionFile) { try await uploader.post(path: MotionFile.fileName, body: motionData) }
                if hasDepth {
                    try await uploader.postFile(path: DepthFile.fileName, file: depth) { fraction in
                        Task { @MainActor in progress(fraction * depthSize / totalSize) }
                    }
                }
                try await uploader.postFile(path: "video.mov", file: video) { fraction in
                    Task { @MainActor in progress((depthSize + fraction * videoSize) / totalSize) }
                }
                try Task.checkCancellation()
                let status = try await uploader.post(path: PeerProtocol.doneName, body: Data())
                await uploader.close()
                try? FileManager.default.removeItem(at: folder)
                return status.stage
            } catch {
                await uploader.close()
                throw error
            }
        } onCancel: {
            Task { await uploader.cancel() }                               // closes the connection: the pending step fails right away
        }
    }

    /// Deletes a saved recording (after the user confirmed).
    func delete(_ recording: SavedRecording) {
        try? FileManager.default.removeItem(at: recording.folder)
        refreshSaved()
    }

    /// Re-reads the saved recordings from disk (on a background queue) and publishes them on the main thread. The folder of a
    /// recording still in progress is left out.
    func refreshSaved() {
        storeQ.async { [weak self] in
            let list = RecordingStore.scan()
            DispatchQueue.main.async {
                guard let self else { return }
                let current = self.dir?.lastPathComponent
                self.saved = list.filter { $0.complete || $0.folder.lastPathComponent != current }
            }
        }
    }

    private static func fileSize(_ url: URL) -> Int? {
        try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int
    }

    // MARK: cameras

    private func stopCapture() {
        motion.stopDeviceMotionUpdates()
        let captureSession = session
        sessionQ.async { captureSession?.stopRunning() }
    }

    /// Session: 0.5× camera (or 1×) -> video and preview; LiDAR -> depth (multi-camera session), when the phone allows it.
    /// Built once and reused by every recording; each recording only resets the camera settings (prepareCamera). Replacing the session
    /// would mean attaching the preview layer to a new session while the old one, being torn down, still attaches it to itself - an
    /// assertion inside AVFoundation (AVCaptureVideoPreviewLayer attachToFigCaptureSession) that crashed the app on later recordings.
    private func configure() throws {
        guard let cam = Self.ultraWide ?? AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back) else {
            throw NSError(domain: "Memorooms", code: 1, userInfo: [NSLocalizedDescriptionKey: "no back camera"])
        }
        if session != nil, camera === cam {
            sessionQ.sync {}                                               // wait for a pending stopRunning from the previous recording
            try prepareCamera(cam)
            return
        }
        let useLidar = Self.lidarWithUltraWide
        let newSession: AVCaptureSession = useLidar ? AVCaptureMultiCamSession() : AVCaptureSession()
        newSession.automaticallyConfiguresCaptureDeviceForWideColor = false              // we set the color space ourselves (below)
        // the camera's own format (prepareCamera: 4:3), not the session preset: with the default preset (.high = 1920×1080) adding the
        // camera replaced the 4:3 format with 16:9, and the first recording after launch came out stretched to 4:3 (wrong geometry)
        if !useLidar, newSession.canSetSessionPreset(.inputPriority) { newSession.sessionPreset = .inputPriority }
        newSession.beginConfiguration(); defer { newSession.commitConfiguration() }
        do { try build(newSession, cam, useLidar: useLidar) } catch {
            // a half-built session keeps the shared outputs attached (canAddOutput would fail next time): detach everything
            for connection in newSession.connections { newSession.removeConnection(connection) }
            for input in newSession.inputs { newSession.removeInput(input) }
            for output in newSession.outputs { newSession.removeOutput(output) }
            throw error
        }
        camera = cam; session = newSession
        badge = (Self.ultraWide != nil ? "0.5×" : "1×") + (lidar != nil ? " · LiDAR" : "")
    }

    /// Camera settings for a new recording: the widest 4:3 format up to 1920 px at 30 fps, continuous autofocus on the frame center,
    /// automatic exposure and white balance (lockCamera locks the exposure once the picture settles and sets the fixed white balance;
    /// without this reset a later recording would start from the previous recording's locked values), no video HDR, sRGB, no low-light boost, distortion correction.
    private func prepareCamera(_ cam: AVCaptureDevice) throws {
        let useLidar = Self.lidarWithUltraWide
        // 4:3 format with width <= 1920 (the largest), 30 fps; in a multi-camera session only formats that support it
        let videoFormats = cam.formats.filter { format in
            let size = Self.dimensions(format)
            let is4by3 = size.width * 3 == size.height * 4
            return size.width <= Self.maxWidth && is4by3 && (!useLidar || format.isMultiCamSupported) && Self.supports30fps(format)
        }
        // the widest; among equally wide ones, in this order: an 8-bit 4:2:0 one (a 10-bit one - x422 on Pro models, ProRes/Log formats -
        // ignores the 8-bit frames asked for and makes a 10-bit 4:2:2 HEVC file, which many Macs cannot decode in hardware), one that reads
        // the sensor without 2x2 binning (binning: less noise in the dark, but less detail), full range (420f) before video range (420v)
        func subtype(_ format: AVCaptureDevice.Format) -> FourCharCode { CMFormatDescriptionGetMediaSubType(format.formatDescription) }
        func rank(_ format: AVCaptureDevice.Format) -> (Int32, Int, Int, Int) {
            let type = subtype(format), full = type == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange
            let eightBit = full || type == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
            return (Self.dimensions(format).width, eightBit ? 1 : 0, format.isVideoBinned ? 0 : 1, full ? 1 : 0)
        }
        let chosen = videoFormats.max { rank($0) < rank($1) }
        // per format what tells the same-sized ones apart: top frame rate, 2x2 binning, video HDR, field of view, largest photo, depth formats
        formatsNote = videoFormats.map { format in
            let size = Self.dimensions(format)
            let fps = format.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 0
            let photo = format.supportedMaxPhotoDimensions.max { $0.width < $1.width }
            var note = "\(size.width)x\(size.height) \(Self.fourCC(subtype(format))) \(Int(fps.rounded()))fps"
            if format.isVideoBinned { note += " binned" }
            if format.isVideoHDRSupported { note += " hdr" }
            note += String(format: " fov%.1f", format.videoFieldOfView)
            if let photo { note += " photo\(photo.width)x\(photo.height)" }
            if !format.supportedDepthDataFormats.isEmpty { note += " depth\(format.supportedDepthDataFormats.count)" }
            return note + (format === chosen ? "*" : "")
        }.joined(separator: ", ")
        try cam.lockForConfiguration()
        if let chosen { cam.activeFormat = chosen }
        cam.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30); cam.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
        // focus: continuous autofocus on the frame center until locking (lockCamera waits until it stops adjusting)
        if cam.isFocusPointOfInterestSupported { cam.focusPointOfInterest = CGPoint(x: 0.5, y: 0.5) }
        if cam.isFocusModeSupported(.continuousAutoFocus) { cam.focusMode = .continuousAutoFocus }
        if cam.isExposureModeSupported(.continuousAutoExposure) { cam.exposureMode = .continuousAutoExposure }
        if cam.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { cam.whiteBalanceMode = .continuousAutoWhiteBalance }
        if cam.isSmoothAutoFocusSupported { cam.isSmoothAutoFocusEnabled = false }
        // no video HDR (tone mapping varying over time and across the frame = blotches on walls) and a fixed sRGB color space
        if cam.activeFormat.isVideoHDRSupported { cam.automaticallyAdjustsVideoHDREnabled = false; cam.isVideoHDREnabled = false }
        if cam.activeFormat.supportedColorSpaces.contains(.sRGB) { cam.activeColorSpace = .sRGB }
        if cam.isLowLightBoostSupported { cam.automaticallyEnablesLowLightBoostWhenAvailable = false }   // check first: some devices (e.g. iPhone 16e) throw otherwise
        if cam.isGeometricDistortionCorrectionSupported { cam.isGeometricDistortionCorrectionEnabled = true }   // 0.5×: image close to the pinhole model
        cam.unlockForConfiguration()
        let activeSize = Self.dimensions(cam.activeFormat); width = Int(activeSize.width); height = Int(activeSize.height)
    }

    /// Inputs, outputs and connections of a new session (inside its configuration block); sets `lidar` when depth is connected.
    private func build(_ newSession: AVCaptureSession, _ cam: AVCaptureDevice, useLidar: Bool) throws {
        try prepareCamera(cam)
        let cameraInput = try AVCaptureDeviceInput(device: cam)
        guard newSession.canAddInput(cameraInput) else { throw Self.setupError(code: 2, "camera busy") }
        newSession.addInputWithNoConnections(cameraInput)
        videoOut.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]   // full range 0-255
        videoOut.alwaysDiscardsLateVideoFrames = false
        videoOut.setSampleBufferDelegate(self, queue: videoQ)
        guard newSession.canAddOutput(videoOut) else { throw Self.setupError(code: 4, "video output busy") }
        newSession.addOutputWithNoConnections(videoOut)
        guard let videoPort = cameraInput.ports(for: .video, sourceDeviceType: cam.deviceType, sourceDevicePosition: .back).first else {
            throw Self.setupError(code: 3, nil)
        }
        let videoConnection = AVCaptureConnection(inputPorts: [videoPort], output: videoOut)
        guard newSession.canAddConnection(videoConnection) else { throw Self.setupError(code: 5, "video connection refused") }
        newSession.addConnection(videoConnection)
        // only after adding to the session: before that the connection reports it as unsupported and intrinsics never arrive
        if videoConnection.isVideoStabilizationSupported { videoConnection.preferredVideoStabilizationMode = .off }   // stabilization shifts the frame: wrong intrinsics
        if videoConnection.isCameraIntrinsicMatrixDeliverySupported { videoConnection.isCameraIntrinsicMatrixDeliveryEnabled = true }
        intrinsicsNote = videoConnection.isCameraIntrinsicMatrixDeliveryEnabled ? "enabled" : "unsupported by the connection"
        preview.setSessionWithNoConnection(newSession); preview.videoGravity = .resizeAspectFill
        let previewConnection = AVCaptureConnection(inputPort: videoPort, videoPreviewLayer: preview)
        if previewConnection.isVideoRotationAngleSupported(90) { previewConnection.videoRotationAngle = 90 }   // portrait preview (the app is portrait only)
        if newSession.canAddConnection(previewConnection) { newSession.addConnection(previewConnection) }
        lidar = nil
        if useLidar, let lidarCam = Self.lidarDevice {
            try lidarCam.lockForConfiguration()
            // format: multi-camera session, 30 fps, largest Float16/Float32 depth map (smallest image on a tie - less work)
            func formatWidth(_ format: AVCaptureDevice.Format) -> Int32 { Self.dimensions(format).width }
            func isFloatDepth(_ format: AVCaptureDevice.Format) -> Bool {
                let pixelFormat = CMFormatDescriptionGetMediaSubType(format.formatDescription)
                return pixelFormat == kCVPixelFormatType_DepthFloat16 || pixelFormat == kCVPixelFormatType_DepthFloat32
            }
            func largestDepthWidth(_ format: AVCaptureDevice.Format) -> Int32 {
                format.supportedDepthDataFormats.filter(isFloatDepth).map(formatWidth).max() ?? 0
            }
            let candidates = lidarCam.formats.filter { format in
                format.isMultiCamSupported && Self.supports30fps(format) && format.supportedDepthDataFormats.contains(where: isFloatDepth)
            }
            let best = candidates.max { a, b in
                let depthA = largestDepthWidth(a), depthB = largestDepthWidth(b)
                if depthA != depthB { return depthA < depthB }
                return formatWidth(a) > formatWidth(b)                                             // tie: prefer the smaller image
            }
            if let best {
                lidarCam.activeFormat = best
                if let depthFormat = best.supportedDepthDataFormats.filter(isFloatDepth).max(by: { formatWidth($0) < formatWidth($1) }) {
                    lidarCam.activeDepthDataFormat = depthFormat
                }
                lidarCam.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
            }
            lidarCam.unlockForConfiguration()
            let lidarInput = try AVCaptureDeviceInput(device: lidarCam)
            if newSession.canAddInput(lidarInput) {
                newSession.addInputWithNoConnections(lidarInput)
                depthOut.isFilteringEnabled = false                                           // raw depth (no smoothing)
                depthOut.setDelegate(self, callbackQueue: depthQ)
                if newSession.canAddOutput(depthOut) { newSession.addOutputWithNoConnections(depthOut) }
                if let depthPort = lidarInput.ports(for: .depthData, sourceDeviceType: lidarCam.deviceType, sourceDevicePosition: .back).first {
                    let depthConnection = AVCaptureConnection(inputPorts: [depthPort], output: depthOut)
                    if newSession.canAddConnection(depthConnection) { newSession.addConnection(depthConnection); lidar = lidarCam }
                }
            }
        }
    }

    private static func dimensions(_ format: AVCaptureDevice.Format) -> CMVideoDimensions {
        CMVideoFormatDescriptionGetDimensions(format.formatDescription)
    }

    private static func supports30fps(_ format: AVCaptureDevice.Format) -> Bool {
        format.videoSupportedFrameRateRanges.contains { $0.maxFrameRate >= 30 }
    }

    private static func setupError(code: Int, _ message: String?) -> NSError {
        NSError(domain: "Memorooms", code: code, userInfo: message.map { [NSLocalizedDescriptionKey: $0] })
    }

    private var focusWaitStart = Date()

    /// One tone curve for the whole frame instead of the default local adaptive ones: those change the brightness of parts of the
    /// picture with what is in the frame even under locked exposure (the same surface comes out darker from afar than up close, a
    /// mirror's content darker than the room it shows). The global curve still follows the scene over time, but equally for every
    /// pixel of a frame. The camera drops the setting when its input is added to a session or its format changes, so it is set with
    /// the session running: when locking and on every re-lock. The device must be locked for configuration. Set it before
    /// setExposureModeCustom: exposure properties are modifiers that the exposure mode setter applies all at once (Apple, developer
    /// forums thread 130735) - set after it, the flag reads true but the camera may keep its local tone mapping.
    private static func useGlobalToneMapping(_ device: AVCaptureDevice) {
        if globalToneMapping && device.activeFormat.isGlobalToneMappingSupported { device.isGlobalToneMappingEnabled = true }
    }
    /// Whether recordings use the global tone curve; off leaves the camera's default local tone mapping (recording.json says which).
    static let globalToneMapping = true

    /// White balance of every recording, whatever the camera sees at the start: daylight, so a window comes out about neutral and
    /// lamps warm. One fixed value keeps colors the same across recordings and times of day; an automatic balance taken from the
    /// first view would let a warm lamp in that view turn every window strongly blue (and push the blue channel toward clipping).
    /// The viewer adapts white balance to the current view.
    static let whiteBalanceKelvin: Float = 5000

    /// Device gains for whiteBalanceKelvin, scaled so the smallest is 1 and limited to maxWhiteBalanceGain (the allowed range).
    private static func fixedWhiteBalance(_ device: AVCaptureDevice) -> AVCaptureDevice.WhiteBalanceGains {
        let g = device.deviceWhiteBalanceGains(for: .init(temperature: whiteBalanceKelvin, tint: 0))
        let low = min(g.redGain, g.greenGain, g.blueGain), maxGain = device.maxWhiteBalanceGain
        func scaled(_ gain: Float) -> Float { min(max(gain / low, 1), maxGain) }
        return .init(redGain: scaled(g.redGain), greenGain: scaled(g.greenGain), blueGain: scaled(g.blueGain))
    }

    /// Fixed focus and white balance (whiteBalanceKelvin), short exposure time (or the one the light check settled on), ISO set so brightness stays the
    /// same; when the camera confirms the new settings (completionHandler) the light check goes on, and recording starts after it.
    private func lockCamera() {
        guard phase == .preparing, let device = camera else { return }
        // autofocus is still searching: locking now would freeze the blur for the whole recording - we wait (at most 6 s from start)
        if device.isAdjustingFocus && Date().timeIntervalSince(focusWaitStart) < 6 {
            if hint != "Focusing…" { hint = "Focusing…" }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.2) { [weak self] in self?.lockCamera() }
            return
        }
        do {
            try device.lockForConfiguration()
            let format = device.activeFormat
            let allowedRange = CMTimeRange(start: format.minExposureDuration, end: format.maxExposureDuration)
            // brightness ~ exposure time × ISO: a shorter exposure needs a proportionally higher ISO
            func isoNeeded(for exposure: CMTime) -> Float { Float(device.exposureDuration.seconds / exposure.seconds) * device.iso }
            var exposure = Self.exposure
            if isoNeeded(for: exposure) > format.maxISO { exposure = Self.darkExposure }
            if lightStage < Self.lightStages.count, let tried = Self.lightStages[lightStage].exposure { exposure = tried }   // being tried
            if let steadyExposure { exposure = steadyExposure }
            if lightStage < Self.lightStages.count { setFrameRate(device, Self.lightStages[lightStage].rate) }
            let target = CMTimeClampToRange(exposure, range: allowedRange)
            let neededISO = isoNeeded(for: target), iso = min(max(neededISO, format.minISO), format.maxISO)
            let wb = Self.fixedWhiteBalance(device)
            if device.isWhiteBalanceModeSupported(.locked) { device.setWhiteBalanceModeLocked(with: wb, completionHandler: nil) }
            if device.isFocusModeSupported(.locked) { device.focusMode = .locked }
            settings = (target.seconds, iso, [wb.redGain, wb.greenGain, wb.blueGain])
            locked = (target, iso, wb, device.lensPosition)
            lockDark = neededISO > format.maxISO
            // go on once the camera confirms the settings; without confirmation, lock again after 1.5 s, go on after 3 attempts
            lockTries += 1
            let attempt = lockTries
            Self.useGlobalToneMapping(device)                              // before the exposure mode: it applies the modifiers set so far
            device.setExposureModeCustom(duration: target, iso: iso) { [weak self] _ in
                guard let self else { return }
                DispatchQueue.main.async { self.exposureLocked(attempt: attempt) }
            }
            device.unlockForConfiguration()
            lock.withLock { confirmFrames = 0 }
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
                guard let self, self.phase == .preparing, self.lockTries == attempt, self.lockConfirmed < attempt else { return }   // confirmed, or a newer attempt started
                if self.lockRetries < 2 { self.lockRetries += 1; self.lockCamera() } else { self.exposureLocked(attempt: attempt) }
            }
        } catch {
            hint = "Could not lock the camera. Retrying…"
            DispatchQueue.main.asyncAfter(deadline: .now() + 1) { [weak self] in self?.lockCamera() }
        }
    }

    // MARK: exposure lock monitoring

    private var locked: (duration: CMTime, iso: Float, wb: AVCaptureDevice.WhiteBalanceGains, lens: Float)?
    private var offFrames = 0, lastRelock = 0.0, relocks = 0
    private var lockTries = 0, lockConfirmed = 0, lockRetries = 0, lockDark = false, confirmFrames = 0

    // MARK: flickering light

    // Mains-powered lamps (most LEDs) pulse 100 or 120 times a second. The short exposure catches only a part of a pulse, and as the
    // sensor reads its rows one after another, the frame gets brighter and darker bands that wander from frame to frame. An exposure
    // of exactly one pulse (1/100 s or 1/120 s) sees every row equally lit, at the price of more motion blur - so it is used only
    // when needed. The light check, before recording: with the short exposure locked, the row brightness profiles of consecutive
    // frames are compared (measureBands), at the recording's 30 frames a second and at lightCheckRate (at 30 the bands of 120-pulse
    // light stand still between frames and would go unnoticed); if bands show at either, the two pulse-long exposures are tried the
    // same way (lightStages) and the one that cuts the bands most against the short exposure at the same rate is kept, provided it
    // at least halves them. recording.json's flicker note lists every stage with the frame rate and exposure the measured frames had.
    /// BAND_WAIT: frames waited for the new exposure time to show in the frames' own metadata; after that they are measured anyway.
    static let lightCheckRate: Int32 = 27, BAND_FRAMES = 11, BAND_SKIP = 3, BAND_WAIT = 15, BAND_LIMIT: Float = 0.02
    private var lightStage = 0                                     // index into lightStages; lightStages.count: the final lock
    private var lightBands = [BandMeasurement]()                   // per stage
    private var steadyExposure: CMTime?                            // the pulse-long exposure chosen (nil: the short one stays)
    private var flickerNote: String?                               // what the check found, for recording.json
    // under the lock (main thread and video queue)
    private var bandsDone: ((BandMeasurement) -> Void)?, bandProfiles = [[Float]](), bandSkip = 0, bandWaited = 0
    private var bandTimes = [Double](), bandExposures = [Double](), bandFormat: OSType?
    /// Band strength and what the measured frames really had: frame rate (from their timestamps) and median exposure time.
    struct BandMeasurement { let strength: Float, fps: Double, exposure: Double? }

    private func setFrameRate(_ device: AVCaptureDevice, _ rate: Int32) {
        guard device.activeFormat.videoSupportedFrameRateRanges.contains(where: { $0.minFrameRate <= Double(rate) && $0.maxFrameRate >= Double(rate) }) else { return }
        device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: rate); device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: rate)
    }

    /// The camera took the exposure of lock attempt `attempt`: the light check's next step, or the recording.
    private func exposureLocked(attempt: Int) {
        guard phase == .preparing, attempt == lockTries, lockConfirmed < attempt else { return }
        lockConfirmed = attempt; lockRetries = 0
        if lightStage >= Self.lightStages.count { beginRecording(dark: lockDark); return }
        if hint != "Checking the light…" { hint = "Checking the light…" }
        // no measurement within 3 s (frames not arriving): the check ends with what it has
        let stage = lightStage, measured = lightBands.count
        DispatchQueue.main.asyncAfter(deadline: .now() + 3) { [weak self] in
            guard let self, self.phase == .preparing, self.lightStage == stage, self.lightBands.count == measured else { return }
            self.lock.withLock { self.bandsDone = nil }
            self.finishLightCheck()
        }
        measureBands { [weak self] measured in
            guard let self, self.phase == .preparing else { return }
            self.lightBands.append(measured)
            // steady light: the short exposure shows no bands at either rate - it stays
            if self.lightStage == 1 && max(self.lightBands[0].strength, self.lightBands[1].strength) < Self.BAND_LIMIT { self.finishLightCheck(); return }
            if self.lightStage + 1 < Self.lightStages.count { self.lightStage += 1; self.lockCamera(); return }
            // all tried: each pulse-long exposure against the short one at the same rate; the one that cuts the bands most is kept,
            // provided it at least halves them
            var best: (ratio: Float, exposure: CMTime)? = nil
            for (i, stage) in Self.lightStages.enumerated() {
                guard let tried = stage.exposure, i < self.lightBands.count,
                      let short = Self.lightStages.firstIndex(where: { $0.exposure == nil && $0.rate == stage.rate }) else { continue }
                let ratio = self.lightBands[i].strength / max(self.lightBands[short].strength, 1e-6)
                if ratio < 0.5 && ratio < (best?.ratio ?? .infinity) { best = (ratio, tried) }
            }
            self.steadyExposure = best?.exposure
            self.finishLightCheck()
        }
    }

    /// A pixel format code as its four characters (e.g. 420f).
    static func fourCC(_ code: OSType) -> String {
        String((0..<4).map { Character(UnicodeScalar(UInt8((code >> (24 - 8 * UInt32($0))) & 0xFF))) })
    }

    /// Ends the light check: the recording frame rate again and the final lock (the short exposure or the chosen pulse-long one).
    private func finishLightCheck() {
        flickerNote = lightBands.enumerated().map { i, m in
            let stage = Self.lightStages[i], name = stage.exposure.map { "1/\($0.timescale) s" } ?? "short"
            let real = String(format: "%.1f fps, ", m.fps) + (m.exposure.map { String(format: "1/%.0f s", 1 / $0) } ?? "exposure unknown")
            return "\(name) at \(stage.rate) " + String(format: "%.1f %%", m.strength * 100) + " (\(real))"
        }.joined(separator: ", ") + (steadyExposure.map { "; 1/\($0.timescale) s used" } ?? "; short exposure used")
            + (lock.withLock { bandFormat }.map { "; frames " + Self.fourCC($0) } ?? "")
        lightStage = Self.lightStages.count
        if let device = camera, (try? device.lockForConfiguration()) != nil { setFrameRate(device, 30); device.unlockForConfiguration() }
        lockCamera()
    }

    /// Strength of the bands that wander between consecutive frames, from the next BAND_FRAMES frames (after BAND_SKIP, for the new
    /// exposure to show): the relative amplitude of the strongest wave of 1...8 periods over the frame's height in the difference of
    /// their row brightness profiles, median over the frame pairs. `done` runs on the main thread.
    private func measureBands(_ done: @escaping (BandMeasurement) -> Void) {
        lock.withLock { bandProfiles = []; bandTimes = []; bandExposures = []; bandSkip = Self.BAND_SKIP; bandWaited = 0; bandsDone = done }
    }

    /// The frame with an 8-bit luma plane (video queue): as delivered when it is 8-bit bi-planar 4:2:0, else converted to it - the
    /// camera may deliver another format (10-bit or losslessly compressed, e.g. next to LiDAR), whose bytes read as luma are noise.
    private func eightBitLuma(_ pixels: CVPixelBuffer) -> CVPixelBuffer? {
        let format = CVPixelBufferGetPixelFormatType(pixels)
        lock.withLock { if bandFormat == nil { bandFormat = format } }
        if format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange || format == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange { return pixels }
        let width = CVPixelBufferGetWidth(pixels), height = CVPixelBufferGetHeight(pixels)
        if transferSession == nil { VTPixelTransferSessionCreate(allocator: nil, pixelTransferSessionOut: &transferSession) }
        if converted.map({ CVPixelBufferGetWidth($0) != width || CVPixelBufferGetHeight($0) != height }) ?? true {
            converted = nil
            CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                                [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &converted)
        }
        guard let session = transferSession, let out = converted, VTPixelTransferSessionTransferImage(session, from: pixels, to: out) == noErr else { return nil }
        return out
    }
    private var transferSession: VTPixelTransferSession?, converted: CVPixelBuffer?   // video queue only

    /// A frame for the band measurement (video queue): its row brightness profile - log of the mean of every 16th pixel in 180
    /// groups of rows, scaled to linear light.
    private func bandFrame(_ sampleBuffer: CMSampleBuffer) {
        // the frame's own exposure time: a new exposure reaches the frames some frames after the camera confirms it (more of them on
        // the ultra wide camera next to LiDAR), so frames still taken with the previous exposure are skipped
        let exif = CMGetAttachment(sampleBuffer, key: kCGImagePropertyExifDictionary, attachmentModeOut: nil) as? [String: Any]
        let exposure = exif?[kCGImagePropertyExifExposureTime as String] as? Double, target = locked?.duration.seconds
        let exposureMatches = exposure == nil || target == nil || abs(exposure! - target!) <= 0.1 * target!
        guard lock.withLock({ () -> Bool in
            guard bandsDone != nil else { return false }
            if bandSkip > 0 { bandSkip -= 1; return false }
            if !exposureMatches && bandWaited < Self.BAND_WAIT { bandWaited += 1; return false }
            return true
        }), let delivered = CMSampleBufferGetImageBuffer(sampleBuffer), let pixels = eightBitLuma(delivered) else { return }
        CVPixelBufferLockBaseAddress(pixels, .readOnly); defer { CVPixelBufferUnlockBaseAddress(pixels, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pixels, 0) else { return }
        let width = CVPixelBufferGetWidthOfPlane(pixels, 0), height = CVPixelBufferGetHeightOfPlane(pixels, 0), stride = CVPixelBufferGetBytesPerRowOfPlane(pixels, 0)
        let groups = 180, rows = max(1, height / groups), luma = base.assumingMemoryBound(to: UInt8.self)
        var profile = [Float](repeating: 0, count: groups)
        for group in 0..<groups {
            var sum = 0, count = 0
            for y in (group * rows)..<min((group + 1) * rows, height) {
                var x = 0
                while x < width { sum += Int(luma[y * stride + x]); count += 1; x += 16 }
            }
            profile[group] = 2.2 * log(Float(sum) / Float(max(count, 1)) + 1)
        }
        let time = CMSampleBufferGetPresentationTimeStamp(sampleBuffer).seconds
        let finished = lock.withLock { () -> (((BandMeasurement) -> Void), [[Float]], [Double], [Double])? in
            guard let done = bandsDone else { return nil }
            bandProfiles.append(profile); bandTimes.append(time); if let exposure { bandExposures.append(exposure) }
            guard bandProfiles.count >= Self.BAND_FRAMES else { return nil }
            let all = (done, bandProfiles, bandTimes, bandExposures); bandsDone = nil; bandProfiles = []
            return all
        }
        guard let (done, profiles, times, exposures) = finished else { return }
        let fps = times.count > 1 && times.last! > times.first! ? Double(times.count - 1) / (times.last! - times.first!) : 0
        let medianExposure = exposures.isEmpty ? nil : exposures.sorted()[exposures.count / 2]
        var strengths = [Float]()
        for k in 1..<profiles.count {
            var difference = zip(profiles[k], profiles[k - 1]).map { $0 - $1 }
            // without its mean and slope (the scene and the camera drifting)
            let n = Float(groups), meanX = (n - 1) / 2, meanY = difference.reduce(0, +) / n
            var sxy: Float = 0, sxx: Float = 0
            for i in 0..<groups { sxy += (Float(i) - meanX) * (difference[i] - meanY); sxx += (Float(i) - meanX) * (Float(i) - meanX) }
            for i in 0..<groups { difference[i] -= meanY + sxy / sxx * (Float(i) - meanX) }
            var strongest: Float = 0
            for periods in 1...8 {
                var re: Float = 0, im: Float = 0
                for i in 0..<groups { let angle = 2 * Float.pi * Float(periods) * Float(i) / n; re += difference[i] * cos(angle); im += difference[i] * sin(angle) }
                strongest = max(strongest, 2 / n * (re * re + im * im).squareRoot())
            }
            strengths.append(strongest)
        }
        let measured = BandMeasurement(strength: strengths.sorted()[strengths.count / 2], fps: fps, exposure: medianExposure)
        DispatchQueue.main.async { done(measured) }
    }

    /// A frame whose exposure time differs from the locked one by > 10 %: after 5 such frames in a row we re-lock the same settings
    /// (at most once per second). Called from the frame queue.
    private func checkLock(_ exposure: Double, _ frameTime: Double) {
        guard let target = locked, exposure > 0 else { return }
        let lockedExposure = target.duration.seconds
        if abs(exposure - lockedExposure) / lockedExposure > 0.1 { offFrames += 1 } else { offFrames = 0 }
        guard offFrames >= 5, frameTime - lastRelock > 1 else { return }
        lastRelock = frameTime; offFrames = 0; relocks += 1
        DispatchQueue.main.async { [self] in
            guard let device = camera,
                  (try? device.lockForConfiguration()) != nil else { return }
            if device.isWhiteBalanceModeSupported(.locked) { device.setWhiteBalanceModeLocked(with: target.wb, completionHandler: nil) }
            if device.isLockingFocusWithCustomLensPositionSupported { device.setFocusModeLocked(lensPosition: target.lens) }
            Self.useGlobalToneMapping(device)                              // before the exposure mode (see useGlobalToneMapping)
            device.setExposureModeCustom(duration: target.duration, iso: target.iso, completionHandler: nil)
            device.unlockForConfiguration()
        }
    }

    private func beginRecording(dark: Bool) {
        guard phase == .preparing, let dir else { return }
        let rotation = Self.displayRotation(gravity: lock.withLock { gravity })
        let depthPath = dir.appendingPathComponent(DepthFile.fileName).path
        if lidar != nil {
            FileManager.default.createFile(atPath: depthPath, contents: DepthFile.fileHeader)   // magic + version
        }
        lock.withLock {
            rotationDeg = rotation; videoURL = dir.appendingPathComponent("video.mov")
            if lidar != nil, let handle = FileHandle(forWritingAtPath: depthPath) { handle.seekToEndOfFile(); depthFile = handle }
            recording = true
        }
        phase = .recording
        startSnapshots(dir)
        haptic.prepare()
        hint = dark ? "The room is dark: switch on the lights for a sharper result."
            : steadyExposure != nil ? "The light flickers: move more slowly for a sharp result." : "Walk slowly along the walls."
    }

    /// Display rotation (°) from gravity in the phone's frame (x to the right, y up the screen):
    /// portrait is 90° like regular iPhone video.
    private static func displayRotation(gravity: [Double]) -> Int {
        let x = gravity[0], y = gravity[1]
        if abs(y) >= abs(x) {
            return y <= 0 ? 90 : -90                                           // portrait: upright / upside down
        } else {
            return x < 0 ? 0 : 180                                             // landscape
        }
    }

    /// The video file starts at the first recorded frame (time = its timestamp in the host clock). Video queue only.
    /// Returns the new input, or nil if the writer failed or the recording ended meanwhile (then the writer is cancelled).
    private func makeWriter(_ url: URL, _ startTime: CMTime) -> AVAssetWriterInput? {
        let newWriter: AVAssetWriter
        do { newWriter = try AVAssetWriter(outputURL: url, fileType: .mov) } catch {
            print("RoomRecorder: could not create the video writer: \(error)"); return nil
        }
        let newInput = AVAssetWriterInput(mediaType: .video, outputSettings: [
            AVVideoCodecKey: AVVideoCodecType.hevc, AVVideoWidthKey: width, AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: Self.bitRate, AVVideoExpectedSourceFrameRateKey: 30,
                                              AVVideoMaxKeyFrameIntervalKey: 30]])
        newInput.expectsMediaDataInRealTime = true
        newInput.transform = CGAffineTransform(rotationAngle: CGFloat(lock.withLock { rotationDeg }) * .pi / 180)
        newWriter.add(newInput)
        let creationDate = AVMutableMetadataItem()                             // recording date in the file (Mac: memory date on the tile)
        creationDate.identifier = .commonIdentifierCreationDate; creationDate.value = ISO8601DateFormatter().string(from: Date()) as NSString
        newWriter.metadata = [creationDate]
        // movie fragments: the index is written as the recording goes, so a recording interrupted by an app kill stays readable up
        // to the last fragment; finishWriting still completes the movie as usual
        newWriter.movieFragmentInterval = CMTime(seconds: Self.snapshotEvery, preferredTimescale: 600)
        guard newWriter.startWriting() else {
            print("RoomRecorder: could not start writing the video: \(String(describing: newWriter.error))"); return nil
        }
        newWriter.startSession(atSourceTime: startTime)
        let installed = lock.withLock { () -> Bool in
            guard recording, writer == nil else { return false }             // stopped or cancelled while the writer was being set up
            writer = newWriter; input = newInput; return true
        }
        if !installed { newWriter.cancelWriting(); return nil }
        return newInput
    }

    // MARK: frames

    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        bandFrame(sampleBuffer)                                                 // the light check before recording
        // one lock per frame for the hand-over; the append itself runs unlocked (stop/cancel finish the writer on this queue)
        let (isRecording, currentInput, url) = lock.withLock { (recording, input, videoURL) }
        guard isRecording, let url else { return }
        let frameTime = CMSampleBufferGetPresentationTimeStamp(sampleBuffer)
        // the file gets the size of the frames that actually arrive (never scaled to another shape), recording.json the same size
        if currentInput == nil, let description = CMSampleBufferGetFormatDescription(sampleBuffer) {
            let size = CMVideoFormatDescriptionGetDimensions(description)
            if Int(size.width) != width || Int(size.height) != height { print("RoomRecorder: frames \(size.width)×\(size.height), format said \(width)×\(height)") }
            width = Int(size.width); height = Int(size.height)
        }
        guard let input = currentInput ?? makeWriter(url, frameTime), input.isReadyForMoreMediaData, input.append(sampleBuffer) else { return }
        // matrix_float3x3, column-major, each column padded to 4 floats: fx = [0], fy = [5], cx = [8], cy = [9]
        var intrinsics: [Float]? = nil
        if let matrixData = CMGetAttachment(sampleBuffer, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil) as? Data,
           matrixData.count >= 48 {
            intrinsics = matrixData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        }
        let exif = CMGetAttachment(sampleBuffer, key: kCGImagePropertyExifDictionary, attachmentModeOut: nil) as? [String: Any]
        let exposure = exif?[kCGImagePropertyExifExposureTime as String] as? Double
        let iso = (exif?[kCGImagePropertyExifISOSpeedRatings as String] as? [NSNumber])?.first?.doubleValue
        let brightness = exif?[kCGImagePropertyExifBrightnessValue as String] as? Double
        let globalTone = (connection.inputPorts.first?.input as? AVCaptureDeviceInput)?.device.isGlobalToneMappingEnabled
        frameWritten(.init(i: 0, t: frameTime.seconds, fx: intrinsics?[0], fy: intrinsics?[5], cx: intrinsics?[8], cy: intrinsics?[9],
                           exposure: exposure, iso: iso, brightness: brightness, globalTone: globalTone))
        if let exposure { checkLock(exposure, frameTime.seconds) }
    }

    /// Common steps after writing a frame: frame list, timer, hint and vibration on blur.
    /// `frame.i` is ignored: the frame gets the next index in the list.
    private func frameWritten(_ frame: RecordingInfo.Frame) {
        guard let t = frame.t else { return }                                 // always set (captureOutput)
        let (frameCount, startTime, peakRotationRate) = lock.withLock { () -> (Int, Double, Double) in
            if firstFrameTime == nil { firstFrameTime = t }
            var indexed = frame; indexed.i = frames.count; frames.append(indexed)
            return (frames.count, firstFrameTime!, peakRate)
        }
        // UI updates at most twice a second
        guard t - lastUIUpdate > 0.5 else { return }
        lastUIUpdate = t
        lock.withLock { peakRate = 0 }
        let seconds = Int(t - startTime)
        let focalLength = frame.fx ?? Double(Float(width) * 0.45)                              // estimate when intrinsics are missing
        let blur = peakRotationRate * settings.exposure * focalLength                          // rotation · exposure time · focal length [px]
        let buzz = blur > Self.maxBlur && t - lastBuzz > 1.0
        if buzz { lastBuzz = t }
        DispatchQueue.main.async {
            self.clock = String(format: "%d:%02d", seconds / 60, seconds % 60)
            if buzz { self.haptic.notificationOccurred(.warning) }
            let newHint: String
            if blur > Self.maxBlur {
                newHint = "Slower, please: the picture is getting blurry."
            } else if frameCount > 0 {
                newHint = "Walk slowly along the walls."
            } else {
                newHint = self.hint
            }
            if newHint != self.hint { self.hint = newHint }
        }
    }

    /// Appends one depth frame to depth.bin (layout: DepthFile in shared/).
    func depthDataOutput(_ output: AVCaptureDepthDataOutput, didOutput depthData: AVDepthData, timestamp: CMTime, connection: AVCaptureConnection) {
        guard lock.withLock({ recording && depthFile != nil }) else { return }
        let depth16 = depthData.depthDataType == kCVPixelFormatType_DepthFloat16
            ? depthData : depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat16)
        let depthMap = depth16.depthDataMap
        CVPixelBufferLockBaseAddress(depthMap, .readOnly); defer { CVPixelBufferUnlockBaseAddress(depthMap, .readOnly) }
        let w = CVPixelBufferGetWidth(depthMap), h = CVPixelBufferGetHeight(depthMap), bytesPerRow = CVPixelBufferGetBytesPerRow(depthMap)
        guard let base = CVPixelBufferGetBaseAddress(depthMap) else { return }
        var record = Data(capacity: DepthFile.frameSize(width: w, height: h))
        let calibration = depth16.cameraCalibrationData.map {                // 3×3 matrix + reference width, height
            ($0.intrinsicMatrix, Float($0.intrinsicMatrixReferenceDimensions.width), Float($0.intrinsicMatrixReferenceDimensions.height))
        }
        DepthFile.appendFrameHeader(to: &record, t: timestamp.seconds, width: w, height: h, calibration: calibration)
        // copy row by row: rows in the pixel buffer may be padded (bytesPerRow > w * 2)
        for y in 0..<h { record.append(Data(bytes: base.advanced(by: y * bytesPerRow), count: w * 2)) }
        lock.withLock {
            guard let depthFile else { return }
            do { try depthFile.write(contentsOf: record); depthCount += 1 } catch {
                // stop recording depth: depth.bin keeps the frames written so far, matching depthFrames
                print("RoomRecorder: could not write \(DepthFile.fileName), depth recording stopped: \(error)")
                try? depthFile.close(); self.depthFile = nil
            }
        }
    }
}
