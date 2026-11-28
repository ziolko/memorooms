// Splat preview in the window: rendered with the training path (LiveRender) directly into the MTKView texture when the camera changes (at most 60 times/s).
// Starts from the pose of the recording's first frame (metadata in the splat file, Library.swift; places from older versions: session/index.json); world y up, camera
// as in OpenCV (x right, y down, z forward). Splats from other programs (without metadata) are not opened (AppModel.open).
// Controls: drag - look around, W S / scroll wheel - forward and back horizontally (view direction without pitch), A D - sideways, Q E - down
// and up in the world (always vertical; smooth while held; Shift is faster), Space - walk /
// fly (no jump; G does nothing). Speed from the slider in the bar, saved in <place>/viewer.json. Walking (default, Walk.swift): horizontal movement, camera at
// eye height above the ground, over steps up to 0.25 m, only an obstacle at eye height blocks (after 0.6 s a bubble says you can go through it
// by flying - Space; anyone standing inside one, e.g. after flying through a wall, gets out without collision); flying: no collision.
import AppKit
import MetalKit
import SwiftUI

@MainActor final class PreviewModel: ObservableObject {
    var info = ""                                                           // diagnostics (frame time)
    @Published var loading = false
    @Published var failed = false
    var model: Gaussians? = nil
    @Published var live: LiveRender? = nil
    var path: String? = nil
    var settingsDir: URL? = nil
    var poses = [[Double]]()                                                  // camera-to-world 4×4, row-major (starting pose)
    private var means = [Float](), opacities = [Float](), logScales = [Float]()   // gaussian data on the CPU (walking grid)
    var recordingFocal = 0.0, recordingWidth = 1.0                            // recording focal length (pixels of a texture of width recordingWidth)
    var C: [Double] = [0, 0, 0], yaw = 0.0, pitch = 0.0                       // camera position (world), view direction angles
    // movement (occupancy grid, Walker): walking - feet on the ground, Q crouches (the eyes go lower, down to CROUCH_MIN of their
    // height, and stay there while walking), E stands up and then lifts off; flying (E up, Q down) - obstacles still block, the ceiling
    // stops, touching the ground with Q lands (walking again); throughWalls - ghost mode (Space): moving freely, no walking, no collisions
    @Published var walking = true
    @Published var throughWalls = false
    /// Bubble in the middle for 3 s: how to go through a wall (and back), what B did; its symbol says what it is about.
    struct Bubble: Equatable { var text: String; var symbol = "space" }
    @Published var flyHint: Bubble? = nil
    private var flyHintTask: Task<Void, Never>? = nil
    @Published var speed = 1.0                                                // multiple of BASE_SPEED (Shift ×3); speed menu, saved in <place>/viewer.json
    var walker: Walker? = nil
    var feet = 0.0, feetTarget = 0.0, eyeHeight = Walker.EYE                  // feet: current (smoothed) and target (ground)
    var crouch = 0.0                                                          // walking: how much lower than eyeHeight the eyes are (Q)
    static let CROUCH_MIN = 0.3                                               // crouching: the eyes no lower than this share of eyeHeight
    /// Eye height above the feet while walking.
    var walkingEye: Double { eyeHeight - crouch }
    private let loadQueue = DispatchQueue(label: "preview")
    private var needsRender = false, infoTime = Date.distantPast, snapshotTaken = false
    private var settleFrames = 0                                              // frames still to draw after the view appears or shows again

    func load(_ place: Place) {
        let splatPath = place.splat
        guard splatPath != path, !loading else { return }
        loading = true; live = nil; settingsDir = place.dir
        if !FileManager.default.fileExists(atPath: place.thumb.path) {        // no thumbnail (foreign splat): first preview view
            try? FileManager.default.createDirectory(at: place.dir, withIntermediateDirectories: true); thumbnailPath = place.thumb.path
        }
        let dir = place.dir.path
        loadQueue.async {
            var oldCameras = [[Double]]()                                      // old places without metadata: cameras for eye height
            let gaussians = try? Gaussians.load(splatPath)
            var renderer: LiveRender? = nil
            if let gaussians { renderer = try? LiveRender(gaussians) }
            // starting pose, focal length, recording cameras: from the splat's metadata; old places - from the folder's session/index.json
            var meta = Library.readHeaderMeta(splatPath)
            if meta.start == nil, let indexData = try? Data(contentsOf: URL(fileURLWithPath: PlaceFiles(dir).sessionIndex)),
               let index = try? JSONDecoder().decode(Session.Index.self, from: indexData), let firstImage = index.images.first {
                meta.start = Array(firstImage.c2w.prefix(12))
                meta.fov = index.K[0] / Double(index.tex[0])
                oldCameras = index.images.map { $0.c2w }
            }
            let hostMeans = gaussians?.meansHost() ?? []
            let eye = meta.eye, hostOpacities = gaussians?.opacHost() ?? [], hostLogScales = gaussians?.lsHost() ?? []
            DispatchQueue.main.async {
                self.loading = false
                guard let gaussians, let renderer else { self.failed = true; return }
                self.model = gaussians; self.live = renderer; self.path = splatPath
                self.means = hostMeans; self.opacities = hostOpacities; self.logScales = hostLogScales
                self.poses = meta.start.map { start in [start + [0, 0, 0, 1]] } ?? []
                self.recordingCameras = oldCameras; self.savedEye = eye
                self.recordingFocal = meta.fov ?? 0.6; self.recordingWidth = 1
                self.loadSettings()
                self.buildWalker()
                self.toStart()
            }
        }
    }
    var recordingCameras = [[Double]](), savedEye: Double? = nil, thumbnailPath: String? = nil

    /// Walking grid from the gaussians; eye height from metadata (eye), old places - from the recording cameras.
    func buildWalker() {
        let newWalker = Walker(means: means, opac: opacities, ls: logScales)
        if let savedEye {
            newWalker.unit = min(2.5, max(0.25, savedEye / Walker.EYE)); eyeHeight = newWalker.eye
        } else {
            eyeHeight = newWalker.calibrate(poses: recordingCameras)
        }
        walker = newWalker
    }

    /// Camera at the pose of the recording's first frame (preview start).
    func toStart() {
        guard let c2w = poses.first else { C = [0, 0, 0]; yaw = 0; pitch = 0; render(); return }
        C = [c2w[3], c2w[7], c2w[11]]
        let forward = [c2w[2], c2w[6], c2w[10]]                              // camera z axis
        yaw = atan2(forward[0], forward[2]); pitch = asin(max(-1, min(1, forward[1])))
        snap(); render()
    }

    /// Walking: feet on the ground under the camera (or on the global floor), camera at eye height.
    func snap() {
        guard walking, let walker else { return }
        feetTarget = walker.feet(under: C); feet = feetTarget; C[1] = feet + walkingEye
    }
    /// Space: ghost mode on - moving freely everywhere (no walking, no collisions) / off - walking when the ground is right below the
    /// feet, otherwise flying where you are.
    /// B: automatic white balance and exposure (from the current view, like a camera's) on / off.
    func toggleAutoAdjust() {
        guard let live else { return }
        live.autoAdjust.toggle(); render()
        showFlyHint(live.autoAdjust ? "Automatic white balance and exposure on (B: off)" : "Automatic white balance and exposure off (B: on)",
                    symbol: "circle.lefthalf.filled")
    }

    func toggleThroughWalls() {
        let fromWall = !throughWalls && (flyHint?.text == Self.WALL_HINT || flyHint?.text == Self.FLOOR_HINT)   // went through after the obstacle bubble: how to go back
        throughWalls.toggle()
        if throughWalls { walking = false; crouch = 0 } else { landIfNear() }
        render()
        if fromWall { showFlyHint("Press Space again to stop going through walls") } else { flyHintTask?.cancel(); flyHint = nil }
    }

    /// Walking when there's ground within a step below (or above) the feet.
    private func landIfNear() {
        guard let walker else { return }
        let f = C[1] - eyeHeight
        if let g = walker.support(x: C[0], z: C[2], yLo: f - walker.step, yHi: f + walker.step) { walking = true; feet = f; feetTarget = g; startMoveTimer() }
    }

    /// Memory preview settings (<folder>/viewer.json): speed.
    var settingsURL: URL? { settingsDir?.appendingPathComponent("viewer.json") }
    /// The memory renamed while open: its settings where its state folder is now (a copy's moves with its name).
    func follow(_ place: Place) { settingsDir = place.dir }
    func loadSettings() {
        guard let url = settingsURL, let data = try? Data(contentsOf: url),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return }
        if let savedSpeed = json["speed"] as? Double { speed = min(2, max(0.25, savedSpeed)) }   // within the menu's range (it once went to 3)
    }
    func saveSettings() {
        guard let url = settingsURL else { return }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? JSONSerialization.data(withJSONObject: ["speed": speed]).write(to: url)
    }

    func look(_ dx: Double, _ dy: Double) { yaw -= dx * 0.005; pitch = max(-1.5, min(1.5, pitch - dy * 0.005)); render() }

    // smooth keyboard movement: pressed keys -> target velocity (m/s, 3× with Shift), velocity approaches it exponentially (acceleration
    // and braking ~0.1 s), position from velocity and the real time between ticks (120 Hz); only the latest view is rendered
    var heldKeys = Set<Character>(), fast = false
    private var velocity = [0.0, 0.0, 0.0], moveTimer: Timer? = nil, lastTick = Date()   // velocity: (forward, side, up)
    static let RAMP = 0.1
    static let BASE_SPEED = 2.0                                               // world units/s at the 1× speed setting
    static let WALL_HINT = "Something's in the way. Press Space to go through it"
    static let FLOOR_HINT = "You're on the ground. Press Space to go through the floor"
    static let BLOCKED_HINT = 0.6                                             // s of blocked movement after which the “Space to go through” bubble appears
    private var blockedSince: Date? = nil, lastBlocked = Date.distantPast

    func press(_ key: Character, down: Bool, shift: Bool) {
        if down { heldKeys.insert(key) } else { heldKeys.remove(key) }
        fast = shift
        if !heldKeys.isEmpty { startMoveTimer() }
    }
    private func showFlyHint(_ text: String, symbol: String = "space") {
        flyHintTask?.cancel()
        let bubble = Bubble(text: text, symbol: symbol)
        if flyHint != bubble { flyHint = bubble }
        flyHintTask = Task { try? await Task.sleep(for: .seconds(3)); if !Task.isCancelled { flyHint = nil } }
    }
    func releaseAll() { heldKeys.removeAll() }
    private func startMoveTimer() {
        guard moveTimer == nil else { return }
        lastTick = Date()
        let timer = Timer(timeInterval: 1.0 / 120, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.stepMove() } }
        RunLoop.main.add(timer, forMode: .common)                                 // also while dragging the mouse (event tracking mode)
        moveTimer = timer
    }

    private func stepMove() {
        let now = Date(), dt = min(now.timeIntervalSince(lastTick), 0.1); lastTick = now
        /// +1 when only the positive key is held, -1 when only the negative one, otherwise 0.
        func axis(_ positive: Character, _ negative: Character) -> Double {
            (heldKeys.contains(positive) ? 1 : 0) - (heldKeys.contains(negative) ? 1 : 0)
        }
        let s = Self.BASE_SPEED * speed * (fast ? 3 : 1)
        let target = [axis("w", "s") * s, axis("d", "a") * s, axis("e", "q") * s]
        let blend = 1 - exp(-dt / Self.RAMP)
        for i in 0..<3 { velocity[i] += (target[i] - velocity[i]) * blend }
        let settling = walking && abs(feetTarget - feet) > 0.001
        if heldKeys.isEmpty && velocity.allSatisfy({ abs($0) < 0.01 }) && !settling {   // stopped: no more ticks until a key is pressed
            velocity = [0, 0, 0]; moveTimer?.invalidate(); moveTimer = nil; return
        }
        move(fwd: velocity[0] * dt, side: velocity[1] * dt, up: velocity[2] * dt)
        if walking {
            feet += (feetTarget - feet) * (1 - exp(-dt / 0.15))                 // feet approach the ground (~0.15 s): steps without jerks
            C[1] = feet + walkingEye; render()
        }
    }

    /// W S and A D always horizontal (view direction without head pitch), Q E always vertical in the world - regardless of the viewer's rotation.
    func move(fwd: Double, side: Double = 0, up: Double = 0) {
        let (_, right) = axes()
        let dx = sin(yaw) * fwd + right[0] * side, dz = cos(yaw) * fwd + right[2] * side
        guard let walker else { C[0] += dx; C[2] += dz; C[1] += up; render(); return }
        if walking && up < 0 {                                                 // Q on the ground: crouch; at the lowest the floor stops it
            let lowest = eyeHeight * (1 - Self.CROUCH_MIN)
            if crouch >= lowest { showFlyHint(Self.FLOOR_HINT) }
            crouch = min(lowest, crouch - up)
        }
        if walking && up > 0 {                                                 // E: stand up first, then off the ground
            if crouch > 0 { crouch = max(0, crouch - up) } else { walking = false; feet = C[1] - eyeHeight }
        }
        if walking { walk(walker, dx, dz) } else { fly(walker, dx, dz, up) }
        render()
    }

    /// Walking: feet on the ground (steps up and down, falling off edges), the head blocked by obstacles.
    private func walk(_ walker: Walker, _ dx: Double, _ dz: Double) {
        if walker.body(x: C[0], z: C[2], feet: feetTarget) >= Walker.BLOCK {   // head inside an obstacle (e.g. after going through walls): exit
            C[0] += dx; C[2] += dz; return                                     // without collision, feet unchanged (no ground inside a wall)
        }
        guard dx != 0 || dz != 0 else { return }
        var best: (dx: Double, dz: Double, feet: Double)? = nil                // first possible step: straight or sliding along one axis
        for (ex, ez) in [(dx, dz), (dx, 0), (0, dz)] where best == nil && (ex != 0 || ez != 0) {
            if let newFeet = walker.tryStep(x: C[0] + ex, z: C[2] + ez, feet: feetTarget) { best = (ex, ez, newFeet) }
        }
        noteProgress(best.map { ($0.dx, $0.dz) }, dx, dz)
        if let best { C[0] += best.dx; C[2] += best.dz; feetTarget = best.feet }
    }

    /// Flying: the body at its height blocks sideways (sliding along one axis), the ceiling stops going up, and going down onto the
    /// ground (or the global floor) lands - walking again. Ghost mode: none of it.
    private func fly(_ walker: Walker, _ dx: Double, _ dz: Double, _ up: Double) {
        var f = C[1] - eyeHeight
        if throughWalls || walker.body(x: C[0], z: C[2], feet: f) >= Walker.BLOCK {   // or inside an obstacle: out without collision
            C[0] += dx; C[2] += dz; C[1] += up; return
        }
        if dx != 0 || dz != 0 {
            var best: (Double, Double)? = nil
            for (ex, ez) in [(dx, dz), (dx, 0), (0, dz)] where best == nil && (ex != 0 || ez != 0) {
                if walker.body(x: C[0] + ex, z: C[2] + ez, feet: f) < Walker.BLOCK { best = (ex, ez) }
            }
            noteProgress(best, dx, dz)
            if let best { C[0] += best.0; C[2] += best.1 }
        }
        if up > 0, walker.body(x: C[0], z: C[2], feet: f + up) < Walker.BLOCK { f += up }   // E: up to the ceiling
        if up < 0 {                                                            // Q: down until the feet touch something
            if let g = walker.support(x: C[0], z: C[2], yLo: f + up, yHi: f) ?? (f + up <= walker.floor ? walker.floor : nil) {
                f = g; walking = true; feet = g; feetTarget = g
            } else { f += up }
        }
        C[1] = f + eyeHeight
    }

    /// Blocked = progress in the intended direction below half (also sliding along a wall at a sharp angle); after BLOCKED_HINT s of such
    /// attempts a bubble says Space goes through; a pause in attempts longer than 0.3 s restarts the count.
    private func noteProgress(_ made: (Double, Double)?, _ dx: Double, _ dz: Double) {
        var progress = 0.0
        if let made { let along: Double = made.0 * dx + made.1 * dz, length2: Double = dx * dx + dz * dz; progress = along / length2 }
        let now = Date()
        if progress >= 0.5 { blockedSince = nil; return }
        if blockedSince == nil || now.timeIntervalSince(lastBlocked) > 0.3 { blockedSince = now }
        lastBlocked = now
        if now.timeIntervalSince(blockedSince!) >= Self.BLOCKED_HINT { showFlyHint(Self.WALL_HINT) }
    }

    /// Camera forward and right unit vectors (world) from yaw and pitch; right is always horizontal.
    private func axes() -> (forward: [Double], right: [Double]) {
        let forward = [cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw)]
        let right = [-forward[2], 0, forward[0]]                               // forward × (0, 1, 0)
        let length = max((right[0] * right[0] + right[2] * right[2]).squareRoot(), 1e-9)
        return (forward, right.map { $0 / length })
    }

    /// View needs refreshing (MTKView draws on the next screen frame).
    func render() { needsRender = true }
    /// After the view appears or its window shows again: draw the next SETTLE_FRAMES frames, not one. A view just put on screen (the
    /// preview opening by itself when a memory finishes) can count as visible before its Metal layer reaches the screen; a single frame
    /// presented then is lost, and with the camera still nothing would draw another - the view would stay black.
    func settle() { needsRender = true; settleFrames = Self.SETTLE_FRAMES }
    static let SETTLE_FRAMES = 30

    /// Screen frame: render if the camera changed (window texture, no CPU); resolution = view size in points.
    /// Not while the window is hidden (covered, minimized, display asleep): a frame presented then may never reach the screen, and with
    /// nothing changing afterwards the view would stay black. The pending frame is drawn once the window shows (MetalView.V asks again).
    func draw(_ view: MTKView) {
        guard needsRender, view.window?.occlusionState.contains(.visible) == true else { return }
        guard let renderer = live, let model, let drawable = view.currentDrawable else { return }
        needsRender = settleFrames > 0; settleFrames = max(settleFrames - 1, 0)
        // world-to-camera rotation R (rows: camera x = right, y = down, z = forward) and translation t = -R·C
        let (forward, right) = axes()
        let down = [forward[1] * right[2] - forward[2] * right[1],
                    forward[2] * right[0] - forward[0] * right[2],
                    forward[0] * right[1] - forward[1] * right[0]]           // camera y = z × x
        let rows = right + down + forward, C = self.C, tex = drawable.texture, W = tex.width, H = tex.height
        let R = rows.map { Float($0) }
        let t = (0..<3).map { i in Float(-(rows[3 * i] * C[0] + rows[3 * i + 1] * C[1] + rows[3 * i + 2] * C[2])) }
        let fx = Float(recordingFocal * Double(W) / recordingWidth), K: [Float] = [fx, fx, Float(W) / 2, Float(H) / 2]
        let t0 = Date()
        let snapshotPath = snapshotTaken ? nil : ProcessInfo.processInfo.environment["MEMOROOMS_SNAPSHOT"] ?? thumbnailPath   // first frame only
        let visible = (try? renderer.render(R: R, t: t, K: K, into: tex) { commandBuffer in
            if let snapshotPath { snapshotTaken = true; snapshotTexture(tex, commandBuffer, snapshotPath) }
            commandBuffer.present(drawable)
        }) ?? 0
        let ms = Date().timeIntervalSince(t0) * 1000
        if renderer.adjustAdapting { needsRender = true }                        // white balance / exposure still moving to the view's
        if Date().timeIntervalSince(infoTime) > 0.25 || !needsRender {
            infoTime = Date()
            info = String(format: "%d gaussians (%d visible) · %d×%d · %.1f ms", model.n, visible, W, H, ms)
        }
    }
}

extension PreviewModel {
    static let PREVIEW_W = 1200, PREVIEW_H = 630                              // link previews' usual size (Open Graph)

    /// The picture for a shared link's preview: what a visitor sees first - the start pose, standing (walking eye height), white balance
    /// and exposure for that view - as a JPEG, PREVIEW_W × PREVIEW_H; drawn off screen, the window's view and its state untouched.
    /// nil before the memory is open.
    func linkPreview() async -> Data? {
        guard let live, let start = poses.first else { return nil }
        var C = [start[3], start[7], start[11]]
        let forward = [start[2], start[6], start[10]]
        if let walker { C[1] = walker.feet(under: C) + eyeHeight }
        let yaw = atan2(forward[0], forward[2]), pitch = asin(max(-1, min(1, forward[1])))
        let f = [cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw)]
        let r0 = [-f[2], 0, f[0]], rl = max((r0[0] * r0[0] + r0[2] * r0[2]).squareRoot(), 1e-9), right = r0.map { $0 / rl }
        let down = [f[1] * right[2] - f[2] * right[1], f[2] * right[0] - f[0] * right[2], f[0] * right[1] - f[1] * right[0]]
        let rows = right + down + f, W = Self.PREVIEW_W, H = Self.PREVIEW_H
        let R = rows.map { Float($0) }
        let t = (0..<3).map { i in Float(-(rows[3 * i] * C[0] + rows[3 * i + 1] * C[1] + rows[3 * i + 2] * C[2])) }
        let fx = Float(recordingFocal * Double(W) / recordingWidth), K: [Float] = [fx, fx, Float(W) / 2, Float(H) / 2]
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: W, height: H, mipmapped: false)
        descriptor.usage = [.shaderWrite, .shaderRead]; descriptor.storageMode = .shared
        guard let tex = GPU.shared.dev.makeTexture(descriptor: descriptor) else { return nil }
        // the completion handler goes on the command buffer before render commits it (Metal refuses one added later)
        let drawn = await withCheckedContinuation { (done: CheckedContinuation<Bool, Never>) in
            let started = (try? live.render(R: R, t: t, K: K, into: tex, still: true) { buffer in
                buffer.addCompletedHandler { finished in done.resume(returning: finished.status == .completed) }
            }) != nil
            if !started { done.resume(returning: false) }
        }
        guard drawn else { return nil }
        var pixels = [UInt8](repeating: 0, count: W * H * 4)
        tex.getBytes(&pixels, bytesPerRow: W * 4, from: MTLRegionMake2D(0, 0, W, H), mipmapLevel: 0)
        return pixels.withUnsafeMutableBytes { raw -> Data? in
            guard let ctx = CGContext(data: raw.baseAddress, width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue),   // BGRA
                  let image = ctx.makeImage() else { return nil }
            let out = NSMutableData()
            guard let destination = CGImageDestinationCreateWithData(out, "public.jpeg" as CFString, 1, nil) else { return nil }
            CGImageDestinationAddImage(destination, image, [kCGImageDestinationLossyCompressionQuality: 0.82] as CFDictionary)
            return CGImageDestinationFinalize(destination) ? out as Data : nil
        }
    }
}

/// Dumps the window texture to PNG after the command buffer completes (diagnostics: MEMOROOMS_SNAPSHOT=<file>).
func snapshotTexture(_ tex: MTLTexture, _ commandBuffer: MTLCommandBuffer, _ path: String) {
    let W = tex.width, H = tex.height, buffer = GPU.shared.zeros(W * H * 4), blit = commandBuffer.makeBlitCommandEncoder()!
    blit.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: W, height: H, depth: 1),
              to: buffer, destinationOffset: 0, destinationBytesPerRow: W * 4, destinationBytesPerImage: W * H * 4)
    blit.endEncoding()
    commandBuffer.addCompletedHandler { _ in
        let ctx = CGContext(data: buffer.contents(), width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)   // BGRA
        if let image = ctx?.makeImage(), let url = CFURLCreateWithFileSystemPath(nil, path as CFString, .cfurlposixPathStyle, false),
           let destination = CGImageDestinationCreateWithURL(url, "public.png" as CFString, 1, nil) {
            CGImageDestinationAddImage(destination, image, nil); CGImageDestinationFinalize(destination)
        }
    }
}

/// Metal preview view: draws in step with the display (up to 60 times/s), texture at the view size in points, sRGB colors.
struct MetalView: NSViewRepresentable {
    let preview: PreviewModel
    final class V: MTKView {
        override func setFrameSize(_ size: NSSize) {
            super.setFrameSize(size)
            drawableSize = CGSize(width: max(16, size.width.rounded()), height: max(16, size.height.rounded()))   // 1 pixel per point
            (delegate as? Coord)?.preview.render()
        }
        /// The view draws only when the camera changes, so whatever can drop the frame on screen asks for a new one: the window showing
        /// again (uncovered, unminimized, another screen), the app coming forward, the display waking.
        private var observers = [(NotificationCenter, NSObjectProtocol)]()
        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            for (center, token) in observers { center.removeObserver(token) }
            observers = []
            guard let window else { return }
            let redraw: @Sendable (Notification) -> Void = { [weak self] _ in MainActor.assumeIsolated { (self?.delegate as? Coord)?.preview.settle() } }
            func observe(_ center: NotificationCenter, _ name: Notification.Name, _ object: Any?) {
                observers.append((center, center.addObserver(forName: name, object: object, queue: .main, using: redraw)))
            }
            observe(.default, NSWindow.didChangeOcclusionStateNotification, window)
            observe(.default, NSWindow.didChangeScreenNotification, window)
            observe(.default, NSApplication.didBecomeActiveNotification, nil)
            observe(NSWorkspace.shared.notificationCenter, NSWorkspace.screensDidWakeNotification, nil)
            (delegate as? Coord)?.preview.settle()
        }
    }
    final class Coord: NSObject, MTKViewDelegate {
        let preview: PreviewModel
        init(_ preview: PreviewModel) { self.preview = preview }
        func mtkView(_ v: MTKView, drawableSizeWillChange s: CGSize) { MainActor.assumeIsolated { preview.render() } }
        func draw(in v: MTKView) { MainActor.assumeIsolated { autoreleasepool { preview.draw(v) } } }
    }
    func makeCoordinator() -> Coord { Coord(preview) }
    func makeNSView(context: Context) -> V {
        let v = V(frame: .zero, device: GPU.shared.dev)
        v.colorPixelFormat = .bgra8Unorm; v.framebufferOnly = false; v.autoResizeDrawable = false
        v.preferredFramesPerSecond = 60; v.clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        (v.layer as? CAMetalLayer)?.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        v.delegate = context.coordinator
        return v
    }
    func updateNSView(_ v: V, context: Context) {}
}

/// Walk through a finished place: full screen, top bar (back, name, share, show file), a controls hint that disappears after a moment.
struct PlaceViewer: View {
    let place: Place
    let onBack: () -> Void
    @EnvironmentObject var app: AppModel
    @StateObject var preview = PreviewModel()
    @State var lastDrag: CGPoint? = nil
    @State var hint = true
    @State var lensSeen = false
    @State var editingName = false                                            // the name in the bar: click (a pencil on hover) to rename
    @State var newName = ""
    @State var nameHover = false
    @FocusState var nameFocused: Bool
    var body: some View {
        ZStack {
            Color.black
            if preview.live != nil { MetalView(preview: preview) }
            else if preview.failed { Text("This memory couldn't be opened.").foregroundStyle(.white.opacity(0.7)) }
            else { ProgressView("Opening your memory…").tint(.white).foregroundStyle(.white.opacity(0.8)) }
        }
        .contentShape(Rectangle())
        .gesture(DragGesture(minimumDistance: 0)
            .onChanged { drag in
                if let lastDrag { preview.look(drag.location.x - lastDrag.x, drag.location.y - lastDrag.y) }
                lastDrag = drag.location; hideHint()
            }
            .onEnded { _ in lastDrag = nil })
        .background(InputCatcher(preview: preview, onInput: hideHint))
        .overlay(alignment: .top) {
            HStack(spacing: 12) {
                BackToMemories { onBack() }
                Spacer()
                if preview.throughWalls {                                     // only while collisions are off (Space); clicking turns them back on
                    Button { preview.toggleThroughWalls() } label: { Label { Text("Ghost mode") } icon: { GhostIcon() } }
                        .help("Going through walls, ceilings and floors. Space or click: they stop you again")
                }
                Menu {                                                        // speed (saved in the place's viewer.json)
                    ForEach([0.25, 0.5, 0.75, 1, 1.5, 2], id: \.self) { s in
                        Button { preview.speed = s; preview.saveSettings() } label: {
                            if abs(preview.speed - s) < 0.01 { Label(Self.speedText(s), systemImage: "checkmark") } else { Text(Self.speedText(s)) }
                        }
                    }
                } label: { Label(Self.speedText(preview.speed), systemImage: "hare") }
                    .menuStyle(.borderlessButton).fixedSize().help("Moving speed")
                ShareButton(place: place, linkPreview: preview.linkPreview)   // a link to it for a web browser (ShareView.swift)
                    .id(place.id)                                             // renamed: its model for the file at the new path
                Button { place.showInFinder() } label: { Label("Show in Finder", systemImage: "folder") }
            }
            .overlay { name }                                                 // in the middle of the window, not of the free space: it stays put
            .padding(.horizontal, 16).padding(.top, 34).padding(.bottom, 10)
            .background(LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom))
            .foregroundStyle(.white).buttonStyle(.borderless)
        }
        .overlay(alignment: .top) {
            VStack(spacing: 10) {
                if place.remaking { RebuildBanner(place: place) }               // recordings added since this version was made
                if place.narrowLens && !lensSeen {                            // lens notice (video not shot at 0.5×), dismissible
                    HStack(spacing: 10) {
                        Image(systemName: "camera.aperture").foregroundStyle(.orange)
                        Text(Place.narrowNote).font(.callout)
                        Button { lensSeen = true } label: { Image(systemName: "xmark") }.buttonStyle(.borderless)
                    }
                    .padding(.horizontal, 16).padding(.vertical, 10).background(.ultraThinMaterial, in: Capsule())
                }
            }.padding(.top, 80)
        }
        .overlay {                                                            // controls, in the middle until the first drag or key (hideHint)
            if hint {
                SwiftUI.Grid(alignment: .leading, horizontalSpacing: 44, verticalSpacing: 30) {
                    GridRow {
                        HintItem(symbol: "hand.draw", text: "Drag to look around")
                        HintItem(symbol: "keyboard", text: "W A S D or arrows to walk")
                    }
                    GridRow {
                        HintItem(symbol: "space", text: "Space to go through walls")
                        HintItem(symbol: "arrow.up.and.down", text: "E / Q to go up or down")
                    }
                    GridRow {
                        HintItem(symbol: "shift", text: "Hold Shift to go faster")
                    }
                }
                .padding(.horizontal, 52).padding(.vertical, 44)
                .glassEffect(.regular, in: .rect(cornerRadius: 36))
                .allowsHitTesting(false).transition(.opacity.combined(with: .scale(scale: 0.96)))
            }
        }
        .overlay {                                                            // blocked by a wall: how to go through it - in the middle, like the controls
            if !hint, let flyHint = preview.flyHint {
                HintItem(symbol: flyHint.symbol, text: flyHint.text)
                    .padding(.horizontal, 52).padding(.vertical, 36)
                    .glassEffect(.regular, in: .rect(cornerRadius: 36))
                    .transition(.opacity.combined(with: .scale(scale: 0.96))).allowsHitTesting(false)
            }
        }
        .animation(.easeOut(duration: 0.2), value: preview.flyHint)
        .onAppear { preview.load(place) }
        .onChange(of: place.dir) { preview.follow(place) }
        .environment(\.colorScheme, .dark)
    }
    /// The memory's name in the bar (when “Ghost mode” comes and goes it stays put); a click - a pencil beside it on hover - edits it in
    /// place (focused at once): Return or clicking elsewhere renames (AppModel.rename, like the home screen's Rename…), Escape keeps the old name.
    @ViewBuilder var name: some View {
        if editingName {
            TextField("Name", text: $newName)
                .textFieldStyle(.plain).font(.headline).multilineTextAlignment(.center).frame(width: 300)
                .padding(.horizontal, 8).padding(.vertical, 3).background(.white.opacity(0.14), in: RoundedRectangle(cornerRadius: 6))
                .focused($nameFocused)
                .onSubmit { finishRename(save: true) }
                .onExitCommand { finishRename(save: false) }
                .onChange(of: nameFocused) { if !nameFocused { finishRename(save: true) } }
                .onAppear { preview.releaseAll(); DispatchQueue.main.async { nameFocused = true } }   // once it is in the window
        } else {
            Button { newName = place.title; editingName = true } label: {
                // the pencil on the right, a hidden one on the left: the name stays centered, the pencil is part of the button
                HStack(spacing: 6) {
                    Image(systemName: "pencil").font(.subheadline).hidden()
                    Text(place.title).font(.headline).lineLimit(1).truncationMode(.middle)
                    Image(systemName: "pencil").font(.subheadline).opacity(nameHover ? 0.8 : 0)
                }.contentShape(Rectangle())
            }
            .buttonStyle(.plain).frame(maxWidth: 400).onHover { nameHover = $0 }.help("Rename")
        }
    }
    func finishRename(save: Bool) {
        guard editingName else { return }
        editingName = false; nameHover = false
        if save { app.rename(place, to: newName) }
    }
    /// Speed in the menu: 1× = 1 world unit per second (×3 with Shift).
    static func speedText(_ s: Double) -> String { (s == s.rounded() ? String(format: "%.0f", s) : String(format: "%g", s)) + "×" }
    func hideHint() { if hint { withAnimation(.easeOut(duration: 0.6)) { hint = false } } }
}

struct HintItem: View {
    let symbol: String, text: String
    var body: some View {
        HStack(spacing: 16) {
            Image(systemName: symbol).font(.system(size: 34, weight: .regular)).frame(width: 48)
            Text(text).font(.system(size: 24, weight: .medium))
        }.foregroundStyle(.primary)
    }
}

/// Keyboard, Shift and scroll wheel from the window's event monitor (not via SwiftUI focus: Shift doesn't produce a key event, and a mouse
/// click took away focus and stopped walking). W S A D Q E - movement (with repeats), Shift - flagsChanged, Space - through walls on / off,
/// all keys released when the app is deactivated.
struct InputCatcher: NSViewRepresentable {
    let preview: PreviewModel
    let onInput: () -> Void
    final class V: NSView {
        var preview: PreviewModel?, onInput: (() -> Void)?
        var monitors = [Any](), releaseObservers = [Any]()
        override func viewDidMoveToWindow() {
            for monitor in monitors { NSEvent.removeMonitor(monitor) }; monitors = []
            for observer in releaseObservers { NotificationCenter.default.removeObserver(observer) }; releaseObservers = []
            guard window != nil else { return }
            // event handlers return nil when they consumed the event, otherwise the event (passed on)
            monitors.append(NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] event in
                guard let view = self, let window = view.window, event.window == window,
                      view.bounds.contains(view.convert(event.locationInWindow, from: nil)) else { return event }
                let scrollScale = event.hasPreciseScrollingDeltas ? 1.0 : 10.0           // mouse wheel: coarse steps
                let forward = Double(event.scrollingDeltaY) * scrollScale * 0.01
                MainActor.assumeIsolated { view.preview?.move(fwd: forward) }
                view.onInput?(); return nil
            }!)
            // a click anywhere but in the text being edited (the name) ends the editing - SwiftUI keeps the focus on a click elsewhere
            monitors.append(NSEvent.addLocalMonitorForEvents(matching: .leftMouseDown) { [weak self] event in
                guard let window = self?.window, event.window == window, let editor = window.firstResponder as? NSText else { return event }
                if let hit = window.contentView?.hitTest(event.locationInWindow), hit.isDescendant(of: editor) { return event }
                window.makeFirstResponder(nil); return event
            }!)
            monitors.append(NSEvent.addLocalMonitorForEvents(matching: .flagsChanged) { [weak self] event in
                guard let view = self, let window = view.window, event.window == window else { return event }
                MainActor.assumeIsolated { view.preview?.fast = event.modifierFlags.contains(.shift) }; return event
            }!)
            monitors.append(NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { [weak self] event in
                guard let view = self, let window = view.window, event.window == window, let preview = view.preview,
                      !event.modifierFlags.contains(.command), !(window.firstResponder is NSText) else { return event }
                let down = event.type == .keyDown, shift = event.modifierFlags.contains(.shift)
                // arrow keys act as W S A D (forward, back, step left, step right)
                let arrow: Character? = [126: "w", 125: "s", 123: "a", 124: "d"][event.keyCode]
                if let key = arrow ?? event.charactersIgnoringModifiers?.lowercased().first, "wsadqe".contains(key) {
                    MainActor.assumeIsolated { preview.press(key, down: down, shift: shift) }; view.onInput?(); return nil
                }
                guard down, !event.isARepeat else { return event }
                switch event.keyCode {
                case 49: MainActor.assumeIsolated { preview.toggleThroughWalls() }                       // Space: through walls on / off
                case 11: MainActor.assumeIsolated { preview.toggleAutoAdjust() }                         // B: automatic white balance and exposure on / off
                default: return event
                }
                view.onInput?(); return nil
            }!)
            // keys let go while something else gets them (another app, a menu - e.g. the speed menu -, a sheet): no key-up comes here,
            // so moving would go on - all keys released
            for (name, object) in [(NSApplication.didResignActiveNotification, nil), (NSMenu.didBeginTrackingNotification, nil),
                                   (NSWindow.didResignKeyNotification, window)] as [(Notification.Name, Any?)] {
                releaseObservers.append(NotificationCenter.default.addObserver(forName: name, object: object, queue: .main) { [weak self] _ in
                    MainActor.assumeIsolated { self?.preview?.releaseAll(); self?.preview?.fast = false }
                })
            }
        }
    }
    func makeNSView(context: Context) -> V { let v = V(); v.preview = preview; v.onInput = onInput; return v }
    func updateNSView(_ v: V, context: Context) { v.preview = preview; v.onInput = onInput }
}


/// On a memory with recordings added since its 3D was made (AppModel.combine): the old version stays viewable; this offers rebuilding
/// it from all its recordings (or shows that it's being rebuilt / waiting in the queue).
struct RebuildBanner: View {
    let place: Place
    @EnvironmentObject var app: AppModel
    @EnvironmentObject var job: Job

    var body: some View {
        let running = job.running && job.isFor(place), queued = app.isQueued(place)
        let started = FileManager.default.fileExists(atPath: place.files.runLog)
        HStack(spacing: 12) {
            Image(systemName: "plus.square.on.square").font(.title3).foregroundStyle(Color.accentColor)
            VStack(alignment: .leading, spacing: 2) {
                Text("New recordings added").font(.callout.weight(.semibold))
                Text(running ? "Rebuilding from all \(place.recordings.count) recordings…"
                     : queued ? "Rebuild waiting in the queue"
                     : "Rebuild to include them - this version stays until the new one is ready")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if running {
                Button("Show Progress") { app.screen = .working(place) }.buttonStyle(.bordered)
            } else if queued {
                Button("Remove from Queue") { app.dequeue(place) }.buttonStyle(.bordered)
            } else {
                Button { app.resume(place) } label: {
                    Label(job.running ? "Add to Queue" : started ? "Continue Rebuild" : "Rebuild", systemImage: job.running ? "text.badge.plus" : "arrow.triangle.2.circlepath")
                }.buttonStyle(.borderedProminent)
            }
        }
        .padding(.leading, 16).padding(.trailing, 8).padding(.vertical, 8).background(.ultraThinMaterial, in: Capsule())
    }
}

/// Ghost (SF Symbols has none): an outline like the other symbols in the bar (the hare), eyes and mouth as dots - in the text's color.
struct GhostIcon: View {
    var body: some View {
        ZStack {
            GhostShape(face: false).stroke(style: StrokeStyle(lineWidth: 1.0, lineJoin: .round))   // like the hare symbol's line
            GhostShape(face: true).fill()
        }.frame(width: 13, height: 15)
    }
}

struct GhostShape: Shape {
    var face: Bool                                                            // false: the outline, true: eyes and mouth
    func path(in r: CGRect) -> Path {
        var p = Path()
        let w = r.width, h = r.height, x = r.minX, y = r.minY
        func pt(_ u: Double, _ v: Double) -> CGPoint { CGPoint(x: x + u * w, y: y + v * h) }   // unit square -> rect
        if face {
            p.addEllipse(in: CGRect(origin: pt(0.3, 0.32), size: CGSize(width: 0.13 * w, height: 0.16 * h)))
            p.addEllipse(in: CGRect(origin: pt(0.57, 0.32), size: CGSize(width: 0.13 * w, height: 0.16 * h)))
            p.addEllipse(in: CGRect(origin: pt(0.45, 0.6), size: CGSize(width: 0.1 * w, height: 0.1 * h)))
            return p
        }
        // a sheet ghost: round head, sides flaring out a little, a hem of three uneven drapes
        p.move(to: pt(0.02, 0.92))
        p.addCurve(to: pt(0.5, 0.0), control1: pt(0.08, 0.55), control2: pt(0.05, 0.0))
        p.addCurve(to: pt(0.98, 0.92), control1: pt(0.95, 0.0), control2: pt(0.92, 0.55))
        p.addQuadCurve(to: pt(0.78, 0.86), control: pt(0.9, 1.02))
        p.addQuadCurve(to: pt(0.5, 0.94), control: pt(0.66, 1.06))
        p.addQuadCurve(to: pt(0.24, 0.86), control: pt(0.36, 1.0))
        p.addQuadCurve(to: pt(0.02, 0.92), control: pt(0.1, 1.04))
        p.closeSubpath()
        return p
    }
}
