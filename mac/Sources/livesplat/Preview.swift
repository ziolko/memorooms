// Splat preview in the window: rendered with the training path (LiveRender) directly into the MTKView texture when the camera changes (at most 60 times/s).
// Starts from the pose of the recording's first frame (metadata in the PLY header, Library.swift; old places: session/index.json); world y up, camera
// as in OpenCV (x right, y down, z forward). Splats from other programs (without metadata) are not opened (AppModel.open).
// Controls: drag - look around, W S / scroll wheel - forward and back horizontally (view direction without pitch), A D - sideways, Q E - down
// and up in the world (always vertical; smooth while held; Shift is faster), Space - walk /
// fly (2026-11-09: instead of jump; G does nothing). Speed from the slider in the bar, saved in <place>/viewer.json. Walking (default, Walk.swift): horizontal movement, camera at
// eye height above the ground, over steps up to 0.25 m, only an obstacle at eye height blocks (after 0.6 s a bubble says you can go through it
// by flying - Space; anyone standing inside one, e.g. after flying through a wall, gets out without collision); flying: as before, no collision.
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
    var poses = [[Double]]()
    private var means = [Float](), opacH = [Float](), lsH = [Float]()
    var fx0 = 0.0, w0 = 1.0                                                   // recording focal length (pixels of a texture of width w0)
    var C: [Double] = [0, 0, 0], yaw = 0.0, pitch = 0.0
    @Published var walking = true                                             // walking (occupancy grid) / flying
    @Published var flyHint: String? = nil                                     // bubble at the bottom center: how to switch to flying (Q / E, wall)
    private var flyHintTask: Task<Void, Never>? = nil
    @Published var speed = 1.0                                                // world units/s (Shift ×3); slider, saved in <place>/viewer.json
    var walker: Walker? = nil
    var feet = 0.0, feetT = 0.0, eyeH = Walker.EYE                            // feet: current (smoothed) and target (ground); eye height
    private let q = DispatchQueue(label: "preview")
    private var dirty = false, infoT = Date.distantPast, snapped = false

    func load(_ place: Place) {
        let p = place.splat
        guard p != path, !loading else { return }
        loading = true; live = nil; settingsDir = place.dir
        if !FileManager.default.fileExists(atPath: place.thumb.path) {        // no thumbnail (foreign splat): first preview view
            try? FileManager.default.createDirectory(at: place.dir, withIntermediateDirectories: true); thumbOut = place.thumb.path
        }
        let dir = place.dir.path
        q.async {
            var oldCams = [[Double]]()                                         // old places without metadata: cameras for eye height
            let m = try? Gaussians(ply: p)
            var lr: LiveRender? = nil
            if let m { lr = try? LiveRender(m) }
            // starting pose, focal length, recording cameras: from the PLY header; old places - from the folder's session/index.json
            var meta = Library.meta(p)
            if meta.start == nil, let d = try? Data(contentsOf: URL(fileURLWithPath: dir + "/session/index.json")),
               let idx = try? JSONDecoder().decode(Session.Index.self, from: d), let f = idx.images.first {
                meta.start = Array(f.c2w.prefix(12)); meta.fov = idx.K[0] / Double(idx.tex[0]); oldCams = idx.images.map { $0.c2w }
            }
            let mh = m?.meansHost() ?? []
            let eye = meta.eye, oh = m?.opacHost() ?? [], lh = m?.lsHost() ?? []
            DispatchQueue.main.async {
                self.loading = false
                guard let m, let lr else { self.failed = true; return }
                self.model = m; self.live = lr; self.path = p
                self.means = mh; self.opacH = oh; self.lsH = lh
                self.poses = meta.start.map { s in [s + [0, 0, 0, 1]] } ?? []
                self.cams = oldCams; self.savedEye = eye
                self.fx0 = meta.fov ?? 0.6; self.w0 = 1
                self.loadSettings()
                self.buildWalker()
                self.toStart()
            }
        }
    }
    var cams = [[Double]](), savedEye: Double? = nil, thumbOut: String? = nil

    /// Walking grid from the gaussians; eye height from metadata (eye), old places - from the recording cameras.
    func buildWalker() {
        let w = Walker(means: means, opac: opacH, ls: lsH)
        if let e = savedEye { w.unit = min(2.5, max(0.25, e / Walker.EYE)); eyeH = w.eye } else { eyeH = w.calibrate(poses: cams) }
        walker = w
    }

    /// Camera at the pose of the recording's first frame (preview start).
    func toStart() {
        guard let c = poses.first else { C = [0, 0, 0]; yaw = 0; pitch = 0; render(); return }
        C = [c[3], c[7], c[11]]
        let f = [c[2], c[6], c[10]]
        yaw = atan2(f[0], f[2]); pitch = asin(max(-1, min(1, f[1])))
        snap(); render()
    }

    /// Walking: feet on the ground under the camera (or on the global floor), camera at eye height.
    func snap() {
        guard walking, let w = walker else { return }
        feetT = w.feet(under: C); feet = feetT; C[1] = feet + eyeH
    }
    func toggleWalk() {
        let fromWall = walking && flyHint == Self.WALL_HINT                   // flying after the obstacle bubble: how to go back to walking
        walking.toggle(); snap(); render()
        if fromWall { showFlyHint("Press Space again to walk") } else { flyHintTask?.cancel(); flyHint = nil }
    }

    /// Memory preview settings (<folder>/viewer.json): speed.
    var settingsURL: URL? { settingsDir?.appendingPathComponent("viewer.json") }
    func loadSettings() {
        guard let u = settingsURL, let d = try? Data(contentsOf: u), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return }
        if let s = j["speed"] as? Double { speed = min(5, max(0.2, s)) }
    }
    func saveSettings() {
        guard let u = settingsURL else { return }
        try? FileManager.default.createDirectory(at: u.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? JSONSerialization.data(withJSONObject: ["speed": speed]).write(to: u)
    }

    func look(_ dx: Double, _ dy: Double) { yaw -= dx * 0.005; pitch = max(-1.5, min(1.5, pitch - dy * 0.005)); render() }

    // smooth keyboard movement: pressed keys -> target velocity (m/s, 3× with Shift), velocity approaches it exponentially (acceleration
    // and braking ~0.1 s), position from velocity and the real time between ticks (120 Hz); only the latest view is rendered
    var held = Set<Character>(), fast = false
    private var vel = [0.0, 0.0, 0.0], tick: Timer? = nil, lastT = Date()
    static let RAMP = 0.1
    static let WALL_HINT = "Something's in the way. Press Space to fly through it"
    static let BLOCKED_HINT = 0.6                                             // s of blocked walking after which the “Space to fly through” bubble appears
    private var blockedSince: Date? = nil, lastBlocked = Date.distantPast

    func press(_ c: Character, down: Bool, shift: Bool) {
        if down && walking && (c == "q" || c == "e") { showFlyHint("Press Space to fly up and down") }   // Q / E do nothing while walking
        if down { held.insert(c) } else { held.remove(c) }
        fast = shift
        if !held.isEmpty { startTick() }
    }
    private func showFlyHint(_ text: String) {
        flyHintTask?.cancel(); if flyHint != text { flyHint = text }
        flyHintTask = Task { try? await Task.sleep(for: .seconds(3)); if !Task.isCancelled { flyHint = nil } }
    }
    func releaseAll() { held.removeAll() }
    private func startTick() {
        guard tick == nil else { return }
        lastT = Date()
        let t = Timer(timeInterval: 1.0 / 120, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.stepMove() } }
        RunLoop.main.add(t, forMode: .common)                                     // also while dragging the mouse (event tracking mode)
        tick = t
    }

    private func stepMove() {
        let now = Date(), dt = min(now.timeIntervalSince(lastT), 0.1); lastT = now
        func ax(_ p: Character, _ n: Character) -> Double { (held.contains(p) ? 1 : 0) - (held.contains(n) ? 1 : 0) }
        let s = speed * (fast ? 3 : 1), target = [ax("w", "s") * s, ax("d", "a") * s, ax("e", "q") * s]
        let k = 1 - exp(-dt / Self.RAMP)
        for i in 0..<3 { vel[i] += (target[i] - vel[i]) * k }
        let settling = walking && abs(feetT - feet) > 0.001
        if held.isEmpty && vel.allSatisfy({ abs($0) < 0.01 }) && !settling { vel = [0, 0, 0]; tick?.invalidate(); tick = nil; return }
        move(fwd: vel[0] * dt, side: vel[1] * dt, up: vel[2] * dt)
        if walking {
            feet += (feetT - feet) * (1 - exp(-dt / 0.15))                       // feet approach the ground (~0.15 s): steps without jerks
            C[1] = feet + eyeH; render()
        }
    }

    /// W S and A D always horizontal (view direction without head pitch), Q E always vertical in the world - regardless of the viewer's rotation.
    func move(fwd: Double, side: Double = 0, up: Double = 0) {
        let (_, r) = axes()
        let dx = sin(yaw) * fwd + r[0] * side, dz = cos(yaw) * fwd + r[2] * side
        if walking, let w = walker, w.body(x: C[0], z: C[2], feet: feetT) >= Walker.BLOCK {   // head inside an obstacle (e.g. after flying): exit without collision,
            C[0] += dx; C[2] += dz; render(); return                                  // feet unchanged (there's no ground inside a wall)
        }
        if walking, let w = walker {                                              // with collision; a blocked step tries sliding along one axis
            guard dx != 0 || dz != 0 else { render(); return }
            var best: (Double, Double, Double)? = nil                              // step (ex, ez, new feet): straight or sliding along one axis
            for (ex, ez) in [(dx, dz), (dx, 0), (0, dz)] where best == nil && (ex != 0 || ez != 0) {
                if let nf = w.tryStep(x: C[0] + ex, z: C[2] + ez, feet: feetT) { best = (ex, ez, nf) }
            }
            // blocked = progress in the intended direction below half (also sliding along a wall at a sharp angle); after BLOCKED_HINT s
            // of such attempts a bubble says you go through the obstacle by flying; a pause in attempts longer than 0.3 s restarts the count
            var progress = 0.0
            if let b = best { let along: Double = b.0 * dx + b.1 * dz, len2: Double = dx * dx + dz * dz; progress = along / len2 }
            let now = Date()
            if progress >= 0.5 { blockedSince = nil }
            else {
                if blockedSince == nil || now.timeIntervalSince(lastBlocked) > 0.3 { blockedSince = now }
                lastBlocked = now
                if now.timeIntervalSince(blockedSince!) >= Self.BLOCKED_HINT { showFlyHint(Self.WALL_HINT) }
            }
            if let (ex, ez, nf) = best { C[0] += ex; C[2] += ez; feetT = nf }
            render(); return
        }
        C[0] += dx; C[2] += dz; C[1] += up; render()
    }

    private func axes() -> ([Double], [Double]) {
        let f = [cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw)]
        let rr = [-f[2], 0, f[0]], n = max((rr[0] * rr[0] + rr[2] * rr[2]).squareRoot(), 1e-9)   // f × (0, 1, 0)
        return (f, rr.map { $0 / n })
    }

    /// View needs refreshing (MTKView draws on the next screen frame).
    func render() { dirty = true }

    /// Screen frame: render if the camera changed (window texture, no CPU); resolution = view size in points.
    func draw(_ v: MTKView) {
        guard dirty, let lr = live, let m = model, let dr = v.currentDrawable else { return }
        dirty = false
        let (f, r) = axes(), d = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]]   // camera y = z × x
        let Rr = r + d + f, C = self.C, tex = dr.texture, W = tex.width, H = tex.height
        let R = Rr.map { Float($0) }, t = (0..<3).map { i in Float(-(Rr[3 * i] * C[0] + Rr[3 * i + 1] * C[1] + Rr[3 * i + 2] * C[2])) }
        let fx = Float(fx0 * Double(W) / w0), K: [Float] = [fx, fx, Float(W) / 2, Float(H) / 2]
        let t0 = Date(), snap = snapped ? nil : ProcessInfo.processInfo.environment["LIVESPLAT_SNAPSHOT"] ?? thumbOut
        let ns = (try? lr.render(R: R, t: t, K: K, into: tex) { cb in
            if let snap { snapped = true; snapshotTexture(tex, cb, snap) }
            cb.present(dr)
        }) ?? 0
        let ms = Date().timeIntervalSince(t0) * 1000
        if Date().timeIntervalSince(infoT) > 0.25 || !dirty {
            infoT = Date()
            info = String(format: "%d gaussians (%d visible) · %d×%d · %.1f ms", m.n, ns, W, H, ms)
        }
    }
}

/// Dumps the window texture to PNG after the command buffer completes (diagnostics: LIVESPLAT_SNAPSHOT=<file>).
func snapshotTexture(_ tex: MTLTexture, _ cb: MTLCommandBuffer, _ path: String) {
    let W = tex.width, H = tex.height, b = GPU.shared.zeros(W * H * 4), bl = cb.makeBlitCommandEncoder()!
    bl.copy(from: tex, sourceSlice: 0, sourceLevel: 0, sourceOrigin: MTLOrigin(x: 0, y: 0, z: 0), sourceSize: MTLSize(width: W, height: H, depth: 1),
            to: b, destinationOffset: 0, destinationBytesPerRow: W * 4, destinationBytesPerImage: W * H * 4)
    bl.endEncoding()
    cb.addCompletedHandler { _ in
        let ctx = CGContext(data: b.contents(), width: W, height: H, bitsPerComponent: 8, bytesPerRow: W * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                            bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)
        if let im = ctx?.makeImage(), let d = CFURLCreateWithFileSystemPath(nil, path as CFString, .cfurlposixPathStyle, false),
           let dst = CGImageDestinationCreateWithURL(d, "public.png" as CFString, 1, nil) { CGImageDestinationAddImage(dst, im, nil); CGImageDestinationFinalize(dst) }
    }
}

/// Metal preview view: draws in step with the display (up to 60 times/s), texture at the view size in points, sRGB colors.
struct MetalView: NSViewRepresentable {
    let pm: PreviewModel
    final class V: MTKView {
        override func setFrameSize(_ s: NSSize) { super.setFrameSize(s); drawableSize = CGSize(width: max(16, s.width.rounded()), height: max(16, s.height.rounded())); (delegate as? Coord)?.pm.render() }
    }
    final class Coord: NSObject, MTKViewDelegate {
        let pm: PreviewModel
        init(_ pm: PreviewModel) { self.pm = pm }
        func mtkView(_ v: MTKView, drawableSizeWillChange s: CGSize) { MainActor.assumeIsolated { pm.render() } }
        func draw(in v: MTKView) { MainActor.assumeIsolated { autoreleasepool { pm.draw(v) } } }
    }
    func makeCoordinator() -> Coord { Coord(pm) }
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

/// Walk through a finished place: full screen, top bar (back, name, show file), a controls hint that disappears after a moment.
struct PlaceViewer: View {
    let place: Place
    let onBack: () -> Void
    @StateObject var pm = PreviewModel()
    @State var last: CGPoint? = nil
    @State var hint = true
    @State var lensSeen = false
    var body: some View {
        ZStack {
            Color.black
            if pm.live != nil { MetalView(pm: pm) }
            else if pm.failed { Text("This memory couldn't be opened.").foregroundStyle(.white.opacity(0.7)) }
            else { ProgressView("Opening your memory…").tint(.white).foregroundStyle(.white.opacity(0.8)) }
        }
        .contentShape(Rectangle())
        .gesture(DragGesture(minimumDistance: 0)
            .onChanged { v in if let l = last { pm.look(v.location.x - l.x, v.location.y - l.y) }; last = v.location; hideHint() }
            .onEnded { _ in last = nil })
        .background(InputCatcher(pm: pm, onInput: hideHint))
        .overlay(alignment: .top) {
            HStack(spacing: 12) {
                BackToMemories { onBack() }
                Spacer()
                Text(place.title).font(.headline)
                Spacer()
                Button { pm.toggleWalk() } label: { Label(pm.walking ? "Walking" : "Flying", systemImage: pm.walking ? "figure.walk" : "paperplane") }
                    .help("Space: switch between walking and flying")
                HStack(spacing: 6) {                                          // speed (saved in the place's viewer.json when the slider is released)
                    Image(systemName: "hare")
                    Slider(value: $pm.speed, in: 0.2...5, onEditingChanged: { if !$0 { pm.saveSettings() } }).frame(width: 110)
                    Text(String(format: "%.1f", pm.speed)).monospacedDigit().frame(width: 28, alignment: .leading)
                }.help("Walking speed")
                if let v = place.video {                                      // original recording in the default player (if the file still exists)
                    let ok = FileManager.default.fileExists(atPath: v)
                    Button { NSWorkspace.shared.open(URL(fileURLWithPath: v)) } label: { Label("Open video", systemImage: "play.rectangle") }
                        .disabled(!ok).help(ok ? v : "The original video is no longer at \(v)")
                }
                Button { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: place.splat)]) } label: {
                    Label("Show file", systemImage: "folder") }
            }
            .padding(.horizontal, 16).padding(.top, 34).padding(.bottom, 10)
            .background(LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom))
            .foregroundStyle(.white).buttonStyle(.borderless)
        }
        .overlay(alignment: .top) {                                           // lens notice (video not shot at 0.5×), dismissible
            if place.narrowLens && !lensSeen {
                HStack(spacing: 10) {
                    Image(systemName: "camera.aperture").foregroundStyle(.orange)
                    Text(Place.narrowNote).font(.callout)
                    Button { lensSeen = true } label: { Image(systemName: "xmark") }.buttonStyle(.borderless)
                }
                .padding(.horizontal, 16).padding(.vertical, 10).background(.ultraThinMaterial, in: Capsule()).padding(.top, 80)
            }
        }
        .overlay(alignment: .bottom) {
            if hint {
                HStack(spacing: 26) {
                    HintItem(symbol: "hand.draw", text: "Drag to look around")
                    HintItem(symbol: "keyboard", text: "W A S D to walk")
                    HintItem(symbol: "shift", text: "Hold Shift to go faster")
                    HintItem(symbol: "space", text: "Space to walk or fly")
                }
                .padding(.horizontal, 22).padding(.vertical, 14).background(.ultraThinMaterial, in: Capsule()).padding(24)
                .transition(.opacity)
            } else if let t = pm.flyHint {                                    // Q / E or a wall while walking: how to switch to flying
                HStack(spacing: 10) { Image(systemName: "space"); Text(t) }
                    .font(.title3).padding(.horizontal, 24).padding(.vertical, 14)
                    .background(.ultraThinMaterial, in: Capsule()).padding(24)
                    .transition(.opacity).allowsHitTesting(false)
            }
        }
        .animation(.easeOut(duration: 0.2), value: pm.flyHint)
        .onAppear { pm.load(place); DispatchQueue.main.asyncAfter(deadline: .now() + 8) { hideHint() } }
        .environment(\.colorScheme, .dark)
    }
    func hideHint() { if hint { withAnimation(.easeOut(duration: 0.6)) { hint = false } } }
}

struct HintItem: View {
    let symbol: String, text: String
    var body: some View { HStack(spacing: 8) { Image(systemName: symbol).font(.title3); Text(text) }.foregroundStyle(.primary) }
}

/// Keyboard, Shift and scroll wheel from the window's event monitor (not via SwiftUI focus: Shift doesn't produce a key event, and a mouse
/// click took away focus and stopped walking). W S A D Q E - movement (with repeats), Shift - flagsChanged, Space - walk / fly,
/// all keys released when the app is deactivated.
struct InputCatcher: NSViewRepresentable {
    let pm: PreviewModel
    let onInput: () -> Void
    final class V: NSView {
        var pm: PreviewModel?, onInput: (() -> Void)?
        var mons = [Any](), obs: Any?
        override func viewDidMoveToWindow() {
            for m in mons { NSEvent.removeMonitor(m) }; mons = []
            if let o = obs { NotificationCenter.default.removeObserver(o); obs = nil }
            guard window != nil else { return }
            mons.append(NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] e in
                guard let s = self, let w = s.window, e.window == w, s.bounds.contains(s.convert(e.locationInWindow, from: nil)) else { return e }
                MainActor.assumeIsolated { s.pm?.move(fwd: Double(e.scrollingDeltaY) * (e.hasPreciseScrollingDeltas ? 1 : 10) * 0.01) }; s.onInput?(); return nil
            }!)
            mons.append(NSEvent.addLocalMonitorForEvents(matching: .flagsChanged) { [weak self] e in
                guard let s = self, let w = s.window, e.window == w else { return e }
                MainActor.assumeIsolated { s.pm?.fast = e.modifierFlags.contains(.shift) }; return e
            }!)
            mons.append(NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .keyUp]) { [weak self] e in
                guard let s = self, let w = s.window, e.window == w, let pm = s.pm, !e.modifierFlags.contains(.command) else { return e }
                let down = e.type == .keyDown, shift = e.modifierFlags.contains(.shift)
                if let c = e.charactersIgnoringModifiers?.lowercased().first, "wsadqe".contains(c) {
                    MainActor.assumeIsolated { pm.press(c, down: down, shift: shift) }; s.onInput?(); return nil
                }
                guard down, !e.isARepeat else { return e }
                switch e.keyCode {
                case 49: MainActor.assumeIsolated { pm.toggleWalk() }                               // Space: walk / fly
                default: return e
                }
                s.onInput?(); return nil
            }!)
            obs = NotificationCenter.default.addObserver(forName: NSApplication.didResignActiveNotification, object: nil, queue: .main) { [weak self] _ in
                MainActor.assumeIsolated { self?.pm?.releaseAll(); self?.pm?.fast = false }
            }
        }
    }
    func makeNSView(context: Context) -> V { let v = V(); v.pm = pm; v.onInput = onInput; return v }
    func updateNSView(_ v: V, context: Context) { v.pm = pm; v.onInput = onInput }
}

