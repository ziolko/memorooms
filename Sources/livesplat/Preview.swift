// Podgląd splata w oknie: render ścieżką treningu (LiveRender) wprost do tekstury MTKView, gdy zmieni się kamera (co najwyżej 60 razy/s).
// Start z pozy pierwszej klatki nagrania (session/index.json); świat y w górę, kamera jak OpenCV (x w prawo, y w dół, z do przodu).
// Sterowanie: przeciąganie - rozglądanie, W S / kółko - przód i tył, A D - w bok, Q E - w dół i w górę (płynnie, dopóki wciśnięte; Shift
// szybciej), ← → - poprzednia / następna klatka nagrania.
import AppKit
import MetalKit
import SwiftUI

@MainActor final class PreviewModel: ObservableObject {
    var info = ""                                                           // diagnostyka (czas klatki)
    @Published var loading = false
    @Published var failed = false
    var model: Gaussians? = nil
    @Published var live: LiveRender? = nil
    var path: String? = nil
    var poses = [[Double]]()
    var poseIdx = 0
    var fx0 = 0.0, w0 = 1.0                                                   // ogniskowa nagrania (piksele tekstury o szerokości w0)
    var C: [Double] = [0, 0, 0], yaw = 0.0, pitch = 0.0
    private let q = DispatchQueue(label: "podgląd")
    private var dirty = false, infoT = Date.distantPast, snapped = false

    func load(_ p: String) {
        guard p != path, !loading else { return }
        loading = true; live = nil
        q.async {
            let m = try? Gaussians(lsp: p)
            var lr: LiveRender? = nil
            if let m { lr = try? LiveRender(m) }
            let se = URL(fileURLWithPath: p).deletingLastPathComponent().deletingLastPathComponent().path + "/session/index.json"
            let idx = (try? Data(contentsOf: URL(fileURLWithPath: se))).flatMap { try? JSONDecoder().decode(Session.Index.self, from: $0) }
            DispatchQueue.main.async {
                self.loading = false
                guard let m, let lr else { self.failed = true; return }
                self.model = m; self.live = lr; self.path = p
                self.poses = idx?.images.map { $0.c2w } ?? []
                if let idx { self.fx0 = idx.K[0]; self.w0 = Double(idx.tex[0]) } else { self.fx0 = 0.6; self.w0 = 1 }
                self.poseIdx = 0; self.jump(0)
            }
        }
    }

    /// Kamera w pozie klatki nagrania i.
    func jump(_ i: Int) {
        guard !poses.isEmpty else { C = [0, 0, 0]; yaw = 0; pitch = 0; render(); return }
        poseIdx = (i % poses.count + poses.count) % poses.count
        let c = poses[poseIdx]
        C = [c[3], c[7], c[11]]
        let f = [c[2], c[6], c[10]]
        yaw = atan2(f[0], f[2]); pitch = asin(max(-1, min(1, f[1])))
        render()
    }

    func look(_ dx: Double, _ dy: Double) { yaw -= dx * 0.005; pitch = max(-1.5, min(1.5, pitch - dy * 0.005)); render() }

    // płynny ruch klawiszami: wciśnięte klawisze -> prędkość docelowa (m/s, z Shift 3×), prędkość dochodzi do niej wykładniczo (rozpędzanie
    // i hamowanie ~0,1 s), położenie z prędkości i rzeczywistego czasu między taktami (120 Hz); render tylko najnowszego widoku
    var held = Set<Character>(), fast = false
    private var vel = [0.0, 0.0, 0.0], tick: Timer? = nil, lastT = Date()
    static let SPEED = 1.0, RAMP = 0.1

    func press(_ c: Character, down: Bool, shift: Bool) {
        if down { held.insert(c) } else { held.remove(c) }
        fast = shift
        if tick == nil && !held.isEmpty {
            lastT = Date()
            tick = Timer.scheduledTimer(withTimeInterval: 1.0 / 120, repeats: true) { [weak self] _ in MainActor.assumeIsolated { self?.stepMove() } }
        }
    }
    func releaseAll() { held.removeAll() }

    private func stepMove() {
        let now = Date(), dt = min(now.timeIntervalSince(lastT), 0.1); lastT = now
        func ax(_ p: Character, _ n: Character) -> Double { (held.contains(p) ? 1 : 0) - (held.contains(n) ? 1 : 0) }
        let s = Self.SPEED * (fast ? 3 : 1), target = [ax("w", "s") * s, ax("d", "a") * s, ax("e", "q") * s]
        let k = 1 - exp(-dt / Self.RAMP)
        for i in 0..<3 { vel[i] += (target[i] - vel[i]) * k }
        if held.isEmpty && vel.allSatisfy({ abs($0) < 0.01 }) { vel = [0, 0, 0]; tick?.invalidate(); tick = nil; return }
        move(fwd: vel[0] * dt, side: vel[1] * dt, up: vel[2] * dt)
    }

    func move(fwd: Double, side: Double = 0, up: Double = 0) {
        let (f, r) = axes()
        for j in 0..<3 { C[j] += f[j] * fwd + r[j] * side }
        C[1] += up; render()
    }

    private func axes() -> ([Double], [Double]) {
        let f = [cos(pitch) * sin(yaw), sin(pitch), cos(pitch) * cos(yaw)]
        let rr = [-f[2], 0, f[0]], n = max((rr[0] * rr[0] + rr[2] * rr[2]).squareRoot(), 1e-9)   // f × (0, 1, 0)
        return (f, rr.map { $0 / n })
    }

    /// Widok do odświeżenia (rysuje MTKView w najbliższej klatce ekranu).
    func render() { dirty = true }

    /// Klatka ekranu: render, jeśli kamera się zmieniła (tekstura okna, bez CPU); rozdzielczość = rozmiar widoku w punktach.
    func draw(_ v: MTKView) {
        guard dirty, let lr = live, let m = model, let dr = v.currentDrawable else { return }
        dirty = false
        let (f, r) = axes(), d = [f[1] * r[2] - f[2] * r[1], f[2] * r[0] - f[0] * r[2], f[0] * r[1] - f[1] * r[0]]   // y kamery = z × x
        let Rr = r + d + f, C = self.C, tex = dr.texture, W = tex.width, H = tex.height
        let R = Rr.map { Float($0) }, t = (0..<3).map { i in Float(-(Rr[3 * i] * C[0] + Rr[3 * i + 1] * C[1] + Rr[3 * i + 2] * C[2])) }
        let fx = Float(fx0 * Double(W) / w0), K: [Float] = [fx, fx, Float(W) / 2, Float(H) / 2]
        let t0 = Date(), snap = snapped ? nil : ProcessInfo.processInfo.environment["LIVESPLAT_SNAPSHOT"]
        let ns = (try? lr.render(R: R, t: t, K: K, into: tex) { cb in
            if let snap { snapped = true; snapshotTexture(tex, cb, snap) }
            cb.present(dr)
        }) ?? 0
        let ms = Date().timeIntervalSince(t0) * 1000
        if Date().timeIntervalSince(infoT) > 0.25 || !dirty {
            infoT = Date()
            info = String(format: "%d gaussianów (widocznych %d) · %d×%d · %.1f ms", m.n, ns, W, H, ms) + (poses.isEmpty ? "" : " · klatka nagrania \(poseIdx + 1)/\(poses.count)")
        }
    }
}

/// Zrzut tekstury okna do PNG po zakończeniu bufora poleceń (diagnostyka: LIVESPLAT_SNAPSHOT=<plik>).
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

/// Widok Metal podglądu: rysowanie w takt ekranu (do 60 razy/s), tekstura w rozmiarze widoku w punktach, kolory sRGB.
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

/// Spacer po gotowym miejscu: pełny ekran, pasek u góry (powrót, nazwa, pokazanie pliku), podpowiedź sterowania znikająca po chwili.
struct PlaceViewer: View {
    let place: Place
    let onBack: () -> Void
    @StateObject var pm = PreviewModel()
    @State var last: CGPoint? = nil
    @State var hint = true
    @State var lensSeen = false
    @FocusState var focused: Bool
    var body: some View {
        ZStack {
            Color.black
            if pm.live != nil { MetalView(pm: pm) }
            else if pm.failed { Text("This place couldn't be opened.").foregroundStyle(.white.opacity(0.7)) }
            else { ProgressView("Opening your place…").tint(.white).foregroundStyle(.white.opacity(0.8)) }
        }
        .contentShape(Rectangle())
        .gesture(DragGesture(minimumDistance: 0)
            .onChanged { v in if let l = last { pm.look(v.location.x - l.x, v.location.y - l.y) }; last = v.location; hideHint() }
            .onEnded { _ in last = nil })
        .background(ScrollCatcher { dy in pm.move(fwd: dy * 0.01); hideHint() })
        .overlay(alignment: .top) {
            HStack(spacing: 12) {
                Button { onBack() } label: { Label("My places", systemImage: "chevron.left") }
                Spacer()
                Text(place.title).font(.headline)
                Spacer()
                Button { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: place.dir.path + "/splat/splat_10000.ply")]) } label: {
                    Label("Show file", systemImage: "folder") }
            }
            .padding(.horizontal, 16).padding(.top, 34).padding(.bottom, 10)
            .background(LinearGradient(colors: [.black.opacity(0.55), .clear], startPoint: .top, endPoint: .bottom))
            .foregroundStyle(.white).buttonStyle(.borderless)
        }
        .overlay(alignment: .top) {                                           // uwaga o obiektywie (film nie z 0,5×), zamykana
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
                    HintItem(symbol: "arrow.left.arrow.right", text: "← → jump along your video")
                }
                .padding(.horizontal, 22).padding(.vertical, 14).background(.ultraThinMaterial, in: Capsule()).padding(24)
                .transition(.opacity)
            }
        }
        .focusable().focused($focused).focusEffectDisabled()
        .onKeyPress(phases: [.down, .repeat, .up]) { k in
            if let c = k.characters.lowercased().first, "wsadqe".contains(c) {
                pm.press(c, down: k.phase != .up, shift: k.modifiers.contains(.shift)); hideHint(); return .handled
            }
            guard k.phase == .down else { return .ignored }
            if k.key == .leftArrow { pm.jump(pm.poseIdx - 1) } else if k.key == .rightArrow { pm.jump(pm.poseIdx + 1) } else { return .ignored }
            return .handled
        }
        .onChange(of: focused) { _, f in if !f { pm.releaseAll() } }
        .onAppear { focused = true; pm.load(place.splat); DispatchQueue.main.asyncAfter(deadline: .now() + 8) { hideHint() } }
        .environment(\.colorScheme, .dark)
    }
    func hideHint() { if hint { withAnimation(.easeOut(duration: 0.6)) { hint = false } } }
}

struct HintItem: View {
    let symbol: String, text: String
    var body: some View { HStack(spacing: 8) { Image(systemName: symbol).font(.title3); Text(text) }.foregroundStyle(.primary) }
}

/// Kółko myszy / gest na gładziku (SwiftUI nie ma zdarzenia przewijania poza ScrollView).
struct ScrollCatcher: NSViewRepresentable {
    let onScroll: (Double) -> Void
    final class V: NSView {
        var onScroll: ((Double) -> Void)?
        var mon: Any?
        override func viewDidMoveToWindow() {
            if let m = mon { NSEvent.removeMonitor(m); mon = nil }
            guard window != nil else { return }
            mon = NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { [weak self] e in
                guard let s = self, let w = s.window, e.window == w, s.bounds.contains(s.convert(e.locationInWindow, from: nil)) else { return e }
                s.onScroll?(Double(e.scrollingDeltaY) * (e.hasPreciseScrollingDeltas ? 1 : 10)); return nil
            }
        }
    }
    func makeNSView(context: Context) -> V { let v = V(); v.onScroll = onScroll; return v }
    func updateNSView(_ v: V, context: Context) { v.onScroll = onScroll }
}

