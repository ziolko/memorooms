// livesplat <krok> <argumenty>: kroki pipeline'u stage3 przepisywane po kolei (pozostałe nadal w stage3/steps/*.py).
import AppKit
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)                                             // wypisywanie od razu (także do pliku)
let args = CommandLine.arguments
func usage() -> Never {
    print("""
    użycie: livesplat [gui [<D>]]         okno: wybór filmu, postęp, podgląd splata (<D>: istniejący folder wyników)
            livesplat run <film> <D>       cały pipeline (kroki ze znacznikiem <D>/.done_<krok> pomijane)
            livesplat <krok> ...
      frames <film> <D>     krok 1: klatki z filmu -> <D>/video, valid.png, video.json
      masks <D>             krok 2: klatki kluczowe i testowe, maski osób -> <D>/keyframes.json, masks/
      colmap <D>            krok 3: COLMAP -> <D>/colmap/model, points_colmap.json, obiektyw w video.json
      scale <D>             krok 4: skala metryczna -> <D>/colmap/metric_scale.json
      depth <D>             krok 7: głębia DA3 + punkty COLMAP -> <D>/session/depth/da3p
      init <D>              krok 10: splat startowy + dosiew -> <D>/session/init/seed.lsp
      train <D> [kroki]     krok 11: trening -> <D>/splat/splat_<kroki>.lsp
      split <D>             krok 8: ocena póz i podział -> <D>/session/good_frames.json, split.json
      depth-cons <D>        krok 9: spójna głębia -> <D>/session/depth/da3c
      session <D>           krok 5: sesja treningowa -> <D>/session/{index.json, tex, frames, masks, points.json, world.json}
    """)
    exit(2)
}
if args.count == 1 || args[1] == "gui" || args[1].hasPrefix("-psn") { MainActor.assumeIsolated { runGUI() } }   // okno (także z Findera)
guard args.count >= 2 else { usage() }
do {
    let t0 = Date()
    switch args[1] {
    case "run" where args.count == 4: try Pipeline.run(src: args[2], D: args[3])
    case "frames" where args.count == 4: try await Frames.run(src: args[2], D: args[3])
    case "masks" where args.count == 3: try Masks.run(D: args[2])
    case "colmap" where args.count == 3: try Colmap.run(D: args[2])
    case "scale" where args.count == 3: try Scale.run(D: args[2])
    case "session" where args.count == 3: try Session.run(D: args[2])
    case "split" where args.count == 3: try Split.run(D: args[2])
    case "depth" where args.count == 3: try Depth.run(D: args[2])
    case "init" where args.count == 3: try Init.run(D: args[2])
    case "train" where args.count >= 3: try Trainer(D: args[2]).run(steps: args.count > 3 ? Int(args[3])! : 10000, out: "\(args[2])/splat")
    case "depth-cons" where args.count == 3: try DepthCons.run(D: args[2])
    case "debug-colmap-points" where args.count == 4:                           // model COLMAP -> points_colmap.json (sprawdzian czytnika)
        try Colmap.writePoints(try Colmap.load(args[2]), args[3])
    case "debug-jpeg" where args.count == 4: try Image8.read(args[2]).writeJPEG(args[3])   // zapis JPEG jak cv2.imwrite (sprawdzian)
    case "debug-shrink" where args.count == 4: try Image8.read(args[2]).shrink(3).write(args[3])
    case "debug-render" where args.count == 7:                                  // model.lsp index.json klatka szerokość wyjście.f32 (rgb, A, D)
        let m = try Gaussians(lsp: args[2])
        let idx = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        let im = idx.images.first { $0.name.hasPrefix(args[4]) }!, W = Int(args[5])!, H = W * idx.tex[1] / idx.tex[0], c = im.c2w
        let R: [Float] = [c[0], c[4], c[8], c[1], c[5], c[9], c[2], c[6], c[10]].map { Float($0) }   // Rᵀ wierszami
        let t: [Float] = (0..<3).map { i in Float(-(c[i] * c[3] + c[4 + i] * c[7] + c[8 + i] * c[11])) }
        let K = idx.K.map { Float($0 * Double(W) / Double(idx.tex[0])) }
        _ = try Render.render(m, R: R, t: t, K: K, W: W, H: H); GPU.shared.kernelTime = [:]      // rozgrzewka
        let t0 = Date(); var o = try Render.render(m, R: R, t: t, K: K, W: W, H: H)
        for _ in 0..<4 { o = try Render.render(m, R: R, t: t, K: K, W: W, H: H) }
        print(String(format: "render %d×%d: %.3f s; kernele GPU na render: ", W, H, Date().timeIntervalSince(t0) / 5)
              + GPU.shared.kernelTime.map { String(format: "%@ %.2f ms", $0.key, $0.value / 5 * 1000) }.sorted().joined(separator: ", "))
        try (o.rgb + o.A + o.D).withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: args[6])) }
    case "debug-photo" where args.count == 3:                                   // czas: dekodowanie klatki 1920×1440 + zmniejszenie do 1280×960
        var t = Date(); var im = try Image8.read(args[2]); let td = Date().timeIntervalSince(t); t = Date()
        for _ in 0..<5 { im = try Image8.read(args[2]) }
        let td5 = Date().timeIntervalSince(t) / 5; t = Date()
        let r = Depth.resizeArea(im, 1280, 960); let tr = Date().timeIntervalSince(t)
        print(String(format: "dekodowanie %.1f ms (%.1f ms średnio z 5), zmniejszenie %.1f ms (%d×%d)", td * 1000, td5 * 1000, tr * 1000, r.w, r.h))
    case "debug-report" where args.count == 3:                                  // raport miejsca jak „Copy report” w oknie (sprawdzian)
        MainActor.assumeIsolated {
            let d = URL(fileURLWithPath: args[2]); print(RunReport(place: Place(dir: d, title: d.lastPathComponent, created: Date()), job: Job()).text.split(separator: "\n").prefix(22).joined(separator: "\n"))
        }
    case "debug-resize" where args.count == 4:                                  // obraz -> 640×480 dwusześciennie -> 384×384 dwuliniowo (PNG)
        let im = try Image8.read(args[2])
        try Resample.resize(Resample.resize(im, 640, 480, .bicubic), 384, 384, .bilinear).write(args[3])
    default: usage()
    }
    print(String(format: "czas: %.0f s", Date().timeIntervalSince(t0)))
} catch {
    print("BŁĄD: \(error)"); exit(1)
}
