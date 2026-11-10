// livesplat <krok> <argumenty>: kroki pipeline'u stage3 przepisywane po kolei (pozostałe nadal w stage3/steps/*.py).
import AppKit
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)                                             // wypisywanie od razu (także do pliku)
let args = CommandLine.arguments
func usage() -> Never {
    print("""
    użycie: livesplat [gui [<D>]]         okno: wybór filmu, postęp, podgląd splata (<D>: istniejący folder wyników)
            livesplat run <film> <D>       cały pipeline (kroki ze znacznikiem <D>/.done_<krok> pomijane)
            livesplat receive              odbiór nagrań z iPhone'a bez okna (diagnostyka; w oknie działa zawsze)
            livesplat <krok> ...
      cleanup <D>...        usunięcie danych pośrednich skończonych kroków (LIVESPLAT_KEEP=1 wyłącza sprzątanie)
      models                krok 0: pobranie brakujących modeli CoreML (ModelStore.swift)
      frames <film> <D>     krok 1: klatki z filmu -> <D>/video, valid.png, video.json
      masks <D>             krok 2: klatki kluczowe i testowe, maski osób -> <D>/keyframes.json, masks/
      colmap <D>            krok 3: COLMAP -> <D>/colmap/model, points_colmap.json, obiektyw w video.json
      scale <D>             krok 4: skala metryczna -> <D>/colmap/metric_scale.json
      depth <D>             krok 7: głębia DA3 + punkty COLMAP -> <D>/session/depth/da3p
      init <D>              krok 10: splat startowy + dosiew -> <D>/splat/init.ply (trening usuwa go przed zapisem wyniku)
      train <D> [kroki]     krok 11: trening od <D>/splat/init.ply -> <D>/splat/<nazwa miejsca>.ply (kroki: 12 na klatkę, 4000..20000) albo splat_<kroki>.ply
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
    case "receive":                                                            // diagnostyka: odbiór z iPhone'a bez okna (Peer.swift); Ctrl-C kończy
        let r = MainActor.assumeIsolated { () -> PeerReceiver in                // odbiornik musi żyć (handlery trzymają go słabo)
            let r = PeerReceiver(); r.onSession = { d, v in print("odebrano sesję: \(d.path), film: \(v ? "jest" : "brak")") }
            r.start(); return r
        }
        withExtendedLifetime(r) { RunLoop.main.run() }
    case "run" where args.count == 4: try Pipeline.run(src: args[2], D: args[3])
    case "library-recorded" where args.count == 2:                             // jednorazowo: data nagrania w nagłówkach plików biblioteki
        let iso = ISO8601DateFormatter()
        for f in Library.plys() {
            let m = Library.meta(f.path)
            guard m.recorded == nil, let id = m.id else { continue }
            let D = Brand.places.appendingPathComponent(id).path
            guard FileManager.default.fileExists(atPath: D), let r = Library.recorded(D: D) else { print("pominięty: \(f.lastPathComponent)"); continue }
            try Library.setComments(f.path, ["recorded": iso.string(from: r)])
            print("\(f.lastPathComponent): nagrane \(r)")
        }
    case "cleanup" where args.count >= 3:                                     // sprzątanie miejsc (jak po krokach przebiegu; Pipeline.swift Cleanup)
        for D in args.dropFirst(2) { print(String(format: "%@: %.2f GB", D, Double(Cleanup.run(D)) / 1e9)) }
    case "models" where args.count == 2: try ModelStore.run()               // pobranie brakujących modeli CoreML
    case "sample" where args.count == 3: try Samples.run(D: args[2])        // film przykładu Zip-NeRF do <D>/capture (Samples.swift)
    case "frames" where args.count == 4: try await Frames.run(src: args[2], D: args[3])
    case "masks" where args.count == 3: try Masks.run(D: args[2])
    case "colmap" where args.count == 3: try Colmap.run(D: args[2])
    case "scale" where args.count == 3: try Scale.run(D: args[2])
    case "session" where args.count == 3: try Session.run(D: args[2])
    case "split" where args.count == 3: try Split.run(D: args[2])
    case "depth" where args.count == 3: try Depth.run(D: args[2])
    case "init" where args.count == 3: try Init.run(D: args[2])
    case "train" where args.count >= 3:                                         // bez liczby kroków: z liczby klatek (Trainer.steps), wynik <nazwa miejsca>.ply
        let t = try Trainer(D: args[2]), n = args.count > 3 ? Int(args[3])! : Trainer.steps(frames: t.train.count)
        print("kroków \(n) (\(String(format: "%.1f", Double(n) / Double(t.train.count))) przejścia na klatkę)")
        try t.run(steps: n, out: args.count > 4 ? args[4] : "\(args[2])/splat", name: args.count > 3 ? nil : Result.name(args[2]), comments: Library.comments(D: args[2]))
    case "depth-cons" where args.count == 3: try DepthCons.run(D: args[2])
    case "debug-colmap-points" where args.count == 4:                           // model COLMAP -> points_colmap.json (sprawdzian czytnika)
        try Colmap.writePoints(try Colmap.load(args[2]), args[3])
    case "debug-colmap-check" where args.count == 4:                            // model COLMAP, liczba klatek kluczowych: kontrola wiarygodności
        do { try Colmap.check(try Colmap.load(args[2]), Int(args[3])!); print("model wiarygodny") } catch { print("PRZERWANIE: \(error)") }
    case "debug-jpeg" where args.count == 4: try Image8.read(args[2]).writeJPEG(args[3])   // odczyt i zapis JPEG (ImageIO)
    case "debug-shrink" where args.count == 4: try Image8.read(args[2]).shrink(3).write(args[3])
    case "debug-render" where args.count == 7:                                  // model.ply index.json klatka szerokość wyjście.f32 (rgb, A, D)
        let m = try Gaussians(ply: args[2])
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
    case "walk-stats" where args.count >= 3:                                   // model.ply [index.json]: siatka zajętości i krok z pozy pierwszej klatki (sprawdzian trybu chodzenia)
        let m = try Gaussians(ply: args[2]), t = Date()
        let w = Walker(means: m.meansHost(), opac: m.opacHost(), ls: m.lsHost())
        var C: [Double] = [0, 0, 0], yaw = 0.0
        if args.count > 3, let idx = try? JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: args[3]))), let c = idx.images.first?.c2w {
            C = [c[3], c[7], c[11]]; yaw = atan2(c[2], c[10]); w.calibrate(poses: idx.images.map { $0.c2w })
        }
        print(String(format: "siatka w %.2f s; ", Date().timeIntervalSince(t)) + w.stats(at: C, yaw: yaw))
        for a in stride(from: 0.0, to: 2 * Double.pi, by: Double.pi / 4) {     // ściana w 8 kierunkach z pozy startowej
            var d = 0.0, x = C[0], z = C[2], ft = w.feet(under: C)
            while d < 20 { x += 0.05 * sin(a); z += 0.05 * cos(a); guard let nf = w.tryStep(x: x, z: z, feet: ft) else { break }; ft = nf; d += 0.05 }
            print(String(format: "  kierunek %3.0f°: wolne %.2f m, stopy na końcu %.2f m", a * 180 / .pi, d, ft))
        }
    case "debug-ply" where args.count == 4: try Gaussians(ply: args[2]).save(ply: args[3])   // odczyt i zapis .ply (sprawdzian czytnika: plik bez zmian)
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
    case "colmap-finish" where args.count == 3:                                // model w <D>/colmap/sparse/* -> model, points_colmap.json, obiektyw w video.json (koniec kroku colmap)
        let D = args[2]
        var video = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))) as! [String: Any]
        let key = try JSONDecoder().decode(Masks.Keyframes.self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/keyframes.json"))).key
        try Colmap.finish(D: D, video: &video, nKey: key.count, f0: video["f"] as! Double)
    case "mapper" where args.count >= 4: try Mapper.run(db: args[2], out: args[3], f0: args.count > 4 ? Double(args[4]) : nil)   // baza z cechami i dopasowaniami -> model
    case "sift-db" where args.count >= 4: try Sift.runDB(db: args[2], images: args[3], masks: args.count > 4 ? args[4] : nil, Sift.Opts(peak: Double(Colmap.PEAK)!, maxFeatures: Int(Colmap.NFEAT)!)) { print($0) }   // cechy SIFT na GPU -> baza
    case "test-sift" where args.count >= 4: try Sift.compare(db: args[2], images: args[3], masks: args.count > 5 ? args[5] : nil, n: args.count > 4 ? Int(args[4])! : 3, Sift.Opts(peak: Double(Colmap.PEAK)!, maxFeatures: Int(Colmap.NFEAT)!))
    case "rot-db" where args.count == 4: try Mapper.rotDB(db: args[2], out: args[3])   // same obroty z geometrii bazy (sprawdzian)
    case "verify-db" where args.count >= 3:                                     // sama weryfikacja geometryczna -> two_view_geometries (sprawdzian)
        let d = try Match.DB(args[2]), (kp, _) = try d.keypoints(), cam = try d.camera()
        var lens = Geom.Lens(K: cam.params, w: Double(cam.w), h: Double(cam.h)); if args.count > 3, let f = Double(args[3]) { lens.K[0] = f; lens.K[1] = f }
        let t = Date(), pairs = Mapper.verify(try d.matches().filter { $0.2.count >= Mapper.MIN_INLIERS }, kp: kp, lens: lens, calibrated: cam.prior)
        try d.writeGeometries(pairs)
        var cfg = [Geom.Config: Int](); for p in pairs { cfg[p.g.config, default: 0] += 1 }
        print("GOTOWE: \(pairs.count) par, konfiguracje \(cfg.sorted { $0.key.rawValue < $1.key.rawValue }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")); \(Int(Date().timeIntervalSince(t))) s")
    case "test-geom" where args.count == 2: try Geom.test()                   // geometria dwóch widoków: F, H, E, pozy, znak wodny
    case "test-gp" where args.count == 2: try GP.test()                       // pozycje globalne: prawdziwe obroty, losowy start
    case "test-tri" where args.count == 2: try Tri.test()                     // triangulacja, uzupełnianie, łączenie, RANSAC, cały mapper
    case "test-mapper" where args.count == 2: try Mapper.test()               // uśrednianie obrotów, składowe, ogniskowa z F, ślady
    case "test-sift-synth" where args.count == 2: try Sift.test()             // SIFT: plamy o znanych skalach, obrót 90°, maska, limit cech
    case "test-all" where args.count == 2: try Sift.test(); try Match.test(); try Geom.test(); try Mapper.test(); try BA.test(); try GP.test(); try Tri.test()
    case "test-ba" where args.count == 2: try BA.test()                       // BA na GPU: syntetyczna scena, zaburzenie, odzyskanie
    case "ba-once" where args.count == 4: try BA.once(input: args[2], output: args[3])
    case "tri" where args.count == 5: try Tri.runCLI(db: args[2], input: args[3], output: args[4])   // retriangulacja + BA (jak global_mapper)
    case "gp" where args.count >= 4: try GP.run(input: args[2], output: args[3], seed: args.count > 4 ? UInt64(args[4])! : 0)   // pozycje globalne na GPU: model z obrotami i śladami -> model
    case "ba" where args.count == 4: try BA.run(input: args[2], output: args[3])   // BA na GPU: model COLMAP-a -> model (jak BA global_mapper)
    case "match-db" where args.count >= 3: try Match.matchDB(args[2])   // pary + dopasowanie GPU -> matches bazy
    case "debug-pairs" where args.count >= 3: try Match.checkPairs(db: args[2])   // pary jak sequential_matcher vs tabela matches bazy
    case "test-match" where args.count == 2: try Match.test()                 // sprawdziany dopasowania (z testów COLMAP-a) + duże losowe
    case "debug-match" where args.count >= 3: try Match.check(db: args[2], limit: args.count > 3 ? Int(args[3])! : .max)   // dopasowanie cech na GPU vs wzorzec CPU i COLMAP (baza tylko do odczytu)
    case "debug-resize" where args.count == 4:                                  // obraz -> 640×480 dwusześciennie -> 384×384 dwuliniowo (PNG)
        let im = try Image8.read(args[2])
        try Resample.resize(Resample.resize(im, 640, 480, .bicubic), 384, 384, .bilinear).write(args[3])
    default: usage()
    }
    Progress.report(1)                                                         // krok udany: plik kroku kończy się na 1 (pośrednie zapisy są rzadsze)
    print(String(format: "czas: %.0f s", Date().timeIntervalSince(t0)))
} catch {
    print("BŁĄD: \(error)"); Progress.fail("\(error)"); exit(1)       // komunikat dla okna: plik kroku (Progress.swift), nie z wyjścia
}
