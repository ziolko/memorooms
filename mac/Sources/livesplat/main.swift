// livesplat <step> <arguments>: the window, the whole pipeline, single pipeline steps and diagnostic commands in one executable.
import AppKit
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)                                             // write output immediately (also to a file)
let args = CommandLine.arguments
func usage() -> Never {
    print("""
    usage:  livesplat [gui [<D>]]         window: video selection, progress, splat preview (<D>: existing results folder)
            livesplat run <video> <D>      whole pipeline (steps with a <D>/.done_<step> marker are skipped)
            livesplat receive              receive recordings from an iPhone without a window (diagnostics; always active in the window)
            livesplat <step> ...
      cleanup <D>...        remove intermediate data of finished steps (LIVESPLAT_KEEP=1 disables cleanup)
      models                step 0: download missing CoreML models (ModelStore.swift)
      frames <video> <D>    step 1: frames from the video -> <D>/video, valid.png, video.json
      masks <D>             step 2: keyframes and test frames, person masks -> <D>/keyframes.json, masks/
      colmap <D>            step 3: COLMAP -> <D>/colmap/model, points_colmap.json, lens in video.json
      scale <D>             step 4: metric scale -> <D>/colmap/metric_scale.json
      depth <D>             step 7: DA3 depth + COLMAP points -> <D>/session/depth/da3p
      init <D>              step 10: initial splat + densification seeding -> <D>/splat/init.ply (training deletes it before saving the result)
      train <D> [steps]     step 11: training from <D>/splat/init.ply -> <D>/splat/<place name>.ply (steps: 12 per frame, 4000..20000) or splat_<steps>.ply
      split <D>             step 8: pose assessment and split -> <D>/session/good_frames.json, split.json
      depth-cons <D>        step 9: consistent depth -> <D>/session/depth/da3c
      session <D>           step 5: training session -> <D>/session/{index.json, tex, frames, masks, points.json, world.json}
    """)
    exit(2)
}
if args.count == 1 || args[1] == "gui" || args[1].hasPrefix("-psn") { MainActor.assumeIsolated { runGUI() } }   // window (also when launched from Finder)
guard args.count >= 2 else { usage() }
do {
    let t0 = Date()
    switch args[1] {
    case "receive":                                                            // diagnostics: receive from an iPhone without a window (Peer.swift); Ctrl-C quits
        let r = MainActor.assumeIsolated { () -> PeerReceiver in                // the receiver must stay alive (handlers hold it weakly)
            let r = PeerReceiver(); r.onSession = { d, v in print("received session: \(d.path), video: \(v ? "present" : "missing")") }
            r.start(); return r
        }
        withExtendedLifetime(r) { RunLoop.main.run() }
    case "run" where args.count == 4: try Pipeline.run(src: args[2], D: args[3])
    case "library-recorded" where args.count == 2:                             // one-off: recording date in library file headers
        let iso = ISO8601DateFormatter()
        for f in Library.plys() {
            let m = Library.meta(f.path)
            guard m.recorded == nil, let id = m.id else { continue }
            let D = Brand.places.appendingPathComponent(id).path
            guard FileManager.default.fileExists(atPath: D), let r = Library.recorded(D: D) else { print("skipped: \(f.lastPathComponent)"); continue }
            try Library.setComments(f.path, ["recorded": iso.string(from: r)])
            print("\(f.lastPathComponent): recorded \(r)")
        }
    case "cleanup" where args.count >= 3:                                     // clean up places (as after pipeline steps; Pipeline.swift Cleanup)
        for D in args.dropFirst(2) { print(String(format: "%@: %.2f GB", D, Double(Cleanup.run(D)) / 1e9)) }
    case "models" where args.count == 2: try ModelStore.run()               // download missing CoreML models
    case "sample" where args.count == 3: try Samples.run(D: args[2])        // Zip-NeRF sample video into <D>/capture (Samples.swift)
    case "frames" where args.count == 4: try await Frames.run(src: args[2], D: args[3])
    case "masks" where args.count == 3: try Masks.run(D: args[2])
    case "colmap" where args.count == 3: try Colmap.run(D: args[2])
    case "scale" where args.count == 3: try Scale.run(D: args[2])
    case "session" where args.count == 3: try Session.run(D: args[2])
    case "split" where args.count == 3: try Split.run(D: args[2])
    case "depth" where args.count == 3: try Depth.run(D: args[2])
    case "init" where args.count == 3: try Init.run(D: args[2])
    case "train" where args.count >= 3:                                         // without a step count: derived from the frame count (Trainer.steps), result <place name>.ply
        let t = try Trainer(D: args[2]), n = args.count > 3 ? Int(args[3])! : Trainer.steps(frames: t.train.count)
        print("\(n) steps (\(String(format: "%.1f", Double(n) / Double(t.train.count))) passes per frame)")
        try t.run(steps: n, out: args.count > 4 ? args[4] : "\(args[2])/splat", name: args.count > 3 ? nil : Result.name(args[2]), comments: Library.comments(D: args[2]))
    case "depth-cons" where args.count == 3: try DepthCons.run(D: args[2])
    case "debug-colmap-points" where args.count == 4:                           // COLMAP model -> points_colmap.json (reader check)
        try Colmap.writePoints(try Colmap.load(args[2]), args[3])
    case "debug-colmap-check" where args.count == 4:                            // COLMAP model, keyframe count: plausibility check
        do { try Colmap.check(try Colmap.load(args[2]), Int(args[3])!); print("model plausible") } catch { print("ABORT: \(error)") }
    case "debug-jpeg" where args.count == 4: try Image8.read(args[2]).writeJPEG(args[3])   // read and write JPEG (ImageIO)
    case "debug-shrink" where args.count == 4: try Image8.read(args[2]).shrink(3).write(args[3])
    case "debug-render" where args.count == 7:                                  // model.ply index.json frame width output.f32 (rgb, A, D)
        let m = try Gaussians(ply: args[2])
        let idx = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        let im = idx.images.first { $0.name.hasPrefix(args[4]) }!, W = Int(args[5])!, H = W * idx.tex[1] / idx.tex[0], c = im.c2w
        let R: [Float] = [c[0], c[4], c[8], c[1], c[5], c[9], c[2], c[6], c[10]].map { Float($0) }   // Rᵀ row by row
        let t: [Float] = (0..<3).map { i in Float(-(c[i] * c[3] + c[4 + i] * c[7] + c[8 + i] * c[11])) }
        let K = idx.K.map { Float($0 * Double(W) / Double(idx.tex[0])) }
        _ = try Render.render(m, R: R, t: t, K: K, W: W, H: H); GPU.shared.kernelTime = [:]      // warm-up
        let t0 = Date(); var o = try Render.render(m, R: R, t: t, K: K, W: W, H: H)
        for _ in 0..<4 { o = try Render.render(m, R: R, t: t, K: K, W: W, H: H) }
        print(String(format: "render %d×%d: %.3f s; GPU kernels per render: ", W, H, Date().timeIntervalSince(t0) / 5)
              + GPU.shared.kernelTime.map { String(format: "%@ %.2f ms", $0.key, $0.value / 5 * 1000) }.sorted().joined(separator: ", "))
        try (o.rgb + o.A + o.D).withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: args[6])) }
    case "walk-stats" where args.count >= 3:                                   // model.ply [index.json]: occupancy grid and step from the first frame's pose (walk mode check)
        let m = try Gaussians(ply: args[2]), t = Date()
        let w = Walker(means: m.meansHost(), opac: m.opacHost(), ls: m.lsHost())
        var C: [Double] = [0, 0, 0], yaw = 0.0
        if args.count > 3, let idx = try? JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: args[3]))), let c = idx.images.first?.c2w {
            C = [c[3], c[7], c[11]]; yaw = atan2(c[2], c[10]); w.calibrate(poses: idx.images.map { $0.c2w })
        }
        print(String(format: "grid in %.2f s; ", Date().timeIntervalSince(t)) + w.stats(at: C, yaw: yaw))
        for a in stride(from: 0.0, to: 2 * Double.pi, by: Double.pi / 4) {     // wall in 8 directions from the starting pose
            var d = 0.0, x = C[0], z = C[2], ft = w.feet(under: C)
            while d < 20 { x += 0.05 * sin(a); z += 0.05 * cos(a); guard let nf = w.tryStep(x: x, z: z, feet: ft) else { break }; ft = nf; d += 0.05 }
            print(String(format: "  direction %3.0f°: free %.2f m, feet at the end %.2f m", a * 180 / .pi, d, ft))
        }
    case "debug-ply" where args.count == 4: try Gaussians(ply: args[2]).save(ply: args[3])   // read and write .ply (reader check: file unchanged)
    case "debug-photo" where args.count == 3:                                   // timing: decoding a 1920×1440 frame + downscaling to 1280×960
        var t = Date(); var im = try Image8.read(args[2]); let td = Date().timeIntervalSince(t); t = Date()
        for _ in 0..<5 { im = try Image8.read(args[2]) }
        let td5 = Date().timeIntervalSince(t) / 5; t = Date()
        let r = Depth.resizeArea(im, 1280, 960); let tr = Date().timeIntervalSince(t)
        print(String(format: "decoding %.1f ms (%.1f ms average of 5), downscaling %.1f ms (%d×%d)", td * 1000, td5 * 1000, tr * 1000, r.w, r.h))
    case "debug-report" where args.count == 3:                                  // place report like “Copy report” in the window (check)
        MainActor.assumeIsolated {
            let d = URL(fileURLWithPath: args[2]); print(RunReport(place: Place(dir: d, title: d.lastPathComponent, created: Date()), job: Job()).text.split(separator: "\n").prefix(22).joined(separator: "\n"))
        }
    case "colmap-finish" where args.count == 3:                                // model in <D>/colmap/sparse/* -> model, points_colmap.json, lens in video.json (end of the colmap step)
        let D = args[2]
        var video = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: "\(D)/video.json"))) as! [String: Any]
        let key = try JSONDecoder().decode(Masks.Keyframes.self, from: Data(contentsOf: URL(fileURLWithPath: "\(D)/keyframes.json"))).key
        try Colmap.finish(D: D, video: &video, nKey: key.count, f0: video["f"] as! Double)
    case "mapper" where args.count >= 4: try Mapper.run(db: args[2], out: args[3], f0: args.count > 4 ? Double(args[4]) : nil)   // database with features and matches -> model
    case "sift-db" where args.count >= 4: try Sift.runDB(db: args[2], images: args[3], masks: args.count > 4 ? args[4] : nil, Sift.Opts(peak: Double(Colmap.PEAK)!, maxFeatures: Int(Colmap.NFEAT)!)) { print($0) }   // SIFT features on the GPU -> database
    case "test-sift" where args.count >= 4: try Sift.compare(db: args[2], images: args[3], masks: args.count > 5 ? args[5] : nil, n: args.count > 4 ? Int(args[4])! : 3, Sift.Opts(peak: Double(Colmap.PEAK)!, maxFeatures: Int(Colmap.NFEAT)!))
    case "rot-db" where args.count == 4: try Mapper.rotDB(db: args[2], out: args[3])   // rotations only, from the database geometry (check)
    case "verify-db" where args.count >= 3:                                     // geometric verification only -> two_view_geometries (check)
        let d = try Match.DB(args[2]), (kp, _) = try d.keypoints(), cam = try d.camera()
        var lens = Geom.Lens(K: cam.params, w: Double(cam.w), h: Double(cam.h)); if args.count > 3, let f = Double(args[3]) { lens.K[0] = f; lens.K[1] = f }
        let t = Date(), pairs = Mapper.verify(try d.matches().filter { $0.2.count >= Mapper.MIN_INLIERS }, kp: kp, lens: lens, calibrated: cam.prior)
        try d.writeGeometries(pairs)
        var cfg = [Geom.Config: Int](); for p in pairs { cfg[p.g.config, default: 0] += 1 }
        print("DONE: \(pairs.count) pairs, configurations \(cfg.sorted { $0.key.rawValue < $1.key.rawValue }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")); \(Int(Date().timeIntervalSince(t))) s")
    case "test-geom" where args.count == 2: try Geom.test()                   // two-view geometry: F, H, E, poses, watermark
    case "test-gp" where args.count == 2: try GP.test()                       // global positioning: true rotations, random start
    case "test-tri" where args.count == 2: try Tri.test()                     // triangulation, completion, merging, RANSAC, whole mapper
    case "test-mapper" where args.count == 2: try Mapper.test()               // rotation averaging, components, focal length from F, tracks
    case "test-sift-synth" where args.count == 2: try Sift.test()             // SIFT: blobs at known scales, 90° rotation, mask, feature limit
    case "test-all" where args.count == 2: try Sift.test(); try Match.test(); try Geom.test(); try Mapper.test(); try BA.test(); try GP.test(); try Tri.test()
    case "test-ba" where args.count == 2: try BA.test()                       // BA on the GPU: synthetic scene, perturbation, recovery
    case "ba-once" where args.count == 4: try BA.once(input: args[2], output: args[3])
    case "tri" where args.count == 5: try Tri.runCLI(db: args[2], input: args[3], output: args[4])   // retriangulation + BA (like global_mapper)
    case "gp" where args.count >= 4: try GP.run(input: args[2], output: args[3], seed: args.count > 4 ? UInt64(args[4])! : 0)   // global positioning on the GPU: model with rotations and tracks -> model
    case "ba" where args.count == 4: try BA.run(input: args[2], output: args[3])   // BA on the GPU: COLMAP model -> model (like global_mapper's BA)
    case "match-db" where args.count >= 3: try Match.matchDB(args[2])   // pairs + GPU matching -> database matches
    case "debug-pairs" where args.count >= 3: try Match.checkPairs(db: args[2])   // pairs like sequential_matcher vs the database matches table
    case "test-match" where args.count == 2: try Match.test()                 // matching checks (from COLMAP's tests) + large random ones
    case "debug-match" where args.count >= 3: try Match.check(db: args[2], limit: args.count > 3 ? Int(args[3])! : .max)   // GPU feature matching vs CPU reference and COLMAP (database read-only)
    case "debug-resize" where args.count == 4:                                  // image -> 640×480 bicubic -> 384×384 bilinear (PNG)
        let im = try Image8.read(args[2])
        try Resample.resize(Resample.resize(im, 640, 480, .bicubic), 384, 384, .bilinear).write(args[3])
    default: usage()
    }
    Progress.report(1)                                                         // step succeeded: the step file ends at 1 (intermediate writes are sparser)
    print(String(format: "time: %.0f s", Date().timeIntervalSince(t0)))
} catch {
    print("ERROR: \(error)"); Progress.fail("\(error)"); exit(1)       // message for the window: the step file (Progress.swift), not stdout
}
