// Memorooms <step> <arguments>: the window, the whole pipeline, single pipeline steps and diagnostic commands in one executable.
import AppKit
import Foundation

setvbuf(stdout, nil, _IOLBF, 0)                                             // write output immediately (also to a file)
let args = CommandLine.arguments
func usage() -> Never {
    print("""
    usage:  Memorooms [gui [<D>]]         window: video selection, progress, splat preview (<D>: existing results folder)
            Memorooms run <D> <recording>...  whole pipeline on one or more recordings of a place (steps with a <D>/.done_<step> marker
                                           are skipped); the result goes to the memory's folder in the library (MEMOROOMS_LIBRARY)
            Memorooms receive              receive recordings from an iPhone without a window (diagnostics; always active in the window)
            Memorooms import <file>        add a .memorooms recording to the library's recordings (like a network receive), print its folder
            Memorooms <step> ...
      cleanup <D>...        remove intermediate data of finished steps (MEMOROOMS_KEEP=1 disables cleanup)
      models                step 0: download missing CoreML models (ModelStore.swift)
      frames <D> <recording>...  step 1: frames of all recordings -> <D>/video, valid.png, bands/, video.json (Recordings.swift)
      masks <D>             step 2: keyframes and test frames, person masks -> <D>/keyframes.json, masks/
      colmap <D>            step 3: COLMAP -> <D>/colmap/model, points_colmap.json, lens in video.json
      scale <D>             step 4: metric scale -> <D>/colmap/metric_scale.json
      depth <D>             step 7: DA3 depth + COLMAP points -> <D>/session/depth/da3p
      init <D>              step 10: initial splat + densification seeding -> <D>/splat/init.ply (training deletes it before saving the result)
      train <D> [steps]     step 11: training from <D>/splat/init.ply -> <D>/splat/<place name>.sog (steps: 12 per frame, 4000..50000) or splat_<steps>.ply
      split <D>             step 8: pose assessment and split -> <D>/session/good_frames.json, split.json
      depth-cons <D>        step 9: consistent depth -> <D>/session/depth/da3c
      session <D>           step 5: training session -> <D>/session/{index.json, tex, frames, masks, points.json}
      convert <in> <out>    splat file (.ply or .sog) -> .sog or .ply, with the memory's metadata
      share <file.sog> [thumb.jpg]  upload a copy without private metadata to the sharing service like the Share button, print the link
                            (no sign-in sheet here: -ShareServer <url> -ShareDevSecret <DEV_SECRET of that service>)
    """)
    exit(2)
}
/// SIFT options used by the COLMAP step (Colmap.PEAK, Colmap.NFEAT).
func colmapSiftOptions() -> Sift.Opts { Sift.Opts(peak: Double(Colmap.PEAK)!, maxFeatures: Int(Colmap.NFEAT)!) }
if args.count == 1 || args[1] == "gui" || args[1].hasPrefix("-psn") { runGUI() }   // window (also when launched from Finder)
guard args.count >= 2 else { usage() }
do {
    let t0 = Date()
    switch args[1] {
    case "receive":                                                            // diagnostics: receive from an iPhone without a window (Peer.swift); Ctrl-C quits
        let receiver = PeerReceiver()                                          // the receiver must stay alive (handlers hold it weakly)
        receiver.onSession = { sessionDir, hasVideo in
            print("received session: \(sessionDir.path), video: \(hasVideo ? "present" : "missing")")
        }
        receiver.start()
        withExtendedLifetime(receiver) { RunLoop.main.run() }
    case "import" where args.count == 3:                                      // .memorooms file -> a recording in the library (Import.swift)
        print(try RecordingImport.run(URL(fileURLWithPath: args[2])).path)
    case "run" where args.count >= 4:                                                               // run <place> <recording>... (Recordings.swift)
        let placeDir = args[2], videos = args.dropFirst(3).map { URL(fileURLWithPath: $0).standardizedFileURL.path }
        try FileManager.default.createDirectory(atPath: placeDir, withIntermediateDirectories: true)
        try Recordings.save(videos, placeDir: placeDir)
        try Pipeline.run(recordings: videos, placeDir: placeDir)
    case "cleanup" where args.count >= 3:                                     // clean up places (as after pipeline steps; Pipeline.swift Cleanup)
        for placeDir in args.dropFirst(2) { print(String(format: "%@: %.2f GB", placeDir, Double(Cleanup.run(placeDir)) / 1e9)) }
    case Pipeline.Step.models.command where args.count == 2: try ModelStore.run()               // download missing CoreML models
    case Pipeline.Step.sample.command where args.count == 3: try Samples.run(placeDir: args[2])        // Zip-NeRF sample video into <D>/capture (Samples.swift)
    case Pipeline.Step.frames.command where args.count >= 4: try await Recordings.decode(Array(args.dropFirst(3)), placeDir: args[2])   // frames <D> <recording>...
    case Pipeline.Step.masks.command where args.count == 3: try Masks.run(placeDir: args[2])
    case Pipeline.Step.colmap.command where args.count == 3: try Colmap.run(placeDir: args[2])
    case Pipeline.Step.scale.command where args.count == 3: try Scale.run(placeDir: args[2])
    case Pipeline.Step.session.command where args.count == 3: try Session.run(placeDir: args[2])
    case Pipeline.Step.split.command where args.count == 3: try Split.run(placeDir: args[2])
    case Pipeline.Step.mirrors.command where args.count == 3: try Mirrors.run(placeDir: args[2])
    case Pipeline.Step.depth.command where args.count == 3: try Depth.run(placeDir: args[2])
    case Pipeline.Step.initSplat.command where args.count == 3: try Init.run(placeDir: args[2])
    case Pipeline.Step.train.command where args.count >= 3:                                         // train <D> [steps [output dir]]
        // without a step count: derived from the frame count (Trainer.steps), result <place name>.sog
        let placeDir = args[2]
        let hasStepCount = args.count > 3
        let trainer = try Trainer(placeDir: placeDir)
        let frameCount = trainer.train.count
        let steps = hasStepCount ? Int(args[3])! : Trainer.steps(frames: frameCount)
        print("\(steps) steps (\(String(format: "%.1f", Double(steps) / Double(frameCount))) passes per frame)")
        let outDir = args.count > 4 ? args[4] : PlaceFiles(placeDir).splatDir
        let resultName = hasStepCount ? nil : Result.name(placeDir)
        try trainer.run(steps: steps, out: outDir, name: resultName, comments: Library.comments(placeDir: placeDir))
    case Pipeline.Step.depthCons.command where args.count == 3: try DepthCons.run(placeDir: args[2])
    case Pipeline.Step.photometric.command where args.count == 3: try Photometric.run(placeDir: args[2])
    case "debug-colmap-points" where args.count == 4:                           // COLMAP model -> points_colmap.json (reader check)
        try Colmap.writePoints(try Colmap.load(args[2]), args[3])
    case "debug-colmap-check" where args.count == 4:                            // COLMAP model, keyframe count: plausibility check
        do { try Colmap.check(try Colmap.load(args[2]), Int(args[3])!); print("model plausible") } catch { print("ABORT: \(error)") }
    case "debug-line-straightness" where args.count == 4: try Lines.straightnessReport(placeDir: args[2], dir: args[3])   // <place> da3p|da3c|prior: depth waviness along photo lines
    case "debug-lines" where args.count == 4:                                   // photo -> the same photo with detected line segments drawn in red
        var im = try Image8.read(args[2]); let segs = Lines.detect(Lines.gray(im), im.w, im.h)
        for s in segs { for k in 0...Int(s.length) {
            let t = Float(k) / s.length, x = Int(s.x0 + t * (s.x1 - s.x0)), y = Int(s.y0 + t * (s.y1 - s.y0))
            if x >= 0 && y >= 0 && x < im.w && y < im.h { im.px[3 * (y * im.w + x)] = 0; im.px[3 * (y * im.w + x) + 1] = 0; im.px[3 * (y * im.w + x) + 2] = 255 }
        } }
        try im.write(args[3]); print("\(segs.count) segments")
    case "debug-jpeg" where args.count == 4: try Image8.read(args[2]).writeJPEG(args[3])   // read and write JPEG (ImageIO)
    case "debug-shrink" where args.count == 4: try Image8.read(args[2]).shrink(3).write(args[3])
    case "debug-render" where args.count == 7:                                  // model.ply index.json frame width output.f32 (rgb, A, D)
        let model = try Gaussians.load(args[2])
        let index = try JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: args[3])))
        let frame = index.images.first { $0.name.hasPrefix(args[4]) }!
        let W = Int(args[5])!, H = W * index.tex[1] / index.tex[0]
        // camera-to-world 3×4, row-major: rotation Rc in columns 0..2, camera center C in column 3
        let c2w = frame.c2w
        // world-to-camera: R = Rcᵀ (written row by row), t = -Rcᵀ·C
        let R: [Float] = [c2w[0], c2w[4], c2w[8], c2w[1], c2w[5], c2w[9], c2w[2], c2w[6], c2w[10]].map { Float($0) }
        let t: [Float] = (0..<3).map { i in Float(-(c2w[i] * c2w[3] + c2w[4 + i] * c2w[7] + c2w[8 + i] * c2w[11])) }
        let K = index.K.map { Float($0 * Double(W) / Double(index.tex[0])) }   // intrinsics scaled from texture width to W
        _ = try Render.render(model, R: R, t: t, K: K, W: W, H: H); GPU.shared.kernelTime = [:]      // warm-up
        let renderStart = Date()
        var out = try Render.render(model, R: R, t: t, K: K, W: W, H: H)
        for _ in 0..<4 { out = try Render.render(model, R: R, t: t, K: K, W: W, H: H) }
        let secondsPerRender = Date().timeIntervalSince(renderStart) / 5
        let kernelTimes = GPU.shared.kernelTime.map { String(format: "%@ %.2f ms", $0.key, $0.value / 5 * 1000) }.sorted()
        print(String(format: "render %d×%d: %.3f s; GPU kernels per render: ", W, H, secondsPerRender) + kernelTimes.joined(separator: ", "))
        try (out.rgb + out.A + out.D).withUnsafeBytes { try Data($0).write(to: URL(fileURLWithPath: args[6])) }
    case "walk-stats" where args.count >= 3:                                   // model.ply [index.json]: occupancy grid and step from the first frame's pose (walk mode check)
        let model = try Gaussians.load(args[2]), gridStart = Date()
        let walker = Walker(means: model.meansHost(), opac: model.opacHost(), ls: model.lsHost())
        var start: [Double] = [0, 0, 0], yaw = 0.0                              // starting position and heading
        if args.count > 3,
           let index = try? JSONDecoder().decode(Session.Index.self, from: Data(contentsOf: URL(fileURLWithPath: args[3]))),
           let c2w = index.images.first?.c2w {
            start = [c2w[3], c2w[7], c2w[11]]
            yaw = atan2(c2w[2], c2w[10])
            walker.calibrate(poses: index.images.map { $0.c2w })
        }
        print(String(format: "grid in %.2f s; ", Date().timeIntervalSince(gridStart)) + walker.stats(at: start, yaw: yaw))
        let stepLength = 0.05, maxDistance = 20.0
        for angle in stride(from: 0.0, to: 2 * Double.pi, by: Double.pi / 4) {  // wall in 8 directions from the starting pose
            var distance = 0.0, x = start[0], z = start[2], feet = walker.feet(under: start)
            while distance < maxDistance {
                x += stepLength * sin(angle); z += stepLength * cos(angle)
                guard let newFeet = walker.tryStep(x: x, z: z, feet: feet) else { break }   // blocked
                feet = newFeet; distance += stepLength
            }
            print(String(format: "  direction %3.0f°: free %.2f m, feet at the end %.2f m", angle * 180 / .pi, distance, feet))
        }
    case "convert" where args.count == 4:                                       // splat file -> .sog or .ply, metadata kept (memorooms.* values)
        let model = try Gaussians.load(args[2]), meta = Library.metaValues(args[2])
        if args[3].lowercased().hasSuffix(".sog") { try SOG.write(model, path: args[3], meta: meta) }
        else { try model.save(ply: args[3], comments: meta.sorted { $0.key < $1.key }.map { "memorooms.\($0.key) \($0.value)" }) }
    case "share" where args.count >= 3:                                         // diagnostics: share a .sog like the Share button; no window, so
        // no sign-in sheet - the development defaults ShareServer and ShareDevSecret, e.g. as arguments: -ShareServer <url> -ShareDevSecret <s>
        let splat = args[2], dir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("share-cli")
        let picture = args.count > 3 && !args[3].hasPrefix("-") ? Sharing.previewJPEG(URL(fileURLWithPath: args[3])) : nil   // optional: the link preview's image
        let link = try await Sharing.shared.share(splat: splat, title: URL(fileURLWithPath: splat).deletingPathExtension().lastPathComponent,
                                                  preview: picture, dir: dir, over: nil) { _ in }
        print(link.url, "- expires", link.expiryDate)
    case "web-page" where args.count == 5:                                      // web-page <splat.sog> <title> <out.html>: Save as Web Page (WebPage.swift)
        let poster = await WebPage.poster(URL(fileURLWithPath: args[2]), preview: nil)
        try WebPage.save(splat: args[2], title: args[3], poster: poster, to: URL(fileURLWithPath: args[4]))
    case "debug-link-preview" where args.count == 4:                            // a splat's link preview picture (PreviewModel.linkPreview) -> JPEG
        let preview = PreviewModel(), splat = URL(fileURLWithPath: args[2])
        preview.load(Place(dir: URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent("link-preview"), title: "", created: Date(), file: splat))
        while preview.live == nil && !preview.failed { try await Task.sleep(for: .milliseconds(100)) }
        guard let jpeg = await preview.linkPreview() else { throw Fail("no link preview for \(args[2])") }
        try jpeg.write(to: URL(fileURLWithPath: args[3]))
    case "debug-ply" where args.count == 4: try Gaussians(ply: args[2]).save(ply: args[3])   // read and write .ply (reader check: file unchanged)
    case "debug-webp-decode" where args.count == 4:                             // in.webp -> raw RGBA8; prints width, height, decoding time
        let data = try Data(contentsOf: URL(fileURLWithPath: args[2])), start = Date()
        let img = try WebP.decode(data)
        print(img.width, img.height, String(format: "%.1f ms", Date().timeIntervalSince(start) * 1000))
        try Data(img.rgba).write(to: URL(fileURLWithPath: args[3]))
    case "debug-webp-encode" where args.count == 6:                             // raw RGBA8 w h -> lossless .webp; prints size, encoding time
        let rgba = [UInt8](try Data(contentsOf: URL(fileURLWithPath: args[2]))), start = Date()
        let data = try WebP.encodeLossless(rgba: rgba, width: Int(args[3])!, height: Int(args[4])!)
        print(data.count, String(format: "%.1f ms", Date().timeIntervalSince(start) * 1000))
        try data.write(to: URL(fileURLWithPath: args[5]))
    case "debug-photo" where args.count == 3:                                   // timing: decoding a 1920×1440 frame + downscaling to 1280×960
        var start = Date()
        var image = try Image8.read(args[2])
        let firstDecode = Date().timeIntervalSince(start)
        start = Date()
        for _ in 0..<5 { image = try Image8.read(args[2]) }
        let averageDecode = Date().timeIntervalSince(start) / 5
        start = Date()
        let resized = Depth.resizeArea(image, 1280, 960)
        let resize = Date().timeIntervalSince(start)
        print(String(format: "decoding %.1f ms (%.1f ms average of 5), downscaling %.1f ms (%d×%d)",
                     firstDecode * 1000, averageDecode * 1000, resize * 1000, resized.w, resized.h))
    case "debug-report" where args.count == 3:                                  // place report like “Copy report” in the window (check)
        let dir = URL(fileURLWithPath: args[2])
        let report = RunReport(place: Place(dir: dir, title: dir.lastPathComponent, created: Date()), job: Job())
        print(report.text.split(separator: "\n").prefix(22).joined(separator: "\n"))   // first 22 lines
    case "colmap-finish" where args.count == 3:                                // model in <D>/colmap/sparse/* -> model, points_colmap.json, lens in video.json (end of the colmap step)
        let placeDir = args[2]
        let video = try Frames.Video.load(PlaceFiles(placeDir).videoJSON)
        let keyframes = try JSONDecoder().decode(Masks.Keyframes.self, from: Data(contentsOf: URL(fileURLWithPath: PlaceFiles(placeDir).keyframesJSON)))
        try Colmap.finish(placeDir: placeDir, nKey: keyframes.key.count, f0: video.f)
    case "mapper" where args.count >= 4: try Mapper.run(db: args[2], out: args[3], f0: args.count > 4 ? Double(args[4]) : nil)   // database with features and matches -> model
    case "sift-db" where args.count >= 4:                                       // sift-db <db> <images> [masks]: SIFT features on the GPU -> database
        let masks = args.count > 4 ? args[4] : nil
        try Sift.runDB(db: args[2], images: args[3], masks: masks, colmapSiftOptions(), log: { print($0) })
    case "test-sift" where args.count >= 4:                                     // test-sift <db> <images> [image count [masks]]
        let masks = args.count > 5 ? args[5] : nil, imageCount = args.count > 4 ? Int(args[4])! : 3
        try Sift.compare(db: args[2], images: args[3], masks: masks, n: imageCount, colmapSiftOptions())
    case "rot-db" where args.count == 4: try Mapper.rotDB(db: args[2], out: args[3])   // rotations only, from the database geometry (check)
    case "verify-db" where args.count >= 3:                                     // geometric verification only -> two_view_geometries (check)
        let db = try Match.DB(args[2]), (keypoints, _) = try db.keypoints(), camera = try db.camera()
        var lens = Geom.Lens(K: camera.params, w: Double(camera.w), h: Double(camera.h))
        if args.count > 3, let focal = Double(args[3]) { lens.K[0] = focal; lens.K[1] = focal }   // optional focal length override
        let start = Date()
        let candidates = try db.matches().filter { $0.2.count >= Mapper.MIN_INLIERS }
        let pairs = Mapper.verify(candidates, kp: keypoints, lens: lens, calibrated: camera.prior)
        try db.writeGeometries(pairs)
        var pairsPerConfig = [Geom.Config: Int]()
        for pair in pairs { pairsPerConfig[pair.g.config, default: 0] += 1 }
        let configSummary = pairsPerConfig.sorted { $0.key.rawValue < $1.key.rawValue }.map { "\($0.key) \($0.value)" }.joined(separator: ", ")
        print("DONE: \(pairs.count) pairs, configurations \(configSummary); \(Int(Date().timeIntervalSince(start))) s")
    case "test-geom" where args.count == 2: try Geom.test()                   // two-view geometry: F, H, E, poses, watermark
    case "test-gp" where args.count == 2: try GP.test()                       // global positioning: true rotations, random start
    case "test-tri" where args.count == 2: try Tri.test()                     // triangulation, completion, merging, RANSAC, whole mapper
    case "test-mapper" where args.count == 2: try Mapper.test()               // rotation averaging, components, focal length from F, tracks
    case "test-sift-synth" where args.count == 2: try Sift.test()             // SIFT: blobs at known scales, 90° rotation, mask, feature limit
    case "test-mat3" where args.count == 2: try Mat3.testLegacy()             // 3×3 algebra: bit-identical to the nested-array reference
    case "test-kernels" where args.count == 2: try KernelTest.test()          // every kernel library compiles, dispatched kernels exist
    case "test-merged-math" where args.count == 2: try MergedMathTest.test()  // merged quaternion / projection helpers: bit-identical to the old copies
    case "test-all" where args.count == 2:
        try KernelTest.test(); try Mat3.testLegacy(); try MergedMathTest.test(); try Sift.test(); try Match.test(); try Geom.test(); try Mapper.test(); try BA.test(); try GP.test(); try Tri.test()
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
