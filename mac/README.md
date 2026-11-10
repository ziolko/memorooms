# Memorooms for Mac (Swift)

The whole pipeline from a video to a splat in Swift - one program to download and run. Models (initial splat and result) are in `.ply`.

```
swift build -c release
.build/release/livesplat run <video.MOV> <D>     # whole pipeline (steps with a <D>/.done_<step> marker are skipped)
.build/release/livesplat <step> <D>              # single step: frames, masks, colmap, scale, session, depth, split, depth-cons, init, train
```

Models on the first run (`models` step, `ModelStore.swift`): compiled `.mlmodelc` downloaded to `~/Library/Application Support/Memorooms/Models`
(unless `mac/models` exists in the source tree or `LIVESPLAT_MODELS` is set). Downloaded in 100 MB parts (each with a SHA-256 checksum); an interrupted download resumes from the first missing part. New models to ship:
`./package_models.sh <url>` -> `dist/models/*.partNN` + `Sources/livesplat/ModelManifest.swift` (URL, sizes, checksums); upload all parts
to `<url>/` (Cloudflare R2, the dashboard accepts up to 300 MB), then `./make_app.sh`. `LIVESPLAT_MODELS_URL` changes the URL without rebuilding.

Window: `./make_app.sh` -> `Memorooms.app` (double-click: video selection, step progress, splat preview); `livesplat gui [<D>]` from the terminal.

Metal kernels from `Kernels/` are embedded in the executable at build time (`Plugins/EmbedKernels` plugin);
`LIVESPLAT_KERNELS=<directory>` - from files instead of the embedded ones. Outside the program only the CoreML models in `models/` are needed
(conversion: `convert/README.md`); no Homebrew or external libraries (COLMAP replaced with our own code, JPEG via ImageIO).

## Steps

| step | file |
|---|---|
| 1 frames | `Frames.swift` (AVFoundation) |
| 2 masks | `Masks.swift` (CoreML Mask2Former) |
| 3 COLMAP | `Colmap.swift` (GPU SIFT, matching and our own mapper: `Sift.swift`, `Match.swift`, `Mapper.swift`, `GP.swift`, `BA.swift`, `Tri.swift`) |
| 4 scale | `Scale.swift` + `ScaleSources.swift` (LiDAR / IMU from the iPhone, otherwise an assumed filming distance) |
| 5 session | `Session.swift` |
| 7 depth | `Depth.swift` (CoreML Depth Anything 3, FP16) |
| 8 split | `Split.swift` |
| 9 consistent depth | `DepthCons.swift` (Metal) |
| 10 init | `Init.swift` (Metal, bucket grid for neighbor search) |
| 11 training | `Train.swift` (Metal: render, losses with hand-written gradients, Adam; densification on CPU) |

Shared: `Image.swift` (JPEG and PNG via ImageIO), `Resample.swift` (resizing like Pillow), `Rng.swift`
(SplitMix64), `GPU.swift`, `Render.swift` (renderer, model in .ply), `Sort.swift` (tiles and
radix sort on the GPU), `Grid.swift` (neighbors), `Linalg.swift`.
