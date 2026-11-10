# Memorooms for Mac (Swift)

The stage3 pipeline (`../../livesplat/stage3`) rewritten step by step in Swift - one program to download and run. Parity with the Python version
(table below) was checked during the rewrite; since 2026-11-09 there are no comparison scripts (`check/`), models (initial splat and result) are in `.ply`.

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

Metal kernels from `Kernels/` (shared with the Python `../../livesplat/stage3`) are embedded in the executable at build time (`Plugins/EmbedKernels` plugin);
`LIVESPLAT_KERNELS=<directory>` - from files instead of the embedded ones. Outside the program only the CoreML models in `models/` are needed
(conversion: `convert/README.md`); no Homebrew or external libraries (COLMAP replaced with our own code, JPEG via ImageIO).

## Steps

| step | file | parity with Python (IMG_0912) | time Swift / Python |
|---|---|---|---|
| 1 frames | `Frames.swift` (AVFoundation) | pixels ±1 (different video decoder), keyframes ±1 frame in 1 % | 14 / 34 s |
| 2 masks | `Masks.swift` (CoreML Mask2Former) | identical frames, masks 99.9999 % | 95 / 97 s |
| 3 COLMAP | `Colmap.swift` (colmap program, own model reader) | like two COLMAP runs (0.01 % of the scene) | ~20 min |
| 4 scale | `Scale.swift` + `ScaleSources.swift` (LiDAR / IMU from the iPhone, otherwise an assumed filming distance) | - | < 1 s |
| 5 session | `Session.swift` | identical (poses, tex bit for bit) | 57 s |
| 7 depth | `Depth.swift` (CoreML Depth Anything 3, FP16) | median 0, p99 0.17 % | 305 / 553 s |
| 8 split | `Split.swift` | identical | a few s |
| 9 consistent depth | `DepthCons.swift` (Metal) | median 0.04 % | 20 / 148 s |
| 10 init | `Init.swift` (Metal, bucket grid instead of cKDTree) | 99.4 % of points < 5 mm | 377 / 305 s |
| 11 training | `Train.swift` (Metal: render, losses with hand-written gradients, Adam; densification on CPU) | 1st-step gradients = torch autograd | 0.10 / 0.16 s/step |

Shared: `Image.swift` (JPEG and PNG via ImageIO; until 2026-11-08 JPEG via libjpeg-turbo bit for bit like OpenCV/Pillow), `Resample.swift` (resizing like Pillow), `Rng.swift`
(SplitMix64 like `../../livesplat/stage3/lib/rng.py`), `GPU.swift`, `Render.swift` (renderer, model in .ply), `Sort.swift` (tiles and
radix sort on the GPU), `Grid.swift` (neighbors), `Linalg.swift`.
