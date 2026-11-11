# Memorooms for Mac (Swift)

The whole pipeline from a video to a splat in Swift - one program to download and run. Models (initial splat and result) are in `.ply`.

```
swift build -c release
.build/release/Memorooms run <video.MOV> <D>     # whole pipeline (steps with a <D>/.done_<step> marker are skipped)
.build/release/Memorooms <step> <D>              # single step: frames, masks, colmap, scale, session, depth, split, depth-cons, init, train
```

Models on the first run (`models` step, `ModelStore.swift`): compiled `.mlmodelc` downloaded to `~/Library/Application Support/Memorooms/Models`
(unless `mac/models` exists in the source tree or `MEMOROOMS_MODELS` is set). Downloaded in 100 MB parts (each with a SHA-256 checksum); an interrupted download resumes from the first missing part. New models to ship:
`./package_models.sh <url>` -> `dist/models/*.partNN` + `Sources/Memorooms/Pipeline/ModelManifest.swift` (URL, sizes, checksums); upload all parts
to `<url>/` (Cloudflare R2, the dashboard accepts up to 300 MB), then `./make_app.sh`. `MEMOROOMS_MODELS_URL` changes the URL without rebuilding.

Recording files from the iPhone (`<session>.memorooms`, a ZIP of the recording folder): `App/Import.swift` unpacks one with `ditto` into
`Places/<session>/capture` + `place.json` - the same as a network receive (`RecordingImport.makePlace`, also used by `App/Peer.swift`); an existing
place is never overwritten (“<session> 2”). From the window: double-click / Open With (document type in `make_app.sh`), drop, or “From a file…”.
Command line: `Memorooms import <file.memorooms>` prints the new place folder; `MEMOROOMS_PLACES=<folder>` puts places elsewhere (tests).

Window: `./make_app.sh` -> `Memorooms.app` (development build; double-click: video selection, step progress, splat preview); `Memorooms gui [<D>]` from the terminal.
Release: `./release.sh` builds the sandboxed app, signs it for the App Store and uploads it to App Store Connect (TestFlight); `--no-upload` only exports.

Metal kernels: one `.metal` file per library in `Kernels/` (`project`, `raster`, `util`, `gather`, `sort`, `densify`, `live` - rendering;
`train`, `init`, `depthcons` - steps; `sift`, `match`, `ransac`, `ba`, `gp` - camera tracking), all embedded in the executable at build time
(`Plugins/EmbedKernels` plugin) and compiled at runtime (`Paths.kernel`, `GPU.load`). A few get `#define`s prepended at load time
(`train`: gain map size, `init`: pixel size `PX`, `project` with `PBWD_COMPACT`: the `pbwd_c` variant).
`MEMOROOMS_KERNELS=<directory>` - from files instead of the embedded ones. Outside the program only the CoreML models in `models/` are needed
(conversion: `convert/README.md`); no Homebrew or external libraries (COLMAP replaced with our own code, JPEG via ImageIO).

Shared with the iPhone app: `../shared` (Swift package `MemoroomsShared`, a dependency in `Package.swift`) - the peer protocol (`PeerProtocol`,
used by `App/Peer.swift`) and the recording file formats (`RecordingInfo`, `DepthFile`, `MotionFile`, read by `Pipeline/Steps/ScaleSources.swift`
and `Session.swift`). Change those formats only there; its tests (`../shared/test.sh`) pin the old bytes so old iPhone apps and recordings keep working.

## Source layout (`Sources/Memorooms/`)

| folder | contents |
|---|---|
| `App/` | the window and viewer: `main.swift` (entry point, command line), `AppWindow.swift` (window, root view), `Place.swift` (a memory, `place.json`), `AppModel.swift` (list of memories, start, rename, delete), `Job.swift` (running the pipeline, progress), `HomeView.swift` (memories grid), `WorkingView.swift` (chosen video, working screen), `RunReport.swift` (details, report), `AppHelpers.swift` (thumbnails, frame display, durations), `Preview.swift` + `Walk.swift` (walking through a splat), `Live.swift`, `Peer.swift` (receiving recordings from the iPhone), `Import.swift` (`.memorooms` files from the iPhone), `Library.swift` (finished memories in `~/Movies/Memorooms`) |
| `Pipeline/` | running the steps: `Pipeline.swift` (steps as child processes, locks, cleanup), `Step.swift` (step names, commands, markers), `PlaceFiles.swift` (paths inside a place folder), `Progress.swift` (status files for the window), `ModelStore.swift` + `ModelManifest.swift` (model download), `Samples.swift` + `SampleManifest.swift` (sample videos), `PhotoStream.swift` (training frames prepared in the background) |
| `Pipeline/Steps/` | one file per step (table below) |
| `Pipeline/CameraTracking/` | structure from motion for the `colmap` step: `Sift.swift` (features on the GPU), `Match.swift` (matching, COLMAP database), `Geom.swift` + `Ransac.swift` (two-view geometry), `Mapper.swift` (focal length, rotation averaging, tracks), `GP.swift` (global positions), `BA.swift` (bundle adjustment), `Tri.swift` (triangulation) |
| `Rendering/` | Gaussian splats on the GPU, shared by training and the viewer: `GPU.swift`, `Render.swift` (renderer, `.ply` model), `Sort.swift` (tiles, radix sort), `DensifyGPU.swift` |
| `Util/` | `Mat3.swift` (3×3 algebra, symmetric eigendecomposition, SVD), `Stats.swift` (median), `Image.swift` (JPEG/PNG via ImageIO), `Resample.swift` (resizing like Pillow), `Grid.swift` (neighbor search), `Rng.swift` (SplitMix64) |
| `Testing/` | comparisons used by the regression test: `Compare.swift` (`compare-poses`, `compare-depth`); `KernelTest.swift` (`test-kernels`), `MergedMathTest.swift` (`test-merged-math`) |

## Steps

| step | file |
|---|---|
| 1 frames | `Frames.swift` (AVFoundation) |
| 2 masks | `Masks.swift` (Apple Vision person segmentation) |
| 3 colmap | `Colmap.swift` (camera tracking, `Pipeline/CameraTracking/`) |
| 4 scale | `Scale.swift` + `ScaleSources.swift` (LiDAR / IMU from the iPhone, otherwise an assumed filming distance) |
| 5 session | `Session.swift` |
| 6 depth | `Depth.swift` (CoreML Depth Anything 3, FP16) |
| 7 split | `Split.swift` |
| 8 consistent depth | `DepthCons.swift` (Metal) |
| 9 init | `Init.swift` (Metal, bucket grid for neighbor search) |
| 10 training | `Train.swift` (Metal: render, losses with hand-written gradients, Adam; densification on the GPU) |

## Tests

- Self-tests: `.build/release/Memorooms test-all` (kernels compile and define every dispatched function, merged math helpers bit-identical to their old copies, SIFT, matching, two-view geometry,
  mapper, bundle adjustment, global positions, triangulation, 3×3 algebra); single groups: `test-kernels`, `test-merged-math`, `test-sift-synth`, `test-match`, `test-geom`, `test-mapper`, `test-ba`, `test-gp`, `test-tri`, `test-mat3`.
- Regression test against a commit: `tests/regression.sh <recording> [--ref <git-ref>] [--train]`, where `<recording>` is a folder with
  `video.mov` (e.g. the `capture/` folder of a memory; recordings are not stored in the repository). It runs the self-tests, then every
  pipeline step on identical inputs with the reference and the current build: reproducible steps must give identical files, colmap and
  depth-cons must stay within the reference's run-to-run noise, and with `--train` training metrics must stay within the reference's spread.
