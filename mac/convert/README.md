# CoreML models for Memorooms for Mac

The app uses two networks in CoreML. Users download them with their first memory as compiled `*.mlmodelc`
(`~/Library/Application Support/Memorooms/Models`, from `https://files.memorooms.app/v1`, list and checksums in
`Sources/livesplat/ModelManifest.swift`). This guide recreates them from the Hugging Face weights all the way to a new version on the server.
The model source files (`*.mlpackage`) are neither in the repository nor on the server - they are produced only by these scripts.

| model | script | HF weights | pipeline step |
|---|---|---|---|
| `Mask2FormerPerson` | `mask2former.py` | `facebook/mask2former-swin-tiny-coco-panoptic` (181 MB) | 2: person masks |
| `DA3` | `da3.py` | `depth-anything/DA3-LARGE-1.1` (1.6 GB) | 7: depth |

## 1. Environments (once)

Two separate ones, because Depth Anything 3 needs a newer torch than the transformers model conversion. Both on Python 3.12 from Homebrew
(`brew install python@3.12`; checked 2026-11-09: Mask2Former on 3.12 - weights identical to 3.9, output matches torch; Python 3.9
is disabled in Homebrew). From the repository root:

```
python3.12 -m venv .venv-hf  && .venv-hf/bin/pip  install -r mac/convert/requirements-hf.txt
python3.12 -m venv .venv-da3 && .venv-da3/bin/pip install -r mac/convert/requirements-da3.txt
.venv-da3/bin/pip install --no-deps "depth_anything_3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

Depth Anything 3 without dependencies: its pyproject requires `numpy<2` (conflicting with everything else) and a dozen or so packages not needed for conversion
(xformers, open3d, ...); what the import really needs is in `requirements-da3.txt`.

## 2. Weights (once, requires network)

Downloaded to the Hugging Face cache (by default `~/.cache/huggingface/hub`, another directory: `HF_HOME`); step 3 takes them from there.

```
.venv-hf/bin/hf download facebook/mask2former-swin-tiny-coco-panoptic
.venv-da3/bin/hf download depth-anything/DA3-LARGE-1.1
```

## 3. Conversion to `.mlpackage` (no network, from the weights downloaded in step 2)

```
mkdir -p mac/models
HF_HUB_OFFLINE=1 .venv-hf/bin/python mac/convert/mask2former.py mac/models/Mask2FormerPerson.mlpackage
HF_HUB_OFFLINE=1 KMP_DUPLICATE_LIB_OK=TRUE .venv-da3/bin/python mac/convert/da3.py mac/models/DA3.mlpackage
```

## 4. Compilation to `.mlmodelc`

```
rm -rf mac/models/Mask2FormerPerson.mlmodelc mac/models/DA3.mlmodelc
for m in Mask2FormerPerson DA3; do
  DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun coremlcompiler compile mac/models/$m.mlpackage mac/models/
done
```

Compilation is a required stage: the app uses only ready `.mlmodelc` and does not compile anything itself. Note: an existing
`mac/models` takes precedence over downloaded models (`Paths.models`), so the development build uses the new ones right away.

## 5. Verification

One run on a short video (steps 2 and 7 use the models; the rest as usual):

```
cd mac && swift build -c release && .build/release/livesplat run <video.mov> /tmp/model-test
```

## 6. Server packages and manifest

New models = **a new directory** on the server (`v2`, `v3`, ...): previously distributed app versions keep downloading their files from `v1`.

```
cd mac && ./package_models.sh https://files.memorooms.app/v2
```

Result: `mac/dist/models/*.mlmodelc.zip.partNN` (100 MB parts) and a new `Sources/livesplat/ModelManifest.swift` (URL, sizes,
SHA-256 checksums of the parts and the whole).

## 7. Upload

In the Cloudflare R2 dashboard (the bucket behind `files.memorooms.app`) upload **all** files from `mac/dist/models/` to the `v2/` folder.
Check that every part is at its URL and has the right size:

```
grep -o 'Part(file: "[^"]*", bytes: [0-9]*' mac/Sources/livesplat/ModelManifest.swift | sed 's/Part(file: "\(.*\)", bytes: \(.*\)/\1 \2/' |
while read f b; do
  n=$(curl -sSI "https://files.memorooms.app/v2/$f" | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')
  [[ $n == $b ]] && echo "ok  $f" || echo "BAD $f: $n instead of $b"
done
```

Full download test (as on a new Mac, into an empty directory):

```
LIVESPLAT_MODELS=/tmp/models-test mac/.build/release/livesplat models
```

## 8. App

```
cd mac && ./make_app.sh
```

Users who already have the `v1` models will not download the new ones (the app only checks whether the files exist); to force an update,
the model names would have to change or a version would have to be added to the models directory - that does not exist yet.
