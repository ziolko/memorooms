# Memorooms na Maca (Swift)

Pipeline stage3 (`../../livesplat/stage3`) przepisany krok po kroku na Swift - jeden program do pobrania i uruchomienia. Zgodność z wersją Python
(tabela niżej) sprawdzana przy przepisywaniu; od 9.11 bez skryptów porównujących (`check/`), modele (splat startowy i wynik) w `.ply`.

```
swift build -c release
.build/release/livesplat run <film.MOV> <D>      # cały pipeline (kroki ze znacznikiem <D>/.done_<krok> pomijane)
.build/release/livesplat <krok> <D>              # pojedynczy krok: frames, masks, colmap, scale, session, depth, split, depth-cons, init, train
```

Modele przy pierwszym przebiegu (krok `models`, `ModelStore.swift`): skompilowane `.mlmodelc` pobierane do `~/Library/Application Support/Memorooms/Models`
(chyba że istnieje `mac/models` w drzewie źródeł albo jest `LIVESPLAT_MODELS`). Pobieranie w częściach po 100 MB (każda z sumą SHA-256), przerwane wznawia się od pierwszej brakującej. Nowe modele do wysłania:
`./package_models.sh <adres>` -> `dist/models/*.partNN` + `Sources/livesplat/ModelManifest.swift` (adres, rozmiary, sumy); wszystkie części wgrać
pod `<adres>/` (Cloudflare R2, panel przyjmuje do 300 MB), potem `./make_app.sh`. `LIVESPLAT_MODELS_URL` zmienia adres bez przebudowy.

Okno: `./make_app.sh` -> `Memorooms.app` (dwuklik: wybór filmu, postęp kroków, podgląd splata); `livesplat gui [<D>]` z terminala.

Kernele Metal z `Kernels/` (wspólne z Pythonem `../../livesplat/stage3`) wbudowane w plik wykonywalny przy budowaniu (wtyczka `Plugins/EmbedKernels`);
`LIVESPLAT_KERNELS=<katalog>` - z plików zamiast wbudowanych. Poza programem potrzebne są tylko modele CoreML w `models/`
(konwersja: `convert/README.md`); bez Homebrew i bibliotek zewnętrznych (COLMAP zastąpiony własnym kodem, JPEG przez ImageIO).

## Kroki

| krok | plik | zgodność z Pythonem (IMG_0912) | czas Swift / Python |
|---|---|---|---|
| 1 klatki | `Frames.swift` (AVFoundation) | piksele ±1 (inny dekoder wideo), klatki kluczowe ±1 klatka w 1 % | 14 / 34 s |
| 2 maski | `Masks.swift` (CoreML Mask2Former) | klatki identyczne, maski 99,9999 % | 95 / 97 s |
| 3 COLMAP | `Colmap.swift` (program colmap, własny czytnik modelu) | jak dwa przebiegi COLMAP (0,01 % sceny) | ~20 min |
| 4 skala | `Scale.swift` + `ScaleSources.swift` (LiDAR / IMU z iPhone'a, inaczej założona odległość filmowania) | - | < 1 s |
| 5 sesja | `Session.swift` | identyczne (pozy, tex bit w bit) | 57 s |
| 7 głębia | `Depth.swift` (CoreML Depth Anything 3, FP16) | mediana 0, p99 0,17 % | 305 / 553 s |
| 8 podział | `Split.swift` | identyczny | kilka s |
| 9 spójna głębia | `DepthCons.swift` (Metal) | mediana 0,04 % | 20 / 148 s |
| 10 init | `Init.swift` (Metal, siatka kubełków zamiast cKDTree) | 99,4 % punktów < 5 mm | 377 / 305 s |
| 11 trening | `Train.swift` (Metal: render, straty z ręcznymi gradientami, Adam; dogęszczanie CPU) | gradienty 1. kroku = autograd torch | 0,10 / 0,16 s/krok |

Wspólne: `Image.swift` (JPEG i PNG przez ImageIO; do 8.11 JPEG przez libjpeg-turbo bit w bit jak OpenCV/Pillow), `Resample.swift` (zmiana rozmiaru jak Pillow), `Rng.swift`
(SplitMix64 jak `../../livesplat/stage3/lib/rng.py`), `GPU.swift`, `Render.swift` (renderer, model w .ply), `Sort.swift` (kafelki i
sortowanie pozycyjne na GPU), `Grid.swift` (sąsiedzi), `Linalg.swift`.
