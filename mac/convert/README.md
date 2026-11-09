# Modele CoreML dla Memorooms na Maca

Aplikacja używa dwóch sieci w CoreML. Użytkownicy pobierają je przy pierwszym wspomnieniu jako skompilowane `*.mlmodelc`
(`~/Library/Application Support/Memorooms/Models`, z `https://files.memorooms.app/v1`, lista i sumy w
`Sources/livesplat/ModelManifest.swift`). Ten poradnik odtwarza je od wag Hugging Face aż do nowej wersji na serwerze.
Pliki źródłowe modeli (`*.mlpackage`) nie są w repozytorium ani na serwerze - powstają tylko z tych skryptów.

| model | skrypt | wagi HF | krok pipeline'u |
|---|---|---|---|
| `Mask2FormerPerson` | `mask2former.py` | `facebook/mask2former-swin-tiny-coco-panoptic` (181 MB) | 2: maski osób |
| `DA3` | `da3.py` | `depth-anything/DA3-LARGE-1.1` (1,6 GB) | 7: głębia |

## 1. Środowiska (raz)

Dwa osobne, bo Depth Anything 3 potrzebuje nowszego torcha niż konwersja modeli transformers. Oba na Pythonie 3.12 z Homebrew
(`brew install python@3.12`; 9.11 sprawdzone: Mask2Former na 3.12 - wagi identyczne jak na 3.9, wynik zgodny z torchem; Python 3.9
jest w Homebrew wyłączony). Z głównego katalogu repozytorium:

```
python3.12 -m venv .venv-hf  && .venv-hf/bin/pip  install -r mac/convert/requirements-hf.txt
python3.12 -m venv .venv-da3 && .venv-da3/bin/pip install -r mac/convert/requirements-da3.txt
.venv-da3/bin/pip install --no-deps "depth_anything_3 @ git+https://github.com/ByteDance-Seed/Depth-Anything-3.git@3d835ec1a5802d64a8b8b15f817a1ab54809bfe4"
```

Depth Anything 3 bez zależności: jego pyproject wymaga `numpy<2` (sprzeczne z resztą) i kilkunastu pakietów zbędnych do konwersji
(xformers, open3d, ...); to, czego naprawdę potrzebuje import, jest w `requirements-da3.txt`.

## 2. Wagi (raz, wymaga sieci)

Pobierane do pamięci podręcznej Hugging Face (domyślnie `~/.cache/huggingface/hub`, inny katalog: `HF_HOME`); krok 3 bierze je stamtąd.

```
.venv-hf/bin/hf download facebook/mask2former-swin-tiny-coco-panoptic
.venv-da3/bin/hf download depth-anything/DA3-LARGE-1.1
```

## 3. Konwersja do `.mlpackage` (bez sieci, z wag pobranych w kroku 2)

```
mkdir -p mac/models
HF_HUB_OFFLINE=1 .venv-hf/bin/python mac/convert/mask2former.py mac/models/Mask2FormerPerson.mlpackage
HF_HUB_OFFLINE=1 KMP_DUPLICATE_LIB_OK=TRUE .venv-da3/bin/python mac/convert/da3.py mac/models/DA3.mlpackage
```

## 4. Kompilacja do `.mlmodelc`

```
rm -rf mac/models/Mask2FormerPerson.mlmodelc mac/models/DA3.mlmodelc
for m in Mask2FormerPerson DA3; do
  DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun coremlcompiler compile mac/models/$m.mlpackage mac/models/
done
```

Kompilacja jest wymaganym etapem: aplikacja używa tylko gotowych `.mlmodelc` i sama niczego nie kompiluje. Uwaga: istniejący
`mac/models` ma pierwszeństwo przed pobranymi modelami (`Paths.models`), więc wersja deweloperska od razu używa nowych.

## 5. Sprawdzenie

Jeden przebieg na krótkim filmie (kroki 2 i 7 używają modeli; reszta jak zwykle):

```
cd mac && swift build -c release && .build/release/livesplat run <film.mov> /tmp/test-modeli
```

## 6. Paczki na serwer i manifest

Nowe modele = **nowy katalog** na serwerze (`v2`, `v3`, ...): wcześniej rozdane wersje aplikacji dalej pobierają swoje pliki z `v1`.

```
cd mac && ./package_models.sh https://files.memorooms.app/v2
```

Wynik: `mac/dist/models/*.mlmodelc.zip.partNN` (części po 100 MB) i nowy `Sources/livesplat/ModelManifest.swift` (adres, rozmiary,
sumy SHA-256 części i całości).

## 7. Wysyłka

W panelu Cloudflare R2 (kubełek za `files.memorooms.app`) wgrać **wszystkie** pliki z `mac/dist/models/` do folderu `v2/`.
Sprawdzenie, że każda część jest pod adresem i ma właściwy rozmiar:

```
grep -o 'Part(file: "[^"]*", bytes: [0-9]*' mac/Sources/livesplat/ModelManifest.swift | sed 's/Part(file: "\(.*\)", bytes: \(.*\)/\1 \2/' |
while read f b; do
  n=$(curl -sSI "https://files.memorooms.app/v2/$f" | awk 'tolower($1)=="content-length:"{print $2}' | tr -d '\r')
  [[ $n == $b ]] && echo "ok  $f" || echo "ZŁY $f: $n zamiast $b"
done
```

Pełna próba pobierania (jak na nowym Macu, do pustego katalogu):

```
LIVESPLAT_MODELS=/tmp/modele-test mac/.build/release/livesplat models
```

## 8. Aplikacja

```
cd mac && ./make_app.sh
```

Użytkownicy, którzy mają już modele `v1`, nie pobiorą nowych (aplikacja sprawdza tylko, czy pliki są); żeby wymusić aktualizację,
trzeba by zmienić nazwy modeli albo dodać wersję do katalogu modeli - tego jeszcze nie ma.
