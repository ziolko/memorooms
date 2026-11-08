# Modele CoreML dla Lived In na Maca

Aplikacja używa trzech sieci w CoreML (`mac/models/*.mlpackage`, razem ~2,5 GB, poza gitem). Przy pierwszym użyciu każda
kompiluje się do `*.mlmodelc` obok. Te skrypty robią je z wag Hugging Face; konwersja działa bez sieci, gdy wagi są już
w pamięci podręcznej HF (`~/.cache/huggingface`).

| plik w `mac/models/` | skrypt | wagi HF | krok |
|---|---|---|---|
| `Mask2FormerPerson.mlpackage` | `mask2former.py` | `facebook/mask2former-swin-tiny-coco-panoptic` | 2: maski osób |
| `DepthMetric.mlpackage` | `depth_metric.py` | `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` | 4: skala (tylko `LSP_SCALE=da2`) |
| `DA3.mlpackage` | `da3.py` | `depth-anything/DA3-LARGE-1.1` | 7: głębia |

## Środowiska (raz)

Dwa osobne, bo Depth Anything 3 potrzebuje nowszego torcha niż konwersja modeli transformers. Polecenia z katalogu `livedin/`:

```
python3.9  -m venv .venv-hf  && .venv-hf/bin/pip  install -r mac/convert/requirements-hf.txt
python3.12 -m venv .venv-da3 && .venv-da3/bin/pip install -r mac/convert/requirements-da3.txt
```

## Wagi (raz, wymaga sieci)

```
.venv-hf/bin/huggingface-cli download facebook/mask2former-swin-tiny-coco-panoptic
.venv-hf/bin/huggingface-cli download depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf
.venv-da3/bin/hf download depth-anything/DA3-LARGE-1.1
```

## Konwersja

```
HF_HUB_OFFLINE=1 .venv-hf/bin/python mac/convert/mask2former.py mac/models/Mask2FormerPerson.mlpackage
HF_HUB_OFFLINE=1 .venv-hf/bin/python mac/convert/depth_metric.py mac/models/DepthMetric.mlpackage
HF_HUB_OFFLINE=1 KMP_DUPLICATE_LIB_OK=TRUE .venv-da3/bin/python mac/convert/da3.py mac/models/DA3.mlpackage
```

Po nowej konwersji usuń stare `mac/models/*.mlmodelc`, żeby aplikacja skompilowała modele od nowa.

Obecne modele zrobiono w środowiskach `~/projects/livesplat/.venv` (= `.venv-hf`) i `~/projects/livesplat/.venv-da3`
z dokładnie tymi wersjami.
