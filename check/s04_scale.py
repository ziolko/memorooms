"""
Porównanie kroku 4 Swift z Pythonem (stage3/steps/s04_scale.py) na tym samym modelu COLMAP i klatkach.
Kryteria (5.11): ta sama liczba zdjęć, skala na zdjęcie względnie < 1e-4 (CoreML vs torch), skala końcowa < 1e-5.
    .venv-da3/bin/python swift/check/s04_scale.py <D_py> <D_swift>
"""
import json, sys
import numpy as np
a, b = (json.load(open(f"{x}/colmap/metric_scale.json")) for x in sys.argv[1:3])
pa, pb = np.array(a["per_image"]), np.array(b["per_image"])
ok = len(pa) == len(pb) and np.abs(pb / pa - 1).max() < 1e-4 and abs(b["scale"] / a["scale"] - 1) < 1e-5
print(f"skala {a['scale']:.6f} / {b['scale']:.6f}, zdjęć {len(pa)} / {len(pb)}, na zdjęcie maks względnie {np.abs(pb / pa - 1).max() if len(pa) == len(pb) else float('nan'):.2e}")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
