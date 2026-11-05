"""
Porównanie kroku 9 Swift z Pythonem (stage3/steps/s09_depth_cons.py) na tej samej sesji i da3p (próbki SplitMix64, pełna partia).
GPU w trybie fast, więc z tolerancją. Kryteria (5.11): te same klatki; głębia da3c względnie: mediana < 0.05 %, p99 < 0.5 %;
bajt źródła identyczny w >= 99.99 % pikseli.
    .venv-da3/bin/python swift/check/s09_depth_cons.py <D_py> <D_swift>
"""
import os, sys
import numpy as np
A, B = (f"{x}/session/depth/da3c" for x in sys.argv[1:3])
fa, fb = sorted(os.listdir(A)), sorted(os.listdir(B)); n = 640 * 480; rel, src = [], []
for f in fa[::10]:
    a, b = open(f"{A}/{f}", "rb").read(), open(f"{B}/{f}", "rb").read()
    za, zb = np.frombuffer(a, "<u2", n).astype(float), np.frombuffer(b, "<u2", n).astype(float); m = (za > 0) & (zb > 0)
    rel.append(np.abs(zb[m] / za[m] - 1)); src.append((np.frombuffer(a[2 * n:], np.uint8) == np.frombuffer(b[2 * n:], np.uint8)).mean())
r = np.concatenate(rel)
ok = fa == fb and np.median(r) < 5e-4 and np.percentile(r, 99) < 5e-3 and min(src) >= 0.9999
print(f"klatek {len(fa)} / {len(fb)}; głębia względnie: mediana {np.median(r) * 100:.4f} %, p99 {np.percentile(r, 99) * 100:.4f} %, maks {r.max() * 100:.3f} %; bajt źródła zgodny min {min(src) * 100:.4f} %")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
