"""
Porównanie kroku 7 Swift z Pythonem (stage3/steps/s07_depth.py) na tej samej sesji. DA3 w CoreML liczy w Float16 (torch w Float32),
więc z tolerancją. Kryteria (5.11): te same klatki; głębia da3p względnie: mediana < 0.2 %, p99 < 2 %; piksele z głębią i bajt źródła
identyczne w >= 99.9 %.
    .venv-da3/bin/python swift/check/s07_depth.py <D_py> <D_swift>
"""
import os, sys
import numpy as np
A, B = (f"{x}/session/depth/da3p" for x in sys.argv[1:3])
fa, fb = sorted(os.listdir(A)), sorted(os.listdir(B)); n = 640 * 480; rel, cov = [], []
for f in fa[::10]:
    a, b = open(f"{A}/{f}", "rb").read(), open(f"{B}/{f}", "rb").read()
    za, zb = np.frombuffer(a, "<u2", n).astype(float), np.frombuffer(b, "<u2", n).astype(float); m = (za > 0) & (zb > 0)
    rel.append(np.abs(zb[m] / za[m] - 1)); cov.append(((za > 0) == (zb > 0)).mean() * (np.frombuffer(a[2 * n:], np.uint8) == np.frombuffer(b[2 * n:], np.uint8)).mean())
r = np.concatenate(rel)
ok = fa == fb and np.median(r) < 2e-3 and np.percentile(r, 99) < 2e-2 and min(cov) >= 0.999
print(f"klatek {len(fa)} / {len(fb)}; głębia względnie: mediana {np.median(r) * 100:.3f} %, p99 {np.percentile(r, 99) * 100:.3f} %, maks {r.max() * 100:.2f} %; piksele/źródło zgodne min {min(cov) * 100:.3f} %")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
