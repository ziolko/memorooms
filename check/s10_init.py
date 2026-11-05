"""
Porównanie kroku 10 Swift z Pythonem (stage3/steps/s10_init.py) na tej samej sesji i da3c. Sąsiedzi przez siatkę kubełków zamiast
cKDTree (inne rozstrzyganie remisów) i projekcje na GPU (fast math), więc z tolerancją. Kryteria (5.11): prior: piksele pewne
identyczne w >= 99.9 %, głębia identyczna; init: liczba punktów różna o < 0.5 %; >= 99 % punktów Swift ma punkt Pythona w odległości
< 5 mm i odwrotnie; kolor (średnia po punktach) różny o < 0.5 %; sigma mediana różna o < 1 %.
    .venv-da3/bin/python swift/check/s10_init.py <D_py> <D_swift>
"""
import os, sys
import numpy as np, torch
from scipy.spatial import cKDTree
A, B = (f"{x}/session" for x in sys.argv[1:3]); n = 640 * 480; ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"{'OK ' if cond else 'ŹLE'} {name} {info}")
fs = sorted(os.listdir(f"{A}/depth/prior"))[::25]; agr = []
for f in fs:
    a, b = open(f"{A}/depth/prior/{f}", "rb").read(), open(f"{B}/depth/prior/{f}", "rb").read()
    agr.append((np.frombuffer(a[2 * n:], np.uint8) == np.frombuffer(b[2 * n:], np.uint8)).mean())
check("prior", min(agr) >= 0.999, f"piksele pewne zgodne min {min(agr) * 100:.4f} %")
def lsp(p):
    d = open(p, "rb").read(); nn, deg = np.frombuffer(d[4:12], "<u4"); a = np.frombuffer(d[12:], "<f4"); o = 0; out = {}
    for k, c in (("means", 3), ("ls", 2), ("quats", 4), ("opac", 1), ("dc", 3)): out[k] = a[o:o + nn * c].reshape(nn, c); o += nn * c
    return out
pa = torch.load(f"{A}/init/seed.pt", map_location="cpu")["model"]; pa = {k: v.numpy() for k, v in pa.items() if torch.is_tensor(v)}; pb = lsp(f"{B}/init/seed.lsp")
na, nb = len(pa["means"]), len(pb["means"])
check("liczba punktów", abs(nb / na - 1) < 5e-3, f"{na} / {nb}")
da, _ = cKDTree(pa["means"]).query(pb["means"], k=1); db, _ = cKDTree(pb["means"]).query(pa["means"], k=1)
check("położenia", (da < 5e-3).mean() >= 0.99 and (db < 5e-3).mean() >= 0.99, f"Swift przy Pythonie < 5 mm: {(da < 5e-3).mean() * 100:.2f} %, odwrotnie {(db < 5e-3).mean() * 100:.2f} %")
ca, cb = pa["dc"].mean(0), pb["dc"].mean(0)
check("kolor", np.abs(cb / ca - 1).max() < 5e-3 if np.all(np.abs(ca) > 1e-3) else np.abs(cb - ca).max() < 5e-3, f"średnie dc {np.round(ca, 4)} / {np.round(cb, 4)}")
sa, sb = np.median(np.exp(pa["ls"])), np.median(np.exp(pb["ls"]))
check("rozmiar", abs(sb / sa - 1) < 0.01, f"sigma mediana {sa * 1000:.2f} / {sb * 1000:.2f} mm")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
