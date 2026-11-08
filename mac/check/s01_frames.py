"""
Porównanie kroku 1 Swift z Pythonem (stage3/steps/s01_frames.py) na tym samym filmie: <D_py> i <D_swift> po `frames`.
Kryteria (5.11): ta sama liczba klatek, obszar ważny, up_cam, ogniskowa startowa; piksele średnio |Δ| <= 1.5 (inny dekoder:
Swift Rec.709 -> RGB, ffmpeg zapisuje YUV wprost do JPEG); ostrość: korelacja >= 0.9999; klatki kluczowe (wybór kroku 2) różnią się
najwyżej o sąsiednią klatkę (±2) w <= 2 % przypadków. Czas klatek: Swift ze znaczników klatek (Python z liczby kl./s, ~0.1 % różnicy).
    .venv-da3/bin/python swift/check/s01_frames.py <D_py> <D_swift>
"""
import json, sys
import cv2, numpy as np

A, B = sys.argv[1], sys.argv[2]
a, b = json.load(open(f"{A}/video.json")), json.load(open(f"{B}/video.json")); fa, fb = a["frames"], b["frames"]
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"{'OK ' if cond else 'ŹLE'} {name} {info}")
check("liczba klatek", len(fa) == len(fb), f"{len(fa)} / {len(fb)}")
for k in ("valid_rows", "up_cam", "f", "cx", "cy", "width", "height"):
    check(k, np.allclose(a[k], b[k]), f"{a[k]} / {b[k]}")
d = [np.abs(cv2.imread(f"{A}/video/{fa[i]['file']}").astype(int) - cv2.imread(f"{B}/video/{fb[i]['file']}").astype(int)).mean() for i in range(0, len(fa), max(1, len(fa) // 20))]
check("piksele", max(d) <= 1.5, f"średnia |Δ| maks {max(d):.2f} (20 klatek)")
sa, sb = np.array([f["sharp"] for f in fa]), np.array([f["sharp"] for f in fb])
check("ostrość", np.corrcoef(sa, sb)[0, 1] >= 0.9999, f"korelacja {np.corrcoef(sa, sb)[0, 1]:.6f}, względna różnica mediana {np.median(np.abs(sb / sa - 1)):.3f}")
def sel(sh, STEP=3, SQ=.25):
    key = []
    for k in range(0, len(sh), STEP):
        k2 = max(range(k, min(k + STEP, len(sh))), key=lambda j: sh[j])
        if sh[k2] >= np.quantile(sh[max(0, k2 - 30):k2 + 31], SQ): key.append(k2)
    return set(key)
ka, kb = sel(sa), sel(sb); diff = sorted(ka - kb); far = [x for x in diff if min(abs(x - y) for y in kb) > 2]
check("klatki kluczowe", len(diff) <= 0.02 * len(ka) and not far, f"{len(ka)} / {len(kb)}, inne {len(diff)}, dalej niż ±2: {len(far)}")
dt = max(abs(x["time"] - y["time"]) / max(x["time"], 1e-9) for x, y in zip(fa[1:], fb[1:]))
check("czas klatek", dt < 0.002, f"względna różnica maks {dt:.4f}")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
