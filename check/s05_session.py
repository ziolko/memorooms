"""
Porównanie kroku 5 Swift z Pythonem (stage3/steps/s05_session.py) na tym samym modelu COLMAP, skali, klatkach i maskach.
Kryteria (5.11): te same klatki (nazwy, źródła, czasy); pozy: środki < 0.5 mm, obroty < 0.01° (pion z RANSAC z innym generatorem
losowym); K < 1e-9; tex 640×480 bit w bit (zmniejszenie jak cv2 INTER_AREA, JPEG przez libjpeg-turbo jak cv2.imwrite); maski
identyczne; punkty: te same zdjęcia i liczby, położenia < 1e-3 px, głębie < 0.5 mm.
    .venv-da3/bin/python swift/check/s05_session.py <D_py> <D_swift>
"""
import json, sys
import cv2, numpy as np

A, B = (f"{x}/session" for x in sys.argv[1:3])
ia, ib = json.load(open(f"{A}/index.json")), json.load(open(f"{B}/index.json"))
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"{'OK ' if cond else 'ŹLE'} {name} {info}")
check("klatki", [(x["name"], x["src"]) for x in ia["images"]] == [(x["name"], x["src"]) for x in ib["images"]], f"{len(ia['images'])} / {len(ib['images'])}")
check("czasy", max(abs(x["t"] - y["t"]) for x, y in zip(ia["images"], ib["images"])) < 1e-9)
check("K", np.abs(np.array(ia["K"]) - ib["K"]).max() < 1e-9, f"{ia['K']} / {ib['K']}")
Ma = np.array([np.array(x["c2w"]).reshape(4, 4) for x in ia["images"]]); Mb = np.array([np.array(x["c2w"]).reshape(4, 4) for x in ib["images"]])
dc = np.linalg.norm(Ma[:, :3, 3] - Mb[:, :3, 3], axis=1) * 1000
da = np.degrees(np.arccos(np.clip((np.einsum("nij,nij->n", Ma[:, :3, :3], Mb[:, :3, :3]) - 1) / 2, -1, 1)))
check("pozy", dc.max() < 0.5 and da.max() < 0.01, f"środki maks {dc.max():.4f} mm, obroty maks {da.max():.5f}°")
tx = [np.abs(cv2.imread(f"{A}/tex/{x['name']}").astype(int) - cv2.imread(f"{B}/tex/{x['name']}").astype(int)).max() for x in ia["images"][::25]]
check("tex", max(tx) == 0, f"maks |Δ| {max(tx)} (co 25. klatka)")
mk = [(cv2.imread(f"{A}/masks/{x['name'][:-4]}.png", 0) != cv2.imread(f"{B}/masks/{x['name'][:-4]}.png", 0)).sum() for x in ia["images"][::25]]
check("maski", max(mk) == 0, f"różnych pikseli maks {max(mk)}")
pa, pb = json.load(open(f"{A}/points.json")), json.load(open(f"{B}/points.json"))
same = sorted(pa) == sorted(pb) and all(len(pa[k]) == len(pb[k]) for k in pa)
d = np.concatenate([np.abs(np.array(pa[k]) - np.array(pb[k])) for k in pa]) if same else np.full((1, 3), np.inf)
check("punkty", same and d[:, :2].max() < 1e-3 and d[:, 2].max() < 5e-4, f"{sum(len(v) for v in pa.values())} / {sum(len(v) for v in pb.values())}, maks |Δ| uv {d[:, :2].max():.2e} px, z {d[:, 2].max():.2e} m")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
