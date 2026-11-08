"""
Porównanie kroku 11 Swift z Pythonem (stage3/steps/s11_train.py): ten sam start (init/seed.lsp), ta sama kolejność klatek i szum
(SplitMix64), ale GPU w trybie fast i sumy atomowe, więc przebiegi rozchodzą się jak dwa przebiegi samego Pythona - porównanie
statystyczne. Kryteria (5.11): liczba gaussianów różna o < 2 %; PSNR renderu (640×480, poza maską) na co 10. klatce sesji vs zdjęcie:
średnie różne o < 0.1 dB.
    .venv-da3/bin/python swift/check/s11_train.py <sesja D> <splat_py.lsp> <splat_swift.lsp>
"""
import json, math, sys
import cv2, numpy as np, torch
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "..", "livesplat", "stage3", "lib"))   # projekt badawczy obok (~/projects/livesplat)
import render as RD
from model import Gaussians
D, A, B = sys.argv[1:4]; S = f"{D}/session"
idx = json.load(open(f"{S}/index.json")); K = tuple(idx["K"]); ims = idx["images"][::10]
res = {}
for nm, p in (("python", A), ("swift", B)):
    m = Gaussians.load_lsp(p); ps = []
    for im in ims:
        c = np.array(im["c2w"]).reshape(4, 4); Rm = c[:3, :3].T
        with torch.no_grad():
            rgb = RD.render(m, torch.tensor(Rm, dtype=torch.float32, device="mps"), torch.tensor(-Rm @ c[:3, 3], dtype=torch.float32, device="mps"), K, 640, 480)["rgb"]
        r = (rgb.clamp(0, 1).cpu().numpy() * 255 + 0.5).astype(np.uint8)[:, :, ::-1].astype(float)
        ph = cv2.imread(f"{S}/tex/{im['name']}").astype(float); mk = cv2.imread(f"{S}/masks/{im['name'][:-4]}.png", 0) > 127
        ps.append(10 * math.log10(255 ** 2 / max(((r - ph) ** 2)[mk].mean(), 1e-9)))
    res[nm] = (m.n, np.array(ps))
(na, pa), (nb, pb) = res["python"], res["swift"]
ok = abs(nb / na - 1) < 0.02 and abs(pb.mean() - pa.mean()) < 0.1
print(f"gaussianów {na} / {nb}; PSNR (co 10. klatka, {len(pa)}): {pa.mean():.3f} / {pb.mean():.3f} dB, różnica na klatkę mediana {np.median(pb - pa):+.3f} dB")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
