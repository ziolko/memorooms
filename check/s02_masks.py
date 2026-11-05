"""
Porównanie kroku 2 Swift z Pythonem (stage3/steps/s02_masks.py) na tych samych klatkach (Swift uruchomiony na <D_py>/video).
Kryteria (5.11): klatki kluczowe identyczne; maski: zgodność pikseli >= 99.9 % na każdej klatce. Wejście sieci jest
bit w bit jak w Pythonie (JPEG przez libjpeg-turbo jak PIL, zmiana rozmiaru jak Pillow); zostają różnice obliczeń CoreML / torch
(~1e-7). Uwaga: dekoder JPEG Apple (ImageIO) dawał wejście różne o ±1-2 poziomy i na klatkach z przedmiotem bliskim progu „osoba”
(poduszka) maskę różną o 10 % kadru - sieć jest na tych klatkach niestabilna.
    .venv-da3/bin/python swift/check/s02_masks.py <D_py> <D_swift>
"""
import json, sys
import cv2, numpy as np

A, B = sys.argv[1], sys.argv[2]
ka, kb = json.load(open(f"{A}/keyframes.json")), json.load(open(f"{B}/keyframes.json"))
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"{'OK ' if cond else 'ŹLE'} {name} {info}")
check("klatki kluczowe", ka["key"] == kb["key"], f"{len(ka['key'])} / {len(kb['key'])}")
fr = json.load(open(f"{A}/video.json"))["frames"]; agree = []
for k in ka["key"]:
    n = fr[k]["file"][:-4]; x = cv2.imread(f"{A}/masks/{n}.png", 0); y = cv2.imread(f"{B}/masks/{n}.png", 0)
    agree.append(((x > 127) == (y > 127)).mean())
agree = np.array(agree)
check("maski", agree.min() >= 0.999, f"zgodność pikseli: średnio {agree.mean() * 100:.4f} %, najgorsza klatka {agree.min() * 100:.3f} %, klatek < 99.99 %: {(agree < 0.9999).sum()}")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
