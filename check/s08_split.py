"""
Porównanie kroku 8 Swift z Pythonem (stage3/steps/s08_split.py) na tej samej sesji i głębi da3p (losowanie pikseli SplitMix64 w obu).
Kryteria (5.11): te same dobre klatki i podział; zgodność na klatkę różna o < 0.002 (Float32 MPS vs CPU: pojedyncze próbki na brzegu piksela).
    .venv-da3/bin/python swift/check/s08_split.py <D_py> <D_swift>
"""
import json, sys
import numpy as np
A, B = (f"{x}/session" for x in sys.argv[1:3])
ga, gb = json.load(open(f"{A}/good_frames.json")), json.load(open(f"{B}/good_frames.json"))
sa, sb = json.load(open(f"{A}/split.json")), json.load(open(f"{B}/split.json"))
d = np.array([abs((ga["agree"][k] or 0) - (gb["agree"][k] or 0)) for k in ga["agree"]])
none_same = all((ga["agree"][k] is None) == (gb["agree"][k] is None) for k in ga["agree"])
ok = ga["good"] == gb["good"] and sa["train"] == sb["train"] and none_same and d.max() < 0.002
print(f"dobre klatki {len(ga['good'])} / {len(gb['good'])}, ten sam podział: {sa['train'] == sb['train']}; zgodność na klatkę maks |Δ| {d.max():.5f}, mediana {np.median(d):.5f}")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
