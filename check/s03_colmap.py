"""
Porównanie kroku 3 Swift z Pythonem (stage3/steps/s03_colmap.py): ten sam COLMAP na tych samych zdjęciach i maskach. COLMAP jest
wielowątkowy i nie daje dwa razy tego samego wyniku, więc kryteria (5.11) z tolerancją: te same zarejestrowane zdjęcia, ogniskowa
różna o < 0.05 %, liczba punktów o < 5 %, środki kamer po dopasowaniu podobieństwem: mediana < 0.05 % i maks < 0.5 % rozmiaru sceny.
    .venv-da3/bin/python swift/check/s03_colmap.py <D_py> <D_swift>
"""
import sys
import numpy as np
import pycolmap
a, b = (pycolmap.Reconstruction(f"{x}/colmap/model") for x in sys.argv[1:3])
def C(r):
    d = {}
    for im in r.images.values():
        cw = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world; R = cw.rotation.matrix(); d[im.name] = -R.T @ np.array(cw.translation)
    return d
ca, cb = C(a), C(b); same = sorted(ca) == sorted(cb); ks = sorted(set(ca) & set(cb))
A, B = np.array([ca[k] for k in ks]), np.array([cb[k] for k in ks]); ma, mb = A.mean(0), B.mean(0)
U, Sg, Vt = np.linalg.svd((A - ma).T @ (B - mb)); Dg = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); Rs = U @ Dg @ Vt
s = (Sg * np.diag(Dg)).sum() / ((B - mb) ** 2).sum(); res = np.linalg.norm(s * (B - mb) @ Rs.T + ma - A, axis=1); ext = np.linalg.norm(A - ma, axis=1).max()
fa, fb = list(a.cameras.values())[0].params[0], list(b.cameras.values())[0].params[0]
ok = same and abs(fb / fa - 1) < 5e-4 and abs(b.num_points3D() / a.num_points3D() - 1) < 0.05 and np.median(res) / ext < 5e-4 and res.max() / ext < 5e-3
print(f"zdjęcia {len(ca)} / {len(cb)} (te same: {same}), punkty {a.num_points3D()} / {b.num_points3D()}, ogniskowa {fa:.2f} / {fb:.2f}, "
      f"środki kamer: mediana {np.median(res) / ext * 100:.4f} %, maks {res.max() / ext * 100:.4f} % sceny")
print("WYNIK:", "zgodne" if ok else "NIEZGODNE")
