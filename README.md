# Memorooms

Nagrywasz pokój iPhone'em, Mac robi z niego miejsce 3D (gaussian splatting), po którym można chodzić.

| katalog | co | budowanie |
|---|---|---|
| `mac/` | aplikacja na Maca (Swift, Metal, CoreML): cały pipeline od filmu albo katalogu zdjęć do splata, odbiór nagrań z iPhone'a, podgląd | `cd mac && ./make_app.sh` -> `mac/Memorooms.app` |
| `ios/` | aplikacja na iPhone'a: nagranie (0,5×, LiDAR, IMU) i wysyłka wprost do Maca | `cd ios && xcodegen` + Xcode; TestFlight: `TEAM=<id> ./release.sh` |

Modele CoreML (`mac/models/`, ~2,4 GB ze skompilowanymi kopiami) nie są w repozytorium: powstają z lokalnych wag skryptami `mac/convert/*.py`.
Prace badawcze (Python, dane testowe) są osobno w `~/projects/livesplat`.
