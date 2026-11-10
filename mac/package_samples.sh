#!/bin/zsh
# Przykładowe wspomnienia (Samples.swift): filmy ze zdjęć Zip-NeRF (Barron i in., Google Research, CC BY 4.0) pocięte na części po 100 MB
# (panel Cloudflare R2 przyjmuje najwyżej 300 MB; części pozwalają wznowić pobieranie) + sumy SHA-256 w Sources/livesplat/SampleManifest.swift.
# Filmy: dist/samples/<id>.mov (HEVC, wszystkie klatki, z ../livesplat/data/external/zipnerf/<id>_run/video.mov):
#   ffmpeg -i <źródło> -c:v libx265 -crf 21 -preset medium -tag:v hvc1 -pix_fmt yuv420p -an dist/samples/<id>.mov
# Miniatury: Resources/Samples/<id>.jpg. Potem: wgrać wszystkie pliki z dist/samples/parts pod <adres>/ i przebudować aplikację.
# użycie: ./package_samples.sh <adres katalogu z częściami, np. https://files.memorooms.app/samples>
set -e
cd "$(dirname "$0")"
BASE="${1:?podaj adres katalogu, pod którym będą części}"
BASE="${BASE%/}"
IDS=(alameda berlin london nyc)
typeset -A TITLES; TITLES=(alameda "Alameda" berlin "Berlin" london "London" nyc "New York")
PART=100000000
SRC=dist/samples; OUT=dist/samples/parts
rm -rf "$OUT"; mkdir -p "$OUT"
M=Sources/livesplat/SampleManifest.swift
{
  echo "// Wygenerowane przez package_samples.sh ($(date +%Y-%m-%d)) - nie edytować ręcznie."
  echo "enum SampleManifest {"
  echo "    static let base = \"$BASE\""
  echo "    static let samples: [Samples.Item] = ["
} > "$M.tmp"
sha() { shasum -a 256 "$1" | cut -d' ' -f1 }
for id in $IDS; do
  f="$SRC/$id.mov"; [[ -f $f ]] || { echo "brak $f"; exit 1 }
  [[ -f Resources/Samples/$id.jpg ]] || { echo "brak Resources/Samples/$id.jpg"; exit 1 }
  bytes=$(stat -f %z "$f"); sum=$(sha "$f")
  secs=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")
  split -b $PART -a 2 "$f" "$OUT/$id.mov.split."
  echo "        .init(id: \"$id\", title: \"${TITLES[$id]}\", seconds: $secs, bytes: $bytes, sha256: \"$sum\", parts: [" >> "$M.tmp"
  i=0
  for s in "$OUT/$id.mov".split.*; do
    p=$(printf "%s/%s.mov.part%02d" "$OUT" "$id" $i); mv "$s" "$p"
    echo "            .init(file: \"$(basename $p)\", bytes: $(stat -f %z "$p"), sha256: \"$(sha "$p")\")," >> "$M.tmp"
    i=$((i + 1))
  done
  echo "        ])," >> "$M.tmp"
  echo "$id: $bytes B w $i częściach"
done
{ echo "    ]"; echo "}"; } >> "$M.tmp"
mv "$M.tmp" "$M"
echo "gotowe: wgraj wszystkie pliki z $OUT pod $BASE/; manifest: $M"
