#!/bin/zsh
# Modele do pobrania przy pierwszym uruchomieniu: models/<nazwa>.mlmodelc -> zip (ditto) pocięty na części po 100 MB
# (panel Cloudflare R2 przyjmuje najwyżej 300 MB; części pozwalają też wznowić przerwane pobieranie):
# dist/models/<nazwa>.mlmodelc.zip.partNN + sumy SHA-256 (części i całości) w Sources/livesplat/ModelManifest.swift.
# Potem: wgrać wszystkie pliki z dist/models pod <adres>/ i przebudować aplikację (./make_app.sh).
# Zmiana modeli = nowy katalog na serwerze (np. .../models-v2/), żeby stare wersje aplikacji dalej pobierały swoje pliki.
# użycie: ./package_models.sh <adres katalogu z częściami, np. https://pub-xxxx.r2.dev/models-v1>
set -e
cd "$(dirname "$0")"
BASE="${1:?podaj adres katalogu, pod którym będą części}"
BASE="${BASE%/}"
NAMES=(Mask2FormerPerson DA3)
PART=100000000
OUT=dist/models
rm -rf "$OUT"; mkdir -p "$OUT"
M=Sources/livesplat/ModelManifest.swift
{
  echo "// Wygenerowane przez package_models.sh ($(date +%Y-%m-%d)) - nie edytować ręcznie."
  echo "enum ModelManifest {"
  echo "    struct Part { let file: String; let bytes: Int64; let sha256: String }"
  echo "    struct File { let name: String; let bytes: Int64; let sha256: String; let parts: [Part] }"
  echo "    static let base = \"$BASE\""
  echo "    static let files: [File] = ["
} > "$M.tmp"
sha() { shasum -a 256 "$1" | cut -d' ' -f1 }
for n in $NAMES; do
  [[ -d models/$n.mlmodelc ]] || { echo "brak models/$n.mlmodelc"; exit 1 }
  z="$OUT/$n.mlmodelc.zip"
  ditto -c -k --keepParent "models/$n.mlmodelc" "$z"
  bytes=$(stat -f %z "$z"); sum=$(sha "$z")
  split -b $PART -a 2 "$z" "$z.split."
  echo "        File(name: \"$n\", bytes: $bytes, sha256: \"$sum\", parts: [" >> "$M.tmp"
  i=0
  for s in "$z".split.*; do
    p=$(printf "%s.part%02d" "$z" $i); mv "$s" "$p"
    echo "            Part(file: \"$(basename $p)\", bytes: $(stat -f %z "$p"), sha256: \"$(sha "$p")\")," >> "$M.tmp"
    i=$((i + 1))
  done
  echo "        ])," >> "$M.tmp"
  rm "$z"
  echo "$n: $bytes B w $i częściach, $sum"
done
{ echo "    ]"; echo "}"; } >> "$M.tmp"
mv "$M.tmp" "$M"
echo "gotowe: wgraj wszystkie pliki z $OUT pod $BASE/; manifest: $M"
