#!/bin/zsh
# Pakiet „Memorooms.app” (okno po dwukliku, bez Terminala): kompilacja release, plik wykonywalny + Info.plist, podpis.
# Podpis: z --notarize certyfikat „Developer ID Application” z pęku kluczy (hardened runtime, znacznik czasu), bez - ad hoc (tylko ten Mac);
# zawsze z piaskownicą (Memorooms.entitlements; ta sama aplikacja co w Mac App Store - store_app.sh).
#   ./make_app.sh              aplikacja
#   ./make_app.sh --notarize   też Memorooms.dmg do rozesłania (aplikacja + skrót do Aplikacji), podpisany i notaryzowany u Apple
#                              (profil pęku kluczy „memorooms”: xcrun notarytool store-credentials memorooms --apple-id <Apple ID>
#                              --team-id 6J97B56MD7); bilet notaryzacji dołączony do dysku i do aplikacji - otwiera się bez ostrzeżeń
set -e
cd "$(dirname "$0")"
# wersja deweloperska (bez --notarize): podpis ad hoc - certyfikat z pęku kluczy za każdym razem pyta o hasło
ID=${SIGN_ID:-}                                                          # SIGN_ID: inny podpis (store_app.sh)
[[ -z $ID && ${1:-} == --notarize ]] && ID=$(security find-identity -v -p codesigning | sed -n 's/.*"\(Developer ID Application: .*\)"/\1/p' | head -1)
if [[ ${1:-} == --notarize && -z $ID ]]; then echo "brak certyfikatu Developer ID Application w pęku kluczy"; exit 1; fi
swift build -c release
A="Memorooms.app"
rm -rf "$PWD/$A"
mkdir -p "$A/Contents/MacOS" "$A/Contents/Resources"
cp .build/release/livesplat "$A/Contents/MacOS/livesplat"
cp Resources/AppIcon.icns "$A/Contents/Resources/AppIcon.icns"   # z ../ios/tools/make_icon.swift --mac (ta sama ikona co na iPhonie)
cp -R Resources/Samples "$A/Contents/Resources/"                   # miniatury przykładów Zip-NeRF (Samples.swift)
cp Resources/container-migration.plist "$A/Contents/Resources/"   # piaskownica: dane z Application Support do kontenera (raz)
cat > "$A/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Memorooms</string>
  <key>CFBundleDisplayName</key><string>Memorooms</string>
  <key>CFBundleIdentifier</key><string>com.memorooms.ios</string>   <!-- jak na iPhonie: jedna aplikacja w App Store na obie platformy (universal purchase) -->
  <key>CFBundleExecutable</key><string>livesplat</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>CFBundleVersion</key><string>$(date +%Y%m%d%H%M)</string>
  <key>LSMinimumSystemVersion</key><string>26.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.photography</string>
  <key>ITSAppUsesNonExemptEncryption</key><false/>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSLocalNetworkUsageDescription</key><string>Memorooms receives recordings from your iPhone, over Wi‑Fi or directly between the devices.</string>
  <key>NSBonjourServices</key><array><string>_memorooms._tcp</string></array>
</dict></plist>
PL
if [[ -n $ID ]]; then
  codesign --force --options runtime --timestamp --entitlements Memorooms.entitlements --sign "$ID" "$A"
  codesign --verify --strict "$A"
else
  codesign --force --entitlements Memorooms.entitlements -s - "$A"
fi
if [[ ${1:-} == --notarize ]]; then
  # aplikacja: notaryzacja i bilet (także gdy ktoś skopiuje samą aplikację, np. AirDropem)
  rm -f app.zip; ditto -c -k --keepParent "$A" app.zip
  xcrun notarytool submit app.zip --keychain-profile memorooms --wait | tee notary.log
  rm -f app.zip
  grep -q "status: Accepted" notary.log || { echo "notaryzacja aplikacji nieudana (notary.log; szczegóły: xcrun notarytool log <id> --keychain-profile memorooms)"; exit 1; }
  xcrun stapler staple "$A"
  # dysk: aplikacja + skrót do Aplikacji, podpis, notaryzacja, bilet
  STAGE=$(mktemp -d); ditto "$A" "$STAGE/$A"; ln -s /Applications "$STAGE/Applications"
  rm -f Memorooms.dmg
  hdiutil create -volname Memorooms -srcfolder "$STAGE" -fs APFS -format ULFO -ov Memorooms.dmg >/dev/null
  rm -rf "$STAGE"
  codesign --force --timestamp --sign "$ID" Memorooms.dmg
  xcrun notarytool submit Memorooms.dmg --keychain-profile memorooms --wait | tee notary.log
  grep -q "status: Accepted" notary.log || { echo "notaryzacja dysku nieudana (notary.log)"; exit 1; }
  rm -f notary.log
  xcrun stapler staple Memorooms.dmg
  spctl --assess --type execute --verbose "$A"
  spctl --assess --type open --context context:primary-signature --verbose Memorooms.dmg
  echo "do rozesłania: $PWD/Memorooms.dmg"
fi
echo "gotowe: $PWD/$A (podpis: ${ID:-ad hoc})"
