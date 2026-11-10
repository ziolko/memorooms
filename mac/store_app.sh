#!/bin/zsh
# Wysyłka Memorooms na Maca do App Store Connect (TestFlight na Macu, potem Mac App Store) - jak ios/release.sh.
#   ./store_app.sh               aplikacja (make_app.sh, piaskownica) -> archiwum -> podpis sklepowy i wysyłka
#   ./store_app.sh --no-upload   tylko archiwum i podpisana aplikacja w build/store/export (bez wysyłki)
# Wymaga: aplikacji Memorooms w App Store Connect z platformą macOS (ten sam identyfikator com.memorooms.ios co na iPhonie), Xcode zalogowanego na konto zespołu 6J97B56MD7.
# Certyfikat i profil sklepowy dobiera Xcode (-allowProvisioningUpdates, podpis automatyczny). Numer builda = data i godzina.
set -euo pipefail
cd "$(dirname "$0")"
TEAM=${TEAM:-6J97B56MD7}
XCODE=${XCODE:-/Applications/Xcode.app/Contents/Developer}   # tylko dla xcodebuild (swift build: domyślne narzędzia, jak make_app.sh)
DEV=$(security find-identity -v -p codesigning | sed -n 's/.*"\(Apple Development: .*\)"/\1/p' | head -1)
[[ -n $DEV ]] || { echo "brak certyfikatu Apple Development w pęku kluczy"; exit 1; }
SIGN_ID=$DEV ./make_app.sh
A=Memorooms.app
plist() { /usr/libexec/PlistBuddy -c "Print :$1" $A/Contents/Info.plist; }
BUILD=$(plist CFBundleVersion); OUT=build/store; ARCHIVE=$OUT/Memorooms-$BUILD.xcarchive
rm -rf $OUT/export; mkdir -p $ARCHIVE/Products/Applications
ditto $A $ARCHIVE/Products/Applications/$A
mkdir -p $ARCHIVE/dSYMs; dsymutil .build/release/livesplat -o $ARCHIVE/dSYMs/$A.dSYM   # symbole raportów awarii (TestFlight)
cat > $ARCHIVE/Info.plist <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>ApplicationProperties</key><dict>
    <key>ApplicationPath</key><string>Applications/$A</string>
    <key>Architectures</key><array><string>arm64</string></array>
    <key>CFBundleIdentifier</key><string>$(plist CFBundleIdentifier)</string>
    <key>CFBundleShortVersionString</key><string>$(plist CFBundleShortVersionString)</string>
    <key>CFBundleVersion</key><string>$BUILD</string>
    <key>SigningIdentity</key><string>$DEV</string>
    <key>Team</key><string>$TEAM</string>
  </dict>
  <key>ArchiveVersion</key><integer>2</integer>
  <key>CreationDate</key><date>$(date -u +%Y-%m-%dT%H:%M:%SZ)</date>
  <key>Name</key><string>Memorooms</string>
  <key>SchemeName</key><string>Memorooms</string>
</dict></plist>
PL
DEST=upload; [[ ${1:-} == --no-upload ]] && DEST=export
cat > $OUT/ExportOptions.plist <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>method</key><string>app-store-connect</string>
  <key>destination</key><string>$DEST</string>
  <key>teamID</key><string>$TEAM</string>
  <key>signingStyle</key><string>automatic</string>
  <key>manageAppVersionAndBuildNumber</key><false/>
  <key>uploadSymbols</key><true/>
</dict></plist>
PL
LOG=$OUT/export-$BUILD.log
DEVELOPER_DIR=$XCODE xcodebuild -exportArchive -archivePath $ARCHIVE -exportPath $OUT/export -exportOptionsPlist $OUT/ExportOptions.plist -allowProvisioningUpdates > $LOG 2>&1 || true
grep -E "error|EXPORT|Upload|upload" $LOG || true
grep -q "EXPORT SUCCEEDED" $LOG || { echo "eksport/wysyłka nieudana (pełny log: $LOG)"; exit 1; }
echo "build $BUILD: $ARCHIVE"
[[ $DEST == export ]] && echo "wynik: $OUT/export" || echo "wysłane - w App Store Connect > TestFlight (macOS) pojawi się po przetworzeniu"
