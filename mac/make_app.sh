#!/bin/zsh
# “Memorooms.app” bundle (a window on double-click, no Terminal): release build, executable + Info.plist, signature.
# Signature: with --notarize the “Developer ID Application” certificate from the keychain (hardened runtime, timestamp), without - ad hoc (this Mac only);
# always sandboxed (Memorooms.entitlements; the same app as in the Mac App Store - store_app.sh).
#   ./make_app.sh              app
#   ./make_app.sh --notarize   also Memorooms.dmg for distribution (app + Applications shortcut), signed and notarized by Apple
#                              (keychain profile “memorooms”: xcrun notarytool store-credentials memorooms --apple-id <Apple ID>
#                              --team-id 6J97B56MD7); notarization ticket stapled to the disk image and the app - opens without warnings
set -e
cd "$(dirname "$0")"
# development build (without --notarize): ad hoc signature - the keychain certificate asks for the password every time
ID=${SIGN_ID:-}                                                          # SIGN_ID: a different signature (store_app.sh)
if [[ ${1:-} == --notarize ]]; then
  # first "Developer ID Application: ..." identity in the keychain (unless SIGN_ID is set)
  [[ -z $ID ]] && ID=$(security find-identity -v -p codesigning | sed -n 's/.*"\(Developer ID Application: .*\)"/\1/p' | head -1)
  if [[ -z $ID ]]; then echo "no Developer ID Application certificate in the keychain"; exit 1; fi
fi
swift build -c release
APP="Memorooms.app"
rm -rf "$PWD/$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/livesplat "$APP/Contents/MacOS/livesplat"
cp Resources/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"   # from ../ios/tools/make_icon.swift --mac (the same icon as on the iPhone)
cp -R Resources/Samples "$APP/Contents/Resources/"                   # Zip-NeRF sample thumbnails (Samples.swift)
cp Resources/container-migration.plist "$APP/Contents/Resources/"   # sandbox: data from Application Support into the container (once)
cat > "$APP/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Memorooms</string>
  <key>CFBundleDisplayName</key><string>Memorooms</string>
  <key>CFBundleIdentifier</key><string>com.memorooms.ios</string>   <!-- as on the iPhone: one App Store app for both platforms (universal purchase) -->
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
  codesign --force --options runtime --timestamp --entitlements Memorooms.entitlements --sign "$ID" "$APP"
  codesign --verify --strict "$APP"
else
  codesign --force --entitlements Memorooms.entitlements -s - "$APP"
fi
if [[ ${1:-} == --notarize ]]; then
  # app: notarization and ticket (also for when someone copies just the app, e.g. via AirDrop)
  rm -f app.zip; ditto -c -k --keepParent "$APP" app.zip
  xcrun notarytool submit app.zip --keychain-profile memorooms --wait | tee notary.log
  rm -f app.zip
  grep -q "status: Accepted" notary.log || { echo "app notarization failed (notary.log; details: xcrun notarytool log <id> --keychain-profile memorooms)"; exit 1; }
  xcrun stapler staple "$APP"
  # disk image: app + Applications shortcut, signature, notarization, ticket
  STAGE=$(mktemp -d); ditto "$APP" "$STAGE/$APP"; ln -s /Applications "$STAGE/Applications"
  rm -f Memorooms.dmg
  hdiutil create -volname Memorooms -srcfolder "$STAGE" -fs APFS -format ULFO -ov Memorooms.dmg >/dev/null
  rm -rf "$STAGE"
  codesign --force --timestamp --sign "$ID" Memorooms.dmg
  xcrun notarytool submit Memorooms.dmg --keychain-profile memorooms --wait | tee notary.log
  grep -q "status: Accepted" notary.log || { echo "disk image notarization failed (notary.log)"; exit 1; }
  rm -f notary.log
  xcrun stapler staple Memorooms.dmg
  spctl --assess --type execute --verbose "$APP"
  spctl --assess --type open --context context:primary-signature --verbose Memorooms.dmg
  echo "for distribution: $PWD/Memorooms.dmg"
fi
echo "done: $PWD/$APP (signature: ${ID:-ad hoc})"
