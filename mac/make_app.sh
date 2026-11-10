#!/bin/zsh
# “Memorooms.app” bundle (a window on double-click, no Terminal): release build, executable + Info.plist, signature.
# Always sandboxed (Memorooms.entitlements; the same app as in the Mac App Store, uploaded by release.sh).
#   ./make_app.sh   development build, ad hoc signature (this Mac only; a keychain certificate would ask for the password every time)
# SIGN_ID=<identity> signs with a certificate instead (hardened runtime, timestamp); release.sh uses it.
set -e
cd "$(dirname "$0")"
ID=${SIGN_ID:-}
swift build -c release
APP="Memorooms.app"
rm -rf "$PWD/$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/release/Memorooms "$APP/Contents/MacOS/Memorooms"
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
  <key>CFBundleExecutable</key><string>Memorooms</string>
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
echo "done: $PWD/$APP (signature: ${ID:-ad hoc})"
