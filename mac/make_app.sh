#!/bin/zsh
# “Memorooms.app” bundle (a window on double-click, no Terminal): release build (DEBUG=1: debug), executable + Info.plist, signature.
# Always sandboxed (Memorooms.entitlements; the same app as in the Mac App Store, uploaded by release.sh).
#   ./make_app.sh   development build, ad hoc signature (this Mac only; a keychain certificate would ask for the password every time)
# SIGN_ID=<identity> signs with a certificate instead (hardened runtime, timestamp); release.sh uses it.
# DEBUG=1: debug build - only the changed files are compiled again (seconds instead of a minute for the whole module), for work on
# the window; the code is still optimized per file (Package.swift), the pipeline somewhat slower. Not with SIGN_ID (releases).
set -e
cd "$(dirname "$0")"
ID=${SIGN_ID:-}
CONFIG=release
if [[ -n ${DEBUG:-} ]]; then
  [[ -z $ID ]] || { echo "DEBUG=1 is for development builds, not with SIGN_ID"; exit 1; }
  CONFIG=debug
fi
swift build -c $CONFIG
APP="Memorooms.app"
rm -rf "$PWD/$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp .build/$CONFIG/Memorooms "$APP/Contents/MacOS/Memorooms"
cp Resources/AppIcon.icns "$APP/Contents/Resources/AppIcon.icns"   # from ../ios/tools/make_icon.swift --mac (the same icon as on the iPhone)
cp -R Resources/Samples "$APP/Contents/Resources/"                   # Zip-NeRF sample thumbnails (Samples.swift)
cp Resources/container-migration.plist "$APP/Contents/Resources/"   # sandbox: data from Application Support into the container (once)
# the website's viewer and icons, in the website's layout (Save as Web Page: WebPage.swift)
mkdir -p "$APP/Contents/Resources/WebViewer/view/vendor"
cp ../server/website/view/index.html "$APP/Contents/Resources/WebViewer/view/"
cp ../server/website/view/vendor/playcanvas-*.min.mjs "$APP/Contents/Resources/WebViewer/view/vendor/"
cp ../server/website/favicon.png ../server/website/icon.png "$APP/Contents/Resources/WebViewer/"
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
  <key>CFBundleShortVersionString</key><string>1.0.2</string>
  <key>CFBundleVersion</key><string>$(date +%Y%m%d%H%M)</string>
  <key>LSMinimumSystemVersion</key><string>26.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.photography</string>
  <key>ITSAppUsesNonExemptEncryption</key><false/>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSLocalNetworkUsageDescription</key><string>Memorooms receives recordings from your iPhone, over Wi‑Fi or directly between the devices.</string>
  <key>NSBonjourServices</key><array><string>_memorooms._tcp</string></array>
  <!-- <session>.memorooms shared from the iPhone (RecordingPackage in shared/, exported by the iPhone app): double-click / Open With imports it -->
  <key>CFBundleDocumentTypes</key><array><dict>
    <key>CFBundleTypeName</key><string>Memorooms Recording</string>
    <key>CFBundleTypeRole</key><string>Viewer</string>
    <key>LSHandlerRank</key><string>Owner</string>
    <key>LSItemContentTypes</key><array><string>com.memorooms.recording</string></array>
  </dict></array>
  <key>UTExportedTypeDeclarations</key><array><dict>
    <key>UTTypeIdentifier</key><string>com.memorooms.recording</string>
    <key>UTTypeDescription</key><string>Memorooms Recording</string>
    <key>UTTypeConformsTo</key><array><string>public.zip-archive</string><string>public.data</string></array>
    <key>UTTypeTagSpecification</key><dict><key>public.filename-extension</key><array><string>memorooms</string></array></dict>
    <key>UTTypeIcons</key><dict>
      <key>UTTypeIconBadgeName</key><string>AppIcon</string>
      <key>UTTypeIconText</key><string>memorooms</string>
    </dict>
  </dict></array>
</dict></plist>
PL
if [[ -n $ID ]]; then
  # + Sign in with Apple (sharing): only with a certificate - the App Store signature brings the provisioning profile that allows it;
  # an ad hoc app with it would not start (development uses the sharing service's DEV_SECRET instead: Sharing.swift)
  ENTITLEMENTS="$(mktemp -d)/Memorooms.entitlements"
  cp Memorooms.entitlements "$ENTITLEMENTS"
  /usr/libexec/PlistBuddy -c "Add :com.apple.developer.applesignin array" -c "Add :com.apple.developer.applesignin:0 string Default" "$ENTITLEMENTS"
  codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" --sign "$ID" "$APP"
  codesign --verify --strict "$APP"
else
  codesign --force --entitlements Memorooms.entitlements -s - "$APP"
fi
echo "done: $PWD/$APP (signature: ${ID:-ad hoc})"
