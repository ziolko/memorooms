#!/bin/zsh
# Uploads Memorooms for Mac to App Store Connect (TestFlight on the Mac, then the Mac App Store) - like ios/release.sh.
#   ./store_app.sh               app (make_app.sh, sandbox) -> archive -> App Store signing and upload
#   ./store_app.sh --no-upload   only the archive and the signed app in build/store/export (no upload)
# Requires: the Memorooms app in App Store Connect with the macOS platform (the same identifier com.memorooms.ios as on the iPhone), Xcode signed in to team account 6J97B56MD7.
# The App Store certificate and profile are chosen by Xcode (-allowProvisioningUpdates, automatic signing). Build number = date and time.
set -euo pipefail
cd "$(dirname "$0")"
TEAM=${TEAM:-6J97B56MD7}
XCODE=${XCODE:-/Applications/Xcode.app/Contents/Developer}   # only for xcodebuild (swift build: default toolchain, like make_app.sh)
DEV=$(security find-identity -v -p codesigning | sed -n 's/.*"\(Apple Development: .*\)"/\1/p' | head -1)
[[ -n $DEV ]] || { echo "no Apple Development certificate in the keychain"; exit 1; }
SIGN_ID=$DEV ./make_app.sh
APP=Memorooms.app
plist() { /usr/libexec/PlistBuddy -c "Print :$1" $APP/Contents/Info.plist; }
BUILD=$(plist CFBundleVersion); OUT=build/store; ARCHIVE=$OUT/Memorooms-$BUILD.xcarchive
rm -rf $OUT/export; mkdir -p $ARCHIVE/Products/Applications
ditto $APP $ARCHIVE/Products/Applications/$APP
mkdir -p $ARCHIVE/dSYMs; dsymutil .build/release/livesplat -o $ARCHIVE/dSYMs/$APP.dSYM   # crash report symbols (TestFlight)
cat > $ARCHIVE/Info.plist <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>ApplicationProperties</key><dict>
    <key>ApplicationPath</key><string>Applications/$APP</string>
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
grep -q "EXPORT SUCCEEDED" $LOG || { echo "export/upload failed (full log: $LOG)"; exit 1; }
echo "build $BUILD: $ARCHIVE"
[[ $DEST == export ]] && echo "result: $OUT/export" || echo "uploaded - it will appear in App Store Connect > TestFlight (macOS) after processing"
