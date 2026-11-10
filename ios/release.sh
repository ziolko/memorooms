#!/bin/zsh
# Uploads the iPhone app to TestFlight (App Store Connect).
#   ./release.sh                                         archive + upload (TEAM defaults to 6J97B56MD7)
#   TEAM=<Team ID> ./release.sh --no-upload               archive and .ipa only (build/export) - no upload
# Requires: a paid Apple Developer Program membership, Xcode signed in to that account (Settings > Accounts), an app created
# in App Store Connect with bundle identifier BUNDLE (default com.memorooms.ios).
# Build number = date and time (increases with every upload); version from MARKETING_VERSION in project.yml.
set -euo pipefail
cd "$(dirname "$0")"
TEAM=${TEAM:-6J97B56MD7}
BUNDLE=${BUNDLE:-com.memorooms.ios}
export DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
NO_UPLOAD=false
if [[ ${1:-} == --no-upload ]]; then NO_UPLOAD=true; fi
BUILD=$(date +%Y%m%d%H%M)
BUILD_DIR=build; ARCHIVE=$BUILD_DIR/Memorooms-$BUILD.xcarchive
mkdir -p $BUILD_DIR
xcodegen --quiet
xcodebuild -project MemoroomsCapture.xcodeproj -scheme MemoroomsCapture -configuration Release \
    -destination 'generic/platform=iOS' -archivePath $ARCHIVE -allowProvisioningUpdates \
    DEVELOPMENT_TEAM=$TEAM PRODUCT_BUNDLE_IDENTIFIER=$BUNDLE CURRENT_PROJECT_VERSION=$BUILD \
    archive | grep -E "error:|warning: .*sign|ARCHIVE" || true
[ -d $ARCHIVE ] || { echo "archive failed"; exit 1; }
EXPORT_OPTIONS=tools/ExportOptions.plist
if $NO_UPLOAD; then
    # same options, but with method "export" (save the .ipa locally) instead of "upload"
    EXPORT_OPTIONS=$BUILD_DIR/ExportOptions-local.plist
    sed 's/<string>upload<\/string>/<string>export<\/string>/' tools/ExportOptions.plist > $EXPORT_OPTIONS
fi
EXPORT_LOG=$BUILD_DIR/export-$BUILD.log
xcodebuild -exportArchive -archivePath $ARCHIVE -exportPath $BUILD_DIR/export -exportOptionsPlist $EXPORT_OPTIONS -allowProvisioningUpdates > $EXPORT_LOG 2>&1 || true
grep -E "error|EXPORT|Upload|upload" $EXPORT_LOG || true
grep -q "EXPORT SUCCEEDED" $EXPORT_LOG || { echo "export/upload failed (full log: $EXPORT_LOG); a free Personal Team cannot sign for App Store Connect"; exit 1; }
echo "build $BUILD: $ARCHIVE"
if $NO_UPLOAD; then
    echo "ipa: $BUILD_DIR/export"
else
    echo "uploaded - it will appear in App Store Connect > TestFlight after processing (usually a few to fifteen minutes)"
fi
