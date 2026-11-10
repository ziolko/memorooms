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
BUILD=$(date +%Y%m%d%H%M)
OUT=build; ARCHIVE=$OUT/Memorooms-$BUILD.xcarchive
mkdir -p $OUT
xcodegen --quiet
xcodebuild -project LiveSplatCapture.xcodeproj -scheme LiveSplatCapture -configuration Release \
    -destination 'generic/platform=iOS' -archivePath $ARCHIVE -allowProvisioningUpdates \
    DEVELOPMENT_TEAM=$TEAM PRODUCT_BUNDLE_IDENTIFIER=$BUNDLE CURRENT_PROJECT_VERSION=$BUILD \
    archive | grep -E "error:|warning: .*sign|ARCHIVE" || true
[ -d $ARCHIVE ] || { echo "archive failed"; exit 1; }
OPTS=tools/ExportOptions.plist
if [[ ${1:-} == --no-upload ]]; then
    OPTS=$OUT/ExportOptions-local.plist
    sed 's/<string>upload<\/string>/<string>export<\/string>/' tools/ExportOptions.plist > $OPTS
fi
LOG=$OUT/export-$BUILD.log
xcodebuild -exportArchive -archivePath $ARCHIVE -exportPath $OUT/export -exportOptionsPlist $OPTS -allowProvisioningUpdates > $LOG 2>&1 || true
grep -E "error|EXPORT|Upload|upload" $LOG || true
grep -q "EXPORT SUCCEEDED" $LOG || { echo "export/upload failed (full log: $LOG); a free Personal Team cannot sign for App Store Connect"; exit 1; }
echo "build $BUILD: $ARCHIVE"
[[ ${1:-} == --no-upload ]] && echo "ipa: $OUT/export" || echo "uploaded - it will appear in App Store Connect > TestFlight after processing (usually a few to fifteen minutes)"
