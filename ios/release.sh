#!/bin/zsh
# Wysyłka aplikacji na iPhone'a do TestFlight (App Store Connect).
#   ./release.sh                                         archiwum + wysyłka (TEAM domyślnie 6J97B56MD7)
#   TEAM=<Team ID> ./release.sh --no-upload               tylko archiwum i .ipa (build/export) - bez wysyłki
# Wymaga: płatnego Apple Developer Program, Xcode zalogowanego na to konto (Settings > Accounts), aplikacji założonej
# w App Store Connect z identyfikatorem pakietu BUNDLE (domyślnie com.memorooms.ios).
# Numer builda = data i godzina (rośnie przy każdej wysyłce); wersja z MARKETING_VERSION w project.yml.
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
[ -d $ARCHIVE ] || { echo "archiwum nieudane"; exit 1; }
OPTS=tools/ExportOptions.plist
if [[ ${1:-} == --no-upload ]]; then
    OPTS=$OUT/ExportOptions-local.plist
    sed 's/<string>upload<\/string>/<string>export<\/string>/' tools/ExportOptions.plist > $OPTS
fi
LOG=$OUT/export-$BUILD.log
xcodebuild -exportArchive -archivePath $ARCHIVE -exportPath $OUT/export -exportOptionsPlist $OPTS -allowProvisioningUpdates > $LOG 2>&1 || true
grep -E "error|EXPORT|Upload|upload" $LOG || true
grep -q "EXPORT SUCCEEDED" $LOG || { echo "eksport/wysyłka nieudana (pełny log: $LOG); darmowy Personal Team nie może podpisywać do App Store Connect"; exit 1; }
echo "build $BUILD: $ARCHIVE"
[[ ${1:-} == --no-upload ]] && echo "ipa: $OUT/export" || echo "wysłane - w App Store Connect > TestFlight pojawi się po przetworzeniu (kilka-kilkanaście minut)"
