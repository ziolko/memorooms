#!/bin/zsh
# Pakiet „Lived In.app” (okno po dwukliku, bez Terminala): kompilacja release, plik wykonywalny + Info.plist, podpis ad hoc.
set -e
cd "$(dirname "$0")"
swift build -c release
A="Lived In.app"
rm -rf "$PWD/$A"
mkdir -p "$A/Contents/MacOS" "$A/Contents/Resources"
cp .build/release/livesplat "$A/Contents/MacOS/livesplat"
cat > "$A/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Lived In</string>
  <key>CFBundleDisplayName</key><string>Lived In</string>
  <key>CFBundleIdentifier</key><string>app.livedin</string>
  <key>CFBundleExecutable</key><string>livesplat</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>15.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
</dict></plist>
PL
codesign --force -s - "$A"
echo "gotowe: $PWD/$A"
