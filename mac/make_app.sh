#!/bin/zsh
# Pakiet „Memorooms.app” (okno po dwukliku, bez Terminala): kompilacja release, plik wykonywalny + Info.plist, podpis ad hoc.
set -e
cd "$(dirname "$0")"
swift build -c release
A="Memorooms.app"
rm -rf "$PWD/$A"
mkdir -p "$A/Contents/MacOS" "$A/Contents/Resources"
cp .build/release/livesplat "$A/Contents/MacOS/livesplat"
cp Resources/AppIcon.icns "$A/Contents/Resources/AppIcon.icns"   # z ../ios/tools/make_icon.swift --mac (ta sama ikona co na iPhonie)
cat > "$A/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Memorooms</string>
  <key>CFBundleDisplayName</key><string>Memorooms</string>
  <key>CFBundleIdentifier</key><string>com.memorooms.mac</string>
  <key>CFBundleExecutable</key><string>livesplat</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>LSMinimumSystemVersion</key><string>26.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
  <key>NSLocalNetworkUsageDescription</key><string>Memorooms receives recordings from your iPhone, over Wi‑Fi or directly between the devices.</string>
  <key>NSBonjourServices</key><array><string>_memorooms._tcp</string></array>
</dict></plist>
PL
codesign --force -s - "$A"
echo "gotowe: $PWD/$A"
