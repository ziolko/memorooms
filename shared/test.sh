#!/bin/zsh
# Runs the package tests. With only the Command Line Tools selected (xcode-select -p), SwiftPM can't locate the platform and
# doesn't add the swift-testing framework paths, so `swift test` fails with "no such module 'Testing'"; this adds them.
set -e
cd "${0:A:h}"
DEV=$(xcode-select -p)
if [[ $DEV == */CommandLineTools ]]; then
  F=$DEV/Library/Developer/Frameworks L=$DEV/Library/Developer/usr/lib
  exec swift test -Xswiftc -F$F -Xlinker -F$F -Xlinker -rpath -Xlinker $F -Xlinker -rpath -Xlinker $L "$@"
fi
exec swift test "$@"
