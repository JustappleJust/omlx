#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="${1:-$root/build/macos-vision/macos-vision}"
mkdir -p "$(dirname "$output")"
xcrun --sdk macosx swiftc -O -target arm64-apple-macosx15.0 \
    "$root/omlx/native/MacOSVision.swift" -o "$output"
