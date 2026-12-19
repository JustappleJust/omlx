#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

skip_unsupported_sdk=0
if [ "${1:-}" = "--skip-unsupported-sdk" ]; then
    skip_unsupported_sdk=1
    shift
fi

sdk_version="$(xcrun --sdk macosx --show-sdk-version)"
if [ "${sdk_version%%.*}" -lt 26 ]; then
    message="macos-transcribe requires macOS SDK 26 or newer (found $sdk_version)."
    if [ "$skip_unsupported_sdk" -eq 1 ]; then
        printf 'Skipping helper: %s\n' "$message" >&2
        exit 0
    fi
    printf '%s\n' "$message" >&2
    exit 1
fi

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
output="${1:-$root/build/macos-transcribe/macos-transcribe}"
mkdir -p "$(dirname "$output")"
xcrun --sdk macosx swiftc -O -parse-as-library -target arm64-apple-macosx26.0 \
    "$root/omlx/native/MacOSTranscribe.swift" -o "$output"
