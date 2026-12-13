#!/usr/bin/env bash
# Fetch the Dial2MSA-Verified corpus (Khered et al., WACL-4 2025).
# The dataset is NOT redistributed in this repository; it is the property of its
# authors and released for research use.
set -euo pipefail

DEST="${1:-data}"
TMP="$(mktemp -d)"
REPO="https://github.com/khered20/Dial2MSA-Verified.git"

echo "Cloning Dial2MSA-Verified ..."
git clone --depth 1 "$REPO" "$TMP/d2m"

if ! command -v 7z >/dev/null 2>&1; then
  echo "ERROR: 7z is required to extract test.7z."
  echo "  Debian/Ubuntu: sudo apt-get install -y p7zip-full"
  echo "  macOS:         brew install p7zip"
  exit 1
fi

( cd "$TMP/d2m" && 7z x -y test.7z >/dev/null )

mkdir -p "$DEST"
cp -r "$TMP/d2m/train" "$TMP/d2m/dev" "$TMP/d2m/test" "$DEST/"
rm -rf "$TMP"

echo "Dataset installed at: $DEST"
find "$DEST" -name '*.csv' | wc -l | xargs echo "CSV files:"
