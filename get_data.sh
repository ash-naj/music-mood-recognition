#!/usr/bin/env bash
# Linux / macOS version of get_data.ps1: downloads the prepared data (output of steps 0-3) from the
# GitHub release and unpacks it into data/.   Usage: ./get_data.sh   (or ./get_data.sh --no-baseline)
set -euo pipefail
cd "$(dirname "$0")"

URL="https://github.com/ash-naj/music-mood-recognition/releases/download/data-v1"
FILES="core.zip fma_spectrograms_1.zip fma_spectrograms_2.zip fma_spectrograms_3.zip fma_spectrograms_4.zip fma_spectrograms_5.zip"
[ "${1:-}" = "--no-baseline" ] || FILES="$FILES deam_features.zip"

mkdir -p data/_downloads
curl -L --fail -s -o data/_downloads/SHA256SUMS.txt "$URL/SHA256SUMS.txt"

for f in $FILES; do
    [ -e "data/_downloads/$f.done" ] && { echo "already done: $f"; continue; }
    echo "downloading $f ..."
    curl -L --fail -C - -o "data/_downloads/$f" "$URL/$f"
    expected=$(grep " $f\$" data/_downloads/SHA256SUMS.txt | cut -d' ' -f1)
    actual=$( (sha256sum "data/_downloads/$f" 2>/dev/null || shasum -a 256 "data/_downloads/$f") | cut -d' ' -f1)
    [ "$expected" = "$actual" ] || { rm "data/_downloads/$f"; echo "$f is damaged, run again"; exit 1; }
    echo "unpacking $f ..."
    unzip -q -o "data/_downloads/$f"
    rm "data/_downloads/$f"
    touch "data/_downloads/$f.done"
done
# final check: does every folder have the number of files it should have?
ok=1
check() { n=$(find "$1" -type f 2>/dev/null | wc -l); if [ "$n" -eq "$2" ]; then echo "OK       $1  ($n files)"; else echo "MISSING  $1  ($n of $2 files)"; ok=0; fi; }
check data/aligned 1802
check data/labels 2
check data/spectrograms/fma 24980
check data/deam/annotations 3610
[ "${1:-}" = "--no-baseline" ] || check data/deam/features 1802
for f in data/fma/fma_metadata/tracks.csv data/fma/fma_metadata/genres.csv data/spectrograms/fma_failed.txt; do
    [ -e "$f" ] && echo "OK       $f" || { echo "MISSING  $f"; ok=0; }
done
[ $ok = 1 ] && echo "All data is in place. Continue with step 4 in README.md." \
            || { echo "Something is missing. Only that part needs to be downloaded again:"
                 echo "  data/spectrograms/fma missing -> rm data/_downloads/fma_spectrograms_*.done"
                 echo "  data/deam/features missing    -> rm data/_downloads/deam_features.zip.done"
                 echo "  anything else missing         -> rm data/_downloads/core.zip.done"
                 echo "then run the script again (it skips every zip that still has its .done file)."; }
