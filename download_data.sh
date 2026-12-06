#!/usr/bin/env bash
# Download and extract the project datasets (DEAM + FMA medium).
# Resumable: re-running skips finished steps and continues partial downloads.
#
# Layout:
#   data/raw/            zip archives while downloading (safe to delete after extraction)
#   data/deam/           DEAM audio, annotations, features, metadata
#   data/fma/            fma_medium audio + fma_metadata
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RAW="$ROOT/data/raw"
mkdir -p "$RAW" "$ROOT/data/deam" "$ROOT/data/fma"
trap 'rmdir "$RAW" 2>/dev/null || true' EXIT   # remove data/raw again if it is empty

DEAM_URL="https://cvml.unige.ch/databases/DEAM"
FMA_URL="https://os.unil.cloud.switch.ch/fma"

fetch() {  # url dest  -- resumable, verified against the server's size
  local url="$1" dest="$2" expected have
  expected=$(curl -sIL "$url" | grep -i '^content-length' | tail -1 | tr -dc '0-9')
  have=$(stat -c %s "$dest" 2>/dev/null || echo 0)
  if [[ "$have" == "$expected" ]]; then echo ">> $(basename "$dest") already downloaded"; return; fi
  if (( have > expected )); then echo ">> $(basename "$dest") is oversized, restarting"; rm -f "$dest"; fi
  echo ">> downloading $(basename "$dest") ($((expected / 1024 / 1024)) MB)"
  for attempt in 1 2 3 4 5; do
    curl -fL -sS -C - --retry 5 --retry-delay 10 -o "$dest" "$url" && break
    echo ">> attempt $attempt interrupted, resuming"; sleep 10
  done
  have=$(stat -c %s "$dest")
  if [[ "$have" != "$expected" ]]; then
    echo "!! $(basename "$dest"): got $have bytes, expected $expected" >&2; exit 1
  fi
}

done_already() {  # zipname destdir -- already extracted (zip may have been deleted)
  if [[ -f "$2/.extracted_${1%.zip}" ]]; then echo ">> $1 already extracted, skipping"; return 0; fi
  return 1
}

extract() {  # zip destdir
  local marker="$2/.extracted_$(basename "$1" .zip)"
  if [[ -f "$marker" ]]; then echo ">> $(basename "$1") already extracted"; return; fi
  echo ">> extracting $(basename "$1") -> $2"
  unzip -q -o "$1" -d "$2"
  touch "$marker"
}

# --- DEAM (train/test) ---
for f in DEAM_audio.zip DEAM_Annotations.zip metadata.zip features.zip; do
  if done_already "deam_$f" "$ROOT/data/deam"; then continue; fi
  fetch "$DEAM_URL/$f" "$RAW/deam_$f"
  extract "$RAW/deam_$f" "$ROOT/data/deam"
done

# --- FMA (application) ---
if done_already fma_metadata.zip "$ROOT/data/fma" && done_already fma_medium.zip "$ROOT/data/fma"; then
  echo ">> done"; du -sh "$ROOT"/data/*; exit 0
fi
fetch "$FMA_URL/fma_metadata.zip" "$RAW/fma_metadata.zip"
fetch "$FMA_URL/fma_medium.zip"   "$RAW/fma_medium.zip"

echo ">> verifying FMA checksums"
(cd "$RAW" && sha1sum -c <<'EOF'
f0df49ffe5f2a6008d7dc83c6915b31835dfe733  fma_metadata.zip
c67b69ea232021025fca9231fc1c7c1a063ab50b  fma_medium.zip
EOF
)

extract "$RAW/fma_metadata.zip" "$ROOT/data/fma"
extract "$RAW/fma_medium.zip"   "$ROOT/data/fma"

echo ">> done"
du -sh "$ROOT"/data/*
