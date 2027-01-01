#!/usr/bin/env bash
# Put llmlip.rs at the pinned revision, with the local capture patch applied, at
# target/mace-ef/llmlip.rs of this repository (gitignored). The checkout of
# ../mace_layer1_ab is another directory at another revision and is not touched.
#   LLMLIP_REPO   where to clone from (default: GitHub; a local clone works too)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
EXT=$(cd "$ROOT/../../.." && pwd)/target/mace-ef
DIR="$EXT/llmlip.rs"
PATCH="$ROOT/adapter/llmlip-ef-capture.diff"
REV=1929f8ab256257331092467f6bf90ebf1e22ba75

mkdir -p "$EXT"
if [ ! -d "$DIR/.git" ]; then
  git clone --quiet "${LLMLIP_REPO:-https://github.com/mizukami-group/llmlip.rs}" "$DIR"
  git -C "$DIR" checkout --quiet "$REV"
fi
if [ "$(git -C "$DIR" rev-parse HEAD)" != "$REV" ]; then
  echo "$DIR is not at $REV" >&2
  exit 1
fi
if [ -z "$(git -C "$DIR" status --porcelain)" ]; then
  git -C "$DIR" apply "$PATCH"
  git -C "$DIR" add --intent-to-add .
fi
# The tree has to be the pin plus exactly this patch.
if ! git -C "$DIR" diff | cmp -s - "$PATCH"; then
  echo "$DIR differs from $REV plus $(basename "$PATCH")" >&2
  exit 1
fi
python3 scripts/check_lock.py adapter/Cargo.lock "$DIR/Cargo.lock"
echo "llmlip.rs $REV + $(basename "$PATCH") in target/mace-ef/llmlip.rs"
