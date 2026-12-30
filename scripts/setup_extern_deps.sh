#!/usr/bin/env bash
# Materialise extern/strided-rs (the measured strided-rs checkout).
#
#   setup_extern_deps.sh            # from pins/strided-rs.rev, via a clone
#   setup_extern_deps.sh <dir>      # symlink an existing checkout at <dir>
set -euo pipefail
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
LINK="$PROJECT_DIR/extern/strided-rs"
if [[ $# -ge 1 ]]; then
    DIR="$(cd "$1" && pwd -P)"
    [[ -d "$DIR/strided-nn" && -d "$DIR/strided-kernel" ]] || {
        echo "ERROR: $DIR is not a strided-rs checkout" >&2; exit 1; }
    mkdir -p "$PROJECT_DIR/extern"
    rm -rf "$LINK"
    ln -sfn "$DIR" "$LINK"
    echo "extern/strided-rs -> $DIR ($(git -C "$DIR" rev-parse --short HEAD))"
    exit 0
fi
REV="$(grep -v '^#' "$PROJECT_DIR/pins/strided-rs.rev" | tr -d '[:space:]')"
[[ -n "$REV" ]] || { echo "ERROR: pins/strided-rs.rev is empty" >&2; exit 1; }
mkdir -p "$PROJECT_DIR/extern"
if [[ -d "$LINK/.git" ]]; then
    git -C "$LINK" fetch -q origin
else
    rm -f "$LINK"
    git clone -q https://github.com/tensor4all/strided-rs "$LINK"
fi
git -C "$LINK" checkout -q "$REV"
echo "extern/strided-rs at $REV ($(git -C "$LINK" log --oneline -1))"
