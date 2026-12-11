#!/usr/bin/env bash
# Point the tracked manifest at the two external checkouts it measures. The
# links live under the repository's `target/` (gitignored), outside this page's
# workspace root, so Cargo still finds llmlip's own workspace manifest:
#   target/mace-layer1-ab/strided-rs  -> $STRIDED_RS_DIR
#   target/mace-layer1-ab/llmlip.rs   -> $LLMLIP_DIR (default: clone here)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
REPO_ROOT=$(cd "$ROOT/../../.." && pwd)
EXT="$REPO_ROOT/target/mace-layer1-ab"

STRIDED_RS_DIR=${STRIDED_RS_DIR:-../../../../strided-rs}
LLMLIP_DIR=${LLMLIP_DIR:-}
LLMLIP_REV=6bfb0418cc5aba0a13416fd783994fa82552cc34

if [ ! -d "$STRIDED_RS_DIR/strided-basic" ] || [ ! -d "$STRIDED_RS_DIR/strided-multilinear" ]; then
  echo "STRIDED_RS_DIR=$STRIDED_RS_DIR does not look like a strided-rs checkout" >&2
  echo "set STRIDED_RS_DIR to the tree to measure" >&2
  exit 1
fi

mkdir -p "$EXT"
ln -sfn "$(cd "$STRIDED_RS_DIR" && pwd)" "$EXT/strided-rs"

if [ -z "$LLMLIP_DIR" ]; then
  LLMLIP_DIR="$EXT/llmlip.rs"
  if [ ! -d "$LLMLIP_DIR/.git" ]; then
    git clone https://github.com/mizukami-group/llmlip.rs "$LLMLIP_DIR"
    git -C "$LLMLIP_DIR" checkout "$LLMLIP_REV"
  fi
else
  LLMLIP_DIR="$(cd "$LLMLIP_DIR" && pwd)"
  if [ "$LLMLIP_DIR" != "$EXT/llmlip.rs" ]; then
    if [ -e "$EXT/llmlip.rs" ] && [ ! -L "$EXT/llmlip.rs" ]; then
      echo "$EXT/llmlip.rs is a real checkout; remove it or point LLMLIP_DIR at it" >&2
      exit 1
    fi
    ln -sfn "$LLMLIP_DIR" "$EXT/llmlip.rs"
  fi
fi

if [ ! -d "$LLMLIP_DIR/crates/llmlip" ]; then
  echo "LLMLIP_DIR=$LLMLIP_DIR does not contain crates/llmlip" >&2
  exit 1
fi

# The patch adds only the private `bench-api` feature; it is idempotent.
if git -C "$LLMLIP_DIR" apply --check "$ROOT/llmlip-bench-api.diff" >/dev/null 2>&1; then
  git -C "$LLMLIP_DIR" apply "$ROOT/llmlip-bench-api.diff"
  echo "applied llmlip-bench-api.diff to $LLMLIP_DIR"
elif git -C "$LLMLIP_DIR" apply --reverse --check "$ROOT/llmlip-bench-api.diff" >/dev/null 2>&1; then
  echo "llmlip-bench-api.diff already applied to $LLMLIP_DIR"
else
  echo "llmlip-bench-api.diff does not apply cleanly to $LLMLIP_DIR" >&2
  echo "the recorded baseline uses $LLMLIP_REV" >&2
  exit 1
fi

rev_or_unknown() {
  if [ -e "$1/.git" ]; then
    git -C "$1" rev-parse --verify -q HEAD 2>/dev/null || echo unknown
  else
    echo unknown
  fi
}

echo "strided-rs: $(rev_or_unknown "$EXT/strided-rs")"
echo "llmlip.rs:  $(rev_or_unknown "$EXT/llmlip.rs")"
