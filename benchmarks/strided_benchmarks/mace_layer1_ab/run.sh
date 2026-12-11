#!/usr/bin/env bash
# Small front door for the page. The real commands are cargo and campaign.sh.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"

CARGO=${CARGO:-cargo}
if ! command -v "$CARGO" >/dev/null 2>&1; then
  if [ -x "$HOME/.cargo/bin/cargo" ]; then
    CARGO="$HOME/.cargo/bin/cargo"
  else
    echo "cargo not found; set CARGO or add it to PATH" >&2
    exit 1
  fi
fi

case "${1:-}" in
  setup)
    ./setup.sh
    ;;
  test)
    ./setup.sh
    CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$ROOT/target"} "$CARGO" test --release
    ;;
  build)
    ./setup.sh
    CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$ROOT/target"} "$CARGO" build --release
    ;;
  campaign)
    shift
    ./setup.sh
    ./campaign.sh "$@"
    ;;
  summarize)
    shift
    python3 summarize.py "$@"
    ;;
  *)
    echo "usage: $0 {setup|test|build|campaign|summarize}" >&2
    exit 2
    ;;
esac
