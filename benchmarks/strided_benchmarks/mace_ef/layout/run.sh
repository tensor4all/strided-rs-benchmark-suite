#!/usr/bin/env bash
# Front door of the layout study.
#   ./run.sh test              generated cases only: no model, checkout or capture
#   ./run.sh check             every side against the fixtures of `../run.sh capture`
#   ./run.sh time OUT_DIR      the timing campaign (scripts/campaign.py)
set -euo pipefail
cd "$(dirname "$0")"
WORK=$(cd ../../../.. && pwd)/target/mace-ef
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$WORK/build-layout}
FIXTURES=${FIXTURES:-$WORK/fixtures}
JOBS=${JOBS:-4}
command -v cargo >/dev/null 2>&1 || PATH="$HOME/.cargo/bin:$PATH"
build() { cargo build -q -j"$JOBS" --locked --release; }
case "${1:-}" in
  test)
    cargo test -q -j"$JOBS" --locked --profile quick
    python3 scripts/campaign.py --self-test
    ;;
  check)
    build
    for s in ${CASES:-water3 silicon32 silicon128}; do
      for dtype in f64 f32; do
        for threads in 1 4; do
          "$CARGO_TARGET_DIR/release/mace-ef-layout" check "$FIXTURES/$s-$dtype-${threads}T" "$dtype" "$threads" > /dev/null
          echo "$s $dtype ${threads}T: pass"
        done
      done
    done
    ;;
  time)
    build
    SUITE_REVISION=$(git rev-parse HEAD)$(git diff --quiet HEAD -- . ../src || echo -dirty)
    export SUITE_REVISION FIXTURES
    python3 scripts/campaign.py "$CARGO_TARGET_DIR/release/mace-ef-layout" "${2:?output directory}"
    python3 scripts/summarize.py "$2" | tee "$2/summary.md"
    ;;
  *)
    echo "usage: $0 {test|check|time OUT_DIR}" >&2
    exit 2
    ;;
esac
