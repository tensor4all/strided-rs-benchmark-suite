#!/usr/bin/env bash
# Front door of the page. `smoke` needs no checkout, model or GPU; the other
# modes need `setup` and DATA, a directory with models/mp0b.e3rs and inputs/.
#   ./run.sh smoke | setup | build | capture | check | ef | time [OUT_DIR]
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
WORK=$(cd ../../.. && pwd)/target/mace-ef
JOBS=${JOBS:-4}
CASES=${CASES:-"water3 silicon32 silicon128 silicon1024"}
EF="$WORK/build-ef/release/ef"
LAYER="$WORK/build-layer/release/layer"
FIXTURES=${FIXTURES:-$WORK/fixtures}
command -v cargo >/dev/null 2>&1 || PATH="$HOME/.cargo/bin:$PATH"
MACE_EF_SUITE_REVISION=$(git rev-parse HEAD)$(git diff --quiet HEAD -- . || echo -dirty)
export MACE_EF_SUITE_REVISION

model() { echo "${DATA:?set DATA to the directory with models/ and inputs/}/models/mp0b.e3rs"; }
kind() { case $1 in silicon*) echo pbc ;; *) echo molecule ;; esac; }
edges() { case $1 in silicon128) echo 5888 ;; silicon1024) echo 47104 ;; *) echo "" ;; esac; }

case "${1:-}" in
  smoke)
    CARGO_TARGET_DIR="$WORK/build-core" cargo test -q -j"$JOBS" --locked --release
    CARGO_TARGET_DIR="$WORK/build-core" cargo run -q -j"$JOBS" --locked --release -- smoke
    ;;
  setup)
    ./setup.sh
    ;;
  build)
    ./setup.sh
    cd adapter
    # Two builds on purpose: the full-model timing binary has no capture code.
    CARGO_TARGET_DIR="$WORK/build-ef" cargo build -j"$JOBS" --locked --release --bin ef
    CARGO_TARGET_DIR="$WORK/build-layer" cargo build -j"$JOBS" --locked --release --features capture --bin layer
    ;;
  capture)
    mkdir -p "$FIXTURES"
    for s in $CASES; do
      for dtype in f64 f32; do
        for threads in 1 4; do
          "$LAYER" capture "$(model)" "$DATA/inputs/$s.extxyz" 0 "$dtype" direct "$threads" "$FIXTURES/$s-$dtype-${threads}T"
        done
      done
    done
    ;;
  check)
    for s in $CASES; do
      for dtype in f64 f32; do
        for threads in 1 4; do
          "$LAYER" check "$(model)" "$FIXTURES/$s-$dtype-${threads}T" "$threads"
        done
      done
    done
    ;;
  ef)
    # REFERENCE: rows of scripts/torch_reference.py, one SYSTEM.jsonl per input.
    out=${2:?output directory}
    mkdir "$out"
    for s in $CASES; do
      for threads in 1 4; do
        for dtype in f64 f32; do
          "$EF" run "$(model)" "$DATA/inputs/$s.extxyz" "$dtype" direct "$threads" "$out/$s-$dtype-$threads.jsonl"
        done
      done
      for threads in 1 4; do
        if [ -n "${REFERENCE:-}" ]; then
          python3 scripts/check_ef.py "$REFERENCE/$s.jsonl" "$out/$s-f64-$threads.jsonl" f64 "$(kind "$s")" direct_analytic_native $(edges "$s")
        fi
        python3 scripts/check_ef.py "$out/$s-f64-1.jsonl" "$out/$s-f32-$threads.jsonl" f32 "$(kind "$s")" direct_analytic_native $(edges "$s")
      done
    done
    ;;
  time)
    shift
    EF="$EF" LAYER="$LAYER" FIXTURES="$FIXTURES" MODEL="$(model)" scripts/campaign.sh "$@"
    ;;
  *)
    echo "usage: $0 {smoke|setup|build|capture|check|ef OUT_DIR|time OUT_DIR}" >&2
    exit 2
    ;;
esac
