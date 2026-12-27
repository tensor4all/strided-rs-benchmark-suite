#!/bin/bash
# Dry-run-first submit wrapper for the single ohtaka F1cpu A/B job (strided-rs#599, p142.8).
#
# Usage:
#   ./submit.sh --dry-run
#   ./submit.sh --submit
#   ./submit.sh --select-only   # dry run, then a CPU-selection job (no build, no timing)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SBATCH_SCRIPT="$HERE/run_ab.sbatch"
DRIVER_DIR="${DRIVER_DIR:-$HERE/driver}"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-$HOME/work/strided-599-ohtaka-20261224}"
STRIDED_REPO="${STRIDED_REPO:-$CAMPAIGN_ROOT/strided-rs}"
MODE="dry-run"

case "${1:-}" in
    ""|--dry-run) MODE="dry-run" ;;
    --submit)     MODE="submit" ;;
    --select-only) MODE="select-only" ;;
    *)
        echo "Usage: $0 [--dry-run|--submit|--select-only]" >&2
        exit 2
        ;;
esac

if [[ "$MODE" != "select-only" && ! -f "$DRIVER_DIR/Cargo.toml" ]]; then
    echo "Refusing to proceed: DRIVER_DIR missing Cargo.toml: $DRIVER_DIR" >&2
    exit 2
fi

mkdir -p "$CAMPAIGN_ROOT/logs"

COMMON_ARGS=(
    -p F1cpu
    -N 1
    -n 1
    -c 128
    --exclusive
    --time=00:40:00
    -J strided599-ab
    -D "$CAMPAIGN_ROOT"
    -o "$CAMPAIGN_ROOT/logs/%x.%j.out"
    -e "$CAMPAIGN_ROOT/logs/%x.%j.err"
)

echo "=== DRY RUN (sbatch --test-only) ==="
sbatch --test-only "${COMMON_ARGS[@]}" "$SBATCH_SCRIPT"

if [[ "$MODE" == "dry-run" ]]; then
    echo "Dry run passed. Pass --submit to submit the single F1cpu job."
    exit 0
fi

if [[ "$MODE" == "select-only" ]]; then
    echo "=== SUBMIT (CPU selection only, <= 5 min) ==="
    sbatch --parsable --export="ALL,SELECT_ONLY=1" \
        "${COMMON_ARGS[@]}" --time=00:05:00 -J strided599-select \
        "$SBATCH_SCRIPT"
    exit 0
fi

echo "=== SUBMIT (one exclusive F1cpu job, <= 40 min) ==="
sbatch --parsable \
    --export="ALL,CAMPAIGN_ROOT=$CAMPAIGN_ROOT,DRIVER_DIR=$DRIVER_DIR,STRIDED_REPO=$STRIDED_REPO" \
    "${COMMON_ARGS[@]}" \
    "$SBATCH_SCRIPT"
