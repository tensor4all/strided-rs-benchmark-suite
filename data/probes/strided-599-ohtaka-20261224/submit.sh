#!/bin/bash
# Dry-run-first submit wrapper for the single ohtaka F1cpu A/B job (strided-rs#599, p142.8).
#
# Usage:
#   ./submit.sh --dry-run
#   DRIVER_DIR=... EXEC_KIND=team EXEC_BUDGET=4 PIN_CPUS=0-3 ./submit.sh --submit
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SBATCH_SCRIPT="$HERE/run_ab.sbatch"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-$HOME/work/strided-599-ohtaka-20261224}"
MODE="dry-run"

case "${1:-}" in
    ""|--dry-run) MODE="dry-run" ;;
    --submit)     MODE="submit" ;;
    *)
        echo "Usage: $0 [--dry-run|--submit]" >&2
        exit 2
        ;;
esac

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
    echo "Dry run passed. Not submitting (pass --submit only after holds are cleared)."
    exit 0
fi

if [[ -z "${DRIVER_DIR:-}" || -z "${EXEC_KIND:-}" || -z "${EXEC_BUDGET:-}" || -z "${PIN_CPUS:-}" ]]; then
    echo "Refusing to submit: set DRIVER_DIR, EXEC_KIND, EXEC_BUDGET, and PIN_CPUS first." >&2
    exit 2
fi

echo "=== SUBMIT (one exclusive F1cpu job, <= 40 min) ==="
sbatch --parsable \
    --export="ALL,CAMPAIGN_ROOT=$CAMPAIGN_ROOT,DRIVER_DIR=$DRIVER_DIR,EXEC_KIND=$EXEC_KIND,EXEC_BUDGET=$EXEC_BUDGET,PIN_CPUS=$PIN_CPUS" \
    "${COMMON_ARGS[@]}" \
    "$SBATCH_SCRIPT"
