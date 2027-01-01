#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells <1>}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P436_REHEARSAL:-0}"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ "$MODE" == "build" ]]; then
    echo "=== p436.1-671-eec452ed build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
    check_host_and_power pre
    if command -v kache >/dev/null 2>&1; then
        kache doctor --verify
    fi
    python3 "$WORK_ROOT/build.py"
    BEFORE_SHA="$(awk -F'\t' '$1=="before"{print $2}' "$WORK_ROOT/logs/revisions.tsv")"
    AFTER_SHA="$(awk -F'\t' '$1=="after"{print $2}' "$WORK_ROOT/logs/revisions.tsv")"
    echo "revisions: before=$BEFORE_SHA after=$AFTER_SHA"
    PIN_CPUS="${P436_DRY_PIN_CPUS:-0}"
    WATCH_CPUS="${P436_DRY_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P436_DRY_OBSERVER_PIN-8-15}"
    IDLE_SECS="${P436_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P436_MAX_BUSY_PCT:-5.0}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode dryrun --threads 1 --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --rounds 1 --reps 5 --min-block-ms 20 \
        --out-tsv "$WORK_ROOT/results/dryrun.job${JOB_ID}.tsv" \
        --out-jsonl "$WORK_ROOT/results/dryrun.job${JOB_ID}.jsonl"
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain post 1
    fi
    check_host_and_power post
    echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
    exit 0
fi

if [[ "$MODE" == "cells" ]]; then
    THREADS="${2:?usage: job.sbatch cells <1>}"
    case "$THREADS" in
        1) DEFAULT_PIN_CPUS="0" ;;
        *)
            echo "ERROR: unsupported threads $THREADS" >&2
            exit 2
            ;;
    esac
    PIN_CPUS="${P436_PIN_CPUS:-$DEFAULT_PIN_CPUS}"
    WATCH_CPUS="${P436_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P436_OBSERVER_PIN-8-15}"
    IDLE_SECS="${P436_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P436_MAX_BUSY_PCT:-5.0}"
    ROUNDS="${P436_ROUNDS:-3}"
    REPS="${P436_REPS:-11}"
    MIN_BLOCK_MS="${P436_MIN_BLOCK_MS:-50}"
    REPEAT="${P436_REPEAT:-0}"
    CELLS_FILTER="${P436_CELLS:-}"
    if [[ "$REPEAT" == "1" ]]; then
        OUT_BASE="threads${THREADS}-repeat-job${JOB_ID}"
        BITWISE_OUT="$WORK_ROOT/results/bitwise-repeat.tsv"
    else
        OUT_BASE="threads${THREADS}.job${JOB_ID}"
        BITWISE_OUT="$WORK_ROOT/results/bitwise.tsv"
    fi
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    BEFORE_SHA="$(awk -F'\t' '$1=="before"{print $2}' "$WORK_ROOT/logs/revisions.tsv")"
    AFTER_SHA="$(awk -F'\t' '$1=="after"{print $2}' "$WORK_ROOT/logs/revisions.tsv")"
    echo "=== p436.1-671-eec452ed cells threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    echo "before=$BEFORE_SHA after=$AFTER_SHA"
    echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none} rounds=$ROUNDS reps=$REPS min_block_ms=$MIN_BLOCK_MS repeat=$REPEAT cells_filter=${CELLS_FILTER:-all}"
    check_host_and_power pre
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    EXTRA_ARGS=()
    if [[ -n "$CELLS_FILTER" ]]; then
        EXTRA_ARGS+=(--cells "$CELLS_FILTER")
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --rounds "$ROUNDS" --reps "$REPS" --min-block-ms "$MIN_BLOCK_MS" \
        "${EXTRA_ARGS[@]}" --bitwise-out "$BITWISE_OUT" \
        --out-tsv "$WORK_ROOT/results/${OUT_BASE}.tsv" \
        --out-jsonl "$WORK_ROOT/results/${OUT_BASE}.jsonl"
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain post 1
    fi
    check_host_and_power post
    MIN_MHZ="$(python3 - "$WORK_ROOT/results/${OUT_BASE}.jsonl" <<'PY'
import json, sys
vals = []
with open(sys.argv[1]) as fh:
    for line in fh:
        d = json.loads(line)
        if d.get("mhz_min") == d.get("mhz_min"):
            vals.append(float(d["mhz_min"]))
print(f"{min(vals):.3f}" if vals else "nan")
PY
)"
    echo "freq_check: min_mhz=$MIN_MHZ floor=2850.0 (recorded, not a refusal)"
    echo "THREADS_OK threads=$THREADS job=$JOB_ID"
    exit 0
fi

echo "ERROR: unknown mode $MODE" >&2
exit 2
