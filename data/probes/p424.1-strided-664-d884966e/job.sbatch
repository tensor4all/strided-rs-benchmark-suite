#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells <1|8>}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P424_REHEARSAL:-0}"
BEFORE_SHA="6bc1d7bce7c52a3918ca756a35c4e09f0a197b51"
AFTER_SHA="d884966e7facc1dc3677616a49d56e0e1c808bfe"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ "$MODE" == "build" ]]; then
    echo "=== p424.1-664-d884966e build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
    check_host_and_power pre
    if command -v kache >/dev/null 2>&1; then
        kache doctor --verify
    fi
    python3 "$WORK_ROOT/build.py"
    PIN_CPUS="${P424_DRY_PIN_CPUS:-0}"
    WATCH_CPUS="${P424_DRY_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P424_DRY_OBSERVER_PIN-15}"
    IDLE_SECS="${P424_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P424_MAX_BUSY_PCT:-5.0}"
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
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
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
    THREADS="${2:?usage: job.sbatch cells <1|8>}"
    case "$THREADS" in
        1) DEFAULT_PIN_CPUS="0" ;;
        8) DEFAULT_PIN_CPUS="0-7" ;;
        *)
            echo "ERROR: unsupported threads $THREADS" >&2
            exit 2
            ;;
    esac
    PIN_CPUS="${P424_PIN_CPUS:-$DEFAULT_PIN_CPUS}"
    WATCH_CPUS="${P424_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P424_OBSERVER_PIN-15}"
    IDLE_SECS="${P424_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P424_MAX_BUSY_PCT:-5.0}"
    ROUNDS="${P424_ROUNDS:-3}"
    REPS="${P424_REPS:-11}"
    MIN_BLOCK_MS="${P424_MIN_BLOCK_MS:-50}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    echo "=== p424.1-664-d884966e cells threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none} rounds=$ROUNDS reps=$REPS min_block_ms=$MIN_BLOCK_MS"
    check_host_and_power pre
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --rounds "$ROUNDS" --reps "$REPS" --min-block-ms "$MIN_BLOCK_MS" \
        --out-tsv "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.tsv" \
        --out-jsonl "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.jsonl"
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain post 1
    fi
    check_host_and_power post
    MIN_MHZ="$(python3 - "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.jsonl" <<'PY'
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
