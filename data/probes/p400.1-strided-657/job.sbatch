#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells <1|8>}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P400_REHEARSAL:-0}"
BEFORE_SHA="05e1942ea5cf83d552a81499f5bfec75841e7a39"
AFTER_SHA="5e8ecc222a3e8468f9c8ac9c3d61624cc7293cf3"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ "$MODE" == "build" ]]; then
    echo "=== p400.1 build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
    check_host_and_power pre
    if command -v kache >/dev/null 2>&1; then
        kache doctor --verify
    fi
    python3 "$WORK_ROOT/build.py"
    IDLE_SECS="${P400_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P400_MAX_BUSY_PCT:-5.0}"
    for t in 1 8; do
        if [[ "$t" == "1" ]]; then
            PIN_CPUS="${P400_DRY_PIN_CPUS_1:-0}"
            WATCH_CPUS="${P400_DRY_WATCH_CPUS_1:-0-7}"
            OBSERVER_PIN="${P400_DRY_OBSERVER_PIN_1-15}"
        else
            PIN_CPUS="${P400_DRY_PIN_CPUS_8:-0-7}"
            WATCH_CPUS="${P400_DRY_WATCH_CPUS_8:-0-7}"
            OBSERVER_PIN="${P400_DRY_OBSERVER_PIN_8-15}"
        fi
        if [[ "$REHEARSAL" != "1" ]]; then
            check_idle_domain pre 3
        fi
        python3 "$WORK_ROOT/driver.py" \
            --mode dryrun --threads "$t" --cpus "$PIN_CPUS" \
            --watch-cpus "$WATCH_CPUS" \
            --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
            --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
            --reps 5 --min-block-ms 20 \
            --out-tsv "$WORK_ROOT/results/dryrun-t${t}.job${JOB_ID}.tsv" \
            --out-jsonl "$WORK_ROOT/results/dryrun-t${t}.job${JOB_ID}.jsonl"
        if [[ "$REHEARSAL" != "1" ]]; then
            check_idle_domain post 1
        fi
    done
    check_host_and_power post
    echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
    exit 0
fi

if [[ "$MODE" == "cells" ]]; then
    THREADS="${2:?usage: job.sbatch cells <1|8>}"
    case "$THREADS" in
        1)
            PIN_CPUS="0"
            WATCH_CPUS="0-7"
            OBSERVER_PIN="15"
            ;;
        8)
            PIN_CPUS="0-7"
            WATCH_CPUS="0-7"
            OBSERVER_PIN="15"
            ;;
        *)
            echo "ERROR: unsupported threads $THREADS" >&2
            exit 2
            ;;
    esac
    PIN_CPUS="${P400_PIN_CPUS:-$PIN_CPUS}"
    WATCH_CPUS="${P400_WATCH_CPUS:-$WATCH_CPUS}"
    OBSERVER_PIN="${P400_OBSERVER_PIN-$OBSERVER_PIN}"
    IDLE_SECS="${P400_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P400_MAX_BUSY_PCT:-5.0}"
    ROUNDS="${P400_ROUNDS:-3}"
    REPS="${P400_REPS:-11}"
    MIN_BLOCK_MS="${P400_MIN_BLOCK_MS:-50}"
    echo "=== p400.1 cells threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none}"
    check_host_and_power pre
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
        --watch-cpus "$WATCH_CPUS" \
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
