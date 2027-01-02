#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells|dryrun}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P462_REHEARSAL:-0}"
BEFORE_SHA="e444120b872dba2a186de3bb5553e3d48f83e8ce"
AFTER_SHA="86d8b55671434c1f324b79ba8053e3b4c8dec4bf"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ "$MODE" == "build" ]]; then
    echo "=== p462.2 build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
    check_host_and_power pre
    if command -v kache >/dev/null 2>&1; then
        kache doctor --verify
    fi
    python3 "$WORK_ROOT/build.py"
    DRY_T=4
    DRY_CPUS="0-3"
    if [[ "$REHEARSAL" != "1" ]]; then
        WATCH_CPUS="$DRY_CPUS"
        OBSERVER_PIN=15
        IDLE_SECS=3
        MAX_BUSY_PCT=5.0
        check_idle_domain pre 3
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode dryrun --threads "$DRY_T" --cpus "$DRY_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --out-tsv "$WORK_ROOT/results/dryrun.job${JOB_ID}.tsv" \
        --out-jsonl "$WORK_ROOT/results/dryrun.job${JOB_ID}.jsonl"
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain post 1
    fi
    check_host_and_power post
    echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
    exit 0
fi

if [[ "$MODE" == "dryrun" ]]; then
    echo "=== p462.2 dryrun job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    python3 "$WORK_ROOT/driver.py" \
        --mode dryrun --threads 4 --cpus "0-3" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --out-tsv "$WORK_ROOT/results/dryrun.job${JOB_ID}.tsv" \
        --out-jsonl "$WORK_ROOT/results/dryrun.job${JOB_ID}.jsonl"
    exit 0
fi

if [[ "$MODE" == "cells" ]]; then
    THREADS="${2:?usage: job.sbatch cells <1|8>}"
    case "$THREADS" in
        1)
            PIN_CPUS="0"
            WATCH_CPUS="0"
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
    PIN_CPUS="${P462_PIN_CPUS:-$PIN_CPUS}"
    WATCH_CPUS="${P462_WATCH_CPUS:-$WATCH_CPUS}"
    OBSERVER_PIN="${P462_OBSERVER_PIN-$OBSERVER_PIN}"
    IDLE_SECS="${P462_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P462_MAX_BUSY_PCT:-5.0}"
    echo "=== p462.2 cells threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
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
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --rounds 3 --only-short \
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
