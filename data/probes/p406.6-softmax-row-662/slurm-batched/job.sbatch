#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells|dryrun}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P406_REHEARSAL:-0}"
BEFORE_SHA="e444120b872dba2a186de3bb5553e3d48f83e8ce"
AFTER_SHA="6bc1d7bce7c52a3918ca756a35c4e09f0a197b51"

mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ "$MODE" == "build" ]]; then
    echo "=== p406.6 batched-repeat build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
    check_host_and_power pre
    if command -v kache >/dev/null 2>&1; then
        kache doctor --verify
    fi
    python3 "$WORK_ROOT/build.py" --work-root "$WORK_ROOT"
    check_host_and_power post
    echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
    exit 0
fi

if [[ "$MODE" == "dryrun" || "$MODE" == "cells" ]]; then
    THREADS="${2:-8}"
    case "$THREADS" in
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
    PIN_CPUS="${P406_PIN_CPUS:-$PIN_CPUS}"
    WATCH_CPUS="${P406_WATCH_CPUS:-$WATCH_CPUS}"
    OBSERVER_PIN="${P406_OBSERVER_PIN-$OBSERVER_PIN}"
    IDLE_SECS="${P406_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P406_MAX_BUSY_PCT:-5.0}"
    ROUNDS="${P406_ROUNDS:-5}"
    OUT_STEM="threads${THREADS}"
    if [[ "$MODE" == "dryrun" ]]; then
        OUT_STEM="dryrun"
    fi

    echo "=== p406.6 batched-repeat $MODE threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none} rounds=$ROUNDS"
    check_host_and_power pre
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    python3 "$WORK_ROOT/driver.py" \
        --work-root "$WORK_ROOT" \
        --mode "$MODE" --threads "$THREADS" --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --rounds "$ROUNDS" \
        --out-tsv "$WORK_ROOT/results/${OUT_STEM}.job${JOB_ID}.tsv" \
        --out-jsonl "$WORK_ROOT/results/${OUT_STEM}.job${JOB_ID}.jsonl"
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain post 1
    fi
    check_host_and_power post
    MIN_MHZ="$(python3 - "$WORK_ROOT/results/${OUT_STEM}.job${JOB_ID}.jsonl" <<'PY'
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
    echo "THREADS_OK mode=$MODE threads=$THREADS job=$JOB_ID"
    exit 0
fi

echo "ERROR: unknown mode $MODE" >&2
exit 2
