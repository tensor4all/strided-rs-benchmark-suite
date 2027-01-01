#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells <threads>}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P400_REHEARSAL:-0}"
BEFORE_SHA="57da104e8bbe549342012520f620c89cdf3948c4"
AFTER_SHA="b1e1beb714fe8050aecf329adc1a41bb8be4af4b"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ "$MODE" == "build" ]]; then
    echo "=== p400.3-657-b1e1beb7 build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
    check_host_and_power pre
    if command -v kache >/dev/null 2>&1; then
        kache doctor --verify
    fi
    python3 "$WORK_ROOT/build.py"
    PIN_CPUS="${P400_DRY_PIN_CPUS_1:-0}"
    WATCH_CPUS="${P400_DRY_WATCH_CPUS_1:-0-7}"
    OBSERVER_PIN="${P400_DRY_OBSERVER_PIN_1-15}"
    IDLE_SECS="${P400_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P400_MAX_BUSY_PCT:-5.0}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode dryrun --threads 1 --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --after-bin "$WORK_ROOT/slot/bin/norm_probe-after" --after-link main \
        --cells-a "$WORK_ROOT/cells-1t.txt" \
        --cells-b "$WORK_ROOT/cells-1t.txt" \
        --paths-out "$WORK_ROOT/results/paths-dryrun.job${JOB_ID}.tsv" \
        --reps 5 --min-block-ms 20 \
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
    THREADS="${2:?usage: job.sbatch cells <threads>}"
    case "$THREADS" in
        1) CELLS="$WORK_ROOT/cells-1t.txt"; DEFAULT_PIN="0" ;;
        4) CELLS="$WORK_ROOT/cells-4t.txt"; DEFAULT_PIN="0-3" ;;
        *) echo "ERROR: p400.3 measures threads 1 and 4 only, got $THREADS" >&2; exit 2 ;;
    esac
    PIN_CPUS="${P400_PIN_CPUS:-$DEFAULT_PIN}"
    WATCH_CPUS="${P400_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P400_OBSERVER_PIN-15}"
    IDLE_SECS="${P400_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P400_MAX_BUSY_PCT:-5.0}"
    ROUNDS_A="${P400_ROUNDS_A:-3}"
    ROUNDS_B="${P400_ROUNDS_B:-3}"
    REPS="${P400_REPS:-11}"
    MIN_BLOCK_MS="${P400_MIN_BLOCK_MS:-50}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    echo "=== p400.3-657-b1e1beb7 cells threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none} rounds_a=$ROUNDS_A rounds_b=$ROUNDS_B reps=$REPS min_block_ms=$MIN_BLOCK_MS cells=$CELLS"
    check_host_and_power pre
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    OUT_JSONL="$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.jsonl"
    python3 "$WORK_ROOT/driver.py" \
        --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --after-bin "$WORK_ROOT/slot/bin/norm_probe-after" --after-link main \
        --cells-a "$CELLS" \
        --cells-b "$CELLS" \
        --rounds-a "$ROUNDS_A" --rounds-b "$ROUNDS_B" \
        --reps "$REPS" --min-block-ms "$MIN_BLOCK_MS" \
        --paths-out "$WORK_ROOT/results/paths-threads${THREADS}.job${JOB_ID}.tsv" \
        --out-tsv "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.tsv" \
        --out-jsonl "$OUT_JSONL"
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain post 1
    fi
    check_host_and_power post
    MIN_MHZ="$(python3 - "$OUT_JSONL" <<'PY'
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
    echo "CELLS_OK threads=$THREADS job=$JOB_ID"
    exit 0
fi

echo "ERROR: unknown mode $MODE" >&2
exit 2
