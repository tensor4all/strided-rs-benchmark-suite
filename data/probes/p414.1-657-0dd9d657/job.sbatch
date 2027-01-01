#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells <linkA|linkB>}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P414_REHEARSAL:-0}"
BEFORE_SHA="57da104e8bbe549342012520f620c89cdf3948c4"
AFTER_SHA="0dd9d6579f5a540de566cb5a2d15b96009dee746"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ "$MODE" == "build" ]]; then
    echo "=== p414.1-657-0dd9d657 build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
    check_host_and_power pre
    if command -v kache >/dev/null 2>&1; then
        kache doctor --verify
    fi
    python3 "$WORK_ROOT/build.py"
    PIN_CPUS="${P414_DRY_PIN_CPUS_1:-0}"
    WATCH_CPUS="${P414_DRY_WATCH_CPUS_1:-0-7}"
    OBSERVER_PIN="${P414_DRY_OBSERVER_PIN_1-15}"
    IDLE_SECS="${P414_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P414_MAX_BUSY_PCT:-5.0}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode dryrun --threads 1 --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --after-bin "$WORK_ROOT/slot/bin/norm_probe-after-linkA" --after-link linkA \
        --cells-a "$WORK_ROOT/cells-a.txt" \
        --cells-b "$WORK_ROOT/cells-b.txt" \
        --cells-c "$WORK_ROOT/cells-c.txt" \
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
    LINK="${2:?usage: job.sbatch cells <linkA|linkB>}"
    THREADS="${3:-1}"
    if [[ "$THREADS" != "1" ]]; then
        echo "ERROR: p414.1 measures 1 thread only, got $THREADS" >&2
        exit 2
    fi
    PIN_CPUS="${P414_PIN_CPUS:-0}"
    WATCH_CPUS="${P414_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P414_OBSERVER_PIN-15}"
    IDLE_SECS="${P414_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P414_MAX_BUSY_PCT:-5.0}"
    ROUNDS_A="${P414_ROUNDS_A:-3}"
    ROUNDS_B="${P414_ROUNDS_B:-3}"
    ROUNDS_C="${P414_ROUNDS_C:-5}"
    REPS="${P414_REPS:-11}"
    MIN_BLOCK_MS="${P414_MIN_BLOCK_MS:-50}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    echo "=== p414.1-657-0dd9d657 cells link=$LINK threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none} rounds_a=$ROUNDS_A rounds_b=$ROUNDS_B rounds_c=$ROUNDS_C reps=$REPS min_block_ms=$MIN_BLOCK_MS"
    check_host_and_power pre
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    if [[ "$LINK" == "linkA" ]]; then
        python3 "$WORK_ROOT/driver.py" \
            --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
            --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
            --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
            --after-bin "$WORK_ROOT/slot/bin/norm_probe-after-linkA" --after-link linkA \
            --cells-a "$WORK_ROOT/cells-a.txt" \
            --cells-b "$WORK_ROOT/cells-b.txt" \
            --cells-c "$WORK_ROOT/cells-c.txt" \
            --rounds-a "$ROUNDS_A" --rounds-b "$ROUNDS_B" --rounds-c "$ROUNDS_C" \
            --reps "$REPS" --min-block-ms "$MIN_BLOCK_MS" \
            --paths-out "$WORK_ROOT/results/paths.job${JOB_ID}.tsv" \
            --out-tsv "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.tsv" \
            --out-jsonl "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.jsonl"
        OUT_JSONL="$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.jsonl"
    elif [[ "$LINK" == "linkB" ]]; then
        python3 "$WORK_ROOT/driver.py" \
            --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
            --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
            --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
            --after-bin "$WORK_ROOT/slot/bin/norm_probe-after-linkB" --after-link linkB \
            --cells-a "$WORK_ROOT/cells-linkb.txt" \
            --cells-b "$WORK_ROOT/cells-linkb.txt" \
            --rounds-a "$ROUNDS_A" --rounds-b "$ROUNDS_B" \
            --reps "$REPS" --min-block-ms "$MIN_BLOCK_MS" \
            --paths-out "$WORK_ROOT/results/paths-linkB.job${JOB_ID}.tsv" \
            --out-tsv "$WORK_ROOT/results/linkB-threads${THREADS}.job${JOB_ID}.tsv" \
            --out-jsonl "$WORK_ROOT/results/linkB-threads${THREADS}.job${JOB_ID}.jsonl"
        OUT_JSONL="$WORK_ROOT/results/linkB-threads${THREADS}.job${JOB_ID}.jsonl"
    else
        echo "ERROR: unknown link $LINK" >&2
        exit 2
    fi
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
    echo "THREADS_OK link=$LINK threads=$THREADS job=$JOB_ID"
    exit 0
fi

echo "ERROR: unknown mode $MODE" >&2
exit 2
