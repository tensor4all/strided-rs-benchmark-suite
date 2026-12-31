#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells 1}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P400_REHEARSAL:-0}"
BEFORE_SHA="05e1942ea5cf83d552a81499f5bfec75841e7a39"
AFTER_SHA="02961f85a9250b19b1451abcc21e9a4e9351154b"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

if [[ "$MODE" == "build" ]]; then
    echo "=== p400.2-657-02961f85 build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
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
        --after-bin "$WORK_ROOT/slot/bin/norm_probe-after-linkA" --after-link linkA \
        --cells-a "$WORK_ROOT/cells-a.txt" \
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
    THREADS="${2:?usage: job.sbatch cells 1}"
    if [[ "$THREADS" != "1" ]]; then
        echo "ERROR: p400.2-657-02961f85 measures 1 thread only, got $THREADS" >&2
        exit 2
    fi
    PIN_CPUS="${P400_PIN_CPUS:-0}"
    WATCH_CPUS="${P400_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P400_OBSERVER_PIN-15}"
    IDLE_SECS="${P400_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P400_MAX_BUSY_PCT:-5.0}"
    REPS="${P400_REPS:-11}"
    MIN_BLOCK_MS="${P400_MIN_BLOCK_MS:-50}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    echo "=== p400.2-657-02961f85 cells threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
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
        --after-bin "$WORK_ROOT/slot/bin/norm_probe-after-linkA" --after-link linkA \
        --cells-a "$WORK_ROOT/cells-a.txt" --cells-b "$WORK_ROOT/cells-b.txt" \
        --rounds-a 3 --rounds-b 5 --reps "$REPS" --min-block-ms "$MIN_BLOCK_MS" \
        --paths-out "$WORK_ROOT/results/paths.job${JOB_ID}.tsv" \
        --out-tsv "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.tsv" \
        --out-jsonl "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.jsonl"
    python3 "$WORK_ROOT/driver.py" \
        --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --after-bin "$WORK_ROOT/slot/bin/norm_probe-after-linkB" --after-link linkB \
        --cells-a "$WORK_ROOT/cells-a-linkb.txt" \
        --rounds-a 3 --reps "$REPS" --min-block-ms "$MIN_BLOCK_MS" \
        --paths-out "$WORK_ROOT/results/paths-linkB.job${JOB_ID}.tsv" \
        --out-tsv "$WORK_ROOT/results/linkB-threads${THREADS}.job${JOB_ID}.tsv" \
        --out-jsonl "$WORK_ROOT/results/linkB-threads${THREADS}.job${JOB_ID}.jsonl"
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain post 1
    fi
    check_host_and_power post
    MIN_MHZ="$(python3 - "$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.jsonl" "$WORK_ROOT/results/linkB-threads${THREADS}.job${JOB_ID}.jsonl" <<'PY'
import json, sys
vals = []
for path in sys.argv[1:]:
    with open(path) as fh:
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
