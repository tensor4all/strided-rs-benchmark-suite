#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells <1|4|8>}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P450_REHEARSAL:-0}"
BEFORE_SHA="bfd4f4421c8212a2e14bd40154015401ac4afd71"
AFTER_SHA="a8c95c71ab2e1569067ffdab56d85e0f97c44c4b"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

record_env() {
    local out="$1"
    {
        echo "date=$(date -Is)"
        echo "host=$(hostname)"
        echo "nproc_all=$(nproc --all)"
        echo "job_id=$JOB_ID"
        echo "mode=$MODE"
        echo "Cpus_allowed_list=$(awk '/^Cpus_allowed_list:/{print $2}' /proc/self/status)"
        echo "BENCHMARK_IDLE_WINDOW_SECONDS=${IDLE_SECS:-}"
        echo "BENCHMARK_IDLE_MAX_BUSY=${MAX_BUSY_PCT:-}"
        echo "CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-}"
        local v
        for v in RAYON_NUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS BLIS_NUM_THREADS NUMEXPR_NUM_THREADS VECLIB_MAXIMUM_THREADS STRIDED_NUM_THREADS THREADTEAM_NUM_THREADS; do
            if [[ -v "$v" ]]; then
                echo "$v=${!v}"
            else
                echo "$v=UNSET"
            fi
        done
    } > "$out"
}

if [[ "$MODE" == "build" ]]; then
    echo "=== p443.1-674-a8c95c71 build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
    export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-8}"
    record_env "$WORK_ROOT/logs/env.job${JOB_ID}.build.txt"
    cat "$WORK_ROOT/logs/env.job${JOB_ID}.build.txt"
    check_host_and_power pre
    if command -v kache >/dev/null 2>&1; then
        if ! kache doctor --verify; then
            echo "kache verify failed; running repair"
            kache doctor --repair --verify
        fi
    fi
    python3 "$WORK_ROOT/build.py"
    PIN_CPUS="${P450_DRY_PIN_CPUS:-0}"
    WATCH_CPUS="${P450_DRY_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P450_DRY_OBSERVER_PIN-15}"
    IDLE_SECS="${P450_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P450_MAX_BUSY_PCT:-5.0}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    DRY_CELLS="norm_row/layer_norm/f64/16x16/axis0/vjp_params,norm_row/rms_norm/f64/s16_64_1024/row/vjp_params,norm_row/layer_norm/f32/1024x1024/axis0/vjp_params,norm_row/layer_norm/f64/1024x1024/axis1/vjp_params,norm_row/rms_norm/f64/1048576x1/axis0/vjp_params"
    python3 "$WORK_ROOT/driver.py" \
        --mode dryrun --threads 1 --cpus "$PIN_CPUS" \
        --cells "$DRY_CELLS" \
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
    THREADS="${2:?usage: job.sbatch cells <1|4|8>}"
    case "$THREADS" in
        1) DEFAULT_PIN_CPUS="0" ;;
        4) DEFAULT_PIN_CPUS="0-3" ;;
        8) DEFAULT_PIN_CPUS="0-7" ;;
        *)
            echo "ERROR: unsupported threads $THREADS" >&2
            exit 2
            ;;
    esac
    PIN_CPUS="${P450_PIN_CPUS:-$DEFAULT_PIN_CPUS}"
    WATCH_CPUS="${P450_WATCH_CPUS:-0-7}"
    OBSERVER_PIN="${P450_OBSERVER_PIN-15}"
    IDLE_SECS="${P450_IDLE_SECS:-3}"
    MAX_BUSY_PCT="${P450_MAX_BUSY_PCT:-5.0}"
    ROUNDS="${P450_ROUNDS:-3}"
    REPS="${P450_REPS:-11}"
    MIN_BLOCK_MS="${P450_MIN_BLOCK_MS:-40}"
    export PIN_CPUS WATCH_CPUS OBSERVER_PIN IDLE_SECS MAX_BUSY_PCT
    echo "=== p443.1-674-a8c95c71 cells threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    echo "before=$BEFORE_SHA after=$AFTER_SHA"
    echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none} rounds=$ROUNDS reps=$REPS min_block_ms=$MIN_BLOCK_MS"
    record_env "$WORK_ROOT/logs/env.job${JOB_ID}.cells${THREADS}.txt"
    cat "$WORK_ROOT/logs/env.job${JOB_ID}.cells${THREADS}.txt"
    check_host_and_power pre
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain pre 3
    fi
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    OUT_BASE="threads${THREADS}.job${JOB_ID}"
    EXTRA_ARGS=()
    if [[ -n "${P450_CELLS:-}" ]]; then
        EXTRA_ARGS+=(--cells "${P450_CELLS//:/,}")
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --before-sha "$BEFORE_SHA" --after-sha "$AFTER_SHA" \
        --rounds "$ROUNDS" --reps "$REPS" --min-block-ms "$MIN_BLOCK_MS" \
        "${EXTRA_ARGS[@]}" \
        --out-tsv "$WORK_ROOT/results/${OUT_BASE}.tsv" \
        --out-jsonl "$WORK_ROOT/results/${OUT_BASE}.jsonl"
    if [[ "$REHEARSAL" != "1" ]]; then
        check_idle_domain post 1
    fi
    check_host_and_power post
    python3 "$WORK_ROOT/harvest.py" \
        --tsv "$WORK_ROOT/results/${OUT_BASE}.tsv" \
        --out "$WORK_ROOT/results/summary.job${JOB_ID}.tsv" \
        --bitwise-out "$WORK_ROOT/results/bitwise.job${JOB_ID}.tsv" \
        --part ab --threads "$THREADS"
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
