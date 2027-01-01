#!/usr/bin/env bash
cd "$SLURM_SUBMIT_DIR"
set -euo pipefail

WORK_ROOT="$PWD"
export PATH="$HOME/.cargo/bin:$PATH"
source "$WORK_ROOT/guard.sh"

MODE="${1:?usage: job.sbatch build|cells <1>}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P448_REHEARSAL:-0}"
export BENCHMARK_IDLE_WINDOW_SECONDS="${BENCHMARK_IDLE_WINDOW_SECONDS:-3}"
export BENCHMARK_IDLE_MAX_BUSY="${BENCHMARK_IDLE_MAX_BUSY:-0.05}"
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-4}"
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
        echo "BENCHMARK_IDLE_WINDOW_SECONDS=$BENCHMARK_IDLE_WINDOW_SECONDS"
        echo "BENCHMARK_IDLE_MAX_BUSY=$BENCHMARK_IDLE_MAX_BUSY"
        echo "CARGO_BUILD_JOBS=$CARGO_BUILD_JOBS"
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
    echo "=== p448.1-675-75e92429 build job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    rustc --version
    cargo --version
    echo "nproc --all: $(nproc --all)"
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
    BEFORE_SHA="$(awk -F'\t' '$1=="before"{print $2}' "$WORK_ROOT/logs/revisions.tsv")"
    AFTER_SHA="$(awk -F'\t' '$1=="after"{print $2}' "$WORK_ROOT/logs/revisions.tsv")"
    echo "revisions: before=$BEFORE_SHA after=$AFTER_SHA"
    cat "$WORK_ROOT/logs/binaries.sha256"
    OBSERVER_PIN="${P448_OBSERVER_PIN-8-15}"
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode dryrun --threads 1 --cpus 0 \
        --watch-cpus 0-7 --observer-cpus 8-15 \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --rounds 1 \
        --out-tsv "$WORK_ROOT/results/dryrun.job${JOB_ID}.tsv" \
        --bitwise-out "$WORK_ROOT/results/bitwise-dryrun.job${JOB_ID}.tsv"
    check_host_and_power post
    echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
    exit 0
fi

if [[ "$MODE" == "cells" ]]; then
    THREADS="${2:?usage: job.sbatch cells <1>}"
    case "$THREADS" in
        1) PIN_CPUS="0"; WATCH_CPUS="0-7" ;;
        *)
            echo "ERROR: unsupported threads $THREADS" >&2
            exit 2
            ;;
    esac
    OBSERVER_PIN="${P448_OBSERVER_PIN-8-15}"
    ROUNDS="${P448_ROUNDS:-3}"
    REPEAT="${P448_REPEAT:-0}"
    CELLS_COLON="${P448_CELLS:-}"
    CELLS_FILTER="${CELLS_COLON//:/,}"
    if [[ "$REPEAT" == "1" ]]; then
        OUT_BASE="threads${THREADS}-repeat-job${JOB_ID}"
        BITWISE_OUT="$WORK_ROOT/results/bitwise-repeat-job${JOB_ID}.tsv"
        SUMMARY_OUT="$WORK_ROOT/results/summary-repeat-job${JOB_ID}.tsv"
    else
        OUT_BASE="threads${THREADS}.job${JOB_ID}"
        BITWISE_OUT="$WORK_ROOT/results/bitwise.job${JOB_ID}.tsv"
        SUMMARY_OUT="$WORK_ROOT/results/summary.job${JOB_ID}.tsv"
    fi
    BEFORE_SHA="$(awk -F'\t' '$1=="before"{print $2}' "$WORK_ROOT/logs/revisions.tsv")"
    AFTER_SHA="$(awk -F'\t' '$1=="after"{print $2}' "$WORK_ROOT/logs/revisions.tsv")"
    echo "=== p448.1-675-75e92429 cells threads=$THREADS job=$JOB_ID host=$(hostname) rehearsal=$REHEARSAL ==="
    date -Is
    echo "before=$BEFORE_SHA after=$AFTER_SHA"
    echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none} rounds=$ROUNDS repeat=$REPEAT cells_filter=${CELLS_FILTER:-all}"
    record_env "$WORK_ROOT/logs/env.job${JOB_ID}.cells${THREADS}.txt"
    cat "$WORK_ROOT/logs/env.job${JOB_ID}.cells${THREADS}.txt"
    check_host_and_power pre
    if [[ -n "$OBSERVER_PIN" ]]; then
        taskset -pc "$OBSERVER_PIN" "$$"
    fi
    EXTRA_ARGS=()
    if [[ -n "$CELLS_FILTER" ]]; then
        EXTRA_ARGS+=(--cells "$CELLS_FILTER")
    fi
    python3 "$WORK_ROOT/driver.py" \
        --mode cells --threads "$THREADS" --cpus "$PIN_CPUS" \
        --watch-cpus "$WATCH_CPUS" --observer-cpus "${OBSERVER_PIN:-8-15}" \
        --job-id "$JOB_ID" --host "$(hostname)" --nproc-all "$(nproc --all)" \
        --rounds "$ROUNDS" "${EXTRA_ARGS[@]}" \
        --out-tsv "$WORK_ROOT/results/${OUT_BASE}.tsv" \
        --bitwise-out "$BITWISE_OUT"
    check_host_and_power post
    python3 "$WORK_ROOT/harvest.py" \
        --tsv "$WORK_ROOT/results/${OUT_BASE}.tsv" \
        --out "$SUMMARY_OUT" --part ab --threads "$THREADS"
    MIN_MHZ="$(python3 - "$WORK_ROOT/results/${OUT_BASE}.tsv" <<'PY'
import csv, sys
vals = []
with open(sys.argv[1], newline="") as fh:
    for row in csv.DictReader(fh, delimiter="\t"):
        try:
            vals.append(float(row["mhz_min"]))
        except (KeyError, ValueError):
            pass
print(f"{min(vals):.3f}" if vals else "nan")
PY
)"
    echo "freq_check: min_mhz=$MIN_MHZ floor=2850.0 (recorded, not a refusal)"
    echo "THREADS_OK threads=$THREADS job=$JOB_ID"
    exit 0
fi

echo "ERROR: unknown mode $MODE" >&2
exit 2
