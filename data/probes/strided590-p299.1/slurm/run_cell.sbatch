#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:03:00
#SBATCH --job-name=strided590-p299.1-cell
set -euo pipefail

REV_TAG="${1:?usage: run_cell.sbatch <rev_tag> <expected_sha> <cell_name>}"
EXPECTED_SHA="${2:?usage: run_cell.sbatch <rev_tag> <expected_sha> <cell_name>}"
CELL="${3:?usage: run_cell.sbatch <rev_tag> <expected_sha> <cell_name>}"

WORK_ROOT="$HOME/work/strided590/p299.1"
REV_ROOT="$WORK_ROOT/$REV_TAG"
BIN="$REV_ROOT/target-znver5/release/small_tile_590"
PIN_CPU=8
read -r domain < /sys/devices/system/cpu/cpu8/cache/index3/shared_cpu_list
[[ "$domain" == 8-15 ]]
WATCH_CPUS="$(seq "${domain%-*}" "${domain#*-}")"
read -r observer < /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list
[[ "$observer" == 0-7 ]]
taskset -pc "$observer" "$$"
IDLE_SECS=3
MAX_BUSY_PCT=5.0
IDLE_HELPER="${IDLE_DOMAIN_HELPER:-}"
if [[ -z "$IDLE_HELPER" ]]; then
    for candidate in \
        "$HOME/work/strided590/_common/idle_domain.py" \
        "$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)/_common/idle_domain.py" \
        "$PWD/../_common/idle_domain.py"; do
        if [[ -r "$candidate" ]]; then
            IDLE_HELPER="$candidate"
            break
        fi
    done
fi
if [[ -z "$IDLE_HELPER" || ! -r "$IDLE_HELPER" ]]; then
    echo "ERROR: missing shared idle helper '${IDLE_HELPER:-<unset>}' (set IDLE_DOMAIN_HELPER)" >&2
    exit 2
fi

mkdir -p "$WORK_ROOT/logs" "$REV_ROOT/results"

check_host_and_power() {
    local phase="$1"
    local host
    host="$(hostname)"
    if [[ "$host" != "EVO-X2" ]]; then
        echo "ERROR($phase): unexpected hostname '$host' (expected EVO-X2)" >&2
        exit 2
    fi
    local nproc_all
    nproc_all="$(nproc --all)"
    if [[ "$nproc_all" != "16" ]]; then
        echo "ERROR($phase): unexpected nproc --all '$nproc_all' (expected 16)" >&2
        exit 2
    fi
    if [[ -r /sys/devices/system/cpu/smt/active ]]; then
        local smt_active
        smt_active="$(tr -d '[:space:]' < /sys/devices/system/cpu/smt/active)"
        if [[ "$smt_active" != "0" ]]; then
            echo "ERROR($phase): smt/active='$smt_active', expected 0" >&2
            exit 2
        fi
    fi
    local cpu gov boost maxf
    for cpu in $(seq 0 15); do
        gov="$(tr -d '[:space:]' < "/sys/devices/system/cpu/cpu${cpu}/cpufreq/scaling_governor")"
        boost="$(tr -d '[:space:]' < "/sys/devices/system/cpu/cpu${cpu}/cpufreq/boost")"
        maxf="$(tr -d '[:space:]' < "/sys/devices/system/cpu/cpu${cpu}/cpufreq/scaling_max_freq")"
        if [[ "$gov" != "performance" ]]; then
            echo "ERROR($phase): cpu${cpu} governor='$gov', expected performance" >&2
            exit 2
        fi
        if [[ "$boost" != "0" ]]; then
            echo "ERROR($phase): cpu${cpu} boost='$boost', expected 0" >&2
            exit 2
        fi
        if [[ "$maxf" != "3000000" ]]; then
            echo "ERROR($phase): cpu${cpu} scaling_max_freq='$maxf', expected 3000000" >&2
            exit 2
        fi
    done
    echo "power_check($phase): OK host=$host nproc=$nproc_all smt=off governor=performance boost=0 max_freq=3000000"
}

check_idle_domain() {
    local phase="$1"
    local max_retries="${2:-1}"
    local attempt=1
    local rc
    local timing_args=()
    if [[ "$phase" == "post" ]]; then
        timing_args=(
            --last-sample-at "${LAST_SAMPLE_AT:-}"
            --own-end-at "${OWN_END_AT:-}"
        )
    fi
    while (( attempt <= max_retries )); do
        rc=0
        taskset -c 0 python3 "$IDLE_HELPER" check \
            --phase "$phase" \
            --seconds "$IDLE_SECS" \
            --max-busy "$MAX_BUSY_PCT" \
            --cpus $WATCH_CPUS \
            --slurm-job-id "${SLURM_JOB_ID:-}" \
            --pid-tree-root "$$" \
            --record-json "${JSON_OUT:-}" \
            "${timing_args[@]}" || rc=$?
        if (( rc == 0 )); then
            return 0
        fi
        if [[ "$phase" == "post" ]]; then
            exit "$rc"
        fi
        if (( attempt < max_retries )); then
            echo "idle_check($phase): busy on attempt $attempt/$max_retries, waiting 10s" >&2
            sleep 10
        fi
        attempt=$((attempt + 1))
    done
    echo "ERROR: idle_check($phase) exceeded ${MAX_BUSY_PCT}% busy ceiling" >&2
    exit 75
}

echo "=== strided590 p299.1 rev=$REV_TAG cell=$CELL job=$SLURM_JOB_ID host=$(hostname) ==="
date -Is

ACTUAL_SHA="$(git -C "$REV_ROOT/strided-rs" rev-parse HEAD)"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
    echo "ERROR: strided-rs SHA mismatch: got $ACTUAL_SHA expected $EXPECTED_SHA" >&2
    exit 1
fi
if [[ ! -x "$BIN" ]]; then
    echo "ERROR: missing harness binary $BIN" >&2
    exit 1
fi

check_host_and_power pre
check_idle_domain pre 3

TSV_OUT="$REV_ROOT/results/${CELL}.job${SLURM_JOB_ID}.tsv"
JSON_OUT="$REV_ROOT/results/${CELL}.job${SLURM_JOB_ID}.json"

# Pin benchmark worker to CPU 8 (L3 domain 1, CPUs 8-15) with runtime affinity readback
taskset -c "$PIN_CPU" bash -c 'taskset -pc $$; exec "$@"' _ "$BIN" \
    --cell "$CELL" \
    --reps 11 \
    --min-block-ms 100 \
    --cpu "$PIN_CPU" \
    --strided-sha "$ACTUAL_SHA" \
    --host "$(hostname)" \
    --nproc-all "$(nproc --all)" \
    --job-id "$SLURM_JOB_ID" \
    --tsv-out "$TSV_OUT" \
    --json-out "$JSON_OUT"

# The harness writes JSON after the last timed sample; the process exits after
# that write.  Both timestamps are real observations inside the job: the JSON
# mtime bounds the last timed sample, and OWN_END_AT is the benchmark process
# end.  post=excluded is only accepted when
# LAST_SAMPLE_AT <= OWN_END_AT <= neighbour job start.
OWN_END_AT="$(date +%Y-%m-%dT%H:%M:%S.%N%:z)"
LAST_SAMPLE_AT="$(date -r "$JSON_OUT" +%Y-%m-%dT%H:%M:%S.%N%:z)"
echo "benchmark_timing(last_sample_at=$LAST_SAMPLE_AT own_end_at=$OWN_END_AT)"

check_idle_domain post 1
check_host_and_power post

cp -f "$TSV_OUT" "$REV_ROOT/results/${CELL}.tsv"
cp -f "$JSON_OUT" "$REV_ROOT/results/${CELL}.json"

echo "CELL_OK rev=$REV_TAG cell=$CELL job=$SLURM_JOB_ID sha=$ACTUAL_SHA tsv=$TSV_OUT json=$JSON_OUT"
