#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:60:00
#SBATCH --job-name=strided652-threads
set -euo pipefail

THREADS="${1:?usage: run_threads.sbatch <1|4|16>}"
WORK_ROOT="${P383_WORK_ROOT:-/home/shinaoka/work/p383.1-strided652}"
SLOT_ROOT="${P383_SLOT_ROOT:-/home/shinaoka/projects/workers/evo-w8/p383.1-strided652}"
BEFORE_SHA="de8a1b1bbde4d628ce88dc16534036667d181c38"
AFTER_SHA="21df2d6b284fb2620a50813c71208d29dab5288d"
ROUNDS="${P383_ROUNDS:-3}"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
REPS="${P383_REPS:-11}"
MIN_BLOCK_MS="${P383_MIN_BLOCK_MS:-100}"
CELLS_FILE="${P383_CELLS_FILE:-$WORK_ROOT/cells.txt}"
export REHEARSAL="${P383_REHEARSAL:-0}"

case "$THREADS" in
    1)
        PIN_CPUS="8"
        WATCH_CPUS="8-15"
        OBSERVER_PIN="0"
        ;;
    4)
        PIN_CPUS="8-11"
        WATCH_CPUS="8-15"
        OBSERVER_PIN="0"
        ;;
    16)
        # EVO-X2 has two 8-CPU L3 domains; 16 threads span both, so no CPU
        # outside the measured set exists for the observer.
        PIN_CPUS="0-15"
        WATCH_CPUS="0-15"
        OBSERVER_PIN=""
        ;;
    *)
        echo "ERROR: unsupported THREADS '$THREADS'" >&2
        exit 2
        ;;
esac

PIN_CPUS="${P383_PIN_CPUS:-$PIN_CPUS}"
WATCH_CPUS="${P383_WATCH_CPUS:-$WATCH_CPUS}"
OBSERVER_PIN="${P383_OBSERVER_PIN-$OBSERVER_PIN}"
source "$WORK_ROOT/slurm/guard.sh"
IDLE_SECS="${P383_IDLE_SECS:-3}"
MAX_BUSY_PCT="${P383_MAX_BUSY_PCT:-5.0}"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

BIN_BEFORE="$SLOT_ROOT/bin/row_probe-before"
BIN_AFTER="$SLOT_ROOT/bin/row_probe-after"
TSV_OUT="$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.tsv"
JSONL_OUT="$WORK_ROOT/results/threads${THREADS}.job${JOB_ID}.jsonl"
rm -f "$TSV_OUT" "$JSONL_OUT"

echo "=== strided652 threads=$THREADS job=$JOB_ID host=$(hostname) ==="
date -Is
echo "pin_cpus=$PIN_CPUS watch_cpus=$WATCH_CPUS observer_pin=${OBSERVER_PIN:-none}"

if [[ ! -x "$BIN_BEFORE" || ! -x "$BIN_AFTER" ]]; then
    echo "ERROR: missing probe binaries" >&2
    exit 1
fi
if [[ -n "$OBSERVER_PIN" ]]; then
    taskset -pc "$OBSERVER_PIN" "$$"
fi

check_host_and_power pre
check_idle_domain pre 3

while IFS= read -r cell; do
    [[ -z "$cell" ]] && continue
    for round in $(seq 1 "$ROUNDS"); do
        for pos in A B B A; do
            if [[ "$pos" == "A" ]]; then
                tag="before"; sha="$BEFORE_SHA"; bin="$BIN_BEFORE"
            else
                tag="after"; sha="$AFTER_SHA"; bin="$BIN_AFTER"
            fi
            echo "cell=$cell threads=$THREADS round=$round pos=$pos tag=$tag"
            taskset -c "$PIN_CPUS" bash -c 'taskset -pc $$; exec "$@"' _ "$bin" \
                --cell "$cell" \
                --threads "$THREADS" \
                --sha "$sha" \
                --tag "$tag" \
                --host "$(hostname)" \
                --nproc-all "$(nproc --all)" \
                --job-id "$JOB_ID" \
                --cpu-list "$PIN_CPUS" \
                --reps "$REPS" \
                --min-block-ms "$MIN_BLOCK_MS" \
                --round "$round" \
                --position "$pos" \
                --tsv-out "$TSV_OUT" \
                --jsonl-out "$JSONL_OUT"
        done
    done
done < "$CELLS_FILE"

check_idle_domain post 1
check_host_and_power post

MIN_MHZ="$(python3 - "$JSONL_OUT" <<'PY'
import json, sys
mins = []
for line in open(sys.argv[1]):
    d = json.loads(line)
    mins.append(d["measured_mhz"]["min"])
print(f"{min(mins):.3f}" if mins else "nan")
PY
)"
echo "freq_check: min_mhz=$MIN_MHZ floor=2850.0 (recorded, not a refusal)"
echo "THREADS_OK threads=$THREADS job=$JOB_ID tsv=$TSV_OUT jsonl=$JSONL_OUT"
