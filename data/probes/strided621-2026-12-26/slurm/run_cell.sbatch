#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --job-name=strided621-cell
set -euo pipefail

TAG="${1:?usage: run_cell.sbatch <ec043fe6|7cf0f8c> <cell_name>}"
CELL="${2:?usage: run_cell.sbatch <ec043fe6|7cf0f8c> <cell_name>}"
case "$TAG" in
    ec043fe6) EXPECTED_SHA="ec043fe6cc17ddce0fa8602d9e9c7be314b372b6" ;;
    7cf0f8c)  EXPECTED_SHA="7cf0f8cc9c1135e7c350405c91f467d86039ec31" ;;
    *) echo "ERROR: unknown tag '$TAG'" >&2; exit 2 ;;
esac

WORK_ROOT="/home/shinaoka/work/p302.1-strided621"
BIN="$WORK_ROOT/bin/perm_rows_621-$TAG"
PIN_CPU=8
FREQ_FLOOR_MHZ=2850.0

read -r domain < /sys/devices/system/cpu/cpu8/cache/index3/shared_cpu_list
[[ "$domain" == 8-15 ]]
WATCH_CPUS="$(seq "${domain%-*}" "${domain#*-}")"
read -r observer < /sys/devices/system/cpu/cpu0/cache/index3/shared_cpu_list
[[ "$observer" == 0-7 ]]
taskset -pc "$observer" "$$"
IDLE_SECS=3
MAX_BUSY_PCT=5.0

mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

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
    echo "power_check($phase): OK host=$host nproc=$nproc_all governor=performance boost=0 max_freq=3000000"
}

check_idle_domain() {
    local phase="$1"
    local max_retries="${2:-1}"
    local attempt=1
    while (( attempt <= max_retries )); do
        if taskset -c 0 python3 - "$phase" "$IDLE_SECS" "$MAX_BUSY_PCT" $WATCH_CPUS <<'PY'
import sys, time

phase = sys.argv[1]
secs = float(sys.argv[2])
max_busy = float(sys.argv[3])
cpus = [int(x) for x in sys.argv[4:]]

def read_stat():
    res = {}
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu") and len(line) > 3 and line[3].isdigit():
                parts = line.split()
                cid = int(parts[0][3:])
                vals = [int(x) for x in parts[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                total = sum(vals)
                res[cid] = (idle, total)
    return res

s1 = read_stat()
time.sleep(secs)
s2 = read_stat()

worst_cpu = None
worst_busy = -1.0
for c in cpus:
    di = s2[c][0] - s1[c][0]
    dt = s2[c][1] - s1[c][1]
    busy = 0.0 if dt <= 0 else (1.0 - di / dt) * 100.0
    if busy > worst_busy:
        worst_busy = busy
        worst_cpu = c

print(f"idle_check({phase}): worst_cpu={worst_cpu} worst_busy_pct={worst_busy:.2f}% limit={max_busy:.2f}%")
if worst_busy > max_busy:
    sys.exit(75)
PY
        then
            return 0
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

echo "=== strided621 cell=$CELL tag=$TAG job=$SLURM_JOB_ID host=$(hostname) ==="
date -Is

if [[ ! -x "$BIN" ]]; then
    echo "ERROR: missing harness binary $BIN" >&2
    exit 1
fi
grep -qx "$CELL" "$WORK_ROOT/cells.txt"

check_host_and_power pre
check_idle_domain pre 3

TSV_OUT="$WORK_ROOT/results/${TAG}.${CELL}.job${SLURM_JOB_ID}.tsv"
JSON_OUT="$WORK_ROOT/results/${TAG}.${CELL}.job${SLURM_JOB_ID}.json"

taskset -c "$PIN_CPU" bash -c 'taskset -pc $$; exec "$@"' _ "$BIN" \
    --cell "$CELL" \
    --reps 11 \
    --min-block-ms 100 \
    --cpu "$PIN_CPU" \
    --strided-sha "$EXPECTED_SHA" \
    --host "$(hostname)" \
    --nproc-all "$(nproc --all)" \
    --job-id "$SLURM_JOB_ID" \
    --tsv-out "$TSV_OUT" \
    --json-out "$JSON_OUT"

check_idle_domain post 1
check_host_and_power post

MIN_MHZ="$(taskset -c 0 python3 - "$JSON_OUT" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"{d['measured_mhz']['min']:.3f}")
PY
)"
echo "freq_check: min_mhz=$MIN_MHZ floor=$FREQ_FLOOR_MHZ"
if taskset -c 0 python3 - "$MIN_MHZ" "$FREQ_FLOOR_MHZ" <<'PY'
import sys
sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)
PY
then
    :
else
    echo "FREQ_REFUSED cell=$CELL tag=$TAG job=$SLURM_JOB_ID min_mhz=$MIN_MHZ floor=$FREQ_FLOOR_MHZ" >&2
    exit 75
fi

cp -f "$TSV_OUT" "$WORK_ROOT/results/${TAG}.${CELL}.tsv"
cp -f "$JSON_OUT" "$WORK_ROOT/results/${TAG}.${CELL}.json"
echo "CELL_OK tag=$TAG cell=$CELL job=$SLURM_JOB_ID sha=$EXPECTED_SHA tsv=$TSV_OUT json=$JSON_OUT"
