#!/usr/bin/env bash
# Host, power and idle guards shared by the build/dry-run job and the three
# per-thread measurement jobs. Sourced, not executed.

check_host_and_power() {
    local phase="$1"
    if [[ "${REHEARSAL:-0}" == "1" ]]; then
        echo "power_check($phase): REHEARSAL skipped strict host/power check (host=$(hostname) nproc=$(nproc --all))"
        return 0
    fi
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
    local prefix=()
    if [[ -n "${OBSERVER_PIN:-}" ]]; then
        prefix=(taskset -c "$OBSERVER_PIN")
    fi
    local watch_args=()
    local part lo hi
    local -a parts
    IFS=',' read -ra parts <<< "$WATCH_CPUS"
    for part in "${parts[@]}"; do
        if [[ "$part" == *-* ]]; then
            lo="${part%-*}"
            hi="${part#*-}"
            watch_args+=($(seq "$lo" "$hi"))
        else
            watch_args+=("$part")
        fi
    done
    while (( attempt <= max_retries )); do
        if "${prefix[@]}" python3 - "$phase" "$IDLE_SECS" "$MAX_BUSY_PCT" "${watch_args[@]}" <<'PY'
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
