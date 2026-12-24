#!/bin/bash
#SBATCH -p F1cpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH -J strided599-ab
#SBATCH -o %x.%j.out
#SBATCH -e %x.%j.err
set -euo pipefail

# Single-job A/B comparison for tensor4all/strided-rs#599 on ohtaka F1cpu (Rome AVX2).
# Nothing is built or run on the login node: both arms build and run inside this allocation.
# Results are written under $HOME/work/strided-599-ohtaka-20261224/ on the host.

export PATH="$HOME/.cargo/bin:/usr/bin:/bin:$PATH"

CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-$HOME/work/strided-599-ohtaka-20261224}"
RUN_DIR="${CAMPAIGN_ROOT}/run-${SLURM_JOB_ID:-dry}"
DRIVER_DIR="${DRIVER_DIR:-}"
STRIDED_REPO="${STRIDED_REPO:-$CAMPAIGN_ROOT/strided-rs}"

ARM_A_SHA="7cf0f8cc9c1135e7c350405c91f467d86039ec31"
ARM_B_SHA="6737a84f939c3ebb25950bb80b55e5a5bed713ba"
ARM_B_NOTE="branch p770-3-rome-avx2 (PR #609 head; does not contain main commits after 7cf0f8cc9c11)"

EXEC_KIND="${EXEC_KIND:-}"
EXEC_BUDGET="${EXEC_BUDGET:-}"
PIN_CPUS="${PIN_CPUS:-}"
TARGET_CPU="znver2"

if [[ -z "$DRIVER_DIR" || ! -f "$DRIVER_DIR/Cargo.toml" ]]; then
    echo "HOLD: DRIVER_DIR is not set or missing Cargo.toml (evo2:~/work/strided-599-2026-12-20/ was not found)." >&2
    exit 2
fi
if [[ -z "$EXEC_KIND" || -z "$EXEC_BUDGET" || -z "$PIN_CPUS" ]]; then
    echo "HOLD: EXEC_KIND, EXEC_BUDGET, and PIN_CPUS must be explicitly set (owner approval required; Exec::serial() is void)." >&2
    exit 2
fi

mkdir -p "$RUN_DIR/logs" "$RUN_DIR/arm-a" "$RUN_DIR/arm-b"

sample_mhz() {
    local label="$1"
    local cpus="$2"
    python3 - "$label" "$cpus" <<'PY'
import statistics, sys

label, cpu_spec = sys.argv[1], sys.argv[2]
wanted = set()
for part in cpu_spec.split(","):
    if "-" in part:
        lo, hi = map(int, part.split("-", 1))
        wanted.update(range(lo, hi + 1))
    elif part:
        wanted.add(int(part))

all_mhz = []
pin_mhz = []
cur_cpu = None
with open("/proc/cpuinfo") as fh:
    for line in fh:
        low = line.lower()
        if low.startswith("processor"):
            cur_cpu = int(line.split(":", 1)[1].strip())
        elif low.startswith("cpu mhz"):
            val = float(line.split(":", 1)[1].strip())
            all_mhz.append(val)
            if cur_cpu in wanted:
                pin_mhz.append(val)

def fmt(vals):
    if not vals:
        return "missing"
    return f"n={len(vals)} min={min(vals):.3f} median={statistics.median(vals):.3f} max={max(vals):.3f}"

print(f"mhz_{label}_pinned({cpu_spec}): {fmt(pin_mhz)}")
print(f"mhz_{label}_all: {fmt(all_mhz)}")
PY
}

echo "=== JOB FACTS ==="
echo "job_id=${SLURM_JOB_ID:-none} partition=${SLURM_JOB_PARTITION:-none} host=$(hostname) start=$(date -Is)"
echo "nproc=$(nproc) nproc_all=$(nproc --all)"
echo "arm_a_sha=$ARM_A_SHA"
echo "arm_b_sha=$ARM_B_SHA ($ARM_B_NOTE)"
echo "exec_kind=$EXEC_KIND exec_budget=$EXEC_BUDGET pin_cpus=$PIN_CPUS target_cpu=$TARGET_CPU"
echo "rustc=$(command -v rustc) ($(rustc --version 2>&1))"
echo "cargo=$(command -v cargo) ($(cargo --version 2>&1))"

echo "=== CPU / TOPOLOGY / POWER STATE (AS-IS; NOT MODIFIED) ==="
lscpu | grep -E 'Model name|Architecture|CPU\(s\):|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|NUMA node' || true
lscpu -e=CPU,NODE,SOCKET,CORE,L1d:L1i:L2:L3 | head -n 25 || true
echo "loadavg_start=$(cat /proc/loadavg)"
echo "cpu0_governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo missing)"
echo "cpufreq_boost=$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo missing)"
echo "intel_pstate_no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo missing)"

if ! lscpu | grep -q 'EPYC 7702'; then
    echo "ERROR: expected AMD EPYC 7702 (Rome), refusing to proceed" >&2
    exit 2
fi
if grep -m1 '^flags' /proc/cpuinfo | grep -qw avx512f; then
    echo "ERROR: unexpected avx512f flag on AVX2 target host" >&2
    exit 2
fi
grep -m1 '^flags' /proc/cpuinfo | grep -qw avx2

run_arm() {
    local arm_label="$1"
    local sha="$2"
    local arm_dir="$RUN_DIR/$arm_label"
    local src_wt="$arm_dir/strided-rs"
    local drv_wt="$arm_dir/driver"

    echo "=== BUILD $arm_label ($sha) ==="
    git -C "$STRIDED_REPO" worktree add --detach "$src_wt" "$sha"
    cp -a "$DRIVER_DIR" "$drv_wt"
    CARGO_TARGET_DIR="$arm_dir/target" \
    RUSTFLAGS="-C target-cpu=$TARGET_CPU" \
        cargo build --release --manifest-path "$drv_wt/Cargo.toml"

    echo "=== RUN $arm_label ($sha) ==="
    sample_mhz "${arm_label}_before" "$PIN_CPUS"
    taskset -c "$PIN_CPUS" \
        "$arm_dir/target/release/bench_copy_cost_599" \
        --arm "$arm_label" \
        --strided-sha "$sha" \
        --exec-kind "$EXEC_KIND" \
        --exec-budget "$EXEC_BUDGET" \
        --out "$arm_dir/rows.tsv"
    sample_mhz "${arm_label}_after" "$PIN_CPUS"
    git -C "$STRIDED_REPO" worktree remove --force "$src_wt"
}

run_arm "arm-a" "$ARM_A_SHA"
run_arm "arm-b" "$ARM_B_SHA"

echo "loadavg_end=$(cat /proc/loadavg)"
echo "=== DONE job=${SLURM_JOB_ID:-none} end=$(date -Is) ==="
