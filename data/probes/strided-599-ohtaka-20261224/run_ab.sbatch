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

# Single-job two-stage A/B campaign for tensor4all/strided-rs#599 on ohtaka F1cpu (Rome AVX2).
# - Stage 1: 1T serial constant-calibration measurement (Exec::serial, pinned to 1 CPU in CCD 0).
# - Stage 2: 8T A/B comparison (DispatchKind::Team, budget=8, pinned to 1 Rome CCD = 8 CPUs).
# - Both arms are built offline inside this allocation (zero compute on login node).
# - Results are written under $HOME/work/strided-599-ohtaka-20261224/ on ohtaka.

export PATH="$HOME/.cargo/bin:/usr/bin:/bin:$PATH"

CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-$HOME/work/strided-599-ohtaka-20261224}"
RUN_DIR="${CAMPAIGN_ROOT}/run-${SLURM_JOB_ID:-dry}"
DRIVER_DIR="${DRIVER_DIR:-$CAMPAIGN_ROOT/ops/driver}"
STRIDED_REPO="${STRIDED_REPO:-$CAMPAIGN_ROOT/strided-rs}"

ARM_A_SHA="7cf0f8cc9c1135e7c350405c91f467d86039ec31"
ARM_A_NOTE="strided-rs #609 base (0.61/3.0; strided-perm identical to main 52b9bc0c36f55bd088f44e399478bdc856f62bde)"
ARM_B_SHA="6737a84f939c3ebb25950bb80b55e5a5bed713ba"
ARM_B_NOTE="branch p770-3-rome-avx2 (PR #609 head; does not contain main commits after 7cf0f8cc9c1135e7c350405c91f467d86039ec31)"

TARGET_CPU="znver2"

# SELECT_ONLY=1: print job facts, CPU selection and load, then exit (no build, no timing).
SELECT_ONLY="${SELECT_ONLY:-0}"
# 1-minute load must be below LOAD_MAX before the first timed arm, else the job fails.
LOAD_MAX="1.0"
LOAD_WAIT_ITERS=60   # x 10 s = 600 s

if [[ "$SELECT_ONLY" != 1 ]]; then
    if [[ ! -f "$DRIVER_DIR/Cargo.toml" ]]; then
        echo "ERROR: DRIVER_DIR missing Cargo.toml: $DRIVER_DIR" >&2
        exit 2
    fi
    if [[ ! -d "$STRIDED_REPO/.git" ]]; then
        echo "ERROR: STRIDED_REPO missing git repo: $STRIDED_REPO" >&2
        exit 2
    fi

    mkdir -p "$RUN_DIR/logs" "$RUN_DIR/arm-a" "$RUN_DIR/arm-b"

    cleanup_worktrees() {
        git -C "$STRIDED_REPO" worktree remove --force "$RUN_DIR/arm-a/strided-rs" 2>/dev/null || true
        git -C "$STRIDED_REPO" worktree remove --force "$RUN_DIR/arm-b/strided-rs" 2>/dev/null || true
    }
    trap cleanup_worktrees EXIT
fi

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

HOST_NAME="$(hostname)"
PART_NAME="${SLURM_JOB_PARTITION:-F1cpu}"
NPROC_VAL="$(nproc)"
NPROC_ALL="$(nproc --all)"
GOV_VAL="$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo missing)"
BOOST_VAL="$(cat /sys/devices/system/cpu/cpufreq/boost 2>/dev/null || echo missing)"

echo "=== JOB FACTS ==="
echo "job_id=${SLURM_JOB_ID:-none} partition=$PART_NAME host=$HOST_NAME start=$(date -Is)"
echo "nproc=$NPROC_VAL nproc_all=$NPROC_ALL"
echo "arm_a_sha=$ARM_A_SHA ($ARM_A_NOTE)"
echo "arm_b_sha=$ARM_B_SHA ($ARM_B_NOTE)"
echo "target_cpu=$TARGET_CPU"
echo "rustc=$(command -v rustc) ($(rustc --version 2>&1))"
echo "cargo=$(command -v cargo) ($(cargo --version 2>&1))"

echo "=== CPU / TOPOLOGY / POWER STATE (AS-IS; NOT MODIFIED) ==="
lscpu | grep -E 'Model name|Architecture|CPU\(s\):|Thread\(s\) per core|Core\(s\) per socket|Socket\(s\)|NUMA node' || true
echo "loadavg_start=$(cat /proc/loadavg)"
echo "cpu0_governor=$GOV_VAL"
echo "cpufreq_boost=$BOOST_VAL"
echo "intel_pstate_no_turbo=$(cat /sys/devices/system/cpu/intel_pstate/no_turbo 2>/dev/null || echo missing)"

if ! grep -q 'EPYC 7702' /proc/cpuinfo; then
    echo "ERROR: expected AMD EPYC 7702 (Rome), refusing to proceed" >&2
    exit 2
fi
if grep -m1 '^flags' /proc/cpuinfo | grep -qw avx512f; then
    echo "ERROR: unexpected avx512f flag on AVX2 target host" >&2
    exit 2
fi
grep -m1 '^flags' /proc/cpuinfo | grep -qw avx2

# Resolve 1 Rome CCD = 2 adjacent CCXs (4 cores each = 8 CPUs) in NUMA node 0, Socket 0.
# Cache sharing is read from sysfs, not lscpu; Python 3.6 compatible (ohtaka).
read -r PIN_1T PIN_8T < <(python3 - "${SYSFS_ROOT:-/sys/devices/system}" <<'PY'
import os, sys

root = sys.argv[1]


def read(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except (IOError, OSError):
        return None


def cpu_list(spec):
    cpus = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus


node0 = read(os.path.join(root, "node", "node0", "cpulist"))
if not node0:
    sys.exit("ERROR: cannot read NUMA node 0 cpulist under " + root)

groups = set()
for cpu in cpu_list(node0):
    base = os.path.join(root, "cpu", "cpu%d" % cpu)
    if read(os.path.join(base, "topology", "physical_package_id")) != "0":
        continue
    shared = read(os.path.join(base, "cache", "index3", "shared_cpu_list"))
    if not shared:
        sys.exit("ERROR: no cache/index3/shared_cpu_list for cpu%d" % cpu)
    groups.add(tuple(cpu_list(shared)))

ccx = sorted(g for g in groups if len(g) == 4)
if len(ccx) < 2:
    sys.exit("ERROR: expected >=2 4-CPU L3 CCXs in NUMA 0, got %s" % sorted(groups))

ccd = sorted(ccx[0] + ccx[1])
if len(set(ccd)) != 8:
    sys.exit("ERROR: expected 8 CPUs in 1 Rome CCD, got %s" % ccd)

sys.stderr.write("select: cache=index3 node0=%s ccx=%s\n" % (node0, ccx[:2]))
if ccd == list(range(ccd[0], ccd[-1] + 1)):
    pin8 = "%d-%d" % (ccd[0], ccd[-1])
else:
    pin8 = ",".join(map(str, ccd))
print("%d %s" % (ccd[0], pin8))
PY
)
echo "resolved_pin_1t=$PIN_1T resolved_pin_8t=$PIN_8T"
# Check the chosen CPUs against sysfs and against the affinity this job and
# taskset actually give; any mismatch stops the job before build and timing.
python3 - "${SYSFS_ROOT:-/sys/devices/system}" "$PIN_1T" "$PIN_8T" <<'PY'
import os, subprocess, sys

root, spec1, spec8 = sys.argv[1:4]


def read(path):
    with open(path) as fh:
        return fh.read().strip()


def cpu_list(spec):
    cpus = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        cpus.extend(range(int(lo), int(hi or lo) + 1))
    return cpus


def allowed(text):
    for line in text.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return set(cpu_list(line.split(":", 1)[1].strip()))
    sys.exit("ERROR: no Cpus_allowed_list")


def fail(msg):
    sys.exit("ERROR: CPU-set mismatch: " + msg)


pin1, pin8 = cpu_list(spec1), cpu_list(spec8)
node0 = set(cpu_list(read(os.path.join(root, "node", "node0", "cpulist"))))
groups = set()
for cpu in pin8:
    base = os.path.join(root, "cpu", "cpu%d" % cpu)
    pkg = read(os.path.join(base, "topology", "physical_package_id"))
    core = read(os.path.join(base, "topology", "core_id"))
    l3 = read(os.path.join(base, "cache", "index3", "shared_cpu_list"))
    print("cpu%d: package=%s core_id=%s in_node0=%s index3_shared_cpu_list=%s"
          % (cpu, pkg, core, cpu in node0, l3))
    if pkg != "0" or cpu not in node0:
        fail("cpu%d is not in package 0 / NUMA node 0" % cpu)
    groups.add(frozenset(cpu_list(l3)))

if len(pin1) != 1 or pin1[0] not in pin8:
    fail("1T pin %s is not one CPU of the 8T set %s" % (spec1, spec8))
if len(groups) != 2 or any(len(g) != 4 for g in groups) or set().union(*groups) != set(pin8):
    fail("8T set %s is not exactly two 4-CPU L3 groups" % spec8)
if pin8 != list(range(pin8[0], pin8[0] + 8)):
    fail("8T set %s is not 8 adjacent CPUs" % spec8)

job = allowed(read("/proc/self/status"))
if not set(pin8) <= job:
    fail("job affinity %s does not contain %s" % (sorted(job), spec8))
for spec, want in ((spec1, pin1), (spec8, pin8)):
    out = subprocess.check_output(["taskset", "-c", spec, "cat", "/proc/self/status"])
    got = allowed(out.decode("ascii", "replace"))
    if got != set(want):
        fail("taskset -c %s gives %s" % (spec, sorted(got)))
    print("taskset -c %s: allowed=%s OK" % (spec, sorted(got)))
print("cpu_set_check=OK")
PY

if [[ "$SELECT_ONLY" == 1 ]]; then
    echo "loadavg_select_end=$(cat /proc/loadavg)"
    echo "=== SELECT_ONLY DONE (no build, no timing) job=${SLURM_JOB_ID:-none} ==="
    exit 0
fi

build_arm() {
    local arm_label="$1"
    local sha="$2"
    local arm_dir="$RUN_DIR/$arm_label"
    local src_wt="$arm_dir/strided-rs"
    local drv_wt="$arm_dir/driver"

    echo "=== BUILD $arm_label ($sha) ==="
    git -C "$STRIDED_REPO" worktree add --detach "$src_wt" "$sha"
    cp -a "$DRIVER_DIR" "$drv_wt"
    if [[ -f "$STRIDED_REPO/Cargo.lock" ]]; then
        cp "$STRIDED_REPO/Cargo.lock" "$drv_wt/Cargo.lock"
    fi
    CARGO_TARGET_DIR="$arm_dir/target" \
    RUSTFLAGS="-C target-cpu=$TARGET_CPU" \
        cargo build --offline --release --manifest-path "$drv_wt/Cargo.toml"
    sha256sum "$arm_dir/target/release/bench_copy_cost_599"
}

# Build both arms before any timing starts so timed arms run cleanly back-to-back.
build_arm "arm-a" "$ARM_A_SHA"
build_arm "arm-b" "$ARM_B_SHA"

echo "=== POST-BUILD LOAD GATE (load1 < $LOAD_MAX) ==="
load_ok=0
for i in $(seq 1 "$LOAD_WAIT_ITERS"); do
    l1="$(awk '{print $1}' /proc/loadavg)"
    echo "settle_iter=$i load1=$l1 at $(date -Is)"
    if awk -v l="$l1" -v m="$LOAD_MAX" 'BEGIN { exit !(l < m) }'; then
        load_ok=1
        break
    fi
    sleep 10
done
if [[ "$load_ok" != 1 ]]; then
    echo "ERROR: load1=$l1 still >= $LOAD_MAX after $((LOAD_WAIT_ITERS * 10)) s; not timing" >&2
    ps -eo pid,pcpu,stat,comm --sort=-pcpu | head -n 11 >&2 || true
    exit 3
fi

BIN_A="$RUN_DIR/arm-a/target/release/bench_copy_cost_599"
BIN_B="$RUN_DIR/arm-b/target/release/bench_copy_cost_599"

echo "=== STAGE 1 (1T Exec::serial, pinned to CPU $PIN_1T) ==="
sample_mhz "stage1_arm_a_before" "$PIN_1T"
taskset -c "$PIN_1T" "$BIN_A" \
    --stage stage1_1t \
    --arm arm-a \
    --strided-sha "$ARM_A_SHA" \
    --exec-kind serial \
    --exec-budget 1 \
    --pin-cpus "$PIN_1T" \
    --host "$HOST_NAME" \
    --partition "$PART_NAME" \
    --nproc "$NPROC_VAL" \
    --boost-state "$BOOST_VAL" \
    --governor "$GOV_VAL" \
    --branch-note "$ARM_A_NOTE" \
    --out "$RUN_DIR/stage1_arm_a.tsv"
sample_mhz "stage1_arm_a_after" "$PIN_1T"

sample_mhz "stage1_arm_b_before" "$PIN_1T"
taskset -c "$PIN_1T" "$BIN_B" \
    --stage stage1_1t \
    --arm arm-b \
    --strided-sha "$ARM_B_SHA" \
    --exec-kind serial \
    --exec-budget 1 \
    --pin-cpus "$PIN_1T" \
    --host "$HOST_NAME" \
    --partition "$PART_NAME" \
    --nproc "$NPROC_VAL" \
    --boost-state "$BOOST_VAL" \
    --governor "$GOV_VAL" \
    --branch-note "$ARM_B_NOTE" \
    --out "$RUN_DIR/stage1_arm_b.tsv"
sample_mhz "stage1_arm_b_after" "$PIN_1T"

echo "=== STAGE 2 (8T DispatchKind::Team budget=8, pinned to 1 Rome CCD CPUs $PIN_8T) ==="
sample_mhz "stage2_arm_a_before" "$PIN_8T"
taskset -c "$PIN_8T" "$BIN_A" \
    --stage stage2_8t \
    --arm arm-a \
    --strided-sha "$ARM_A_SHA" \
    --exec-kind team \
    --exec-budget 8 \
    --pin-cpus "$PIN_8T" \
    --host "$HOST_NAME" \
    --partition "$PART_NAME" \
    --nproc "$NPROC_VAL" \
    --boost-state "$BOOST_VAL" \
    --governor "$GOV_VAL" \
    --branch-note "$ARM_A_NOTE" \
    --out "$RUN_DIR/stage2_arm_a.tsv"
sample_mhz "stage2_arm_a_after" "$PIN_8T"

sample_mhz "stage2_arm_b_before" "$PIN_8T"
taskset -c "$PIN_8T" "$BIN_B" \
    --stage stage2_8t \
    --arm arm-b \
    --strided-sha "$ARM_B_SHA" \
    --exec-kind team \
    --exec-budget 8 \
    --pin-cpus "$PIN_8T" \
    --host "$HOST_NAME" \
    --partition "$PART_NAME" \
    --nproc "$NPROC_VAL" \
    --boost-state "$BOOST_VAL" \
    --governor "$GOV_VAL" \
    --branch-note "$ARM_B_NOTE" \
    --out "$RUN_DIR/stage2_arm_b.tsv"
sample_mhz "stage2_arm_b_after" "$PIN_8T"

echo "=== MERGE ROWS & PAIRED SUMMARY ==="
{
    head -n 1 "$RUN_DIR/stage1_arm_a.tsv"
    tail -n +2 "$RUN_DIR/stage1_arm_a.tsv"
    tail -n +2 "$RUN_DIR/stage1_arm_b.tsv"
    tail -n +2 "$RUN_DIR/stage2_arm_a.tsv"
    tail -n +2 "$RUN_DIR/stage2_arm_b.tsv"
} > "$RUN_DIR/rows.tsv"
cp "$RUN_DIR/rows.tsv" "$CAMPAIGN_ROOT/rows.tsv"

python3 - "$RUN_DIR/rows.tsv" <<'PY'
import csv, statistics, sys

with open(sys.argv[1]) as fh:
    rows = list(csv.DictReader(fh, delimiter="\t"))

print(f"total_rows={len(rows)}")
by_key = {(r["stage"], r["arm"], r["copy_layout"], int(r["target_kib"])): r for r in rows}

# Stage 1 (1T Arm A) equal-weight least squares fit (base 0.090 ns/element fixed)
base = 0.090
in_l2_all, in_l2_str, in_l2_tra = [], [], []
bey_all, bey_str, bey_tra = [], [], []
for r in rows:
    if r["stage"] != "stage1_1t" or r["arm"] != "arm-a":
        continue
    if r["copy_layout"] == "contiguous":
        continue
    span = int(r["span_bytes"])
    val = float(r["ns_per_element"])
    if span <= (1 << 20):
        extra = val - base
        in_l2_all.append(extra)
        (in_l2_str if r["copy_layout"] == "strided" else in_l2_tra).append(extra)
    else:
        bey_all.append(val)
        (bey_str if r["copy_layout"] == "strided" else bey_tra).append(val)

print("\n--- Stage 1 (1T Arm A) Fit Summary (fixed AVX2 base 0.090 ns/elem) ---")
print(f"shared:    in_l2_extra={statistics.mean(in_l2_all):.6f}  beyond_l2_total={statistics.mean(bey_all):.6f}")
print(f"strided:   in_l2_extra={statistics.mean(in_l2_str):.6f}  beyond_l2_total={statistics.mean(bey_str):.6f}")
print(f"transpose: in_l2_extra={statistics.mean(in_l2_tra):.6f}  beyond_l2_total={statistics.mean(bey_tra):.6f}")

for stage in ("stage1_1t", "stage2_8t"):
    print(f"\n--- Paired Arm A vs Arm B ({stage}) ---")
    print("cell\tw1A/w1B\tw8A/w8B\tchanged\tA_ns/e\tB_ns/e\tB/A\tmhzA\tmhzB\tmhz_diff%")
    for kib in (8, 32, 128, 4096, 16384, 65536):
        for lay in ("contiguous", "strided", "transpose"):
            ra = by_key[(stage, "arm-a", lay, kib)]
            rb = by_key[(stage, "arm-b", lay, kib)]
            w1a, w1b = int(ra["width_for_1t"]), int(rb["width_for_1t"])
            w8a, w8b = int(ra["width_for_8t"]), int(rb["width_for_8t"])
            changed = "yes" if (w8a != w8b if stage == "stage2_8t" else w1a != w1b) else "no"
            a_nse, b_nse = float(ra["ns_per_element"]), float(rb["ns_per_element"])
            ratio = b_nse / a_nse
            ma = 0.5 * (float(ra["active_mhz_before"]) + float(ra["active_mhz_after"]))
            mb = 0.5 * (float(rb["active_mhz_before"]) + float(rb["active_mhz_after"]))
            mdiff = 100.0 * abs(mb - ma) / ma if ma > 0 else float("nan")
            print(f"{lay}-{kib}\t{w1a}/{w1b}\t{w8a}/{w8b}\t{changed}\t{a_nse:.6f}\t{b_nse:.6f}\t{ratio:.4f}\t{ma:.1f}\t{mb:.1f}\t{mdiff:.2f}%")
PY

echo "loadavg_end=$(cat /proc/loadavg)"
echo "=== DONE job=${SLURM_JOB_ID:-none} end=$(date -Is) ==="
