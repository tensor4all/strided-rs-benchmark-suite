#!/bin/bash
# threadteam-rs#144 ISSP job body.  Queue, node count, CPUs, walltime, job name
# and output paths are given on the sbatch command line (see submit.sh).
#
# Usage (passed as script arguments):
#   run.sbatch <smoke|full> <cpu|fat>
#
# All builds and timing run inside the exclusive allocation.  Results go to
# $HOME/work/threadteam-144/run-<jobid>/.
set -euo pipefail

MODE="${1:-full}"
NODE_TYPE="${2:-cpu}"

CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-$HOME/work/threadteam-144}"
RUN_DIR="$CAMPAIGN_ROOT/run-${SLURM_JOB_ID:-local}"
HARNESS_SRC="${HARNESS_SRC:-$CAMPAIGN_ROOT/harness}"
TT_REPO="${THREADTEAM_REPO:-$CAMPAIGN_ROOT/threadteam-rs}"
export PATH="$HOME/.cargo/bin:/usr/bin:/bin:$PATH"

mkdir -p "$RUN_DIR" "$CAMPAIGN_ROOT/logs"

if [[ ! -d "$HARNESS_SRC/src" ]]; then
    echo "ERROR: harness source missing: $HARNESS_SRC" >&2
    exit 2
fi

ARM_A_LABEL="a-218dfad"
ARM_A_SHA="218dfad62f7d3758676693671eb28cc51f7e215c"
ARM_B_LABEL="b-d9fea5f"
ARM_B_SHA="d9fea5f5b85ddc39d7e75e971362355ba97ed5df"
ARM_C_LABEL="c-pr146"
ARM_C_SHA="6c4536de491e157fd7cb5affed2857d124ed52ec"

# The login-node submit.sh stages the harness and the threadteam-rs checkout.
if [[ ! -d "$TT_REPO/.git" ]]; then
    echo "ERROR: threadteam-rs checkout missing: $TT_REPO (run submit.sh on the login node first)" >&2
    exit 2
fi
for sha in "$ARM_A_SHA" "$ARM_B_SHA" "$ARM_C_SHA"; do
    if ! git -C "$TT_REPO" cat-file -e "${sha}^{commit}" 2>/dev/null; then
        echo "ERROR: commit $sha not present in $TT_REPO (run submit.sh on the login node first)" >&2
        exit 2
    fi
done

HOST_NAME="$(hostname)"
JOB_ID="${SLURM_JOB_ID:-none}"
PARTITION="${SLURM_JOB_PARTITION:-none}"
NPROC_VAL="$(nproc)"
CPU_MODEL="$(grep -m1 '^model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//')"

case "$NODE_TYPE" in
    cpu)
        if ! echo "$CPU_MODEL" | grep -q 'EPYC 7702'; then
            echo "ERROR: expected AMD EPYC 7702 (Rome) on cpu node, got: $CPU_MODEL" >&2
            exit 2
        fi
        if [[ "$NPROC_VAL" != 128 ]]; then
            echo "ERROR: expected nproc=128 on cpu node, got $NPROC_VAL" >&2
            exit 2
        fi
        TARGET_CPU="znver2"
        ;;
    fat)
        if ! echo "$CPU_MODEL" | grep -q 'Xeon Platinum 8280'; then
            echo "ERROR: expected Intel Xeon Platinum 8280 on fat node, got: $CPU_MODEL" >&2
            exit 2
        fi
        if [[ "$NPROC_VAL" != 112 ]]; then
            echo "ERROR: expected nproc=112 on fat node, got $NPROC_VAL" >&2
            exit 2
        fi
        TARGET_CPU="cascadelake"
        ;;
    *)
        echo "ERROR: unknown node type $NODE_TYPE" >&2
        exit 2
        ;;
esac

if [[ "$MODE" == "smoke" ]]; then
    BLOCK_MS=20
    BLOCKS=3
    PASSES=1
else
    BLOCK_MS=50
    BLOCKS=11
    PASSES=2
fi

{
    echo "job_id=$JOB_ID partition=$PARTITION host=$HOST_NAME mode=$MODE node_type=$NODE_TYPE start=$(date -Is)"
    echo "nproc=$NPROC_VAL cpu_model=$CPU_MODEL target_cpu=$TARGET_CPU"
    echo "rustc=$(command -v rustc) ($(rustc --version 2>&1))"
    echo "cargo=$(command -v cargo) ($(cargo --version 2>&1))"
    echo "loadavg_start=$(cat /proc/loadavg)"
    echo "=== lscpu ==="
    lscpu
    echo "=== numactl -H ==="
    numactl -H
} > "$RUN_DIR/job_facts.txt" 2>&1

echo "=== JOB FACTS ==="
cat "$RUN_DIR/job_facts.txt"

NODE0_CPUS="$(cat /sys/devices/system/node/node0/cpulist 2>/dev/null || true)"
if [[ -z "$NODE0_CPUS" ]]; then
    echo "ERROR: cannot read /sys/devices/system/node/node0/cpulist" >&2
    exit 2
fi
echo "node0_cpulist=$NODE0_CPUS"

# Validate the documented NUMA topology before any measurement.
python3 - "$NODE_TYPE" <<'PY'
import glob, sys

kind = sys.argv[1]
want_nodes, want_cpus = (8, 16) if kind == "cpu" else (4, 28)
nodes = []
for path in sorted(glob.glob("/sys/devices/system/node/node[0-9]*/cpulist")):
    text = open(path).read().strip()
    cpus = []
    for piece in text.split(","):
        if not piece:
            continue
        lo, _, hi = piece.partition("-")
        cpus.extend(range(int(lo), int(hi or lo) + 1))
    nodes.append(cpus)
if len(nodes) != want_nodes or any(len(c) != want_cpus for c in nodes):
    sys.exit("ERROR: expected %d NUMA nodes of %d CPUs, got %s" % (
        want_nodes, want_cpus, [len(c) for c in nodes]))
sibs = open("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list").read().strip()
sib_count = 0
for piece in sibs.split(","):
    if not piece:
        continue
    lo, _, hi = piece.partition("-")
    sib_count += int(hi or lo) - int(lo) + 1
if sib_count != 1:
    sys.exit("ERROR: expected SMT off (1 sibling), got thread_siblings_list=%s" % sibs)
print("topology_check=OK nodes=%d cpus_per_node=%d smt_siblings=%d" % (
    len(nodes), want_cpus, sib_count))
PY

cleanup_worktrees() {
    for label in "$ARM_A_LABEL" "$ARM_B_LABEL" "$ARM_C_LABEL"; do
        git -C "$TT_REPO" worktree remove --force "$RUN_DIR/build/$label/threadteam" 2>/dev/null || true
    done
}
trap cleanup_worktrees EXIT

build_arm() {
    local label="$1" sha="$2" feature="$3"
    local dir="$RUN_DIR/build/$label"
    mkdir -p "$dir"
    rm -rf "$dir/harness" "$dir/threadteam"
    cp -a "$HARNESS_SRC" "$dir/harness"
    rm -rf "$dir/harness/target"
    git -C "$TT_REPO" worktree add --detach "$dir/threadteam" "$sha"
    echo "=== BUILD $label $sha ($feature) ==="
    if ! ( cd "$dir/harness" && CARGO_TARGET_DIR="$dir/target" RUSTFLAGS="-C target-cpu=$TARGET_CPU" \
        cargo build --release --offline --features "$feature" ); then
        echo "offline build failed; retrying without --offline" >&2
        ( cd "$dir/harness" && CARGO_TARGET_DIR="$dir/target" RUSTFLAGS="-C target-cpu=$TARGET_CPU" \
            cargo build --release --features "$feature" )
    fi
    sha256sum "$dir/target/release/tt144_harness"
}

build_arm "$ARM_A_LABEL" "$ARM_A_SHA" old_api
build_arm "$ARM_B_LABEL" "$ARM_B_SHA" new_api
build_arm "$ARM_C_LABEL" "$ARM_C_SHA" new_api

run_invocation() {
    local arm="$1" sha="$2" placement="$3" scope="$4" pass="$5"
    local bin="$RUN_DIR/build/$arm/target/release/tt144_harness"
    local args=(
        --arm "$arm" --sha "$sha" --placement "$placement"
        --node-type "$NODE_TYPE" --scope "$scope" --pass "$pass"
        --block-ms "$BLOCK_MS" --blocks "$BLOCKS"
        --out-rows "$RUN_DIR/rows.tsv"
        --out-map "$RUN_DIR/mapping.tsv"
        --out-pred "$RUN_DIR/predictions.tsv"
        --out-meta "$RUN_DIR/meta.tsv"
    )
    echo "=== RUN arm=$arm placement=$placement scope=$scope pass=$pass ==="
    if [[ "$scope" == "one-node" ]]; then
        taskset -c "$NODE0_CPUS" "$bin" "${args[@]}"
    else
        "$bin" "${args[@]}"
    fi
}

run_combo() {
    local arm="$1" sha="$2" placement="$3" pass="$4"
    run_invocation "$arm" "$sha" "$placement" full "$pass"
    run_invocation "$arm" "$sha" "$placement" one-node "$pass"
}

run_pass() {
    local pass="$1" order="$2"
    if [[ "$order" == "forward" ]]; then
        run_combo "$ARM_A_LABEL" "$ARM_A_SHA" default "$pass"
        run_combo "$ARM_B_LABEL" "$ARM_B_SHA" default "$pass"
        run_combo "$ARM_C_LABEL" "$ARM_C_SHA" default "$pass"
        run_combo "$ARM_C_LABEL" "$ARM_C_SHA" old_order "$pass"
    else
        run_combo "$ARM_C_LABEL" "$ARM_C_SHA" old_order "$pass"
        run_combo "$ARM_C_LABEL" "$ARM_C_SHA" default "$pass"
        run_combo "$ARM_B_LABEL" "$ARM_B_SHA" default "$pass"
        run_combo "$ARM_A_LABEL" "$ARM_A_SHA" default "$pass"
    fi
}

if [[ "$PASSES" == 1 ]]; then
    run_pass 1 forward
else
    run_pass 1 forward
    run_pass 2 reverse
fi

echo "loadavg_end=$(cat /proc/loadavg)"
echo "rows=$(($(wc -l < "$RUN_DIR/rows.tsv") - 1))"
echo "=== DONE job=$JOB_ID mode=$MODE node_type=$NODE_TYPE end=$(date -Is) ==="
