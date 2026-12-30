#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --job-name=strided652-build
set -euo pipefail

export PATH="/home/shinaoka/.cargo/bin:$PATH"
WORK_ROOT="${P383_WORK_ROOT:-/home/shinaoka/work/p383.1-strided652}"
SLOT_ROOT="${P383_SLOT_ROOT:-/home/shinaoka/projects/workers/evo-w8/p383.1-strided652}"
BEFORE_SHA="de8a1b1bbde4d628ce88dc16534036667d181c38"
AFTER_SHA="21df2d6b284fb2620a50813c71208d29dab5288d"
JOB_ID="${SLURM_JOB_ID:-rehearsal}"
export REHEARSAL="${P383_REHEARSAL:-0}"

source "$WORK_ROOT/slurm/guard.sh"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results" "$SLOT_ROOT/bin"

echo "=== strided652 build+dryrun job $JOB_ID on $(hostname) ==="
date -Is
rustc --version
cargo --version
echo "nproc --all: $(nproc --all)"
if [[ "${P383_SKIP_KACHE_VERIFY:-0}" != "1" ]]; then
    kache doctor --verify
fi

build_rev() {
    local sha="$1"
    local tag="$2"
    local dir="$SLOT_ROOT/strided-rs-$tag"
    local harness="$SLOT_ROOT/harness-$tag"
    local target="$SLOT_ROOT/target-$tag"

    if [[ ! -d "$dir/.git" ]]; then
        git clone --no-hardlinks "$SLOT_ROOT/strided-rs.bundle" "$dir"
    fi
    git -C "$dir" fetch "$SLOT_ROOT/strided-rs.bundle" '+refs/heads/*:refs/remotes/bundle/*' 2>/dev/null || true
    git -C "$dir" checkout --detach "$sha"
    local actual
    actual="$(git -C "$dir" rev-parse HEAD)"
    if [[ "$actual" != "$sha" ]]; then
        echo "ERROR: expected $sha, got $actual" >&2
        exit 1
    fi
    if [[ -n "$(git -C "$dir" status --porcelain --untracked-files=no)" ]]; then
        echo "ERROR: strided-rs-$tag working tree is dirty" >&2
        exit 1
    fi
    echo "strided_rs_sha[$tag]: $actual (clean)"

    rm -rf "$harness"
    cp -r "$WORK_ROOT/harness-template" "$harness"
    sed -i "s#\.\./strided-rs/#../strided-rs-$tag/#g" "$harness/Cargo.toml"
    grep -n "path =" "$harness/Cargo.toml"

    unset CARGO_ENCODED_RUSTFLAGS
    export RUSTFLAGS="-C target-cpu=znver5"
    export CARGO_TARGET_DIR="$target"
    printf 'RUSTFLAGS=%s\nCARGO_TARGET_DIR=%s\n' "$RUSTFLAGS" "$CARGO_TARGET_DIR"
    cargo build --release --manifest-path "$harness/Cargo.toml"

    local bin="$SLOT_ROOT/bin/row_probe-$tag"
    cp "$CARGO_TARGET_DIR/release/row_probe" "$bin"
    chmod +x "$bin"

    diff -u <(sort "$WORK_ROOT/cells.txt") <("$bin" --list-cells | sort)
    echo "BUILD_REV_OK tag=$tag sha=$actual bin=$bin"
}

build_rev "$BEFORE_SHA" before
build_rev "$AFTER_SHA" after

echo "=== dry run: one long-row cell and one short-row cell, both revisions, ABBA at 4T ==="
OBSERVER_PIN="${P383_OBSERVER_PIN-0}"
WATCH_CPUS="${P383_WATCH_CPUS:-8-15}"
IDLE_SECS="${P383_IDLE_SECS:-3}"
MAX_BUSY_PCT="${P383_MAX_BUSY_PCT:-5.0}"
PIN_CPUS="${P383_PIN_CPUS:-8-11}"
DRY_TSV="$WORK_ROOT/results/dryrun.job${JOB_ID}.tsv"
DRY_JSONL="$WORK_ROOT/results/dryrun.job${JOB_ID}.jsonl"
rm -f "$DRY_TSV" "$DRY_JSONL"

check_host_and_power pre
check_idle_domain pre 3

for cell in f64_softmax_long_262144 f64_norm_short_4096x1024; do
    for pos in A B B A; do
        if [[ "$pos" == "A" ]]; then
            tag="before"; sha="$BEFORE_SHA"
        else
            tag="after"; sha="$AFTER_SHA"
        fi
        bin="$SLOT_ROOT/bin/row_probe-$tag"
        echo "dryrun cell=$cell tag=$tag threads=4 position=$pos"
        taskset -c "$PIN_CPUS" bash -c 'taskset -pc $$; exec "$@"' _ "$bin" \
            --cell "$cell" \
            --threads 4 \
            --sha "$sha" \
            --tag "$tag" \
            --host "$(hostname)" \
            --nproc-all "$(nproc --all)" \
            --job-id "$JOB_ID" \
            --cpu-list "$PIN_CPUS" \
            --reps 11 \
            --min-block-ms 100 \
            --round 0 \
            --position "$pos" \
            --tsv-out "$DRY_TSV" \
            --jsonl-out "$DRY_JSONL"
    done
done

check_idle_domain post 1
check_host_and_power post
echo "DRY_OK tsv=$DRY_TSV jsonl=$DRY_JSONL"
echo "BUILD_OK job=$JOB_ID before=$BEFORE_SHA after=$AFTER_SHA"
