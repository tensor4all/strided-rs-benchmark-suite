#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --job-name=strided590-build
#SBATCH --output=/home/shinaoka/work/strided590/logs/build.%j.log
set -euo pipefail

export PATH="/home/shinaoka/.cargo/bin:$PATH"
WORK_ROOT="/home/shinaoka/work/strided590"
EXPECTED_SHA="7cf0f8cc9c1135e7c350405c91f467d86039ec31"
SRC_CACHE="/home/shinaoka/work/p225.1-strided-590/strided-rs"

mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results"

echo "=== strided590 build job $SLURM_JOB_ID on $(hostname) ==="
date -Is
rustc --version
cargo --version
echo "nproc --all: $(nproc --all)"

if [[ ! -d "$WORK_ROOT/strided-rs/.git" ]]; then
    if [[ -d "$SRC_CACHE/.git" ]]; then
        git clone --no-hardlinks "$SRC_CACHE" "$WORK_ROOT/strided-rs"
    else
        git clone https://github.com/tensor4all/strided-rs.git "$WORK_ROOT/strided-rs"
    fi
fi

git -C "$WORK_ROOT/strided-rs" checkout --detach "$EXPECTED_SHA"
ACTUAL_SHA="$(git -C "$WORK_ROOT/strided-rs" rev-parse HEAD)"
if [[ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]]; then
    echo "ERROR: expected $EXPECTED_SHA, got $ACTUAL_SHA" >&2
    exit 1
fi
if [[ -n "$(git -C "$WORK_ROOT/strided-rs" status --porcelain --untracked-files=no)" ]]; then
    echo "ERROR: strided-rs working tree is dirty" >&2
    exit 1
fi
echo "strided_rs_sha: $ACTUAL_SHA (clean)"

export CARGO_TARGET_DIR="$WORK_ROOT/target"
export RUSTFLAGS="-C target-cpu=znver5"

cargo build --release --manifest-path "$WORK_ROOT/harness/Cargo.toml"

BIN="$CARGO_TARGET_DIR/release/small_tile_590"
echo "=== verify all cells ==="
taskset -c 8 "$BIN" --verify-all
echo "=== list cells ==="
"$BIN" --list-cells
echo "BUILD_OK sha=$ACTUAL_SHA job=$SLURM_JOB_ID bin=$BIN"
