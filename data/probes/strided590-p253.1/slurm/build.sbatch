#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --job-name=strided590-build
#SBATCH --output=/home/shinaoka/work/p253.1-strided590/logs/build.%j.log
set -euo pipefail

export PATH="/home/shinaoka/.cargo/bin:$PATH"
WORK_ROOT="/home/shinaoka/work/p253.1-strided590"
EXPECTED_SHA="ec043fe6cc17ddce0fa8602d9e9c7be314b372b6"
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

git -C "$WORK_ROOT/strided-rs" fetch https://github.com/tensor4all/strided-rs.git refs/heads/main:refs/remotes/upstream/main "$EXPECTED_SHA"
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

export CARGO_TARGET_DIR="$WORK_ROOT/target-znver5"
unset CARGO_ENCODED_RUSTFLAGS
export RUSTFLAGS="-C target-cpu=znver5"
printf 'RUSTFLAGS=%s\nCARGO_TARGET_DIR=%s\n' "$RUSTFLAGS" "$CARGO_TARGET_DIR"

kache doctor --verify
cargo build --release --manifest-path "$WORK_ROOT/harness/Cargo.toml"

BIN="$CARGO_TARGET_DIR/release/small_tile_590"
echo "=== verify all cells ==="
diff -u <(sort "$WORK_ROOT/cells.txt") <("$BIN" --list-cells | sort)
while IFS= read -r cell; do
    taskset -c 8 "$BIN" --cell "$cell" --verify-only
done < "$WORK_ROOT/cells.txt"
echo "=== list cells ==="
"$BIN" --list-cells
echo "BUILD_OK sha=$ACTUAL_SHA job=$SLURM_JOB_ID bin=$BIN"
