#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --job-name=strided590-p299.1-build
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
WORK_ROOT="$HOME/work/strided590/p299.1"
SRC_CACHE="$HOME/work/strided590/strided-rs"
REV_TAG="${1:-main-026c43ff}"
MAIN_SHA="${2:-026c43ff45cdbd164227b5f9ed72948842a8363f}"

mkdir -p "$WORK_ROOT/logs"

echo "=== strided590 p299.1 build job $SLURM_JOB_ID on $(hostname) ==="
date -Is
rustc --version
cargo --version
echo "nproc --all: $(nproc --all)"

unset CARGO_ENCODED_RUSTFLAGS
export RUSTFLAGS="-C target-cpu=znver5"
printf 'RUSTFLAGS=%s\n' "$RUSTFLAGS"

kache doctor --verify

rev_tag="$REV_TAG"
rev_root="$WORK_ROOT/$rev_tag"

echo "=== building $rev_tag ($MAIN_SHA) ==="
mkdir -p "$rev_root/results"

if [[ ! -d "$rev_root/strided-rs/.git" ]]; then
    if [[ -d "$SRC_CACHE/.git" ]]; then
        git clone --no-hardlinks "$SRC_CACHE" "$rev_root/strided-rs"
    else
        git clone https://github.com/tensor4all/strided-rs.git "$rev_root/strided-rs"
    fi
fi

git -C "$rev_root/strided-rs" fetch https://github.com/tensor4all/strided-rs.git refs/heads/main:refs/remotes/upstream/main
git -C "$rev_root/strided-rs" checkout --detach "$MAIN_SHA"
actual_sha="$(git -C "$rev_root/strided-rs" rev-parse HEAD)"
if [[ "$actual_sha" != "$MAIN_SHA" ]]; then
    echo "ERROR: expected $MAIN_SHA, got $actual_sha" >&2
    exit 1
fi
if [[ -n "$(git -C "$rev_root/strided-rs" status --porcelain --untracked-files=no)" ]]; then
    echo "ERROR: strided-rs working tree is dirty for $rev_tag" >&2
    exit 1
fi
echo "strided_rs_sha($rev_tag): $actual_sha (clean)"

rm -rf "$rev_root/harness"
cp -a "$WORK_ROOT/harness" "$rev_root/harness"
export CARGO_TARGET_DIR="$rev_root/target-znver5"
printf 'CARGO_TARGET_DIR=%s\n' "$CARGO_TARGET_DIR"
cargo build --release --manifest-path "$rev_root/harness/Cargo.toml"

bin="$CARGO_TARGET_DIR/release/small_tile_590"
echo "=== verify all 16 cells ($rev_tag) ==="
diff -u <(sort "$WORK_ROOT/cells.txt") <("$bin" --list-cells | sort)
while IFS= read -r cell; do
    taskset -c 8 "$bin" --cell "$cell" --verify-only
done < "$WORK_ROOT/cells.txt"
echo "BUILD_REV_OK rev_tag=$rev_tag sha=$actual_sha bin=$bin"

echo "BUILD_OK job=$SLURM_JOB_ID main=$MAIN_SHA"
