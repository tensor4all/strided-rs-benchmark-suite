#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:10:00
#SBATCH --job-name=strided621-build
set -euo pipefail

export PATH="/home/shinaoka/.cargo/bin:$PATH"
WORK_ROOT="/home/shinaoka/work/p302.1-strided621"
SRC_CACHE="/home/shinaoka/work/p253.1-strided590/strided-rs"
mkdir -p "$WORK_ROOT/logs" "$WORK_ROOT/results" "$WORK_ROOT/bin"

echo "=== strided621 build job $SLURM_JOB_ID on $(hostname) ==="
date -Is
rustc --version
cargo --version
echo "nproc --all: $(nproc --all)"
kache doctor --verify

build_rev() {
    local sha="$1"
    local tag="$2"
    local dir="$WORK_ROOT/strided-rs-$tag"
    local harness="$WORK_ROOT/harness-$tag"
    local target="$WORK_ROOT/target-$tag"

    if [[ ! -d "$dir/.git" ]]; then
        git clone --no-hardlinks "$SRC_CACHE" "$dir"
    fi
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

    local bin="$WORK_ROOT/bin/perm_rows_621-$tag"
    cp "$CARGO_TARGET_DIR/release/perm_rows_621" "$bin"
    chmod +x "$bin"

    diff -u <(sort "$WORK_ROOT/cells.txt") <("$bin" --list-cells | sort)
    while IFS= read -r cell; do
        taskset -c 8 "$bin" --cell "$cell" --verify-only
    done < "$WORK_ROOT/cells.txt"
}

build_rev ec043fe6cc17ddce0fa8602d9e9c7be314b372b6 ec043fe6
build_rev 7cf0f8cc9c1135e7c350405c91f467d86039ec31 7cf0f8c

echo "BUILD_OK job=$SLURM_JOB_ID"
