#!/usr/bin/env bash
#SBATCH --partition=perf
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=29000M
#SBATCH --exclusive
#SBATCH --time=00:05:00
#SBATCH --job-name=strided590-p225.1-build
set -euo pipefail

export PATH="$HOME/.cargo/bin:$PATH"
WORK_ROOT="$HOME/work/strided590/p225.1b"
SRC_CACHE="$HOME/work/strided590/strided-rs"
MAIN_SHA="63af0618df326cd4f215a024ed56a14503056d89"
POSTFIX_SHA="432135cab1c1132f2e8e77591a12de5094880a89"

mkdir -p "$WORK_ROOT/logs"

echo "=== strided590 p225.1b build job $SLURM_JOB_ID on $(hostname) ==="
date -Is
rustc --version
cargo --version
echo "nproc --all: $(nproc --all)"

unset CARGO_ENCODED_RUSTFLAGS
export RUSTFLAGS="-C target-cpu=znver5"
printf 'RUSTFLAGS=%s\n' "$RUSTFLAGS"

kache doctor --verify

build_rev() {
    local rev_tag="$1"
    local expected_sha="$2"
    local rev_root="$WORK_ROOT/$rev_tag"

    echo "=== building $rev_tag ($expected_sha) ==="
    mkdir -p "$rev_root/results"

    if [[ ! -d "$rev_root/strided-rs/.git" ]]; then
        if [[ -d "$SRC_CACHE/.git" ]]; then
            git clone --no-hardlinks "$SRC_CACHE" "$rev_root/strided-rs"
        else
            git clone https://github.com/tensor4all/strided-rs.git "$rev_root/strided-rs"
        fi
    fi

    git -C "$rev_root/strided-rs" fetch https://github.com/tensor4all/strided-rs.git refs/heads/main:refs/remotes/upstream/main "$expected_sha"
    git -C "$rev_root/strided-rs" checkout --detach "$expected_sha"
    local actual_sha
    actual_sha="$(git -C "$rev_root/strided-rs" rev-parse HEAD)"
    if [[ "$actual_sha" != "$expected_sha" ]]; then
        echo "ERROR: expected $expected_sha, got $actual_sha" >&2
        exit 1
    fi
    if [[ -n "$(git -C "$rev_root/strided-rs" status --porcelain --untracked-files=no)" ]]; then
        echo "ERROR: strided-rs working tree is dirty for $rev_tag" >&2
        exit 1
    fi
    echo "strided_rs_sha($rev_tag): $actual_sha (clean)"

    export CARGO_TARGET_DIR="$rev_root/target-znver5"
    printf 'CARGO_TARGET_DIR=%s\n' "$CARGO_TARGET_DIR"
    cargo build --release --manifest-path "$rev_root/harness/Cargo.toml"

    local bin="$CARGO_TARGET_DIR/release/small_tile_590"
    echo "=== verify all 16 cells ($rev_tag) ==="
    diff -u <(sort "$WORK_ROOT/cells.txt") <("$bin" --list-cells | sort)
    while IFS= read -r cell; do
        taskset -c 8 "$bin" --cell "$cell" --verify-only
    done < "$WORK_ROOT/cells.txt"
    echo "BUILD_REV_OK rev_tag=$rev_tag sha=$actual_sha bin=$bin"
}

build_rev "main-63af0618" "$MAIN_SHA"
build_rev "postfix-432135ca" "$POSTFIX_SHA"

echo "BUILD_OK job=$SLURM_JOB_ID main=$MAIN_SHA postfix=$POSTFIX_SHA"
