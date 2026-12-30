#!/usr/bin/env bash
# Build the softmax harness against one strided-rs checkout.
#
#   build_for_strided_rev.sh <strided-rs-dir> <out-var-file> [binary]
#
# Writes shell assignments to <out-var-file>:
#   STRIDED_REV, STRIDED_DIRTY, STRIDED_DIR, BIN_DIR, BUILD_FEATURES, BUILD_ENV
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CHECKOUT="$(cd "${1:?strided-rs checkout required}" && pwd -P)"
OUT_FILE="${2:?output variable file required}"
BINARY="${3:-softmax_bench}"

[[ -d "$CHECKOUT/strided-kernel" && -d "$CHECKOUT/strided-nn" ]] || {
    echo "ERROR: $CHECKOUT is not a strided-rs checkout with strided-kernel and strided-nn" >&2
    exit 1
}

rev="$(git -C "$CHECKOUT" rev-parse HEAD)"
dirty=false
[[ -z "$(git -C "$CHECKOUT" status --porcelain --untracked-files=no)" ]] || dirty=true
suffix=""; [[ $dirty == true ]] && suffix="-dirty"
key="${rev:0:12}${suffix}"
staging="$PROJECT_DIR/target/strided-build/$key"
target="$PROJECT_DIR/target/strided-rev/$key"
lock="$PROJECT_DIR/benchmarks/strided_benchmarks/softmax/Cargo.lock"
rm -rf "$staging"
mkdir -p "$staging/src" "$target"
cp "$PROJECT_DIR/benchmarks/strided_benchmarks/softmax/softmax.rs" "$staging/src/main.rs"
[[ -f "$lock" ]] && cp "$lock" "$staging/Cargo.lock"
cat > "$staging/Cargo.toml" <<EOF
[package]
name = "strided-softmax-harness"
version = "0.0.0"
edition = "2021"
publish = false

[workspace]

[features]
parallel = ["strided-kernel/parallel"]

[dependencies]
strided-kernel = { path = "$CHECKOUT/strided-kernel", default-features = false }
strided-nn = { path = "$CHECKOUT/strided-nn" }

[[bin]]
name = "softmax"
path = "src/main.rs"
required-features = ["parallel"]

[profile.release]
debug = false
EOF
features="${BENCH_FEATURES:-parallel}"
[[ -n "$features" ]] || features="parallel"
(
    cd "$staging"
    CARGO_TARGET_DIR="$target" cargo build --release --features "$features" --bin softmax >&2
)
bin_dir="$target/release"
cp "$PROJECT_DIR/scripts/softmax_harness.py" "$bin_dir/$BINARY"
chmod +x "$bin_dir/$BINARY"
cp "$staging/Cargo.lock" "$target/Cargo.lock.resolved"
lock_sha="$(sha256sum "$target/Cargo.lock.resolved" | cut -d' ' -f1)"
{
    printf 'STRIDED_REV=%q\n' "$rev"
    printf 'STRIDED_DIRTY=%q\n' "$dirty"
    printf 'STRIDED_DIR=%q\n' "$CHECKOUT"
    printf 'BIN_DIR=%q\n' "$bin_dir"
    printf 'BUILD_FEATURES=%q\n' "$features"
    printf 'BUILD_ENV=%q\n' "cargo release lock_sha256=$lock_sha"
    printf 'BUILD_LOCK_SHA256=%q\n' "$lock_sha"
} > "$OUT_FILE"
echo "built $BINARY for strided-rs $rev (dirty=$dirty) in $bin_dir" >&2
