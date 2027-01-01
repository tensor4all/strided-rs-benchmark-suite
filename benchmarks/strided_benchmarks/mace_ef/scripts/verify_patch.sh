#!/usr/bin/env bash
# Prove that the capture patch applies to a clean archive of the pin and that
# the instrumented build gives the bits and the dispatch of the clean one.
#   MODEL=DIR INPUT=FILE.extxyz scripts/verify_patch.sh WORK_DIR
# WORK_DIR must not exist. CAPTURED and PLAIN are the `layer` and the `ef` binary
# (default: those of run.sh); the timing binary has to give the clean bits too.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
REPO=$(cd "$ROOT/../../.." && pwd)
WORK=$1
REV=1929f8ab256257331092467f6bf90ebf1e22ba75
: "${MODEL:?}" "${INPUT:?}"
JOBS=${JOBS:-4}
CAPTURED=${CAPTURED:-$REPO/target/mace-ef/build-layer/release/layer}
PLAIN=${PLAIN:-$REPO/target/mace-ef/build-ef/release/ef}
mkdir "$WORK"
WORK=$(cd "$WORK" && pwd)
mkdir "$WORK/patched" "$WORK/clean"
git -C "$REPO/target/mace-ef/llmlip.rs" archive "$REV" | tee >(tar -xf - -C "$WORK/patched") | tar -xf - -C "$WORK/clean"
# --unsafe-paths: the archive is no repository of its own.
(cd "$WORK/patched" && GIT_CEILING_DIRECTORIES="$WORK" git apply --check "$ROOT/adapter/llmlip-ef-capture.diff")
echo "patch applies to a clean archive of $REV"

# The upstream comparison driver, with stress disabled as in the issue.
example="$WORK/clean/crates/llmlip/examples/gap_ef.rs"
sed -e 's/compute_stress: periodic/compute_stress: false/' -e 's/s.len(), periodic)/s.len(), false)/g' \
  "$WORK/clean/crates/llmlip/examples/mp0b3_compare.rs" > "$example"
grep -q 'compute_stress: false' "$example"
CARGO_TARGET_DIR="$WORK/target" cargo build -j"$JOBS" --locked --release -p llmlip --example gap_ef \
  --no-default-features --features parallel --manifest-path "$WORK/clean/Cargo.toml"

unset LLMLIP_MACE_TRACE_TIMINGS
for threads in 1 4; do
  for dtype in f32 f64; do
    key="$WORK/$dtype-$threads"
    RAYON_NUM_THREADS=$threads LLMLIP_DYNAMIC_GRAPH_SIGNATURE=1 LLMLIP_MACE_TRACE_TIMINGS=1 \
      "$WORK/target/release/examples/gap_ef" "$MODEL" "$INPUT" "fp${dtype#f}" direct "$key-clean.jsonl" 2> "$key-clean.log"
    LLMLIP_DYNAMIC_GRAPH_SIGNATURE=1 LLMLIP_MACE_TRACE_TIMINGS=1 \
      "$CAPTURED" capture "$MODEL" "$INPUT" 0 "$dtype" direct "$threads" "$key-fixture" > "$key-capture.json" 2> "$key-capture.log"
    "$PLAIN" run "$MODEL" "$INPUT" "$dtype" direct "$threads" "$key-plain.jsonl"
    python3 - "$key" <<'PY'
import array, json, re, sys
key = sys.argv[1]
clean = json.loads(open(f"{key}-clean.jsonl").readline())
manifest = json.load(open(f"{key}-fixture/manifest.json"))
forces = array.array("d", open(f"{key}-fixture/forces.bin", "rb").read())
plain = json.loads(open(f"{key}-plain.jsonl").readline())
assert all(plain[k] == clean[k] for k in ("energy", "forces", "path")), "the timing binary differs"
assert manifest["energy"] == clean["energy"], "energy bits differ"
assert list(forces) == [v for f in clean["forces"] for v in f], "force bits differ"
assert manifest["route"]["radial_path"] == clean["path"], "radial route differs"
def route(name):
    # One call's worth of trace lines, without the times.
    text = re.sub(r"=[0-9.]+(?=\s|$)", lambda m: "=T" if "." in m[0] else m[0], open(name).read())
    return [line for line in text.splitlines() if line.strip()]
a, b = route(f"{key}-clean.log"), route(f"{key}-capture.log")
assert set(a) == set(b), sorted(set(a) ^ set(b))[:5]
print(f"{key.rsplit('/', 1)[1]}: energy, forces and {len(set(a))} distinct dispatch lines identical")
PY
  done
done
