#!/usr/bin/env bash
# The timing matrix, one process per cell and never two at once. The plan, the
# input hashes and the machine state are stored before the first cell runs.
# Called by ../run.sh time OUT_DIR, which sets EF, LAYER, MODEL and FIXTURES.
#   ONE, FOUR      CPU lists of the 1T and 4T cells (Linux)
#   PAIRS          process pairs of the layer comparison (default 12)
#   SIZES          systems (default: silicon128 silicon1024)
#   PAIR_SIZES     systems of the paired comparison (default: silicon128)
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=$1
mkdir "$OUT"
ONE=${ONE:-0}
FOUR=${FOUR:-0-3}
PAIRS=${PAIRS:-12}
SIZES=${SIZES:-"silicon128 silicon1024"}
PAIR_SIZES=${PAIR_SIZES:-silicon128}
first=${SIZES%% *}
SAMPLES=${SAMPLES:-9}
: "${EF:?}" "${LAYER:?}" "${MODEL:?}" "${FIXTURES:?}" "${DATA:?}"

if command -v taskset >/dev/null 2>&1; then pinned=true; else pinned=false; fi
on() {
  local threads=$1; shift
  if $pinned; then
    if [ "$threads" = 1 ]; then taskset -c "$ONE" "$@"; else taskset -c "$FOUR" "$@"; fi
  else
    "$@"
  fi
}
state() {
  date -u +%Y-%m-%dT%H:%M:%SZ
  uptime
  if [ -r /sys/devices/system/cpu/cpufreq/boost ]; then
    echo "boost $(cat /sys/devices/system/cpu/cpufreq/boost) governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  fi
  echo "processes above 10 % CPU:"
  ps -eo pcpu,comm 2>/dev/null | awk 'NR > 1 && $1 > 10' | sort -rn || true
}
hash() { if command -v sha256sum >/dev/null; then sha256sum "$@"; else shasum -a 256 "$@"; fi; }

{
  echo "suite ${MACE_EF_SUITE_REVISION:-unknown}"
  echo "llmlip $(git -C ../../../target/mace-ef/llmlip.rs rev-parse HEAD) + adapter/llmlip-ef-capture.diff"
  echo "strided-rs none: no candidate in this matrix"
  rustc -vV
  echo "profile release, lto thin, codegen-units 1, no RUSTFLAGS: '${RUSTFLAGS:-}'"
  echo "llmlip features: parallel; no external BLAS"
  echo "pinned $pinned one $ONE four $FOUR"
  echo "ef cells: {$SIZES} x {1, 4} threads x f32 direct; f64 and hermite: first size only"
  echo "layer cells: {$SIZES} x {f32, f64} x {llmlip 1, llmlip 4, scalar 1}, $SAMPLES samples"
  echo "pairs: $PAIRS, AB/BA, f32 1T, llmlip then scalar, sizes {$PAIR_SIZES}"
  echo "null: $PAIRS pairs, AB/BA, llmlip / llmlip, full EF, $first f32, 1T and 4T"
  echo "gates: preflight/postflight drift <= 10 %, check.rs and check_ef.py limits"
  (cd "$(dirname "$MODEL")/.." && hash models/mp0b.e3rs/manifest.toml models/mp0b.e3rs/mace_lite.json $(for s in $SIZES; do echo "inputs/$s.extxyz"; done))
  uname -srm
  if command -v lscpu >/dev/null; then lscpu | grep -E 'Model name|^CPU\(s\)|L3'; lscpu -e=CPU,CORE,CACHE,MAXMHZ; else sysctl -n machdep.cpu.brand_string; fi
  state
} > "$OUT/plan.txt"

anchor() { on 1 "$EF" time "$MODEL" "$DATA/inputs/$first.extxyz" f32 direct 1 5 | grep '"ef: unchanged coordinates"'; }
anchor > "$OUT/preflight.jsonl"

for s in $SIZES; do
  for threads in 1 4; do
    on $threads "$EF" time "$MODEL" "$DATA/inputs/$s.extxyz" f32 direct $threads "$SAMPLES" >> "$OUT/ef.jsonl"
  done
done
for threads in 1 4; do
  on $threads "$EF" time "$MODEL" "$DATA/inputs/$first.extxyz" f64 direct $threads "$SAMPLES" >> "$OUT/ef.jsonl"
done
on 1 "$EF" time "$MODEL" "$DATA/inputs/$first.extxyz" f32 hermite 1 1 >> "$OUT/ef.jsonl"

for s in $SIZES; do
  for dtype in f32 f64; do
    on 1 "$LAYER" time "$MODEL" "$FIXTURES/$s-$dtype-1T" 1 llmlip "$SAMPLES" >> "$OUT/layer.jsonl"
    on 1 "$LAYER" time "$MODEL" "$FIXTURES/$s-$dtype-1T" 1 scalar "$SAMPLES" >> "$OUT/layer.jsonl"
    on 4 "$LAYER" time "$MODEL" "$FIXTURES/$s-$dtype-4T" 4 llmlip "$SAMPLES" >> "$OUT/layer.jsonl"
  done
done

for s in $PAIR_SIZES; do
  for ((i = 0; i < PAIRS; i++)); do
    if ((i % 2)); then order="scalar llmlip"; else order="llmlip scalar"; fi
    for side in $order; do
      on 1 "$LAYER" time "$MODEL" "$FIXTURES/$s-f32-1T" 1 "$side" 5 \
        | python3 -c 'import json, sys
for line in sys.stdin: print(json.dumps({"pair": int(sys.argv[1]), "order": sys.argv[2], **json.loads(line)}))' "$i" "$order" >> "$OUT/pairs.jsonl"
    done
  done
done

# No candidate has a full EF call yet: llmlip against itself gives the noise that
# a later A/B has to exceed. One warm-up call and five samples per process.
for threads in 1 4; do
  for ((i = 0; i < PAIRS; i++)); do
    if ((i % 2)); then order="B A"; else order="A B"; fi
    for side in $order; do
      on $threads "$EF" run "$MODEL" "$DATA/inputs/$first.extxyz" f32 direct $threads "$OUT/call.tmp" 6
      python3 scripts/null_record.py "$i" "$side" "$OUT/call.tmp" >> "$OUT/null.jsonl"
      rm "$OUT/call.tmp"
    done
  done
done

anchor > "$OUT/postflight.jsonl"
state > "$OUT/end.txt"
python3 scripts/summarize.py "$OUT" | tee "$OUT/summary.md"
