#!/bin/bash
# All 16 cells, one process per cell. The measured cells are pinned to one set of
# cores; the caller may keep the observer off them with
#   taskset -c <observer-cpus> ./campaign.sh
# Override ONE/FOUR after checking the host with `lscpu -e` and a foreign-load
# sweep; the suite default is 1T on core 0 and 4T on cores 0-3.
set -u
cd "$(dirname "$0")"
OUT=${OUT:-results}
mkdir -p "$OUT"
BIN=${BIN:-target/release/mace-ab}
EXT=${EXT:-../../../target/mace-layer1-ab}
ONE=${ONE:-0}
FOUR=${FOUR:-0-3}
SETTLE=${SETTLE:-0}

# CPU affinity is a Linux facility. macOS has no per-thread core binding, so on
# a host without `taskset` the same cells run unpinned and the log says so; the
# thread counts still fix the work each side is allowed to open. Set PIN=1 to
# require pins (a missing `taskset` then fails), PIN=0 to run unpinned anywhere.
PIN=${PIN:-auto}
if [ "$PIN" = auto ]; then
  if command -v taskset >/dev/null 2>&1; then PIN=1; else PIN=0; fi
fi
if [ "$PIN" = 1 ] && ! command -v taskset >/dev/null 2>&1; then
  echo "PIN=1 but taskset is not installed" >&2
  exit 1
fi
run_pinned() {
  cpus=$1
  shift
  if [ "$PIN" = 1 ]; then
    taskset -c "$cpus" "$@"
  else
    "$@"
  fi
}

if [ ! -x "$BIN" ]; then
  echo "missing binary $BIN; run ./run.sh build first" >&2
  exit 1
fi

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
# A 1024-atom VJP process leaves roughly a gigabyte being reclaimed after it
# exits. Linux did not need a pause in the #493/#498 campaigns; the M5 runs set
# SETTLE=5. It also gives the fan a moment between cells.
settle() { if [ "$SETTLE" -gt 0 ]; then sleep "$SETTLE"; fi; }

log="$OUT/campaign.txt"
: > "$log"
{
  echo "=== host $(uname -srm) $(hostname)"
  echo "=== cpus one=$ONE four=$FOUR pin=$PIN settle=$SETTLE"
  if [ -d "$EXT/strided-rs/.git" ]; then
    echo "=== strided-rs $(git -C "$EXT/strided-rs" rev-parse HEAD)"
  fi
  if [ -d "$EXT/llmlip.rs/.git" ]; then
    echo "=== llmlip.rs $(git -C "$EXT/llmlip.rs" rev-parse HEAD)"
  fi
  echo "=== load start $(uptime)"
} >> "$log"

{
  echo "host: $(uname -srm) $(hostname)"
  echo "nproc: $(getconf _NPROCESSORS_ONLN)"
  echo "load: $(uptime)"
  if command -v lscpu >/dev/null 2>&1; then
    echo "l3:"
    lscpu -e=CPU,CORE,SOCKET,NODE,CACHE | sed -n '1,80p'
  fi
} > "$OUT/host.txt"

# Drift guard: the same anchor cell at both ends of the campaign has to agree
# within 15 %, otherwise the run measured a changing machine and is worthless.
anchor() {
  settle
  run_pinned "$ONE" "$BIN" --cell cg-fwd --dtype f64 --threads 1 --atoms 128 \
    --samples 15 --target-ms 20 2>/dev/null
}

echo "=== anchor start $(now) cpus=$ONE pin=$PIN settle=$SETTLE" >> "$log"
start=$(anchor)
echo "$start" >> "$log"
if [ -z "$start" ]; then echo "=== FAILED anchor start" >> "$log"; exit 1; fi

failed=0
for atoms in 128 1024; do
  for dtype in f64 f32; do
    for threads in 1 4; do
      for cell in cg-fwd cg-vjp; do
        cpus="$ONE"
        [ "$threads" = 4 ] && cpus="$FOUR"
        echo "=== $cell $dtype ${threads}T atoms=$atoms cpus=$cpus $(now)" >> "$log"
        settle
        if ! run_pinned "$cpus" "$BIN" --cell "$cell" --dtype "$dtype" \
          --threads "$threads" --atoms "$atoms" --samples 15 --raw-dir "$OUT" \
          >> "$log" 2>&1; then
          echo "FAILED $cell $dtype $threads $atoms" >> "$log"
          failed=1
        fi
      done
    done
  done
done

echo "=== anchor end $(now) cpus=$ONE pin=$PIN settle=$SETTLE" >> "$log"
finish=$(anchor)
echo "$finish" >> "$log"
if [ -z "$finish" ]; then echo "=== FAILED anchor end" >> "$log"; exit 1; fi

python3 - "$start" "$finish" >> "$log" 2>&1 <<'PY'
import json, sys
start, end = json.loads(sys.argv[1]), json.loads(sys.argv[2])
failed = False
for side, read in (("strided", lambda r: r["timings"]["strided"]["median_ns"]),
                   ("llmlip", lambda r: r["timings"]["llmlip"]["median_ns"])):
    a, b = read(start), read(end)
    drift = abs(b - a) / max(a, b)
    print(f"drift {side}: start {a / 1e6:.1f} ms, end {b / 1e6:.1f} ms, {100 * drift:.1f} %")
    if drift > 0.15:
        print(f"DRIFT {side} exceeded 15 %, discard this campaign")
        failed = True
sys.exit(1 if failed else 0)
PY
drift_ok=$?

echo "=== load end $(uptime)" >> "$log"
# A record that is missing or a cell that died makes the run worthless even when
# the anchors agree, so the exit status has to carry both.
if [ $drift_ok -ne 0 ]; then
  echo "=== FAILED drift $(now)" >> "$log"
  exit 1
fi
if [ $failed -ne 0 ]; then
  echo "=== FAILED cells $(now)" >> "$log"
  exit 1
fi
echo "=== done $(now)" >> "$log"
