#!/usr/bin/env bash
# Combine the per-thread TSVs into results/rows.tsv on the measuring host.
set -euo pipefail

WORK_ROOT="${P383_WORK_ROOT:-/home/shinaoka/work/p383.2-strided652-repeat}"
cd "$WORK_ROOT"
OUT="$WORK_ROOT/results/rows.tsv"
: > "$OUT"
first=1
for t in 1 4; do
    for f in results/threads${t}.job*.tsv; do
        [[ -f "$f" ]] || continue
        if [[ "$first" == "1" ]]; then
            cat "$f" >> "$OUT"
            first=0
        else
            tail -n +2 "$f" >> "$OUT"
        fi
    done
done
echo "rows_tsv=$OUT"
wc -l "$OUT"
