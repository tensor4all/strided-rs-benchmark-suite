#!/usr/bin/env bash
set -euo pipefail
WORK_ROOT=/home/shinaoka/work/p302.1-strided621
cd "$WORK_ROOT"
prev=4353
printf 'kind\ttag\tcell\tjob_id\tdependency\n' > jobs.tsv
submit_cell() {
  local tag="$1" cell="$2"
  local jid
  jid=$(sbatch --parsable --partition=perf --exclusive --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --time=00:05:00 \
      --job-name="strided621-${tag}-${cell}" \
      --output="$WORK_ROOT/logs/${tag}.${cell}.%j.log" \
      --dependency="afterany:${prev}" \
      "$WORK_ROOT/run_cell.sbatch" "$tag" "$cell")
  printf 'cell\t%s\t%s\t%s\tafterany:%s\n' "$tag" "$cell" "$jid" "$prev" >> jobs.tsv
  echo "submitted $tag $cell -> $jid (afterany:$prev)"
  prev="$jid"
}
submit_cell ec043fe6 f64_512x512_T
submit_cell 7cf0f8c f64_512x512_T
for cell in c64_512x512_T f64_1024x1024_T f64_2048x2048_T f64_3d_256_201 f64_3d_256_102 f64_6d_rotation f64_20d_reverse f64_24d_scattered f64_24d_contiguous; do
  submit_cell ec043fe6 "$cell"
  submit_cell 7cf0f8c "$cell"
done
echo "CHAIN_LAST=$prev"
