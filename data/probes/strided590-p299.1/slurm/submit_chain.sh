#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/work/strided590-p299.1"
SHA="026c43ff45cdbd164227b5f9ed72948842a8363f"
REV_TAG="main-026c43ff"
NICE=100000

deps="$(squeue -h -o %i | sort -n | paste -sd: -)"
if [[ -z "$deps" ]]; then
    dep_arg=()
else
    dep_arg=(--dependency="afterany:$deps")
fi

build_id="$(sbatch --parsable "${dep_arg[@]}" --nice="$NICE" --job-name=strided590-p299.1-build build.sbatch)"
build_id="${build_id%%;*}"

printf 'role\trev_tag\tstrided_rs_sha\tcell\tjob_id\tdependency\ttime_limit\tnice\n' > jobs.tsv
printf 'build\t%s\t%s\tall\t%s\tafterany:%s\t00:05:00\t%s\n' "$REV_TAG" "$SHA" "$build_id" "$deps" "$NICE" >> jobs.tsv

prev="$build_id"
while IFS= read -r cell; do
    [[ -n "$cell" ]] || continue
    dep="afterany:$prev"
    jid="$(sbatch --parsable --dependency="$dep" --nice="$NICE" --job-name="strided590-p299.1-cell-$cell" run_cell.sbatch "$REV_TAG" "$SHA" "$cell")"
    jid="${jid%%;*}"
    printf 'cell\t%s\t%s\t%s\t%s\t%s\t00:03:00\t%s\n' "$REV_TAG" "$SHA" "$cell" "$jid" "$dep" "$NICE" >> jobs.tsv
    prev="$jid"
done < cells.txt

cat jobs.tsv
echo "BUILD_JOB=$build_id"
echo "LAST_JOB=$prev"
