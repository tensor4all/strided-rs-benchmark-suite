#!/usr/bin/env bash
set -euo pipefail

DRY_RUN=0
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=1
fi

cd "$HOME/work/strided590/p299.1"
REV_TAG_99="release-99f1e38b"
SHA_99="99f1e38b79128a92cc38331c614c8111e26059cd"
REV_TAG_MAIN="main-026c43ff"
SHA_MAIN="026c43ff45cdbd164227b5f9ed72948842a8363f"
NICE=100000
JOBS_FILE="jobs-step1.tsv"

configs=()
while IFS= read -r cell; do
    [[ -n "$cell" ]] || continue
    for run in 1 2; do
        configs+=("$REV_TAG_99" "$SHA_99" "$cell" "$run")
    done
done < cells.txt
for cell in c64_3x3x16384 c64_8x8x16384; do
    for run in 1 2; do
        configs+=("$REV_TAG_MAIN" "$SHA_MAIN" "$cell" "$run")
    done
done

if (( DRY_RUN )); then
    rc=0
    sbatch --test-only --parsable --nice="$NICE" --job-name="strided590-p299.1-build-$REV_TAG_99" build.sbatch "$REV_TAG_99" "$SHA_99" || rc=$?
    prev=""
    for ((i=0; i<${#configs[@]}; i+=4)); do
        tag="${configs[i]}"; sha="${configs[i+1]}"; cell="${configs[i+2]}"; run="${configs[i+3]}"
        dep_arg=()
        if [[ -n "$prev" ]]; then dep_arg=(--dependency="afterany:$prev"); fi
        sbatch --test-only --parsable "${dep_arg[@]}" --nice="$NICE" --job-name="strided590-p299.1-cell-$tag-$cell-r$run" run_cell.sbatch "$tag" "$sha" "$cell" || rc=$?
        # For a test-only chain, pretend the previous id is the build or a dummy;
        # sbatch --test-only does not consume the real dependency unless it exists.
        prev=""
    done
    exit "$rc"
fi

if [[ -n "${BUILD_JOB_ID:-}" ]]; then
    build_id="$BUILD_JOB_ID"
else
    build_id="$(sbatch --parsable --nice="$NICE" --job-name="strided590-p299.1-build-$REV_TAG_99" build.sbatch "$REV_TAG_99" "$SHA_99")"
    build_id="${build_id%%;*}"
fi
printf 'role\trev_tag\tstrided_rs_sha\tcell\trun\tjob_id\tdependency\ttime_limit\tnice\n' > "$JOBS_FILE"
printf 'build\t%s\t%s\tall\t-\t%s\t-\t00:05:00\t%s\n' "$REV_TAG_99" "$SHA_99" "$build_id" "$NICE" >> "$JOBS_FILE"

prev="$build_id"
for ((i=0; i<${#configs[@]}; i+=4)); do
    tag="${configs[i]}"; sha="${configs[i+1]}"; cell="${configs[i+2]}"; run="${configs[i+3]}"
    dep="afterany:$prev"
    jid="$(sbatch --parsable --dependency="$dep" --nice="$NICE" --job-name="strided590-p299.1-cell-$tag-$cell-r$run" run_cell.sbatch "$tag" "$sha" "$cell")"
    jid="${jid%%;*}"
    printf 'cell\t%s\t%s\t%s\t%s\t%s\t%s\t00:03:00\t%s\n' "$tag" "$sha" "$cell" "$run" "$jid" "$dep" "$NICE" >> "$JOBS_FILE"
    prev="$jid"
done

cat "$JOBS_FILE"
echo "BUILD_JOB=$build_id"
echo "LAST_JOB=$prev"
