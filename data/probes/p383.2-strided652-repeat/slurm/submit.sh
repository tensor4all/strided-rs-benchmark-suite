#!/usr/bin/env bash
# Submit the build+dry-run job and the two per-thread measurement jobs on
# evo2 (Slurm, partition perf). Run on evo2 from the staged WORK_ROOT.
set -euo pipefail

WORK_ROOT="${P383_WORK_ROOT:-/home/shinaoka/work/p383.2-strided652-repeat}"
cd "$WORK_ROOT"
mkdir -p logs results

SB=(sbatch --parsable --partition=perf --exclusive --nodes=1 --ntasks=1
    --cpus-per-task=16 --mem=29000M)

echo "=== test-only ==="
"${SB[@]}" --test-only --time=00:60:00 --job-name=strided652r-build \
    --output="$WORK_ROOT/logs/build.%j.log" "$WORK_ROOT/slurm/build.sbatch"
for t in 1 4; do
    "${SB[@]}" --test-only --time=00:60:00 --job-name=strided652r-threads \
        --output="$WORK_ROOT/logs/threads.%j.log" "$WORK_ROOT/slurm/run_threads.sbatch" "$t"
done

echo "=== submit build+dryrun ==="
build_jid=$("${SB[@]}" --time=00:60:00 --job-name=strided652r-build \
    --output="$WORK_ROOT/logs/build.%j.log" "$WORK_ROOT/slurm/build.sbatch")
echo "build_job=$build_jid"
printf 'kind\tthreads\tjob_id\tdependency\n' > jobs.tsv
printf 'build\t-\t%s\t-\n' "$build_jid" >> jobs.tsv

prev=""
for t in 1 4; do
    if [[ -z "$prev" ]]; then
        dep="afterok:${build_jid}"
    else
        dep="afterok:${build_jid},afterany:${prev}"
    fi
    jid=$("${SB[@]}" --time=00:60:00 --job-name="strided652r-t${t}" \
        --output="$WORK_ROOT/logs/threads${t}.%j.log" \
        --dependency="$dep" \
        "$WORK_ROOT/slurm/run_threads.sbatch" "$t")
    echo "threads=$t job=$jid dep=$dep"
    printf 'threads\t%s\t%s\t%s\n' "$t" "$jid" "$dep" >> jobs.tsv
    prev="$jid"
done
echo "CHAIN_LAST=$prev"
cat jobs.tsv
