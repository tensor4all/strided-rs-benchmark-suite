#!/bin/bash
# Dry-run-first submit wrapper for threadteam-rs#144 on ohtaka.
#
# Usage:
#   ./submit.sh --prepare       # copy harness/scripts to ~/work/threadteam-144 and clone threadteam-rs
#   ./submit.sh --dry-run       # stage, then sbatch --test-only for the jobs
#   ./submit.sh --submit-smoke  # stage, dry-run, submit the two smoke jobs and record their IDs
#   ./submit.sh --submit-full   # stage, dry-run, submit the two full jobs with afterany on both smokes
#   ./submit.sh --print         # print the four sbatch lines
#
# Results: ~/work/threadteam-144/run-<jobid>/
# Smoke PASS markers: ~/work/threadteam-144/smoke-{cpu,fat}.PASS
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-$HOME/work/threadteam-144}"
TT_REPO="${THREADTEAM_REPO:-$CAMPAIGN_ROOT/threadteam-rs}"
MODE="dry-run"

case "${1:-}" in
    ""|--dry-run) MODE="dry-run" ;;
    --submit-smoke) MODE="submit-smoke" ;;
    --submit-full)  MODE="submit-full" ;;
    --prepare)      MODE="prepare" ;;
    --print)        MODE="print" ;;
    *)
        echo "Usage: $0 [--prepare|--dry-run|--submit-smoke|--submit-full|--print]" >&2
        exit 2
        ;;
esac

ARM_A_SHA="218dfad62f7d3758676693671eb28cc51f7e215c"
ARM_B_SHA="d9fea5f5b85ddc39d7e75e971362355ba97ed5df"
ARM_C_SHA="6c4536de491e157fd7cb5affed2857d124ed52ec"

SBATCH_RUN="$CAMPAIGN_ROOT/run.sbatch"
SMOKE_ID_FILE="$CAMPAIGN_ROOT/smoke-jobids"
PASS_CPU="$CAMPAIGN_ROOT/smoke-cpu.PASS"
PASS_FAT="$CAMPAIGN_ROOT/smoke-fat.PASS"

run_smoke_cpu() {
    sbatch "$@" -p i8cpu -N 1 -n 1 -c 128 --exclusive --time=00:15:00 \
        -J tt144-smoke-cpu -D "$CAMPAIGN_ROOT" \
        -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" \
        "$SBATCH_RUN" smoke cpu
}

run_smoke_fat() {
    sbatch "$@" -p i1fat -N 1 -n 1 -c 112 --exclusive --time=00:15:00 \
        -J tt144-smoke-fat -D "$CAMPAIGN_ROOT" \
        -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" \
        "$SBATCH_RUN" smoke fat
}

run_full_cpu() {
    local dep="$1"
    shift
    sbatch "$@" -p F1cpu -N 1 -n 1 -c 128 --exclusive --time=00:30:00 \
        -J tt144-cpu-1 --dependency="$dep" -D "$CAMPAIGN_ROOT" \
        -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" \
        "$SBATCH_RUN" full cpu
}

run_full_fat() {
    local dep="$1"
    shift
    sbatch "$@" -p F2fat -N 1 -n 1 -c 112 --exclusive --time=00:30:00 \
        -J tt144-fat-1 --dependency="$dep" -D "$CAMPAIGN_ROOT" \
        -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" \
        "$SBATCH_RUN" full fat
}

print_lines() {
    local cpu_id="<smoke_cpu_jobid>"
    local fat_id="<smoke_fat_jobid>"
    if [[ -f "$SMOKE_ID_FILE" ]]; then
        # shellcheck disable=SC1090
        source "$SMOKE_ID_FILE"
        cpu_id="${SMOKE_CPU_JOBID:-$cpu_id}"
        fat_id="${SMOKE_FAT_JOBID:-$fat_id}"
    fi
    cat <<PRINT_EOF
sbatch -p i8cpu -N 1 -n 1 -c 128 --exclusive --time=00:15:00 -J tt144-smoke-cpu -D $CAMPAIGN_ROOT -o $CAMPAIGN_ROOT/logs/%x.%j.out -e $CAMPAIGN_ROOT/logs/%x.%j.err $SBATCH_RUN smoke cpu
sbatch -p i1fat -N 1 -n 1 -c 112 --exclusive --time=00:15:00 -J tt144-smoke-fat -D $CAMPAIGN_ROOT -o $CAMPAIGN_ROOT/logs/%x.%j.out -e $CAMPAIGN_ROOT/logs/%x.%j.err $SBATCH_RUN smoke fat
sbatch -p F1cpu -N 1 -n 1 -c 128 --exclusive --time=00:30:00 -J tt144-cpu-1 --dependency=afterany:${cpu_id}:${fat_id} -D $CAMPAIGN_ROOT -o $CAMPAIGN_ROOT/logs/%x.%j.out -e $CAMPAIGN_ROOT/logs/%x.%j.err $SBATCH_RUN full cpu
sbatch -p F2fat -N 1 -n 1 -c 112 --exclusive --time=00:30:00 -J tt144-fat-1 --dependency=afterany:${cpu_id}:${fat_id} -D $CAMPAIGN_ROOT -o $CAMPAIGN_ROOT/logs/%x.%j.out -e $CAMPAIGN_ROOT/logs/%x.%j.err $SBATCH_RUN full fat
PRINT_EOF
}

if [[ "$MODE" == "print" ]]; then
    print_lines
    exit 0
fi

stage_and_check() {
    mkdir -p "$CAMPAIGN_ROOT/logs"
    if [[ "$(cd "$HERE" && pwd -P)" != "$(cd "$CAMPAIGN_ROOT" && pwd -P)" ]]; then
        rm -rf "$CAMPAIGN_ROOT/harness"
        cp -a "$HERE/harness" "$CAMPAIGN_ROOT/harness"
        cp -a "$HERE/run.sbatch" "$SBATCH_RUN"
        cp -a "$HERE/submit.sh" "$CAMPAIGN_ROOT/submit.sh"
        chmod +x "$SBATCH_RUN" "$CAMPAIGN_ROOT/submit.sh"
        if [[ -f "$HERE/README.md" ]]; then
            cp -a "$HERE/README.md" "$CAMPAIGN_ROOT/README.md"
        fi
    fi

    if [[ ! -d "$TT_REPO/.git" ]]; then
        echo "=== CLONE threadteam-rs into $TT_REPO ==="
        git clone https://github.com/tensor4all/threadteam-rs.git "$TT_REPO"
    fi
    for sha in "$ARM_A_SHA" "$ARM_B_SHA" "$ARM_C_SHA"; do
        if ! git -C "$TT_REPO" cat-file -e "${sha}^{commit}" 2>/dev/null; then
            git -C "$TT_REPO" fetch -q origin '+refs/pull/146/head:refs/remotes/origin/pr146' 2>/dev/null || true
            git -C "$TT_REPO" fetch -q origin "$sha" 2>/dev/null || true
        fi
        if ! git -C "$TT_REPO" cat-file -e "${sha}^{commit}" 2>/dev/null; then
            echo "ERROR: cannot find threadteam-rs commit $sha in $TT_REPO" >&2
            exit 2
        fi
    done
}

dry_run_smoke() {
    echo "=== DRY RUN smoke (sbatch --test-only) ==="
    run_smoke_cpu --test-only
    run_smoke_fat --test-only
}

dry_run_full() {
    local dep="$1"
    echo "=== DRY RUN full (sbatch --test-only, dependency=$dep) ==="
    run_full_cpu "$dep" --test-only
    run_full_fat "$dep" --test-only
}

stage_and_check

if [[ "$MODE" == "prepare" ]]; then
    echo "Staged in $CAMPAIGN_ROOT"
    print_lines
    exit 0
fi

if [[ "$MODE" == "dry-run" ]]; then
    dry_run_smoke
    if [[ -f "$SMOKE_ID_FILE" ]]; then
        # shellcheck disable=SC1090
        source "$SMOKE_ID_FILE"
        if [[ "${SMOKE_CPU_JOBID:-}" =~ ^[0-9]+$ && "${SMOKE_FAT_JOBID:-}" =~ ^[0-9]+$ ]]; then
            dry_run_full "afterany:${SMOKE_CPU_JOBID}:${SMOKE_FAT_JOBID}"
        else
            echo "Smoke job IDs not recorded yet; full lines are dry-run by --submit-full." >&2
        fi
    else
        echo "Smoke job IDs not recorded yet; full lines are dry-run by --submit-full." >&2
    fi
    echo "Dry run passed. Use --submit-smoke first, then --submit-full."
    exit 0
fi

if [[ "$MODE" == "submit-smoke" ]]; then
    dry_run_smoke
    rm -f "$PASS_CPU" "$PASS_FAT" "$SMOKE_ID_FILE"
    echo "=== SUBMIT SMOKE (two exclusive jobs, smoke gate before full jobs) ==="
    cpu_id="$(run_smoke_cpu --parsable)"
    fat_id="$(run_smoke_fat --parsable)"
    cpu_id="${cpu_id%%;*}"
    fat_id="${fat_id%%;*}"
    if [[ ! "$cpu_id" =~ ^[0-9]+$ || ! "$fat_id" =~ ^[0-9]+$ ]]; then
        echo "ERROR: unexpected sbatch --parsable output: cpu='$cpu_id' fat='$fat_id'" >&2
        exit 2
    fi
    tmp="$SMOKE_ID_FILE.tmp.$$"
    printf 'SMOKE_CPU_JOBID=%s\nSMOKE_FAT_JOBID=%s\n' "$cpu_id" "$fat_id" > "$tmp"
    mv "$tmp" "$SMOKE_ID_FILE"
    echo "smoke_cpu_jobid=$cpu_id"
    echo "smoke_fat_jobid=$fat_id"
    echo "Recorded in $SMOKE_ID_FILE; wait for both smoke PASS markers, then run --submit-full."
    exit 0
fi

if [[ "$MODE" == "submit-full" ]]; then
    if [[ ! -f "$SMOKE_ID_FILE" ]]; then
        echo "ERROR: $SMOKE_ID_FILE missing; run --submit-smoke first" >&2
        exit 2
    fi
    # shellcheck disable=SC1090
    source "$SMOKE_ID_FILE"
    if [[ ! "${SMOKE_CPU_JOBID:-}" =~ ^[0-9]+$ || ! "${SMOKE_FAT_JOBID:-}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: $SMOKE_ID_FILE does not contain numeric SMOKE_CPU_JOBID/SMOKE_FAT_JOBID" >&2
        exit 2
    fi
    dep="afterany:${SMOKE_CPU_JOBID}:${SMOKE_FAT_JOBID}"
    dry_run_full "$dep"
    echo "=== SUBMIT FULL (afterany both smoke jobs, 1.0 node-hour cap) ==="
    cpu_id="$(run_full_cpu "$dep" --parsable)"
    fat_id="$(run_full_fat "$dep" --parsable)"
    cpu_id="${cpu_id%%;*}"
    fat_id="${fat_id%%;*}"
    if [[ ! "$cpu_id" =~ ^[0-9]+$ || ! "$fat_id" =~ ^[0-9]+$ ]]; then
        echo "ERROR: unexpected sbatch --parsable output: cpu='$cpu_id' fat='$fat_id'" >&2
        exit 2
    fi
    echo "full_cpu_jobid=$cpu_id dependency=$dep"
    echo "full_fat_jobid=$fat_id dependency=$dep"
    echo "Full jobs exit early unless both $PASS_CPU and $PASS_FAT contain PASS."
    exit 0
fi
