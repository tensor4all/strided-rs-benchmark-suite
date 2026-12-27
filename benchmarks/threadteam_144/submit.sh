#!/bin/bash
# Dry-run-first submit wrapper for threadteam-rs#144 on ohtaka.
#
# Usage:
#   ./submit.sh --prepare       # copy harness/scripts to ~/work/threadteam-144 and clone threadteam-rs
#   ./submit.sh --dry-run       # stage, then sbatch --test-only for all four jobs
#   ./submit.sh --submit        # stage, dry-run, then submit all four jobs
#   ./submit.sh --print         # print the four sbatch lines
#
# Results: ~/work/threadteam-144/run-<jobid>/
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
CAMPAIGN_ROOT="${CAMPAIGN_ROOT:-$HOME/work/threadteam-144}"
TT_REPO="${THREADTEAM_REPO:-$CAMPAIGN_ROOT/threadteam-rs}"
MODE="dry-run"

case "${1:-}" in
    ""|--dry-run) MODE="dry-run" ;;
    --submit)     MODE="submit" ;;
    --prepare)    MODE="prepare" ;;
    --print)      MODE="print" ;;
    *)
        echo "Usage: $0 [--prepare|--dry-run|--submit|--print]" >&2
        exit 2
        ;;
esac

ARM_A_SHA="218dfad62f7d3758676693671eb28cc51f7e215c"
ARM_B_SHA="d9fea5f5b85ddc39d7e75e971362355ba97ed5df"
ARM_C_SHA="6c4536de491e157fd7cb5affed2857d124ed52ec"

SBATCH_RUN="$CAMPAIGN_ROOT/run.sbatch"

print_lines() {
    cat <<EOF
sbatch -p i8cpu -N 1 -n 1 -c 128 --exclusive --time=00:15:00 -J tt144-smoke-cpu -D $CAMPAIGN_ROOT -o $CAMPAIGN_ROOT/logs/%x.%j.out -e $CAMPAIGN_ROOT/logs/%x.%j.err $SBATCH_RUN smoke cpu
sbatch -p i1fat -N 1 -n 1 -c 112 --exclusive --time=00:15:00 -J tt144-smoke-fat -D $CAMPAIGN_ROOT -o $CAMPAIGN_ROOT/logs/%x.%j.out -e $CAMPAIGN_ROOT/logs/%x.%j.err $SBATCH_RUN smoke fat
sbatch -p F1cpu -N 1 -n 1 -c 128 --exclusive --time=00:30:00 -J tt144-cpu-1 -D $CAMPAIGN_ROOT -o $CAMPAIGN_ROOT/logs/%x.%j.out -e $CAMPAIGN_ROOT/logs/%x.%j.err $SBATCH_RUN full cpu
sbatch -p F2fat -N 1 -n 1 -c 112 --exclusive --time=00:30:00 -J tt144-fat-1 -D $CAMPAIGN_ROOT -o $CAMPAIGN_ROOT/logs/%x.%j.out -e $CAMPAIGN_ROOT/logs/%x.%j.err $SBATCH_RUN full fat
EOF
}

if [[ "$MODE" == "print" ]]; then
    print_lines
    exit 0
fi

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

if [[ "$MODE" == "prepare" ]]; then
    echo "Staged in $CAMPAIGN_ROOT"
    print_lines
    exit 0
fi

echo "=== DRY RUN (sbatch --test-only) ==="
sbatch --test-only -p i8cpu -N 1 -n 1 -c 128 --exclusive --time=00:15:00 -J tt144-smoke-cpu -D "$CAMPAIGN_ROOT" -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" "$SBATCH_RUN" smoke cpu
sbatch --test-only -p i1fat -N 1 -n 1 -c 112 --exclusive --time=00:15:00 -J tt144-smoke-fat -D "$CAMPAIGN_ROOT" -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" "$SBATCH_RUN" smoke fat
sbatch --test-only -p F1cpu -N 1 -n 1 -c 128 --exclusive --time=00:30:00 -J tt144-cpu-1 -D "$CAMPAIGN_ROOT" -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" "$SBATCH_RUN" full cpu
sbatch --test-only -p F2fat -N 1 -n 1 -c 112 --exclusive --time=00:30:00 -J tt144-fat-1 -D "$CAMPAIGN_ROOT" -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" "$SBATCH_RUN" full fat

if [[ "$MODE" == "dry-run" ]]; then
    echo "Dry run passed. Pass --submit to submit the four jobs."
    exit 0
fi

echo "=== SUBMIT (four exclusive jobs, 1.5 node-h cap) ==="
sbatch --parsable -p i8cpu -N 1 -n 1 -c 128 --exclusive --time=00:15:00 -J tt144-smoke-cpu -D "$CAMPAIGN_ROOT" -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" "$SBATCH_RUN" smoke cpu
sbatch --parsable -p i1fat -N 1 -n 1 -c 112 --exclusive --time=00:15:00 -J tt144-smoke-fat -D "$CAMPAIGN_ROOT" -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" "$SBATCH_RUN" smoke fat
sbatch --parsable -p F1cpu -N 1 -n 1 -c 128 --exclusive --time=00:30:00 -J tt144-cpu-1 -D "$CAMPAIGN_ROOT" -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" "$SBATCH_RUN" full cpu
sbatch --parsable -p F2fat -N 1 -n 1 -c 112 --exclusive --time=00:30:00 -J tt144-fat-1 -D "$CAMPAIGN_ROOT" -o "$CAMPAIGN_ROOT/logs/%x.%j.out" -e "$CAMPAIGN_ROOT/logs/%x.%j.err" "$SBATCH_RUN" full fat
