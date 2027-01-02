#!/usr/bin/env python3
"""p400.1 driver: part (a) new vs reference at AFTER, part (b) existing before/after.

Part (a): pairs (new cell, reference cell) run at AFTER only in ABBA order
(A=new, B=ref, B=ref, A=new). Part (b): existing reductions run on the BEFORE
and AFTER binaries in ABBA order (A=before, B=after, B=after, A=before). Both
parts write rows to the same TSV/JSONL; the probe records MHz per row.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

POSITIONS = ("A", "B", "B", "A")
DRYRUN_PAIRS = (
    "abs_sum/f64/300x300/axis1",
    "norm/f32/100000/axis0",
    "squared_norm_into/f64/300x300/axis1",
    "norm_info_vs_reduce_axis/f64/300x300/axis1",
)
DRYRUN_EXISTING = (
    "existing_reduce_axis_sum/f64/300x300/axis1",
    "existing_squared_norm/f64/4194304/axis0",
)


def list_lines(binary: Path, flag: str):
    out = subprocess.run(
        [str(binary), flag], capture_output=True, text=True, check=True
    ).stdout
    return [line for line in out.splitlines() if line.strip()]


def run_one(cmd: list[str], cpus: str):
    full = ["taskset", "-c", cpus, *cmd]
    res = subprocess.run(full, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"command failed rc={res.returncode}: {' '.join(cmd)}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cells", "dryrun"), required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--cpus", required=True)
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--nproc-all", required=True)
    ap.add_argument("--before-sha", required=True)
    ap.add_argument("--after-sha", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--min-block-ms", type=float, default=50.0)
    args = ap.parse_args()

    work_root = Path(__file__).resolve().parent
    bin_root = work_root / "slot" / "bin"
    bin_before = bin_root / "norm_probe-before"
    bin_after = bin_root / "norm_probe-after"
    out_tsv = Path(args.out_tsv)
    out_jsonl = Path(args.out_jsonl)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    for p in (out_tsv, out_jsonl):
        if p.exists():
            p.unlink()

    pair_lines = list_lines(bin_after, "--list-pairs")
    existing_before = list_lines(bin_before, "--list-existing-cells")
    existing_after = list_lines(bin_after, "--list-existing-cells")
    if existing_before != existing_after:
        raise RuntimeError("existing-cell list differs between before and after binaries")

    pairs = []
    for line in pair_lines:
        pair, new_name, ref_name, family, dtype, dims, axes = line.split("\t")
        pairs.append({
            "pair": pair, "new_name": new_name, "ref_name": ref_name,
            "family": family, "dtype": dtype, "dims": dims, "axes": axes,
        })
    existing = []
    for line in existing_before:
        name, family, dtype, dims, axes = line.split("\t")
        existing.append({
            "name": name, "family": family, "dtype": dtype, "dims": dims, "axes": axes,
        })

    if args.mode == "dryrun":
        pairs = [p for p in pairs if p["pair"] in set(DRYRUN_PAIRS)]
        existing = [c for c in existing if c["name"] in set(DRYRUN_EXISTING)]
    rounds = 1 if args.mode == "dryrun" else args.rounds

    def invoke(part, pair, cell, tag, binary, sha, round_i, position):
        cmd = [
            str(binary),
            "--part", part,
            "--pair", pair,
            "--cell", cell,
            "--tag", tag,
            "--threads", str(args.threads),
            "--sha", sha,
            "--host", args.host,
            "--nproc-all", args.nproc_all,
            "--job-id", args.job_id,
            "--cpu-list", args.cpus,
            "--reps", str(args.reps),
            "--min-block-ms", str(args.min_block_ms),
            "--round", str(round_i),
            "--position", position,
            "--tsv-out", str(out_tsv),
            "--jsonl-out", str(out_jsonl),
        ]
        run_one(cmd, args.cpus)
        print(
            f"part={part} pair={pair} threads={args.threads} round={round_i} "
            f"pos={position} tag={tag} cell={cell}",
            flush=True,
        )

    total = 0
    # Part (a): new vs reference, AFTER only, ABBA over the pair.
    for p in pairs:
        for round_i in range(1, rounds + 1):
            for position in POSITIONS:
                if position == "A":
                    cell, tag = p["new_name"], "new"
                else:
                    cell, tag = p["ref_name"], "ref"
                invoke("a", p["pair"], cell, tag, bin_after, args.after_sha, round_i, position)
                total += 1

    # Part (b): existing reductions, BEFORE vs AFTER, ABBA over the binary.
    for c in existing:
        for round_i in range(1, rounds + 1):
            for position in POSITIONS:
                if position == "A":
                    binary, sha, tag = bin_before, args.before_sha, "before"
                else:
                    binary, sha, tag = bin_after, args.after_sha, "after"
                invoke("b", c["name"], c["name"], tag, binary, sha, round_i, position)
                total += 1

    print(
        f"DRIVER_OK mode={args.mode} threads={args.threads} rows={total} "
        f"pairs={len(pairs)} existing={len(existing)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
