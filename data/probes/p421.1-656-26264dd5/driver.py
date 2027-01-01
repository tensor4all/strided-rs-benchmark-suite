#!/usr/bin/env python3
"""p421.1 driver: ABBA before/after for strided-rs#656 (main 6bc1d7bc vs head
26264dd5), plus an ABBA pre-#646 baseline arm (2df7b354 vs head) on the #646
regression cells. Every invocation is pinned with taskset and writes one TSV and
one JSONL row.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

POSITIONS = ("A", "B", "B", "A")
DRYRUN_CELLS = (
    "row_ln_vjp_input/f64/longrow_16384",
    "row_ln_vjp_input/f32/longrow_100001",
    "row_ln_vjp_input/f64/shortrow_1024",
    "row_ln_vjp_input/f64/1024x1024/axis0",
    "row_ln_vjp_input/f64/1024x1024/axis1",
    "norm_ln_vjp_input/f64/1024x1024/axis1",
    "norm_silu_vjp_fused/f64/1024x1024/axis1",
    "norm_silu_vjp_two_pass/f64/1024x1024/axis1",
)


def list_cells(binary: Path):
    out = subprocess.run(
        [str(binary), "--list-cells"], capture_output=True, text=True, check=True
    ).stdout
    cells = []
    for line in out.splitlines():
        if not line.strip():
            continue
        name, family, dtype, dims, axes, elements, pre646 = line.split("\t")
        cells.append(
            {
                "name": name,
                "family": family,
                "dtype": dtype,
                "dims": dims,
                "axes": axes,
                "elements": int(elements),
                "pre646": pre646 == "1",
            }
        )
    return cells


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
    ap.add_argument("--pre646-sha", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--min-block-ms", type=float, default=50.0)
    args = ap.parse_args()

    work_root = Path.cwd()
    bin_root = work_root / "slot" / "bin"
    binaries = {
        "before": bin_root / "norm_vjp_probe-before",
        "after": bin_root / "norm_vjp_probe-after",
        "pre646": bin_root / "norm_vjp_probe-pre646",
    }
    for p in binaries.values():
        if not p.is_file():
            raise RuntimeError(f"missing binary {p}")
    out_tsv = Path(args.out_tsv)
    out_jsonl = Path(args.out_jsonl)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    for p in (out_tsv, out_jsonl):
        if p.exists():
            p.unlink()

    all_cells = list_cells(binaries["after"])
    by_name = {c["name"]: c for c in all_cells}
    if args.mode == "dryrun":
        missing = [n for n in DRYRUN_CELLS if n not in by_name]
        if missing:
            raise RuntimeError(f"missing dryrun cells: {missing}")
        cells = [by_name[n] for n in DRYRUN_CELLS]
        rounds = 1
    else:
        cells = all_cells
        rounds = args.rounds
    print(
        f"driver cells={len(cells)} rounds={rounds} reps={args.reps} "
        f"min_block_ms={args.min_block_ms} mode={args.mode}",
        flush=True,
    )

    def invoke(part, cell, binary, sha, tag, link, round_i, position):
        cmd = [
            str(binary),
            "--cell",
            cell["name"],
            "--pair",
            cell["name"],
            "--threads",
            str(args.threads),
            "--cpu-list",
            args.cpus,
            "--sha",
            sha,
            "--tag",
            tag,
            "--part",
            part,
            "--link",
            link,
            "--host",
            args.host,
            "--nproc-all",
            args.nproc_all,
            "--job-id",
            args.job_id,
            "--reps",
            str(args.reps),
            "--min-block-ms",
            str(args.min_block_ms),
            "--round",
            str(round_i),
            "--position",
            position,
            "--tsv-out",
            str(out_tsv),
            "--jsonl-out",
            str(out_jsonl),
        ]
        run_one(cmd, args.cpus)

    total = 0
    for cell in cells:
        for round_i in range(1, rounds + 1):
            for position in POSITIONS:
                if position == "A":
                    binary = binaries["before"]
                    sha = args.before_sha
                    tag = "before"
                    link = "main"
                else:
                    binary = binaries["after"]
                    sha = args.after_sha
                    tag = "after"
                    link = "head"
                invoke("ab", cell, binary, sha, tag, link, round_i, position)
                total += 1
                print(
                    f"part=ab cell={cell['name']} threads={args.threads} "
                    f"round={round_i} pos={position} tag={tag}",
                    flush=True,
                )
        if cell["pre646"]:
            for round_i in range(1, rounds + 1):
                for position in POSITIONS:
                    if position == "A":
                        binary = binaries["pre646"]
                        sha = args.pre646_sha
                        tag = "baseline"
                        link = "pre646"
                    else:
                        binary = binaries["after"]
                        sha = args.after_sha
                        tag = "after"
                        link = "head"
                    invoke("pre646", cell, binary, sha, tag, link, round_i, position)
                    total += 1
                    print(
                        f"part=pre646 cell={cell['name']} threads={args.threads} "
                        f"round={round_i} pos={position} tag={tag}",
                        flush=True,
                    )

    print(
        f"DRIVER_OK mode={args.mode} threads={args.threads} cells={len(cells)} rows={total}",
        flush=True,
    )


if __name__ == "__main__":
    main()
