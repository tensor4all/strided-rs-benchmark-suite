#!/usr/bin/env python3
"""p436.1 driver: ABBA before/after delta for strided-rs#671 (#666) on the
four-input cells at 1 thread (the bench is serial). Every invocation is pinned
with taskset and writes one TSV and one JSONL row. At the end of a cells run it
writes results/bitwise.tsv with the per-arm output hashes and whether AFTER
equals the scalar-loop reference (BEFORE main, whose four-input operations use
the scalar loop).
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

POSITIONS = ("A", "B", "B", "A")

ALL_CELLS = (
    "cubic/f32",
    "distance/direct/f32",
    "arity-4/dense-128/f32",
    "arity-4/dense-128/f64",
    "arity-4/dense-8/f32",
    "arity-4/dense-8/f64",
    "arity-4/unit-lane/f32",
    "arity-4/unit-lane/f64",
    "arity-4/splat-128/f32",
    "arity-4/splat-128/f64",
    "arity-4/packed-128/f32",
    "arity-4/packed-128/f64",
    "arity-4/packed-sparse/f32",
    "arity-4/packed-sparse/f64",
)

CELLS_BY_THREADS = {1: ALL_CELLS}
DRYRUN_CELLS = ALL_CELLS


def list_cells(binary: Path):
    out = subprocess.run(
        [str(binary), "--list-cells"], capture_output=True, text=True, check=True
    ).stdout
    cells = []
    for line in out.splitlines():
        if not line.strip():
            continue
        name, family, dtype, dims, axes, elements = line.split("\t")
        cells.append(
            {
                "name": name,
                "family": family,
                "dtype": dtype,
                "dims": dims,
                "axes": axes,
                "elements": int(elements),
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


def read_revisions(work_root: Path):
    shas = {}
    for line in (work_root / "logs" / "revisions.tsv").read_text().splitlines()[1:]:
        parts = line.split("\t")
        shas[parts[0]] = parts[1]
    if set(shas) != {"before", "after"}:
        raise RuntimeError(f"bad revisions.tsv: {shas}")
    return shas


def write_bitwise(out_tsv: Path, dest: Path):
    rows = []
    lines = out_tsv.read_text().splitlines()
    header = lines[0].split("\t")
    idx = {name: i for i, name in enumerate(header)}
    for line in lines[1:]:
        p = line.split("\t")
        rows.append(p)
    cells = sorted({r[idx["cell"]] for r in rows})
    out = ["cell\tbefore_hash\tafter_hash\thash_match\tbefore_hashes_unique\tafter_hashes_unique"]
    for cell in cells:
        before = sorted({r[idx["output_hash"]] for r in rows if r[idx["cell"]] == cell and r[idx["tag"]] == "before"})
        after = sorted({r[idx["output_hash"]] for r in rows if r[idx["cell"]] == cell and r[idx["tag"]] == "after"})
        bh = ",".join(before)
        ah = ",".join(after)
        match = "yes" if before and before == after else "no"
        out.append(
            f"{cell}\t{bh}\t{ah}\t{match}\t{len(before)}\t{len(after)}"
        )
    dest.write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cells", "dryrun"), required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--cpus", required=True)
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--nproc-all", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--cells", default="", help="colon- or comma-separated cell filter")
    ap.add_argument("--bitwise-out", default="")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--min-block-ms", type=float, default=50.0)
    args = ap.parse_args()

    work_root = Path.cwd()
    bin_root = work_root / "slot" / "bin"
    binaries = {
        "before": bin_root / "four_inputs_probe-before",
        "after": bin_root / "four_inputs_probe-after",
    }
    for p in binaries.values():
        if not p.is_file():
            raise RuntimeError(f"missing binary {p}")
    shas = read_revisions(work_root)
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
        wanted = DRYRUN_CELLS
        rounds = 1
    else:
        if args.threads not in CELLS_BY_THREADS:
            raise RuntimeError(f"unsupported threads {args.threads}")
        if args.cells:
            wanted = tuple(
                c.strip() for c in args.cells.replace(":", ",").split(",") if c.strip()
            )
        else:
            wanted = CELLS_BY_THREADS[args.threads]
        rounds = args.rounds
    missing = [n for n in wanted if n not in by_name]
    if missing:
        raise RuntimeError(f"missing cells: {missing}")
    cells = [by_name[n] for n in wanted]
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
                    tag = "before"
                    link = "main"
                else:
                    binary = binaries["after"]
                    tag = "after"
                    link = "head"
                invoke(
                    "ab",
                    cell,
                    binary,
                    shas[tag],
                    tag,
                    link,
                    round_i,
                    position,
                )
                total += 1
                print(
                    f"part=ab cell={cell['name']} threads={args.threads} "
                    f"round={round_i} pos={position} tag={tag}",
                    flush=True,
                )

    if args.mode == "cells":
        bitwise_out = (
            Path(args.bitwise_out) if args.bitwise_out else out_tsv.parent / "bitwise.tsv"
        )
        write_bitwise(out_tsv, bitwise_out)
    print(
        f"DRIVER_OK mode={args.mode} threads={args.threads} cells={len(cells)} rows={total}",
        flush=True,
    )


if __name__ == "__main__":
    main()
