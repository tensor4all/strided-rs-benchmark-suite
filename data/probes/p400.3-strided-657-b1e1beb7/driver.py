#!/usr/bin/env python3
"""p414.1 driver: part (a) new vs reference at AFTER, part (b) new BEFORE vs
AFTER (57da104e vs 0dd9d657), part (c) existing BEFORE vs AFTER.

Part (a): new (0dd9d657) vs its reference reduction, AFTER binary only, ABBA
(A=new, B=ref, B=ref, A=new).
Part (b): the new reduction at BEFORE (57da104e) vs AFTER (0dd9d657), ABBA
(A=before, B=after, B=after, A=before).
Part (c): existing reduction at BEFORE vs AFTER, ABBA over the binaries.

Every invocation is pinned with taskset and writes one TSV and one JSONL row.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

POSITIONS = ("A", "B", "B", "A")


def list_lines(binary: Path, flag: str):
    out = subprocess.run(
        [str(binary), flag], capture_output=True, text=True, check=True
    ).stdout
    return [line for line in out.splitlines() if line.strip()]


def read_selection(path: Path | None):
    if path is None:
        return []
    if not path.exists():
        raise RuntimeError(f"selection file does not exist: {path}")
    names = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        names.append(line)
    return names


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
    ap.add_argument("--after-bin", required=True)
    ap.add_argument("--after-link", default="linkA")
    ap.add_argument("--cells-a", default=None)
    ap.add_argument("--cells-b", default=None)
    ap.add_argument("--cells-c", default=None)
    ap.add_argument("--paths-out", default=None)
    ap.add_argument("--rounds-a", type=int, default=3)
    ap.add_argument("--rounds-b", type=int, default=3)
    ap.add_argument("--rounds-c", type=int, default=5)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--min-block-ms", type=float, default=50.0)
    args = ap.parse_args()

    work_root = Path.cwd()
    bin_root = work_root / "slot" / "bin"
    bin_before = bin_root / "norm_probe-before"
    bin_after = Path(args.after_bin)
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

    all_pairs = []
    for line in pair_lines:
        pair, new_name, ref_name, family, dtype, dims, axes = line.split("\t")
        all_pairs.append({
            "pair": pair, "new_name": new_name, "ref_name": ref_name,
            "family": family, "dtype": dtype, "dims": dims, "axes": axes,
        })
    all_existing = []
    for line in existing_before:
        name, family, dtype, dims, axes = line.split("\t")
        all_existing.append({
            "name": name, "family": family, "dtype": dtype, "dims": dims, "axes": axes,
        })

    selected_a_names = read_selection(Path(args.cells_a) if args.cells_a else None)
    selected_b_names = read_selection(Path(args.cells_b) if args.cells_b else None)
    selected_c_names = read_selection(Path(args.cells_c) if args.cells_c else None)

    pairs_by_name = {p["pair"]: p for p in all_pairs}
    existing_by_name = {c["name"]: c for c in all_existing}
    missing_a = [n for n in selected_a_names if n not in pairs_by_name]
    missing_b = [n for n in selected_b_names if n not in pairs_by_name]
    missing_c = [n for n in selected_c_names if n not in existing_by_name]
    if missing_a:
        raise RuntimeError(f"unknown part-a cells: {missing_a}")
    if missing_b:
        raise RuntimeError(f"unknown part-b cells: {missing_b}")
    if missing_c:
        raise RuntimeError(f"unknown part-c cells: {missing_c}")
    pairs_a = [pairs_by_name[n] for n in selected_a_names]
    pairs_b = [pairs_by_name[n] for n in selected_b_names]
    existing_c = [existing_by_name[n] for n in selected_c_names]

    # Record the internal reduction path per selected new-function pair.
    path_map = {}
    for line in list_lines(bin_after, "--list-paths"):
        pair, path = line.split("\t")
        path_map[pair] = path
    selected_path_pairs = []
    for p in pairs_a + pairs_b:
        if p["pair"] not in selected_path_pairs:
            selected_path_pairs.append(p["pair"])
    missing_paths = [name for name in selected_path_pairs if name not in path_map]
    if missing_paths:
        raise RuntimeError(f"missing path flags for pairs: {missing_paths}")
    if args.paths_out:
        paths_out = Path(args.paths_out)
        paths_out.parent.mkdir(parents=True, exist_ok=True)
        lines = ["pair\tpath"]
        lines += [f"{name}\t{path_map[name]}" for name in selected_path_pairs]
        paths_out.write_text("\n".join(lines) + "\n")
        print(f"paths_recorded file={paths_out} pairs={len(selected_path_pairs)}", flush=True)
        for name in selected_path_pairs:
            print(f"path pair={name} path={path_map[name]}", flush=True)

    def invoke(part, pair, cell, tag, binary, sha, link, round_i, position, rounds_tag):
        cmd = [
            str(binary),
            "--part", part,
            "--pair", pair,
            "--cell", cell,
            "--tag", tag,
            "--link", link,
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
            f"part={part} pair={pair} threads={args.threads} link={link} round={round_i} "
            f"pos={position} tag={tag} cell={cell} {rounds_tag}",
            flush=True,
        )

    total = 0

    def run_part_a_one(p, round_i):
        nonlocal total
        for position in POSITIONS:
            if position == "A":
                cell, tag = p["new_name"], "new"
            else:
                cell, tag = p["ref_name"], "ref"
            invoke("a", p["pair"], cell, tag, bin_after, args.after_sha,
                   args.after_link, round_i, position, "part_a")
            total += 1

    def run_part_b_one(p, round_i):
        nonlocal total
        for position in POSITIONS:
            if position == "A":
                binary, sha, tag, link = bin_before, args.before_sha, "before", args.after_link
            else:
                binary, sha, tag, link = bin_after, args.after_sha, "after", args.after_link
            invoke("b", p["pair"], p["new_name"], tag, binary, sha, link,
                   round_i, position, "part_b")
            total += 1

    def run_part_c_one(c, round_i):
        nonlocal total
        for position in POSITIONS:
            if position == "A":
                binary, sha, tag, link = bin_before, args.before_sha, "before", args.after_link
            else:
                binary, sha, tag, link = bin_after, args.after_sha, "after", args.after_link
            invoke("c", c["name"], c["name"], tag, binary, sha, link,
                   round_i, position, "part_c")
            total += 1

    if args.mode == "dryrun":
        if pairs_a:
            run_part_a_one(pairs_a[0], 1)
        if pairs_b:
            run_part_b_one(pairs_b[0], 1)
        if existing_c:
            run_part_c_one(existing_c[0], 1)
    else:
        for p in pairs_a:
            for round_i in range(1, args.rounds_a + 1):
                run_part_a_one(p, round_i)
        for p in pairs_b:
            for round_i in range(1, args.rounds_b + 1):
                run_part_b_one(p, round_i)
        for c in existing_c:
            for round_i in range(1, args.rounds_c + 1):
                run_part_c_one(c, round_i)

    print(
        f"DRIVER_OK mode={args.mode} threads={args.threads} link={args.after_link} "
        f"rows={total} pairs_a={len(pairs_a)} pairs_b={len(pairs_b)} existing_c={len(existing_c)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
