#!/usr/bin/env python3
"""p400.2 driver: selected part (a) new-vs-reference and part (b) existing rows.

Part (a): selected pairs run at AFTER only in ABBA order (A=new, B=ref, B=ref,
A=new).  Part (b): selected existing reductions run on the BEFORE and AFTER
binaries in ABBA order (A=before, B=after, B=after, A=before).

The driver also records the internal reduction path (`--list-paths`) for the
selected part (a) pairs before timing.  The library exposes no call counter;
the flag is computed from the same layout condition as norm_reduce.rs.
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
    ap.add_argument("--paths-out", default=None)
    ap.add_argument("--rounds-a", type=int, default=3)
    ap.add_argument("--rounds-b", type=int, default=5)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--min-block-ms", type=float, default=50.0)
    ap.add_argument("--dryrun-pair", default=None)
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

    pairs_by_name = {p["pair"]: p for p in all_pairs}
    existing_by_name = {c["name"]: c for c in all_existing}
    missing_a = [n for n in selected_a_names if n not in pairs_by_name]
    missing_b = [n for n in selected_b_names if n not in existing_by_name]
    if missing_a:
        raise RuntimeError(f"unknown part-a cells: {missing_a}")
    if missing_b:
        raise RuntimeError(f"unknown part-b cells: {missing_b}")
    pairs = [pairs_by_name[n] for n in selected_a_names]
    existing = [existing_by_name[n] for n in selected_b_names]

    # Record the internal reduction path per selected part-a pair before timing.
    path_map = {}
    for line in list_lines(bin_after, "--list-paths"):
        pair, path = line.split("\t")
        path_map[pair] = path
    missing_paths = [p["pair"] for p in pairs if p["pair"] not in path_map]
    if missing_paths:
        raise RuntimeError(f"missing path flags for pairs: {missing_paths}")
    if args.paths_out:
        paths_out = Path(args.paths_out)
        paths_out.parent.mkdir(parents=True, exist_ok=True)
        lines = ["pair\tpath"]
        lines += [f"{p['pair']}\t{path_map[p['pair']]}" for p in pairs]
        paths_out.write_text("\n".join(lines) + "\n")
        print(f"paths_recorded file={paths_out} pairs={len(pairs)}", flush=True)
        for p in pairs:
            print(f"path pair={p['pair']} path={path_map[p['pair']]}", flush=True)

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
    if args.mode == "dryrun":
        if args.dryrun_pair:
            if args.dryrun_pair not in pairs_by_name:
                raise RuntimeError(f"unknown dryrun pair {args.dryrun_pair}")
            p = pairs_by_name[args.dryrun_pair]
        elif pairs:
            p = pairs[0]
        else:
            raise RuntimeError("dryrun needs a selected part-a pair")
        invoke("a", p["pair"], p["new_name"], "new", bin_after, args.after_sha,
               args.after_link, 1, "A", "dryrun")
        total = 1
    else:
        # Part (a): new vs reference, AFTER only, ABBA over the pair.
        for p in pairs:
            for round_i in range(1, args.rounds_a + 1):
                for position in POSITIONS:
                    if position == "A":
                        cell, tag = p["new_name"], "new"
                    else:
                        cell, tag = p["ref_name"], "ref"
                    invoke("a", p["pair"], cell, tag, bin_after, args.after_sha,
                           args.after_link, round_i, position, f"rounds_a={args.rounds_a}")
                    total += 1

        # Part (b): existing reductions, BEFORE vs AFTER, ABBA over the binary.
        for c in existing:
            for round_i in range(1, args.rounds_b + 1):
                for position in POSITIONS:
                    if position == "A":
                        binary, sha, tag, link = bin_before, args.before_sha, "before", "before"
                    else:
                        binary, sha, tag, link = bin_after, args.after_sha, "after", args.after_link
                    invoke("b", c["name"], c["name"], tag, binary, sha, link,
                           round_i, position, f"rounds_b={args.rounds_b}")
                    total += 1

    print(
        f"DRIVER_OK mode={args.mode} threads={args.threads} link={args.after_link} "
        f"rows={total} pairs={len(pairs)} existing={len(existing)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
