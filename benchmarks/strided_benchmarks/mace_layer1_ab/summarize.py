#!/usr/bin/env python3
"""Render the last record of every cell in a results directory.

The records are the JSON lines written by `mace-ab --raw-dir`; a rerun appends
to the same `<cell>-<dtype>-<threads>T-<atoms>.jsonl`, so the last line is the
current one. `ratio` is strided / llmlip (lower is better for strided); for a
`cg-vjp` record the strided number is the fused one-pass plan, and
`strided_split_total_ns` is printed for the three split calls.
"""

import argparse
import glob
import json
import os
import sys


def last_record(path):
    with open(path, encoding="utf-8") as handle:
        lines = [line for line in handle if line.strip()]
    if not lines:
        raise ValueError(f"{path}: no records")
    return json.loads(lines[-1])


def check_relative(record):
    check = record["check"]
    if "rel_to_scale" in check:
        return check["rel_to_scale"]
    return max(
        check.get("bar_x_rel_to_scale", 0.0),
        check.get("bar_w_rel_to_scale", 0.0),
        check.get("bar_y_rel_to_scale", 0.0),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        nargs="?",
        default="results",
        help="directory holding cg-*.jsonl (default: results)",
    )
    parser.add_argument("--csv", action="store_true", help="print CSV instead of Markdown")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.directory, "cg-*.jsonl")))
    if not paths:
        parser.error(f"no cg-*.jsonl under {args.directory}")

    rows = []
    for path in paths:
        record = last_record(path)
        timings = record["timings"]
        llmlip = timings["llmlip"]["median_ns"]
        if "strided_total_ns" in timings:
            strided = timings["strided_total_ns"]
            split = timings["strided_split_total_ns"]
            basis = "fused"
        else:
            strided = timings["strided"]["median_ns"]
            split = None
            basis = "fwd"
        strided_alloc = (
            timings["strided"]["alloc_bytes_per_call"]
            if "strided" in timings
            else timings["strided_vjp_fused"]["alloc_bytes_per_call"]
        )
        rows.append(
            {
                "cell": record["cell"],
                "dtype": record["dtype"],
                "threads": record["threads"],
                "atoms": record["atoms"],
                "basis": basis,
                "strided_ms": strided / 1e6,
                "llmlip_ms": llmlip / 1e6,
                "ratio": strided / llmlip,
                "split_ms": None if split is None else split / 1e6,
                "check": check_relative(record),
                "alloc_per_call": strided_alloc,
            }
        )

    rows.sort(key=lambda row: (row["atoms"], row["dtype"], row["threads"], row["cell"]))
    if args.csv:
        print(
            "cell,dtype,threads,atoms,basis,strided_ms,llmlip_ms,ratio,"
            "split_ms,check_rel_to_scale,strided_alloc_bytes_per_call"
        )
        for row in rows:
            split = "" if row["split_ms"] is None else f"{row['split_ms']:.3f}"
            print(
                f"{row['cell']},{row['dtype']},{row['threads']},{row['atoms']},"
                f"{row['basis']},{row['strided_ms']:.3f},{row['llmlip_ms']:.3f},"
                f"{row['ratio']:.4f},{split},{row['check']:.3e},"
                f"{row['alloc_per_call']:.3f}"
            )
        return

    print(
        "| cell | dtype | threads | atoms | strided ms | llmlip ms | ratio | "
        "split ms | check rel/scale | strided alloc B/call |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in rows:
        split = "—" if row["split_ms"] is None else f"{row['split_ms']:.3f}"
        print(
            f"| {row['cell']} | {row['dtype']} | {row['threads']}T | {row['atoms']} | "
            f"{row['strided_ms']:.3f} | {row['llmlip_ms']:.3f} | {row['ratio']:.4f} | "
            f"{split} | {row['check']:.3e} | {row['alloc_per_call']:.3f} |"
        )

    expected = {
        (cell, dtype, threads, atoms)
        for cell in ("cg-fwd", "cg-vjp")
        for dtype in ("f32", "f64")
        for threads in (1, 4)
        for atoms in (128, 1024)
    }
    seen = {(row["cell"], row["dtype"], row["threads"], row["atoms"]) for row in rows}
    missing = expected - seen
    if missing:
        print(f"\nmissing {len(missing)} of 16 cells: {sorted(missing)}", file=sys.stderr)


if __name__ == "__main__":
    main()
