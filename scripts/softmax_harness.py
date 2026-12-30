#!/usr/bin/env python3
"""Campaign-toolkit harness adapter for the suite's softmax binary.

The suite's `softmax` binary selects its cases with environment variables
(THREADS, AXIS_LENS, COLUMNS, RUNS, MAX_ELEMENTS) and prints a Markdown table.
This adapter gives it the toolkit's `info` / `verify` / `run` CLI and writes the
CSV the recorder reads.
"""
import argparse
import csv
import math
import os
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
SOFTMAX = HERE / "softmax"
COLUMNS = ("regime", "family", "dtype", "m", "n", "batch", "row", "threads",
           "total_ms", "per_item_us", "status", "note")


def parse_list(value):
    return [part.strip() for part in str(value or "").split(",") if part.strip()]


def parse_shape(shape):
    parts = str(shape).split("x")
    if len(parts) == 1:
        return int(parts[0]), int(parts[0])
    if len(parts) == 2:
        return int(parts[0]), int(parts[1])
    raise SystemExit(f"softmax_bench: invalid shape {shape!r} (expected N or MxN)")


def run_softmax(threads, axis_len, columns, runs, prime_ms=0):
    env = dict(os.environ)
    env.update(
        THREADS=str(threads),
        AXIS_LENS=str(axis_len),
        COLUMNS=str(columns),
        RUNS=str(runs),
        PRIME_MS=str(max(0, int(prime_ms))),
        MAX_ELEMENTS=str(axis_len * columns),
    )
    result = subprocess.run([str(SOFTMAX)], env=env, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"softmax_bench: softmax failed (status {result.returncode}): "
                 f"{result.stderr.strip()}")
    rows = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        if len(cells) != 12 or cells[0] not in ("f32", "f64"):
            continue
        (dtype, axis, cols, elements, thr, best, median, iqr, max_err,
         tolerance, gbs, allocations) = cells
        rows.append({
            "dtype": dtype,
            "axis_len": int(axis),
            "columns": int(cols),
            "elements": int(elements),
            "threads": int(thr),
            "best_ms": float(best),
            "median_ms": float(median),
            "iqr_ms": float(iqr),
            "max_abs_err": float(max_err),
            "tolerance": float(tolerance),
            "gb_per_s": float(gbs),
            "allocations": int(allocations),
        })
    if not rows:
        sys.exit("softmax_bench: softmax produced no measurement rows")
    return rows


def selected_rows(rows, dtype, axis_len, columns, threads):
    for row in rows:
        if (row["dtype"] == dtype and row["axis_len"] == axis_len
                and row["columns"] == columns and row["threads"] == threads):
            return row
    return None


def write_verify_census(path, args, shapes, dtypes, families, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "regime", "family", "dtype", "order", "m", "n", "k", "batch",
            "row", "threads", "status", "note"])
        writer.writeheader()
        batch = int(parse_list(args.batch)[0]) if parse_list(args.batch) else 1
        for shape in shapes:
            m, n = parse_shape(shape)
            for dtype in dtypes:
                for family in families:
                    for engine in rows:
                        writer.writerow({
                            "regime": args.regime, "family": family, "dtype": dtype,
                            "order": "", "m": m, "n": n, "k": "", "batch": batch,
                            "row": engine, "threads": args.threads,
                            "status": "ok", "note": "",
                        })


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("info", "verify", "run"):
        sys.exit("usage: softmax_bench info | verify ... | run ...")
    command = sys.argv[1]
    parser = argparse.ArgumentParser(prog=f"softmax_bench {command}")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--n", default="")
    parser.add_argument("--batch", default="1")
    parser.add_argument("--dtype", default="f32,f64")
    parser.add_argument("--family", default="softmax_axis0")
    parser.add_argument("--rows", default="strided-nn")
    parser.add_argument("--regime", default="softmax")
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--prime-ms", type=int, default=0)
    parser.add_argument("--statistic", default=None)
    parser.add_argument("--rotate-rows", type=int, default=0)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--reference-csv", default=None)
    args = parser.parse_args(sys.argv[2:])

    if command == "info":
        print("name=softmax_bench")
        print("library=strided-rs")
        return 0

    shapes = parse_list(args.n)
    if not shapes:
        sys.exit("softmax_bench: --n is required")
    dtypes = parse_list(args.dtype) or ["f32", "f64"]
    families = parse_list(args.family) or ["softmax_axis0"]
    engines = parse_list(args.rows) or ["strided-nn"]

    if command == "verify":
        for shape in shapes:
            axis_len, columns = parse_shape(shape)
            rows = run_softmax(args.threads, axis_len, columns, runs=1,
                               prime_ms=args.prime_ms)
            for dtype in dtypes:
                row = selected_rows(rows, dtype, axis_len, columns, args.threads)
                if row is None:
                    sys.exit(f"softmax_bench: verify produced no {dtype} row for {shape} "
                             f"at {args.threads}T")
                if not (math.isfinite(row["best_ms"]) and row["best_ms"] > 0):
                    sys.exit(f"softmax_bench: verify got non-positive time {row['best_ms']} "
                             f"for {shape} {dtype} at {args.threads}T")
                if row["allocations"] != 0:
                    sys.exit(f"softmax_bench: verify got {row['allocations']} steady-state "
                             f"allocation(s) for {shape} {dtype} at {args.threads}T")
                if not (math.isfinite(row["max_abs_err"])
                        and row["max_abs_err"] <= row["tolerance"]):
                    sys.exit(f"softmax_bench: verify reference check failed for {shape} "
                             f"{dtype} at {args.threads}T: max_abs_err "
                             f"{row['max_abs_err']} > tolerance {row['tolerance']}")
        if args.csv:
            write_verify_census(args.csv, args, shapes, dtypes, families, engines)
        print("all comparisons within tolerance (f64 reference: "
              "f32 <= 1e-5, f64 <= 1e-11)")
        return 0

    if not args.csv:
        sys.exit("softmax_bench: run needs --csv")
    batch = int(parse_list(args.batch)[0]) if parse_list(args.batch) else 1
    family = families[0]
    engine = engines[0]
    statistic = args.statistic or "best"
    if statistic not in ("best", "median"):
        sys.exit(f"softmax_bench: unknown statistic {statistic!r} (expected best or median)")
    with open(args.csv, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        for shape in shapes:
            axis_len, columns = parse_shape(shape)
            rows = run_softmax(args.threads, axis_len, columns,
                               runs=max(1, args.reps), prime_ms=args.prime_ms)
            for dtype in dtypes:
                row = selected_rows(rows, dtype, axis_len, columns, args.threads)
                if row is None:
                    sys.exit(f"softmax_bench: run produced no {dtype} row for {shape} "
                             f"at {args.threads}T")
                total_ms = row["best_ms"] if statistic == "best" else row["median_ms"]
                if not (math.isfinite(total_ms) and total_ms > 0):
                    sys.exit(f"softmax_bench: run got non-positive time {total_ms} "
                             f"for {shape} {dtype} at {args.threads}T")
                writer.writerow({
                    "regime": args.regime,
                    "family": family,
                    "dtype": dtype,
                    "m": axis_len,
                    "n": columns,
                    "batch": batch,
                    "row": engine,
                    "threads": args.threads,
                    "total_ms": f"{total_ms:.9f}",
                    "per_item_us": f"{total_ms * 1000.0 / batch:.9f}",
                    "status": "ok",
                    "note": "",
                })
    return 0


if __name__ == "__main__":
    sys.exit(main())
