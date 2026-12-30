#!/usr/bin/env python3
"""Summarize the strided-rs#652 row-kernel A/B probe records.

Reads results/threads<1|4|16>.job<id>.tsv and writes the Markdown comparison
table to stdout. Each row is the median of the six per-run medians of one
revision in the ABBA sequence (three rounds x A/B); ratios are after/before.
"""

import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

BEFORE_SHA = "79ba247842c3c0d406064de8a0067ab41d6cfde8"
AFTER_SHA = "21df2d6b284fb2620a50813c71208d29dab5288d"

CELL_ORDER = [
    "f64_softmax_long_262144",
    "f64_softmax_long_1048576",
    "f64_norm_long_262144",
    "f64_norm_long_1048576",
    "f64_softmax_short_4096x1024",
    "f64_norm_short_4096x1024",
    "f32_softmax_long_262144",
    "f32_softmax_long_1048576",
    "f32_norm_long_262144",
    "f32_norm_long_1048576",
]


def load_rows():
    rows = []
    files = sorted(RESULTS.glob("threads*.job*.tsv"))
    if not files:
        sys.exit(f"no threads*.job*.tsv in {RESULTS}")
    for path in files:
        with open(path, newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                for k in (
                    "threads",
                    "rows",
                    "axis_len",
                    "elements",
                    "round",
                    "calls",
                    "inner_reps",
                ):
                    r[k] = int(r[k])
                for k in (
                    "median_ns",
                    "min_ns",
                    "max_ns",
                    "measured_mhz_median",
                    "measured_mhz_min",
                    "measured_mhz_max",
                ):
                    r[k] = float(r[k])
                r["source"] = path.name
                rows.append(r)
    return rows


def fmt_ns(v):
    if v >= 1e6:
        return f"{v/1e6:.3f} ms"
    if v >= 1e3:
        return f"{v/1e3:.3f} us"
    return f"{v:.3f} ns"


def main():
    rows = load_rows()
    threads_set = sorted({r["threads"] for r in rows})
    host = rows[0]["host"]
    nproc = rows[0]["nproc_all"]
    job_ids = sorted({r["job_id"] for r in rows})

    # Output hashes must agree across every revision, thread count and run.
    hashes = {}
    for r in rows:
        key = r["cell"]
        hashes.setdefault(key, set()).add(r["output_hash"])
    hash_bad = {k: v for k, v in hashes.items() if len(v) != 1}

    print("| Case | dtype | kernel | shape | threads | before ns | after ns | after/before | before MHz [min,max] | after MHz [min,max] | before job | after job |")
    print("| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |")
    for t in threads_set:
        for cell in CELL_ORDER:
            sub = [r for r in rows if r["threads"] == t and r["cell"] == cell]
            before = [r for r in sub if r["strided_rs_sha"] == BEFORE_SHA]
            after = [r for r in sub if r["strided_rs_sha"] == AFTER_SHA]
            if not before or not after:
                continue
            if len(before) != 6 or len(after) != 6:
                print(
                    f"WARNING: threads={t} cell={cell} runs before={len(before)} after={len(after)}",
                    file=sys.stderr,
                )
            b = statistics.median(r["median_ns"] for r in before)
            a = statistics.median(r["median_ns"] for r in after)
            bm = statistics.median(r["measured_mhz_median"] for r in before)
            am = statistics.median(r["measured_mhz_median"] for r in after)
            bmin = min(r["measured_mhz_min"] for r in before)
            bmax = max(r["measured_mhz_max"] for r in before)
            amin = min(r["measured_mhz_min"] for r in after)
            amax = max(r["measured_mhz_max"] for r in after)
            bjobs = ",".join(sorted({r["job_id"] for r in before}))
            ajobs = ",".join(sorted({r["job_id"] for r in after}))
            dtype = before[0]["dtype"]
            kernel = before[0]["kernel"]
            shape = f"1x{before[0]['axis_len']}" if before[0]["rows"] == 1 else f"{before[0]['rows']}x{before[0]['axis_len']}"
            print(
                f"| `{cell}` | {dtype} | {kernel} | {shape} | {t} | {fmt_ns(b)} | {fmt_ns(a)} | {a/b:.4f} | "
                f"{bm:.1f} [{bmin:.1f},{bmax:.1f}] | {am:.1f} [{amin:.1f},{amax:.1f}] | {bjobs} | {ajobs} |"
            )

    print()
    print(f"Host: {host}, nproc --all: {nproc}, job ids: {', '.join(job_ids)}")
    print(f"BEFORE: `{BEFORE_SHA}`")
    print(f"AFTER: `{AFTER_SHA}`")
    if hash_bad:
        print("OUTPUT HASH MISMATCH:", hash_bad, file=sys.stderr)
        sys.exit(1)
    print("Output hash: identical across before/after, threads and all runs for every case.")


if __name__ == "__main__":
    main()
