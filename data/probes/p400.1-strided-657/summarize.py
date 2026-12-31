#!/usr/bin/env python3
"""Summarise p400.1 rows: per-cell before/after medians and the 3% flag."""
from __future__ import annotations

import argparse
import collections
import csv
import statistics
from pathlib import Path

TSV_HEADER = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("rows", nargs="+")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    header = None
    for path in args.rows:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            if header is None:
                header = reader.fieldnames
            elif reader.fieldnames != header:
                raise RuntimeError(f"header mismatch in {path}")
            for row in reader:
                all_rows.append(row)
    if header is None:
        raise RuntimeError("no rows")

    rows_path = out_dir / "rows.tsv"
    with rows_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)

    groups = collections.defaultdict(lambda: {"before": [], "after": []})
    meta = {}
    for row in all_rows:
        key = (int(row["threads"]), row["cell"])
        groups[key][row["tag"]].append(row)
        meta[key] = row

    summary_header = [
        "threads", "cell", "family", "dtype", "dims", "axes", "elements",
        "before_median_ns", "after_median_ns", "ratio_after_before", "delta_pct",
        "slower_than_3pct", "before_mhz_median", "after_mhz_median",
        "output_hash_match", "max_rel_err",
    ]
    summary_rows = []
    for (threads, cell) in sorted(groups):
        g = groups[(threads, cell)]
        b = g["before"]
        a = g["after"]
        if not b or not a:
            continue
        b_med = statistics.median(float(r["median_ns"]) for r in b)
        a_med = statistics.median(float(r["median_ns"]) for r in a)
        ratio = a_med / b_med
        b_mhz = statistics.median(float(r["mhz_median"]) for r in b)
        a_mhz = statistics.median(float(r["mhz_median"]) for r in a)
        b_hashes = {r["output_hash"] for r in b}
        a_hashes = {r["output_hash"] for r in a}
        max_rel = max(float(r["max_rel_err"]) for r in b + a)
        m = meta[(threads, cell)]
        summary_rows.append({
            "threads": threads,
            "cell": cell,
            "family": m["family"],
            "dtype": m["dtype"],
            "dims": m["dims"],
            "axes": m["axes"],
            "elements": m["elements"],
            "before_median_ns": f"{b_med:.6f}",
            "after_median_ns": f"{a_med:.6f}",
            "ratio_after_before": f"{ratio:.4f}",
            "delta_pct": f"{(ratio - 1.0) * 100.0:.2f}",
            "slower_than_3pct": "yes" if ratio > 1.03 else "no",
            "before_mhz_median": f"{b_mhz:.3f}",
            "after_mhz_median": f"{a_mhz:.3f}",
            "output_hash_match": "yes" if b_hashes == a_hashes else "no",
            "max_rel_err": f"{max_rel:.3e}",
        })

    summary_path = out_dir / "summary.tsv"
    with summary_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_header, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    flagged = [r for r in summary_rows if r["slower_than_3pct"] == "yes"]
    print(f"rows={len(all_rows)} summary={len(summary_rows)} flagged={len(flagged)}")
    for r in sorted(flagged, key=lambda x: float(x["ratio_after_before"]), reverse=True):
        print(
            f"FLAG t={r['threads']} {r['cell']} ratio={r['ratio_after_before']} "
            f"delta={r['delta_pct']}%"
        )


if __name__ == "__main__":
    main()
