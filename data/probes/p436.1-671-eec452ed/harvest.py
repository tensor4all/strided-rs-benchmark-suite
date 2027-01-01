#!/usr/bin/env python3
"""Summarize a p436.1 row TSV (median, ratio and p5/p95 ratio bounds per cell)."""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path


def pct(values, p):
    s = sorted(values)
    n = len(s)
    k = (n - 1) * p / 100.0
    lo = math.floor(k)
    hi = math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bitwise-out", default="")
    ap.add_argument("--part", default="ab-repeat")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    with open(args.tsv, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows:
        raise SystemExit("empty input")
    cells = []
    for r in rows:
        if r["cell"] not in cells:
            cells.append(r["cell"])
    header = [
        "part", "threads", "cell", "baseline_tag", "baseline_median_ns",
        "after_median_ns", "ratio", "delta_pct", "flagged_over_1.03",
        "n_before", "n_after", "p5_before_ns", "p95_before_ns",
        "p5_after_ns", "p95_after_ns", "ratio_p5", "ratio_p95",
        "hash_within_before", "hash_within_after", "hash_match",
    ]
    out = ["\t".join(header)]
    bitwise = [
        "cell\tbefore_hash\tafter_hash\thash_match\t"
        "before_hashes_unique\tafter_hashes_unique"
    ]
    for cell in cells:
        b = [r for r in rows if r["cell"] == cell and r["tag"] == "before"]
        a = [r for r in rows if r["cell"] == cell and r["tag"] == "after"]
        bn = [float(r["median_ns"]) for r in b]
        an = [float(r["median_ns"]) for r in a]
        bm = statistics.median(bn)
        am = statistics.median(an)
        ratio = am / bm
        bp5, bp95 = pct(bn, 5), pct(bn, 95)
        ap5, ap95 = pct(an, 5), pct(an, 95)
        bhashes = sorted({r["output_hash"] for r in b})
        ahashes = sorted({r["output_hash"] for r in a})
        hash_match = "yes" if bhashes and bhashes == ahashes else "no"
        out.append("\t".join(str(x) for x in [
            args.part, args.threads, cell, "before",
            f"{bm:.3f}", f"{am:.3f}", f"{ratio:.4f}",
            f"{(ratio - 1.0) * 100.0:+.2f}",
            "yes" if ratio > 1.03 else "no",
            len(b), len(a),
            f"{bp5:.3f}", f"{bp95:.3f}", f"{ap5:.3f}", f"{ap95:.3f}",
            f"{ap5 / bp95:.4f}", f"{ap95 / bp5:.4f}",
            "yes" if len(bhashes) == 1 else "no",
            "yes" if len(ahashes) == 1 else "no",
            hash_match,
        ]))
        bitwise.append(
            f"{cell}\t{','.join(bhashes)}\t{','.join(ahashes)}\t{hash_match}\t"
            f"{len(bhashes)}\t{len(ahashes)}"
        )
    Path(args.out).write_text("\n".join(out) + "\n")
    if args.bitwise_out:
        Path(args.bitwise_out).write_text("\n".join(bitwise) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
