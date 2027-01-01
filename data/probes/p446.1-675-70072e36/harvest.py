#!/usr/bin/env python3
"""Summarize a p446.1 row TSV (median, ratio and p5/p95 bounds per cell)."""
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


def route_note(cell: str) -> str:
    if "/gate-" in cell and ("gate-1x64x8/" in cell or "gate-1x256x8/" in cell):
        return "control: new path not run (scalar route)"
    if "/gate-" in cell:
        return "gate: packed kernel both"
    if "packed-sparse" in cell:
        return "target: packed-sparse"
    if cell.startswith("arity-"):
        return "guard: arity row"
    return "guard: cubic/distance"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", default="ab")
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
        "part", "threads", "cell", "route", "baseline_tag", "baseline_median_ns",
        "after_median_ns", "ratio", "delta_pct", "over_1.01", "over_1.03",
        "n_before", "n_after", "p5_before_ns", "p95_before_ns",
        "p5_after_ns", "p95_after_ns", "ratio_p5", "ratio_p95",
        "hash_within_before", "hash_within_after", "hash_match",
        "mhz_median_before", "mhz_p5_before", "mhz_p95_before",
        "mhz_median_after", "mhz_p5_after", "mhz_p95_after",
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
        bhashes = sorted({r["bits"] for r in b})
        ahashes = sorted({r["bits"] for r in a})
        hash_match = "yes" if bhashes and bhashes == ahashes else "no"

        def mhz(rows_, col):
            vals = [float(r[col]) for r in rows_ if r.get(col) not in (None, "", "nan")]
            return statistics.median(vals) if vals else float("nan")

        out.append("\t".join(str(x) for x in [
            args.part, args.threads, cell, route_note(cell), "before",
            f"{bm:.3f}", f"{am:.3f}", f"{ratio:.4f}",
            f"{(ratio - 1.0) * 100.0:+.2f}",
            "yes" if ratio > 1.01 else "no",
            "yes" if ratio > 1.03 else "no",
            len(b), len(a),
            f"{bp5:.3f}", f"{bp95:.3f}", f"{ap5:.3f}", f"{ap95:.3f}",
            f"{ap5 / bp95:.4f}", f"{ap95 / bp5:.4f}",
            "yes" if len(bhashes) == 1 else "no",
            "yes" if len(ahashes) == 1 else "no",
            hash_match,
            f"{mhz(b, 'mhz_median'):.3f}", f"{mhz(b, 'mhz_p5'):.3f}", f"{mhz(b, 'mhz_p95'):.3f}",
            f"{mhz(a, 'mhz_median'):.3f}", f"{mhz(a, 'mhz_p5'):.3f}", f"{mhz(a, 'mhz_p95'):.3f}",
        ]))
        bitwise.append(
            f"{cell}\t{','.join(bhashes)}\t{','.join(ahashes)}\t{hash_match}\t"
            f"{len(bhashes)}\t{len(ahashes)}"
        )
    Path(args.out).write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print("\n".join(bitwise))


if __name__ == "__main__":
    main()
