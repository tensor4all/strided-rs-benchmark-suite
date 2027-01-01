#!/usr/bin/env python3
"""Summarise p400.3 rows: part (a) new vs reference, part (b) new before/after,
part (c) existing before/after."""
from __future__ import annotations

import argparse
import collections
import csv
import statistics
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--paths", action="append", default=[])
    ap.add_argument("rows", nargs="+")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    path_map = {}
    for path in args.paths:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for row in reader:
                path_map[row["pair"]] = row["path"]

    all_rows = []
    header = None
    for path in args.rows:
        with open(path, newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            if header is None:
                header = reader.fieldnames
            elif reader.fieldnames != header:
                raise RuntimeError(f"header mismatch in {path}: {reader.fieldnames} != {header}")
            for row in reader:
                all_rows.append(row)
    if header is None:
        raise RuntimeError("no rows")

    rows_path = out_dir / "rows.tsv"
    with rows_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=header, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)

    groups = collections.defaultdict(lambda: {"baseline": [], "candidate": []})
    meta = {}
    for row in all_rows:
        part = row["part"]
        key = (part, int(row["threads"]), row.get("link", "main"), row["pair"])
        if part == "a":
            side = "candidate" if row["tag"] == "new" else "baseline"
        else:
            side = "candidate" if row["tag"] == "after" else "baseline"
        groups[key][side].append(row)
        if side == "candidate":
            meta[key] = row

    summary_header = [
        "part", "threads", "link", "subject", "family", "dtype", "dims", "axes", "elements",
        "path", "baseline_kind", "candidate_kind", "baseline_median_ns", "candidate_median_ns",
        "ratio_candidate_baseline", "delta_pct", "slower_than_3pct",
        "baseline_mhz_median", "candidate_mhz_median", "output_hash_match",
        "max_rel_err", "note",
    ]
    summary_rows = []
    for key in sorted(groups):
        part, threads, link, subject = key
        g = groups[key]
        b = g["baseline"]
        a = g["candidate"]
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
        m = meta[key]
        b_row = b[0]
        if part == "a":
            baseline_kind = b_row["family"]
            candidate_kind = m["family"]
            note = "new vs reference (AFTER only)"
            expected = (
                m["family"] in ("abs_sum", "abs_sum_into", "squared_norm_into")
                and m["dtype"] in ("f32", "c32")
            )
            if expected:
                note += "; f32/c32 f64-accumulation exemption"
            slower_flag = "yes" if ratio > 1.03 else "no"
            if expected and ratio > 1.03:
                slower_flag = "expected"
        elif part == "b":
            baseline_kind = "before_commit"
            candidate_kind = "after_commit"
            note = "new reduction (BEFORE 57da104e vs AFTER b1e1beb7)"
            slower_flag = "yes" if ratio > 1.03 else "no"
        else:
            baseline_kind = "before_commit"
            candidate_kind = "after_commit"
            note = "existing reduction (BEFORE 57da104e vs AFTER b1e1beb7)"
            slower_flag = "yes" if ratio > 1.03 else "no"
        summary_rows.append({
            "part": part,
            "threads": threads,
            "link": link,
            "subject": subject,
            "family": m["family"],
            "dtype": m["dtype"],
            "dims": m["dims"],
            "axes": m["axes"],
            "elements": m["elements"],
            "path": path_map.get(subject, "-"),
            "baseline_kind": baseline_kind,
            "candidate_kind": candidate_kind,
            "baseline_median_ns": f"{b_med:.6f}",
            "candidate_median_ns": f"{a_med:.6f}",
            "ratio_candidate_baseline": f"{ratio:.4f}",
            "delta_pct": f"{(ratio - 1.0) * 100.0:.2f}",
            "slower_than_3pct": slower_flag,
            "baseline_mhz_median": f"{b_mhz:.3f}",
            "candidate_mhz_median": f"{a_mhz:.3f}",
            "output_hash_match": "yes" if b_hashes == a_hashes else "no",
            "max_rel_err": f"{max_rel:.3e}",
            "note": note,
        })

    summary_path = out_dir / "summary.tsv"
    with summary_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=summary_header, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary_rows)

    for part in ("a", "b", "c"):
        part_rows = [r for r in summary_rows if r["part"] == part]
        flagged = [r for r in part_rows if r["slower_than_3pct"] == "yes"]
        expected = [r for r in part_rows if r["slower_than_3pct"] == "expected"]
        print(f"part={part} rows={len(all_rows)} summary={len(part_rows)} flagged={len(flagged)} expected={len(expected)}")
        for r in sorted(flagged, key=lambda x: float(x["ratio_candidate_baseline"]), reverse=True):
            print(
                f"FLAG part={r['part']} t={r['threads']} link={r['link']} {r['subject']} "
                f"ratio={r['ratio_candidate_baseline']} delta={r['delta_pct']}% path={r['path']}"
            )


if __name__ == "__main__":
    main()
