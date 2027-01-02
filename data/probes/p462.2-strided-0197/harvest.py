#!/usr/bin/env python3
"""Harvest p462.2 (strided-rs 0.19.6 vs 0.19.7) ABBA row TSVs.

Reads the per-thread TSV files, checks that each cell's rows follow the
recorded ABBA layout (position A = before, B = after: A, B, B, A per round),
aggregates the per-arm medians, computes AFTER/BEFORE ratio and flags > 1.03.

Gate: no cell slower than 3 % except the LayerNorm input VJP cells of (A).
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path

ABBA = [("A", "before"), ("B", "after"), ("B", "after"), ("A", "before")]


def pct(values, p):
    s = sorted(values)
    n = len(s)
    k = (n - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def scope(cell: str) -> str:
    if cell.startswith("norm_silu/"):
        return "A"
    if cell.startswith("row_families/A/"):
        return "A"
    if cell.startswith("row_families/C/"):
        return "C"
    if cell.startswith("row_probe/"):
        return "C"
    if cell.startswith("softmax_extra/axis/f32/"):
        return "B"
    if cell.startswith("softmax_extra/row/"):
        parts = cell.split("/")
        dtype = parts[2]
        shape = parts[3]
        inner = int(shape.split("-")[0][1:])
        axis_len = int(shape.split("-")[1][1:])
        if dtype == "f32" and inner in (1, 2) and axis_len in (8192, 16384, 100001):
            return "B"
        return "C"
    raise ValueError(f"unclassified cell: {cell}")


def is_layernorm_input_vjp(cell: str) -> bool:
    if cell.startswith("norm_silu/") and cell.endswith(("/vjp_fused", "/vjp_two_pass")):
        return True
    if cell.startswith("row_families/A/") and cell.endswith("/layer_norm/vjp_input"):
        return True
    return False


def hash_of(note: str) -> str:
    for tok in note.split():
        if tok.startswith("output_hash="):
            return tok.split("=", 1)[1]
    return ""


def harvest_file(path: Path, out_rows: list[str]):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    if not rows:
        raise SystemExit(f"empty input: {path}")
    threads = rows[0]["threads"]
    if any(r["threads"] != threads for r in rows):
        raise SystemExit(f"mixed threads in {path}")
    # Validate the recorded ABBA layout per (cell, round).
    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for r in rows:
        groups.setdefault((r["cell"], r["round"]), []).append((r["position"], r["tag"]))
    for (cell, rnd), seq in groups.items():
        if seq != ABBA:
            raise SystemExit(f"{path}: cell {cell} round {rnd} not ABBA: {seq}")
    cells = sorted({r["cell"] for r in rows})
    for cell in cells:
        cr = [r for r in rows if r["cell"] == cell]
        b = [r for r in cr if r["tag"] == "before"]
        a = [r for r in cr if r["tag"] == "after"]
        bn = [float(r["median_ns"]) for r in b]
        an = [float(r["median_ns"]) for r in a]
        bm = statistics.median(bn)
        am = statistics.median(an)
        ratio = am / bm
        dtype = sorted({r["dtype"] for r in cr})[0]
        sc = scope(cell)
        ln = is_layernorm_input_vjp(cell)
        over = ratio > 1.03
        exempt = ln
        gate_fail = over and not exempt
        bhash = sorted({hash_of(r["note"]) for r in b if hash_of(r["note"])})
        ahash = sorted({hash_of(r["note"]) for r in a if hash_of(r["note"])})
        if bhash or ahash:
            hash_match = "yes" if bhash == ahash else "no"
            hash_text = f"{','.join(bhash)}->{','.join(ahash)}"
        else:
            hash_match = "n/a"
            hash_text = "-"
        out_rows.append("\t".join(str(x) for x in [
            threads, sc, cell, dtype, len(b), len(a),
            f"{bm:.3f}", f"{am:.3f}", f"{ratio:.4f}",
            f"{(ratio - 1.0) * 100.0:+.2f}",
            "yes" if over else "no",
            "yes" if ln else "no",
            "yes" if exempt else "no",
            "yes" if gate_fail else "no",
            "yes",
            hash_match, hash_text,
        ]))
    return threads, len(rows), len(cells)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--summary-md")
    args = ap.parse_args()

    header = [
        "threads", "scope", "cell", "dtype", "n_before", "n_after",
        "before_median_ns", "after_median_ns", "ratio", "delta_pct",
        "over_1_03", "layernorm_input_vjp", "gate_exempt", "gate_fail",
        "rounds_abba_ok", "hash_match", "output_hash_before->after",
    ]
    out_rows = ["\t".join(header)]
    for tsv in args.tsv:
        harvest_file(Path(tsv), out_rows)
    Path(args.out).write_text("\n".join(out_rows) + "\n")

    data = [line.split("\t") for line in out_rows[1:]]
    def sort_key(row):
        ratio = float(row[8])
        bucket = 0 if ratio > 1.03 else (1 if ratio > 1.01 else 2)
        return (bucket, -ratio, row[0], row[2])
    data.sort(key=sort_key)

    if args.summary_md:
        lines = [
            "# p462.2 summary (AFTER/BEFORE, >1 slower)",
            "",
            "Gate: no cell slower than 3 % except the LayerNorm input VJP cells of (A).",
            "",
            "Full per-cell table: `summary.tsv` and `README.md`.",
            "",
        ]
        for t in sorted({r[0] for r in data}, key=int):
            rs = [r for r in data if r[0] == t]
            over = [r for r in rs if r[10] == "yes"]
            exempt = [r for r in over if r[12] == "yes"]
            fails = [r for r in over if r[13] == "yes"]
            lines.append(
                f"- {t}T: {len(rs)} cells; {len(over)} cells > 1.03 "
                f"({len(exempt)} exempt LayerNorm input VJP, {len(fails)} gate failures)."
            )
        lines += [
            "",
            "## Gate failures (not exempt, ratio > 1.03)",
            "",
            "| Threads | Scope | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |",
            "|---:|---|---|---:|---:|---:|---:|",
        ]
        for r in sorted((r for r in data if r[13] == "yes"), key=lambda r: (-float(r[8]), r[0], r[2])):
            lines.append(
                f"| {r[0]}T | {r[1]} | `{r[2]}` | {float(r[6]):.3f} | "
                f"{float(r[7]):.3f} | {r[8]} | {r[9]}% |"
            )
        lines += [
            "",
            "## Exempt LayerNorm input VJP cells over 1.03",
            "",
            "| Threads | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for r in sorted((r for r in data if r[10] == "yes" and r[12] == "yes"),
                        key=lambda r: (-float(r[8]), r[0], r[2])):
            lines.append(
                f"| {r[0]}T | `{r[2]}` | {float(r[6]):.3f} | "
                f"{float(r[7]):.3f} | {r[8]} | {r[9]}% |"
            )
        Path(args.summary_md).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} ({len(data)} cells)")


if __name__ == "__main__":
    main()
