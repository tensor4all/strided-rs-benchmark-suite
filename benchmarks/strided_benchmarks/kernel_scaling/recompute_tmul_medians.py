#!/usr/bin/env python3
"""Recompute and verify the 5-rep median CSVs for the evo2 tmul_ timing pass.

Reads the five committed per-rep CSV sets under
`results/p222-2-tmul-evo2-45a45d95cae8/rep{1..5}/`, cross-checks all 20 rep CSVs
against the corresponding `[stdout]` blocks in `run.log`, recomputes
`median_over_5_reps/{rust,julia}_{1t,4t}.csv`, and checks the 16-row summary
table in `results/p222-2-tmul-evo2-45a45d95cae8.md`.

With `--check`, verifies without modifying any files and exits nonzero on any
mismatch. Standard library only.
"""

import argparse
import csv
import io
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN_DIR = ROOT / "results" / "p222-2-tmul-evo2-45a45d95cae8"
REPORT_MD = ROOT / "results" / "p222-2-tmul-evo2-45a45d95cae8.md"
CSV_NAMES = ("rust_1t.csv", "rust_4t.csv", "julia_1t.csv", "julia_4t.csv")
REPS = tuple(f"rep{i}" for i in range(1, 6))
HEADER = ("case", "variant", "threads", "median_ns", "samples")

CASE_ELEMENTS = {
    "2048x2048": 2048 * 2048,
    "32x32x32x32": 32 * 32 * 32 * 32,
}


def parse_run_log(log_path: Path):
    text = log_path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines or not lines[0].startswith("=== TELEMETRY START"):
        sys.exit(f"{log_path}: missing TELEMETRY START header")
    if not any(l.startswith("=== TELEMETRY END") for l in lines):
        sys.exit(f"{log_path}: missing TELEMETRY END footer")

    blocks = {}
    cur_key = None
    in_csv = False
    for line in lines:
        m = re.match(r"--- REP (\d) (RUST|JULIA) (1T|4T) .* START", line)
        if m:
            cur_key = (f"rep{m.group(1)}", f"{m.group(2).lower()}_{m.group(3).lower()}.csv")
            blocks[cur_key] = []
            in_csv = False
            continue
        if line == "[stdout] " + ",".join(HEADER):
            if cur_key is None:
                sys.exit(f"{log_path}: CSV header outside REP block")
            in_csv = True
            blocks[cur_key].append(line.removeprefix("[stdout] "))
            continue
        if in_csv:
            if line.startswith("[stdout] "):
                blocks[cur_key].append(line.removeprefix("[stdout] "))
            else:
                in_csv = False
    return len(lines), blocks


def read_csv_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if tuple(reader.fieldnames or ()) != HEADER:
            sys.exit(f"{path}: unexpected header {reader.fieldnames}")
        rows = []
        for rec in reader:
            rows.append((
                rec["case"],
                rec["variant"],
                int(rec["threads"]),
                int(rec["median_ns"]),
                int(rec["samples"]),
            ))
    if not rows:
        sys.exit(f"{path}: empty CSV")
    return rows


def verify_reps_against_log(run_dir: Path):
    log_path = run_dir / "run.log"
    line_count, blocks = parse_run_log(log_path)
    expected_blocks = len(REPS) * len(CSV_NAMES)
    if len(blocks) != expected_blocks:
        sys.exit(f"{log_path}: expected {expected_blocks} rep blocks, found {len(blocks)}")

    for rep in REPS:
        for fname in CSV_NAMES:
            csv_path = run_dir / rep / fname
            csv_lines = [l.strip() for l in csv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            log_lines = blocks.get((rep, fname))
            if csv_lines != log_lines:
                sys.exit(f"{csv_path}: does not match [stdout] block in {log_path}")
    return line_count, expected_blocks


def compute_medians(run_dir: Path):
    """Return dict[fname -> list[tuple]] and summary stats."""
    medians = {}
    all_values = {}
    ties = 0
    for fname in CSV_NAMES:
        order = []
        per_key = {}
        for rep in REPS:
            rows = read_csv_rows(run_dir / rep / fname)
            for case, variant, threads, median_ns, _samples in rows:
                key = (case, variant, threads)
                if key not in per_key:
                    order.append(key)
                    per_key[key] = []
                per_key[key].append(median_ns)
        out_rows = []
        for key in order:
            vals = per_key[key]
            if len(vals) != len(REPS):
                sys.exit(f"{fname}: key {key} has {len(vals)} reps, expected {len(REPS)}")
            if len(set(vals)) != len(vals):
                ties += 1
            med = int(statistics.median(vals))
            out_rows.append((key[0], key[1], key[2], med, len(REPS)))
            all_values[key] = med
        medians[fname] = out_rows
    return medians, all_values, ties


def format_csv(rows):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\r\n")
    writer.writerow(HEADER)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def elements_for_case(case: str) -> int:
    for shape, n in CASE_ELEMENTS.items():
        if shape in case:
            return n
    sys.exit(f"unknown shape in case {case!r}")


def verify_report_table(report_md: Path, all_values: dict):
    row_re = re.compile(
        r"^\|\s*`(tmul_[^`]+)`\s*\|\s*(\d+)\s*\|\s*([0-9.]+)\s*/\s*([0-9.]+)\s*\|"
        r"\s*([0-9.]+)\s*/\s*([0-9.]+)\s*\|\s*([0-9.]+)\s*/\s*([0-9.]+)\s*\|"
        r"\s*([0-9.]+)\s*/\s*([0-9.]+)\s*\|\s*([0-9.]+)x\s*\|$"
    )
    checked = 0
    for lineno, line in enumerate(report_md.read_text(encoding="utf-8").splitlines(), 1):
        m = row_re.match(line.strip())
        if not m:
            continue
        case = m.group(1)
        threads = int(m.group(2))
        elems = elements_for_case(case)
        variants = (
            ("mul_into", m.group(3), m.group(4)),
            ("zip_map2_into", m.group(5), m.group(6)),
            ("julia_base", m.group(7), m.group(8)),
            ("julia_strided", m.group(9), m.group(10)),
        )
        for variant, ms_str, ns_el_str in variants:
            ns = all_values.get((case, variant, threads))
            if ns is None:
                sys.exit(f"{report_md}:{lineno}: {case} {variant} {threads}T not found in median_over_5_reps")
            exp_ms = f"{ns / 1e6:.3f}"
            exp_ns_el = f"{ns / elems:.3f}"
            if ms_str != exp_ms or ns_el_str != exp_ns_el:
                sys.exit(
                    f"{report_md}:{lineno}: {case} {threads}T {variant} mismatch: "
                    f"table={ms_str}/{ns_el_str}, expected={exp_ms}/{exp_ns_el}"
                )
        ratio_str = m.group(11)
        for variant in ("mul_into", "julia_strided"):
            if (case, variant, threads) not in all_values:
                sys.exit(f"{report_md}:{lineno}: {case} {variant} {threads}T not found in median_over_5_reps")
        exp_ratio = f"{all_values[(case, 'mul_into', threads)] / all_values[(case, 'julia_strided', threads)]:.2f}"
        if ratio_str != exp_ratio:
            sys.exit(
                f"{report_md}:{lineno}: {case} {threads}T ratio mismatch: "
                f"table={ratio_str}x, expected={exp_ratio}x"
            )
        checked += 1
    if checked != 16:
        sys.exit(f"{report_md}: expected 16 summary table rows, verified {checked}")
    return checked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--check",
        action="store_true",
        help="verify committed median_over_5_reps/*.csv without rewriting",
    )
    args = ap.parse_args()

    log_lines, n_blocks = verify_reps_against_log(RUN_DIR)
    medians, all_values, ties = compute_medians(RUN_DIR)

    med_dir = RUN_DIR / "median_over_5_reps"
    for fname, rows in medians.items():
        path = med_dir / fname
        expected = format_csv(rows)
        if args.check:
            actual = path.read_bytes()
            if actual != expected:
                sys.exit(f"{path}: differs from recomputed 5-rep median")
        else:
            path.write_bytes(expected)

    n_rows = verify_report_table(REPORT_MD, all_values)
    mode = "verified" if args.check else "recomputed and verified"
    print(
        f"OK ({mode}): {n_blocks} rep CSVs match {log_lines}-line run.log; "
        f"{len(all_values)} median rows ({ties} cross-rep ties); "
        f"{n_rows} report table rows match median_over_5_reps/*.csv."
    )


if __name__ == "__main__":
    main()
