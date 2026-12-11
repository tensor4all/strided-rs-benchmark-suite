#!/usr/bin/env python3
"""Performance gate for the kernel scaling page (strided-rs#269).

Reads the CSVs written by run.sh (columns case,variant,threads,median_ns,samples),
prints one table row per (case, threads) and flags:

  (a) scaling:  a strided variant at the high thread count is not at least
                SCALING x faster than at 1 thread, for cases whose 1 thread
                median is at least MIN_SCALING_NS ("tensor sized");
  (b) erased:   a non-typed strided variant is more than ERASED x slower than typed;
  (b2) typed:   with --typed-erased-check, typed is more than TYPED_ERASED x
                slower than the exact erased variant;
  (c) raw:      a strided variant is more than RAW x slower than the raw
                baseline at the same thread count;
  (d) julia:    a strided variant is more than JULIA x slower than the
                fastest Julia variant at the same thread count.

and two checks on the row set itself:

  (m) missing:  a complete run must contain every row of the recorded row
                manifests, and every (language, threads) run of the expected
                run set (`--suite`, by default rust and julia at 1T and 4T)
                must be there at all; a row or run that is absent is flagged;
  (x) extra:    a CSV row that the manifest of its run does not declare (a
                stale manifest).

Every directory argument is one run set and is validated against its own
manifests, so `gate.py before_dir after_dir` flags a row that is missing from
one of them even when the other directory has it. Loose CSV files are one run
set too, but they carry no manifest: such a selected subset (a smoke run with
BENCH_FILTER, one thread count) is only accepted with `--partial --manifest
FILE`, which replaces the suite row set as the expected set and labels the
output partial; a historic record without manifests can only be gated with
--report-only, which reports that the row-set check was skipped instead of
aborting, since the exit code is advisory anyway.

The checks are keyed only on case and variant names, so every family,
including the ternary `ter_select_*` and `ter_clamp_*` cases (which have
only an `erased_uninit` erased row), goes through the same flags.

Exits 1 when anything is flagged, unless --report-only is given.
Standard library only.
"""

import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

# `allocating` (typed `reduce_axis` with a fresh output) is deliberately not
# gated here: its output allocation is part of what it measures, so any ratio
# against `typed` or `raw` would report the row's semantics, not a kernel.
STRIDED = ("typed", "erased", "erased_uninit", "mul_into", "zip_map2_into", "replay", "replay_uninit")
RAW = "raw"

# The complete suite: every (language, threads) run a recording run must have
# unless --suite says otherwise (a recording at another thread pair, or a
# single-thread smoke directory). run.sh writes `<language>_<threads>t.csv`
# next to the row manifest `manifest_<language>_<threads>t.csv` the harness
# printed with --manifest, so a crash, a killed run or a filtered run leaves a
# CSV that does not cover its manifest
# (tensor4all/strided-rs-benchmark-suite#41).
DEFAULT_SUITE = (("rust", 1), ("rust", 4), ("julia", 1), ("julia", 4))
DEFAULT_SUITE_SPEC = "rust:1,rust:4,julia:1,julia:4"


def suite_spec(text):
    """Parse `rust:1,rust:4,julia:1,julia:4` into ((language, threads), ...)."""
    suite = []
    for item in text.split(","):
        item = item.strip()
        language, sep, threads = item.partition(":")
        if not sep or not language or not threads.isdigit():
            raise argparse.ArgumentTypeError(
                f"{text!r} is not a LANG:THREADS[,...] run set (for example {DEFAULT_SUITE_SPEC})")
        suite.append((language, int(threads)))
    return tuple(suite)


def load(paths):
    rows = {}
    for path in paths:
        if os.path.basename(path).startswith("manifest_"):
            continue
        with open(path, newline="") as fh:
            for rec in csv.DictReader(fh):
                key = (rec["case"], rec["variant"], int(rec["threads"]))
                rows[key] = int(rec["median_ns"])
    return rows


def load_manifest(path):
    with open(path, newline="") as fh:
        return {(r["case"], r["variant"], int(r["threads"])) for r in csv.DictReader(fh)}


def row_key(key):
    case, variant, threads = key
    return f"{case} {variant} {threads}T"


def tagged(label, key):
    """A row key of a directory run set, tagged with the directory it is from."""
    return f"{row_key(key)} [{label}]" if label else row_key(key)


def fmt(ns):
    if ns is None:
        return "-"
    if ns >= 1e9:
        return f"{ns / 1e9:.2f}s"
    if ns >= 1e6:
        return f"{ns / 1e6:.2f}ms"
    return f"{ns / 1e3:.1f}us"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="CSV files or directories containing *.csv")
    ap.add_argument("--report-only", action="store_true", help="print flags but always exit 0")
    ap.add_argument("--threads", type=int, default=4, help="high thread count for the scaling check (default 4)")
    ap.add_argument("--scaling", type=float, default=1.3, help="(a) required 1T/NT speedup (default 1.3)")
    ap.add_argument("--min-scaling-ns", type=float, default=1e6,
                    help="(a) only cases whose 1T median is at least this many ns (default 1e6)")
    ap.add_argument("--erased", type=float, default=1.25, help="(b) max erased/typed ratio (default 1.25)")
    ap.add_argument("--typed-erased-check", action="store_true", help="enable (b2) typed/erased check")
    ap.add_argument("--typed-erased", type=float, default=1.25, help="(b2) max typed/erased ratio (default 1.25)")
    ap.add_argument("--raw", type=float, default=1.5, help="(c) max strided/raw ratio (default 1.5)")
    ap.add_argument("--julia", type=float, default=2.0, help="(d) max strided/fastest Julia ratio (default 2.0)")
    ap.add_argument("--min-ns", type=float, default=0.0,
                    help="skip (b), (b2), (c), (d) when the numerator is below this many ns (default 0)")
    ap.add_argument("--filter", default="", help="only cases containing this substring")
    ap.add_argument("--manifest", help="row manifest of an explicit subset (with --partial)")
    ap.add_argument("--partial", action="store_true",
                    help="check a selected subset; needs --manifest and labels the report partial")
    ap.add_argument("--suite", type=suite_spec, default=DEFAULT_SUITE,
                    metavar="LANG:THREADS[,...]",
                    help=f"(m) the complete run set a directory has to hold "
                         f"(default {DEFAULT_SUITE_SPEC})")
    args = ap.parse_args()

    # Group the inputs into run sets. Every directory is one run set and is
    # validated against its own manifests, so `gate.py before_dir after_dir`
    # flags a row that is missing from one of them even when the other has it.
    # Loose CSV files form one run set without manifests.
    run_sets = []  # (label or None, {row key: median_ns})
    files = []
    for p in args.inputs:
        if os.path.isdir(p):
            csvs = sorted(glob.glob(os.path.join(p, "*.csv")))
            if not csvs:
                sys.exit(f"no CSV files found in {p}")
            run_sets.append((p, load(csvs)))
        else:
            files.append(p)
    if files:
        run_sets.append((None, load(files)))
    if not run_sets:
        sys.exit("no CSV files found")
    rows = {}
    for _, measured in run_sets:
        rows.update(measured)

    # Expected row set of each run set: the manifests of the complete suite, or
    # the explicit manifest of a selected subset. --report-only degrades to an
    # advisory check when a run has no manifest (historic result directories),
    # so the row-set check is then skipped and said to be skipped.
    checks = []  # (label or None, expected keys, measured keys)
    missing_runs = []
    unverified = []
    if args.partial:
        if not args.manifest:
            sys.exit("--partial needs an explicit --manifest FILE listing the rows of the subset")
        expected = load_manifest(args.manifest)
        for label, measured in run_sets:
            checks.append((label, expected, measured.keys()))
    else:
        if args.manifest:
            sys.exit("--manifest describes a selected subset: pass it with --partial")
        for label, measured in run_sets:
            if label is None:
                note = ("a complete-suite check needs the run directories: each one holds "
                        "<language>_<threads>t.csv beside manifest_<language>_<threads>t.csv; "
                        "for a selected subset pass --partial --manifest FILE, and for a "
                        "historic record without manifests use --report-only")
                if not args.report_only:
                    sys.exit(note)
                unverified.append(note)
                checks.append((label, set(), measured.keys()))
                continue
            expected = set()
            for lang, threads in args.suite:
                csv_name = f"{lang}_{threads}t.csv"
                man_name = f"manifest_{lang}_{threads}t.csv"
                if not os.path.exists(os.path.join(label, csv_name)):
                    missing_runs.append(f"{label}/{csv_name}")
                    continue
                if not os.path.exists(os.path.join(label, man_name)):
                    note = (f"{label}/{csv_name} has no {man_name}; regenerate it with "
                            f"OUTPUT_DIR={label} run.sh manifest {threads} (or "
                            f"manifest-julia {threads}), since without OUTPUT_DIR run.sh "
                            f"writes to data/results/kernel-scaling-<rev>")
                    if not args.report_only:
                        sys.exit(note)
                    unverified.append(note)
                    continue
                expected |= load_manifest(os.path.join(label, man_name))
            checks.append((label, expected, measured.keys()))

    unchecked = bool(unverified)
    absent = []  # (label or None, key)
    undeclared = []
    for label, expected, measured in checks:
        if not expected:
            continue
        absent += [(label, key) for key in sorted(expected - set(measured))]
        if not unchecked:
            undeclared += [(label, key) for key in sorted(set(measured) - expected)]
    expected_rows = sum(len(expected) for _, expected, _ in checks)
    measured_rows = sum(len(measured) for _, _, measured in checks)

    by = defaultdict(dict)  # (case, threads) -> variant -> ns
    for (case, variant, threads), ns in rows.items():
        if args.filter in case:
            by[(case, threads)][variant] = ns

    flags = []

    def flag(kind, case, threads, variant, msg):
        flags.append((kind, case, threads, variant, msg))

    for (case, threads), v in sorted(by.items()):
        julia = {k: ns for k, ns in v.items() if k.startswith("julia")}
        fastest_julia = min(julia.items(), key=lambda kv: kv[1]) if julia else None
        if args.typed_erased_check and "typed" in v and "erased" in v and v["typed"] >= args.min_ns:
            r = v["typed"] / v["erased"] if v["erased"] else float("inf")
            if r > args.typed_erased:
                flag("b2", case, threads, "typed", f"typed/erased = {r:.3f} > {args.typed_erased}")
        for s in STRIDED:
            if s not in v:
                continue
            ns = v[s]
            if s != "typed" and "typed" in v and ns >= args.min_ns:
                r = ns / v["typed"]
                if r > args.erased:
                    flag("b", case, threads, s, f"{s}/typed = {r:.2f} > {args.erased}")
            if RAW in v and ns >= args.min_ns:
                r = ns / v[RAW]
                if r > args.raw:
                    flag("c", case, threads, s, f"{s}/raw = {r:.2f} > {args.raw}")
            if fastest_julia and ns >= args.min_ns:
                r = ns / fastest_julia[1]
                if r > args.julia:
                    flag("d", case, threads, s, f"{s}/{fastest_julia[0]} = {r:.2f} > {args.julia}")
        if threads == args.threads:
            one = by.get((case, 1), {})
            for s in STRIDED:
                if s in v and s in one and one[s] >= args.min_scaling_ns:
                    sp = one[s] / v[s]
                    if sp < args.scaling:
                        raw_sp = (one[RAW] / v[RAW]) if RAW in one and RAW in v else None
                        ctx = f", raw scales {raw_sp:.2f}x" if raw_sp else ""
                        flag("a", case, threads, s,
                             f"{s} 1T/{threads}T = {sp:.2f} < {args.scaling}{ctx}")

    variants = sorted({var for v in by.values() for var in v},
                      key=lambda x: (not x == RAW, x not in STRIDED, x))
    flagged_keys = defaultdict(set)
    for kind, case, threads, _, _ in flags:
        flagged_keys[(case, threads)].add(kind)
    for _, (case, variant, threads) in absent:
        flagged_keys[(case, threads)].add("m")
    for _, (case, variant, threads) in undeclared:
        flagged_keys[(case, threads)].add("x")

    header = ["case", "T"] + variants + ["flags"]
    table = [header]
    for (case, threads), v in sorted(by.items()):
        table.append([case, str(threads)] + [fmt(v.get(var)) for var in variants]
                     + ["".join(sorted(flagged_keys.get((case, threads), ())))])
    widths = [max(len(r[i]) for r in table) for i in range(len(header))]
    for i, r in enumerate(table):
        print("  ".join(c.ljust(w) if j < 1 else c.rjust(w) for j, (c, w) in enumerate(zip(r, widths))))
        if i == 0:
            print("  ".join("-" * w for w in widths))

    print()
    b2 = f"; (b2) typed/erased <= {args.typed_erased}" if args.typed_erased_check else ""
    scope = "partial" if args.partial else "complete suite"
    rows_unchecked = ", row-set check skipped (no manifest)" if unchecked else ""
    print(f"scope: {scope}, {expected_rows} expected row(s), {measured_rows} measured{rows_unchecked}")
    print(f"thresholds: (a) scaling >= {args.scaling}x at {args.threads}T when 1T >= {fmt(args.min_scaling_ns)}; "
          f"(b) erased/typed <= {args.erased}{b2}; (c) strided/raw <= {args.raw}; (d) strided/julia <= {args.julia}; "
          f"(m) no absent row; (x) no undeclared row")
    if unverified:
        for note in unverified:
            print(f"  (!) {note}")
    if missing_runs:
        print(f"{len(missing_runs)} missing run(s):")
        for name in missing_runs:
            print(f"  (m) {name}")
    if absent:
        print(f"{len(absent)} absent row(s):")
        for label, key in absent:
            print(f"  (m) {tagged(label, key)}")
    if undeclared:
        print(f"{len(undeclared)} undeclared row(s):")
        for label, key in undeclared:
            print(f"  (x) {tagged(label, key)}")
    total = len(flags) + len(missing_runs) + len(absent) + len(undeclared) + len(unverified)
    if flags:
        print(f"{len(flags)} flag(s):")
        for kind, case, threads, _, msg in sorted(flags):
            print(f"  ({kind}) {case} {threads}T: {msg}")
    if not total:
        print("no flags")
    if total and not args.report_only:
        sys.exit(1)


if __name__ == "__main__":
    main()
