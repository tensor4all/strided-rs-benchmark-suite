#!/usr/bin/env python3
"""Tables of one campaign directory, and its validity: python3 scripts/summarize.py DIR"""
import json
import sys
from pathlib import Path

from paired import compare, load

out = Path(sys.argv[1])


def rows(name):
    path = out / name
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def mib(n):
    return f"{n / 2**20:.1f}"


def table(head, body):
    print("| " + " | ".join(head) + " |\n|" + " --- |" * len(head))
    for row in body:
        print("| " + " | ".join(str(v) for v in row) + " |")
    print()


def cost(s, threads):
    # One worker that got less than one CPU shared its core with another job.
    disturbed = threads == 1 and s["effective_workers"] < 0.95
    return [f"{s['median_ms']:.3f}{' †' if disturbed else ''}", f"{s['p95_ms']:.3f}", s["alloc_calls"], mib(s["peak_live_bytes"]),
            f"{s['effective_workers']:.2f}"]


COST = ["median ms", "p95 ms", "allocations", "peak live MiB", "effective workers"]

a, b = (rows(f"{n}.jsonl")[0]["stage"]["median_ms"] for n in ("preflight", "postflight"))
drift = abs(a - b) / min(a, b)
print(f"Anchor: {a:.1f} ms before, {b:.1f} ms after, drift {100 * drift:.1f} %, "
      f"{'valid' if drift <= 0.10 else 'INVALID (limit 10 %)'}.\n")

print("† The single worker had less than 0.95 CPU: another job disturbed the stage; do not use the row.\n")
print("Full energy and force call, llmlip alone\n")
body, notes = [], []
for r in rows("ef.jsonl"):
    cell = [r["natoms"], r["dtype"], r["radial"], r["threads"], r["case"]]
    if "stage" in r:
        body.append(cell + cost(r["stage"], r["threads"]))
        if r["extra"]:
            notes.append(f"- {r['natoms']} {r['dtype']} {r['threads']}T {r['case']}: {json.dumps(r['extra'])}")
    elif "ms" in r:
        body.append(cell + [f"{r['ms']:.3f}", "—", "—", "—", "—"])
    else:
        notes.append(f"- {r['natoms']} {r['dtype']} {r['radial']} {r['threads']}T: unavailable, {r['reason']}")
table(["atoms", "dtype", "radial", "threads", "case"] + COST, body)
print("\n".join(notes) + "\n")

print("Second interaction\n")
table(["case", "side", "threads", "stage"] + COST,
      [[r["case"], r["side"], r["threads"], r["stage"]["stage"]] + cost(r["stage"], r["threads"]) for r in rows("layer.jsonl")])

HEAD = ["stage", "pairs", "median ratio", "95 % interval", "p95 ratio", "total ratio"]


def ratios(name, reference, candidate, stages, case):
    body = []
    for stage in stages:
        c = compare(load(out / name, reference, candidate, stage, case))
        total = "—" if c["total_ratio"] is None else f"{c['total_ratio']:.3f}"
        body.append([stage, c["pairs"], f"{c['median_ratio']:.3f}", f"[{c['low']:.3f}, {c['high']:.3f}]",
                     f"{c['p95_ratio']:.3f}", total])
    table(HEAD, body)


for case in sorted({r["case"] for r in rows("pairs.jsonl")}):
    print(f"Paired processes, {case}: direct scalar replay / llmlip\n")
    ratios("pairs.jsonl", "llmlip", "scalar", ["inner: forward", "inner: reverse with bar_w", "layer: forward",
                                                "layer: reverse, split + dot"], case)
for case in sorted({r["case"] for r in rows("null.jsonl")}):
    print(f"Paired processes, {case}: llmlip / llmlip, the noise of a full EF comparison\n")
    ratios("null.jsonl", "A", "B", ["ef: full call"], case)
sys.exit(drift > 0.10)
