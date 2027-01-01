#!/usr/bin/env python3
"""Tables of one campaign directory as Markdown: python3 scripts/summarize.py DIR"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))
from paired import compare  # noqa: E402


def read(name):
    path = os.path.join(sys.argv[1], name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("| " + " | ".join("---" for _ in head) + " |")
    for row in rows:
        print("| " + " | ".join(str(v) for v in row) + " |")
    print()


def system(case):
    """`silicon128-0-f32-1T` -> `silicon128`"""
    return case.split("-0-")[0].replace("generated-115", "mixed (115 atoms)").replace("generated-1002", "star (1002)")


def ms(stage):
    return f"{stage['median_ms']:.3f}"


def mib(n):
    return f"{n / 2**20:.1f}"


def by(rows, *keys):
    out = {}
    for row in rows:
        out.setdefault(tuple(row[k] for k in keys), []).append(row)
    return out


def stages(rows):
    return {r["stage"]["stage"]: r["stage"] for r in rows}


def main():
    before = stages(read("preflight.jsonl"))
    for name, what in (("midflight", "after the 1-worker cells"), ("postflight", "at the end")):
        after = stages(read(f"{name}.jsonl"))
        if before and after:
            ratio = after["layer: total"]["median_ms"] / before["layer: total"]["median_ms"]
            print(f"Drift of the reference cell (silicon128, f32, 1 worker, `model`) {what}: {100 * (ratio - 1):+.1f} %"
                  f" ({'within' if abs(ratio - 1) <= 0.1 else 'OUTSIDE'} the 10 % gate).")
    print(f"Repeated because of other processes: {len(read('rejected.jsonl'))}; "
          f"given up: {len(read('skipped.jsonl'))}.\n")
    for cell in read("skipped.jsonl"):
        print(f"- not measured: `{json.dumps(cell)}`")

    print("## Topology: what a changed graph costs\n")
    sequence = read("sequence.jsonl")
    layer = [r for r in sequence if "step" in r]
    same = all(len({json.dumps({k: v for k, v in r["step"].items() if k not in ("workspace_bytes", "grown_bytes", "buffer_growths")})
                    for r in rows}) == 1 for rows in by(layer, "case").values())
    print(f"Builds are the same for all sides and 1 and 4 workers: {same}. Growth: side `tile+x`, 1 worker.\n")
    record = by([r for r in sequence if "record" in r and r["threads"] == 1], "case")
    rows = []
    for r in layer:
        if r["layer"] == "tile+x" and r["threads"] == 1:
            s = r["step"]
            allocs = [f"{a['alloc_calls']} / {a['alloc_bytes']}" for a in record[(r["case"],)]]
            rows.append([s["frame"], s["nodes"], s["edges"], s["radial_rows"], s["builds"]["run_index_builds"],
                         s["builds"]["radial_builds"], s["segpoly_compiles"], s["linear_builds"],
                         f"{s['buffer_growths']} / {s['grown_bytes']}", *allocs])
    table(["frame", "N", "E", "radial rows", "run indexes built", "radial keys built", "SegPolyPlan compiles",
           "projection plans built", "workspace growths / bytes", "record allocations / bytes, pass 1", "pass 2", "pass 3"], rows)
    rows = {}
    for r in read("topology.jsonl"):
        rows.setdefault(r["stage"]["stage"], {})[system(r["case"])] = r["stage"]
    cases = list(dict.fromkeys(system(r["case"]) for r in read("topology.jsonl")))
    table(["ms, 1 worker", *cases, "allocations"],
          [[k, *(f"{v[c]['median_ms']:.4f}" for c in cases), v[cases[0]]["alloc_calls"]] for k, v in rows.items()])

    print("## Message conversions alone\n")
    rows = {}
    for r in read("pack.jsonl"):
        rows.setdefault(r["stage"]["stage"], {})[system(r["case"]), r["threads"]] = (ms(r["stage"]), r["bytes_written"])
    keys = list(dict.fromkeys((system(r["case"]), r["threads"]) for r in read("pack.jsonl")))
    if keys:
        table(["ms, f32", *(f"{c} {t}T" for c, t in keys)], [[k, *(v[c][0] for c in keys)] for k, v in rows.items()])
        print("Bytes written by each: " + ", ".join(f"{c} {mib(rows['copy'][c, t][1])} MiB" for c, t in keys if t == 1) + ".\n")

    print("## The joined layer, every side\n")
    print("One process per row; ms. `converted` is what one forward and one reverse projection copy.\n")
    for (case, dtype, threads), rows in by(read("layer.jsonl"), "case", "dtype", "threads").items():
        print(f"{system(case)}, {dtype}, {threads} worker(s):\n")
        out = []
        for (side,), r in by(rows, "side").items():
            s, t = stages(r), next(x for x in r if "traffic" in x)
            names = ("layer: total", "layer: forward", "conv: forward", "linear: forward", "layer: reverse",
                     "linear: reverse", "conv: reverse")
            out.append([f"`{side}`", *(ms(s[n]) for n in names), f"{s['layer: total']['effective_workers']:.2f}",
                        mib(2 * (t["traffic"]["m_bytes"] + t["traffic"]["h_bytes"])), mib(t["workspace_bytes"]),
                        s["layer: total"]["alloc_calls"]])
        table(["side", "total", "forward", "conv", "linear", "reverse", "linear", "conv", "effective workers",
               "converted MiB", "workspace MiB", "allocations"], out)

    print("## First interaction: products with a variable edge count\n")
    for r in read("degrees.jsonl"):
        h = {int(k): v for k, v in r["histogram"].items()}
        print(f"- {system(r['case'])}: {r['edges']} edges, {r['radial_rows']} exact radial rows, {r['groups']} products, "
              f"{r['isolated']} isolated; edges per product: "
              + ", ".join(f"{k}×{h[k]}" for k in sorted(h)) + " (d×count)")
    print()
    for (threads,), rows in by(read("moment.jsonl"), "threads").items():
        engines = list(dict.fromkeys(r["side"] for r in rows))
        for what, name in (("moment: total", "forward + reverse"), ("moment: forward", "forward"), ("moment: setup", "setup")):
            if what != "moment: total" and threads != 1:
                continue
            print(f"{name}, ms, f32, {threads} worker(s):\n")
            out = []
            for (case,), cell in by(rows, "case").items():
                value = {r["side"]: r["stage"] for r in cell if r["stage"]["stage"] == what}
                best = min(v["median_ms"] for v in value.values())
                text = lambda v: f"**{ms(v)}**" if v["median_ms"] == best and what != "moment: setup" else ms(v)
                out.append([system(case), *(text(value[e]) if e in value else "-" for e in engines)])
            table(["case", *engines], out)
        if threads == 1:
            out = []
            for (case,), cell in by([r for r in rows if "work" in r], "case").items():
                w = {r["side"]: r for r in cell}
                u = w["tile"]["work"]["useful_multiply_adds"]
                out.append([system(case), w["tile"]["work"]["products"], f"{u / 1e6:.2f} M",
                            f"{100 * w['padded']['work']['padded_multiply_adds'] / max(u, 1):.0f} %",
                            w["tile"]["work"]["plans"], w["padded"]["work"]["plans"],
                            mib(w["tile"]["work"]["packed_bytes"]), mib(w["tile"]["workspace_bytes"]),
                            mib(w["perjob"]["workspace_bytes"])])
            table(["case", "products", "useful multiply-adds", "padding adds", "plans `tile`", "plans `padded`",
                   "packed MiB", "workspace MiB `tile`", "`perjob`"], out)

    print("## Paired comparisons\n")
    print("Median of the paired process ratios with the 95 % bootstrap interval. The speed gate is a median of at\n"
          "most 0.80 with an upper bound below 1.\n")
    out = []
    for (against, mode, case, dtype, threads), rows in by(read("pairs.jsonl"), "against", "mode", "case", "dtype", "threads").items():
        new, old = against.split(" / ")
        names = ("layer: total", "layer: forward", "layer: reverse") if mode == "layer" else ("moment: total",)
        for name in names:
            sides = {(r["pair"], r["side"]): r["stage"] for r in rows if r["stage"]["stage"] == name}
            pairs = sorted({p for p, _ in sides if (p, old) in sides and (p, new) in sides})
            c = compare([(sides[p, old], sides[p, new]) for p in pairs])
            gate = "pass" if c["median_ratio"] <= 0.8 and c["high"] < 1 else "no"
            workers = [sides[p, s]["effective_workers"] for p in pairs for s in (old, new)]
            out.append([f"`{new}` / `{old}`", system(case), dtype, threads, name, len(pairs),
                        f"{c['median_ratio']:.3f} [{c['low']:.3f}, {c['high']:.3f}]", gate, f"{min(workers):.2f}"])
    table(["comparison", "case", "dtype", "workers", "stage", "pairs", "ratio", "speed gate", "fewest effective workers"], out)


if __name__ == "__main__":
    main()
