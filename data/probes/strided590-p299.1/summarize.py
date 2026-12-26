#!/usr/bin/env python3
"""Validate and summarize the strided-rs#590 EVO-X2 probe across revisions.

Revisions:
  ec043fe6...  existing p253.1 znver5 results (raw files under ../strided590-p253.1)
  release-99f1e38b  0.19.3 release commit, pre-#620 (new step1 chain)
  main-026c43ff     current main after #620 (old chain + step1 repeats)
"""

import csv
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROBES = HERE.parent
CELLS_FILE = HERE / "cells.txt"
sys.path.insert(0, str(PROBES / "_common"))
import idle_domain  # noqa: E402

REVISIONS = [
    {
        "name": "ec043fe6",
        "sha": "ec043fe6cc17ddce0fa8602d9e9c7be314b372b6",
        "results": PROBES / "strided590-p253.1" / "results",
        "logs": PROBES / "strided590-p253.1" / "logs",
        "log_name": lambda cell, job: f"cell.{job}.log",
    },
    {
        "name": "release-99f1e38b",
        "sha": "99f1e38b79128a92cc38331c614c8111e26059cd",
        "results": HERE / "results" / "release-99f1e38b",
        "logs": HERE / "logs",
        "log_name": lambda cell, job: f"release-99f1e38b.{cell}.{job}.log",
    },
    {
        "name": "main-026c43ff",
        "sha": "026c43ff45cdbd164227b5f9ed72948842a8363f",
        "results": HERE / "results" / "main-026c43ff",
        "logs": HERE / "logs",
        "log_name": lambda cell, job: f"main-026c43ff.{cell}.{job}.log",
    },
]

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
ARMS = ["zipT", "zip", "naiveZipT", "copyT", "copy", "naiveCopyT", "uninitT", "uninit"]
RATIOS = [
    ("zipT_over_zip", "zipT", "zip"),
    ("zipT_over_naiveZipT", "zipT", "naiveZipT"),
    ("copyT_over_copy", "copyT", "copy"),
    ("copyT_over_naiveCopyT", "copyT", "naiveCopyT"),
    ("uninitT_over_copy", "uninitT", "copy"),
    ("uninitT_over_uninit", "uninitT", "uninit"),
    ("uninitT_over_naiveCopyT", "uninitT", "naiveCopyT"),
]


def read_cells():
    return [line.strip() for line in CELLS_FILE.read_text().splitlines() if line.strip()]


def read_jobs():
    rows = []
    for path in (HERE / "jobs.tsv", HERE / "jobs-step1.tsv"):
        if not path.is_file():
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                role = r.get("role", "")
                if role == "cell" or role.startswith("repeat-"):
                    rows.append(r)
    # ec043fe6 (p253.1 znver5 build)
    p253_jobs = PROBES / "strided590-p253.1" / "jobs-znver5.tsv"
    if p253_jobs.is_file():
        with p253_jobs.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                if r.get("kind") == "cell":
                    rows.append(
                        {
                            "rev_tag": "ec043fe6",
                            "strided_rs_sha": "ec043fe6cc17ddce0fa8602d9e9c7be314b372b6",
                            "cell": r["cell"],
                            "job_id": r["job_id"],
                            "run": "1",
                        }
                    )
    return rows


def log_token(tail, key):
    m = re.search(rf"\b{re.escape(key)}=(\S+)", tail)
    return m.group(1) if m else None


def validate_row(rev, cell, job_id):
    sha = rev["sha"]
    results = rev["results"]
    tsv_path = results / f"{cell}.job{job_id}.tsv"
    json_path = results / f"{cell}.job{job_id}.json"
    log_path = rev["logs"] / rev["log_name"](cell, job_id)
    if not tsv_path.is_file() or not json_path.is_file() or not log_path.is_file():
        return None, "missing files"

    log_txt = log_path.read_text(encoding="utf-8")
    if "CELL_OK" not in log_txt:
        return None, "no CELL_OK"

    with json_path.open(encoding="utf-8") as f:
        d = json.load(f)
    assert d["strided_rs_sha"] == sha
    assert HEX40_RE.match(d["strided_rs_sha"])
    assert d["host"] == "EVO-X2"
    assert str(d["nproc_all"]) == "16"
    assert str(d["job_id"]) == job_id
    assert d["cell"] == cell
    assert d["reps"] == 11
    assert d["cpu"] == 8

    all_khz = []
    for arm_name in ARMS:
        arm = d["arms"][arm_name]
        assert len(arm["samples_ns"]) == 11
        assert len(arm["samples_khz"]) == 11
        s_ns = sorted(arm["samples_ns"])
        assert abs(arm["median_ns"] - s_ns[len(s_ns) // 2]) < 1e-9
        assert abs(arm["min_ns"] - s_ns[0]) < 1e-9
        assert abs(arm["max_ns"] - s_ns[-1]) < 1e-9
        all_khz.extend(arm["samples_khz"])
    assert len(all_khz) == 88
    s_khz = sorted(all_khz)
    assert abs(d["measured_mhz"]["median"] - s_khz[len(s_khz) // 2] / 1000.0) < 1e-9
    assert abs(d["measured_mhz"]["min"] - s_khz[0] / 1000.0) < 1e-9
    assert abs(d["measured_mhz"]["max"] - s_khz[-1] / 1000.0) < 1e-9
    for rname, num_arm, den_arm in RATIOS:
        expected = d["arms"][num_arm]["median_ns"] / d["arms"][den_arm]["median_ns"]
        assert abs(d["ratios"][rname] - expected) < 1e-5, f"{cell}: {rname}"

    with tsv_path.open(newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f, delimiter="\t"))
    assert len(reader) == 2
    tsv = dict(zip(reader[0], reader[1]))
    assert tsv["strided_rs_sha"] == sha
    assert tsv["host"] == "EVO-X2"
    assert tsv["nproc_all"] == "16"
    assert tsv["job_id"] == job_id
    assert tsv["cell"] == cell
    for arm_name in ARMS:
        assert abs(float(tsv[f"{arm_name}_ns"]) - d["arms"][arm_name]["median_ns"]) < 1e-9
    assert abs(float(tsv["measured_mhz_median"]) - d["measured_mhz"]["median"]) < 1e-9

    assert "power_check(pre): OK" in log_txt
    assert "power_check(post): OK" in log_txt
    assert "governor=performance boost=0 max_freq=3000000" in log_txt
    pre_matches = re.findall(r"idle_check\(pre\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%", log_txt)
    post = re.search(
        r"idle_check\(post\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%(.*)",
        log_txt,
    )
    assert pre_matches and float(pre_matches[-1][1]) <= 5.0, f"{cell}: pre idle failed"
    assert post, f"{cell}: missing post idle line"
    post_tail = post.group(3)
    post_excluded = re.search(r"\bpost=excluded\b", post_tail)
    if post_excluded:
        assert re.search(r"\bneighbour_job_id=\S+", post_tail), (
            f"{cell}: bare post=excluded without neighbour_job_id"
        )
        assert re.search(r"\bown_pid_tree_cpu_pct=[0-9.]+%", post_tail), (
            f"{cell}: post=excluded missing own_pid_tree_cpu_pct"
        )
        log_record = {
            "post": "excluded",
            "neighbour_job_id": log_token(post_tail, "neighbour_job_id"),
            "own_pid_tree_cpu_pct": log_token(post_tail, "own_pid_tree_cpu_pct"),
            "last_sample_at": log_token(post_tail, "last_sample_at"),
            "own_end_at": log_token(post_tail, "own_end_at"),
            "neighbour_start_at": log_token(post_tail, "neighbour_start_at"),
        }
        ok, reason = idle_domain.validate_record(log_record)
        assert ok, f"{cell}: log post=excluded refused: {reason}"
    else:
        assert float(post.group(2)) <= 5.0, f"{cell}: post idle failed"
    if "post_window" in d:
        pw = d["post_window"]
        assert pw["post"] in ("ok", "excluded"), f"{cell}: invalid post verdict"
        ok, reason = idle_domain.validate_record(d)
        assert ok, f"{cell}: post_window refused: {reason}"
    assert re.search(r"affinity list: 8\b", log_txt)

    d["_pre_idle"] = float(pre_matches[-1][1])
    d["_post_idle"] = float(post.group(2))
    d["_post_excluded"] = bool(post_excluded)
    return d, None


def collect_rows():
    cells = read_cells()
    cell_set = set(cells)
    jobs = read_jobs()
    clean = []
    refused = []
    missing = []
    for rev in REVISIONS:
        rev_jobs = [
            r for r in jobs
            if r.get("strided_rs_sha") == rev["sha"] and r.get("cell") in cell_set
        ]
        by_cell = {c: [] for c in cells}
        for r in rev_jobs:
            cell = r["cell"]
            job_id = r["job_id"]
            d, err = validate_row(rev, cell, job_id)
            if d is not None:
                d["_rev"] = rev["name"]
                d["_run"] = r.get("run", "1")
                clean.append(d)
                by_cell[cell].append(d)
            else:
                log_path = rev["logs"] / rev["log_name"](cell, job_id)
                refused.append((rev, cell, job_id, err, log_path))
        for cell in cells:
            if not by_cell[cell]:
                missing.append((rev["name"], cell))
    return clean, refused, missing


def values_table(rows):
    lines = [
        "| Revision | Host | nproc | Measured MHz median [min, max] | Job | Run | Cell | zipT | zip | naiveZipT | copyT | copy | naiveCopyT | uninitT | uninit |",
        "| --- | --- | ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in rows:
        a = d["arms"]
        m = d["measured_mhz"]
        lines.append(
            f"| `{d['strided_rs_sha']}` | {d['host']} | {d['nproc_all']} | "
            f"{m['median']:.3f} [{m['min']:.3f}, {m['max']:.3f}] | {d['job_id']} | {d['_run']} | `{d['cell']}` | "
            + " | ".join(f"{a[arm]['median_ns']:.6f}" for arm in ARMS)
            + " |"
        )
    return lines


def spread_table(clean):
    cells = read_cells()
    order = {r["name"]: i for i, r in enumerate(REVISIONS)}
    groups = {}
    for d in clean:
        groups.setdefault((d["_rev"], d["cell"]), []).append(d)
    rows = []
    for (rev, cell), items in groups.items():
        if len(items) < 2:
            continue
        items.sort(key=lambda d: (d["_run"], int(d["job_id"])))
        rows.append((order[rev], cells.index(cell), rev, cell, items[0], items[1]))
    rows.sort(key=lambda x: (x[0], x[1]))
    lines = [
        "| Revision | Cell | Arm | Run 1 (job) | Run 2 (job) | Spread % |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    largest = None
    for _, _, _rev, cell, r1, r2 in rows:
        for arm in ARMS:
            v1 = r1["arms"][arm]["median_ns"]
            v2 = r2["arms"][arm]["median_ns"]
            lo, hi = min(v1, v2), max(v1, v2)
            spread = 0.0 if lo == 0 else (hi - lo) / lo * 100.0
            lines.append(
                f"| `{r1['strided_rs_sha']}` | `{cell}` | {arm} | "
                f"{v1:.6f} ({r1['job_id']}) | {v2:.6f} ({r2['job_id']}) | {spread:.1f} |"
            )
            if largest is None or spread > largest[0]:
                largest = (spread, r1["strided_rs_sha"], cell, arm, v1, v2)
    summary = ""
    if largest is not None:
        spread, sha, cell, arm, v1, v2 = largest
        summary = (
            f"Largest run-to-run spread: {spread:.1f}% "
            f"({sha} {cell} {arm}: {v1:.6f} vs {v2:.6f})."
        )
    return lines, summary


def cell_spread_table(clean):
    cells = read_cells()
    order = {r["name"]: i for i, r in enumerate(REVISIONS)}
    groups = {}
    for d in clean:
        groups.setdefault((d["_rev"], d["cell"]), []).append(d)
    lines = [
        "| Revision | Cell | Runs | Arm spread % [min, max] | Largest arm spread % |",
        "| --- | --- | --- | ---: | ---: |",
    ]
    for rev in REVISIONS:
        for cell in cells:
            items = groups.get((rev["name"], cell), [])
            if not items:
                continue
            if len(items) < 2:
                lines.append(
                    f"| `{rev['sha']}` | `{cell}` | one run | — | — |"
                )
                continue
            spreads = []
            for arm in ARMS:
                vals = [d["arms"][arm]["median_ns"] for d in items]
                lo, hi = min(vals), max(vals)
                spread = 0.0 if lo == 0 else (hi - lo) / lo * 100.0
                spreads.append((spread, arm))
            lo_s = min(x[0] for x in spreads)
            hi_s, hi_arm = max(spreads, key=lambda x: x[0])
            lines.append(
                f"| `{rev['sha']}` | `{cell}` | {len(items)} | "
                f"{lo_s:.1f}–{hi_s:.1f} | {hi_s:.1f} ({hi_arm}) |"
            )
    return lines


def main():
    clean, refused, missing = collect_rows()
    order = {r["name"]: i for i, r in enumerate(REVISIONS)}
    clean.sort(key=lambda d: (order[d["_rev"]], read_cells().index(d["cell"]), d["_run"], int(d["job_id"])))
    print("=== GATE CHECKS ===")
    for d in clean:
        m = d["measured_mhz"]
        print(
            f"{d['_rev']:16s} {d['cell']:14s} job={d['job_id']} run={d['_run']} "
            f"mhz={m['median']:.3f} [{m['min']:.3f},{m['max']:.3f}] "
            f"pre_busy={d['_pre_idle']:.2f}% post_busy={d['_post_idle']:.2f}%"
            + (" post=excluded" if d.get("_post_excluded") else "")
        )
    print("\n=== REFUSED / MISSING ===")
    for rev, cell, job_id, err, log_path in refused:
        print(f"REFUSED {rev['name']} {cell} job={job_id}: {err} ({log_path.name})")
    for rev_name, cell in missing:
        print(f"MISSING clean row: {rev_name} {cell}")
    print("\n=== VALUES (ns/element, one row per clean run) ===")
    print("\n".join(values_table(clean)))
    spread_lines, spread_summary = spread_table(clean)
    print("\n=== RUN-TO-RUN SPREAD (cells with two clean runs) ===")
    print("\n".join(spread_lines))
    print("\n=== RUN-TO-RUN SPREAD SUMMARY (one row per revision/cell) ===")
    print("\n".join(cell_spread_table(clean)))
    if spread_summary:
        print("\n" + spread_summary)
    if missing:
        print(f"\nMISSING {len(missing)} clean revision/cell combinations", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
