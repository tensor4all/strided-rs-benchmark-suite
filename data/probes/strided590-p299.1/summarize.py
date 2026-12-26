#!/usr/bin/env python3
"""Validate and summarize the strided-rs#590 EVO-X2 probe at main 026c43ff."""

import csv
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results" / "main-026c43ff"
LOGS_DIR = HERE / "logs"
CELLS_FILE = HERE / "cells.txt"
JOBS_FILE = HERE / "jobs.tsv"

EXPECTED_SHA = "026c43ff45cdbd164227b5f9ed72948842a8363f"
REV_TAG = "main-026c43ff"
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")

ARMS = [
    "zipT",
    "zip",
    "naiveZipT",
    "copyT",
    "copy",
    "naiveCopyT",
    "uninitT",
    "uninit",
]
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
    with JOBS_FILE.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_rows():
    cells = read_cells()
    jobs = read_jobs()
    cell_jobs = {r["cell"]: r for r in jobs if r["role"] == "cell"}
    assert set(cell_jobs) == set(cells), "jobs.tsv cell set != cells.txt"

    rows = []
    for cell in cells:
        job_id = cell_jobs[cell]["job_id"]
        tsv_path = RESULTS_DIR / f"{cell}.job{job_id}.tsv"
        json_path = RESULTS_DIR / f"{cell}.job{job_id}.json"
        log_path = LOGS_DIR / f"{REV_TAG}.{cell}.{job_id}.log"
        assert tsv_path.is_file(), f"missing {tsv_path}"
        assert json_path.is_file(), f"missing {json_path}"
        assert log_path.is_file(), f"missing {log_path}"

        with json_path.open(encoding="utf-8") as f:
            d = json.load(f)
        assert d["strided_rs_sha"] == EXPECTED_SHA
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
        assert abs(d["measured_mhz"]["median"] - statistics.median(s_khz) / 1000.0) < 1e-9
        assert abs(d["measured_mhz"]["min"] - s_khz[0] / 1000.0) < 1e-9
        assert abs(d["measured_mhz"]["max"] - s_khz[-1] / 1000.0) < 1e-9
        for rname, num_arm, den_arm in RATIOS:
            expected = d["arms"][num_arm]["median_ns"] / d["arms"][den_arm]["median_ns"]
            assert abs(d["ratios"][rname] - expected) < 1e-5, f"{cell}: {rname}"

        with tsv_path.open(newline="", encoding="utf-8") as f:
            reader = list(csv.reader(f, delimiter="\t"))
        assert len(reader) == 2
        tsv = dict(zip(reader[0], reader[1]))
        assert tsv["strided_rs_sha"] == EXPECTED_SHA
        assert tsv["host"] == "EVO-X2"
        assert tsv["nproc_all"] == "16"
        assert tsv["job_id"] == job_id
        assert tsv["cell"] == cell
        for arm_name in ARMS:
            assert abs(float(tsv[f"{arm_name}_ns"]) - d["arms"][arm_name]["median_ns"]) < 1e-9
        assert abs(float(tsv["measured_mhz_median"]) - d["measured_mhz"]["median"]) < 1e-9

        log_txt = log_path.read_text(encoding="utf-8")
        assert "CELL_OK" in log_txt, f"{cell}: missing CELL_OK"
        assert "power_check(pre): OK" in log_txt
        assert "power_check(post): OK" in log_txt
        assert "governor=performance boost=0 max_freq=3000000" in log_txt
        pre = re.search(r"idle_check\(pre\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%", log_txt)
        post = re.search(
            r"idle_check\(post\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%(.*)",
            log_txt,
        )
        assert pre and float(pre.group(2)) <= 5.0, f"{cell}: pre idle failed"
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
        else:
            assert float(post.group(2)) <= 5.0, f"{cell}: post idle failed"
        if "post_window" in d:
            pw = d["post_window"]
            assert pw["post"] in ("ok", "excluded"), f"{cell}: invalid post verdict"
            if pw["post"] == "excluded":
                assert str(pw.get("neighbour_job_id") or "").strip(), (
                    f"{cell}: post_window excluded missing neighbour_job_id"
                )
                assert "own_pid_tree_cpu_pct" in pw, (
                    f"{cell}: post_window excluded missing own_pid_tree_cpu_pct"
                )
        assert "new affinity list: 8" in log_txt

        d["_pre_idle"] = float(pre.group(2))
        d["_post_idle"] = float(post.group(2))
        rows.append(d)
    return rows


def values_table(rows):
    lines = [
        "| Revision | Host | nproc | Measured MHz median [min, max] | Job | Cell | zipT | zip | naiveZipT | copyT | copy | naiveCopyT | uninitT | uninit |",
        "| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in rows:
        a = d["arms"]
        m = d["measured_mhz"]
        lines.append(
            f"| `{d['strided_rs_sha']}` | {d['host']} | {d['nproc_all']} | "
            f"{m['median']:.3f} [{m['min']:.3f}, {m['max']:.3f}] | {d['job_id']} | `{d['cell']}` | "
            + " | ".join(f"{a[arm]['median_ns']:.6f}" for arm in ARMS)
            + " |"
        )
    return lines


def ratios_table(rows):
    lines = [
        "| Revision | Host | nproc | Job | Cell | zipT/zip | zipT/naiveZipT | copyT/copy | copyT/naiveCopyT | uninitT/copy | uninitT/uninit |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for d in rows:
        r = d["ratios"]
        lines.append(
            f"| `{d['strided_rs_sha']}` | {d['host']} | {d['nproc_all']} | {d['job_id']} | `{d['cell']}` | "
            f"{r['zipT_over_zip']:.3f} | {r['zipT_over_naiveZipT']:.3f} | "
            f"{r['copyT_over_copy']:.3f} | {r['copyT_over_naiveCopyT']:.3f} | "
            f"{r['uninitT_over_copy']:.3f} | {r['uninitT_over_uninit']:.3f} |"
        )
    return lines


def main():
    rows = load_rows()
    print("=== GATE CHECKS ===")
    for d in rows:
        m = d["measured_mhz"]
        print(
            f"{d['cell']:14s} job={d['job_id']} sha={d['strided_rs_sha']} host={d['host']} "
            f"nproc={d['nproc_all']} mhz={m['median']:.3f} [{m['min']:.3f},{m['max']:.3f}] "
            f"pre_busy={d['_pre_idle']:.2f}% post_busy={d['_post_idle']:.2f}%"
        )

    print("\n=== VALUES (ns/element) ===")
    print("\n".join(values_table(rows)))
    print("\n=== RATIOS ===")
    print("\n".join(ratios_table(rows)))

    print("\n=== #590 TARGET CHECKS ===")
    for d in rows:
        n = d["n"]
        r = d["ratios"]
        if n <= 4:
            checks = [
                ("zipT/zip<=2", r["zipT_over_zip"] <= 2.0),
                ("copyT/copy<=2", r["copyT_over_copy"] <= 2.0),
                ("zipT<=naiveZipT", r["zipT_over_naiveZipT"] <= 1.0),
                ("copyT<=naiveCopyT", r["copyT_over_naiveCopyT"] <= 1.0),
            ]
        else:
            checks = [
                ("zipT<=naiveZipT", r["zipT_over_naiveZipT"] <= 1.0),
                ("copyT<=naiveCopyT", r["copyT_over_naiveCopyT"] <= 1.0),
            ]
        failed = [name for name, ok in checks if not ok]
        status = "PASS" if not failed else "FAIL(" + ",".join(failed) + ")"
        print(f"{d['cell']:14s} {status}")


if __name__ == "__main__":
    main()
