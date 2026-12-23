#!/usr/bin/env python3
"""Validate and summarize the strided-rs#590 pre-fix EVO-X2 probe results."""

from pathlib import Path
import json
import re

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
LOGS_DIR = HERE / "logs"

CELL_ORDER = [
    "f64_2x2x4096",
    "c64_2x2x4096",
    "f64_2x2x16384",
    "c64_2x2x16384",
    "f64_3x3x4096",
    "c64_3x3x4096",
    "f64_3x3x16384",
    "c64_3x3x16384",
    "f64_4x4x4096",
    "c64_4x4x4096",
    "f64_4x4x16384",
    "c64_4x4x16384",
    "f64_8x8x4096",
    "c64_8x8x4096",
    "f64_8x8x16384",
    "c64_8x8x16384",
]


def load_rows():
    rows = []
    for cell in CELL_ORDER:
        matches = sorted(RESULTS_DIR.glob(f"{cell}.job*.json"))
        if len(matches) != 1:
            raise RuntimeError(f"expected 1 JSON for {cell}, found {matches}")
        with matches[0].open() as f:
            d = json.load(f)
        job_id = d["job_id"]
        lpath = LOGS_DIR / f"{cell}.{job_id}.log"
        log_txt = lpath.read_text()
        pre_idle = re.search(
            r"idle_check\(pre\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%", log_txt
        )
        post_idle = re.search(
            r"idle_check\(post\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%", log_txt
        )
        assert "power_check(pre): OK" in log_txt, f"missing pre power ok in {cell}"
        assert "power_check(post): OK" in log_txt, f"missing post power ok in {cell}"
        assert "CELL_OK" in log_txt, f"missing CELL_OK in {cell}"
        d["_pre_idle"] = float(pre_idle.group(2)) if pre_idle else None
        d["_post_idle"] = float(post_idle.group(2)) if post_idle else None
        rows.append(d)
    return rows


def main():
    rows = load_rows()

    print("=== GATE CHECKS ===")
    for d in rows:
        mhz = d["measured_mhz"]
        print(
            f"{d['cell']:14s} job={d['job_id']} rev={d['strided_rs_sha']} host={d['host']} "
            f"nproc={d['nproc_all']} mhz={mhz['median']:.3f} [{mhz['min']:.3f},{mhz['max']:.3f}] "
            f"pre_busy={d['_pre_idle']:.2f}% post_busy={d['_post_idle']:.2f}%"
        )

    print("\n=== VALUES TABLE (ns/element) ===")
    print(
        "| Revision | Host | nproc | Measured MHz (med [min,max]) | Job | Cell "
        "| zipT | zip | naiveZipT | copyT | copy | naiveCopyT | uninitT | uninit |"
    )
    print("|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for d in rows:
        a = d["arms"]
        m = d["measured_mhz"]
        print(
            f"| `{d['strided_rs_sha']}` | {d['host']} | {d['nproc_all']} | "
            f"{m['median']:.1f} [{m['min']:.1f},{m['max']:.1f}] | {d['job_id']} | `{d['cell']}` | "
            f"{a['zipT']['median_ns']:.3f} | {a['zip']['median_ns']:.3f} | {a['naiveZipT']['median_ns']:.3f} | "
            f"{a['copyT']['median_ns']:.3f} | {a['copy']['median_ns']:.3f} | {a['naiveCopyT']['median_ns']:.3f} | "
            f"{a['uninitT']['median_ns']:.3f} | {a['uninit']['median_ns']:.3f} |"
        )

    print("\n=== RATIOS TABLE ===")
    print(
        "| Revision | Host | nproc | Measured MHz (med [min,max]) | Job | Cell "
        "| zipT/zip | zipT/naiveZipT | copyT/copy | copyT/naiveCopyT "
        "| uninitT/copy | uninitT/uninit | uninitT/naiveCopyT |"
    )
    print("|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for d in rows:
        r = d["ratios"]
        m = d["measured_mhz"]
        print(
            f"| `{d['strided_rs_sha']}` | {d['host']} | {d['nproc_all']} | "
            f"{m['median']:.1f} [{m['min']:.1f},{m['max']:.1f}] | {d['job_id']} | `{d['cell']}` | "
            f"{r['zipT_over_zip']:.2f}x | {r['zipT_over_naiveZipT']:.2f}x | "
            f"{r['copyT_over_copy']:.2f}x | {r['copyT_over_naiveCopyT']:.2f}x | "
            f"{r['uninitT_over_copy']:.2f}x | {r['uninitT_over_uninit']:.2f}x | {r['uninitT_over_naiveCopyT']:.2f}x |"
        )


if __name__ == "__main__":
    main()
