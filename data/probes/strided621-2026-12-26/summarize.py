#!/usr/bin/env python3
"""Validate and summarize the strided-rs#621 EVO-X2 memory-bound probe."""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
LOGS_DIR = HERE / "logs"
REPORT_MD = HERE / "REPORT.md"

TAGS = [
    ("ec043fe6", "ec043fe6cc17ddce0fa8602d9e9c7be314b372b6"),
    ("7cf0f8c", "7cf0f8cc9c1135e7c350405c91f467d86039ec31"),
]
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
FREQ_FLOOR_MHZ = 2850.0

CELL_ORDER = [
    "f64_512x512_T",
    "c64_512x512_T",
    "f64_1024x1024_T",
    "f64_2048x2048_T",
    "f64_3d_256_201",
    "f64_3d_256_102",
    "f64_6d_rotation",
    "f64_20d_reverse",
    "f64_24d_scattered",
    "f64_24d_contiguous",
]
ARM_ORDER = ["contig", "naive", "strided"]

TSV_HEADER = [
    "strided_rs_sha",
    "host",
    "nproc_all",
    "measured_mhz_median",
    "measured_mhz_min",
    "measured_mhz_max",
    "threads",
    "job_id",
    "cell",
    "dtype",
    "shape",
    "perm",
    "src_layout",
    "elements",
    "contig_ns",
    "naive_ns",
    "strided_ns",
    "strided_over_naive",
    "strided_over_contig",
    "naive_over_contig",
]


def parse_log(path: Path) -> dict:
    txt = path.read_text(encoding="utf-8")
    pre = re.search(
        r"idle_check\(pre\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%", txt
    )
    post = re.search(
        r"idle_check\(post\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%", txt
    )
    freq = re.search(r"freq_check: min_mhz=([0-9.]+) floor=([0-9.]+)", txt)
    clean = (
        "CELL_OK" in txt
        and "power_check(pre): OK" in txt
        and "power_check(post): OK" in txt
        and pre is not None
        and post is not None
        and float(pre.group(2)) <= 5.0
        and float(post.group(2)) <= 5.0
        and freq is not None
        and float(freq.group(1)) >= FREQ_FLOOR_MHZ
    )
    reasons = []
    if "FREQ_REFUSED" in txt:
        reasons.append("frequency floor refused")
    if pre is None or float(pre.group(2)) > 5.0:
        reasons.append("idle_check(pre) refused")
    if post is None or float(post.group(2)) > 5.0:
        reasons.append("idle_check(post) refused")
    if "power_check(pre): OK" not in txt:
        reasons.append("power_check(pre) refused")
    if "power_check(post): OK" not in txt and (post is not None and float(post.group(2)) <= 5.0):
        reasons.append("power_check(post) refused")
    return {
        "text": txt,
        "clean": clean,
        "reasons": reasons,
        "pre_busy": float(pre.group(2)) if pre else None,
        "post_busy": float(post.group(2)) if post else None,
        "pre_cpu": int(pre.group(1)) if pre else None,
        "post_cpu": int(post.group(1)) if post else None,
        "freq_min": float(freq.group(1)) if freq else None,
    }


def verify_tsv_and_json(d: dict, tpath: Path) -> None:
    with tpath.open(newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f, delimiter="\t"))
    assert len(reader) == 2, f"{tpath}: expected 2 rows, got {len(reader)}"
    assert reader[0] == TSV_HEADER, f"{tpath}: header mismatch"
    tsv = dict(zip(reader[0], reader[1]))
    assert tsv["strided_rs_sha"] == d["strided_rs_sha"]
    assert tsv["host"] == d["host"]
    assert tsv["nproc_all"] == str(d["nproc_all"])
    assert tsv["threads"] == str(d["threads"]) == "1"
    assert tsv["job_id"] == str(d["job_id"])
    assert tsv["cell"] == d["cell"]
    assert tsv["dtype"] == d["dtype"]
    assert tsv["shape"] == ",".join(str(x) for x in d["shape"])
    assert tsv["perm"] == ",".join(str(x) for x in d["perm"])
    assert int(tsv["elements"]) == d["elements"]
    assert abs(float(tsv["measured_mhz_median"]) - d["measured_mhz"]["median"]) < 1e-6
    assert abs(float(tsv["measured_mhz_min"]) - d["measured_mhz"]["min"]) < 1e-6
    assert abs(float(tsv["measured_mhz_max"]) - d["measured_mhz"]["max"]) < 1e-6
    for arm in ARM_ORDER:
        assert abs(float(tsv[f"{arm}_ns"]) - d["arms"][arm]["median_ns"]) < 1e-6
    for rname in ("strided_over_naive", "strided_over_contig", "naive_over_contig"):
        assert abs(float(tsv[rname]) - round(d["ratios"][rname], 4)) < 1e-4


def load_all() -> tuple[list[dict], list[dict]]:
    clean_rows = []
    refused = []
    seen_shas = set()
    for tag, sha in TAGS:
        for cell in CELL_ORDER:
            matches = sorted(RESULTS_DIR.glob(f"{tag}.{cell}.job*.json"))
            if not matches:
                raise RuntimeError(f"missing result JSON for {tag} {cell}")
            clean_for_cell = []
            for jpath in matches:
                with jpath.open(encoding="utf-8") as f:
                    d = json.load(f)
                job_id = str(d["job_id"])
                lpath = LOGS_DIR / f"{tag}.{cell}.{job_id}.log"
                if not lpath.exists():
                    raise RuntimeError(f"missing log {lpath}")
                log = parse_log(lpath)
                d["_tag"] = tag
                d["_log"] = log
                d["_json_path"] = jpath
                if not log["clean"]:
                    refused.append(d)
                    continue
                assert HEX40_RE.match(d["strided_rs_sha"]), f"{jpath}: bad sha"
                assert d["strided_rs_sha"] == sha, f"{jpath}: sha mismatch"
                seen_shas.add(d["strided_rs_sha"])
                assert d["host"] == "EVO-X2"
                assert str(d["nproc_all"]) == "16"
                assert d["threads"] == 1
                assert d["reps"] == 11 and d["min_block_ms"] == 100
                assert len(d["shape"]) == len(d["perm"])
                elems = 1
                for x in d["shape"]:
                    elems *= x
                assert elems == d["elements"], f"{jpath}: elements mismatch"
                all_khz = []
                all_block_ms = []
                for arm in ARM_ORDER:
                    a = d["arms"][arm]
                    assert len(a["samples_ns"]) == 11
                    assert len(a["samples_khz"]) == 11
                    s_ns = sorted(a["samples_ns"])
                    assert abs(a["median_ns"] - s_ns[len(s_ns) // 2]) < 1e-9
                    assert abs(a["min_ns"] - s_ns[0]) < 1e-9
                    assert abs(a["max_ns"] - s_ns[-1]) < 1e-9
                    all_khz.extend(a["samples_khz"])
                    for s in a["samples_ns"]:
                        all_block_ms.append(a["calls"] * d["elements"] * s / 1e6)
                assert len(all_khz) == 33
                sorted_khz = sorted(all_khz)
                mhz = d["measured_mhz"]
                assert mhz["samples"] == 33
                assert abs(mhz["median"] - sorted_khz[len(sorted_khz) // 2] / 1000.0) < 1e-6
                assert abs(mhz["min"] - sorted_khz[0] / 1000.0) < 1e-6
                assert abs(mhz["max"] - sorted_khz[-1] / 1000.0) < 1e-6
                d["_block_ms"] = (min(all_block_ms), statistics.median(all_block_ms), max(all_block_ms))
                for num, den, key in (
                    ("strided", "naive", "strided_over_naive"),
                    ("strided", "contig", "strided_over_contig"),
                    ("naive", "contig", "naive_over_contig"),
                ):
                    exp = d["arms"][num]["median_ns"] / d["arms"][den]["median_ns"]
                    tol = abs(exp) * 1e-5 + 2e-5
                    assert abs(d["ratios"][key] - exp) <= tol
                tpath = jpath.with_suffix(".tsv")
                assert tpath.exists(), f"missing {tpath}"
                verify_tsv_and_json(d, tpath)
                clean_for_cell.append(d)
            if len(clean_for_cell) != 1:
                raise RuntimeError(
                    f"{tag} {cell}: expected 1 clean row, found {len(clean_for_cell)}"
                )
            clean_rows.append(clean_for_cell[0])
    assert seen_shas == {sha for _, sha in TAGS}
    return clean_rows, refused


def row_map(rows: list[dict]) -> dict[tuple[str, str], dict]:
    return {(d["_tag"], d["cell"]): d for d in rows}


def verdict_vs_naive(ratio: float) -> str:
    if ratio <= 0.95:
        return "faster than naive (>5%)"
    if ratio <= 1.05:
        return "tie (within 5%)"
    return "slower than naive (>5%)"


def fmt_vals_table(rows: list[dict], tag: str) -> list[str]:
    sha = dict(TAGS)[tag]
    lines = [
        "| Revision | Host | nproc | Measured MHz median [min,max] | Threads | Job | Cell | shape | perm "
        "| contig ns | naive ns | strided ns | strided/naive | strided/contig |",
        "|---|---|---:|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for cell in CELL_ORDER:
        d = next(r for r in rows if r["_tag"] == tag and r["cell"] == cell)
        a = d["arms"]
        m = d["measured_mhz"]
        lines.append(
            f"| `{sha}` | {d['host']} | {d['nproc_all']} | "
            f"{m['median']:.1f} [{m['min']:.1f},{m['max']:.1f}] | {d['threads']} | {d['job_id']} | `{cell}` | "
            f"`{','.join(map(str, d['shape']))}` | `{','.join(map(str, d['perm']))}` | "
            f"{a['contig']['median_ns']:.6f} | {a['naive']['median_ns']:.6f} | "
            f"{a['strided']['median_ns']:.6f} | {d['ratios']['strided_over_naive']:.4f} | "
            f"{d['ratios']['strided_over_contig']:.4f} |"
        )
    return lines


def fmt_compare_table(rows: list[dict]) -> list[str]:
    rmap = row_map(rows)
    cand_sha = dict(TAGS)["ec043fe6"]
    base_sha = dict(TAGS)["7cf0f8c"]
    lines = [
        "| Cell | shape | perm | Threads | Host | nproc | MHz cand [min,max] | MHz base [min,max] | Jobs cand/base "
        "| strided cand | strided base | cand/base | naive | cand/naive | vs naive | vs baseline |",
        "|---|---|---|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for cell in CELL_ORDER:
        c = rmap[("ec043fe6", cell)]
        b = rmap[("7cf0f8c", cell)]
        cm = c["measured_mhz"]
        bm = b["measured_mhz"]
        ratio_base = c["arms"]["strided"]["median_ns"] / b["arms"]["strided"]["median_ns"]
        ratio_naive = c["ratios"]["strided_over_naive"]
        if ratio_base <= 1.0:
            vs_base = "not worse"
        elif ratio_base <= 1.05:
            vs_base = "within 5% (raw >1.0)"
        else:
            vs_base = "WORSE (>5%)"
        lines.append(
            f"| `{cell}` | `{','.join(map(str, c['shape']))}` | `{','.join(map(str, c['perm']))}` | "
            f"{c['threads']} | {c['host']} | {c['nproc_all']} | "
            f"{cm['median']:.1f} [{cm['min']:.1f},{cm['max']:.1f}] | "
            f"{bm['median']:.1f} [{bm['min']:.1f},{bm['max']:.1f}] | "
            f"{c['job_id']}/{b['job_id']} | {c['arms']['strided']['median_ns']:.6f} | "
            f"{b['arms']['strided']['median_ns']:.6f} | {ratio_base:.4f} | "
            f"{c['arms']['naive']['median_ns']:.6f} | {ratio_naive:.4f} | "
            f"{verdict_vs_naive(ratio_naive)} | {vs_base} ({ratio_base:.4f}x) |"
        )
    return lines


def fmt_refused_table(refused: list[dict]) -> list[str]:
    lines = [
        "| Tag | Revision | Host | nproc | Threads | Job | Cell | Status | pre-idle | post-idle | freq min MHz |",
        "|---|---|---|---:|---:|---:|---|---|---|---:|---:|",
    ]
    for d in sorted(refused, key=lambda x: (x["_tag"], x["cell"], int(x["job_id"]))):
        log = d["_log"]
        status = "; ".join(log["reasons"]) or "refused"
        pre = f"cpu{log['pre_cpu']} {log['pre_busy']:.2f}%" if log["pre_busy"] is not None else "-"
        post = f"cpu{log['post_cpu']} {log['post_busy']:.2f}%" if log["post_busy"] is not None else "-"
        freq = f"{log['freq_min']:.3f}" if log["freq_min"] is not None else "-"
        lines.append(
            f"| {d['_tag']} | `{d['strided_rs_sha']}` | {d['host']} | {d['nproc_all']} | {d['threads']} | "
            f"{d['job_id']} | `{d['cell']}` | {status} | {pre} | {post} | {freq} |"
        )
    return lines


def verify_report(blocks: list[list[str]]) -> None:
    txt = REPORT_MD.read_text(encoding="utf-8")
    for block in blocks:
        s = "\n".join(block)
        if s not in txt:
            raise RuntimeError(f"{REPORT_MD}: table does not match summarize.py output:\n{s[:300]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-check-report", action="store_true")
    args = ap.parse_args()
    rows, refused = load_all()

    print("=== GATE CHECKS ===")
    for d in rows:
        m = d["measured_mhz"]
        b = d["_block_ms"]
        print(
            f"{d['_tag']} {d['cell']:18s} job={d['job_id']} host={d['host']} nproc={d['nproc_all']} "
            f"threads={d['threads']} mhz={m['median']:.3f} [{m['min']:.3f},{m['max']:.3f}] "
            f"block_ms=[{b[0]:.1f},{b[1]:.1f},{b[2]:.1f}] "
            f"pre_busy={d['_log']['pre_busy']:.2f}% post_busy={d['_log']['post_busy']:.2f}%"
        )
    print(f"\nClean rows: {len(rows)}; refused rows: {len(refused)}")

    cand_table = fmt_vals_table(rows, "ec043fe6")
    base_table = fmt_vals_table(rows, "7cf0f8c")
    cmp_table = fmt_compare_table(rows)
    ref_table = fmt_refused_table(refused)

    print("\n=== CANDIDATE ec043fe6 VALUES (ns/element) ===")
    print("\n".join(cand_table))
    print("\n=== BASELINE 7cf0f8c VALUES (ns/element) ===")
    print("\n".join(base_table))
    print("\n=== COMPARISON AND ACCEPTANCE ===")
    print("\n".join(cmp_table))
    print("\n=== REFUSED ===")
    print("\n".join(ref_table))

    if not args.no_check_report:
        verify_report([cand_table, base_table, cmp_table, ref_table])
        print(f"\nREPORT_CHECK_OK: {REPORT_MD.name} tables verified.")


if __name__ == "__main__":
    main()
