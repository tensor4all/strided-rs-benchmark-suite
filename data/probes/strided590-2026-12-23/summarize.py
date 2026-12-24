#!/usr/bin/env python3
"""Validate and summarize the strided-rs#590 pre-fix EVO-X2 probe results."""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
LOGS_DIR = HERE / "logs"
SLURM_DIR = HERE / "slurm"
REPORT_MD = HERE / "REPORT.md"

BUILD_JOB_ID = "1704"
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")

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

ARM_ORDER = [
    "zipT",
    "zip",
    "naiveZipT",
    "copyT",
    "copy",
    "naiveCopyT",
    "uninitT",
    "uninit",
]

RATIO_SPECS = [
    ("zipT_over_zip", "zipT", "zip"),
    ("zipT_over_naiveZipT", "zipT", "naiveZipT"),
    ("copyT_over_copy", "copyT", "copy"),
    ("copyT_over_naiveCopyT", "copyT", "naiveCopyT"),
    ("uninitT_over_copy", "uninitT", "copy"),
    ("uninitT_over_uninit", "uninitT", "uninit"),
    ("uninitT_over_naiveCopyT", "uninitT", "naiveCopyT"),
]

TSV_HEADER = [
    "strided_rs_sha",
    "suite_sha",
    "host",
    "measured_mhz_median",
    "measured_mhz_min",
    "measured_mhz_max",
    "nproc_all",
    "job_id",
    "cell",
    "dtype",
    "n",
    "batch",
    "elements",
    "zipT_ns",
    "zip_ns",
    "naiveZipT_ns",
    "copyT_ns",
    "copy_ns",
    "naiveCopyT_ns",
    "uninitT_ns",
    "uninit_ns",
    "zipT_over_zip",
    "zipT_over_naiveZipT",
    "copyT_over_copy",
    "copyT_over_naiveCopyT",
    "uninitT_over_copy",
    "uninitT_over_uninit",
    "uninitT_over_naiveCopyT",
]


def parse_scontrol_jobs(path: Path) -> dict[str, dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    blocks = [b.strip() for b in text.strip().split("\n\n") if b.strip()]
    jobs: dict[str, dict[str, str]] = {}
    for block in blocks:
        fields = {}
        for key in (
            "JobId",
            "JobName",
            "JobState",
            "ExitCode",
            "Partition",
            "NodeList",
            "NumNodes",
            "NumCPUs",
            "CPU_IDs",
            "OverSubscribe",
            "StartTime",
            "EndTime",
        ):
            m = re.search(rf"\b{key}=(\S+)", block)
            if not m:
                raise RuntimeError(f"{path}: missing {key} in scontrol block")
            fields[key] = m.group(1)
        jobs[fields["JobId"]] = fields
    return jobs


def verify_slurm_evidence(rows: list[dict]) -> None:
    part_path = SLURM_DIR / "scontrol_partition_perf.txt"
    part_txt = part_path.read_text(encoding="utf-8")
    assert "PartitionName=perf" in part_txt, f"{part_path}: missing PartitionName=perf"
    assert "OverSubscribe=EXCLUSIVE" in part_txt, f"{part_path}: perf partition not EXCLUSIVE"
    assert "Nodes=EVO-X2" in part_txt, f"{part_path}: unexpected node list"
    assert "TotalCPUs=16 TotalNodes=1" in part_txt, f"{part_path}: unexpected node size"

    for sbatch_name in ("build.sbatch", "run_cell.sbatch"):
        sb_txt = (SLURM_DIR / sbatch_name).read_text(encoding="utf-8")
        assert "#SBATCH --exclusive" in sb_txt, f"{sbatch_name}: missing --exclusive"
        assert "#SBATCH --partition=perf" in sb_txt, f"{sbatch_name}: missing --partition=perf"

    jobs = parse_scontrol_jobs(SLURM_DIR / "scontrol_jobs.txt")
    expected_jobs = {BUILD_JOB_ID: "strided590-build"}
    for d in rows:
        expected_jobs[d["job_id"]] = f"strided590-{d['cell']}"

    if set(jobs.keys()) != set(expected_jobs.keys()):
        raise RuntimeError(
            f"scontrol_jobs.txt job set mismatch: got {sorted(jobs.keys())}, "
            f"expected {sorted(expected_jobs.keys())}"
        )

    intervals = []
    for jid, jname in expected_jobs.items():
        rec = jobs[jid]
        assert rec["JobName"] == jname, f"job {jid}: name {rec['JobName']} != {jname}"
        assert rec["Partition"] == "perf", f"job {jid}: partition {rec['Partition']} != perf"
        assert rec["NodeList"] == "EVO-X2", f"job {jid}: node {rec['NodeList']} != EVO-X2"
        assert rec["NumNodes"] == "1", f"job {jid}: NumNodes {rec['NumNodes']} != 1"
        assert rec["NumCPUs"] == "16", f"job {jid}: NumCPUs {rec['NumCPUs']} != 16"
        assert rec["CPU_IDs"] == "0-15", f"job {jid}: CPU_IDs {rec['CPU_IDs']} != 0-15"
        assert rec["OverSubscribe"] == "NO", f"job {jid}: OverSubscribe {rec['OverSubscribe']} != NO"
        assert rec["JobState"] == "COMPLETED", f"job {jid}: JobState {rec['JobState']} != COMPLETED"
        assert rec["ExitCode"] == "0:0", f"job {jid}: ExitCode {rec['ExitCode']} != 0:0"
        intervals.append((rec["StartTime"], rec["EndTime"], jid))

    intervals.sort()
    for prev, curr in zip(intervals, intervals[1:]):
        if prev[1] > curr[0]:
            raise RuntimeError(f"overlapping Slurm jobs: {prev} vs {curr}")

    jobcomp_lines = [
        line.strip()
        for line in (SLURM_DIR / "jobcomp.log").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(jobcomp_lines) == len(expected_jobs), (
        f"jobcomp.log has {len(jobcomp_lines)} lines, expected {len(expected_jobs)}"
    )
    seen_jobcomp = set()
    for line in jobcomp_lines:
        jid = re.search(r"\bJobId=(\d+)\b", line).group(1)
        assert jid in expected_jobs, f"unexpected job {jid} in jobcomp.log"
        assert "JobState=COMPLETED" in line and "Partition=perf" in line, (
            f"jobcomp.log record failed check: {line}"
        )
        assert "NodeCnt=1 ProcCnt=16" in line and "ExitCode=0:0" in line, (
            f"jobcomp.log allocation failed check: {line}"
        )
        seen_jobcomp.add(jid)
    assert seen_jobcomp == set(expected_jobs.keys())


def verify_tsv_and_log(d: dict, sorted_khz: list[int], lpath: Path, tpath: Path) -> None:
    with tpath.open(newline="", encoding="utf-8") as f:
        reader = list(csv.reader(f, delimiter="\t"))
    assert len(reader) == 2, f"{tpath}: expected 2 rows, got {len(reader)}"
    assert reader[0] == TSV_HEADER, f"{tpath}: header mismatch {reader[0]}"
    tsv = dict(zip(reader[0], reader[1]))

    assert tsv["strided_rs_sha"] == d["strided_rs_sha"]
    assert tsv["suite_sha"] == d["suite_sha"]
    assert tsv["host"] == d["host"]
    assert tsv["nproc_all"] == str(d["nproc_all"])
    assert tsv["job_id"] == str(d["job_id"])
    assert tsv["cell"] == d["cell"]
    assert tsv["dtype"] == d["dtype"]
    assert int(tsv["n"]) == d["n"]
    assert int(tsv["batch"]) == d["batch"]
    assert int(tsv["elements"]) == d["elements"]
    assert abs(float(tsv["measured_mhz_median"]) - d["measured_mhz"]["median"]) < 1e-9
    assert abs(float(tsv["measured_mhz_min"]) - d["measured_mhz"]["min"]) < 1e-9
    assert abs(float(tsv["measured_mhz_max"]) - d["measured_mhz"]["max"]) < 1e-9
    for arm in ARM_ORDER:
        assert abs(float(tsv[f"{arm}_ns"]) - d["arms"][arm]["median_ns"]) < 1e-9
    for rname, _, _ in RATIO_SPECS:
        assert abs(float(tsv[rname]) - round(d["ratios"][rname], 4)) < 1e-4

    # Cross-check raw unmodified Slurm stdout log
    log_lines = lpath.read_text(encoding="utf-8").splitlines()
    raw_hdr_idx = None
    for i, line in enumerate(log_lines):
        if line.startswith("strided_rs_sha\thost\tmeasured_mhz_median\t"):
            raw_hdr_idx = i
            break
    assert raw_hdr_idx is not None and raw_hdr_idx + 1 < len(log_lines), (
        f"{lpath}: missing embedded raw TSV output"
    )
    raw_tsv = dict(
        zip(log_lines[raw_hdr_idx].split("\t"), log_lines[raw_hdr_idx + 1].split("\t"))
    )
    assert raw_tsv["strided_rs_sha"] == d["strided_rs_sha"]
    assert raw_tsv["cell"] == d["cell"]
    assert raw_tsv["job_id"] == d["job_id"]
    # Original harness stdout emitted upper median sorted[n // 2] = sorted[44]
    expected_upper_mhz = sorted_khz[len(sorted_khz) // 2] / 1000.0
    assert abs(float(raw_tsv["measured_mhz_median"]) - expected_upper_mhz) < 1e-6, (
        f"{lpath}: raw log upper median mismatch"
    )
    assert abs(float(raw_tsv["measured_mhz_min"]) - d["measured_mhz"]["min"]) < 1e-6
    assert abs(float(raw_tsv["measured_mhz_max"]) - d["measured_mhz"]["max"]) < 1e-6
    for arm in ARM_ORDER:
        assert abs(float(raw_tsv[f"{arm}_ns"]) - d["arms"][arm]["median_ns"]) < 1e-9
    for rname, _, _ in RATIO_SPECS:
        assert abs(float(raw_tsv[rname]) - round(d["ratios"][rname], 4)) < 1e-4


def load_rows() -> list[dict]:
    rows = []
    seen_strided_shas = set()
    seen_suite_shas = set()

    for cell in CELL_ORDER:
        matches = sorted(RESULTS_DIR.glob(f"{cell}.job*.json"))
        if len(matches) != 1:
            raise RuntimeError(f"expected 1 JSON for {cell}, found {matches}")
        jpath = matches[0]
        with jpath.open(encoding="utf-8") as f:
            d = json.load(f)

        assert HEX40_RE.match(d["strided_rs_sha"]), f"{jpath}: invalid strided_rs_sha"
        assert HEX40_RE.match(d["suite_sha"]), f"{jpath}: invalid suite_sha"
        seen_strided_shas.add(d["strided_rs_sha"])
        seen_suite_shas.add(d["suite_sha"])

        assert d["calibration_target_block_ms"] == 100, (
            f"{jpath}: unexpected calibration_target_block_ms"
        )
        assert "min_block_ms" not in d, f"{jpath}: deprecated min_block_ms key still present"

        # Recompute frequency statistics and observed block durations from raw samples
        all_khz: list[int] = []
        all_block_ms: list[float] = []
        arm_block_stats = []
        for arm_name in ARM_ORDER:
            arm = d["arms"][arm_name]
            samples_ns = arm["samples_ns"]
            samples_khz = arm["samples_khz"]
            assert len(samples_ns) == d["reps"] == 11, f"{jpath}: {arm_name} rep count mismatch"
            assert len(samples_khz) == d["reps"] == 11, f"{jpath}: {arm_name} khz count mismatch"
            s_ns = sorted(samples_ns)
            assert abs(arm["median_ns"] - s_ns[len(s_ns) // 2]) < 1e-9
            assert abs(arm["min_ns"] - s_ns[0]) < 1e-9
            assert abs(arm["max_ns"] - s_ns[-1]) < 1e-9
            all_khz.extend(samples_khz)
            durs = [arm["calls"] * d["elements"] * s / 1e6 for s in samples_ns]
            all_block_ms.extend(durs)
            arm_block_stats.append((arm_name, min(durs), statistics.median(durs), max(durs)))

        assert len(all_khz) == 88
        sorted_khz = sorted(all_khz)
        true_mhz_med = statistics.median(sorted_khz) / 1000.0
        true_mhz_min = sorted_khz[0] / 1000.0
        true_mhz_max = sorted_khz[-1] / 1000.0

        mhz = d["measured_mhz"]
        assert mhz["samples"] == 88
        assert abs(mhz["median"] - true_mhz_med) < 1e-9, (
            f"{jpath}: measured_mhz.median={mhz['median']} != true median {true_mhz_med}"
        )
        assert abs(mhz["min"] - true_mhz_min) < 1e-9
        assert abs(mhz["max"] - true_mhz_max) < 1e-9

        obs = d["observed_block_ms"]
        assert obs["blocks"] == 88
        assert abs(obs["min"] - round(min(all_block_ms), 3)) < 1e-9
        assert abs(obs["median"] - round(statistics.median(all_block_ms), 3)) < 1e-9
        assert abs(obs["max"] - round(max(all_block_ms), 3)) < 1e-9

        for rname, num_arm, den_arm in RATIO_SPECS:
            num_val = d["arms"][num_arm]["median_ns"]
            den_val = d["arms"][den_arm]["median_ns"]
            expected_ratio = num_val / den_val
            # Account for 6-decimal rounding of median_ns in JSON vs full-precision f64 division
            tol = abs(expected_ratio) * (5e-7 / num_val + 5e-7 / den_val) + 1e-6
            assert abs(d["ratios"][rname] - expected_ratio) <= tol, (
                f"{jpath}: ratio {rname}={d['ratios'][rname]} != {expected_ratio:.6f} (tol={tol:.2e})"
            )

        job_id = d["job_id"]
        lpath = LOGS_DIR / f"{cell}.{job_id}.log"
        log_txt = lpath.read_text(encoding="utf-8")
        pre_idle = re.search(
            r"idle_check\(pre\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%", log_txt
        )
        post_idle = re.search(
            r"idle_check\(post\): worst_cpu=(\d+) worst_busy_pct=([0-9.]+)%", log_txt
        )
        assert pre_idle is not None and float(pre_idle.group(2)) <= 5.0
        assert post_idle is not None and float(post_idle.group(2)) <= 5.0
        assert "power_check(pre): OK" in log_txt, f"missing pre power ok in {cell}"
        assert "power_check(post): OK" in log_txt, f"missing post power ok in {cell}"
        assert "CELL_OK" in log_txt, f"missing CELL_OK in {cell}"

        tpath = jpath.with_suffix(".tsv")
        verify_tsv_and_log(d, sorted_khz, lpath, tpath)

        d["_pre_idle"] = float(pre_idle.group(2))
        d["_post_idle"] = float(post_idle.group(2))
        d["_arm_block_stats"] = arm_block_stats
        rows.append(d)

    assert len(seen_strided_shas) == 1, f"multiple strided_rs_sha values: {seen_strided_shas}"
    assert len(seen_suite_shas) == 1, f"multiple suite_sha values: {seen_suite_shas}"
    verify_slurm_evidence(rows)
    return rows


def format_values_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Revision | Suite HEAD | Host | nproc | Measured MHz (med [min,max]) | Job | Cell "
        "| zipT | zip | naiveZipT | copyT | copy | naiveCopyT | uninitT | uninit |",
        "|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in rows:
        a = d["arms"]
        m = d["measured_mhz"]
        lines.append(
            f"| `{d['strided_rs_sha']}` | `{d['suite_sha']}` | {d['host']} | {d['nproc_all']} | "
            f"{m['median']:.1f} [{m['min']:.1f},{m['max']:.1f}] | {d['job_id']} | `{d['cell']}` | "
            f"{a['zipT']['median_ns']:.3f} | {a['zip']['median_ns']:.3f} | {a['naiveZipT']['median_ns']:.3f} | "
            f"{a['copyT']['median_ns']:.3f} | {a['copy']['median_ns']:.3f} | {a['naiveCopyT']['median_ns']:.3f} | "
            f"{a['uninitT']['median_ns']:.3f} | {a['uninit']['median_ns']:.3f} |"
        )
    return lines


def format_ratios_table(rows: list[dict]) -> list[str]:
    lines = [
        "| Revision | Suite HEAD | Host | nproc | Measured MHz (med [min,max]) | Job | Cell "
        "| zipT/zip | zipT/naiveZipT | copyT/copy | copyT/naiveCopyT "
        "| uninitT/copy | uninitT/uninit | uninitT/naiveCopyT |",
        "|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in rows:
        r = d["ratios"]
        m = d["measured_mhz"]
        lines.append(
            f"| `{d['strided_rs_sha']}` | `{d['suite_sha']}` | {d['host']} | {d['nproc_all']} | "
            f"{m['median']:.1f} [{m['min']:.1f},{m['max']:.1f}] | {d['job_id']} | `{d['cell']}` | "
            f"{r['zipT_over_zip']:.2f}x | {r['zipT_over_naiveZipT']:.2f}x | "
            f"{r['copyT_over_copy']:.2f}x | {r['copyT_over_naiveCopyT']:.2f}x | "
            f"{r['uninitT_over_copy']:.2f}x | {r['uninitT_over_uninit']:.2f}x | {r['uninitT_over_naiveCopyT']:.2f}x |"
        )
    return lines


def verify_report_tables(values_lines: list[str], ratios_lines: list[str]) -> None:
    report_txt = REPORT_MD.read_text(encoding="utf-8")
    values_block = "\n".join(values_lines)
    ratios_block = "\n".join(ratios_lines)
    if values_block not in report_txt:
        raise RuntimeError(f"{REPORT_MD}: Values table does not match summarize.py output")
    if ratios_block not in report_txt:
        raise RuntimeError(f"{REPORT_MD}: Ratios table does not match summarize.py output")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--no-check-report",
        action="store_true",
        help="skip checking REPORT.md tables against generated output",
    )
    args = ap.parse_args()

    rows = load_rows()
    values_lines = format_values_table(rows)
    ratios_lines = format_ratios_table(rows)

    print("=== GATE CHECKS ===")
    for d in rows:
        mhz = d["measured_mhz"]
        obs = d["observed_block_ms"]
        print(
            f"{d['cell']:14s} job={d['job_id']} rev={d['strided_rs_sha']} suite={d['suite_sha']} "
            f"host={d['host']} nproc={d['nproc_all']} "
            f"mhz={mhz['median']:.4f} [{mhz['min']:.3f},{mhz['max']:.3f}] "
            f"block_ms=[{obs['min']:.1f},{obs['max']:.1f}] "
            f"pre_busy={d['_pre_idle']:.2f}% post_busy={d['_post_idle']:.2f}% slurm=OK"
        )

    all_arm_stats = [
        (d["cell"], arm_name, mn, med, mx)
        for d in rows
        for arm_name, mn, med, mx in d["_arm_block_stats"]
    ]
    below_100 = [x for x in all_arm_stats if x[2] < 100.0]
    overall_min = min(x[2] for x in all_arm_stats)
    overall_max = max(x[4] for x in all_arm_stats)
    print(
        f"\n=== OBSERVED BLOCK DURATIONS (calibration target: 100 ms) ===\n"
        f"Range across all 16 cells (128 cell-arms, 1408 blocks): {overall_min:.2f}–{overall_max:.2f} ms\n"
        f"Cell-arms with min block < 100 ms: {len(below_100)}/128\n"
        f"Shortest 4 cell-arms (min / median / max ms):"
    )
    for cell, arm_name, mn, med, mx in sorted(all_arm_stats, key=lambda x: x[2])[:4]:
        print(f"  {cell:14s} {arm_name:10s} {mn:6.2f} / {med:6.2f} / {mx:6.2f} ms")

    print("\n=== VALUES TABLE (ns/element) ===")
    print("\n".join(values_lines))

    print("\n=== RATIOS TABLE ===")
    print("\n".join(ratios_lines))

    if not args.no_check_report:
        verify_report_tables(values_lines, ratios_lines)
        print(f"\nREPORT_CHECK_OK: {REPORT_MD.name} tables and all archived evidence verified.")


if __name__ == "__main__":
    main()
