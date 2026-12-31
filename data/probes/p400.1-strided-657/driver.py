#!/usr/bin/env python3
"""p400.1 driver: ABBA before/after over the norm-reduction probe cells.

One invocation of the probe measures one cell for one revision at one thread
budget. This driver alternates the before/after binaries (A B B A) per round,
pins each invocation with taskset and samples the measured CPUs'
scaling_cur_freq while it runs; every row carries the MHz median/min/max.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

POSITIONS = ("A", "B", "B", "A")
TSV_HEADER = [
    "before_sha", "after_sha", "tag", "strided_rs_sha", "host", "nproc_all",
    "job_id", "threads", "cell", "family", "dtype", "dims", "axes", "elements",
    "round", "position", "median_ns", "min_ns", "max_ns", "calls", "inner_reps",
    "mhz_median", "mhz_min", "mhz_max", "max_rel_err", "output_hash",
    "nonfinite", "note",
]

DRYRUN_CELLS = (
    "abs_sum/f64/300x300/axis1",
    "norm/f32/100000/axis0",
)


def parse_cpus(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def read_mhz(cpus: list[int]) -> list[float]:
    vals: list[float] = []
    for cpu in cpus:
        path = f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"
        try:
            vals.append(int(Path(path).read_text().strip()) / 1000.0)
        except (OSError, ValueError):
            continue
    return vals


def run_pinned(cmd: list[str], cpus: str, timeout: float = 1200.0):
    cpus_list = parse_cpus(cpus)
    full = ["taskset", "-c", cpus, *cmd]
    mhz_samples: list[float] = []
    start = time.time()
    proc = subprocess.Popen(
        full, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    mhz_samples.extend(read_mhz(cpus_list))
    while proc.poll() is None:
        if time.time() - start > timeout:
            proc.kill()
            out, err = proc.communicate()
            raise RuntimeError(f"timeout after {timeout}s: {' '.join(cmd)}")
        mhz_samples.extend(read_mhz(cpus_list))
        time.sleep(0.02)
    out, err = proc.communicate()
    mhz_samples.extend(read_mhz(cpus_list))
    mhz_samples = [v for v in mhz_samples if v > 0]
    if mhz_samples:
        mhz_median = statistics.median(mhz_samples)
        mhz_min = min(mhz_samples)
        mhz_max = max(mhz_samples)
    else:
        mhz_median = mhz_min = mhz_max = float("nan")
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode}: {' '.join(cmd)}\nstdout:\n{out}\nstderr:\n{err}"
        )
    return out, mhz_median, mhz_min, mhz_max


def list_cells(bin_path: Path):
    out = subprocess.run(
        [str(bin_path), "--list-cells"], capture_output=True, text=True, check=True
    ).stdout
    cells = []
    for line in out.splitlines():
        if not line.strip():
            continue
        name, dtype, dims, axes, family = line.split("\t")
        cells.append(
            {"name": name, "dtype": dtype, "dims": dims, "axes": axes, "family": family}
        )
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cells", "dryrun"), required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--cpus", required=True)
    ap.add_argument("--watch-cpus", default="")
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--nproc-all", required=True)
    ap.add_argument("--before-sha", required=True)
    ap.add_argument("--after-sha", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reps", type=int, default=11)
    ap.add_argument("--min-block-ms", type=float, default=50.0)
    args = ap.parse_args()

    work_root = Path(__file__).resolve().parent
    bin_root = work_root / "slot" / "bin"
    tmpdir = work_root / "results" / "tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    out_tsv = Path(args.out_tsv)
    out_jsonl = Path(args.out_jsonl)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    for p in (out_tsv, out_jsonl):
        if p.exists():
            p.unlink()

    bin_before = bin_root / "norm_probe-before"
    bin_after = bin_root / "norm_probe-after"
    cells = list_cells(bin_before)
    if args.mode == "dryrun":
        wanted = set(DRYRUN_CELLS)
        cells = [c for c in cells if c["name"] in wanted]
        if not cells:
            raise RuntimeError("no dryrun cells matched")
    rounds = 1 if args.mode == "dryrun" else args.rounds

    with out_tsv.open("w") as fh:
        fh.write("\t".join(TSV_HEADER) + "\n")

    total = 0
    for cell in cells:
        for round_i in range(1, rounds + 1):
            for position in POSITIONS:
                if position == "A":
                    tag = "before"
                    sha = args.before_sha
                    binary = bin_before
                else:
                    tag = "after"
                    sha = args.after_sha
                    binary = bin_after
                stem = f"{tag}-{cell['name'].replace('/', '_')}-r{round_i}-{position}"
                tmp_tsv = tmpdir / f"{stem}.tsv"
                tmp_jsonl = tmpdir / f"{stem}.jsonl"
                for p in (tmp_tsv, tmp_jsonl):
                    if p.exists():
                        p.unlink()
                cmd = [
                    str(binary),
                    "--cell", cell["name"],
                    "--threads", str(args.threads),
                    "--sha", sha,
                    "--tag", tag,
                    "--host", args.host,
                    "--nproc-all", args.nproc_all,
                    "--job-id", args.job_id,
                    "--cpu-list", args.cpus,
                    "--reps", str(args.reps),
                    "--min-block-ms", str(args.min_block_ms),
                    "--round", str(round_i),
                    "--position", position,
                    "--tsv-out", str(tmp_tsv),
                    "--jsonl-out", str(tmp_jsonl),
                ]
                _, mhz_med, mhz_min, mhz_max = run_pinned(cmd, args.cpus)
                data = json.loads(tmp_jsonl.read_text().strip().splitlines()[-1])
                rec = {
                    "before_sha": args.before_sha,
                    "after_sha": args.after_sha,
                    "tag": tag,
                    "strided_rs_sha": data["strided_rs_sha"],
                    "host": args.host,
                    "nproc_all": args.nproc_all,
                    "job_id": args.job_id,
                    "threads": args.threads,
                    "cell": data["cell"],
                    "family": data["family"],
                    "dtype": data["dtype"],
                    "dims": data["dims"],
                    "axes": data["axes"],
                    "elements": data["elements"],
                    "round": data["round"],
                    "position": data["position"],
                    "median_ns": data["median_ns"],
                    "min_ns": data["min_ns"],
                    "max_ns": data["max_ns"],
                    "calls": data["calls"],
                    "inner_reps": data["inner_reps"],
                    "mhz_median": mhz_med,
                    "mhz_min": mhz_min,
                    "mhz_max": mhz_max,
                    "max_rel_err": data["max_rel_err"],
                    "output_hash": data["output_hash"],
                    "nonfinite": data["nonfinite"],
                    "note": "",
                }
                with out_tsv.open("a") as fh, out_jsonl.open("a") as jh:
                    vals = []
                    for h in TSV_HEADER:
                        v = rec[h]
                        if isinstance(v, float):
                            if h == "median_ns" or h.endswith("_ns"):
                                vals.append(f"{v:.6f}")
                            elif h.startswith("mhz"):
                                vals.append(f"{v:.3f}")
                            else:
                                vals.append(f"{v:.6e}")
                        else:
                            vals.append(str(v))
                    fh.write("\t".join(vals) + "\n")
                    jh.write(json.dumps(rec) + "\n")
                total += 1
                print(
                    f"cell={data['cell']} threads={args.threads} round={round_i} "
                    f"pos={position} tag={tag} median_ns={data['median_ns']:.3f} "
                    f"mhz_med={mhz_med:.1f}",
                    flush=True,
                )
                for p in (tmp_tsv, tmp_jsonl):
                    try:
                        p.unlink()
                    except OSError:
                        pass
    print(f"DRIVER_OK mode={args.mode} threads={args.threads} rows={total}", flush=True)


if __name__ == "__main__":
    main()
