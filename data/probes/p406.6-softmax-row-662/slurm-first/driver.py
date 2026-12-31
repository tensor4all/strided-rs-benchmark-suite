#!/usr/bin/env python3
"""p406.6 driver: ABBA before/after for strided-nn softmax_row f32 forward.

Arms:
  before (A) = 0.19.6, e444120b872dba2a186de3bb5553e3d48f83e8ce
  after  (B) = main at strided-rs#662 merge commit,
               6bc1d7bce7c52a3918ca756a35c4e09f0a197b51

Cells: softmax_row forward, f32, 8 threads, axis_len 8192, 16384, 32768,
65536, 100001 (inner=1, outer=1, log=0). The harness is the p399.1
softmax_extra harness reused verbatim. Each invocation is pinned with taskset
and the measured CPUs' scaling_cur_freq is sampled while it runs; every row
carries host, nproc and MHz median/min/max.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

POSITIONS = ("A", "B", "B", "A")
AXIS_LENS = (8192, 16384, 32768, 65536, 100001)
TSV_HEADER = [
    "before_sha", "after_sha", "tag", "strided_rs_sha", "host", "nproc_all",
    "job_id", "threads", "harness", "cell", "dtype", "inner", "axis_len",
    "outer", "round", "position", "median_ns", "mhz_median", "mhz_min",
    "mhz_max", "note",
]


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


def run_pinned(cmd: list[str], env: dict[str, str], cpus: str, timeout: float = 600.0):
    cpus_list = parse_cpus(cpus)
    full = ["taskset", "-c", cpus, *cmd]
    mhz_samples: list[float] = []
    start = time.time()
    proc = subprocess.Popen(full, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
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


class Row:
    __slots__ = ("harness", "cell", "dtype", "inner", "axis_len", "outer", "median_ns", "note")

    def __init__(self, harness, cell, dtype, inner, axis_len, outer, median_ns, note=""):
        self.harness = harness
        self.cell = cell
        self.dtype = dtype
        self.inner = inner
        self.axis_len = axis_len
        self.outer = outer
        self.median_ns = float(median_ns)
        self.note = note


def run_softmax_extra(bin_path: Path, axis_len: int, threads: int, cpus: str):
    env = dict(os.environ)
    runs = os.environ.get("P406_RUNS", "1001")
    env.update({"THREADS": str(threads), "RUNS": runs})
    cmd = [str(bin_path), "row", "f32", "1", str(axis_len), "1", "0"]
    out, mhz_med, mhz_min, mhz_max = run_pinned(cmd, env, cpus)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    data = lines[-1].split("\t")
    if len(data) < 12 or data[0] != "softmax_row":
        raise RuntimeError(f"softmax_extra unexpected output:\n{out}")
    median_ms = float(data[8])
    iqr_ms = float(data[9])
    allocations = int(data[11])
    cell = f"softmax_extra/row/f32/i1-a{axis_len}-o1-l0"
    note = f"unmasked softmax; runs={runs}; iqr_ms={iqr_ms:.6f}; allocations={allocations}"
    rows = [Row("softmax_extra", cell, "f32", 1, axis_len, 1, median_ms * 1e6, note)]
    return rows, (mhz_med, mhz_min, mhz_max)


def execute_run(axis_len, tag, threads, cpus, bin_root, args):
    side_sha = args.before_sha if tag == "before" else args.after_sha
    bin_path = bin_root / f"softmax_extra-{tag}"
    rows, mhz = run_softmax_extra(bin_path, axis_len, threads, cpus)
    return rows, mhz, side_sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cells", "dryrun"), required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--cpus", required=True)
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--nproc-all", required=True)
    ap.add_argument("--before-sha", required=True)
    ap.add_argument("--after-sha", required=True)
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()

    work_root = Path(__file__).resolve().parent
    bin_root = work_root / "slot" / "bin"
    out_tsv = Path(args.out_tsv)
    out_jsonl = Path(args.out_jsonl)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    for p in (out_tsv, out_jsonl):
        if p.exists():
            p.unlink()

    rounds = 1 if args.mode == "dryrun" else args.rounds
    axis_lens = AXIS_LENS[:1] if args.mode == "dryrun" else AXIS_LENS

    with out_tsv.open("w") as fh:
        fh.write("\t".join(TSV_HEADER) + "\n")

    total = 0
    for axis_len in axis_lens:
        for round_i in range(1, rounds + 1):
            for position in POSITIONS:
                tag = "before" if position == "A" else "after"
                rows, mhz, side_sha = execute_run(
                    axis_len, tag, args.threads, args.cpus, bin_root, args,
                )
                mhz_med, mhz_min, mhz_max = mhz
                with out_tsv.open("a") as fh, out_jsonl.open("a") as jh:
                    for r in rows:
                        rec = {
                            "before_sha": args.before_sha,
                            "after_sha": args.after_sha,
                            "tag": tag,
                            "strided_rs_sha": side_sha,
                            "host": args.host,
                            "nproc_all": args.nproc_all,
                            "job_id": args.job_id,
                            "threads": args.threads,
                            "harness": r.harness,
                            "cell": r.cell,
                            "dtype": r.dtype,
                            "inner": r.inner,
                            "axis_len": r.axis_len,
                            "outer": r.outer,
                            "round": round_i,
                            "position": position,
                            "median_ns": r.median_ns,
                            "mhz_median": mhz_med,
                            "mhz_min": mhz_min,
                            "mhz_max": mhz_max,
                            "note": r.note,
                        }
                        vals = []
                        for h in TSV_HEADER:
                            v = rec[h]
                            if isinstance(v, float):
                                vals.append(f"{v:.6f}" if h == "median_ns" else f"{v:.3f}")
                            else:
                                vals.append(str(v))
                        fh.write("\t".join(vals) + "\n")
                        jh.write(json.dumps(rec) + "\n")
                        total += 1
        print(f"cell a{axis_len} done: rows={total}", flush=True)
    print(f"DRIVER_OK mode={args.mode} threads={args.threads} rows={total}", flush=True)


if __name__ == "__main__":
    main()
