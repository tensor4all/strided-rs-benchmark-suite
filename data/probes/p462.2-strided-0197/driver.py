#!/usr/bin/env python3
"""p399.1 driver: ABBA before/after over existing strided-rs / suite harnesses.

No benchmark cells are defined here beyond selecting cells that already exist
in the measured revision's built-in benches (`row_families`, `norm_silu`), the
suite's committed p383.1 `row_probe`, and the earlier p382.1 `softmax_extra`
harness (reused verbatim). Each invocation is pinned with taskset and the
measured CPUs' scaling_cur_freq is sampled while it runs; every row carries the
MHz median/min/max.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

POSITIONS = ("A", "B", "B", "A")
TSV_HEADER = [
    "before_sha", "after_sha", "tag", "strided_rs_sha", "host", "nproc_all",
    "job_id", "threads", "harness", "cell", "dtype", "inner", "axis_len",
    "outer", "round", "position", "median_ns", "reps_used", "mhz_median",
    "mhz_min", "mhz_max", "note",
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
    __slots__ = ("harness", "cell", "dtype", "inner", "axis_len", "outer",
                 "median_ns", "reps_used", "note")

    def __init__(self, harness, cell, dtype, inner, axis_len, outer, median_ns,
                 note="", reps_used=1):
        self.harness = harness
        self.cell = cell
        self.dtype = dtype
        self.inner = inner
        self.axis_len = axis_len
        self.outer = outer
        self.median_ns = float(median_ns)
        self.reps_used = int(reps_used)
        self.note = note


def shape_for_row_families(cfg: str, label: str):
    # default LOG2N=20 -> n=1048576; ROW from cfg
    n = 1 << 20
    row = 1024 if cfg == "A" else 262144
    if label == "contig":
        return 1, row, n // row
    if label == "strided":
        return n // row, row, 1
    if label == "longrow":
        return 1, n, 1
    raise ValueError(label)


def run_row_families(bin_path: Path, cfg: str, threads: int, cpus: str):
    env = dict(os.environ)
    env.update({
        "THREADS": str(threads),
        "SAMPLES": "11",
        "LOG2N": "20",
        "ROW": "1024" if cfg == "A" else "262144",
    })
    out, mhz_med, mhz_min, mhz_max = run_pinned([str(bin_path)], env, cpus)
    rows: list[Row] = []
    soft_re = re.compile(
        r"^(contig|strided|longrow)\s+(softmax|log_softmax)\s+fwd\s+(\d+)\s+masked\s+(\d+)\s+\(([0-9.]+)x\)\s+vjp\s+(\d+)"
    )
    norm_re = re.compile(
        r"^(contig|strided|longrow)\s+(layer_norm|rms_norm)\s+fwd\s+(\d+)\s+vjp_input\s+(\d+)\s+vjp_params\s+(\d+)"
    )
    for line in out.splitlines():
        m = soft_re.match(line)
        if m:
            label, kind, fwd_plain, fwd_masked, _ratio, vjp = m.groups()
            if cfg != "C":
                continue
            inner, axis_len, outer = shape_for_row_families(cfg, label)
            log = 1 if kind == "log_softmax" else 0
            base = f"row_families/C/{label}/{kind}"
            rows.append(Row("row_families", base + "/masked_fwd", "f64", inner, axis_len, outer,
                            float(fwd_masked), f"cfg=C ROW=262144 LOG2N=20 log={log} metric=masked_fwd"))
            rows.append(Row("row_families", base + "/vjp", "f64", inner, axis_len, outer,
                            float(vjp), f"cfg=C ROW=262144 LOG2N=20 log={log} metric=vjp_unmasked"))
            continue
        m = norm_re.match(line)
        if m:
            label, kind, fwd, vin, vpar = m.groups()
            if cfg != "A" or kind != "layer_norm":
                continue
            inner, axis_len, outer = shape_for_row_families(cfg, label)
            rows.append(Row("row_families", f"row_families/A/{label}/layer_norm/vjp_input", "f64",
                            inner, axis_len, outer, float(vin),
                            "cfg=A ROW=1024 LOG2N=20 metric=vjp_input"))
    if not rows:
        raise RuntimeError(f"row_families {cfg} produced no parsed rows:\n{out}")
    return rows, (mhz_med, mhz_min, mhz_max)


def run_norm_silu(bin_path: Path, cpus: str):
    env = dict(os.environ)
    env["SAMPLES"] = "11"
    out, mhz_med, mhz_min, mhz_max = run_pinned([str(bin_path)], env, cpus)
    pat = re.compile(
        r"^(f32|f64)\s+(fwd|vjp)\s+w=(\d+)\s+rows=(\d+)\s+two-pass\s+(\d+)\s+ns\s+fused\s+(\d+)\s+ns"
    )
    rows: list[Row] = []
    for line in out.splitlines():
        m = pat.match(line)
        if not m:
            continue
        dtype, kind, width, nrows, two_pass, fused = m.groups()
        if kind != "vjp":
            continue
        width_i, rows_i = int(width), int(nrows)
        base = f"norm_silu/{dtype}/w{width_i}-r{rows_i}"
        rows.append(Row("norm_silu", base + "/vjp_two_pass", dtype, 1, width_i, rows_i,
                        float(two_pass), "two-pass silu_vjp+layer_norm_vjp_input (serial harness)"))
        rows.append(Row("norm_silu", base + "/vjp_fused", dtype, 1, width_i, rows_i,
                        float(fused), "fused layer_norm_silu_vjp_input (serial harness)"))
    if not rows:
        raise RuntimeError(f"norm_silu produced no parsed vjp rows:\n{out}")
    return rows, (mhz_med, mhz_min, mhz_max)


def run_softmax_extra(bin_path: Path, api: str, dtype: str, inner: int, axis_len: int,
                      outer: int, log: int, threads: int, cpus: str):
    base_env = dict(os.environ)
    base_env.update({"THREADS": str(threads), "RUNS": "11"})
    cmd = [str(bin_path), api, dtype, str(inner), str(axis_len), str(outer), str(log)]
    expected_api = "softmax_row" if api == "row" else "softmax_axis"
    reps = 1
    median_ms = 0.0
    for _ in range(12):
        env = dict(base_env)
        env["INNER_REPS"] = str(reps)
        out, mhz_med, mhz_min, mhz_max = run_pinned(cmd, env, cpus)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        data = lines[-1].split("\t")
        if len(data) < 9 or data[0] != expected_api:
            raise RuntimeError(f"softmax_extra unexpected output:\n{out}")
        median_ms = float(data[8])
        # One sample is `reps` back-to-back calls; loop until a sample is >= 1 ms.
        if median_ms * reps >= 1.0:
            break
        if median_ms <= 0.0:
            reps *= 2
        else:
            reps = max(reps * 2, int(math.ceil(1.0 / median_ms)))
    else:
        raise RuntimeError(
            f"softmax_extra {cmd}: sample stayed below 1 ms after reps={reps} "
            f"(median_ms={median_ms})"
        )
    cell = f"softmax_extra/{api}/{dtype}/i{inner}-a{axis_len}-o{outer}-l{log}"
    note = "unmasked" if api in ("row", "axis") else ""
    if api == "row":
        note = "unmasked log_softmax" if log else "unmasked softmax"
    rows = [Row("softmax_extra", cell, dtype, inner, axis_len, outer, median_ms * 1e6,
                note, reps_used=reps)]
    return rows, (mhz_med, mhz_min, mhz_max)


def run_row_probe(bin_path: Path, cell_name: str, dtype: str, inner: int, axis_len: int,
                  outer: int, threads: int, cpus: str, before_sha: str, after_sha: str,
                  tag: str, host: str, nproc_all: str, job_id: str, round_i: int,
                  position: str, tmpdir: Path):
    side_sha = before_sha if tag == "before" else after_sha
    stem = f"{tag}-{cell_name}-r{round_i}-{position}"
    tsv = tmpdir / f"{stem}.tsv"
    jsonl = tmpdir / f"{stem}.jsonl"
    for p in (tsv, jsonl):
        if p.exists():
            p.unlink()
    cmd = [
        str(bin_path), "--cell", cell_name, "--threads", str(threads),
        "--sha", side_sha, "--tag", tag, "--host", host,
        "--nproc-all", nproc_all, "--job-id", job_id, "--cpu-list", cpus,
        "--reps", "11", "--min-block-ms", "50", "--round", str(round_i),
        "--position", position, "--tsv-out", str(tsv), "--jsonl-out", str(jsonl),
    ]
    out, mhz_med, mhz_min, mhz_max = run_pinned(cmd, dict(os.environ), cpus)
    data = json.loads(jsonl.read_text().strip().splitlines()[-1])
    rows = [Row("row_probe", f"row_probe/{cell_name}", dtype, inner, axis_len, outer,
                data["median_ns"], f"output_hash={data['output_hash']}")]
    for p in (tsv, jsonl):
        try:
            p.unlink()
        except OSError:
            pass
    return rows, (mhz_med, mhz_min, mhz_max)


def make_runs(mode: str, threads: int, bin_root: Path):
    """Return list of run descriptors. A run yields one or more cells."""
    runs = []

    def add(name, harness, **kw):
        runs.append({"name": name, "harness": harness, **kw})

    # (A) row_families LayerNorm input VJP (f64 only; f32 row_families absent)
    add("row_families-A", "row_families", cfg="A")

    # (A) norm_silu vjp input cells (serial harness, 1T only for measurements)
    if mode == "dryrun" or threads == 1:
        add("norm_silu", "norm_silu")

    # (B) f32 row softmax forward: unmasked softmax / log_softmax (softmax_extra)
    row_shapes = [
        ("short8192", 1, 8192, 1),
        ("long16384", 1, 16384, 1),
        ("long100001", 1, 100001, 1),
        ("tiled2_16384", 2, 16384, 1),
        ("tiled2_100001", 2, 100001, 1),
    ]
    if mode == "dryrun":
        row_shapes = row_shapes[:1]
    for label, inner, axis_len, outer in row_shapes:
        logs = (0,) if mode == "dryrun" else (0, 1)
        for log in logs:
            add(f"softmax_extra-B-row-f32-{label}-l{log}", "softmax_extra",
                api="row", dtype="f32", inner=inner, axis_len=axis_len, outer=outer, log=log)

    # (B) softmax_axis_f32 unmasked contiguous 8192 and strided inner=2
    axis_shapes = [
        ("contig8192", 1, 8192, 1),
        ("strided2_16384", 2, 16384, 1),
        ("strided2_100001", 2, 100001, 1),
    ]
    if mode == "dryrun":
        axis_shapes = []
    for label, inner, axis_len, outer in axis_shapes:
        add(f"softmax_extra-B-axis-f32-{label}", "softmax_extra",
            api="axis", dtype="f32", inner=inner, axis_len=axis_len, outer=outer, log=0)

    # (C) row_probe plain softmax forward 1048576x1 (f32, f64)
    if mode == "dryrun":
        probe_dtypes = ("f32",)
    else:
        probe_dtypes = ("f32", "f64")
    for dtype in probe_dtypes:
        add(f"row_probe-C-{dtype}-1048576", "row_probe",
            cell=f"{dtype}_softmax_long_1048576", dtype=dtype,
            inner=1, axis_len=1048576, outer=1)

    # (C) softmax_extra row plain/log forward at the three #652 shapes
    if mode != "dryrun":
        for dtype in ("f32", "f64"):
            add(f"softmax_extra-C-{dtype}-1048576-l1", "softmax_extra",
                api="row", dtype=dtype, inner=1, axis_len=1048576, outer=1, log=1)
            for label, inner, axis_len, outer in (
                ("262144x4-axis0", 1, 262144, 4),
                ("4x262144-axis1", 4, 262144, 1),
            ):
                for log in (0, 1):
                    add(f"softmax_extra-C-{dtype}-{label}-l{log}", "softmax_extra",
                        api="row", dtype=dtype, inner=inner, axis_len=axis_len,
                        outer=outer, log=log)

    # (C) row_families f64 masked forward and VJP at the three #652 shapes
    if mode != "dryrun":
        add("row_families-C", "row_families", cfg="C")

    return runs


def execute_run(run, tag, threads, cpus, bin_root, args, round_i, position, tmpdir):
    side_sha = args.before_sha if tag == "before" else args.after_sha
    harness = run["harness"]
    if harness == "row_families":
        bin_path = bin_root / f"row_families-{tag}"
        rows, mhz = run_row_families(bin_path, run["cfg"], threads, cpus)
    elif harness == "norm_silu":
        bin_path = bin_root / f"norm_silu-{tag}"
        rows, mhz = run_norm_silu(bin_path, cpus)
    elif harness == "softmax_extra":
        bin_path = bin_root / f"softmax_extra-{tag}"
        rows, mhz = run_softmax_extra(
            bin_path, run["api"], run["dtype"], run["inner"], run["axis_len"],
            run["outer"], run["log"], threads, cpus,
        )
    elif harness == "row_probe":
        bin_path = bin_root / f"row_probe-{tag}"
        rows, mhz = run_row_probe(
            bin_path, run["cell"], run["dtype"], run["inner"], run["axis_len"],
            run["outer"], threads, cpus, args.before_sha, args.after_sha, tag,
            args.host, args.nproc_all, args.job_id, round_i, position, tmpdir,
        )
    else:
        raise ValueError(harness)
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
    ap.add_argument("--only-short", action="store_true",
                    help="restrict cells to softmax_extra inner=1 a8192/a16384")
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

    rounds = 1 if args.mode == "dryrun" else args.rounds
    runs = make_runs(args.mode, args.threads, bin_root)
    if args.only_short:
        runs = [r for r in runs if r["harness"] == "softmax_extra"
                and r["inner"] == 1 and r["axis_len"] in (8192, 16384)]
        if not runs:
            raise RuntimeError("--only-short selected no cells")
    if args.mode == "dryrun":
        # one run per harness kind
        seen = set()
        picked = []
        for r in runs:
            if r["harness"] not in seen:
                seen.add(r["harness"])
                picked.append(r)
        runs = picked

    with out_tsv.open("w") as fh:
        fh.write("\t".join(TSV_HEADER) + "\n")

    total = 0
    for run in runs:
        for round_i in range(1, rounds + 1):
            for position in POSITIONS:
                tag = "before" if position == "A" else "after"
                rows, mhz, side_sha = execute_run(
                    run, tag, args.threads, args.cpus, bin_root, args, round_i,
                    position, tmpdir,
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
                            "reps_used": r.reps_used,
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
        print(f"run {run['name']} done: rows={total}", flush=True)
    print(f"DRIVER_OK mode={args.mode} threads={args.threads} rows={total}", flush=True)


if __name__ == "__main__":
    main()
