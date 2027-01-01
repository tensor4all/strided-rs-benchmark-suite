#!/usr/bin/env python3
"""Submit the p448.1-675-ea1124b7 build and measurement jobs on evo2.

Run from the staged work folder (cwd = work folder). Runs `sbatch --test-only`
for every job shape first, then submits the build job and the 1T short-first
cell job (afterok build). The four-input bench is serial, so 1T is the only
cell thread count.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

COMMON = [
    "sbatch", "--parsable", "--partition=perf", "--exclusive", "--nodes=1",
    "--ntasks=1", "--cpus-per-task=16", "--mem=29000M",
]

SHORT_CELLS = (
    "arity-1/gate-4x4x128/f64",
    "arity-2/gate-4x4x128/f64",
    "arity-3/gate-4x4x128/f64",
    "arity-1/gate-4x4x128/f32",
    "arity-2/gate-4x4x128/f32",
    "arity-3/gate-4x4x128/f32",
    "arity-3/gate-1x1x128/f64",
    "arity-1/gate-1x1x128/f64",
    "arity-2/gate-1x1x128/f64",
    "arity-3/gate-32x32x128/f64",
    "arity-3/gate-1x64x8/f64",
    "arity-3/gate-1x256x8/f64",
)

JOBS = [
    {
        "kind": "build",
        "name": "A-p448.1-675-ea-build",
        "time_limit": "00:30:00",
        "nice": "13000",
        "args": ["job.sbatch", "build"],
        "depends_on": None,
    },
    {
        "kind": "cells1",
        "name": "A-p448.1-675-ea-cells1t",
        "time_limit": "00:30:00",
        "nice": "13000",
        "args": ["job.sbatch", "cells", "1"],
        "depends_on": "build",
        "export": (
            "ALL,P448_REPEAT=0,P448_ROUNDS=3,P448_CELLS=" + ":".join(SHORT_CELLS)
        ),
    },
]


def repeat_job():
    cells = os.environ.get("P448_REPEAT_CELLS", "").strip()
    if not cells:
        raise SystemExit("P448_REPEAT_CELLS is required for --repeat (colon-separated)")
    rounds = os.environ.get("P448_REPEAT_ROUNDS", "15")
    return {
        "kind": "repeat",
        "name": "A-p448.1-675-ea-repeat",
        "time_limit": "00:30:00",
        "nice": "13000",
        "args": ["job.sbatch", "cells", "1"],
        "depends_on": None,
        "export": f"ALL,P448_REPEAT=1,P448_ROUNDS={rounds},P448_CELLS={cells}",
    }


def run(cmd, *, check=True):
    print("+", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, cwd=Path.cwd(), capture_output=True, text=True)
    if res.stdout:
        print(res.stdout, end="")
    if res.stderr:
        print(res.stderr, end="", file=sys.stderr)
    if check and res.returncode != 0:
        raise RuntimeError(f"command failed ({res.returncode}): {' '.join(cmd)}")
    return res


def job_cmd(job, dependency=None):
    cmd = list(COMMON)
    cmd += [
        f"--job-name={job['name']}",
        f"--time={job['time_limit']}",
        f"--nice={job['nice']}",
    ]
    if job.get("export"):
        cmd += [f"--export={job['export']}"]
    if dependency:
        cmd += [f"--dependency={dependency}"]
    cmd += job["args"]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    ap.add_argument("--repeat", action="store_true")
    args = ap.parse_args()
    jobs = [repeat_job()] if args.repeat else JOBS
    work_root = Path.cwd()
    for required in (
        "job.sbatch", "guard.sh", "build.py", "driver.py", "harvest.py",
        "strided-rs.bundle",
    ):
        if not (work_root / required).exists():
            raise SystemExit(f"missing {required} in {work_root}")
    (work_root / "logs").mkdir(exist_ok=True)
    (work_root / "results").mkdir(exist_ok=True)

    test_lines = []
    for job in jobs:
        cmd = job_cmd(job, dependency=None)
        cmd.insert(1, "--test-only")
        res = run(cmd, check=False)
        test_lines.append(
            "+ " + " ".join(cmd) + f"\nrc={res.returncode}\n{res.stdout}{res.stderr}\n"
        )
        if res.returncode != 0:
            (work_root / "logs" / "test-only.log").write_text("\n".join(test_lines))
            raise SystemExit(f"sbatch --test-only failed for {job['name']}")
    (work_root / "logs" / "test-only.log").write_text("\n".join(test_lines))
    print("TEST_ONLY_OK", flush=True)
    if args.test_only:
        return

    ids = {}
    jobs_rows = []
    for job in jobs:
        dependency = None
        if job["depends_on"] == "build":
            dependency = f"afterok:{ids['build']}"
        cmd = job_cmd(job, dependency=dependency)
        res = run(cmd)
        jid = res.stdout.strip().splitlines()[-1].split(";")[0].strip()
        if not jid.isdigit():
            raise RuntimeError(f"could not parse job id from {res.stdout!r}")
        ids[job["kind"]] = jid
        jobs_rows.append(
            {
                "kind": job["kind"],
                "name": job["name"],
                "job_id": jid,
                "dependency": dependency or "-",
                "time_limit": job["time_limit"],
                "nice": job["nice"],
            }
        )
        print(
            f"SUBMITTED kind={job['kind']} job_id={jid} name={job['name']} "
            f"dependency={dependency or '-'} nice={job['nice']} time={job['time_limit']}",
            flush=True,
        )

    header = ["kind", "name", "job_id", "dependency", "time_limit", "nice"]
    lines = ["\t".join(header)]
    for row in jobs_rows:
        lines.append("\t".join(str(row[k]) for k in header))
    jobs_path = work_root / "jobs.tsv"
    if args.repeat and jobs_path.exists():
        old = jobs_path.read_text().splitlines()
        if old and old[0].split("\t") == header:
            lines = old + lines[1:]
    jobs_path.write_text("\n".join(lines) + "\n")
    last_kind = "repeat" if args.repeat else "cells1"
    print("CHAIN_LAST=" + ids[last_kind], flush=True)


if __name__ == "__main__":
    main()
