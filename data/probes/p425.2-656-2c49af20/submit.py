#!/usr/bin/env python3
"""Submit the p425.2-656-2c49af20 build and measurement jobs on evo2.

Run from the staged work folder (cwd = work folder). Runs `sbatch --test-only`
for every job shape first, then submits the build job and the three cell jobs
(1T afterok build; 4T afterok build + afterany 1T; 8T afterok build + afterany 4T).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

COMMON = [
    "sbatch", "--parsable", "--partition=perf", "--exclusive", "--nodes=1",
    "--ntasks=1", "--cpus-per-task=16", "--mem=29000M",
]

JOBS = [
    {
        "kind": "build",
        "name": "A-p425.2-656-2c49af20-build",
        "time_limit": "00:45:00",
        "nice": "14500",
        "args": ["job.sbatch", "build"],
        "depends_on": None,
    },
    {
        "kind": "cells1",
        "name": "A-p425.2-656-2c49af20-cells1",
        "time_limit": "00:30:00",
        "nice": "13000",
        "args": ["job.sbatch", "cells", "1"],
        "depends_on": "build",
    },
    {
        "kind": "cells4",
        "name": "A-p425.2-656-2c49af20-cells4",
        "time_limit": "00:20:00",
        "nice": "12000",
        "args": ["job.sbatch", "cells", "4"],
        "depends_on": "build+cells1_afterany",
    },
    {
        "kind": "cells8",
        "name": "A-p425.2-656-2c49af20-cells8",
        "time_limit": "00:30:00",
        "nice": "13000",
        "args": ["job.sbatch", "cells", "8"],
        "depends_on": "build+cells4_afterany",
    },
]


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
    if dependency:
        cmd += [f"--dependency={dependency}"]
    cmd += job["args"]
    return cmd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-only", action="store_true")
    args = ap.parse_args()
    work_root = Path.cwd()
    for required in (
        "job.sbatch", "guard.sh", "build.py", "driver.py", "strided-rs.bundle",
    ):
        if not (work_root / required).exists():
            raise SystemExit(f"missing {required} in {work_root}")
    (work_root / "logs").mkdir(exist_ok=True)
    (work_root / "results").mkdir(exist_ok=True)

    test_lines = []
    for job in JOBS:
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
    for job in JOBS:
        dependency = None
        if job["depends_on"] == "build":
            dependency = f"afterok:{ids['build']}"
        elif job["depends_on"] == "build+cells1_afterany":
            dependency = f"afterok:{ids['build']},afterany:{ids['cells1']}"
        elif job["depends_on"] == "build+cells4_afterany":
            dependency = f"afterok:{ids['build']},afterany:{ids['cells4']}"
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
    (work_root / "jobs.tsv").write_text("\n".join(lines) + "\n")
    print("CHAIN_LAST=" + ids["cells8"], flush=True)


if __name__ == "__main__":
    main()
