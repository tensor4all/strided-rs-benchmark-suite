#!/usr/bin/env python3
"""Submit the p400.3-657-b1e1beb7 build and measurement jobs on evo2.

Run from the staged work folder (cwd = work folder). `--test-only` checks every
job shape with `sbatch --test-only`; without it the build/cells chain is
submitted.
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
        "name": "A-p400.3-657-b1e1beb7-build",
        "time_limit": "00:30:00",
        "nice": "13000",
        "args": ["job.sbatch", "build"],
        "depends_on": None,
    },
    {
        "kind": "cells1t",
        "name": "A-p400.3-657-b1e1beb7-cells1t",
        "time_limit": "00:20:00",
        "nice": "12000",
        "args": ["job.sbatch", "cells", "1"],
        "depends_on": "build",
    },
    {
        "kind": "cells4t",
        "name": "A-p400.3-657-b1e1beb7-cells4t",
        "time_limit": "00:15:00",
        "nice": "11500",
        "args": ["job.sbatch", "cells", "4"],
        "depends_on": "build+cells1t_afterany",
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
    for required in ("job.sbatch", "guard.sh", "build.py", "driver.py", "strided-rs.bundle", "harness_template"):
        if not (work_root / required).exists():
            raise SystemExit(f"missing {required} in {work_root}")
    (work_root / "logs").mkdir(exist_ok=True)
    (work_root / "results").mkdir(exist_ok=True)

    if args.test_only:
        test_lines = []
        for job in JOBS:
            cmd = job_cmd(job, dependency=None)
            cmd.insert(1, "--test-only")
            res = run(cmd, check=False)
            test_lines.append("+ " + " ".join(cmd) + f"\nrc={res.returncode}\n{res.stdout}{res.stderr}\n")
            if res.returncode != 0:
                (work_root / "logs" / "test-only.log").write_text("\n".join(test_lines))
                raise SystemExit(f"sbatch --test-only failed for {job['name']}")
        (work_root / "logs" / "test-only.log").write_text("\n".join(test_lines))
        print("TEST_ONLY_OK", flush=True)
        return

    ids = {}
    jobs_rows = []
    for job in JOBS:
        dependency = None
        if job["depends_on"] == "build":
            dependency = f"afterok:{ids['build']}"
        elif job["depends_on"] == "build+cells1t_afterany":
            dependency = f"afterok:{ids['build']},afterany:{ids['cells1t']}"
        cmd = job_cmd(job, dependency=dependency)
        res = run(cmd)
        jid = res.stdout.strip().splitlines()[-1].split(";")[0].strip()
        if not jid.isdigit():
            raise RuntimeError(f"could not parse job id from {res.stdout!r}")
        ids[job["kind"]] = jid
        jobs_rows.append({
            "kind": job["kind"],
            "name": job["name"],
            "job_id": jid,
            "dependency": dependency or "-",
            "time_limit": job["time_limit"],
            "nice": job["nice"],
        })
        print(f"SUBMITTED kind={job['kind']} job_id={jid} name={job['name']} dependency={dependency or '-'} nice={job['nice']} time={job['time_limit']}", flush=True)

    header = ["kind", "name", "job_id", "dependency", "time_limit", "nice"]
    lines = ["\t".join(header)]
    for row in jobs_rows:
        lines.append("\t".join(str(row[k]) for k in header))
    (work_root / "jobs.tsv").write_text("\n".join(lines) + "\n")
    print("CHAIN_LAST=" + ids["cells4t"], flush=True)


if __name__ == "__main__":
    main()
