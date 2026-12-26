#!/usr/bin/env python3
"""Shared idle-domain and post-window verdict helper for probe sbatch wrappers.

The pre-window check keeps the original behaviour: sample /proc/stat over a
short window, take the worst watched CPU's busy percentage, and fail (exit 75)
above the configured ceiling.

The post-window check distinguishes a genuinely busy machine from the normal
gap after our cell's job has exited and before the next queued submission:
  * quiet post window -> post=ok (exit 0)
  * busy post window overlapping an identified neighbour Slurm job that started
    after our last timed sample and our own process ended -> record
    post=excluded with the neighbour job id/user/state/start time, our own
    last-sample and process-end timestamps, and our own PID-tree CPU over the
    window (exit 0)
  * a neighbour that was already running before our last sample, or missing /
    out-of-order timing evidence -> post=failed and exit 75 (refused)
  * own cell's job/PID tree, or no identifiable neighbour -> post=failed and
    exit 75 (the cell is re-run)
  * a bare excluded record with no neighbour job id is refused (exit 75)
"""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

TERMINAL_STATES = {
    "COMPLETED",
    "FAILED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
}


def parse_cpus(values):
    cpus = []
    for value in values:
        for part in str(value).split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                lo, hi = part.split("-", 1)
                cpus.extend(range(int(lo), int(hi) + 1))
            else:
                cpus.append(int(part))
    return cpus


def read_stat(proc_root):
    res = {}
    stat_path = Path(proc_root) / "proc" / "stat"
    with stat_path.open(encoding="utf-8") as f:
        for line in f:
            if line.startswith("cpu") and len(line) > 3 and line[3].isdigit():
                parts = line.split()
                cid = int(parts[0][3:])
                vals = [int(x) for x in parts[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                total = sum(vals)
                res[cid] = (idle, total)
    return res


def _parse_pid_stat(text):
    after = text.rsplit(")", 1)[1].split()
    ppid = int(after[1])
    utime = int(after[11])
    stime = int(after[12])
    cutime = int(after[13]) if len(after) > 13 else 0
    cstime = int(after[14]) if len(after) > 14 else 0
    return ppid, utime + stime + cutime + cstime


def read_pid_tree_cpu(proc_root, root_pid):
    """CPU jiffies consumed so far by root_pid and all its descendants."""
    proc_dir = Path(proc_root) / "proc"
    if not proc_dir.is_dir():
        return 0
    procs = {}
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit():
            continue
        stat_path = entry / "stat"
        try:
            text = stat_path.read_text(encoding="utf-8")
            ppid, cpu = _parse_pid_stat(text)
        except (OSError, ValueError, IndexError):
            continue
        procs[int(entry.name)] = (ppid, cpu)
    if root_pid not in procs:
        return 0
    total = 0
    seen = set()
    stack = [root_pid]
    children = {}
    for pid, (ppid, _cpu) in procs.items():
        children.setdefault(ppid, []).append(pid)
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += procs[pid][1]
        stack.extend(children.get(pid, []))
    return total


def busy_percent(cpus, before, after):
    worst_cpu = None
    worst_busy = -1.0
    for cpu in cpus:
        if cpu not in before or cpu not in after:
            continue
        di = after[cpu][0] - before[cpu][0]
        dt = after[cpu][1] - before[cpu][1]
        busy = 0.0 if dt <= 0 else (1.0 - di / dt) * 100.0
        if busy > worst_busy:
            worst_busy = busy
            worst_cpu = cpu
    if worst_cpu is None:
        worst_busy = 0.0
    return worst_cpu, worst_busy


def parse_timestamp(value):
    if value is None:
        return None
    value = value.strip()
    if not value or value.lower() in ("unknown", "n/a", "none", "not_set"):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt).timestamp()
        except ValueError:
            continue
    return None


def _run_command(cmd, args):
    try:
        out = subprocess.run(
            [cmd] + args,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if out.returncode != 0:
        return ""
    return out.stdout


def parse_jobs(text, source):
    jobs = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 5:
            continue
        jid, user, state, start, end = parts[:5]
        base = jid.split(".")[0]
        if not base or base.lower() in ("jobid", "jobidraw"):
            continue
        if not user or not state:
            continue
        jobs[base] = {
            "job_id": base,
            "user": user,
            "state": state,
            "start": parse_timestamp(start),
            "start_text": start,
            "end": parse_timestamp(end),
            "end_text": end,
            "source": source,
        }
    return jobs


def read_slurm_jobs(squeue_cmd, sacct_cmd):
    jobs = {}
    sacct_text = _run_command(
        sacct_cmd,
        ["-P", "-n", "-X", "-o", "JobID,User,State,Start,End"],
    )
    jobs.update(parse_jobs(sacct_text, "sacct"))
    squeue_text = _run_command(
        squeue_cmd,
        ["-h", "-o", "%i|%u|%T|%S|%e"],
    )
    jobs.update(parse_jobs(squeue_text, "squeue"))
    return jobs


def job_overlaps(job, window_start, window_end):
    state = job["state"].upper()
    start = job["start"]
    end = job["end"]
    # A queued/not-yet-started job does not consume CPU during the window and
    # must not be used to excuse a busy post window.
    if state in ("PENDING", "CONFIGURING") or state.startswith("PENDING"):
        return False
    if start is None:
        if state in TERMINAL_STATES or state.startswith("CANCELLED"):
            return False
        start = float("-inf")
    if end is None:
        if state in TERMINAL_STATES or state.startswith("CANCELLED"):
            return False
        end = float("inf")
    return start <= window_end and end >= window_start


def _job_sort_key(job):
    return (job.get("start") if job.get("start") is not None else float("inf"), job["job_id"])


def find_overlap(jobs, own_job_id, window_start, window_end):
    overlapping = [j for j in jobs.values() if job_overlaps(j, window_start, window_end)]
    own_id = str(own_job_id or "")
    own = [j for j in overlapping if own_id and j["job_id"] == own_id]
    neighbours = [j for j in overlapping if not own_id or j["job_id"] != own_id]
    neighbours.sort(key=_job_sort_key)
    return own, neighbours


def excluded_timestamps_ordered(record):
    """Return (ok, reason) for the last_sample <= own_end <= neighbour_start rule."""
    last_sample = parse_timestamp(record.get("last_sample_at"))
    own_end = parse_timestamp(record.get("own_end_at"))
    neighbour_start = parse_timestamp(record.get("neighbour_start_at"))
    if last_sample is None or own_end is None or neighbour_start is None:
        return False, "excluded missing timestamps"
    if last_sample > own_end:
        return False, "last_sample_at after own_end_at"
    if own_end > neighbour_start:
        return False, "neighbour_start_at before own_end_at"
    return True, None


def validate_record(record):
    """Return (ok, reason) for a post-window record, refusing bare excluded."""
    rec = record
    if isinstance(record.get("post_window"), dict):
        rec = record["post_window"]
    post = rec.get("post", rec.get("verdict"))
    if post == "excluded":
        jid = rec.get("neighbour_job_id")
        if jid is None or str(jid).strip().lower() in ("", "none", "null"):
            return False, "bare excluded without neighbour_job_id"
        if "own_pid_tree_cpu_pct" not in rec:
            return False, "excluded record missing own_pid_tree_cpu_pct"
        ok, reason = excluded_timestamps_ordered(rec)
        if not ok:
            return False, reason
    return True, None


def write_post_record(path, record):
    if not path:
        return
    p = Path(path)
    if p.exists():
        with p.open(encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            data = {}
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        data = {}
    data["post"] = record["post"]
    data["post_window"] = record
    tmp = p.with_name(p.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    tmp.replace(p)


def _check_line(phase, worst_cpu, worst_busy, max_busy, record=None):
    line = (
        f"idle_check({phase}): worst_cpu={worst_cpu} "
        f"worst_busy_pct={worst_busy:.2f}% limit={max_busy:.2f}%"
    )
    if record is not None:
        line += f" post={record['post']}"
        if record["post"] == "excluded":
            line += (
                f" neighbour_job_id={record['neighbour_job_id']}"
                f" neighbour_user={record['neighbour_user']}"
                f" neighbour_state={record['neighbour_state']}"
                f" own_pid_tree_cpu_pct={record['own_pid_tree_cpu_pct']:.2f}%"
            )
        elif record.get("reason"):
            line += f" reason={record['reason']}"
        else:
            line += f" own_pid_tree_cpu_pct={record['own_pid_tree_cpu_pct']:.2f}%"
        for key in ("last_sample_at", "own_end_at", "neighbour_start_at"):
            if record.get(key):
                line += f" {key}={record[key]}"
    print(line)


def run_check(args, sleep_fn=time.sleep, clock_fn=time.time):
    cpus = parse_cpus(args.cpus)
    proc_root = args.proc_root
    root_pid = args.pid_tree_root if args.pid_tree_root > 0 else os.getppid()

    stat1 = read_stat(proc_root)
    own1 = read_pid_tree_cpu(proc_root, root_pid)
    t0 = clock_fn()
    sleep_fn(args.seconds)
    stat2 = read_stat(proc_root)
    own2 = read_pid_tree_cpu(proc_root, root_pid)
    t1 = clock_fn()

    worst_cpu, worst_busy = busy_percent(cpus, stat1, stat2)
    window_secs = args.seconds if args.seconds > 0 else max(t1 - t0, 1e-9)
    try:
        clk_tck = os.sysconf("SC_CLK_TCK")
    except (ValueError, OSError):
        clk_tck = 100
    own_cpu_pct = max(0, own2 - own1) / clk_tck / window_secs * 100.0

    if args.phase == "pre":
        _check_line("pre", worst_cpu, worst_busy, args.max_busy)
        return 75 if worst_busy > args.max_busy else 0

    record = {
        "post": "ok",
        "worst_cpu": worst_cpu,
        "worst_busy_pct": round(worst_busy, 4),
        "limit_pct": args.max_busy,
        "window_seconds": args.seconds,
        "own_pid_tree_cpu_pct": round(own_cpu_pct, 4),
        "last_sample_at": args.last_sample_at or None,
        "own_end_at": args.own_end_at or None,
        "neighbour_start_at": None,
        "neighbour_job_id": None,
        "neighbour_user": None,
        "neighbour_state": None,
        "reason": None,
    }

    if worst_busy <= args.max_busy:
        _check_line("post", worst_cpu, worst_busy, args.max_busy, record)
        write_post_record(args.record_json, record)
        return 0

    jobs = read_slurm_jobs(args.squeue_cmd, args.sacct_cmd)
    own_jobs, neighbours = find_overlap(jobs, args.slurm_job_id, t0, t1)

    last_sample = parse_timestamp(args.last_sample_at)
    own_end = parse_timestamp(args.own_end_at)
    timing_ok = last_sample is not None and own_end is not None and last_sample <= own_end

    if neighbours:
        record["neighbour_job_id"] = neighbours[0]["job_id"]
        record["neighbour_user"] = neighbours[0]["user"]
        record["neighbour_state"] = neighbours[0]["state"]
        record["neighbour_start_at"] = neighbours[0].get("start_text")

    if own_cpu_pct > args.max_busy:
        record["post"] = "failed"
        record["reason"] = "own_cell_overlap"
    elif neighbours:
        all_after = timing_ok and all(
            n.get("start") is not None and own_end <= n["start"]
            for n in neighbours
        )
        if all_after:
            neighbour = neighbours[0]
            record["post"] = "excluded"
            record["neighbour_job_id"] = neighbour["job_id"]
            record["neighbour_user"] = neighbour["user"]
            record["neighbour_state"] = neighbour["state"]
            record["neighbour_start_at"] = neighbour.get("start_text")
        else:
            record["post"] = "failed"
            if last_sample is None or own_end is None:
                record["reason"] = "missing_timestamps"
            elif last_sample > own_end:
                record["reason"] = "timestamps_out_of_order"
            else:
                record["reason"] = "neighbour_started_before_own_end"
    elif own_jobs:
        record["post"] = "failed"
        record["reason"] = "no_other_job_identified"
    else:
        record["post"] = "failed"
        record["reason"] = "neighbour_unidentified"

    ok, reason = validate_record(record)
    if not ok:
        record["post"] = "failed"
        record["reason"] = reason
        _check_line("post", worst_cpu, worst_busy, args.max_busy, record)
        write_post_record(args.record_json, record)
        return 75

    _check_line("post", worst_cpu, worst_busy, args.max_busy, record)
    write_post_record(args.record_json, record)
    if record["post"] == "excluded":
        return 0
    return 75


def main(argv=None, sleep_fn=time.sleep, clock_fn=time.time):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    check = sub.add_parser("check", help="run a pre or post idle-domain window")
    check.add_argument("--phase", choices=("pre", "post"), required=True)
    check.add_argument("--seconds", type=float, required=True)
    check.add_argument("--max-busy", type=float, required=True)
    check.add_argument("--cpus", nargs="+", required=True)
    check.add_argument("--proc-root", default="/")
    check.add_argument("--slurm-job-id", default=os.environ.get("SLURM_JOB_ID", ""))
    check.add_argument("--pid-tree-root", type=int, default=0)
    check.add_argument("--record-json", default="")
    check.add_argument("--last-sample-at", default="")
    check.add_argument("--own-end-at", default="")
    check.add_argument(
        "--squeue-cmd", default=os.environ.get("IDLE_SQUEUE_CMD", "squeue")
    )
    check.add_argument("--sacct-cmd", default=os.environ.get("IDLE_SACCT_CMD", "sacct"))

    validate = sub.add_parser(
        "validate-record", help="validate a post-window JSON record"
    )
    validate.add_argument("record_json")

    args = ap.parse_args(argv)
    if args.cmd == "validate-record":
        with open(args.record_json, encoding="utf-8") as f:
            record = json.load(f)
        ok, reason = validate_record(record)
        if not ok:
            print(f"POST_RECORD_REFUSED: {reason}", file=sys.stderr)
            return 75
        print("POST_RECORD_OK")
        return 0
    return run_check(args, sleep_fn=sleep_fn, clock_fn=clock_fn)


if __name__ == "__main__":
    sys.exit(main())
