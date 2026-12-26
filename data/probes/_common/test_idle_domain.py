#!/usr/bin/env python3
"""Offline tests for data/probes/_common/idle_domain.py.

Uses a fake /proc/stat, a fake PID tree under a temporary /proc, and fake
sacct/squeue commands.  No measurement or sbatch runs here.

Requires Python 3.11+ (uses unittest.TestCase.enterContext).
"""

import contextlib
import io
import json
import os
import shlex
import sys
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import idle_domain  # noqa: E402


def stat_line(cpu, user, idle):
    return f"cpu{cpu} {user} 0 0 {idle} 0 0 0 0 0 0\n"


def write_proc_stat(root, cpus):
    proc = root / "proc"
    proc.mkdir(parents=True, exist_ok=True)
    (proc / "stat").write_text("".join(cpus), encoding="utf-8")


def write_pid_stat(root, pid, ppid, cpu):
    proc = root / "proc" / str(pid)
    proc.mkdir(parents=True, exist_ok=True)
    after = f"S {ppid} " + "0 " * 9 + f"{cpu} 0 0 0"
    (proc / "stat").write_text(f"{pid} (fake) {after}\n", encoding="utf-8")


def write_pid_tree(root, cpus):
    write_pid_stat(root, 100, 1, cpus.get(100, 1000))
    write_pid_stat(root, 101, 100, cpus.get(101, 1000))


def make_script(path, fixture):
    path.write_text(
        "#!/bin/sh\ncat " + shlex.quote(str(fixture)) + "\n", encoding="utf-8"
    )
    path.chmod(0o755)


def make_fixture(root, name, text):
    path = root / name
    path.write_text(text, encoding="utf-8")
    return path


def iso_at(offset_seconds):
    return datetime.fromtimestamp(time.time() + offset_seconds).strftime(
        "%Y-%m-%dT%H:%M:%S"
    )


class IdleDomainPostWindowTests(unittest.TestCase):
    def run_case(
        self,
        *,
        busy_pct,
        squeue_lines,
        sacct_lines,
        own_cpu_jiffies=0,
        slurm_job_id="4309",
        phase="post",
        seconds=1.0,
        last_sample_at=None,
        own_end_at=None,
    ):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        proc_root = tmp / "fake_root"
        write_proc_stat(
            proc_root,
            [stat_line(c, 1000, 1000) for c in range(4)],
        )
        write_pid_tree(proc_root, {100: 1000, 101: 1000})

        busy = int(round(busy_pct))
        after = [
            stat_line(c, 1000 + (busy if c == 1 else 0), 1000 + (100 - busy if c == 1 else 100))
            for c in range(4)
        ]
        stat_after = "".join(after)

        def sleeper(_secs):
            (proc_root / "proc" / "stat").write_text(stat_after, encoding="utf-8")
            write_pid_tree(proc_root, {100: 1000 + own_cpu_jiffies, 101: 1000})

        squeue_fixture = make_fixture(tmp, "squeue.txt", "\n".join(squeue_lines))
        sacct_fixture = make_fixture(tmp, "sacct.txt", "\n".join(sacct_lines))
        squeue_cmd = tmp / "fake-squeue"
        sacct_cmd = tmp / "fake-sacct"
        make_script(squeue_cmd, squeue_fixture)
        make_script(sacct_cmd, sacct_fixture)

        record_path = tmp / "cell.json"
        record_path.write_text('{"existing": true}\n', encoding="utf-8")
        argv = [
            "check",
            "--phase",
            phase,
            "--seconds",
            str(seconds),
            "--max-busy",
            "5.0",
            "--cpus",
            "0",
            "1",
            "--proc-root",
            str(proc_root),
            "--slurm-job-id",
            slurm_job_id,
            "--pid-tree-root",
            "100",
            "--record-json",
            str(record_path),
            "--squeue-cmd",
            str(squeue_cmd),
            "--sacct-cmd",
            str(sacct_cmd),
        ]
        if last_sample_at is not None:
            argv += ["--last-sample-at", last_sample_at]
        if own_end_at is not None:
            argv += ["--own-end-at", own_end_at]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = idle_domain.main(argv, sleep_fn=sleeper)
        record = json.loads(record_path.read_text(encoding="utf-8"))
        return rc, out.getvalue(), record, tmp

    def test_quiet_post_is_ok(self):
        last_sample = iso_at(-10)
        own_end = iso_at(-5)
        rc, out, record, _ = self.run_case(
            busy_pct=0,
            squeue_lines=[],
            sacct_lines=[],
            last_sample_at=last_sample,
            own_end_at=own_end,
        )
        self.assertEqual(rc, 0)
        self.assertIn("idle_check(post):", out)
        self.assertEqual(record["post"], "ok")
        self.assertEqual(record["post_window"]["post"], "ok")
        self.assertEqual(record["post_window"]["last_sample_at"], last_sample)
        self.assertEqual(record["post_window"]["own_end_at"], own_end)
        self.assertTrue(record["existing"])

    def test_neighbour_overlap_is_excluded_with_job_id(self):
        start = iso_at(-4)
        last_sample = iso_at(-10)
        own_end = iso_at(-5)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[
                f"4309|me|RUNNING|{last_sample}|N/A",
                f"999|other|RUNNING|{start}|N/A",
            ],
            sacct_lines=[
                f"4309.batch|me|RUNNING|{last_sample}|Unknown",
                f"999|other|RUNNING|{start}|Unknown",
            ],
            own_cpu_jiffies=0,
            last_sample_at=last_sample,
            own_end_at=own_end,
        )
        self.assertEqual(rc, 0)
        self.assertIn("post=excluded", out)
        self.assertIn("neighbour_job_id=999", out)
        self.assertIn(f"last_sample_at={last_sample}", out)
        self.assertIn(f"own_end_at={own_end}", out)
        self.assertIn(f"neighbour_start_at={start}", out)
        self.assertEqual(record["post"], "excluded")
        pw = record["post_window"]
        self.assertEqual(pw["neighbour_job_id"], "999")
        self.assertEqual(pw["neighbour_user"], "other")
        self.assertEqual(pw["neighbour_state"], "RUNNING")
        self.assertEqual(pw["last_sample_at"], last_sample)
        self.assertEqual(pw["own_end_at"], own_end)
        self.assertEqual(pw["neighbour_start_at"], start)
        self.assertIn("own_pid_tree_cpu_pct", pw)

    def test_neighbour_started_before_last_sample_is_refused(self):
        start = iso_at(-60)
        last_sample = iso_at(-30)
        own_end = iso_at(-10)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[
                f"4309|me|RUNNING|{start}|N/A",
                f"999|other|RUNNING|{start}|N/A",
            ],
            sacct_lines=[],
            own_cpu_jiffies=0,
            last_sample_at=last_sample,
            own_end_at=own_end,
        )
        self.assertEqual(rc, 75)
        self.assertIn("post=failed", out)
        self.assertNotIn("post=excluded", out)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(
            record["post_window"]["reason"], "neighbour_started_before_own_end"
        )

    def test_neighbour_started_before_own_end_is_refused(self):
        start = iso_at(-7)
        last_sample = iso_at(-10)
        own_end = iso_at(-5)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[
                f"4309|me|RUNNING|{start}|N/A",
                f"999|other|RUNNING|{start}|N/A",
            ],
            sacct_lines=[],
            own_cpu_jiffies=0,
            last_sample_at=last_sample,
            own_end_at=own_end,
        )
        self.assertEqual(rc, 75)
        self.assertIn("post=failed", out)
        self.assertNotIn("post=excluded", out)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(
            record["post_window"]["reason"], "neighbour_started_before_own_end"
        )

    def test_any_overlapping_neighbour_before_own_end_is_refused(self):
        last_sample = iso_at(-10)
        own_end = iso_at(-5)
        old_start = iso_at(-3600)
        later_start = iso_at(-2)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[
                f"4309|me|RUNNING|{last_sample}|N/A",
                f"888|other|RUNNING|{old_start}|N/A",
                f"999|other|RUNNING|{later_start}|N/A",
            ],
            sacct_lines=[],
            own_cpu_jiffies=0,
            last_sample_at=last_sample,
            own_end_at=own_end,
        )
        self.assertEqual(rc, 75)
        self.assertIn("post=failed", out)
        self.assertNotIn("post=excluded", out)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(
            record["post_window"]["reason"], "neighbour_started_before_own_end"
        )

    def test_neighbour_without_start_time_is_refused(self):
        last_sample = iso_at(-10)
        own_end = iso_at(-5)
        later_start = iso_at(-2)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[
                f"4309|me|RUNNING|{last_sample}|N/A",
                "888|other|RUNNING|N/A|N/A",
                f"999|other|RUNNING|{later_start}|N/A",
            ],
            sacct_lines=[],
            own_cpu_jiffies=0,
            last_sample_at=last_sample,
            own_end_at=own_end,
        )
        self.assertEqual(rc, 75)
        self.assertIn("post=failed", out)
        self.assertNotIn("post=excluded", out)
        self.assertIn("reason=neighbour_started_before_own_end", out)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(
            record["post_window"]["reason"], "neighbour_started_before_own_end"
        )

    def test_missing_timestamps_are_refused(self):
        start = iso_at(-4)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[
                f"4309|me|RUNNING|{start}|N/A",
                f"999|other|RUNNING|{start}|N/A",
            ],
            sacct_lines=[],
            own_cpu_jiffies=0,
        )
        self.assertEqual(rc, 75)
        self.assertIn("post=failed", out)
        self.assertIn("reason=missing_timestamps", out)
        self.assertNotIn("post=excluded", out)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(record["post_window"]["reason"], "missing_timestamps")

    def test_bare_excluded_record_is_refused(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bare = tmp / "bare.json"
        bare.write_text('{"post": "excluded"}\n', encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = idle_domain.main(["validate-record", str(bare)])
        self.assertEqual(rc, 75)
        self.assertIn("POST_RECORD_REFUSED", err.getvalue())

    def test_excluded_record_with_bad_timestamps_is_refused(self):
        tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        bad = tmp / "bad.json"
        last_sample = iso_at(-10)
        own_end = iso_at(-5)
        start = iso_at(-60)
        bad.write_text(
            json.dumps(
                {
                    "post": "excluded",
                    "neighbour_job_id": "999",
                    "own_pid_tree_cpu_pct": 0.67,
                    "last_sample_at": last_sample,
                    "own_end_at": own_end,
                    "neighbour_start_at": start,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = idle_domain.main(["validate-record", str(bad)])
        self.assertEqual(rc, 75)
        self.assertIn("POST_RECORD_REFUSED", err.getvalue())

    def test_own_cell_overlap_is_failed(self):
        start = iso_at(-60)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[f"4309|me|RUNNING|{start}|N/A"],
            sacct_lines=[f"4309.batch|me|RUNNING|{start}|Unknown"],
            own_cpu_jiffies=0,
        )
        self.assertEqual(rc, 75)
        self.assertIn("post=failed", out)
        self.assertIn("reason=no_other_job_identified", out)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(record["post_window"]["reason"], "no_other_job_identified")

        # Our own PID tree using CPU over the window also fails even when a
        # neighbour job is present.
        rc2, out2, record2, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[
                f"4309|me|RUNNING|{start}|N/A",
                f"999|other|RUNNING|{start}|N/A",
            ],
            sacct_lines=[],
            own_cpu_jiffies=10,
        )
        self.assertEqual(rc2, 75)
        self.assertIn("reason=own_cell_overlap", out2)
        self.assertEqual(record2["post_window"]["reason"], "own_cell_overlap")

    def test_queued_pending_job_does_not_excuse_busy_window(self):
        start = iso_at(-60)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[
                f"4309|me|RUNNING|{start}|N/A",
                "4310|me|PENDING|N/A|N/A",
            ],
            sacct_lines=[f"4309.batch|me|RUNNING|{start}|Unknown"],
            own_cpu_jiffies=0,
        )
        self.assertEqual(rc, 75)
        self.assertIn("post=failed", out)
        self.assertNotIn("post=excluded", out)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(record["post_window"]["reason"], "no_other_job_identified")

    def test_unidentified_neighbour_is_failed(self):
        start = iso_at(-60)
        rc, out, record, _ = self.run_case(
            busy_pct=20,
            squeue_lines=[f"999||RUNNING|{start}|N/A"],
            sacct_lines=[],
            own_cpu_jiffies=0,
        )
        self.assertEqual(rc, 75)
        self.assertIn("post=failed", out)
        self.assertIn("reason=neighbour_unidentified", out)
        self.assertEqual(record["post"], "failed")
        self.assertEqual(record["post_window"]["reason"], "neighbour_unidentified")


if __name__ == "__main__":
    unittest.main(verbosity=2)
