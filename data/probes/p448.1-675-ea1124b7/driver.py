#!/usr/bin/env python3
"""p448.1 driver: ABBA before/after rows for strided-rs#675 (#672) on evo2.

One launch = one process run of the selected cells (the probe reproduces the
rows, timing and output hash of strided-multilinear/benches/four_inputs.rs at
ea1124b7; the bench file is unchanged since 70072e36). Launches alternate A B B A (A = BEFORE bfd4f442, B = AFTER ea1124b7)
for >= 3 rounds = 6 launches per arm. Before every launch the measured CPUs
pass a 3 s idle gate (BENCHMARK_IDLE_WINDOW_SECONDS=3,
BENCHMARK_IDLE_MAX_BUSY=0.05). Every launch is pinned with taskset.
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import subprocess
import sys
import time
from pathlib import Path

POSITIONS = ("A", "B", "B", "A")

DRYRUN_CELLS = (
    "arity-1/gate-1x1x128/f64",
    "arity-2/gate-4x4x128/f32",
    "arity-3/gate-1x64x8/f64",
    "arity-1/dense-128/f32",
    "arity-3/packed-sparse/f64",
    "cubic/f32",
    "distance/direct/f32",
    "distance/composed/f32",
)

THREAD_ENV_VARS = (
    "RAYON_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "STRIDED_NUM_THREADS",
    "THREADTEAM_NUM_THREADS",
)


def thread_env_string() -> str:
    return ",".join(
        f"{name}={os.environ[name]}" if name in os.environ else f"{name}=UNSET"
        for name in THREAD_ENV_VARS
    )


def parse_cpus(s: str) -> list[int]:
    out: list[int] = []
    for part in s.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def read_stat() -> dict[int, tuple[int, int]]:
    res: dict[int, tuple[int, int]] = {}
    with open("/proc/stat") as fh:
        for line in fh:
            if line.startswith("cpu") and len(line) > 3 and line[3].isdigit():
                parts = line.split()
                cid = int(parts[0][3:])
                vals = [int(x) for x in parts[1:]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                res[cid] = (idle, sum(vals))
    return res


def idle_gate(cpus: list[int], window: float, max_busy: float) -> tuple[int | None, float]:
    s1 = read_stat()
    time.sleep(window)
    s2 = read_stat()
    worst_cpu = None
    worst = -1.0
    for c in cpus:
        di = s2[c][0] - s1[c][0]
        dtotal = s2[c][1] - s1[c][1]
        busy = 0.0 if dtotal <= 0 else (1.0 - di / dtotal) * 100.0
        if busy > worst:
            worst = busy
            worst_cpu = c
    return worst_cpu, worst


def list_cells(binary: Path) -> list[str]:
    out = subprocess.run(
        [str(binary), "--list-cells"], capture_output=True, text=True, check=True
    ).stdout
    return [line.strip() for line in out.splitlines() if line.strip()]


def read_revisions(work_root: Path) -> dict[str, tuple[str, str]]:
    revs: dict[str, tuple[str, str]] = {}
    lines = (work_root / "logs" / "revisions.tsv").read_text().splitlines()
    for line in lines[1:]:
        tag, sha, _binary, digest = line.split("\t")
        revs[tag] = (sha, digest)
    if set(revs) != {"before", "after"}:
        raise RuntimeError(f"bad revisions.tsv: {revs}")
    return revs


def write_bitwise(out_tsv: Path, dest: Path):
    lines = out_tsv.read_text().splitlines()
    if not lines:
        raise RuntimeError("empty row tsv")
    header = lines[0].split("\t")
    idx = {name: i for i, name in enumerate(header)}
    rows = [line.split("\t") for line in lines[1:] if line.strip()]
    cells: list[str] = []
    for r in rows:
        if r[idx["cell"]] not in cells:
            cells.append(r[idx["cell"]])
    out = [
        "cell\tbefore_hash\tafter_hash\thash_match\t"
        "before_hashes_unique\tafter_hashes_unique"
    ]
    mismatches = []
    for cell in cells:
        before = sorted(
            {
                r[idx["bits"]]
                for r in rows
                if r[idx["cell"]] == cell and r[idx["tag"]] == "before"
            }
        )
        after = sorted(
            {
                r[idx["bits"]]
                for r in rows
                if r[idx["cell"]] == cell and r[idx["tag"]] == "after"
            }
        )
        match = "yes" if before and before == after else "no"
        if match != "yes":
            mismatches.append(cell)
        out.append(
            f"{cell}\t{','.join(before)}\t{','.join(after)}\t{match}\t"
            f"{len(before)}\t{len(after)}"
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out) + "\n")
    return mismatches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("cells", "dryrun"), required=True)
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--cpus", required=True)
    ap.add_argument("--watch-cpus", default="0-7")
    ap.add_argument("--observer-cpus", default="8-15")
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--host", required=True)
    ap.add_argument("--nproc-all", required=True)
    ap.add_argument("--cells", default="")
    ap.add_argument("--out-tsv", required=True)
    ap.add_argument("--bitwise-out", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument(
        "--idle-window",
        type=float,
        default=float(os.environ.get("BENCHMARK_IDLE_WINDOW_SECONDS", "3")),
    )
    ap.add_argument(
        "--idle-max-busy",
        type=float,
        default=float(os.environ.get("BENCHMARK_IDLE_MAX_BUSY", "0.05")),
    )
    ap.add_argument("--idle-retries", type=int, default=5)
    args = ap.parse_args()

    work_root = Path.cwd()
    logs = work_root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    bin_root = work_root / "slot" / "bin"
    binaries = {
        "before": bin_root / "four_inputs_probe-before",
        "after": bin_root / "four_inputs_probe-after",
    }
    for p in binaries.values():
        if not p.is_file():
            raise RuntimeError(f"missing binary {p}")
    revs = read_revisions(work_root)

    lists = {tag: list_cells(binaries[tag]) for tag in ("before", "after")}
    if lists["before"] != lists["after"]:
        raise RuntimeError("cell list differs between before and after binaries")
    all_cells = lists["after"]
    if not all_cells:
        raise RuntimeError("empty cell list")

    if args.cells:
        selected = [c.strip() for c in args.cells.split(",") if c.strip()]
    elif args.mode == "dryrun":
        selected = list(DRYRUN_CELLS)
    else:
        selected = list(all_cells)
    missing = [c for c in selected if c not in all_cells]
    if missing:
        raise RuntimeError(f"missing cells: {missing}")
    rounds = 1 if args.mode == "dryrun" else args.rounds

    out_tsv = Path(args.out_tsv)
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    if out_tsv.exists():
        out_tsv.unlink()
    commands_log = logs / "commands.log"
    idle_log = logs / "idle-gates.log"
    commands_log.write_text("")
    idle_log.write_text("")

    # Keep the observer (driver, idle check, process launch) off the measured set.
    observer = parse_cpus(args.observer_cpus)
    if observer:
        os.sched_setaffinity(0, set(observer))
    watch = parse_cpus(args.watch_cpus)
    cpus_allowed = args.cpus
    env_str = thread_env_string()

    print(
        f"driver mode={args.mode} cells={len(selected)} rounds={rounds} "
        f"threads={args.threads} cpus={args.cpus} watch={args.watch_cpus} "
        f"observer={args.observer_cpus} idle_window={args.idle_window}s "
        f"idle_max_busy={args.idle_max_busy} thread_env={env_str}",
        flush=True,
    )

    total = 0
    for round_i in range(1, rounds + 1):
        for position in POSITIONS:
            tag = "before" if position == "A" else "after"
            link = "base" if position == "A" else "head"
            sha, binary_sha = revs[tag]
            binary = binaries[tag]
            # 3 s idle gate before every launch.
            for attempt in range(1, args.idle_retries + 1):
                worst_cpu, worst = idle_gate(watch, args.idle_window, args.idle_max_busy)
                line = (
                    f"{dt.datetime.now().astimezone().isoformat()} "
                    f"idle_gate(round={round_i} pos={position} tag={tag} attempt={attempt}) "
                    f"worst_cpu={worst_cpu} worst_busy_pct={worst:.2f}% "
                    f"limit={args.idle_max_busy * 100:.2f}% window={args.idle_window}s"
                )
                print(line, flush=True)
                with idle_log.open("a") as fh:
                    fh.write(line + "\n")
                if worst <= args.idle_max_busy * 100.0:
                    break
                if attempt == args.idle_retries:
                    raise RuntimeError(
                        f"idle gate failed before round {round_i} pos {position} "
                        f"(worst {worst:.2f}% on cpu {worst_cpu})"
                    )
                time.sleep(5)
            cmd = [
                "taskset",
                "-c",
                args.cpus,
                str(binary),
                "--cells",
                ",".join(selected),
                "--tag",
                tag,
                "--strided-rs-sha",
                sha,
                "--binary-sha256",
                binary_sha,
                "--job-id",
                args.job_id,
                "--host",
                args.host,
                "--nproc-all",
                args.nproc_all,
                "--threads",
                str(args.threads),
                "--cpus",
                args.cpus,
                "--cpus-allowed",
                cpus_allowed,
                "--thread-env",
                env_str,
                "--round",
                str(round_i),
                "--position",
                position,
                "--tsv-out",
                str(out_tsv),
            ]
            start = dt.datetime.now().astimezone().isoformat()
            res = subprocess.run(cmd, capture_output=True, text=True)
            end = dt.datetime.now().astimezone().isoformat()
            launch_log = logs / f"launch-r{round_i}-{position}-{tag}.log"
            launch_log.write_text(
                f"# cmd: {' '.join(cmd)}\n# start: {start}\n# end: {end}\n"
                f"# rc: {res.returncode}\n--- stdout ---\n{res.stdout}\n--- stderr ---\n{res.stderr}"
            )
            with commands_log.open("a") as fh:
                fh.write(f"start={start} end={end} rc={res.returncode} cmd={' '.join(cmd)}\n")
            if res.returncode != 0:
                raise RuntimeError(
                    f"launch failed rc={res.returncode} round={round_i} pos={position} "
                    f"tag={tag}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
                )
            total += 1
            print(
                f"launch round={round_i} pos={position} tag={tag} link={link} "
                f"cells={len(selected)} rc=0",
                flush=True,
            )

    bitwise_out = Path(args.bitwise_out)
    mismatches = write_bitwise(out_tsv, bitwise_out)
    print(
        f"bitwise: {len(selected)} cells, hash mismatches={mismatches}",
        flush=True,
    )
    if args.mode == "dryrun" and mismatches:
        raise RuntimeError(f"dryrun output hash mismatch on: {mismatches}")
    print(
        f"DRIVER_OK mode={args.mode} threads={args.threads} cells={len(selected)} "
        f"launches={total}",
        flush=True,
    )


if __name__ == "__main__":
    main()
