#!/usr/bin/env python3
"""Timing campaign of the layout study: one process at a time, never two.

    FIXTURES=DIR ONE=4 FOUR=4-7 python3 scripts/campaign.py BINARY OUT_DIR
    python3 scripts/campaign.py --self-test

Protocol A3 of the parent page: 12 process pairs in alternating AB/BA order, a
preflight and a postflight of the same reference cell. On a shared host other
jobs run on the pinned CPUs. A process is therefore repeated, in a pair together
with its partner, when other processes used more than LIMIT of its CPUs. That
number comes from /proc/stat and the child's own CPU time; the rule never looks
at a measured time. Every repetition is written to `rejected.jsonl`.

Optional: PATCHED, a second build of the same sources with another strided-rs,
named by PATCHED_NAME. PAIRS (12), LIMIT (0.03), ONLY (sections, default all).
"""
import json
import os
import platform
import resource
import subprocess
import sys
import time

TRIES = 200


def cpus(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def busy(stat, wanted):
    """Busy seconds of the wanted CPUs from the text of /proc/stat."""
    total = 0
    for line in stat.splitlines():
        name, *fields = line.split()
        if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in wanted:
            v = list(map(int, fields[:8]))
            total += sum(v) - v[3] - v[4]
    return total / os.sysconf("SC_CLK_TCK")


def read_stat():
    try:
        with open("/proc/stat") as f:
            return f.read()
    except OSError:
        return ""


class Campaign:
    def __init__(self, binary, out):
        self.out, self.binary = out, binary
        self.limit = float(os.environ.get("LIMIT", 0.03))
        self.pairs = int(os.environ.get("PAIRS", 12))
        self.only = os.environ.get("ONLY", "").split()
        self.lists = {1: os.environ.get("ONE", "0"), 4: os.environ.get("FOUR", "0-3")}
        self.fixtures = os.environ["FIXTURES"]
        self.patched = os.environ.get("PATCHED")
        os.mkdir(out)

    def write(self, name, rows):
        with open(os.path.join(self.out, name), "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    def case(self, name, dtype, threads):
        if name in ("mixed", "star", "-") or name.startswith("d="):
            return name
        return os.path.join(self.fixtures, f"{name}-{dtype}-{threads}T")

    def once(self, mode, name, dtype, threads, side="-", samples=9):
        """(rows, share of the pinned CPUs that other processes used)"""
        binary = self.patched if side.endswith("@patched") else self.binary
        pinned = self.lists[threads]
        command = ["taskset", "-c", pinned, binary, mode, self.case(name, dtype, threads),
                   dtype, str(threads), side.removesuffix("@patched"), str(samples)]
        own = resource.getrusage(resource.RUSAGE_CHILDREN)
        before, start = read_stat(), time.monotonic()
        text = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout
        wall, after = time.monotonic() - start, read_stat()
        now, n = resource.getrusage(resource.RUSAGE_CHILDREN), len(cpus(pinned))
        mine = now.ru_utime + now.ru_stime - own.ru_utime - own.ru_stime
        wanted = cpus(pinned)
        other = max(0.0, busy(after, wanted) - busy(before, wanted) - mine) / (wall * n)
        rows = [dict(json.loads(line), side=side, other_load=round(other, 4))
                for line in text.splitlines()]
        return rows, other

    def quiet(self, threads):
        """Wait for a second in which the pinned CPUs are idle."""
        wanted = cpus(self.lists[threads])
        while True:
            a = read_stat()
            time.sleep(0.5)
            if (busy(read_stat(), wanted) - busy(a, wanted)) / (0.5 * len(wanted)) <= 0.05:
                return
            time.sleep(1)

    def group(self, cells):
        """Run cells in a row; repeat all of them if one was disturbed."""
        for attempt in range(TRIES):
            done = []
            for cell in cells:
                self.quiet(cell["threads"])
                rows, other = self.once(**cell)
                done.append(rows)
                if other > self.limit:
                    self.write("rejected.jsonl", [dict(cell, other_load=other, attempt=attempt)])
                    break
            else:
                return done
        raise SystemExit(f"the host was never quiet enough for {cells}")

    def cell(self, file, **cell):
        self.write(file, self.group([cell])[0])

    def compare(self, a, b, **cell):
        for pair in range(self.pairs):
            order = [b, a] if pair % 2 else [a, b]
            for rows in self.group([dict(cell, side=side) for side in order]):
                self.write("pairs.jsonl", [dict(r, pair=pair, against=f"{b} / {a}") for r in rows])

    def wanted(self, section):
        return not self.only or section in self.only

    def run(self, sides):
        with open(os.path.join(self.out, "plan.txt"), "w") as f:
            f.write(plan(self))
        anchor = dict(mode="layer", name="silicon128", dtype="f32", threads=1, side="model")
        self.cell("preflight.jsonl", **anchor)
        if self.wanted("tables"):
            self.cell("sequence.jsonl", mode="sequence", name="-", dtype="f32", threads=1)
            self.cell("sequence.jsonl", mode="sequence", name="-", dtype="f32", threads=4)
            for name in ("silicon128", "silicon1024", "mixed", "star"):
                self.cell("degrees.jsonl", mode="degrees", name=name, dtype="f32", threads=1)
            for name in ("silicon128", "silicon1024", "mixed"):
                self.cell("topology.jsonl", mode="topology", name=name, dtype="f32", threads=1, samples=51)
                for threads in (1, 4):
                    self.cell("pack.jsonl", mode="pack", name=name, dtype="f32", threads=threads, samples=51)
        if self.wanted("sides"):
            for name, dtype in (("silicon128", "f32"), ("silicon128", "f64"), ("mixed", "f32")):
                for threads in (1, 4):
                    for side in sides:
                        self.cell("layer.jsonl", mode="layer", name=name, dtype=dtype, threads=threads, side=side)
        if self.wanted("moment"):
            engines = ("loop", "segpoly", "tile", "padded", "perjob", "fused")
            cases = ("silicon128", "mixed", "star", *(f"d={d}" for d in (0, 1, 3, 7, 16, 31, 46, 65)))
            for threads in (1, 4):
                for name in cases:
                    for engine in engines + (("runs",) if name[:2] == "d=" and name != "d=0" else ()):
                        self.cell("moment.jsonl", mode="moment", name=name, dtype="f32",
                                  threads=threads, side=engine, samples=101)
        if self.wanted("pairs"):
            tuning = dict(mode="layer", name="silicon128", dtype="f32", threads=1, samples=5)
            held = dict(tuning, name="silicon1024", samples=3)
            best = os.environ.get("CANDIDATE", "tile+x")
            self.compare("model", "tile", **tuning)
            self.compare("model", best, **tuning)
            self.compare("model", best, **held)
            self.compare("model", best, **dict(tuning, threads=4))
            self.compare("model", best, **dict(held, threads=4))
            self.compare("model", best, **dict(tuning, dtype="f64"))
            self.compare("model", best, **dict(tuning, name="mixed"))
            if self.patched:
                # The same side without and with the other strided-rs, then the gate.
                self.compare("model", "model@patched", **tuning)
                self.compare("model", "tile+x+slope@patched", **tuning)
                self.compare("model", "tile+x+slope@patched", **held)
            for name in ("silicon128", "mixed"):
                for threads in (1, 4):
                    self.compare("perjob", "tile", mode="moment", name=name, dtype="f32",
                                 threads=threads, samples=101)
        self.cell("postflight.jsonl", **anchor)


def shell(*command):
    try:
        return subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
    except OSError:
        return ""


def plan(c):
    boost = "/sys/devices/system/cpu/cpufreq/boost"
    governor = "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"
    state = [f"{os.path.basename(p)} {open(p).read().strip()}" for p in (boost, governor) if os.path.exists(p)]
    model = [line for line in shell("lscpu").splitlines() if line.startswith(("Model name", "L3"))]
    return "\n".join([
        f"suite {os.environ.get('SUITE_REVISION', 'unknown')}",
        "strided-basic 0.19.6, strided-multilinear 0.1.3: strided-rs e444120b872dba2a186de3bb5553e3d48f83e8ce",
        f"patched build: {os.environ.get('PATCHED_NAME', 'none') if c.patched else 'none'}",
        "cpueinsum 3b10b9c6da532fa2deeb0368b6bd81772e09859f",
        shell("rustc", "-vV").strip(),
        f"profile release, lto thin, codegen-units 1, no RUSTFLAGS: '{os.environ.get('RUSTFLAGS', '')}'",
        f"pinned: 1 worker on {c.lists[1]}, 4 workers on {c.lists[4]}",
        f"pairs {c.pairs}, AB/BA; repeated when others used more than {c.limit:.0%} of the pinned CPUs",
        f"sections {' '.join(c.only) or 'all'}",
        platform.machine() + " " + platform.system() + " " + platform.release(), *model, *state,
        "load " + " ".join(f"{v:.2f}" for v in os.getloadavg()),
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ""])


def self_test():
    assert cpus("4-7,9") == [4, 5, 6, 7, 9]
    text = "cpu 9 9 9 9 9 9 9 9\ncpu4 100 0 50 700 50 0 0 0 0 0\ncpu40 1 1 1 1 1 1 1 1 0 0\n"
    assert busy(text, [4]) == 150 / os.sysconf("SC_CLK_TCK")
    print("campaign.py: ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        ALL = ["model", "materialize", "view", "tile", "order-tile", "split-grouped", "split-tile",
               "tile+x", "split-tile+x", "tile+x+slope"]
        campaign = Campaign(*sys.argv[1:])
        if campaign.patched:
            ALL.append("tile+x+slope@patched")
        campaign.run(ALL)
