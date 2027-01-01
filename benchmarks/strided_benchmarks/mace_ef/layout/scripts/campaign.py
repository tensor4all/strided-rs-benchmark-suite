#!/usr/bin/env python3
"""Timing campaign of the layout study: one process at a time, never two.

    FIXTURES=DIR CPUS=4-11 python3 scripts/campaign.py BINARY OUT_DIR
    python3 scripts/campaign.py --self-test

Protocol A3 of the parent page: 12 process pairs in alternating AB/BA order, a
preflight and a postflight of the same reference cell. CPUS lists equal cores
behind one L3; a process is pinned to the idlest of them, one per worker. On a
shared host other jobs still get in. A process is therefore repeated, in a pair
together with its partner, when other processes used more than LIMIT of its
CPUs. That number comes from /proc/stat and the child's own CPU time; the rule
never looks at a measured time. Every repetition is written to `rejected.jsonl`,
and a cell without a quiet run within PATIENCE seconds to `skipped.jsonl`.

Optional: PATCHED, a second build of the same sources with another strided-rs,
named by PATCHED_NAME. PAIRS (12), LIMIT (0.04), PATIENCE (300), ONLY (sections, default all).
"""
import json
import os
import platform
import resource
import subprocess
import sys
import time


class Noisy(Exception):
    pass


def cpus(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def busy(stat):
    """Busy seconds of every CPU from the text of /proc/stat."""
    out = {}
    for line in stat.splitlines():
        name, *fields = line.split()
        if name.startswith("cpu") and name[3:].isdigit():
            v = list(map(int, fields[:8]))
            out[int(name[3:])] = (sum(v) - v[3] - v[4]) / os.sysconf("SC_CLK_TCK")
    return out


def added(before, after, wanted):
    a, b = busy(before), busy(after)
    return {c: b.get(c, 0.0) - a.get(c, 0.0) for c in wanted}


def rounded(row):
    """Samples to 10 ns: the timer is not better, and the records stay small."""
    if "stage" in row:
        row["stage"]["samples_ms"] = [round(v, 5) for v in row["stage"]["samples_ms"]]
    return row


def read_stat():
    try:
        with open("/proc/stat") as f:
            return f.read()
    except OSError:
        return ""


class Campaign:
    def __init__(self, binary, out):
        self.out, self.binary = out, binary
        self.limit = float(os.environ.get("LIMIT", 0.04))
        self.pairs = int(os.environ.get("PAIRS", 12))
        self.only = os.environ.get("ONLY", "").split()
        self.patience = float(os.environ.get("PATIENCE", 300))
        self.cpus = cpus(os.environ.get("CPUS", "0-3"))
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

    def once(self, chosen, mode, name, dtype, threads, side="-", samples=9):
        """(rows, share of the chosen CPUs that other processes used)"""
        binary = self.patched if side.endswith("@patched") else self.binary
        pinned = ",".join(map(str, chosen))
        command = ["taskset", "-c", pinned, binary, mode, self.case(name, dtype, threads),
                   dtype, str(threads), side.removesuffix("@patched"), str(samples)]
        own = resource.getrusage(resource.RUSAGE_CHILDREN)
        before, start = read_stat(), time.monotonic()
        text = subprocess.run(command, check=True, stdout=subprocess.PIPE, text=True).stdout
        wall, after = time.monotonic() - start, read_stat()
        now = resource.getrusage(resource.RUSAGE_CHILDREN)
        mine = now.ru_utime + now.ru_stime - own.ru_utime - own.ru_stime
        used = sum(added(before, after, chosen).values())
        other = max(0.0, used - mine) / (wall * len(chosen))
        rest = [c for c in self.cpus if c not in chosen]
        beside = sum(added(before, after, rest).values()) / (wall * max(1, len(rest)))
        note = dict(side=side, cpus=pinned, other_load=round(other, 4), neighbour_load=round(beside, 2))
        return [dict(rounded(json.loads(line)), **note) for line in text.splitlines()], other

    def quiet(self, threads, deadline):
        """The idlest CPUs, as soon as enough of them are idle."""
        while time.monotonic() < deadline:
            a = read_stat()
            time.sleep(0.4)
            load = added(a, read_stat(), self.cpus)
            chosen = sorted(sorted(self.cpus, key=load.get)[:threads])
            if sum(load[c] for c in chosen) <= 0.05 * 0.4 * threads:
                return chosen
        raise Noisy

    def group(self, cells):
        """Run cells in a row; repeat all of them if one was disturbed."""
        deadline = time.monotonic() + self.patience
        while True:
            done = []
            for cell in cells:
                timed = cell["mode"] not in ("sequence", "degrees")
                chosen = self.quiet(cell["threads"], deadline) if timed else self.cpus[:cell["threads"]]
                rows, other = self.once(chosen, **cell)
                done.append(rows)
                if timed and other > self.limit:
                    self.write("rejected.jsonl", [dict(cell, other_load=round(other, 4))])
                    break
            else:
                return done

    def cell(self, file, **cell):
        try:
            self.write(file, self.group([cell])[0])
        except Noisy:
            self.write("skipped.jsonl", [cell])

    def compare(self, a, b, **cell):
        for pair in range(self.pairs):
            order = [b, a] if pair % 2 else [a, b]
            try:
                done = self.group([dict(cell, side=side) for side in order])
            except Noisy:
                self.write("skipped.jsonl", [dict(cell, against=f"{b} / {a}", first_missing_pair=pair)])
                return
            for rows in done:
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
        # One worker first: a busy host starves the cells with four. Modes without
        # times do not wait for idle CPUs.
        for threads in (1, 4):
            if self.wanted("tables"):
                for name in ("silicon128", "silicon1024", "mixed"):
                    self.cell("pack.jsonl", mode="pack", name=name, dtype="f32", threads=threads, samples=51)
            if self.wanted("sides"):
                for name, dtype in (("silicon128", "f32"), ("mixed", "f32"), ("silicon128", "f64"))[:3 if threads == 1 else 2]:
                    for side in sides:
                        self.cell("layer.jsonl", mode="layer", name=name, dtype=dtype, threads=threads, side=side)
            if self.wanted("moment"):
                self.moments(threads)
            if self.wanted("pairs"):
                self.comparisons(threads)
            if threads == 1:
                self.cell("midflight.jsonl", **anchor)
        self.cell("postflight.jsonl", **anchor)

    def moments(self, threads):
        engines = ["loop", "segpoly", "tile", "padded", "perjob", "fused"]
        cases = ["silicon128", "mixed", "star", *(f"d={d}" for d in (0, 1, 3, 7, 16, 31, 46, 65))]
        if threads > 1:
            engines, cases = ["segpoly", "tile", "perjob", "fused"], ["silicon128", "mixed", "d=1"]
        for name in cases:
            # Only equal products have the batched route.
            batched = ["runs"] if name[:2] == "d=" and name != "d=0" else []
            for engine in engines + batched:
                self.cell("moment.jsonl", mode="moment", name=name, dtype="f32",
                          threads=threads, side=engine, samples=101)

    def comparisons(self, threads):
        best = os.environ.get("CANDIDATE", "tile+x")
        tuning = dict(mode="layer", name="silicon128", dtype="f32", threads=threads, samples=5)
        held = dict(tuning, name="silicon1024", samples=3)
        self.compare("model", best, **tuning)
        self.compare("model", best, **held)
        if threads == 1:
            self.compare("model", "tile", **tuning)
            self.compare("model", best, **dict(tuning, name="mixed"))
            self.compare("model", best, **dict(tuning, dtype="f64"))
            if self.patched:
                # The same side without and with the other strided-rs, then the gate.
                self.compare("model", "model@patched", **tuning)
                self.compare("model", "tile+x+slope@patched", **tuning)
                self.compare("model", "tile+x+slope@patched", **held)
        for name in ("silicon128", "mixed"):
            self.compare("perjob", "tile", mode="moment", name=name, dtype="f32",
                         threads=threads, samples=101)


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
        f"pinned to the idlest of CPUs {c.cpus}, one per worker",
        f"pairs {c.pairs}, AB/BA; repeated when others used more than {c.limit:.0%} of the pinned CPUs",
        f"sections {' '.join(c.only) or 'all'}",
        platform.machine() + " " + platform.system() + " " + platform.release(), *model, *state,
        "load " + " ".join(f"{v:.2f}" for v in os.getloadavg()),
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), ""])


def self_test():
    assert cpus("4-7,9") == [4, 5, 6, 7, 9]
    text = "cpu 9 9 9 9 9 9 9 9\ncpu4 100 0 50 700 50 0 0 0 0 0\ncpu40 1 1 1 1 1 1 1 1 0 0\n"
    assert busy(text)[4] == 150 / os.sysconf("SC_CLK_TCK")
    assert added("", text, [4, 7]) == {4: busy(text)[4], 7: 0.0}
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
