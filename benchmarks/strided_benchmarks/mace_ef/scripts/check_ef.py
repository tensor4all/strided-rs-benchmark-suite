#!/usr/bin/env python3
"""Energy and force gate: every frame of CANDIDATE against an f64 reference.

    python3 scripts/check_ef.py REF64.jsonl CANDIDATE.jsonl f32|f64 pbc|molecule [PATH_PREFIX [EDGES]]

One JSON object per frame. Rows are matched by structure hash, frame index and
species order; the optional arguments also pin the radial receipt of the
candidate and its directed edge count. The limits are those of issue #90.
"""
import json
import math
import sys
from itertools import zip_longest


def frames(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def main(a, b, dtype, kind, prefix=None, edges=None):
    require(dtype in ("f32", "f64") and kind in ("pbc", "molecule"), "unknown mode")
    count = 0
    for count, (r, c) in enumerate(zip_longest(frames(a), frames(b)), 1):
        require(r is not None and c is not None, "missing frame")
        require(r["subset_sha256"] == c["subset_sha256"] and r["index"] == c["index"], "structure mismatch")
        require(r["species"] == c["species"], "atom order")
        require(r["dtype"] == "f64" and c["dtype"] == dtype, "dtype mismatch")
        require(r["edges"] == c["edges"], "edge count differs between the sides")
        require(prefix is None or c["path"].startswith(prefix), f"wrong route {c['path']}")
        require(edges is None or c["edges"] == int(edges), f"{c['edges']} edges, expected {edges}")
        n = len(r["forces"])
        require(n > 0 and len(c["forces"]) == n == len(c["species"]), "force extent")
        for row in (r, c):
            require(row["stress"] is None, "expected EF")
            require(math.isfinite(row["energy"]), "nonfinite energy")
            require(all(len(v) == 3 and all(map(math.isfinite, v)) for v in row["forces"]), "invalid force")
        de = abs(r["energy"] - c["energy"])
        df = max(abs(x - y) for v, w in zip(r["forces"], c["forces"]) for x, y in zip(v, w))
        e64 = 2e-5 if kind == "pbc" else 1e-5
        emax, fmax = (e64, 5e-5) if dtype == "f64" else (max(e64, 1e-6 * n), 1e-4)
        ok = de <= emax and df <= fmax
        print(json.dumps(dict(
            reference=r["path"], candidate=c["path"], dtype=dtype, threads=c.get("threads"),
            frame=c["index"], natoms=n, edges=c["edges"], energy_error_eV=de, energy_limit_eV=emax,
            max_force_error_eV_A=df, force_limit_eV_A=fmax, passed=ok)))
        require(ok, "EF accuracy failed")
    require(count > 0, "empty input")


if __name__ == "__main__":
    try:
        main(*sys.argv[1:])
    except (ValueError, KeyError, OSError) as e:
        sys.exit(f"check_ef: {e!r}")
