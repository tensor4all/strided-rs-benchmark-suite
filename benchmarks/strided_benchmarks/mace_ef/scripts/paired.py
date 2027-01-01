#!/usr/bin/env python3
"""Paired-process statistics of protocol A3.

    python3 scripts/paired.py PAIRS.jsonl REFERENCE CANDIDATE STAGE   one comparison
    python3 scripts/paired.py --self-test

The ratio of a pair is candidate median / reference median of one process each;
the result is the median ratio with a 95 % percentile interval from 10,000
bootstrap resamples of the pairs (seed 234), the median ratio of the p95 values,
and the ratio of the total times where the single samples were kept.
"""
import json
import random
import statistics
import sys


def paired(ratios, resamples=10_000, seed=234):
    rng = random.Random(seed)
    n = len(ratios)
    boot = sorted(statistics.median(rng.choices(ratios, k=n)) for _ in range(resamples))
    return dict(pairs=n, median_ratio=statistics.median(ratios),
                low=boot[int(0.025 * resamples)], high=boot[int(0.975 * resamples) - 1])


def load(path, reference, candidate, stage, case=None):
    """(reference, candidate) stages in pair order; a missing half is an error."""
    sides = {}
    with open(path) as f:
        for row in map(json.loads, f):
            if row["stage"]["stage"] == stage and case in (None, row["case"]):
                key = (row["pair"], row["side"])
                if key in sides:
                    raise ValueError(f"two records for {key}")
                sides[key] = row["stage"]
    pairs = sorted({p for p, _ in sides})
    if not pairs or len(sides) != 2 * len(pairs):
        raise ValueError(f"incomplete pairs for {stage}")
    return [(sides[p, reference], sides[p, candidate]) for p in pairs]


def compare(stages):
    out = paired([c["median_ms"] / r["median_ms"] for r, c in stages])
    out["p95_ratio"] = statistics.median(c["p95_ms"] / r["p95_ms"] for r, c in stages)
    totals = [sum(sum(pair[side]["samples_ms"]) for pair in stages) for side in (0, 1)]
    out["total_ratio"] = totals[1] / totals[0] if totals[0] else None
    return out


def self_test():
    flat = paired([0.5] * 12)
    assert (flat["median_ratio"], flat["low"], flat["high"]) == (0.5, 0.5, 0.5)
    spread = paired([0.9 + 0.02 * i for i in range(12)])
    assert spread["low"] < spread["median_ratio"] < spread["high"]
    assert abs(spread["median_ratio"] - 1.01) < 1e-12
    assert spread == paired([0.9 + 0.02 * i for i in range(12)]), "not reproducible"
    stages = [({"median_ms": 2.0, "p95_ms": 4.0, "samples_ms": [1.0, 3.0]},
               {"median_ms": 1.0, "p95_ms": 3.0, "samples_ms": [1.0, 1.0]})] * 12
    c = compare(stages)
    assert (c["median_ratio"], c["p95_ratio"], c["total_ratio"]) == (0.5, 0.75, 0.5)
    print("paired.py: ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        path, reference, candidate, stage = sys.argv[1:]
        print(json.dumps(compare(load(path, reference, candidate, stage))))
