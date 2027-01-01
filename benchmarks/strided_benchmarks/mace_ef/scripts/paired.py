#!/usr/bin/env python3
"""Paired-process statistics of protocol A3.

    python3 scripts/paired.py PAIRS.jsonl REFERENCE CANDIDATE STAGE   one comparison
    python3 scripts/paired.py --self-test

The ratio of a pair is candidate median / reference median of one process each;
the result is the median ratio with a 95 % percentile interval from 10,000
bootstrap resamples of the pairs (seed 234).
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
    """Ratios in pair order. Every process counts; a missing half is an error."""
    sides = {}
    with open(path) as f:
        for row in map(json.loads, f):
            if row["stage"]["stage"] == stage and case in (None, row["case"]):
                key = (row["pair"], row["side"])
                if key in sides:
                    raise ValueError(f"two records for {key}")
                sides[key] = row["stage"]["median_ms"]
    pairs = sorted({p for p, _ in sides})
    if not pairs or len(sides) != 2 * len(pairs):
        raise ValueError(f"incomplete pairs for {stage}")
    return [sides[p, candidate] / sides[p, reference] for p in pairs]


def self_test():
    flat = paired([0.5] * 12)
    assert (flat["median_ratio"], flat["low"], flat["high"]) == (0.5, 0.5, 0.5)
    spread = paired([0.9 + 0.02 * i for i in range(12)])
    assert spread["low"] < spread["median_ratio"] < spread["high"]
    assert abs(spread["median_ratio"] - 1.01) < 1e-12
    assert spread == paired([0.9 + 0.02 * i for i in range(12)]), "not reproducible"
    print("paired.py: ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        self_test()
    else:
        path, reference, candidate, stage = sys.argv[1:]
        print(json.dumps(paired(load(path, reference, candidate, stage))))
