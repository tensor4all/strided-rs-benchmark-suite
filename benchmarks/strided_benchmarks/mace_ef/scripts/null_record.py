#!/usr/bin/env python3
"""One `ef run` row as a record for paired.py: null_record.py PAIR SIDE ROW.jsonl

The first call of the process is the warm-up and is dropped.
"""
import json
import math
import statistics
import sys

pair, side, path = sys.argv[1:]
with open(path) as f:
    row = json.loads(f.readline())
samples = row["samples_ms"][1:]
p95 = sorted(samples)[math.ceil(0.95 * len(samples)) - 1]
print(json.dumps({"pair": int(pair), "side": side, "case": f"{row['natoms']} atoms {row['dtype']} {row['threads']}T",
                  "stage": {"stage": "ef: full call", "median_ms": statistics.median(samples), "p95_ms": p95,
                            "samples_ms": samples}}))
