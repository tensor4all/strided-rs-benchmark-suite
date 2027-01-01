#!/usr/bin/env python3
"""The predeclared 12-frame sequence of an input: make_sequence.py INPUT.extxyz OUT.extxyz

Frame f moves coordinate i (row-major over atoms and x, y, z) of the first
structure by 0.02 sin(0.37 f + 0.73 i) angstrom, as `ef time` does.
"""
import math
import sys

source, out = sys.argv[1:]
with open(source) as f:
    lines = f.read().splitlines()
n = int(lines[0])
atoms = [line.split() for line in lines[2:2 + n]]
assert "properties=species:S:1:pos:R:3" in lines[1].replace("Properties", "properties"), "species and positions first"
with open(out, "x") as f:
    for frame in range(12):
        print(n, lines[1], sep="\n", file=f)
        for a, (symbol, *fields) in enumerate(atoms):
            xyz = [float(v) + 0.02 * math.sin(0.37 * frame + 0.73 * (3 * a + k)) for k, v in enumerate(fields[:3])]
            print(symbol, *map(repr, xyz), file=f)
