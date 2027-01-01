#!/usr/bin/env python3
"""Generate fixtures/smoke-v1: a small case with an independently computed golden result.

Standard library only. The outputs come from the defining sums over single
elements with math.fsum, not from the Rust replay, and share no code with it.

    python3 scripts/make_smoke.py OUT_DIR
"""
import hashlib
import json
import math
import random
import struct
import sys
from pathlib import Path

SEED = 234
C = 4  # channels
here = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1])
out.mkdir()
rng = random.Random(SEED)

paths = json.loads((here / "fixtures/layer1_paths.json").read_text())["paths"]
for p in paths:
    for key in ("x_base", "out_base", "w_base"):
        p[key] *= C
XW, YW, OW, WW = 4 * C, 16, 40 * C, 10 * C

# Atom 4 has no edge; atom 0 sends and receives repeatedly, also to an image of
# itself. Reciprocal edges share one radial row.
cell = [[5.0, 0.0, 0.0], [0.5, 6.0, 0.0], [0.0, 0.25, 20.0]]
positions = [[0.0, 0.0, 0.0], [1.5, 0.25, 0.5], [0.5, 2.0, -0.5], [3.0, 1.0, 1.0], [2.5, 3.0, 10.0]]
species = [14, 8, 14, 1, 8]
cutoff = 5.5
half = [(0, 1, (0, 0, 0)), (0, 2, (0, 0, 0)), (0, 3, (0, 0, 0)), (1, 2, (0, 0, 0)),
        (0, 1, (-1, 0, 0)), (0, 0, (1, 0, 0)), (2, 3, (-1, 0, 0))]
edges, row_of = [], {}
for r, (s, d, image) in enumerate(half):
    for e in ((s, d, image), (d, s, tuple(-v for v in image))):
        edges.append(e)
        row_of[e] = r
edges.sort()
N, E, R = len(species), len(edges), len(half)
row = [row_of[e] for e in edges]
vector = []
for s, d, image in edges:
    vector.append([positions[d][k] - positions[s][k] + sum(image[v] * cell[v][k] for v in range(3))
                   for k in range(3)])


def table(rows, width):
    return [[rng.uniform(-1.0, 1.0) for _ in range(width)] for _ in range(rows)]


x, y, w, slope, bar_m = table(N, XW), table(E, YW), table(R, WW), table(R, WW), table(N, OW)
terms = {name: {} for name in ("m", "bar_x", "bar_y", "bar_r")}
for e, (s, d, _) in enumerate(edges):
    for p in paths:
        for i, j, k, value in p["cg"]:
            a = value * p["path_weight"]
            for c in range(C):
                xi = p["x_base"] + c * p["x_dim"] + i
                oi = p["out_base"] + c * p["out_dim"] + k
                wi = p["w_base"] + c
                yi = p["y_base"] + j
                X, Y, W, S, G = x[s][xi], y[e][yi], w[row[e]][wi], slope[row[e]][wi], bar_m[d][oi]
                for name, at, v in (("m", (d, oi), a * X * Y * W), ("bar_x", (s, xi), a * Y * W * G),
                                    ("bar_y", (e, yi), a * X * W * G), ("bar_r", (e, 0), a * X * Y * G * S)):
                    terms[name].setdefault(at, []).append(v)


def total(name, rows, width):
    return [[math.fsum(terms[name].get((r, c), [])) for c in range(width)] for r in range(rows)]


def flat(v):
    return [b for a in v for b in flat(a)] if isinstance(v, (list, tuple)) else [v]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pack(code, v):
    v = flat(v)
    return struct.pack(f"<{len(v)}{code}", *v)


arrays = {}


def put(name, code, data, dims, order, offset=0, strides=None):
    """Store an array; holes of a strided one are filled with NaN that no reader may touch."""
    dense = [1] * len(dims)
    for axis in range(len(dims) - 2, -1, -1):
        dense[axis] = dense[axis + 1] * dims[axis + 1]
    values = flat(data)
    assert len(values) == math.prod(dims), name
    if strides is None:
        strides = dense
    else:
        last = offset + sum((n - 1) * s for n, s in zip(dims, strides))
        holed = [math.nan] * (last + 1)
        for at, v in enumerate(values):
            index = [at // dense[a] % dims[a] for a in range(len(dims))]
            holed[offset + sum(i * s for i, s in zip(index, strides))] = v
        values = holed
    raw = pack(code, values)
    (out / f"{name}.bin").write_bytes(raw)
    dtype = {"d": "f64", "I": "u32", "i": "i32"}[code]
    arrays[name] = dict(file=f"{name}.bin", sha256=sha(raw), dtype=dtype, offset=offset,
                        dims=dims, strides=strides, order=order)


def grouped(node):
    """Edge IDs grouped by a node, each group internally reversed: not the ID order."""
    return sorted(range(E), key=lambda e: (edges[e][node], -e))


feature, weight = "atom, then per segment [channel][component]", "radial row, [path][channel]"
harmonic = "edge ID, real spherical harmonics l = 0, 1, 2, ..."
put("species", "I", species, [N], "atomic number by atom")
put("src", "I", [e[0] for e in edges], [E], "sender by edge ID")
put("dst", "I", [e[1] for e in edges], [E], "receiver by edge ID")
put("image", "i", [e[2] for e in edges], [E, 3], "edge ID, cell vector a/b/c")
put("vector", "d", vector, [E, 3], "edge ID, x/y/z")
put("cell", "d", cell, [3, 3], "cell vector, x/y/z")
put("positions", "d", positions, [N, 3], "atom, x/y/z")
put("row", "I", row, [E], "radial row by edge ID")
put("forward_order", "I", grouped(1), [E], "edge IDs grouped by receiver")
put("reverse_order", "I", grouped(0), [E], "edge IDs grouped by sender")
shuffled = list(range(E))
rng.shuffle(shuffled)
put("production_order", "I", shuffled, [E], "edge IDs in production order")
put("x", "d", x, [N, XW], feature)
# One array with an offset, a padded row and a transposed layout each.
put("y", "d", y, [E, YW], harmonic, offset=3, strides=[YW + 2, 1])
put("w", "d", w, [R, WW], weight, strides=[1, R])
put("w_slope", "d", slope, [R, WW], weight)
put("bar_m", "d", bar_m, [N, OW], feature)
put("m", "d", total("m", N, OW), [N, OW], feature)
put("bar_x", "d", total("bar_x", N, XW), [N, XW], feature)
put("bar_y", "d", total("bar_y", E, YW), [E, YW], harmonic)
put("bar_r", "d", total("bar_r", E, 1), [E], "dE/dr through the layer-1 weights, by edge ID")

graph = sha(b"".join(struct.pack("<II3i", s, d, *image) for s, d, image in edges))
frame = sha(b"mace-ef-frame-v1" + pack("d", cell) + pack("d", positions) + pack("d", [cutoff])
            + bytes([1, 1, 1]) + pack("I", species))
manifest = dict(
    schema="mace-ef-v1", case="smoke", generated=f"scripts/make_smoke.py, random.Random({SEED})",
    sources={}, export_sha256={}, structure_sha256="generated", frame_sha256=frame, frame=0, dtype="f64",
    units=dict(energy="eV", length="angstrom", force="eV/angstrom"), pbc=[True] * 3, cutoff=cutoff,
    image_convention="r = position[dst] + image * cell - position[src]",
    message_boundary="m: receiver sum before density normalization and the post-convolution linear map; "
                     "bar_m: dE/dm at the same place, after their reverse",
    counts=dict(nodes=N, edges=E, rows=R, channels=C, x_width=XW, y_width=YW, out_width=OW, w_width=WW,
                production_rows=R),
    route=dict(requested_radial="generated", radial_path="generated", signatures=[], threads=1,
               cpu_features=[], stress=False),
    graph_sha256=graph, orders_graph_sha256=graph, paths=paths, energy=None, arrays=arrays)
(out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
