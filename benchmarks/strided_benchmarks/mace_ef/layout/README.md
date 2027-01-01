# Index updates, copies and small products around the layer-1 kernels (`mace_ef/layout`)

What is left to gain between the kernels of the second MACE-MP-0b3 interaction
once they are composed
([#91](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/91), for
[strided-rs#667](https://github.com/tensor4all/strided-rs/issues/667) and
[strided-rs#668](https://github.com/tensor4all/strided-rs/issues/668))? The
study composes released or pinned libraries; it adds no graph type, scheduler or
GEMM to any of them. Cases, gates and the protocol are those of the
[parent page](../README.md).

## Decisions

| question | decision | evidence (f32, 1 worker) |
| --- | --- | --- |
| topology reuse | Use `RunIndex` as it is. Reuse is for correctness, not speed. | A complete refresh of the record costs 0.07 ms of a 48 ms layer at 128 atoms and 0.98 ms of 374 ms at 1024; an unchanged frame is recognized in 0.02 ms. No graph change compiles a `SegPolyPlan`. |
| packing of `m` | Keep the existing path. No new layout option. | Packing tiles next to their product against the detour through the model's order: 0.983 [0.976, 0.992] of the layer, gate 0.80. The orders that make the projection free of copies slow the convolution's reverse by more than they save. |
| packing of `x` | No library change. A caller may copy `x` once per node. | The forward layer passes the gate at 128 atoms (0.691 [0.682, 0.701]) and on the held-out 1024 atoms (0.765 [0.757, 0.790]), not on the mixed case (0.802). The whole layer does not pass: 0.831, 0.911 and 0.911. |
| small GEMM | No microkernel and no new API. | One dense product per group is the fastest on Si128 and on the mixed case. At `d = 1` and 3 it loses to a plain loop by 0.3 to 0.4 µs per product, at 7 it wins. 44 of the 339 products of the mixed case have `d <= 3`. |
| library gap | One, already known: [strided-rs#666](https://github.com/tensor4all/strided-rs/issues/666), open PR [strided-rs#671](https://github.com/tensor4all/strided-rs/pull/671). | Returning `bar_r` instead of `bar_w` takes 91 % less workspace at 1024 atoms, but takes 2.7 times as long as the control with the released kernel. With #671 it takes 0.833 and 0.925 of the control's time and passes the memory gate. |

No follow-up issue was filed: the only isolated gap has one.

## Run it

```bash
./run.sh test              # generated cases, no model or checkout
./run.sh check             # needs the fixtures of `../run.sh capture`
CPUS=4-11 ./run.sh time OUT_DIR
```

| file | what it is |
| --- | --- |
| `src/topology.rs` | the per-frame record: edge list, both `RunIndex`, inverse maps, exact radial rows |
| `src/lifecycle.rs` | one record and one compiled layer followed through eight frames |
| `src/conv.rs` | the convolution and its reverse as two `SegPolyPlan` |
| `src/pack.rs` | the three message orders and their conversions |
| `src/linear.rs` | the projection after the convolution, five ways |
| `src/layer.rs` | the ten joined sides |
| `src/moment.rs` | the first interaction's products with `d` edges each |
| `src/force.rs` | harmonics with Jacobian and the force sum |
| `src/verify.rs`, `tests/` | f64 explicit loops, gates, faults |
| `src/case.rs` | generated graphs: mixed species, star, isolated atoms |
| `scripts/campaign.py`, `scripts/summarize.py` | sequential timing with a noise gate, tables |

It is a crate of its own because `../adapter/Cargo.lock` has to equal the
lockfile of llmlip.rs. The historical
[`mace_layer1_ab`](../../mace_layer1_ab/README.md) page with its
`topology_cost`, `retopologize` and `permute_to_major` is unchanged; its
compute-only numbers are not comparable with the joined ones here.

## The record of a frame

`Topology::update` takes species, `(src, dst, image)` and displacements.

- It checks the whole frame first, builds what changed in a second set of
  buffers and swaps them in last. A bad frame changes nothing.
- Identity is the content of the edge list, never its length. Equal edges keep
  both run indexes; any other list rebuilds both and the two inverse maps, and
  each round trip run row → edge → run row is checked.
- A radial row is shared only between equal distance bits and equal (sender,
  receiver) species. Nothing is rounded.
- `generation` counts edge lists. A kernel refuses edge data of another one.

The convolution plans take N, E and the radial row count per call and are never
recompiled. The projection has plans for a tile of 32 nodes and for the rest, so
a new N builds new ones.

## The sides

`m` has 40 segments of C = 128 channels per node. The model stores block `b` of
dimension `d` as `base[b] + c*d + k`; the convolution writes channel rows.

| order of `m` | channel row (node, b, k) | projection |
| --- | --- | --- |
| `Major` | `node*40 + base[b]/C + k` | four views with stride, or a copy |
| `Order` | the same node row, sorted by (ℓ, k, multiplicity) | a copy |
| `Split` | one array per ℓ, `[node, k, (mult, c)]` | dense as it is |

| side | order | between convolution and projection | `x` | reverse keeps |
| --- | --- | --- | --- | --- |
| `model` (control) | Major | all of `m` to the model's order, then dense tiles | two views | `bar_w` per edge |
| `materialize` | Major | all of `m` to dense, one grouped call | two views | `bar_w` |
| `view` | Major | none, strided contraction | two views | `bar_w` |
| `tile` | Major | 32 nodes to dense next to their product | two views | `bar_w` |
| `order-tile` | Order | the same | two views | `bar_w` |
| `split-grouped` | Split | none, one grouped call | two views | `bar_w` |
| `split-tile` | Split | none, 32 nodes per product | two views | `bar_w` |
| `tile+x` | Major | like `tile` | copied once per node to `[N,4,C]` | `bar_w` |
| `split-tile+x` | Split | like `split-tile` | copied | `bar_w` |
| `tile+x+slope` | Major | like `tile` | copied | `bar_r` only |

Every side reads and writes the same native `x`, `h`, `bar_h` and `bar_x`, and
its conversions are inside its `layer:` stages. The two views of `x` are
`[N,1,C]` with strides `[4C,1,1]` and `[N,3,C]` at offset C with strides
`[4C,1,3]`. Two outputs of a plan cannot share one buffer, so the reverse
writes `bar_x` into compact parts and copies it back, in every side.

## Results

Tables of every side, case and worker count, the records, the plan and the
machine state: [`results/x86-hx470-e444120b`](results/x86-hx470-e444120b/summary.md).
AMD Ryzen AI 9 HX 470, Linux, rustc 1.99.0. `strided-basic` 0.19.6 and
`strided-multilinear` 0.1.3 are strided-rs
`e444120b872dba2a186de3bb5553e3d48f83e8ce`; `@patched` is the same source built
against `eec452ed9ecfe9a18c61d42ebfc424a36b10c5ba` (PR 671, unmerged), by a
local `[patch.crates-io]` that is not committed. cpueinsum is `3b10b9c6`.

**These numbers are diagnostic.** Boost was on and the host was shared. The
reference cell drifted -5.0 % after the 1-worker cells and -4.1 % at the end
(gate 10 %). 16 runs were repeated because other processes took more than 4 % of
their CPUs; that rule does not look at the measured times. The timed binary is
of suite revision `d7eb0a30`; later commits only change lints, the rounding of
stored samples and documentation.

The candidate `tile+x` was chosen on 128 atoms in exploratory runs before the
campaign; no layer had been timed on Si1024. Two earlier starts of the campaign
were stopped by hand to put the 1-worker cells first, before any pair had run.

### Correctness

2,250 of 2,250 comparisons pass on water, Si32, Si128 (f32 and f64, 1 and 4
workers, both builds) and Si1024 (f32, 4 workers, released build): every side
against f64 loops, overwriting and accumulating onto a nonzero `h`, and its
convolution against the captured production tensors. The worst error is 4.0 % of
the limit in f32 and 0.007 % in f64. `./run.sh test` adds shuffled, skewed (one
receiver with 300 edges), edgeless, atomless, mixed-species and isolated-atom
graphs, integer-tagged packing both ways, the inner-product identities, forces
against an edge loop and a finite difference, and eight broken frames, a foreign
run index and stale edge data, which all have to fail without a change.

### Topology

Eight frames with one record, one compiled layer and one workspace; every step
gives the same bits as new objects, for all ten sides at 1 and 4 workers:

| frame | run indexes built | radial keys built | `SegPolyPlan` compiles | projection plan sets built | record allocations, pass 1 / 2 / 3 |
| --- | --- | --- | --- | --- | --- |
| A, with pairs in two images | 2 | 1 | 2 | 1 | 27 / 0 / 0 |
| A reordered | 2 | 1 | 0 | 0 | 28 / 0 / 0 |
| same order, moved | 0 | 1 | 0 | 0 | 0 / 0 / 0 |
| one edge added | 2 | 1 | 0 | 0 | 7 / 7 / 0 |
| one edge deleted | 2 | 1 | 0 | 0 | 0 / 0 / 0 |
| no edges | 2 | 1 | 0 | 0 | 0 / 0 / 0 |
| A again | 2 | 1 | 0 | 0 | 0 / 0 / 0 |
| more atoms | 2 | 1 | 0 | 1 | 12 / 8 / 0 |

Growth continues into the second pass because the record has two sets of
buffers. After warm-up no side allocates in a layer call at one worker, except
`view` (12 to 18 small allocations in the contraction library).

Si128 has 5,888 edges and 3,519 exact radial rows here, not the 2,944 of the
reference diagnostic. 575 of its 2,944 pairs cross a periodic image and have
lengths that differ in the last bits between the two directions, so they do not
share a row. Si1024 has 27,229 rows for 47,104 edges. The ratio is a property of
the coordinates and must not be assumed.

### The joined layer

Si128, f32, ms, one process per row (the gates use the pairs below):

| side | total 1T | conv fwd | linear fwd | linear rev | conv rev | total 4T | copied around the projection, MiB | workspace 1T, MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `model` | 50.7 | 11.7 | 2.45 | 2.49 | 33.5 | 13.0 | 12.0 | 34.9 |
| `materialize` | 49.6 | 12.0 | 2.05 | 2.07 | 33.8 | 13.3 | 7.0 | 35.0 |
| `view` | 49.8 | 12.0 | 2.40 | 2.08 | 33.9 | 13.2 | 0.0 | 33.1 |
| `tile` | 50.6 | 12.2 | 2.04 | 2.27 | 34.0 | 12.9 | 7.0 | 32.4 |
| `order-tile` | 51.6 | 12.0 | 2.05 | 2.40 | 34.6 | 13.0 | 7.0 | 32.4 |
| `split-grouped` | 57.8 | 11.9 | 1.85 | 1.88 | 41.5 | 16.7 | 2.0 | 32.5 |
| `split-tile` | 59.6 | 12.5 | 1.88 | 1.87 | 43.7 | 15.6 | 2.0 | 32.4 |
| `tile+x` | 40.8 | 7.5 | 2.00 | 2.25 | 29.3 | 11.6 | 7.0 | 32.7 |
| `split-tile+x` | 43.9 | 8.4 | 1.87 | 1.81 | 32.5 | 12.4 | 2.0 | 32.7 |
| `tile+x+slope` | 135.0 | 7.6 | 2.00 | 2.26 | 122.5 | 34.2 | 7.0 | 3.9 |
| `tile+x+slope@patched` | 41.2 | 7.2 | 1.99 | 2.21 | 29.3 | 11.2 | 7.0 | 3.9 |

What shrinks and what moves:

- **The projection is 10 % of the layer.** All copies around it are worth at most
  1.2 ms of 51 ms: that is the distance from `model` to `split-tile` in its two
  linear columns. Both multiply 84 million pairs per direction.
- **`Split` moves the cost.** It saves those 1.2 ms and adds 8 to 10 ms to the
  reverse convolution, whose plan then has four `bar_m` inputs. Why that is
  slower was not isolated.
- **A view of `x` is packed per edge, a copy once per node.** With `[N,4,C]` the
  convolution saves 4.2 ms forward and 4.1 ms in reverse.
- **No copies is not fastest.** `view` converts nothing and needs as long as the
  sides that do.
- At 4 workers (3.7 to 4.0 effective) the order of the sides is the same.

Pairs, 12 each, median ratio of the whole layer with the 95 % interval:

| comparison | Si128 | Si1024 (held out) | mixed | Si128 f64 | Si128 4T | Si1024 4T |
| --- | --- | --- | --- | --- | --- | --- |
| `tile+x` / `model` | 0.831 [0.828, 0.840] | 0.911 [0.902, 0.924] | 0.911 [0.898, 0.922] | 0.900 [0.889, 0.901] | 0.888 [0.885, 0.890] | 0.874 [0.872, 0.877] |
| `tile` / `model` | 0.983 [0.976, 0.992] | - | - | - | - | - |
| `tile+x+slope@patched` / `model` | 0.833 [0.820, 0.840] | 0.925 [0.915, 0.927] | - | - | - | - |

The gates: speed asks for a median of at most 0.80 and an upper bound below 1;
memory for at most 1.05 of the time and 25 % less temporary bytes.
`tile+x+slope@patched` holds 3.9 against 34.9 MiB at 128 atoms and 24.9 against
272.9 MiB at 1024. The unchanged control runs equally fast on both strided-rs
revisions: 1.005 [1.000, 1.018]. None of this is a claim about the full
energy/force call.

### Products with a variable edge count

`phi[16,64] = Y^T[16,d] H[d,64]` per receiver and sender species, and both
reverse products. Silicon has one species: 46 edges in every product. The mixed
case (115 atoms, 3 species, a quarter of the sites empty, one isolated atom) has
339 products with 1 to 23 edges. Forward + reverse, f32, 1 worker, ms; each
`d=` row has about 5,888 edges in equal products, already in group order:

| case | loop | `SegPolyPlan` | dense per group | padded to 8 | grouped, per job | grouped, fused | strided runs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Si128 | 3.52 | 5.37 | **0.78** | 0.86 | 1.12 | 1.50 | - |
| mixed | 1.82 | 3.24 | **0.75** | 0.79 | 0.94 | 1.92 | - |
| star: 1000 × d=1, 1 × d=1000 | **0.94** | 2.05 | 1.13 | 1.58 | 1.05 | 3.24 | - |
| d=1 | **3.08** | 7.23 | 5.25 | 8.09 | 5.37 | 18.15 | 4.21 |
| d=3 | **2.54** | 5.83 | 3.14 | 2.88 | 3.12 | 6.49 | 2.58 |
| d=7 | 2.44 | 5.40 | 1.30 | 1.45 | 1.24 | 3.39 | **0.90** |
| d=16 | 2.40 | 5.36 | 0.78 | 1.04 | 0.69 | 1.56 | **0.58** |
| d=31 | 2.39 | 5.27 | 0.65 | 0.82 | 0.57 | 1.18 | **0.50** |
| d=46 | 2.35 | 5.22 | 0.54 | 0.77 | 0.52 | 1.02 | **0.45** |
| d=65 | 2.35 | 5.23 | 0.48 | 0.73 | 0.49 | 0.86 | **0.43** |

- `tile` packs a group's `Y` and `H` next to its product and keeps one plan per
  distinct `d`. Against the existing grouped path with the same workers: 0.786
  [0.770, 0.802] on Si128 and 0.901 [0.885, 0.917] on the mixed case, 0.742 and
  0.766 at 4 workers. That is 0.18 ms or less per call.
- `GroupedExecution::Auto` has no fitted row for this host and selects the
  per-job route, so it has no column. `Fused` is the slowest grouped route here.
  Strided runs win by 10 to 31 % over `tile` at every `d`, but need equal,
  adjacent products.
- Padding saves plans (3 instead of 23 on the mixed case) and costs 41 % more
  arithmetic there; it is never the fastest. Plans for 23 sizes take 0.1 ms, once.
- **The failing shape:** (m, n, k) = (64, 16, d) at `d = 1` and 3. At `d = 1` the
  dense product takes 0.89 µs per group in both directions and the loop 0.52 µs.
  In the mixed case the 44 products with `d <= 3` together lose less than 0.02 ms of a 28 ms
  layer. That does not justify a kernel.
- An empty product is skipped: an overwriting call clears its output, an
  accumulating call leaves it.

The grouped-GEMM work itself is tracked in
[tensor4all-meta#124](https://github.com/tensor4all/tensor4all-meta/issues/124).

### The gap as a tuple

| | |
| --- | --- |
| operation | `bar_r[e] += a * sum_c y[e,j] bar_m[dst,o,c] x[src,i,c] w'[row,k,c]`, four inputs, 86 terms |
| shapes (batch, segments, lanes) | `y` [E,16,1], `bar_m` [N,40,128], `x` [N,4,128], `w'` [R,10,128], `bar_r` [E,1,1]; E = 5,888, N = 128, R = 3,519 |
| strides, elements | [16,1,1], [5120,128,1], [512,128,1], [1280,128,1], [1,1,1] |
| update, alignment | overwrite; ordinary `Vec<f32>`, no alignment promised |
| frequency | once per energy/force call |
| cost | reverse convolution 122.5 ms with strided-multilinear 0.1.3, 29.3 ms with PR 671 |

Without that fix, keep `bar_w` per edge and contract it afterwards, as all other
sides do.

The per-edge packing of a strided `x` lane ([N,3,128], strides [512,1,3], offset
128, read by 5,888 edges from 128 nodes) is not reported as a gap. The caller
removes it with one 0.25 MiB copy per call.

### Not covered

- Any change to strided-rs, cpueinsum or llmlip.rs, and a full energy/force call
  with these sides.
- The density normalization between convolution and projection, left out of every
  side.
- The real projection weights, `bar_h` and the first interaction's `H`: they are
  generated, because the fixtures do not contain them. Shapes, `x`, `y`, `W`,
  `dW/dr` and the graphs are the captured ones.
- A controlled host (boost off, unshared), Apple Silicon, GPUs.
- 4-worker cells of the `d` sweep beyond `d = 1`, and of f64.
- The time to build projection plans after a change of N.
