# MACE layer-1 replay and full energy/force check (`mace_ef`)

Two separate instruments for the second MACE-MP-0b3 interaction, built against
[`mizukami-group/llmlip.rs`](https://github.com/mizukami-group/llmlip.rs) at
`1929f8ab` ([#90](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/90)):

- **Layer replay.** The tensors of one *production* energy/force call are
  captured to disk, and every kernel is compared with what that call computed.
- **Full EF call.** Energy and every force component of the complete two-layer
  model, checked against PyTorch f64 and timed by a binary that contains no
  capture code and reads no fixture.

The older [`mace_layer1_ab`](../mace_layer1_ab/README.md) page uses synthetic
activations and llmlip `6bfb0418`. It keeps its own lockfile and is not touched
by this page. **No `strided-rs` candidate is measured on this page**: its tables
are llmlip alone, next to a plain scalar replay that serves as the reference.
[`layout/`](layout/README.md) composes `strided-multilinear` with the index
updates, copies and projection around it, and decides which of them matter.

## Run it

```bash
./run.sh smoke                      # no model, checkout or network
./run.sh build                      # clone llmlip at the pin, patch, two binaries
export DATA=/path/to/data           # models/mp0b.e3rs/, inputs/*.extxyz
./run.sh capture                    # fixtures under target/mace-ef/fixtures
./run.sh check                      # every kernel against the captured call
REFERENCE=DIR ./run.sh ef OUT_DIR   # full EF: f64 against torch, f32 against f64
ONE=4 FOUR=4-7 ./run.sh time OUT_DIR
```

`LLMLIP_REPO` names a local clone to use instead of GitHub, `CASES` selects the
systems, `JOBS` the build jobs (default 4).

| file | what it is |
| --- | --- |
| `src/fixture.rs` | the `mace-ef-v1` format: loader with all checks, writer |
| `src/replay.rs` | direct scalar forward and reverse, fused and with a split `bar_w` |
| `src/check.rs` | the accuracy gates |
| `src/measure.rs` | sampling, allocation counter, effective workers |
| `src/smoke.rs`, `fixtures/smoke-v1/` | the embedded case and its 13 faults |
| `src/main.rs` | `mace-ef smoke \| check DIR \| time DIR [SAMPLES]`, without llmlip |
| `adapter/` | the crate that links llmlip: `ef` (full call) and `layer` (capture, check, time) |
| `adapter/llmlip-ef-capture.diff` | the local capture patch; nothing is sent upstream |
| `scripts/make_smoke.py` | generator of the smoke case, independent of the Rust code |
| `scripts/verify_patch.sh` | the patch changes neither bits nor dispatch |
| `scripts/torch_reference.py`, `check_ef.py`, `make_sequence.py` | PyTorch f64 rows, the EF gate, the 12 moved frames |
| `scripts/campaign.sh`, `paired.py`, `summarize.py` | the timing matrix and its statistics |

## Three things that are not the same

| name in the records | contains |
| --- | --- |
| `inner: …` | the contraction of 64 edges, each with its own gathered row; no indices, packing or aggregation |
| `layer: …` | gather, every layout conversion of that side, contraction, aggregation |
| `ef: …` | neighbor list, radial network, both interactions, readouts, full reverse |

A `layer:` ratio says nothing about an `ef:` ratio. Time the full call.

## The fixture format

A directory with `manifest.json` and flat little-endian arrays. The manifest
records for each array its file, SHA-256, dtype, offset and strides (in
elements), dimensions and component order; and the revisions, the hashes of the
export, structure file and frame, the units, the image convention, all counts,
the 10 coupling paths with their 86 coefficients and path factors, the worker
count and the route the production call took. The loader rejects a wrong
checksum, length, extent, dtype or index, a nonfinite value, a file outside the
directory, and orders that were built for another graph.

- Each directed edge is stored once. Its ID is its rank in `(src, dst, image)`,
  so it depends on no traversal. `forward_order` groups IDs by receiver,
  `reverse_order` by sender, `production_order` is what llmlip used.
- `row` maps an edge to a compact row of `w` and `w_slope` (W and dW/dr).
- `m` is the receiver sum before density normalization and the linear map after
  the convolution; `bar_m` is dE/dm at the same place.
- `bar_r` is only the part of dE/dr that goes through the layer-1 weights.
- The loaded plan keeps the path factor √(2l+1) next to the coefficients; W does
  not contain it. Apply it once.

## Gates

| comparison | limit |
| --- | --- |
| smoke tensors (normalized) | 1e-11 + 1e-10·\|ref\| (f64), 1e-5 + 1e-4·\|ref\| (f32) |
| captured tensors | error ≤ 1e-10 (f64) or 1e-4 (f32) times the sum of the absolute contributing terms; the relative L2 error is reported too |
| production kernel at the captured worker count | the same bits |
| EF f64 against PyTorch f64 | energy 1e-5 eV (molecule) or 2e-5 eV (periodic), force 5e-5 eV/Å |
| EF f32 against the validated f64 | energy max(f64 limit, 1e-6 eV · atoms), force 1e-4 eV/Å |

The smoke case has repeated senders, a node without edges and nontrivial orders.
`smoke` also has to reject 13 broken variants, each for its own reason: among
them a stale order, a truncated array, a wrong normalization and a radial
fallback nobody asked for. A full call with a stress in its result, a radial
path other than the requested one, or a nonfinite number is an error.

## Which llmlip code this is

The build is the portable CPU one (`--no-default-features --features parallel`).

- 1 worker: the reverse materializes `bar_w` and contracts it with dW/dr later.
- 4 workers, enough edges: a fused reverse pulls back to the radial network's
  second hidden layer and never forms `bar_w`.
- The packed kernels with the sender-owned reverse are compiled only on macOS
  with Accelerate. They are **not** covered; the capture refuses that route
  instead of recording something else. Apple Silicon is unverified.
- The interpolated radial path is unavailable in this build. `hermite` fails
  with `RadialModeUnavailable`, which the records keep as a result.
- There is no neighbor cache on this route: every call rebuilds the list. The
  schedule "rebuild at frames 0 and 6" cannot be enforced, so the 12-frame cell
  is marked `matched_rebuild_schedule: false`.

`adapter/Cargo.lock` has the versions of llmlip's own lockfile (`setup.sh`
checks it), and no feature of this page may reach llmlip's dependencies. Both
matter: `serde_json/float_roundtrip` alone moved the f64 forces of llmlip by up
to 5e-16 eV/Å, because its coefficients were then parsed differently.

## Adding a case

[`layout/`](layout/README.md) (topology, packing, small products,
[#91](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/91)) reuses
the pieces as a crate of its own. Inside this one a stage is one
`measure::stage(name, warm, samples, closure)`, a side is one function in
`adapter/src/bin/layer.rs` that returns stages, and `summarize.py` prints any
stage it finds. A `strided-rs` candidate is a third side there. Name its
revision under `sources.strided_rs`, run it through `check` first, and keep its
packing inside its `layer:` stages.

## Results

Records and the full tables: [`results/x86-hx470-1929f8ab`](results/x86-hx470-1929f8ab/summary.md),
with the plan, hashes and machine state stored before the first cell
(`plan.txt`). Host: AMD Ryzen AI 9 HX 470, Linux, pinned to CPU 4 (1T) and CPUs
4–7 (4T) inside one shared L3, rustc 1.99.0, llmlip `1929f8ab`. No `strided-rs`
code was linked, so there is no `strided-rs` hash.

**These numbers are diagnostic.** Boost was on and other jobs used the host. The
anchor drifted 0.8 %. Three stages in which the only worker got less than 0.95
CPU are marked † in the tables and must not be used.

### Accuracy

| check | result |
| --- | --- |
| EF f64 against PyTorch f64, 1T and 4T | 58 of 58 frames pass; worst energy error 1.3e-11 eV, worst force error 4.0e-14 eV/Å |
| EF f32 against f64, 1T and 4T | 58 of 58 frames pass; worst energy error 1.0e-4 eV (1024 atoms, limit 1.0e-3), worst force error 5.9e-6 eV/Å |
| directed edges | 5,888 and 47,104, as required |
| production layer kernels against the capture | 48 of 48 bit-identical |
| scalar replay and split `bar_w` + dot against the capture | 160 of 160 pass; at most 9e-5 (f64) and 4.4e-2 (f32) of the limit |
| capture patch against a clean archive | same energy and force bits and the same dispatch trace at f32/f64, 1T/4T |

The frames are water, benzene and Si with 32, 128 and 1024 atoms, and the 12
moved frames of benzene and Si32.

### Full EF call, llmlip alone, f32, direct radial

Median ms per call:

| case | 128 atoms 1T | 128 atoms 4T | 1024 atoms 1T | 1024 atoms 4T |
| --- | --- | --- | --- | --- |
| unchanged coordinates | 520.8 | 341.1 | 4213.0 | 2694.3 |
| unchanged, input prepared outside the timing | 424.1 | 272.4 | 4186.7 | 2732.7 |
| 12 moved frames | 521.0 | 360.0 | 4224.7 | 2844.1 |
| neighbor list alone | 2.6 | 2.5 | 33.8 | 34.0 |
| effective workers, unchanged coordinates | 1.00 | 1.52 | 1.00 | 1.55 |
| peak live MiB, unchanged coordinates | 108.6 | 68.3 | 868.7 | 546.2 |

Four workers keep only about 1.5 CPUs busy on this route. In 12 alternating
process pairs of llmlip against itself at 128 atoms the median ratio was 1.004
[0.999, 1.005] at 1T and 1.000 [0.997, 1.002] at 4T. A candidate has to differ
by more than that.

### Second interaction, f32, 1T

| stage, ms | llmlip, 128 | scalar, 128 | llmlip, 1024 | scalar, 1024 |
| --- | --- | --- | --- | --- |
| layer: forward | 34.8 | 12.0 | 336.6 | 106.9 |
| layer: reverse, split + dot | 47.7 | 61.4 | 447.6 | 587.9 |
| layer: reverse, fused | not available at 1T | 61.4 | not available at 1T | 513.0 |

Scalar replay / llmlip over 12 alternating process pairs at 128 atoms, with the
95 % bootstrap interval:

| stage | ratio |
| --- | --- |
| layer: forward | 0.337 [0.336, 0.338] |
| layer: reverse, split + dot | 1.290 [1.284, 1.294] |
| inner: forward | 0.329 [0.328, 0.331] |
| inner: reverse with `bar_w` | 1.298 [1.295, 1.302] |

How to read this:

- The plain scalar loop is three times faster than llmlip's portable forward on
  x86, and slower in the f32 reverse. This baseline is not llmlip's optimized
  Apple code, so neither ratio carries over to Apple Silicon.
- The two `layer:` stages of llmlip add up to 16 % (128 atoms) and 19 % (1024
  atoms) of its full call at 1T. No full-call gain follows from a layer ratio,
  and none is claimed.
- Do not compare the 4T `production branch` of the reverse with `split`: it also
  pulls the adjoint back through the last radial matrix, work that `split`
  leaves to the radial reverse outside these stages.

### Not covered

- any `strided-rs` candidate; the scalar replay has one worker, so there is no
  paired 4T layer row;
- Apple Silicon, the packed kernels and the sender-owned reverse;
- the interpolated radial path (unavailable in this build);
- a moved-frame comparison with the rebuild schedule of #90 (unmatched).
