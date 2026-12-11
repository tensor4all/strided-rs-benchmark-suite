# MACE layer-1 CG A/B: `strided-multilinear` vs `llmlip.rs`

Compares `strided-multilinear` with `mizukami-group/llmlip.rs` on the
MACE-MP-0b3 layer-1 tensor-product block (`conv_tp`: CG forward + VJP), the
hotspot from [tensor4all/tenferro-rs#2412](https://github.com/tensor4all/tenferro-rs/issues/2412).
Adopted from the `benchmarks/strided-491-mace-ab` harness in
[tensor4all/strided-rs](https://github.com/tensor4all/strided-rs) as a
first-class suite page for
[tensor4all/strided-rs-benchmark-suite#60](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/60).

Nothing here is part of the library: the crate is standalone (`[workspace]` in
its `Cargo.toml`), so the suite root does not build it and it cannot affect a
released artifact.

## What is compared

| Side | Source |
|---|---|
| candidate | the `strided-rs` checkout linked as `target/mace-layer1-ab/strided-rs` (the tree whose hash is recorded beside every table) |
| baseline | `mizukami-group/llmlip.rs` at `6bfb0418` plus the local-only `bench-api` patch, linked as `target/mace-layer1-ab/llmlip.rs` |

Both sides read the same buffers. The harness never materializes the
`[E, 5120]` forward intermediate for the strided side (that is the point of the
comparison); each record reports its size as `intermediate_mib_excluded`.

## Cells

All 16 combinations are one process per cell:

| dimension | values |
|---|---|
| plan | `cg-fwd`, `cg-vjp` |
| dtype | `f32`, `f64` |
| threads | 1T, 4T |
| topology | 128 atoms, 1024 atoms (diamond-Si supercells, `[2,2,4]` and `[4,4,8]`) |

The graph is llmlip's own neighbour list, with 46 average neighbours; the
layer-1 descriptor is the MACE-MP-0b3 `conv_tp` block (128 features, `in1` 512,
`in2` 16, 10 output blocks, 86 CG entries per feature, 40 output slots). The
`cg-vjp` cell times the three split VJP plans and the one-pass fused VJP; the
published ratio uses the fused plan, and `strided_split_total_ns` gives the
three-call basis.

## Files

| path | what it is |
| --- | --- |
| `src/topo.rs` | diamond-Si supercells (128 / 1024 atoms) and llmlip's neighbour list |
| `src/cg.rs` | the layer-1 descriptor, the five multilinear plans (`fwd`, the three split VJPs, the one-pass VJP), both sides' call sites |
| `src/lib.rs` | shared buffers, sequence-valued inputs, comparison helpers |
| `src/measure.rs` | counting allocator, `VmHWM`, warmup + median-of-15 |
| `src/main.rs` | one cell per process: `--cell cg-fwd\|cg-vjp --dtype f32\|f64 --threads N --atoms 128\|1024` |
| `src/bin/topology_cost.rs` | optional strided-rs#544 binary: measures what one new graph costs a plan next to one `execute_into` (no `#544` output records are committed under `results/`) |
| `tests/fidelity.rs` | published counters, both sides agree on **every node** within the per-dtype scale-relative tolerance in f32 and f64, the strided side is bitwise 1T/4T invariant for the forward and each VJP, all three VJPs and the one-pass VJP agree with their sum, a perturbation test that the comparisons are not node-0 only |
| `tests/alloc.rs` | the zero-allocation gates, in their own test binary (the counters are process-wide) |
| `tests/scratch.rs` | the per-worker scratch sizes the five plans ask the caller to supply |
| `llmlip-bench-api.diff` | the vendored llmlip patch: a `bench-api` feature exposing the private layer-1 kernel |
| `setup.sh` | links the two checkouts under `target/mace-layer1-ab/`, clones llmlip at the pin, applies the patch idempotently |
| `run.sh` | `setup`, `test`, `build`, `campaign`, `summarize` |
| `campaign.sh` | all 16 cells, one process each, anchors at both ends |
| `summarize.py` | renders the last record of every cell as a Markdown or CSV table |
| `results/` | JSONL raw records, host/load/command logs, and inherited records |

Three inherited directories under `results/` are carried verbatim from the
upstream strided-rs#522 campaigns so the adopted page starts with the same
evidence the upstream harness had; they are **not** new runs:

* `results/522-rebaseline/` — x86-64 (EVO-X2, AMD Ryzen AI MAX+ 395, Linux
  `7.0.0-42-generic`), `strided-rs` `03e8760`.
* `results/522-x86/` — x86-64 on the same EVO-X2 host (AMD Ryzen AI MAX+ 395,
  Linux `7.0.0-42-generic`), `strided-rs` `131baaa`. Its inherited `host.txt` is
  an unlabelled 5-line raw dump without a platform name; the host identification
  comes from the upstream #522 campaign.
* `results/522-parity/` — inherited from upstream together with the committed
  x86-64 inputs above, comparing x86-64 (EVO-X2, AMD Ryzen AI MAX+ 395) against
  Apple M5 Max (macOS). `522-parity-table.py` also reads `496-after`,
  `500-before4`, and `500-after7`, which are not committed here, so only the
  x86-64 "after" column (and the x86-64 rows of the fourth f64 -> f32 table) and
  the third table (`131baaa` vs `03e8760`) can be regenerated from what is
  committed in `results/`.

## External checkouts and the llmlip patch

The tracked manifest uses stable relative paths
(`../../../target/mace-layer1-ab/strided-rs`,
`../../../target/mace-layer1-ab/llmlip.rs`) and `setup.sh` creates the links:

```sh
cd benchmarks/strided_benchmarks/mace_layer1_ab
STRIDED_RS_DIR=/path/to/strided-rs ./setup.sh
# without LLMLIP_DIR, llmlip.rs is cloned into target/mace-layer1-ab/llmlip.rs,
# checked out at 6bfb0418, and llmlip-bench-api.diff is applied.
# With LLMLIP_DIR=/path/to/an/existing/checkout, setup.sh links that instead.
```

The patch adds a `bench-api` feature, gates `pub mod bench_api` in `mace.rs`,
and returns the nonzero scalar-symmetric-contraction entry lists used by the
descriptor. It changes no existing code path and was never pushed upstream. The
recorded baseline pins llmlip at `6bfb0418`; `git apply --check` on a clean
checkout is the gate. If your checkout is at another commit, verify the patch
applies and record the llmlip hash with the results.

## Build, gate, run

```sh
cd benchmarks/strided_benchmarks/mace_layer1_ab
./run.sh test                  # setup + cargo test --release (the fidelity and allocation gates)
./run.sh build                 # setup + cargo build --release
./run.sh campaign              # all 16 cells -> results/*.jsonl and results/campaign.txt
python3 summarize.py results   # the table in this page
cargo run --release --bin topology_cost -- --dtype f64 --atoms 1024  # optional #544 topology-cost binary
```

The suite root gate is `cargo test` in the repository root; it does not build
this standalone crate. Run the page gate as well before publishing:

```sh
(cd benchmarks/strided_benchmarks/mace_layer1_ab && ./run.sh test)
```

`run.sh test` is the gate quoted in the pull request that adopted this page.

Each cell prints one JSON record and appends it to
`results/<cell>-<dtype>-<threads>T-<atoms>.jsonl`, so a re-run keeps history.
`campaign.sh` writes `results/campaign.txt` (transcript + anchor drift) and
`results/host.txt` (host, CPU count, load, cache topology); the inherited
`results/522-rebaseline/host.txt` and `results/522-x86/host.txt` predate
`campaign.sh`'s format (`522-rebaseline/host.txt` uses the older upstream
`kernel`/`cpu`/`commit`/`boost`/`build`/`llmlip` layout without
`nproc`/`load`/`l3`, and `522-x86/host.txt` is an unlabelled 5-line dump).

## Measurement protocol

* **One L3 domain per cell.** The measured CPUs come from `taskset`. The suite
  default is `ONE=0`, `FOUR=0-3`; check the host first and override them
  (`ONE=4 FOUR=4-7 ./campaign.sh`) when core 0 or the 0-3 set is occupied. The
  inherited #522 records used `ONE=4`, `FOUR=4,5,6,7` because foreign processes
  were pinned to core 0 on that host. The campaign shell can be kept off the
  measured domain with `taskset -c <observer-cpus> ./campaign.sh`.
* **Hosts without `taskset` (macOS).** macOS has no per-thread core binding.
  `campaign.sh` auto-detects that (`PIN=0`), runs the cells unpinned and records
  `pin=0`; `PIN=1` requires `taskset`, `PIN=0` forces the unpinned protocol.
  Thread counts still bound each side, but a 4T cell can be scheduled on either
  core class, so read the within-cell ratio and the anchor guard, not a single
  absolute 4T figure.
* **Thread count, not affinity, on both sides.** llmlip dispatches through
  rayon's global pool, so `main.rs` pins that pool to `--threads`; otherwise
  "1T" would be many threads on one core and llmlip's 4T scaling would look
  superlinear.
* **Round-robin, not one side after the other.** `measure::interleaved` times
  side 0, side 1, ... once per sample, so no side sits in a different slice of
  the machine's drift. An anchor cell is re-measured at both ends and the
  campaign is rejected when the two ends disagree by more than 15 %.
* **Median of 15 samples**, warmed until one timed round spans `--target-ms 20`.
  Each cell is a fresh process, so `VmHWM` is a peak, not a residue.
* **Exact allocation accounting.** Records carry `alloc_bytes_total` /
  `alloc_calls_total` beside the per-call figures. The counting allocator is
  installed in `src/lib.rs`, so the tests count too; the counters are
  process-wide, which is why the allocation gates have their own binary.
* **The `Exec` mint is quantified, not removed.** The strided side mints one
  `Exec` per call inside the timed closure; `exec_new` reports its share
  (about 1.7-2.4 ns) so a reader can see how much of a cell is token
  construction. It is not subtracted.
* **A new graph per call.** The multilinear plans take the topology per call
  (`retopologize`); the allocation gates cover both the warm and the
  new-graph paths.
* **Never run cells concurrently, and never publish a baseline from a loaded
  host or with boost on.** The suite `AGENTS.md` rules apply.

## Results

The table below is **inherited evidence, not a new baseline**. It is the
`results/522-rebaseline/` campaign recorded on 2026-11-28 against strided-rs
`03e8760c6c5b24c0cec3523dcf8a04c293b828d0` with llmlip `6bfb0418`. Host: EVO-X2, AMD Ryzen AI MAX+ 395 (32 logical
CPUs), Ubuntu, performance governor with boost on; 1T on cpu 4, 4T on cpus 4-7,
observer on 8-15,24-31, `SETTLE=5`. That host ran with boost on, so these
numbers are context and do not satisfy this suite's baseline rule; no evo
baseline is claimed from them. `ratio` is strided / llmlip (lower is better for
strided). `check rel/scale` is the largest relative disagreement on the
published scale. Regenerate with `python3 summarize.py results/522-rebaseline`.

| cell | dtype | threads | atoms | strided ms | llmlip ms | ratio | split ms | check rel/scale | strided alloc B/call |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cg-fwd | f32 | 1T | 128 | 9.269 | 34.628 | 0.2677 | — | 2.562e-07 | 0.000 |
| cg-vjp | f32 | 1T | 128 | 26.835 | 45.793 | 0.5860 | 29.092 | 9.975e-07 | 0.000 |
| cg-fwd | f32 | 4T | 128 | 2.497 | 8.888 | 0.2809 | — | 2.562e-07 | 25.333 |
| cg-vjp | f32 | 4T | 128 | 7.013 | 12.029 | 0.5830 | 8.069 | 9.975e-07 | 50.667 |
| cg-fwd | f64 | 1T | 128 | 16.164 | 77.780 | 0.2078 | — | 6.362e-16 | 0.000 |
| cg-vjp | f64 | 1T | 128 | 43.517 | 195.293 | 0.2228 | 53.404 | 2.196e-15 | 0.000 |
| cg-fwd | f64 | 4T | 128 | 4.459 | 10.319 | 0.4321 | — | 6.362e-16 | 25.333 |
| cg-vjp | f64 | 4T | 128 | 11.814 | 34.643 | 0.3410 | 14.549 | 1.182e-15 | 50.667 |
| cg-fwd | f32 | 1T | 1024 | 92.850 | 280.103 | 0.3315 | — | 2.981e-07 | 0.000 |
| cg-vjp | f32 | 1T | 1024 | 219.845 | 429.841 | 0.5115 | 253.994 | 1.168e-06 | 0.000 |
| cg-fwd | f32 | 4T | 1024 | 27.529 | 72.074 | 0.3820 | — | 2.981e-07 | 0.000 |
| cg-vjp | f32 | 4T | 1024 | 57.872 | 161.667 | 0.3580 | 67.798 | 1.168e-06 | 0.000 |
| cg-fwd | f64 | 1T | 1024 | 144.793 | 633.942 | 0.2284 | — | 4.626e-16 | 0.000 |
| cg-vjp | f64 | 1T | 1024 | 377.259 | 1559.929 | 0.2418 | 446.295 | 2.797e-15 | 0.000 |
| cg-fwd | f64 | 4T | 1024 | 39.614 | 86.717 | 0.4568 | — | 4.626e-16 | 0.000 |
| cg-vjp | f64 | 4T | 1024 | 97.543 | 262.797 | 0.3712 | 110.832 | 1.554e-15 | 0.000 |

Reading, scoped to this inherited campaign:

* `strided` is faster than llmlip in every cell: ratio 0.208-0.586, with the
  largest advantage in f64 1T (0.208-0.242) and the smallest in f32 VJP 1T
  (0.511-0.586).
* The fused VJP is 7.8-18.8 % faster than the sum of the three split calls
  across the eight VJP cells (12.0-15.5 % in the 1024-atom cells); the
  `split ms` column is the three-call basis.
* The `25.333` / `50.667` B/call entries in the 4T 128-atom cells are the
  pool's lazy per-worker first touch (one or two 1 520-byte allocations during
  the warmed window), not a per-call allocation; every other cell reports zero.
  `tests/alloc.rs` pins the steady-state zero.
* The strided side's f64 1T forward is 16.2 ms at 128 atoms and 144.8 ms at
  1024; the 4T scaling is 3.6x and 3.7x respectively.

## Baseline status on evo

No evo baseline is published yet. The inherited records above are from **evo2**
(AMD Ryzen AI MAX+ 395), not from the Ryzen AI 9 HX 470 host called evo, and
they are at `03e8760c6c5b24c0cec3523dcf8a04c293b828d0`, not at the current suite checkout. To record the evo
baseline, run the following on an idle evo (boost off, no other recorder or
worker active), after checking `uptime` and the foreign-process sweep:

```sh
cd benchmarks/strided_benchmarks/mace_layer1_ab
STRIDED_RS_DIR=/path/to/strided-rs ./setup.sh
./run.sh test
ONE=<1T-cpu> FOUR=<4T-cpus> SETTLE=5 ./campaign.sh
python3 summarize.py results
```

The campaign itself takes about 4 minutes on the recorded evo2 host (3 min 39 s
from the first anchor to `=== done`, with `SETTLE=5`); add the first release
build, roughly 5 minutes. The result is a new `results/cg-*.jsonl`,
`results/campaign.txt` and `results/host.txt`; record the strided-rs hash printed
in `results/campaign.txt` beside the table and commit those files.
