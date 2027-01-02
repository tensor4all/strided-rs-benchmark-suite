# strided-rs-benchmark-suite

Kernel benchmarks for [strided-rs](https://github.com/tensor4all/strided-rs):
permutation, transpose-scale, fused elementwise and dense kernels, each
compared against a credible naive baseline and, where directly comparable,
HPTT, Julia Base and Strided.jl.

The einsum benchmark half (the einsum-benchmark dataset, the
`strided-opteinsum` and OMEinsum.jl runners, and their results) was removed
together with the einsum crates of strided-rs after 0.4.4; it remains in this
repository's git history.

## Benchmark Guides

- [Benchmark index](benchmarks/README.md): entry point for all result pages.
- [Strided benchmarks](benchmarks/strided_benchmarks/README.md)
- [Fused softmax](benchmarks/strided_benchmarks/softmax/README.md): axis-0
  softmax throughput and steady-state allocations for `strided-nn`.
- [Dense CPU kernels](benchmarks/strided_benchmarks/dense_kernels/README.md):
  migrated AXPBY/structural kernels and shared multiply SIMD, with isolated 1T
  instruction windows and nonzero correctness checks.
- [MACE layer-1 CG A/B](benchmarks/strided_benchmarks/mace_layer1_ab/README.md):
  `strided-multilinear` against llmlip.rs on the MACE-MP-0b3 `conv_tp` forward
  and VJP, f32/f64 at 1T/4T and 128/1024 atoms.
- [MACE layer-1 replay and full EF](benchmarks/strided_benchmarks/mace_ef/README.md): captured
  production tensors of the second interaction, and the full energy/force call
  against PyTorch f64; llmlip.rs alone so far.

## Campaign recording

The softmax suite is recorded with [campaign-toolkit](https://github.com/tensor4all/campaign-toolkit):
`benchmarks/campaign.yaml` is the campaign descriptor, `benchmarks/profiles.yaml` holds the
hardware profiles, `benchmarks/suites/softmax.yaml` declares the grid, and
`scripts/softmax_harness.py` is the harness adapter around the suite's `softmax` binary.

```bash
python3 -m pip install -r requirements.txt
python3 -m campaign_toolkit.check_suites .                 # static suite check
bash scripts/setup_extern_deps.sh <strided-rs-checkout>    # or no argument for pins/strided-rs.rev
python3 scripts/record_run.py evo-zen5-12c-smt-off softmax --rehearse-only
python3 scripts/record_run.py <profile> softmax --checkout <strided-rs-checkout>
python3 -m campaign_toolkit.compare_runs <before-run-dir> <after-run-dir>
```

The adapter's `verify` checks each cell's output against an f64 reference
(f32 <= 1e-5, f64 <= 1e-11 absolute), rejects non-positive times, and records
best-of-`--reps` wall times after `--prime-ms` time-based priming. The build
script keeps the resolved `Cargo.lock` beside the binary and records its
SHA-256 in `BUILD_ENV`.

## Bench hosts

Bench host settings come from the toolkit's `campaign_toolkit/hosts.yaml` table
(default `evo2`): the SSH route, expected hostname and `~/work/<campaign>` work
root, selected with `--host <name>` (and `--ssh-route` to override the route) by
the toolkit drivers. Weekly runs stay on `evo2`, and `compare_runs` refuses a
before/after pair recorded on different hosts. To add a host, follow "Add a bench
host" in the toolkit README; no host address or key belongs in this repository.

## Setup

The suite builds against the published strided 0.7.0 crates from crates.io
(`strided-kernel`, `strided-view`, `strided-perm`); no sibling checkout is
needed. To test against a local strided-rs checkout, add a temporary
`[patch.crates-io]` section to `Cargo.toml` pointing those crates (and any
other strided crate they pull in) at `path = "..."` entries in that checkout.

```bash
cargo build --release                      # serial kernels
cargo build --release --features parallel  # Rayon-backed kernels
cargo build --release --features hptt      # HPTT comparison rows
julia --project=. -e 'using Pkg; Pkg.instantiate()'   # Julia comparisons
```

Each benchmark page documents its command lines, thread counts and CPU
pinning. Record the exact strided-rs git hash beside every published table.
