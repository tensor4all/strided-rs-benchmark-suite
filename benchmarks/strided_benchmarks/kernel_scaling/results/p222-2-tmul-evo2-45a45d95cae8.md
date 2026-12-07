# Transposed multiply (`tmul_`) timing pass — evo2 (`strided-rs` `45a45d95cae8`)

Timing pass for the transposed-operand `mul_into` / `zip_map2_into` rows added for [tensor4all/strided-rs#285](https://github.com/tensor4all/strided-rs/pull/285) (rows landed in [tensor4all/strided-rs-benchmark-suite#44](https://github.com/tensor4all/strided-rs-benchmark-suite/pull/44), context in [tensor4all/strided-rs-benchmark-suite#43](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/43)). Measured on `evo2` (slot `evo2-w1`) on `2026-12-07` (`12:56–13:02 +09:00`).

> BIOS CPB=Disabled, SMT off (nproc=16, 16 cores), real frequency ~2.4 GHz fixed

## Pinned revisions & environment

- `strided-rs`: `45a45d95cae8e9e53a232f59d937ff37222a2c73` (`45a45d95cae8`)
- `strided-rs-benchmark-suite`: `6943d16b36b26856a55872db942a02be2ca05b2e` (`6943d16b36b2`)
- Rust toolchain: `rustc 1.100.0`
- Julia toolchain: `julia 1.13.4` (`Strided 2.6.1` / `StridedViews 0.5.2`)
- Harness: `benchmarks/strided_benchmarks/kernel_scaling/run.sh`
- Environment variables:
  - `BENCH_FILTER=tmul_`
  - `BENCH_RUNS=11` (timed samples per rep; 5 reps are committed under `rep1/`–`rep5/`, and the summary table reports the 5-rep median of those per-rep medians)
  - `BENCH_WARMUP=2`
  - `KERNEL_SCALING_SHRINK=1`
  - `RUSTFLAGS="-C target-cpu=native"`
- CPU pinning & thread counts:
  - 1T: `taskset -c 2` (`RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `JULIA_NUM_THREADS=1`)
  - 4T: `taskset -c 0-3` (`RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`, `JULIA_NUM_THREADS=4`)
- Repetition order: 5 interleaved repetitions, strict per-rep order `Rust 1T -> Rust 4T -> Julia 1T -> Julia 4T`
- Host condition caveat: `BIOS CPB=Disabled, SMT off (nproc=16, 16 cores), real frequency ~2.4 GHz fixed`

## Host telemetry

| Point | Timestamp | `nproc` | 1-core `scaling_cur_freq` median | Notes |
|---|---|---:|---|---|
| START | `2026-12-07T12:56:52+09:00` | 16 | `2397319 kHz` (`2.3973 GHz`) | `2.3973 GHz` set |
| END | `2026-12-07T13:02:18+09:00` | 16 | `2392084 kHz` (`2.3921 GHz`) | — |

## 5-rep median summary

Values are 5-rep medians across the 5 committed reps (`rep1/`–`rep5/`, each rep taking the median of `BENCH_RUNS=11` timed samples), mechanically recomputed into `median_over_5_reps/*.csv` via `python3 benchmarks/strided_benchmarks/kernel_scaling/recompute_tmul_medians.py` and corroborated line-for-line against the full 800-line `run.log`. Reported as `ms / ns per element`; the final column is the ratio `mul_into / julia_strided` (`< 1.00x` means Rust `mul_into` is faster).

| case | T | `mul_into` | `zip_map2_into` | `julia_base` | `julia_strided` | `mul_into/julia_strided` |
|---|---:|---|---|---|---|---:|
| `tmul_f64_2048x2048_bt` | 1 | 12.967 / 3.092 | 13.019 / 3.104 | 73.827 / 17.602 | 28.196 / 6.723 | 0.46x |
| `tmul_f64_2048x2048_bt` | 4 | 11.237 / 2.679 | 11.283 / 2.690 | 76.630 / 18.270 | 8.121 / 1.936 | 1.38x |
| `tmul_c64_2048x2048_bt` | 1 | 25.445 / 6.067 | 25.664 / 6.119 | 105.505 / 25.154 | 81.122 / 19.341 | 0.31x |
| `tmul_c64_2048x2048_bt` | 4 | 6.950 / 1.657 | 6.602 / 1.574 | 108.993 / 25.986 | 25.151 / 5.997 | 0.28x |
| `tmul_f64_2048x2048_at` | 1 | 12.605 / 3.005 | 12.801 / 3.052 | 45.380 / 10.819 | 28.484 / 6.791 | 0.44x |
| `tmul_f64_2048x2048_at` | 4 | 9.494 / 2.263 | 9.554 / 2.278 | 43.338 / 10.333 | 8.060 / 1.922 | 1.18x |
| `tmul_c64_2048x2048_at` | 1 | 22.762 / 5.427 | 22.416 / 5.344 | 92.115 / 21.962 | 50.352 / 12.005 | 0.45x |
| `tmul_c64_2048x2048_at` | 4 | 6.515 / 1.553 | 6.479 / 1.545 | 95.483 / 22.765 | 17.502 / 4.173 | 0.37x |
| `tmul_f64_32x32x32x32_bt` | 1 | 2.884 / 2.750 | 2.936 / 2.800 | 9.374 / 8.939 | 5.141 / 4.903 | 0.56x |
| `tmul_f64_32x32x32x32_bt` | 4 | 0.714 / 0.681 | 0.725 / 0.692 | 9.360 / 8.927 | 1.087 / 1.037 | 0.66x |
| `tmul_c64_32x32x32x32_bt` | 1 | 5.481 / 5.227 | 5.593 / 5.334 | 9.469 / 9.030 | 4.419 / 4.215 | 1.24x |
| `tmul_c64_32x32x32x32_bt` | 4 | 1.485 / 1.416 | 1.558 / 1.486 | 9.582 / 9.138 | 1.335 / 1.273 | 1.11x |
| `tmul_f64_32x32x32x32_at` | 1 | 2.950 / 2.813 | 3.009 / 2.870 | 9.318 / 8.886 | 3.901 / 3.720 | 0.76x |
| `tmul_f64_32x32x32x32_at` | 4 | 0.717 / 0.684 | 0.729 / 0.695 | 9.306 / 8.875 | 1.089 / 1.038 | 0.66x |
| `tmul_c64_32x32x32x32_at` | 1 | 5.284 / 5.039 | 5.518 / 5.263 | 9.528 / 9.086 | 4.096 / 3.907 | 1.29x |
| `tmul_c64_32x32x32x32_at` | 4 | 1.587 / 1.514 | 1.561 / 1.489 | 9.464 / 9.026 | 1.226 / 1.169 | 1.29x |

## Gate result and findings

Running `python3 benchmarks/strided_benchmarks/kernel_scaling/gate.py --report-only` on the 5-rep medians produces **2 flags**, both scaling flag `(a)` (4T speedup `< 1.3x` bar) on `tmul_f64_2048x2048_bt` 4T, and **zero `(d)` Rust-vs-Julia flags**:

- `(a)` `tmul_f64_2048x2048_bt` 4T: `mul_into` 1T/4T = `1.15x` (`< 1.3x`)
- `(a)` `tmul_f64_2048x2048_bt` 4T: `zip_map2_into` 1T/4T = `1.15x` (`< 1.3x`)

These two flags are recorded as **open findings to investigate**:

- **Unexplained bimodality on `tmul_f64_2048x2048_bt` 4T**: this committed 5-rep run has a 5-rep median of `11.237 ms` (`mul_into`, per-rep medians `12.920`, `10.676`, `11.237`, `4.659`, `12.111 ms`) and `11.283 ms` (`zip_map2_into`, per-rep medians `12.835`, `10.535`, `11.283`, `5.081`, `12.165 ms`), while a separate, uncommitted `-fresh-` rerun (`p222-2-tmul-evo2-fresh-45a45d95cae8`, `13:11:30`–`13:17:16 +09:00`) observed `5.907 ms` vs `11.237 ms` here. No hardware-counter or page-placement data was collected to establish a root cause, so the bimodality remains unexplained.
- **Rust vs. Julia summary**:
  - Rust `mul_into` beats `julia_base` on all 16 rows.
  - Compared with `julia_strided`: `julia_strided` is faster on the `2048x2048` `f64` 4T rows (`8.121` vs `11.237 ms`, `1.38x` for `bt`; `8.060` vs `9.494 ms`, `1.18x` for `at`) and on the `32x32x32x32` `c64` rows (`1.11x–1.29x`), all well below the `2.0x` gate `(d)` threshold (zero `(d)` flags). Rust `mul_into` is faster on all `2048x2048` `c64` rows (`0.28x–0.45x`), all `2048x2048` `f64` 1T rows (`0.44x–0.46x`), and all `32x32x32x32` `f64` rows (`0.56x–0.76x`).

## Raw data provenance

Source: `/home/shinaoka/projects/workers/.archive/evo2-w1-evo2-w1-2026-12-07-6/strided-rs-benchmark-suite/data/results/p222-2-tmul-evo2-45a45d95cae8/` (archived from `evo2-w1`), produced on host `evo2` against `strided-rs` `45a45d95cae8e9e53a232f59d937ff37222a2c73`.

The `-fresh-` re-run (`p222-2-tmul-evo2-fresh-45a45d95cae8`, `13:11:30`–`13:17:16 +09:00`, 4T `tmul_f64_2048x2048_bt` `5.907 ms` vs `11.237 ms` here) is a separate run whose raw CSVs are not committed here; both observed values are noted above while the bimodality remains unexplained.

Verification: `python3 benchmarks/strided_benchmarks/kernel_scaling/recompute_tmul_medians.py --check` confirms that all 20 committed `rep1/`–`rep5/` CSVs match the 20 `[stdout]` blocks in the full 800-line `run.log` (START telemetry through REP 5 JULIA 4T and END telemetry), that `median_over_5_reps/*.csv` are the exact 5-rep medians of `rep1/`–`rep5/`, and that the 16-row summary table above matches `median_over_5_reps/*.csv`.

Committed files: **25** (`git ls-files benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8`):

```text
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/median_over_5_reps/julia_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/median_over_5_reps/julia_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/median_over_5_reps/rust_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/median_over_5_reps/rust_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep1/julia_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep1/julia_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep1/rust_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep1/rust_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep2/julia_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep2/julia_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep2/rust_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep2/rust_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep3/julia_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep3/julia_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep3/rust_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep3/rust_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep4/julia_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep4/julia_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep4/rust_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep4/rust_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep5/julia_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep5/julia_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep5/rust_1t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/rep5/rust_4t.csv
benchmarks/strided_benchmarks/kernel_scaling/results/p222-2-tmul-evo2-45a45d95cae8/run.log
```
