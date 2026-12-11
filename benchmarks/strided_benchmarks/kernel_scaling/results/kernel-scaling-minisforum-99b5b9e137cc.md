# Single-axis erased plans (`scan_`, `arg`, `norm_`) and the row-set gate — minisforum (`strided-rs` `99b5b9e137cc`)

Screening run for the rows added for [tensor4all/strided-rs-benchmark-suite#45](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/45)
(the single-axis `ErasedScanPlan`, `ErasedArgReducePlan` and `ErasedNormPlan`
cases) and for the completeness check of
[tensor4all/strided-rs-benchmark-suite#41](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/41)
(the gate no longer passes a CSV whose rows are only a subset of what the
harness declares). Both land in one pull request; this directory is the
publication the acceptance criteria of #41 ask for: one complete suite result
(rust and Julia, 1T and 4T, four runs, same host and session) plus the
before/after of the gate on a recorded run.

Measured on `minisforum` (slot `minisforum-w5`) on `2026-12-11`
(`13:48–14:06 +09:00`).

> Screening profile, `BENCH_RUNS=3`, one run per `(language, threads)` and no
> repetitions. Every row is a median of 3 samples of one run, so the tables
> below show what the kernel does, not a confirmed ratio: a pass/fail claim
> about a specific case needs the confirm profile (`BENCH_RUNS=11`, several
> reps) on an idle host.

## Pinned revisions & environment

- `strided-rs`: `99b5b9e137cc627bb7d88e3086d8bbfb4c09c77e` (`99b5b9e137cc`,
  v0.18.1)
- `strided-rs-benchmark-suite`: `4b4057d83d89` plus the branch of this run
- Rust toolchain: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `RUSTFLAGS` unset
  (the harness builds with its own release profile; no `-C target-cpu=native`
  on this host)
- Julia toolchain: `julia 1.13.4` (`Strided 2.6.1`, `StridedViews 0.5.2` from
  the suite's `Manifest.toml`), installed with `juliaup`, `--project=.`
- Harness: `benchmarks/strided_benchmarks/kernel_scaling/run.sh`
- Environment variables: `BENCH_RUNS=3`, `BENCH_WARMUP=1`,
  `KERNEL_SCALING_SHRINK=1`, no `BENCH_FILTER`
- CPU pinning & thread counts:
  - 1T: `taskset -c 6` (`RAYON_NUM_THREADS=1`, `OMP_NUM_THREADS=1`,
    `JULIA_NUM_THREADS=1`)
  - 4T: `taskset -c 4-7` (`RAYON_NUM_THREADS=4`, `OMP_NUM_THREADS=4`,
    `JULIA_NUM_THREADS=4`)
  - set with the harness's `CPUS` variable, so the pin of the rust and the
    Julia runs is the same
- Repetition order: `Rust 1T -> Rust 4T -> Julia 1T -> Julia 4T`, sequential,
  never concurrent

### Why these CPUs

`lscpu -e` on this host (read in the session shell: the `lscpu` and
`/proc/stat` output is quoted prose here, not a committed artifact): CPUs
`0-7` are the P cores (MAXMHZ 2200, no SMT —
`cpu0/thread_siblings_list` is `0`), CPUs `8-23` are the E cores (MAXMHZ
1600). `run.sh` defaults to `CPUS=0` for 1T and `CPUS=0-3` for 4T, which is the
pin of the earlier `tmul` record on `evo2`; a 10 s `/proc/stat` sample before
this session showed CPUs `0,1,2` at 56 %, 62 % and 100 % from a co-tenant, so
that pin would have measured the neighbour. The four P cores `4-7` were at
15 %, 13 %, 4 % and 1 %, all inside the single 36 MB L3, so 1T uses `6` (one
member of the 4T set) and 4T uses `4-7`. The rust rows were re-taken with this
pin; the earlier rust CSVs of the same `strided-rs` revision (pinned to
`0`/`0-3`, `13:24` and `13:28`) are not committed.

## Host telemetry

| Point | Timestamp | load average (1/5/15 min) |
|---|---|---|
| `rust 1T` start | `2026-12-11T13:48:16+09:00` | 6.00 / 6.22 / 5.60 |
| `rust 1T` end | `2026-12-11T13:51:30+09:00` | 3.54 / 5.04 / 5.25 |
| `rust 4T` start | `2026-12-11T13:51:30+09:00` | 3.54 / 5.04 / 5.25 |
| `rust 4T` end | `2026-12-11T13:53:58+09:00` | 3.98 / 4.67 / 5.09 |
| `julia 1T` start | `2026-12-11T13:53:58+09:00` | 3.98 / 4.67 / 5.09 |
| `julia 1T` end | `2026-12-11T14:00:12+09:00` | 1.93 / 2.79 / 4.06 |
| `julia 4T` start | `2026-12-11T14:00:12+09:00` | 1.93 / 2.79 / 4.06 |
| `julia 4T` end | `2026-12-11T14:05:59+09:00` | 2.51 / 2.59 / 3.57 |

`run.log` holds the same lines with the harness output. The load that remains
during the session is a co-tenant job (`t4a_bench`, affinity `0-23`), i.e. it
is spread over 24 CPUs, not pinned. That does not establish that the measured
CPUs were idle: the 10 s `/proc/stat` sample covers CPUs `0-2` only, the
co-tenant is not excluded from `4-7`, and the load average is highest at the
`rust 1T` start (6.00/6.22/5.60), which is the 1T baseline of every ratio
below. What supports a clean CPU `6` is the agreement of same-operation rows
across the two languages — `norm_layer_strided` 119.2 ms (Rust pointer loop)
against 120.6 ms (Julia loop) at 1T — not a quiet-host measurement. The
governor (`powersave` with `intel_pstate/no_turbo=1`, max 2200 MHz, no turbo)
and the `lscpu -e` layout above were read in the session and are not committed
as artifacts, so the absolute numbers are not comparable with the `evo2`
record (~2.4 GHz fixed); only ratios inside this session are.

## Gate on this record

```
$ python3 benchmarks/strided_benchmarks/kernel_scaling/gate.py \
      benchmarks/strided_benchmarks/kernel_scaling/results/kernel-scaling-minisforum-99b5b9e137cc
scope: complete suite, 918 expected row(s), 918 measured
35 flag(s): ...
```

The row-set layer is silent: all four runs cover exactly the rows of their
manifest (280 rust rows each, 179 Julia rows each). The 35 flags are ratio
flags of cases this session did not target, all of them from the screening
profile on this host:

- (b)/(c) `ew_div_c64_contig` 1T and 4T (erased ≈ 3x typed at 1T, 1.26x at 4T),
  `copy_concat_axis1` 1T, `copy_dynslice_rank2` 4T
- (c) `red_{max,min}_axis{0,1}` typed against raw at 1T and 4T (1.6x–2.5x), the
  known `reduce_axis` gap of tensor4all/strided-rs#274
- (d) `replay_perm_r8` 1T (2.8x of Julia) and the four `tmul_*_32x32x32x32_*`
  4T rows (2.1x–3.9x of Julia): small 1–3 ms cases whose 4T median moves with
  the parallel ramp-up; the `tmul` record on `evo2` with `BENCH_RUNS=11` and 5
  reps had no (d) flag there
- (a) `tmul_{f64,c64}_32x32x32x32_{at,bt}` 4T (1.10x–1.20x): same small cases,
  parallel overhead dominates

None of the new `scan_*`, `arg*` and `norm_*` rows is flagged by (a), (b) or
(d).

## The #41 false pass, before and after

`gate-demo/` keeps the inputs and the logs; `gate-demo/make_demo_inputs.py`
rebuilds the inputs from `rust_1t.csv` and `manifest_rust_1t.csv`.

1. The shape the issue reports — a CSV with one measured row:

```
$ python3 <gate.py at HEAD 4b4057d> gate-demo/one_row.csv   # exit 0
no flags
$ python3 gate.py gate-demo/one_row.csv --partial \
      --manifest gate-demo/truncated_manifest.csv           # exit 1
ew_add_f64_contig  1  45.84ms  m
scope: partial, 280 expected row(s), 1 measured
279 absent row(s): ...
```

2. A run that was killed during its last case — the full 1T run minus the four
   `replay_perm_r8` rows, with the manifest of the run unchanged:

```
$ python3 <gate.py at HEAD> gate-demo/truncated.csv         # exit 1
# only ratio flags, the four missing rows are not mentioned
$ python3 gate.py gate-demo/truncated.csv --partial \
      --manifest gate-demo/truncated_manifest.csv           # exit 1
scope: partial, 280 expected row(s), 276 measured
4 absent row(s):
  (m) replay_perm_r8 raw 1T
  (m) replay_perm_r8 replay 1T
  (m) replay_perm_r8 replay_uninit 1T
  (m) replay_perm_r8 typed 1T
```

3. The same rows pass once the manifest matches what was measured
   (`gate-demo/measured.csv` + `gate-demo/measured_manifest.csv`):

```
$ python3 gate.py gate-demo/measured.csv --partial \
      --manifest gate-demo/measured_manifest.csv             # exit 1
scope: partial, 276 expected row(s), 276 measured
12 flag(s): ...        # the ratio flags of those rows, no (m) and no (x)
```

`test_gate.py` runs steps 2 and 3 on these committed files
(`RecordedRunGateTest`: the truncated run fails with the four absent
`replay_perm_r8` rows, the matching manifest has no (m) and no (x)), and checks
that this directory itself covers its 918 declared rows; a complete-suite
directory without manifests is refused, and `--report-only` on a historic
directory (the `before-*`/`after-*` CSVs of the earlier records) reports that
the row-set check was skipped instead of failing for a missing manifest.

## New rows

`raw` is the same access pattern written as a plain pointer loop (the baseline
the erased plan has to beat), `erased` is the plan's `execute`, `Julia` is the
best Julia variant present for that row (one variant in every case here).
Median ms of 3 samples.

| case | T | raw | erased | Julia |
|---|---|---|---|---|
| `argmax_abs_unit_2048x2048` | 1 | 18.02 | 3.06 | 18.25 |
| `argmax_abs_unit_2048x2048` | 4 | 8.10 | 1.66 | 18.16 |
| `argmax_strided_2048x2048` | 1 | 24.35 | 4.73 | 9.83 |
| `argmax_strided_2048x2048` | 4 | 12.16 | 2.46 | 9.82 |
| `argmax_unit_2048x2048` | 1 | 7.61 | 2.95 | 11.62 |
| `argmax_unit_2048x2048` | 4 | 3.90 | 1.56 | 11.58 |
| `argmin_abs_unit_2048x2048` | 1 | 18.00 | 3.02 | 18.22 |
| `argmin_abs_unit_2048x2048` | 4 | 8.09 | 1.63 | 18.18 |
| `argmin_strided_2048x2048` | 1 | 27.01 | 4.69 | 9.86 |
| `argmin_strided_2048x2048` | 4 | 12.30 | 2.43 | 9.82 |
| `argmin_unit_2048x2048` | 1 | 7.62 | 2.94 | 11.61 |
| `argmin_unit_2048x2048` | 4 | 3.96 | 1.54 | 11.61 |
| `norm_layer_strided_2048x2048` | 1 | 119.22 | 12.34 | 120.63 |
| `norm_layer_strided_2048x2048` | 4 | 43.93 | 6.01 | 117.07 |
| `norm_layer_unit_2048x2048` | 1 | 15.16 | 4.98 | 15.03 |
| `norm_layer_unit_2048x2048` | 4 | 7.68 | 2.77 | 15.03 |
| `norm_rms_strided_2048x2048` | 1 | 95.43 | 9.56 | 100.48 |
| `norm_rms_strided_2048x2048` | 4 | 37.46 | 4.80 | 97.10 |
| `norm_rms_unit_2048x2048` | 1 | 11.21 | 4.26 | 10.87 |
| `norm_rms_unit_2048x2048` | 4 | 5.56 | 2.40 | 10.75 |
| `scan_cumprod_strided_2048x2048` | 1 | 73.50 | 6.58 | 16.50 |
| `scan_cumprod_strided_2048x2048` | 4 | 26.18 | 3.76 | 16.31 |
| `scan_cumprod_unit_2048x2048` | 1 | 7.79 | 7.56 | 20.85 |
| `scan_cumprod_unit_2048x2048` | 4 | 4.01 | 3.86 | 20.28 |
| `scan_cumsum_excl_unit_2048x2048` | 1 | 9.94 | 4.08 | - |
| `scan_cumsum_excl_unit_2048x2048` | 4 | 6.02 | 2.57 | - |
| `scan_cumsum_rev_unit_2048x2048` | 1 | 7.17 | 4.39 | - |
| `scan_cumsum_rev_unit_2048x2048` | 4 | 3.80 | 2.92 | - |
| `scan_cumsum_strided_2048x2048` | 1 | 74.38 | 6.73 | 16.62 |
| `scan_cumsum_strided_2048x2048` | 4 | 27.45 | 3.40 | 16.16 |
| `scan_cumsum_unit_2048x2048` | 1 | 6.91 | 4.10 | 16.89 |
| `scan_cumsum_unit_2048x2048` | 4 | 3.56 | 2.44 | 17.46 |

What the table says:

- The plans handle the strided axis, which is the point of #45: against the
  same strided access written as a plain loop, `scan_*_strided` is 11x (1T) and
  7x–8x (4T) faster, `norm_*_strided` 10x (1T) and 7x–8x (4T), and
  `arg{max,min}_strided` 4.9x–5.8x. On the unit axis the two `scan_*_unit`
  folds are the closest rows (`scan_cumprod_unit` 7.56 against 7.79 at 1T;
  3 %–41 % across that family), while the fused norms are 2.3x–3.0x and the
  arg-reductions 2.5x–2.6x faster than the raw loop there; the magnitude
  variants `arg{max,min}_abs_unit` reach 5.9x–6.0x (1T) and 4.9x–5.0x (4T).
- The plans scale with threads (1T/4T: `scan_cumsum_strided` 1.98x,
  `norm_layer_unit` 1.80x, `argmax_unit` 1.89x, `norm_rms_strided` 1.99x), so
  no (a) flag.
- Julia's `argmax`/`argmin` (allocating and thread-agnostic here) are 2x–11x
  slower than the plans; `cumsum`/`cumprod` are 2.5x–7x slower. Both are
  `julia_alloc`, i.e. a fresh output array each call, which is also what the
  Rust `allocating` variant does; the plans write into an existing output.
- The `norm_*` and `arg{max,min}_abs_*` Julia rows are plain `@inbounds` loops
  because Base has no fused layer/RMS norm with weight and bias and no
  magnitude `argmax`. They are written with a `Val`-typed axis
  (`axget`/`axset!` in `kernel_scaling.jl`): the first version sliced the
  operation axis with `eachslice`/`selectdim` and took 1.34 s for
  `norm_layer_unit` against 15 ms here, a dispatch artefact, not a Julia
  result. With the fix the loops are 1.0x–1.1x of the raw Rust pointer loop at
  1T, which is what a comparable baseline should look like.

## Files

- `rust_1t.csv`, `rust_4t.csv`, `julia_1t.csv`, `julia_4t.csv`: the four runs
  (`case,variant,threads,median_ns,samples`)
- `manifest_<language>_<threads>t.csv`: the row set each run declares
  (`case,variant,threads`), written by `run.sh`
- `run.log`: the harness output of the four runs, with the load averages.
  Its `writing …` lines name
  `…/data/results/kernel-scaling-99b5b9e137cc`; the record is committed as
  `results/kernel-scaling-minisforum-99b5b9e137cc`, a move/rename of that same
  run, not a different one
- `gate.log`: the complete gate output quoted above
- `gate-demo/`: the inputs and logs of the #41 false-pass demonstration
