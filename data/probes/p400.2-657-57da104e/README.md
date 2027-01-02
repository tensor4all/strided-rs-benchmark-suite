# strided-rs#657 evo2 probe rows (p400.2)

Measurement for `tensor4all/strided-rs#657`: selected part (a) new vs reference
reductions at AFTER only, and part (b) existing reductions BEFORE vs AFTER,
plus a second AFTER link alignment (linkB) for two f64 norm cells.

## Revisions and provenance

- AFTER: `57da104e8bbe549342012520f620c89cdf3948c4` (full 40-hex from the run records)
- BEFORE (base): `05e1942ea5cf83d552a81499f5bfec75841e7a39` (full 40-hex from the run records)
- Record base: `tensor4all/strided-rs-benchmark-suite` `a72e809c4018706ecaabd93968aaa038b6f2ef96`
- Probe scripts and jobs: this directory, branch `p400.2-strided-657`

## Build configuration

- Both revisions built as baseline builds: `RUSTFLAGS=""` (no `-C target-cpu`),
  release with thin LTO, `rustc 1.100.0`, `cargo 1.100.0`.
- BEFORE: `strided-basic` without `new-api`.
- AFTER linkA: `strided-basic` with `--features new-api`, default link.
- AFTER linkB: same source, `--features new-api`, rebuilt with
  `-C llvm-args=-align-all-functions=6` so the final link places the AVX-512
  f64 `BlueAcc<false>` `SweepRun` symbol at a different address mod 64.
- Binaries (`logs/binaries.sha256`, `logs/links.tsv`):

| Link | Binary | SHA-256 | Symbol address | mod 64 |
|---|---|---|---|---:|
| before | `norm_probe-before` | `cd4edbcab054657f2e7d27e48fc0f81964d5ed65c7b83ffe53824e9d64d283d2` | - | - |
| linkA | `norm_probe-after-linkA` | `8f15b4ba90a8afd05a8cee17ce2f455e197a6a493b645468f898abbb6f623de0` | `0x39e2d0` | 16 |
| linkB | `norm_probe-after-linkB` | `057857d0c4514016246af855b2a60fcbe6c1c3a19980204a15eb8d41f8bca243` | `0x3a6540` | 0 |

The two AFTER binaries have different SHA-256 and different address mod 64 for
the same symbol
(`<pulp::x86::v4::V4>::vectorize::imp_fastcall::<<pulp::x86::v4::V4 as pulp::Simd>::vectorize::Impl<strided_basic::norm_reduce::SweepRun<strided_basic::norm_reduce::BlueAcc<false>, f64, strided_traits::element_op::Identity>>>`).

## Host and jobs

- Host: EVO-X2, AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz (3000 MHz).
  Recorded `mhz_median` per row is ~2970-2981 MHz; `freq_check` minimum
  `mhz_min` = 2966.502 MHz (floor 2850 MHz).
- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB.
- 1 thread, pinned to CPU 0, watched CPUs 0-7, observer pinned to CPU 15.
- Jobs:

| Job | Name | State | ExitCode | RunTime | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---:|---|
| 10541 | `A-p400.2-657-build` | COMPLETED | 0:0 | 00:06:37 | 00:45:00 | 14500 | none |
| 10542 | `A-p400.2-657-cell` | COMPLETED | 0:0 | 00:02:21 | 00:30:00 | 13000 | afterok:10541 |

Job 10541 built the binaries and ran a dry-run cell
(`results/dryrun.job10541.tsv`, `results/dryrun.job10541.jsonl`,
`results/paths-dryrun.job10541.tsv`). Job 10542 ran the measured cells.
Power and idle checks passed before and after job 10542 (worst watched CPU
busy 0.34% pre, 1.00% post; limit 5.00%).

## Protocol

- Part (a): new vs reference at AFTER only, 3 ABBA rounds per cell
  (A=new, B=ref, B=ref, A=new; 6 rows per side per cell), 16 cells on linkA
  and 2 cells on linkB.
- Part (b): existing `existing_dot/c64/4194304/axis0`, BEFORE vs AFTER on
  linkA, 5 ABBA rounds (A=before, B=after; 10 rows per side).
- No dedicated A/A cell was run. As a drift indicator, the first and last A
  positions inside each ABBA round differ by a median of 0.77%; the largest
  within-round drift is 23.30% for the noisy part (b) `before` side.

## Part (a) linkA: new vs reference at AFTER (median ns, ratio = new/reference, <1 faster)

| Cell | Path | Reference median (ns) | New median (ns) | Ratio | Delta | Hash match | Max rel err |
|---|---|---:|---:|---:|---:|---|---:|
| `abs_sum/c32/16x4000/axis0` | sweep | 365066.960 | 23730.350 | 0.0650 | -93.50% | no | 5.874e-08 |
| `abs_sum/c32/300x300/axis0` | sweep | 460729.121 | 31298.325 | 0.0679 | -93.21% | no | 3.308e-08 |
| `abs_sum/c32/300x300/axis1` | outputs | 446460.778 | 34385.441 | 0.0770 | -92.30% | no | 3.299e-08 |
| `abs_sum/c32/4000x16/axis1` | outputs | 328667.003 | 162303.048 | 0.4938 | -50.62% | no | 3.879e-08 |
| `abs_sum/c32/4194304/axis0` | full_reduce | 20958379.167 | 1556976.547 | 0.0743 | -92.57% | no | 4.469e-09 |
| `abs_sum/f32/100000/axis0` | full_reduce | 5603.019 | 5986.455 | 1.0684 | +6.84% | no | 3.283e-11 |
| `abs_sum/f32/4194304/axis0` | full_reduce | 240814.435 | 261847.640 | 1.0873 | +8.73% | no | 7.662e-09 |
| `abs_sum/f64/300x300/axis1` | outputs | 15668.675 | 9609.710 | 0.6133 | -38.67% | yes | 9.491e-16 |
| `norm/f64/16x4000/axis0` | sweep | 66832.375 | 70594.409 | 1.0563 | +5.63% | yes | 0.000e+00 |
| `norm/f64/300x300/axis0` | sweep | 85288.606 | 83400.346 | 0.9779 | -2.21% | yes | 0.000e+00 |
| `norm/f64/4000x16/axis1` | outputs | 102736.258 | 74854.477 | 0.7286 | -27.14% | yes | 0.000e+00 |
| `squared_norm_into/c32/4194304/axis0` | full_reduce | 673146.007 | 760558.090 | 1.1299 | +12.99% | no | 2.895e-05 |
| `squared_norm_into/f32/100000/axis0` | full_reduce | 4295.018 | 5949.314 | 1.3852 | +38.52% | no | 2.273e-06 |
| `squared_norm_into/f32/4194304/axis0` | full_reduce | 194235.767 | 252242.700 | 1.2986 | +29.86% | no | 8.879e-05 |
| `squared_norm_into/f64/16x4000/axis0` | sweep | 5826.266 | 6469.025 | 1.1103 | +11.03% | yes | 0.000e+00 |
| `squared_norm_into/f64/300x300/axis1` | outputs | 14992.054 | 10076.028 | 0.6721 | -32.79% | yes | 8.544e-16 |

Cells slower than 3% on linkA: `squared_norm_into/f64/16x4000/axis0` +11.03%
and `norm/f64/16x4000/axis0` +5.63% (both f64 sweep path).

Per-round medians for the two flagged f64 cells (linkA, 3 ABBA rounds):

| Cell | Round | Reference (ns) | New (ns) | Ratio |
|---|---:|---:|---:|---:|
| `norm/f64/16x4000/axis0` | 1 | 66818.761 | 70744.047 | 1.0588 |
| `norm/f64/16x4000/axis0` | 2 | 66917.474 | 70493.152 | 1.0534 |
| `norm/f64/16x4000/axis0` | 3 | 66763.231 | 70450.259 | 1.0552 |
| `squared_norm_into/f64/16x4000/axis0` | 1 | 5900.580 | 6416.438 | 1.0874 |
| `squared_norm_into/f64/16x4000/axis0` | 2 | 5779.097 | 6512.751 | 1.1270 |
| `squared_norm_into/f64/16x4000/axis0` | 3 | 5806.661 | 6588.355 | 1.1346 |

## Link A vs link B (AFTER, 3 ABBA rounds)

| Cell | Link | Reference median (ns) | New median (ns) | Ratio | Delta |
|---|---|---:|---:|---:|---:|
| `norm/f64/300x300/axis0` | linkA | 85288.606 | 83400.346 | 0.9779 | -2.21% |
| `norm/f64/300x300/axis0` | linkB | 85029.827 | 82681.410 | 0.9724 | -2.76% |
| `norm/f64/16x4000/axis0` | linkA | 66832.375 | 70594.409 | 1.0563 | +5.63% |
| `norm/f64/16x4000/axis0` | linkB | 67715.046 | 70867.991 | 1.0466 | +4.66% |

Per-round linkB ratios for `norm/f64/16x4000/axis0` are 1.0406, 1.0495 and
1.0506; `norm/f64/300x300/axis0` stays faster (0.9655, 0.9730, 0.9772). The
16x4000 regression is present under both link alignments (address mod 64 16
and 0), so code placement alone does not explain it.

## Part (b): existing reduction BEFORE vs AFTER (linkA, 5 ABBA rounds)

| Cell | Path | Before median (ns) | After median (ns) | Ratio | Delta | Hash match |
|---|---|---:|---:|---:|---:|---|
| `existing_dot/c64/4194304/axis0` | - | 4323502.458 | 3936717.462 | 0.9105 | -8.95% | yes |

Per-round medians (noisy: within-round A drift up to 23.3%):

| Round | Before (ns) | After (ns) | Ratio |
|---:|---:|---:|---:|
| 1 | 5167040.439 | 3640826.587 | 0.7046 |
| 2 | 3475822.017 | 3427741.164 | 0.9862 |
| 3 | 4601720.554 | 3904246.475 | 0.8484 |
| 4 | 4115083.763 | 5127263.632 | 1.2460 |
| 5 | 4981016.875 | 3936717.462 | 0.7903 |

## Path eligibility

The library exposes no call counter; eligibility is computed from the same
layout condition as `norm_reduce.rs` (`results/paths.job10542.tsv`,
`results/paths-linkB.job10542.tsv`).

| Cell | Path |
|---|---|
| `norm/f64/300x300/axis0` | sweep |
| `norm/f64/16x4000/axis0` | sweep |
| `norm/f64/4000x16/axis1` | outputs |
| `squared_norm_into/f64/16x4000/axis0` | sweep |
| `squared_norm_into/f64/300x300/axis1` | outputs |
| `abs_sum/f64/300x300/axis1` | outputs |
| `abs_sum/c32/4194304/axis0` | full_reduce |
| `abs_sum/c32/300x300/axis0` | sweep |
| `abs_sum/c32/300x300/axis1` | outputs |
| `abs_sum/c32/16x4000/axis0` | sweep |
| `abs_sum/c32/4000x16/axis1` | outputs |
| `abs_sum/f32/100000/axis0` | full_reduce |
| `abs_sum/f32/4194304/axis0` | full_reduce |
| `squared_norm_into/f32/100000/axis0` | full_reduce |
| `squared_norm_into/f32/4194304/axis0` | full_reduce |
| `squared_norm_into/c32/4194304/axis0` | full_reduce |

linkB cells: `norm/f64/300x300/axis0` sweep, `norm/f64/16x4000/axis0` sweep.

## f32/c32 accumulation

`abs_sum` and `squared_norm_into` for f32/c32 are expected to be 1.1-2.4x
slower than f32-accumulating references; f64 accumulation for these types was
approved on 2026-12-30. Their output hashes differ from the references and the
small relative errors above are the expected f64-accumulation differences.
These cells are recorded as expected (non-blocking): f32 `abs_sum` is +6.84%
and +8.73% slower, f32 `squared_norm_into` +29.86% and +38.52% slower, c32
`squared_norm_into` +12.99% slower, while c32 `abs_sum` is 0.065-0.494x of the
reference (faster than the reference on every c32 cell).

## Raw files

- `results/threads1.job10542.tsv` and `.jsonl`: all part (a) linkA and part
  (b) rows.
- `results/linkB-threads1.job10542.tsv` and `.jsonl`: linkB rows.
- `results/dryrun.job10541.tsv` and `.jsonl`: build-job dry-run cell.
- `results/paths.job10542.tsv`, `results/paths-linkB.job10542.tsv`,
  `results/paths-dryrun.job10541.tsv`: path eligibility.
- `results/rows.tsv`, `results/summary.tsv`: generated by `summarize.py`.
- `logs/binaries.sha256`, `logs/links.tsv`, `logs/existing-cells.tsv`,
  `logs/pairs.tsv`, `logs/paths.tsv`: build and listing logs.
