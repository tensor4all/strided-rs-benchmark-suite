# strided-rs#657 evo2 re-measure rows at head 02961f85 (p400.2)

Re-measurement for `tensor4all/strided-rs#657` at the new head `02961f85`:
selected part (a) new vs reference reductions at AFTER only, and part (b)
existing reductions BEFORE vs AFTER, plus a second AFTER link alignment
(linkB) for three f64 norm / squared-norm cells.

## Revisions and provenance

- AFTER: `02961f85a9250b19b1451abcc21e9a4e9351154b` (full 40-hex from the run records)
- BEFORE (base): `05e1942ea5cf83d552a81499f5bfec75841e7a39` (full 40-hex from the run records)
- Record base: `tensor4all/strided-rs-benchmark-suite` `a72e809c4018706ecaabd93968aaa038b6f2ef96`
- Probe scripts and jobs: this directory, branch `p400.2-657-02961f85-rows`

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
| before | `norm_probe-before` | `62165b79ac6bb1ad95dc2e4117c31594d7bb69398cc9772b8e386703c5915d4c` | - | - |
| linkA | `norm_probe-after-linkA` | `4e7edbebeb7265b7334daa5839a196d38848763f525a7529b9c782feff6bf3d0` | `0x3a4e50` | 16 |
| linkB | `norm_probe-after-linkB` | `77b52d4738b3d1e61cb05dce35dca903d3d37ef3587a3e087e649716a104c0f3` | `0x3ad240` | 0 |

The two AFTER binaries have different SHA-256 and different address mod 64 for
the same symbol
(`<pulp::x86::v4::V4>::vectorize::imp_fastcall::<<pulp::x86::v4::V4 as pulp::Simd>::vectorize::Impl<strided_basic::norm_reduce::SweepRun<strided_basic::norm_reduce::BlueAcc<false>, f64, strided_traits::element_op::Identity>>>`).

## Host and jobs

- Host: EVO-X2, AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz (3000 MHz).
  `freq_check` minimum `mhz_min` = 2968.932 MHz (floor 2850 MHz).
- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB.
- 1 thread, pinned to CPU 0, watched CPUs 0-7, observer pinned to CPU 15.
- Jobs:

| Job | Name | State | ExitCode | RunTime | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---:|---|
| 10624 | `A-p400.2-657-02961f85-build` | COMPLETED | 0:0 | 00:00:08 | 00:45:00 | 14500 | none |
| 10625 | `A-p400.2-657-02961f85-cell` | COMPLETED | 0:0 | 00:02:07 | 00:30:00 | 13000 | afterok:10624 |

Job 10624 built the binaries (kache cache verification passed) and ran a
dry-run cell (`results/dryrun.job10624.tsv`, `results/dryrun.job10624.jsonl`,
`results/paths-dryrun.job10624.tsv`). Job 10625 ran the measured cells.
Power and idle checks passed before and after job 10625 (worst watched CPU
busy 0.00% pre, 1.33% post; limit 5.00%).

## Protocol

- Part (a): new vs reference at AFTER only, 3 ABBA rounds per cell
  (A=new, B=ref, B=ref, A=new; 6 rows per side per cell), 13 cells on linkA
  and 3 cells on linkB.
- Part (b): existing `existing_dot/c64/4194304/axis0`, BEFORE vs AFTER on
  linkA, 5 ABBA rounds (A=before, B=after; 10 rows per side).
- Row counts: `results/threads1.job10625.tsv` has 176 rows (13 linkA part (a)
  cells x 12 + part (b) 20), `results/linkB-threads1.job10625.tsv` has 36 rows
  (3 linkB cells x 12); `results/summary.tsv` has 16 part (a) rows and 1 part (b)
  row. No cells are missing.
- No dedicated A/A cell was run. As a drift indicator, the first and last A
  positions inside each ABBA round differ by a median of 0.83% across part (a)
  cell-rounds; the largest part (a) within-round drift is 44.06% for the
  unflagged `squared_norm_into/f64/300x300/axis1` (linkA, round 2, ratio 0.6993).
  Part (b) before-side within-round drift is up to 22.57% (round 5).

## Cell selection, including the two extra rows

The 11 base part (a) cells are the selected pairs; two rows were added at the
request of the PR #657 review:

- `squared_norm_into/f64/16x2x2000/axis0`: a small-leading-extent row.
- `norm/c32/16x4000/axis0`: c32 norm confirm-on-evo.

linkB repeats the three f64 cells: `norm/f64/300x300/axis0`,
`norm/f64/16x4000/axis0`, and `squared_norm_into/f64/16x4000/axis0`.

### Row-major harness convention and naming caveat

The harness constructs every probe input with `StridedArray::row_major(dims)`
and names cells by those row-major dimensions. This is not the column-major
naming used elsewhere in strided-rs: row-major `16x4000/axis0` (reduce the
outer length-16 axis) is the same physical layout as column-major
`4000x16/axis1`, and row-major `4000x16/axis1` (reduce the contiguous inner
length-16 axis) is column-major `16x4000/axis0`. In this probe's row-major
harness convention, `squared_norm_into/f64/16x2x2000/axis0` resolves to path
`outputs` (not `short_block`), and `16x4000/axis0` resolves to `sweep`.

## Part (a) linkA: new vs reference at AFTER (median ns, ratio = new/reference, <1 faster)

| Cell | Path | Reference median (ns) | New median (ns) | Ratio | Delta | Hash match | Max rel err |
|---|---|---:|---:|---:|---:|---|---:|
| `abs_sum/c32/16x4000/axis0` | sweep | 365254.615 | 23899.827 | 0.0654 | -93.46% | no | 5.874e-08 |
| `abs_sum/c32/300x300/axis0` | sweep | 460724.322 | 31721.490 | 0.0689 | -93.11% | no | 3.308e-08 |
| `abs_sum/c32/300x300/axis1` | outputs | 447080.518 | 34396.953 | 0.0769 | -92.31% | no | 3.299e-08 |
| `abs_sum/c32/4000x16/axis1` | short_block | 328423.578 | 83315.906 | 0.2537 | -74.63% | no | 3.879e-08 |
| `abs_sum/c32/4194304/axis0` | full_reduce | 20862818.667 | 1511392.919 | 0.0724 | -92.76% | no | 4.469e-09 |
| `abs_sum/f64/300x300/axis1` | outputs | 15502.225 | 10661.906 | 0.6878 | -31.22% | yes | 9.491e-16 |
| `norm/c32/16x4000/axis0` | sweep | 15555.024 | 15924.232 | 1.0237 | +2.37% | yes | 5.874e-08 |
| `norm/f64/16x4000/axis0` | sweep | 64892.976 | 73487.737 | 1.1324 | +13.24% | yes | 0.000e+00 |
| `norm/f64/300x300/axis0` | sweep | 85509.977 | 86688.292 | 1.0138 | +1.38% | yes | 0.000e+00 |
| `norm/f64/4000x16/axis1` | short_block | 104182.780 | 53368.234 | 0.5123 | -48.77% | yes | 0.000e+00 |
| `squared_norm_into/f64/16x2x2000/axis0` | outputs | 76667.883 | 34715.580 | 0.4528 | -54.72% | yes | 0.000e+00 |
| `squared_norm_into/f64/16x4000/axis0` | sweep | 6157.183 | 6781.085 | 1.1013 | +10.13% | yes | 0.000e+00 |
| `squared_norm_into/f64/300x300/axis1` | outputs | 14851.225 | 10384.725 | 0.6993 | -30.07% | yes | 8.544e-16 |

Cells slower than 3% on linkA: `norm/f64/16x4000/axis0` +13.24% and
`squared_norm_into/f64/16x4000/axis0` +10.13% (both f64 sweep path). The two
extra rows are `squared_norm_into/f64/16x2x2000/axis0` (ratio 0.4528, -54.72%)
and `norm/c32/16x4000/axis0` (ratio 1.0237, +2.37%).

## Part (a) linkB: new vs reference at AFTER (median ns, ratio = new/reference)

| Cell | Path | Reference median (ns) | New median (ns) | Ratio | Delta | Hash match | Max rel err |
|---|---|---:|---:|---:|---:|---|---:|
| `norm/f64/16x4000/axis0` | sweep | 66211.566 | 73545.210 | 1.1108 | +11.08% | yes | 0.000e+00 |
| `norm/f64/300x300/axis0` | sweep | 84161.256 | 86813.441 | 1.0315 | +3.15% | yes | 0.000e+00 |
| `squared_norm_into/f64/16x4000/axis0` | sweep | 5765.876 | 6836.565 | 1.1857 | +18.57% | yes | 0.000e+00 |

Preliminary >3% cells: in total, 5 part (a) rows are flagged:
`norm/f64/16x4000/axis0` on linkA (1.1324) and linkB (1.1108),
`squared_norm_into/f64/16x4000/axis0` on linkA (1.1013) and linkB (1.1857),
and `norm/f64/300x300/axis0` on linkB (1.0315). Part (b)
`existing_dot/c64/4194304/axis0` is flagged at 1.0622.

## Link A vs link B (AFTER, 3 ABBA rounds)

| Cell | LinkA ratio | LinkB ratio | LinkB reference median (ns) | LinkB new median (ns) |
|---|---:|---:|---:|---:|
| `norm/f64/300x300/axis0` | 1.0138 | 1.0315 | 84161.256 | 86813.441 |
| `norm/f64/16x4000/axis0` | 1.1324 | 1.1108 | 66211.566 | 73545.210 |
| `squared_norm_into/f64/16x4000/axis0` | 1.1013 | 1.1857 | 5765.876 | 6836.565 |

The two f64 16x4000 regressions are present under both link alignments
(address mod 64 16 and 0), so code placement alone does not explain them.
`norm/f64/300x300/axis0` is +1.38% on linkA (below the 3% flag) and +3.15% on
linkB.

## Per-round medians for the flagged part (a) cells

| Cell | Link | Round | Reference (ns) | New (ns) | Ratio |
|---|---|---:|---:|---:|---:|
| `norm/f64/16x4000/axis0` | linkA | 1 | 64977.320 | 73155.500 | 1.1259 |
| `norm/f64/16x4000/axis0` | linkA | 2 | 64846.256 | 73680.130 | 1.1362 |
| `norm/f64/16x4000/axis0` | linkA | 3 | 64903.094 | 73487.737 | 1.1323 |
| `norm/f64/16x4000/axis0` | linkB | 1 | 66142.518 | 73522.438 | 1.1116 |
| `norm/f64/16x4000/axis0` | linkB | 2 | 66123.653 | 73609.707 | 1.1132 |
| `norm/f64/16x4000/axis0` | linkB | 3 | 66291.107 | 73285.235 | 1.1055 |
| `squared_norm_into/f64/16x4000/axis0` | linkA | 1 | 6029.049 | 6806.336 | 1.1289 |
| `squared_norm_into/f64/16x4000/axis0` | linkA | 2 | 6230.391 | 6781.085 | 1.0884 |
| `squared_norm_into/f64/16x4000/axis0` | linkA | 3 | 6189.500 | 6704.638 | 1.0832 |
| `squared_norm_into/f64/16x4000/axis0` | linkB | 1 | 5780.902 | 6874.347 | 1.1891 |
| `squared_norm_into/f64/16x4000/axis0` | linkB | 2 | 5836.441 | 6749.939 | 1.1565 |
| `squared_norm_into/f64/16x4000/axis0` | linkB | 3 | 5765.876 | 6865.535 | 1.1907 |
| `norm/f64/300x300/axis0` | linkB | 1 | 84064.522 | 86776.099 | 1.0323 |
| `norm/f64/300x300/axis0` | linkB | 2 | 84164.612 | 86963.691 | 1.0333 |
| `norm/f64/300x300/axis0` | linkB | 3 | 84380.226 | 86648.134 | 1.0269 |

For reference, `norm/f64/300x300/axis0` on linkA has per-round ratios 1.0138,
1.0122, and 1.0150 (not flagged).

## Part (b): existing reduction BEFORE vs AFTER (linkA, 5 ABBA rounds)

| Cell | Path | Before median (ns) | After median (ns) | Ratio | Delta | Hash match |
|---|---|---:|---:|---:|---:|---|
| `existing_dot/c64/4194304/axis0` | - | 4193967.978 | 4454957.917 | 1.0622 | +6.22% | yes |

Per-round medians (noisy: before-side within-round drift up to 22.57%):

| Round | Before (ns) | After (ns) | Ratio |
|---:|---:|---:|---:|
| 1 | 4568494.485 | 4692147.300 | 1.0271 |
| 2 | 4348517.311 | 4096917.182 | 0.9421 |
| 3 | 3572975.179 | 4138807.477 | 1.1584 |
| 4 | 3966579.538 | 3956366.845 | 0.9974 |
| 5 | 4774529.458 | 4249926.028 | 0.8901 |

## Path eligibility

The library exposes no call counter; eligibility is computed from the same
layout condition as `norm_reduce.rs` (`results/paths.job10625.tsv`,
`results/paths-linkB.job10625.tsv`).

| Cell | Path |
|---|---|
| `squared_norm_into/f64/16x4000/axis0` | sweep |
| `norm/f64/16x4000/axis0` | sweep |
| `norm/f64/300x300/axis0` | sweep |
| `norm/f64/4000x16/axis1` | short_block |
| `abs_sum/c32/300x300/axis0` | sweep |
| `abs_sum/c32/300x300/axis1` | outputs |
| `abs_sum/c32/16x4000/axis0` | sweep |
| `abs_sum/c32/4000x16/axis1` | short_block |
| `abs_sum/c32/4194304/axis0` | full_reduce |
| `squared_norm_into/f64/300x300/axis1` | outputs |
| `abs_sum/f64/300x300/axis1` | outputs |
| `squared_norm_into/f64/16x2x2000/axis0` | outputs |
| `norm/c32/16x4000/axis0` | sweep |

linkB cells: `norm/f64/300x300/axis0` sweep, `norm/f64/16x4000/axis0` sweep,
`squared_norm_into/f64/16x4000/axis0` sweep.

## f32/c32 accumulation

`abs_sum` for c32 uses f64 accumulation, approved on 2026-12-30. The five c32
`abs_sum` rows have output hashes differing from the references, with small
relative errors (4.469e-09 to 5.874e-08) that are the expected f64-accumulation
differences; they are recorded as expected (non-blocking) and are all faster
than the reference in this probe (ratios 0.0654-0.2537). `norm/c32/16x4000/axis0`
has matching output hashes (max rel err 5.874e-08 against the naive reference)
and ratio 1.0237 (+2.37%). All f64 rows have matching output hashes.

## Raw files

- `results/threads1.job10625.tsv` and `.jsonl`: all part (a) linkA and part (b)
  rows.
- `results/linkB-threads1.job10625.tsv` and `.jsonl`: linkB rows.
- `results/dryrun.job10624.tsv` and `.jsonl`: build-job dry-run cell.
- `results/paths.job10625.tsv`, `results/paths-linkB.job10625.tsv`,
  `results/paths-dryrun.job10624.tsv`: path eligibility.
- `results/rows.tsv`, `results/summary.tsv`: generated by `summarize.py`.
- `logs/binaries.sha256`, `logs/links.tsv`, `logs/existing-cells.tsv`,
  `logs/pairs.tsv`, `logs/paths.tsv`: build and listing logs.
- `slurm-10624.out`, `slurm-10625.out`: Slurm job logs verbatim.
- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `summarize.py`,
  `cells-a.txt`, `cells-a-linkb.txt`, `cells-b.txt`, `jobs.tsv`,
  `harness_template/`: probe scripts, selection files, and harness source
  verbatim.
