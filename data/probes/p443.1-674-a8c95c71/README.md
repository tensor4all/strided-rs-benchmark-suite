# strided-rs#674 norm_row_vjp_params rows (p443.1, evo2)

Before/after rows for `strided_nn::row::norm_row_vjp_params` (LayerNorm and
RMSNorm parameter VJP) on evo2, at 1T, 4T and 8T, 3 ABBA rounds.

Deviation: count table not yet in the PR body (owner ordered the rows on 2027-01-02 08:46).
(Note: the REST fetch of PR #674 on 2027-01-02 08:50 JST shows a
"Count before you time" section present in the body, last updated
2027-01-01T18:07:47Z; the cell shapes below are taken from that PR text.)

## Revisions

- BEFORE: `bfd4f4421c8212a2e14bd40154015401ac4afd71` (base of PR #674)
- AFTER: `a8c95c71ab2e1569067ffdab56d85e0f97c44c4b` (head of PR #674,
  `perf(strided-nn): split norm_row_vjp_params by parameter entry (#644)`)
- Both revisions build the same standalone probe `row_probe` (baseline
  `RUSTFLAGS=""`, release with thin LTO and `codegen-units = 1`) and link
  `strided-basic`/`strided-nn` by path. Binaries are not committed.

## Cells (44 per thread count, 132 total)

Grid: `norm_row` forms `layer_norm` (weight+bias, `center=true`) and
`rms_norm` (weight only, `center=false`); dtypes `f32` and `f64`; mode
`vjp_params` only. Shapes are the exact shapes named in PR #674's count table
and tests (`shape(inner, axis_len, outer)` notation):

| dims label | axis | meaning |
| --- | --- | --- |
| `16x16` | `axis0` | single-chunk short-row call-overhead control |
| `s1_256_200` | `row` | shape(1,256,200), 2 chunks (< width), serial control |
| `s1_300_300` | `row` | shape(1,300,300), 3 chunks, serial control |
| `s16_64_200` | `row` | shape(16,64,200), 2 chunks tiled, serial control |
| `s1_128_1024` | `row` | shape(1,128,1024), 8 chunks, stays serial control |
| `s1_512_1024` | `row` | shape(1,512,1024), 8 chunks, 1<chunks<width split at 8T (width 6) |
| `s16_64_1024` | `row` | shape(16,64,1024), 8 chunks tiled, split at 8T (width 8) |
| `1024x1024` | `axis0` | [1024,1024] axis0 outer=1024, 8 chunks, split at 8T |
| `1024x1024` | `axis1` | [1024,1024] axis1 outer=1, single-chunk split at 8T |
| `262144x4` | `axis0` | [262144,4] axis0 outer=4, single-chunk split at 8T |
| `1048576x1` | `axis0` | [1048576,1] axis0 outer=1, single-chunk split at 8T |

`16x16` axis0 is the short-row call-overhead cell. The `s...` labels are the
PR's `AxisShape` triples `shape(inner, axis_len, outer)`. Cell order is
short-to-long (short cells first).

Full cell list:

```text
norm_row/layer_norm/f32/16x16/axis0/vjp_params
norm_row/layer_norm/f32/s1_256_200/row/vjp_params
norm_row/layer_norm/f32/s1_300_300/row/vjp_params
norm_row/layer_norm/f32/s16_64_200/row/vjp_params
norm_row/layer_norm/f32/s1_128_1024/row/vjp_params
norm_row/layer_norm/f32/s1_512_1024/row/vjp_params
norm_row/layer_norm/f32/s16_64_1024/row/vjp_params
norm_row/layer_norm/f32/1024x1024/axis0/vjp_params
norm_row/layer_norm/f32/1024x1024/axis1/vjp_params
norm_row/layer_norm/f32/262144x4/axis0/vjp_params
norm_row/layer_norm/f32/1048576x1/axis0/vjp_params
norm_row/rms_norm/f32/16x16/axis0/vjp_params
norm_row/rms_norm/f32/s1_256_200/row/vjp_params
norm_row/rms_norm/f32/s1_300_300/row/vjp_params
norm_row/rms_norm/f32/s16_64_200/row/vjp_params
norm_row/rms_norm/f32/s1_128_1024/row/vjp_params
norm_row/rms_norm/f32/s1_512_1024/row/vjp_params
norm_row/rms_norm/f32/s16_64_1024/row/vjp_params
norm_row/rms_norm/f32/1024x1024/axis0/vjp_params
norm_row/rms_norm/f32/1024x1024/axis1/vjp_params
norm_row/rms_norm/f32/262144x4/axis0/vjp_params
norm_row/rms_norm/f32/1048576x1/axis0/vjp_params
norm_row/layer_norm/f64/16x16/axis0/vjp_params
norm_row/layer_norm/f64/s1_256_200/row/vjp_params
norm_row/layer_norm/f64/s1_300_300/row/vjp_params
norm_row/layer_norm/f64/s16_64_200/row/vjp_params
norm_row/layer_norm/f64/s1_128_1024/row/vjp_params
norm_row/layer_norm/f64/s1_512_1024/row/vjp_params
norm_row/layer_norm/f64/s16_64_1024/row/vjp_params
norm_row/layer_norm/f64/1024x1024/axis0/vjp_params
norm_row/layer_norm/f64/1024x1024/axis1/vjp_params
norm_row/layer_norm/f64/262144x4/axis0/vjp_params
norm_row/layer_norm/f64/1048576x1/axis0/vjp_params
norm_row/rms_norm/f64/16x16/axis0/vjp_params
norm_row/rms_norm/f64/s1_256_200/row/vjp_params
norm_row/rms_norm/f64/s1_300_300/row/vjp_params
norm_row/rms_norm/f64/s16_64_200/row/vjp_params
norm_row/rms_norm/f64/s1_128_1024/row/vjp_params
norm_row/rms_norm/f64/s1_512_1024/row/vjp_params
norm_row/rms_norm/f64/s16_64_1024/row/vjp_params
norm_row/rms_norm/f64/1024x1024/axis0/vjp_params
norm_row/rms_norm/f64/1024x1024/axis1/vjp_params
norm_row/rms_norm/f64/262144x4/axis0/vjp_params
norm_row/rms_norm/f64/1048576x1/axis0/vjp_params
```

## Protocol

- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB; host EVO-X2.
- Pins: 1T CPU 0, 4T CPUs 0-3, 8T CPUs 0-7; watched CPUs 0-7;
  observer/driver pinned to CPU 15.
- Idle gate before and after each job: 3 s window, 5.00 % busy ceiling on
  watched CPUs 0-7.
- ABBA, 3 rounds per cell, `reps=11`, `min_block_ms=40`; A = BEFORE,
  B = AFTER; 6 rows per arm per cell. Driver fsyncs each row.
- Ratio = AFTER / BEFORE (>1 slower); `ratio_p5-ratio_p95` bounds the ratio
  from the 5th/95th percentiles of the per-arm rows.
- Dry-run in the build job: 5 cells (short, tiled split, 1024x1024 axis0,
  1024x1024 axis1, 1048576x1), 1 round, `reps=5`, `min_block_ms=20`.

## Jobs

Submitted from `~/work/p443.1-674-a8c95c71` on evo2 (see `jobs.tsv` and
`logs/test-only.log`):

| Job | Name | State at submission check | TimeLimit | Nice | Dependency |
|---:|---|---|---|---:|---|
| 10976 | `A-p443.1-build` | PENDING | 00:30:00 | 13000 | none |
| 10977 | `A-p443.1-cells1t` | PENDING | 00:15:00 | 11500 | afterok:10976 |
| 10978 | `A-p443.1-cells4t` | PENDING | 00:15:00 | 11500 | afterok:10976,afterany:10977 |
| 10979 | `A-p443.1-cells8t` | PENDING | 00:15:00 | 11500 | afterok:10976,afterany:10978 |

First queue check right after submission (2027-01-02T08:53:21+09:00) showed
all four PENDING (10946 RUNNING; 10923, 10924, 10928, 10929, 10930, 10905,
10906, 10920, and the held 10947-10967 PENDING); the build log
`slurm-10976.out` did not exist yet. `sbatch --test-only` rc=0 for all four
job shapes (`logs/test-only.log`).

## Harvest command

From the staged work folder on evo2 (`~/work/p443.1-674-a8c95c71`):

```sh
python3 harvest.py --tsv results/threads1.job<ID>.tsv --out results/summary.job<ID>.tsv --bitwise-out results/bitwise.job<ID>.tsv --part ab --threads 1
python3 harvest.py --tsv results/threads4.job<ID>.tsv --out results/summary.job<ID>.tsv --bitwise-out results/bitwise.job<ID>.tsv --part ab --threads 4
python3 harvest.py --tsv results/threads8.job<ID>.tsv --out results/summary.job<ID>.tsv --bitwise-out results/bitwise.job<ID>.tsv --part ab --threads 8
```

## Files

- `build.py`, `driver.py`, `guard.sh`, `harness_template/`, `harvest.py`,
  `job.sbatch`, `submit.py`, `jobs.tsv`.
