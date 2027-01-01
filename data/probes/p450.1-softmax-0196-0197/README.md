# strided-rs 0.19.6 vs 0.19.7 softmax/norm row rows (p450.1, evo2)

Before/after comparison for the softmax slices and `NormRow` on evo2:
`strided_nn::row` softmax forward/VJP (f32/f64, short rows and long rows) and
`norm_row` forward/VJP (LayerNorm and RMSNorm), at 1 and 8 threads.

## Revisions

- BEFORE (0.19.6): `e444120b872dba2a186de3bb5553e3d48f83e8ce` — tag `v0.19.6`
  (`Release 0.19.6 (+ strided-multilinear 0.1.3) (#640)`), also the crates.io
  0.19.6 release commit.
- AFTER (0.19.7): `0639ac946bf6ca1b3ed714fd5f23c2d780158290` — head of
  `release/0.19.7` / PR #677 (`chore(release): strided-rs 0.19.7`), which sets
  the workspace version to 0.19.7. There is no `v0.19.7` tag and no crates.io
  0.19.7 release yet; this is the release commit at the time of the job.
- Both revisions build the same standalone probe `row_probe` (baseline
  `RUSTFLAGS=""`, release with thin LTO and `codegen-units = 1`) and link
  `strided-basic`/`strided-nn` by path. Binaries are not committed.

## Cells (120 per thread count, 240 total)

Grid:
- `softmax_row` forms `softmax`, `log_softmax`, `masked_softmax`,
  `masked_log_softmax`; `f32` and `f64`; modes `forward` and `vjp`:
  - on `1024x1024` axis0 and axis1: all 4 forms (32 cells);
  - on `16x16` axis0, `8x4096` axis0, `1048576x1` axis0, `262144x4` axis0,
    `16384x1` axis0: `softmax` and `log_softmax` (40 cells).
- `norm_row` forms `layer_norm` (weight+bias, `center=true`) and `rms_norm`
  (weight only, `center=false`); `f32` and `f64`; modes `forward`,
  `vjp_input`, `vjp_params`; on `1024x1024` axis0, `1024x1024` axis1,
  `262144x4` axis0, `1048576x1` axis0 (48 cells).

Shape meaning: `1048576x1` axis0 is one row of length 1048576; `262144x4`
axis0 is four rows of length 262144; `16384x1` axis0 is one row of length
16384 (the `longrow_16384` cell of strided-rs#656); `8x4096` axis0 is 4096
rows of length 8; `16x16` axis0/axis1 are short-row call-overhead cells.

Full cell list:

```text
softmax_row/softmax/f32/1024x1024/axis0/forward
softmax_row/softmax/f32/1024x1024/axis1/forward
softmax_row/softmax/f32/1024x1024/axis0/vjp
softmax_row/softmax/f32/1024x1024/axis1/vjp
softmax_row/log_softmax/f32/1024x1024/axis0/forward
softmax_row/log_softmax/f32/1024x1024/axis1/forward
softmax_row/log_softmax/f32/1024x1024/axis0/vjp
softmax_row/log_softmax/f32/1024x1024/axis1/vjp
softmax_row/masked_softmax/f32/1024x1024/axis0/forward
softmax_row/masked_softmax/f32/1024x1024/axis1/forward
softmax_row/masked_softmax/f32/1024x1024/axis0/vjp
softmax_row/masked_softmax/f32/1024x1024/axis1/vjp
softmax_row/masked_log_softmax/f32/1024x1024/axis0/forward
softmax_row/masked_log_softmax/f32/1024x1024/axis1/forward
softmax_row/masked_log_softmax/f32/1024x1024/axis0/vjp
softmax_row/masked_log_softmax/f32/1024x1024/axis1/vjp
softmax_row/softmax/f32/16x16/axis0/forward
softmax_row/softmax/f32/8x4096/axis0/forward
softmax_row/softmax/f32/1048576x1/axis0/forward
softmax_row/softmax/f32/262144x4/axis0/forward
softmax_row/softmax/f32/16384x1/axis0/forward
softmax_row/softmax/f32/16x16/axis0/vjp
softmax_row/softmax/f32/8x4096/axis0/vjp
softmax_row/softmax/f32/1048576x1/axis0/vjp
softmax_row/softmax/f32/262144x4/axis0/vjp
softmax_row/softmax/f32/16384x1/axis0/vjp
softmax_row/log_softmax/f32/16x16/axis0/forward
softmax_row/log_softmax/f32/8x4096/axis0/forward
softmax_row/log_softmax/f32/1048576x1/axis0/forward
softmax_row/log_softmax/f32/262144x4/axis0/forward
softmax_row/log_softmax/f32/16384x1/axis0/forward
softmax_row/log_softmax/f32/16x16/axis0/vjp
softmax_row/log_softmax/f32/8x4096/axis0/vjp
softmax_row/log_softmax/f32/1048576x1/axis0/vjp
softmax_row/log_softmax/f32/262144x4/axis0/vjp
softmax_row/log_softmax/f32/16384x1/axis0/vjp
softmax_row/softmax/f64/1024x1024/axis0/forward
softmax_row/softmax/f64/1024x1024/axis1/forward
softmax_row/softmax/f64/1024x1024/axis0/vjp
softmax_row/softmax/f64/1024x1024/axis1/vjp
softmax_row/log_softmax/f64/1024x1024/axis0/forward
softmax_row/log_softmax/f64/1024x1024/axis1/forward
softmax_row/log_softmax/f64/1024x1024/axis0/vjp
softmax_row/log_softmax/f64/1024x1024/axis1/vjp
softmax_row/masked_softmax/f64/1024x1024/axis0/forward
softmax_row/masked_softmax/f64/1024x1024/axis1/forward
softmax_row/masked_softmax/f64/1024x1024/axis0/vjp
softmax_row/masked_softmax/f64/1024x1024/axis1/vjp
softmax_row/masked_log_softmax/f64/1024x1024/axis0/forward
softmax_row/masked_log_softmax/f64/1024x1024/axis1/forward
softmax_row/masked_log_softmax/f64/1024x1024/axis0/vjp
softmax_row/masked_log_softmax/f64/1024x1024/axis1/vjp
softmax_row/softmax/f64/16x16/axis0/forward
softmax_row/softmax/f64/8x4096/axis0/forward
softmax_row/softmax/f64/1048576x1/axis0/forward
softmax_row/softmax/f64/262144x4/axis0/forward
softmax_row/softmax/f64/16384x1/axis0/forward
softmax_row/softmax/f64/16x16/axis0/vjp
softmax_row/softmax/f64/8x4096/axis0/vjp
softmax_row/softmax/f64/1048576x1/axis0/vjp
softmax_row/softmax/f64/262144x4/axis0/vjp
softmax_row/softmax/f64/16384x1/axis0/vjp
softmax_row/log_softmax/f64/16x16/axis0/forward
softmax_row/log_softmax/f64/8x4096/axis0/forward
softmax_row/log_softmax/f64/1048576x1/axis0/forward
softmax_row/log_softmax/f64/262144x4/axis0/forward
softmax_row/log_softmax/f64/16384x1/axis0/forward
softmax_row/log_softmax/f64/16x16/axis0/vjp
softmax_row/log_softmax/f64/8x4096/axis0/vjp
softmax_row/log_softmax/f64/1048576x1/axis0/vjp
softmax_row/log_softmax/f64/262144x4/axis0/vjp
softmax_row/log_softmax/f64/16384x1/axis0/vjp
norm_row/layer_norm/f32/1024x1024/axis0/forward
norm_row/layer_norm/f32/1024x1024/axis1/forward
norm_row/layer_norm/f32/262144x4/axis0/forward
norm_row/layer_norm/f32/1048576x1/axis0/forward
norm_row/layer_norm/f32/1024x1024/axis0/vjp_input
norm_row/layer_norm/f32/1024x1024/axis1/vjp_input
norm_row/layer_norm/f32/262144x4/axis0/vjp_input
norm_row/layer_norm/f32/1048576x1/axis0/vjp_input
norm_row/layer_norm/f32/1024x1024/axis0/vjp_params
norm_row/layer_norm/f32/1024x1024/axis1/vjp_params
norm_row/layer_norm/f32/262144x4/axis0/vjp_params
norm_row/layer_norm/f32/1048576x1/axis0/vjp_params
norm_row/rms_norm/f32/1024x1024/axis0/forward
norm_row/rms_norm/f32/1024x1024/axis1/forward
norm_row/rms_norm/f32/262144x4/axis0/forward
norm_row/rms_norm/f32/1048576x1/axis0/forward
norm_row/rms_norm/f32/1024x1024/axis0/vjp_input
norm_row/rms_norm/f32/1024x1024/axis1/vjp_input
norm_row/rms_norm/f32/262144x4/axis0/vjp_input
norm_row/rms_norm/f32/1048576x1/axis0/vjp_input
norm_row/rms_norm/f32/1024x1024/axis0/vjp_params
norm_row/rms_norm/f32/1024x1024/axis1/vjp_params
norm_row/rms_norm/f32/262144x4/axis0/vjp_params
norm_row/rms_norm/f32/1048576x1/axis0/vjp_params
norm_row/layer_norm/f64/1024x1024/axis0/forward
norm_row/layer_norm/f64/1024x1024/axis1/forward
norm_row/layer_norm/f64/262144x4/axis0/forward
norm_row/layer_norm/f64/1048576x1/axis0/forward
norm_row/layer_norm/f64/1024x1024/axis0/vjp_input
norm_row/layer_norm/f64/1024x1024/axis1/vjp_input
norm_row/layer_norm/f64/262144x4/axis0/vjp_input
norm_row/layer_norm/f64/1048576x1/axis0/vjp_input
norm_row/layer_norm/f64/1024x1024/axis0/vjp_params
norm_row/layer_norm/f64/1024x1024/axis1/vjp_params
norm_row/layer_norm/f64/262144x4/axis0/vjp_params
norm_row/layer_norm/f64/1048576x1/axis0/vjp_params
norm_row/rms_norm/f64/1024x1024/axis0/forward
norm_row/rms_norm/f64/1024x1024/axis1/forward
norm_row/rms_norm/f64/262144x4/axis0/forward
norm_row/rms_norm/f64/1048576x1/axis0/forward
norm_row/rms_norm/f64/1024x1024/axis0/vjp_input
norm_row/rms_norm/f64/1024x1024/axis1/vjp_input
norm_row/rms_norm/f64/262144x4/axis0/vjp_input
norm_row/rms_norm/f64/1048576x1/axis0/vjp_input
norm_row/rms_norm/f64/1024x1024/axis0/vjp_params
norm_row/rms_norm/f64/1024x1024/axis1/vjp_params
norm_row/rms_norm/f64/262144x4/axis0/vjp_params
norm_row/rms_norm/f64/1048576x1/axis0/vjp_params
```

## Protocol

- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB; host EVO-X2.
- Pins: 1T on CPU 0, 8T on CPUs 0-7; watched CPUs 0-7; observer/driver
  pinned to CPU 15.
- Idle gate before and after each job: 3 s window, 5.00 % busy ceiling on
  watched CPUs 0-7.
- ABBA, 3 rounds per cell, `reps=11`, `min_block_ms=40`; A = BEFORE 0.19.6,
  B = AFTER 0.19.7; 6 rows per arm per cell.
- Ratio = AFTER / BEFORE (>1 slower); `ratio_p5-ratio_p95` bounds the ratio
  from the 5th/95th percentiles of the per-arm rows.
- Dry-run in the build job: 5 cells (one softmax forward, one softmax vjp,
  one norm forward, one norm vjp_input, one norm vjp_params), 1 round,
  `reps=5`, `min_block_ms=20`.
- Known expected output-bit changes between 0.19.6 and 0.19.7: `f32` softmax
  forwards (row sum widened to `f64`, #649) and LayerNorm `vjp_input`
  (centered corrected cotangent, #646); all other cells should match bitwise.

## Jobs

| Job | Name | State at submission check | TimeLimit | Nice | Dependency |
|---:|---|---|---|---:|---|
| 10928 | `B-p450.1-build` | PENDING (behind A jobs) | 00:15:00 | 21500 | none |
| 10929 | `B-p450.1-cells1t` | PENDING | 00:15:00 | 21500 | afterok:10928 |
| 10930 | `B-p450.1-cells8t` | PENDING | 00:15:00 | 21500 | afterok:10928,afterany:10929 |

Submitted from `~/work/p450.1-softmax-0196-0197` on evo2. First queue check
right after submission showed job 10928 still PENDING behind the class A jobs
(10917 RUNNING; 10919, 10920, 10923, 10924 PENDING); its log did not exist yet.
`logs/test-only.log` records the `sbatch --test-only` checks (rc=0 for all
three job shapes).

## Harvest command

From the staged work folder on evo2 (`~/work/p450.1-softmax-0196-0197`):

```sh
python3 harvest.py --tsv results/threads1.job10929.tsv --out results/summary.job10929.tsv --bitwise-out results/bitwise.job10929.tsv --part ab --threads 1
python3 harvest.py --tsv results/threads8.job10930.tsv --out results/summary.job10930.tsv --bitwise-out results/bitwise.job10930.tsv --part ab --threads 8
```

## Files

- `build.py`, `driver.py`, `guard.sh`, `harness_template/`, `harvest.py`,
  `job.sbatch`, `submit.py`, `jobs.tsv`.
