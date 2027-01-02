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
  the workspace version to 0.19.7. 0.19.7 was not yet tagged or published on
  crates.io when the run was submitted: there is no `v0.19.7` tag and no
  crates.io 0.19.7 release yet; this is the release commit at the time of the
  job.
- Both revisions build the same standalone probe `row_probe` (baseline
  `RUSTFLAGS=""`, release with thin LTO and `codegen-units = 1`) and link
  `strided-basic`/`strided-nn` by path. Binaries are not committed.

## Host facts and jobs

- Host `EVO-X2`, Slurm partition `perf`, `--exclusive`, 16 CPUs (`nproc_all=16`),
  29 GB; jobs `10928` (build), `10929` (cells, 1T), `10930` (cells, 8T), all
  `COMPLETED` with exit `0:0` (`scontrol` check 23:13).
- `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`;
  `CARGO_BUILD_JOBS=8` for the build job; thread environment variables
  (`RAYON_NUM_THREADS`, `OMP_NUM_THREADS`, ...) all `UNSET` for the cell jobs.
- Power/frequency: `governor=performance`, `boost=0`, `max_freq=3000000` kHz
  (`power_check` pre and post OK for all three jobs).
- Observed core clocks from the raw rows: job 10929 median per-row
  `mhz_median` 2970.029–2983.464 MHz (min 2960.644, max 2987.648;
  `freq_check: min_mhz=2960.644 floor=2850.0 (recorded, not a refusal)`); job
  10930 `mhz_median` 2120.135–2977.293 MHz (min 2119.617, max 3002.572;
  `freq_check: min_mhz=2119.617 floor=2850.0 (recorded, not a refusal)`).
- Pins: 1T on CPU 0, 8T on CPUs 0–7; watched CPUs 0–7; observer/driver pinned
  to CPU 15.
- Idle checks (3 s window, 5.00 % busy limit): job 10929 pre 0.00 % / post
  1.00 %; job 10930 pre 0.00 % / post 0.33 %.
- Binary sha256 (`logs/binaries.sha256`, `logs/revisions.tsv`):
  `row_probe-before` `c8dff203740998e2223607d2ddf942c53a3c54c63f0efa0875acff3d2a75f111`,
  `row_probe-after` `e4bac984db1ffec1012fdfc4e4e21ed5d95c573b1be0632bd1226b51e066020c`.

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
- Expected output-bit changes between 0.19.6 and 0.19.7 before the run:
  `f32` softmax forwards (row sum widened to `f64`, #649) and LayerNorm
  `vjp_input` (centered corrected cotangent, #646). The observed hash changes
  are listed under Results.

## Results

All medians and ratios below are copied from `results/summary.job10929.tsv`
(1T) and `results/summary.job10930.tsv` (8T), which `harvest.py` derives from
`results/threads1.job10929.tsv` and `results/threads8.job10930.tsv`.

### Key 1024x1024 rows, 1T (job 10929)

| Cell | Before ns | After ns | Ratio | Ratio p5–p95 | Hash |
|---|---:|---:|---:|---|---|
| `softmax_row/softmax/f32/1024x1024/axis0/forward` | 480868.494 | 510041.797 | 1.0607 | 1.0565–1.0675 | no |
| `softmax_row/softmax/f32/1024x1024/axis1/forward` | 467442.740 | 502188.750 | 1.0743 | 1.0531–1.1195 | no |
| `softmax_row/softmax/f32/1024x1024/axis0/vjp` | 192245.798 | 208050.718 | 1.0822 | 1.0213–1.1036 | no |
| `softmax_row/softmax/f32/1024x1024/axis1/vjp` | 283895.396 | 278129.315 | 0.9797 | 0.9012–1.0559 | no |
| `softmax_row/log_softmax/f32/1024x1024/axis0/forward` | 469713.533 | 516639.065 | 1.0999 | 1.0758–1.1041 | no |
| `softmax_row/log_softmax/f32/1024x1024/axis1/forward` | 481029.606 | 528671.546 | 1.0990 | 1.0731–1.1200 | no |
| `softmax_row/log_softmax/f32/1024x1024/axis0/vjp` | 473186.747 | 488548.466 | 1.0325 | 1.0098–1.0724 | no |
| `softmax_row/log_softmax/f32/1024x1024/axis1/vjp` | 471662.206 | 472606.037 | 1.0020 | 0.9950–1.0152 | no |
| `softmax_row/masked_softmax/f32/1024x1024/axis0/forward` | 495827.531 | 524237.763 | 1.0573 | 1.0530–1.0618 | no |
| `softmax_row/masked_softmax/f32/1024x1024/axis1/forward` | 504544.679 | 533022.757 | 1.0564 | 1.0382–1.1041 | no |
| `softmax_row/masked_softmax/f32/1024x1024/axis0/vjp` | 314865.402 | 317729.031 | 1.0091 | 0.9763–1.0334 | no |
| `softmax_row/masked_softmax/f32/1024x1024/axis1/vjp` | 373429.321 | 378818.439 | 1.0144 | 0.9559–1.0532 | no |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis0/forward` | 489684.518 | 536752.427 | 1.0961 | 1.0934–1.1381 | no |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis1/forward` | 516345.507 | 557593.756 | 1.0799 | 1.0398–1.1088 | no |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis0/vjp` | 600520.493 | 600426.612 | 0.9998 | 0.9956–1.0249 | no |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis1/vjp` | 598473.963 | 590742.740 | 0.9871 | 0.9795–1.0015 | no |
| `softmax_row/softmax/f64/1024x1024/axis0/forward` | 1157212.857 | 1148129.300 | 0.9922 | 0.9879–0.9951 | yes |
| `softmax_row/softmax/f64/1024x1024/axis1/forward` | 1247413.859 | 1239593.641 | 0.9937 | 0.9867–1.0046 | yes |
| `softmax_row/softmax/f64/1024x1024/axis0/vjp` | 342863.812 | 339980.414 | 0.9916 | 0.9645–1.0162 | yes |
| `softmax_row/softmax/f64/1024x1024/axis1/vjp` | 585005.077 | 569878.805 | 0.9741 | 0.9538–0.9987 | yes |
| `softmax_row/log_softmax/f64/1024x1024/axis0/forward` | 1165600.224 | 1161136.600 | 0.9962 | 0.9940–1.0008 | yes |
| `softmax_row/log_softmax/f64/1024x1024/axis1/forward` | 1291256.790 | 1282037.710 | 0.9929 | 0.9911–0.9984 | yes |
| `softmax_row/log_softmax/f64/1024x1024/axis0/vjp` | 1188730.842 | 1085678.257 | 0.9133 | 0.8926–0.9191 | yes |
| `softmax_row/log_softmax/f64/1024x1024/axis1/vjp` | 1236585.204 | 1116636.294 | 0.9030 | 0.8942–0.9128 | yes |
| `softmax_row/masked_softmax/f64/1024x1024/axis0/forward` | 1189579.132 | 1186537.456 | 0.9974 | 0.9953–0.9992 | yes |
| `softmax_row/masked_softmax/f64/1024x1024/axis1/forward` | 1298098.613 | 1295748.355 | 0.9982 | 0.9891–1.0076 | yes |
| `softmax_row/masked_softmax/f64/1024x1024/axis0/vjp` | 480002.661 | 476361.129 | 0.9924 | 0.9233–1.0422 | yes |
| `softmax_row/masked_softmax/f64/1024x1024/axis1/vjp` | 666834.059 | 655307.221 | 0.9827 | 0.9064–1.0136 | yes |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis0/forward` | 1208233.742 | 1211404.697 | 1.0026 | 1.0011–1.0049 | yes |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis1/forward` | 1446369.071 | 1441702.232 | 0.9968 | 0.9888–1.0051 | yes |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis0/vjp` | 1292219.787 | 1223638.797 | 0.9469 | 0.9242–0.9836 | yes |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis1/vjp` | 1248081.594 | 1239094.019 | 0.9928 | 0.9833–1.0152 | yes |
| `norm_row/layer_norm/f32/1024x1024/axis0/forward` | 1569847.812 | 1444010.095 | 0.9198 | 0.9108–0.9221 | yes |
| `norm_row/layer_norm/f32/1024x1024/axis1/forward` | 461332.451 | 453326.137 | 0.9826 | 0.9815–0.9850 | yes |
| `norm_row/layer_norm/f32/1024x1024/axis0/vjp_input` | 2420876.176 | 2725745.533 | 1.1259 | 1.1243–1.1282 | no |
| `norm_row/layer_norm/f32/1024x1024/axis1/vjp_input` | 606974.784 | 674768.466 | 1.1117 | 1.0268–1.2218 | no |
| `norm_row/layer_norm/f32/1024x1024/axis0/vjp_params` | 271846.171 | 272067.068 | 1.0008 | 0.9971–1.0042 | yes |
| `norm_row/layer_norm/f32/1024x1024/axis1/vjp_params` | 974137.756 | 974371.280 | 1.0002 | 0.9954–1.0005 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis0/forward` | 967840.833 | 1006411.021 | 1.0399 | 1.0349–1.0417 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis1/forward` | 318984.770 | 361184.991 | 1.1323 | 1.1284–1.1342 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis0/vjp_input` | 2070404.825 | 2361144.471 | 1.1404 | 1.1370–1.1462 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis1/vjp_input` | 421593.253 | 418893.977 | 0.9936 | 0.9921–1.0199 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis0/vjp_params` | 159298.849 | 171467.473 | 1.0764 | 1.0655–1.0825 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis1/vjp_params` | 545840.767 | 545711.205 | 0.9998 | 0.9988–1.0006 | yes |
| `norm_row/layer_norm/f64/1024x1024/axis0/forward` | 1662765.688 | 1699372.746 | 1.0220 | 1.0055–1.0317 | yes |
| `norm_row/layer_norm/f64/1024x1024/axis1/forward` | 938601.031 | 941923.625 | 1.0035 | 0.9978–1.0061 | yes |
| `norm_row/layer_norm/f64/1024x1024/axis0/vjp_input` | 2203344.895 | 2780949.833 | 1.2621 | 1.2562–1.2639 | no |
| `norm_row/layer_norm/f64/1024x1024/axis1/vjp_input` | 1306977.435 | 1474726.903 | 1.1283 | 1.0823–1.1781 | no |
| `norm_row/layer_norm/f64/1024x1024/axis0/vjp_params` | 564691.115 | 604961.705 | 1.0713 | 1.0526–1.0770 | yes |
| `norm_row/layer_norm/f64/1024x1024/axis1/vjp_params` | 1002762.688 | 994118.438 | 0.9914 | 0.9898–0.9986 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis0/forward` | 1083902.444 | 1015970.187 | 0.9373 | 0.9132–0.9487 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis1/forward` | 706814.129 | 710479.534 | 1.0052 | 1.0033–1.0116 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis0/vjp_input` | 1845170.641 | 2375348.147 | 1.2873 | 1.2794–1.2915 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis1/vjp_input` | 862453.810 | 941375.596 | 1.0915 | 1.0284–1.1080 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis0/vjp_params` | 324023.362 | 370551.047 | 1.1436 | 1.1395–1.1487 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis1/vjp_params` | 547643.469 | 547578.401 | 0.9999 | 0.9911–1.0016 | yes |

### Key 1024x1024 rows, 8T (job 10930)

| Cell | Before ns | After ns | Ratio | Ratio p5–p95 | Hash |
|---|---:|---:|---:|---|---|
| `softmax_row/softmax/f32/1024x1024/axis0/forward` | 71423.409 | 73527.216 | 1.0295 | 1.0243–1.0368 | no |
| `softmax_row/softmax/f32/1024x1024/axis1/forward` | 200535.031 | 238386.969 | 1.1888 | 1.1030–1.3137 | no |
| `softmax_row/softmax/f32/1024x1024/axis0/vjp` | 47502.199 | 47790.130 | 1.0061 | 0.9749–1.0238 | no |
| `softmax_row/softmax/f32/1024x1024/axis1/vjp` | 216866.675 | 235068.499 | 1.0839 | 1.0270–1.1204 | no |
| `softmax_row/log_softmax/f32/1024x1024/axis0/forward` | 69450.110 | 75431.341 | 1.0861 | 1.0691–1.0940 | no |
| `softmax_row/log_softmax/f32/1024x1024/axis1/forward` | 202817.733 | 256093.340 | 1.2627 | 1.1223–1.3365 | no |
| `softmax_row/log_softmax/f32/1024x1024/axis0/vjp` | 68146.550 | 67624.390 | 0.9923 | 0.9734–1.0037 | no |
| `softmax_row/log_softmax/f32/1024x1024/axis1/vjp` | 225823.564 | 223409.931 | 0.9893 | 0.8959–1.0803 | no |
| `softmax_row/masked_softmax/f32/1024x1024/axis0/forward` | 74938.943 | 78723.492 | 1.0505 | 1.0428–1.0666 | no |
| `softmax_row/masked_softmax/f32/1024x1024/axis1/forward` | 208663.774 | 221796.728 | 1.0629 | 0.9481–1.2139 | no |
| `softmax_row/masked_softmax/f32/1024x1024/axis0/vjp` | 64710.110 | 65237.001 | 1.0081 | 1.0019–1.0883 | no |
| `softmax_row/masked_softmax/f32/1024x1024/axis1/vjp` | 225682.104 | 217828.739 | 0.9652 | 0.9236–1.0287 | no |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis0/forward` | 71979.022 | 77949.083 | 1.0829 | 1.0766–1.0900 | no |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis1/forward` | 216286.482 | 268985.580 | 1.2437 | 1.0927–1.4220 | no |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis0/vjp` | 83541.923 | 83310.863 | 0.9972 | 0.9809–1.0054 | no |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis1/vjp` | 162627.954 | 162728.053 | 1.0006 | 0.8070–1.1608 | no |
| `softmax_row/softmax/f64/1024x1024/axis0/forward` | 156708.846 | 155761.135 | 0.9940 | 0.9131–1.0418 | yes |
| `softmax_row/softmax/f64/1024x1024/axis1/forward` | 318696.238 | 313258.512 | 0.9829 | 0.8365–1.1853 | yes |
| `softmax_row/softmax/f64/1024x1024/axis0/vjp` | 73227.740 | 72649.986 | 0.9921 | 0.8337–1.0383 | yes |
| `softmax_row/softmax/f64/1024x1024/axis1/vjp` | 396169.657 | 403843.076 | 1.0194 | 1.0011–1.0519 | yes |
| `softmax_row/log_softmax/f64/1024x1024/axis0/forward` | 156540.034 | 156946.595 | 1.0026 | 0.9945–1.0057 | yes |
| `softmax_row/log_softmax/f64/1024x1024/axis1/forward` | 296016.525 | 283546.080 | 0.9579 | 0.8014–1.0380 | yes |
| `softmax_row/log_softmax/f64/1024x1024/axis0/vjp` | 185145.141 | 137629.332 | 0.7434 | 0.7105–0.8611 | yes |
| `softmax_row/log_softmax/f64/1024x1024/axis1/vjp` | 296736.417 | 275400.269 | 0.9281 | 0.7155–1.0181 | yes |
| `softmax_row/masked_softmax/f64/1024x1024/axis0/forward` | 161384.710 | 160592.030 | 0.9951 | 0.9873–1.0081 | yes |
| `softmax_row/masked_softmax/f64/1024x1024/axis1/forward` | 303241.288 | 294221.559 | 0.9703 | 0.9208–1.1826 | yes |
| `softmax_row/masked_softmax/f64/1024x1024/axis0/vjp` | 92856.634 | 91196.882 | 0.9821 | 0.8953–1.0231 | yes |
| `softmax_row/masked_softmax/f64/1024x1024/axis1/vjp` | 433343.890 | 414255.835 | 0.9560 | 0.9412–0.9779 | yes |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis0/forward` | 161456.771 | 161518.599 | 1.0004 | 0.9981–1.0063 | yes |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis1/forward` | 340703.384 | 360987.916 | 1.0595 | 0.8375–1.2020 | yes |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis0/vjp` | 170141.574 | 159357.697 | 0.9366 | 0.9186–0.9775 | yes |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis1/vjp` | 290657.727 | 279844.075 | 0.9628 | 0.7481–1.1652 | yes |
| `norm_row/layer_norm/f32/1024x1024/axis0/forward` | 285131.469 | 264965.724 | 0.9293 | 0.9242–0.9337 | yes |
| `norm_row/layer_norm/f32/1024x1024/axis1/forward` | 275504.614 | 284398.759 | 1.0323 | 1.0095–1.0643 | yes |
| `norm_row/layer_norm/f32/1024x1024/axis0/vjp_input` | 450703.228 | 485808.709 | 1.0779 | 1.0707–1.0839 | no |
| `norm_row/layer_norm/f32/1024x1024/axis1/vjp_input` | 420058.594 | 422995.888 | 1.0070 | 1.0031–1.0163 | no |
| `norm_row/layer_norm/f32/1024x1024/axis0/vjp_params` | 81122.556 | 81396.249 | 1.0034 | 0.9838–1.0108 | yes |
| `norm_row/layer_norm/f32/1024x1024/axis1/vjp_params` | 978128.341 | 977508.232 | 0.9994 | 0.9973–1.0012 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis0/forward` | 180363.633 | 187032.965 | 1.0370 | 1.0260–1.0463 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis1/forward` | 125857.206 | 134445.696 | 1.0682 | 1.0065–1.0935 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis0/vjp_input` | 386546.219 | 439761.472 | 1.1377 | 1.1275–1.1398 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis1/vjp_input` | 216183.283 | 218209.152 | 1.0094 | 0.8244–1.1267 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis0/vjp_params` | 50287.981 | 54616.785 | 1.0861 | 1.0614–1.0977 | yes |
| `norm_row/rms_norm/f32/1024x1024/axis1/vjp_params` | 548488.131 | 548453.083 | 0.9999 | 0.9958–1.0038 | yes |
| `norm_row/layer_norm/f64/1024x1024/axis0/forward` | 295125.201 | 304926.329 | 1.0332 | 1.0248–1.0402 | yes |
| `norm_row/layer_norm/f64/1024x1024/axis1/forward` | 383132.157 | 387343.128 | 1.0110 | 0.9912–1.0469 | yes |
| `norm_row/layer_norm/f64/1024x1024/axis0/vjp_input` | 407664.905 | 485913.136 | 1.1919 | 1.1855–1.1991 | no |
| `norm_row/layer_norm/f64/1024x1024/axis1/vjp_input` | 485005.132 | 497123.875 | 1.0250 | 0.9303–1.1055 | no |
| `norm_row/layer_norm/f64/1024x1024/axis0/vjp_params` | 163223.829 | 174699.767 | 1.0703 | 1.0561–1.1521 | yes |
| `norm_row/layer_norm/f64/1024x1024/axis1/vjp_params` | 1002708.150 | 1006796.493 | 1.0041 | 0.9918–1.0112 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis0/forward` | 236643.027 | 191623.876 | 0.8098 | 0.7979–0.8304 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis1/forward` | 297052.417 | 301176.262 | 1.0139 | 0.9919–1.0240 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis0/vjp_input` | 345290.412 | 428713.922 | 1.2416 | 1.2359–1.2466 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis1/vjp_input` | 398856.797 | 391103.499 | 0.9806 | 0.9373–1.0424 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis0/vjp_params` | 94033.534 | 105786.612 | 1.1250 | 1.1128–1.1285 | yes |
| `norm_row/rms_norm/f64/1024x1024/axis1/vjp_params` | 550716.092 | 550594.409 | 0.9998 | 0.9940–1.0020 | yes |

### Ratios > 1.03

1T (job 10929): **34** rows with `ratio > 1.03`, worst
`norm_row/rms_norm/f64/1024x1024/axis0/vjp_input` at **1.2873**.
The full list:

| Cell | Ratio | Ratio p5–p95 |
|---|---:|---|
| `norm_row/rms_norm/f64/1024x1024/axis0/vjp_input` | 1.2873 | 1.2794–1.2915 |
| `norm_row/layer_norm/f64/1024x1024/axis0/vjp_input` | 1.2621 | 1.2562–1.2639 |
| `norm_row/rms_norm/f64/1024x1024/axis0/vjp_params` | 1.1436 | 1.1395–1.1487 |
| `norm_row/rms_norm/f32/1024x1024/axis0/vjp_input` | 1.1404 | 1.1370–1.1462 |
| `norm_row/rms_norm/f32/1024x1024/axis1/forward` | 1.1323 | 1.1284–1.1342 |
| `norm_row/layer_norm/f64/1024x1024/axis1/vjp_input` | 1.1283 | 1.0823–1.1781 |
| `norm_row/layer_norm/f32/1024x1024/axis0/vjp_input` | 1.1259 | 1.1243–1.1282 |
| `softmax_row/softmax/f32/8x4096/axis0/forward` | 1.1231 | 1.1161–1.1321 |
| `norm_row/layer_norm/f32/1024x1024/axis1/vjp_input` | 1.1117 | 1.0268–1.2218 |
| `softmax_row/softmax/f32/1048576x1/axis0/vjp` | 1.1002 | 1.0991–1.1040 |
| `softmax_row/log_softmax/f32/1024x1024/axis0/forward` | 1.0999 | 1.0758–1.1041 |
| `softmax_row/log_softmax/f32/1024x1024/axis1/forward` | 1.0990 | 1.0731–1.1200 |
| `softmax_row/softmax/f32/262144x4/axis0/vjp` | 1.0976 | 1.0929–1.0994 |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis0/forward` | 1.0961 | 1.0934–1.1381 |
| `norm_row/rms_norm/f64/1024x1024/axis1/vjp_input` | 1.0915 | 1.0284–1.1080 |
| `softmax_row/softmax/f32/16x16/axis0/forward` | 1.0874 | 1.0572–1.1156 |
| `softmax_row/softmax/f32/1024x1024/axis0/vjp` | 1.0822 | 1.0213–1.1036 |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis1/forward` | 1.0799 | 1.0398–1.1088 |
| `norm_row/rms_norm/f32/1024x1024/axis0/vjp_params` | 1.0764 | 1.0655–1.0825 |
| `softmax_row/softmax/f32/1024x1024/axis1/forward` | 1.0743 | 1.0531–1.1195 |
| `norm_row/layer_norm/f64/1024x1024/axis0/vjp_params` | 1.0713 | 1.0526–1.0770 |
| `softmax_row/softmax/f32/16384x1/axis0/forward` | 1.0665 | 1.0619–1.0719 |
| `softmax_row/log_softmax/f32/16384x1/axis0/forward` | 1.0627 | 1.0595–1.0642 |
| `softmax_row/softmax/f32/262144x4/axis0/forward` | 1.0620 | 1.0607–1.0665 |
| `softmax_row/softmax/f32/1048576x1/axis0/forward` | 1.0616 | 1.0549–1.0639 |
| `softmax_row/softmax/f32/1024x1024/axis0/forward` | 1.0607 | 1.0565–1.0675 |
| `softmax_row/masked_softmax/f32/1024x1024/axis0/forward` | 1.0573 | 1.0530–1.0618 |
| `softmax_row/log_softmax/f32/1048576x1/axis0/forward` | 1.0571 | 1.0564–1.0605 |
| `softmax_row/masked_softmax/f32/1024x1024/axis1/forward` | 1.0564 | 1.0382–1.1041 |
| `softmax_row/log_softmax/f32/262144x4/axis0/forward` | 1.0561 | 1.0547–1.0583 |
| `softmax_row/log_softmax/f32/16x16/axis0/forward` | 1.0418 | 1.0241–1.0539 |
| `norm_row/rms_norm/f32/1024x1024/axis0/forward` | 1.0399 | 1.0349–1.0417 |
| `norm_row/rms_norm/f64/1048576x1/axis0/vjp_params` | 1.0335 | 0.9815–1.0686 |
| `softmax_row/log_softmax/f32/1024x1024/axis0/vjp` | 1.0325 | 1.0098–1.0724 |

8T (job 10930): **28** rows with `ratio > 1.03`, worst
`softmax_row/log_softmax/f32/1024x1024/axis1/forward` at **1.2627**.
The full list:

| Cell | Ratio | Ratio p5–p95 |
|---|---:|---|
| `softmax_row/log_softmax/f32/1024x1024/axis1/forward` | 1.2627 | 1.1223–1.3365 |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis1/forward` | 1.2437 | 1.0927–1.4220 |
| `norm_row/rms_norm/f64/1024x1024/axis0/vjp_input` | 1.2416 | 1.2359–1.2466 |
| `norm_row/layer_norm/f64/1024x1024/axis0/vjp_input` | 1.1919 | 1.1855–1.1991 |
| `softmax_row/softmax/f32/1024x1024/axis1/forward` | 1.1888 | 1.1030–1.3137 |
| `norm_row/rms_norm/f32/1024x1024/axis0/vjp_input` | 1.1377 | 1.1275–1.1398 |
| `norm_row/rms_norm/f64/1024x1024/axis0/vjp_params` | 1.1250 | 1.1128–1.1285 |
| `softmax_row/softmax/f32/16x16/axis0/forward` | 1.0886 | 1.0467–1.1297 |
| `softmax_row/log_softmax/f32/1024x1024/axis0/forward` | 1.0861 | 1.0691–1.0940 |
| `norm_row/rms_norm/f32/1024x1024/axis0/vjp_params` | 1.0861 | 1.0614–1.0977 |
| `softmax_row/softmax/f32/1024x1024/axis1/vjp` | 1.0839 | 1.0270–1.1204 |
| `softmax_row/masked_log_softmax/f32/1024x1024/axis0/forward` | 1.0829 | 1.0766–1.0900 |
| `softmax_row/softmax/f32/8x4096/axis0/forward` | 1.0816 | 1.0709–1.0920 |
| `norm_row/layer_norm/f32/1024x1024/axis0/vjp_input` | 1.0779 | 1.0707–1.0839 |
| `softmax_row/log_softmax/f32/16384x1/axis0/forward` | 1.0741 | 1.0688–1.0800 |
| `norm_row/layer_norm/f64/1024x1024/axis0/vjp_params` | 1.0703 | 1.0561–1.1521 |
| `norm_row/rms_norm/f32/1024x1024/axis1/forward` | 1.0682 | 1.0065–1.0935 |
| `softmax_row/masked_softmax/f32/1024x1024/axis1/forward` | 1.0629 | 0.9481–1.2139 |
| `softmax_row/softmax/f32/16384x1/axis0/forward` | 1.0611 | 1.0569–1.0698 |
| `softmax_row/masked_log_softmax/f64/1024x1024/axis1/forward` | 1.0595 | 0.8375–1.2020 |
| `softmax_row/masked_softmax/f32/1024x1024/axis0/forward` | 1.0505 | 1.0428–1.0666 |
| `norm_row/rms_norm/f32/1048576x1/axis0/vjp_params` | 1.0400 | 0.9469–1.1266 |
| `norm_row/rms_norm/f64/262144x4/axis0/vjp_params` | 1.0393 | 0.9022–1.1080 |
| `norm_row/rms_norm/f32/1024x1024/axis0/forward` | 1.0370 | 1.0260–1.0463 |
| `softmax_row/log_softmax/f32/16x16/axis0/forward` | 1.0348 | 1.0207–1.0561 |
| `norm_row/layer_norm/f64/1024x1024/axis0/forward` | 1.0332 | 1.0248–1.0402 |
| `norm_row/layer_norm/f32/1024x1024/axis1/forward` | 1.0323 | 1.0095–1.0643 |
| `norm_row/rms_norm/f64/1048576x1/axis0/vjp_params` | 1.0305 | 0.9591–1.0823 |

### Bitwise output hashes

`results/bitwise.job10929.tsv` and `results/bitwise.job10930.tsv` each cover
all 120 cells: **80 cells `hash_match=yes`, 40 `hash_match=no`** at both thread
counts, with `before_hashes_unique=1` and `after_hashes_unique=1` for every
cell (each arm is deterministic across the 6 rows).

The 40 changed cells are the same at 1T and 8T:

- `softmax_row`, `f32`, all four forms (`softmax`, `log_softmax`,
  `masked_softmax`, `masked_log_softmax`) on `1024x1024` axis0/axis1,
  `forward` and `vjp` (16 cells);
- `softmax_row/softmax/f32` and `softmax_row/log_softmax/f32` on the short/long
  rows (`16x16`, `8x4096`, `1048576x1`, `262144x4`, `16384x1`), `forward` and
  `vjp`, except `log_softmax/f32/{1048576x1,16384x1}` forward and vjp, which
  match (16 cells);
- `norm_row/layer_norm`, `vjp_input`, `f32` and `f64`, all four shapes (8
  cells).

All `softmax_row/f64` cells and all `norm_row/rms_norm` cells match bitwise.

## Jobs

| Job | Name | Final state | TimeLimit | Nice | Dependency |
|---:|---|---|---|---:|---|
| 10928 | `B-p450.1-build` | COMPLETED (0:0) | 00:15:00 | 21500 | none |
| 10929 | `B-p450.1-cells1t` | COMPLETED (0:0) | 00:15:00 | 21500 | afterok:10928 |
| 10930 | `B-p450.1-cells8t` | COMPLETED (0:0) | 00:15:00 | 21500 | afterok:10928,afterany:10929 |

Submitted from `~/work/p450.1-softmax-0196-0197` on evo2. All three jobs
completed with exit `0:0` (`scontrol` check 23:13). `logs/test-only.log`
records the `sbatch --test-only` checks (rc=0 for all three job shapes).
`logs/env.job10928.build.txt`, `logs/env.job10929.cells1.txt` and
`logs/env.job10930.cells8.txt` record the host/thread environment of each job;
`logs/cells.tsv` is the 120-cell list; `logs/binaries.sha256` and
`logs/revisions.tsv` record the binary and source pins.

## Harvest command

From the staged work folder on evo2 (`~/work/p450.1-softmax-0196-0197`):

```sh
python3 harvest.py --tsv results/threads1.job10929.tsv --out results/summary.job10929.tsv --bitwise-out results/bitwise.job10929.tsv --part ab --threads 1
python3 harvest.py --tsv results/threads8.job10930.tsv --out results/summary.job10930.tsv --bitwise-out results/bitwise.job10930.tsv --part ab --threads 8
```

## Files

- Probe harness and submission scripts: `build.py`, `driver.py`, `guard.sh`,
  `harness_template/`, `harvest.py`, `job.sbatch`, `submit.py`, `jobs.tsv`.
- Job logs: `slurm-10928.out`, `slurm-10929.out`, `slurm-10930.out`,
  `logs/env.job10928.build.txt`, `logs/env.job10929.cells1.txt`,
  `logs/env.job10930.cells8.txt`, `logs/cells.tsv`, `logs/binaries.sha256`,
  `logs/revisions.tsv`, `logs/test-only.log`.
- Raw results: `results/threads1.job10929.tsv` (1440 data rows),
  `results/threads8.job10930.tsv` (1440 data rows),
  `results/dryrun.job10928.tsv` (20 data rows).
- Harvested results: `results/summary.job10929.tsv` (120 data rows),
  `results/summary.job10930.tsv` (120 data rows),
  `results/bitwise.job10929.tsv` (120 data rows),
  `results/bitwise.job10930.tsv` (120 data rows).
