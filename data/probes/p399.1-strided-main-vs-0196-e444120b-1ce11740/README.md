# strided-rs main vs tag 0.19.6 rows (p399.1, evo2)

Class A comparison for the next strided-rs release: BEFORE is tag `0.19.6`
(`e444120b872dba2a186de3bb5553e3d48f83e8ce`), AFTER is strided-rs `main`
(`1ce117408d4c35f0f2b3597a29726e08f8bdf4d9`, containing #646/#649/#652/#653
plus #654/#655/#659/#660). Ordered by the owner.

## Revisions and binaries

- BEFORE (tag 0.19.6): `e444120b872dba2a186de3bb5553e3d48f83e8ce`
- AFTER (strided-rs main): `1ce117408d4c35f0f2b3597a29726e08f8bdf4d9`
- Build: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`,
  `RUSTFLAGS="-C target-cpu=znver5"`, release build; `kache doctor --verify` ran in
  job 10344 (`logs/build.10344.log`). Binaries are not committed; SHA-256 in
  `logs/binaries.sha256`.

## Host, jobs and rows

- Host EVO-X2 (AMD Ryzen AI MAX+ 395), `nproc --all` = 16, Slurm partition `perf`,
  `--exclusive`, 16 CPUs; governor `performance`, boost off,
  `scaling_max_freq` = 3000000 kHz; power checks OK before/after every job.
- Job ids and states (all COMPLETED, exit 0:0; start from each job's log, end
  from the lead's job inspection, time limit from `jobs.tsv`; Slurm accounting
  was unavailable and no Slurm stdout files were present in the work folder):

| Job | Kind | State | Start | End | TimeLimit | Dependency | Rows |
|---:|---|---|---|---|---|---|---:|
| 10344 | build + dryrun (4T) | COMPLETED 0:0 | 2026-12-31T17:02:30+09:00 | 2026-12-31T17:08:14 | 00:30:00 | afterany:10343 | 276 |
| 10345 | cells 1T | COMPLETED 0:0 | 2026-12-31T17:08:16+09:00 | 2026-12-31T17:11:39 | 00:30:00 | afterok:10344 | 1248 |
| 10346 | cells 8T | COMPLETED 0:0 | 2026-12-31T17:11:41+09:00 | 2026-12-31T17:12:41 | 00:30:00 | afterok:10344,afterany:10345 | 480 |

- Raw rows: `results/dryrun.job10344.{tsv,jsonl}` (276 rows, 69 cells,
  1 round at 4T), `results/threads1.job10345.{tsv,jsonl}` (1248 rows,
  104 cells x 3 rounds x 4 positions), `results/threads8.job10346.{tsv,jsonl}`
  (480 rows, 40 cells x 3 rounds x 4 positions; `norm_silu` is 1T-only and
  absent at 8T). Total 2004 rows.
- Logs end `BUILD_OK` / `DRIVER_OK` / `THREADS_OK`; idle checks passed
  (3 s window, 5.00 % ceiling): build pre 0.33 % / post 0.34 %, 1T pre 0.34 % /
  post 0.33 %, 8T pre 0.00 % / post 0.00 %.
- Pins: 1T CPU 0, watch 0, observer 15; 8T CPUs 0-7, watch 0-7, observer 15;
  dryrun 4T CPUs 0-3, watch 0-3, observer 15.

### Recorded CPU MHz (caveat)

The driver samples `scaling_cur_freq` around each invocation. Many short rows
record `mhz_median = 2000.000` (the observed frequency floor); `freq_check`
recorded `min_mhz=2000.000 floor=2850.0 (recorded, not a refusal)`.

| Job | Rows | MHz median (all) | MHz median (non-2000 rows) | MHz p5-p95 (non-2000) | MHz min (non-2000) | rows with `mhz_median=2000` | rows with `mhz_min=2000` |
|---:|---:|---:|---:|---|---:|---:|---:|
| 10344 | 276 | 2000.000 | 2968.910 | 2963.394-2981.054 | 2945.719 | 258 | 265 |
| 10345 | 1248 | 2980.969 | 2980.969 | 2979.561-2989.825 | 2964.601 | 0 | 3 |
| 10346 | 480 | 2967.247 | 2970.281 | 2952.674-2993.684 | 2909.271 | 108 | 195 |

## Protocol and harvest

- ABBA as recorded in the rows: `driver.py` uses positions `A,B,B,A` with
  `A = before`, `B = after`, 3 rounds per cell, so each cell has 12 rows
  (6 before, 6 after). `harvest.py` validates the `A,B,B,A` sequence per
  (cell, round) in file order and takes the median of the 6 rows per arm.
- Ratio = AFTER / BEFORE (>1 slower); delta = (ratio - 1) x 100.
- Dryrun (job 10344, 4T, 1 round) is excluded from the summary and gate.
- Scope classification: (A) LayerNorm input VJP (#646): `row_families/A/*/layer_norm/vjp_input`
  and `norm_silu/*/vjp_{fused,two_pass}`; (B) f32 softmax_row sums (#649):
  `softmax_extra` B cells; (C) long rows split across threads (#652):
  `row_families/C/*`, `row_probe/*` and `softmax_extra` C cells; (D) complex
  expm1/log1p (#653): no cell in this run (see coverage limits).
- Output hashes (`row_probe` only): f64 `1048576x1` matches before/after
  (`ee3772985199235c`); f32 `1048576x1` differs
  (`b251b86204301ceb` -> `127bd16cd40e2d2f`). Bitwise equality is therefore
  not claimed for the f32 long softmax row cell.

## Gate result

Gate: no cell slower than 3 % except the LayerNorm input VJP cells of (A).
**The gate FAILS**: 14 non-exempt cells have ratio > 1.03 (9 at 1T, 5 at 8T).
All are scope (B)/(C) softmax f32 cells, none is a LayerNorm input VJP cell.
In addition, 64 LayerNorm input VJP cells exceed 1.03 (62 at 1T, 2 at 8T;
largest `norm_silu/f32/w512-r16/vjp_fused` 1T = 1.5190); they are exempt.

Non-exempt cells > 1.03:

| Threads | Scope | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |
|---:|---|---|---:|---:|---:|---:|
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 8000.000 | 26500.000 | 3.3125 | +231.25% |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 8000.000 | 25500.000 | 3.1875 | +218.75% |
| 1T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 8T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3000.000 | 4000.000 | 1.3333 | +33.33% |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l1` | 43500.000 | 46500.000 | 1.0690 | +6.90% |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l0` | 45000.000 | 48000.000 | 1.0667 | +6.67% |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l0` | 498000.000 | 529500.000 | 1.0633 | +6.33% |
| 1T | C | `row_probe/f32_softmax_long_1048576` | 489993.466 | 520008.294 | 1.0613 | +6.13% |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l1` | 502500.000 | 532000.000 | 1.0587 | +5.87% |
| 1T | C | `softmax_extra/row/f32/i1-a1048576-o1-l1` | 502000.000 | 531000.000 | 1.0578 | +5.78% |

## Coverage limits

- `row_families` is f64 only; no f32 `row_families` cells exist in this run.
- There is no masked f32 `softmax_row` harness, so masked f32 softmax_row is
  not measured.
- `softmax_plus_eps_axis_f32` shapes are fixed; only the fixed shapes were
  measured, no shape sweep.
- `row_probe` covers only `1048576x1` f32/f64 forward, not other shapes or
  modes.
- No fused complex `map_into` cell exists in this run; scope (D) complex
  expm1/log1p correctness and fused `map_into` are not measured by these rows.
- `norm_silu` is a serial harness run at 1T only (no 8T rows); the 8T job
  covers 40 cells (3 row_families A, 12 row_families C, 2 row_probe, 23
  softmax_extra) without the 64 norm_silu cells.
- The dryrun is 1 round at 4T and is excluded from the summary and gate.
- The f32 `softmax_extra` cells at 8192 elements are quantised to 1000 ns
  (reported median 3000 vs 4000 ns); the 16384-element 8T cells are
  8000 vs 25500/26500 ns.

## Full table

Ordered as in `summary.tsv`: cells over 1.03 first (worst ratio first), then
1-3 %, then under 1 %. `Gate` is `FAIL` for non-exempt cells > 1.03,
`exempt` for LayerNorm input VJP cells > 1.03, else `pass`.

| Threads | Scope | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | >1.03 | LayerNorm VJP | Gate |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1T | A | `norm_silu/f32/w1024-r1/vjp_fused` | 723.000 | 1096.000 | 1.5159 | +51.59% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r1/vjp_two_pass` | 1128.000 | 1333.500 | 1.1822 | +18.22% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r16/vjp_fused` | 11699.000 | 17682.500 | 1.5115 | +51.15% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r16/vjp_two_pass` | 17512.500 | 20840.000 | 1.1900 | +19.00% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r256/vjp_fused` | 209657.000 | 295489.000 | 1.4094 | +40.94% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r256/vjp_two_pass` | 316657.500 | 361767.000 | 1.1425 | +14.25% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r4096/vjp_fused` | 4403694.000 | 5587534.500 | 1.2688 | +26.88% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r4096/vjp_two_pass` | 5620335.000 | 6225778.000 | 1.1077 | +10.77% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r1/vjp_fused` | 1473.000 | 2202.000 | 1.4949 | +49.49% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r1/vjp_two_pass` | 2150.000 | 2571.500 | 1.1960 | +19.60% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r16/vjp_fused` | 23836.500 | 34904.000 | 1.4643 | +46.43% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r16/vjp_two_pass` | 35447.000 | 41496.000 | 1.1706 | +17.06% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r256/vjp_fused` | 393199.500 | 573453.000 | 1.4584 | +45.84% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r256/vjp_two_pass` | 586409.500 | 687179.500 | 1.1718 | +17.18% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r4096/vjp_fused` | 9689663.500 | 12116529.000 | 1.2505 | +25.05% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r4096/vjp_two_pass` | 13056553.000 | 13743322.000 | 1.0526 | +5.26% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r1/vjp_fused` | 2943.500 | 4414.500 | 1.4997 | +49.97% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r1/vjp_two_pass` | 4361.000 | 5211.000 | 1.1949 | +19.49% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r16/vjp_fused` | 50533.500 | 73964.000 | 1.4637 | +46.37% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r16/vjp_two_pass` | 74579.000 | 88505.000 | 1.1867 | +18.67% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r256/vjp_fused` | 817997.000 | 1198941.500 | 1.4657 | +46.57% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r256/vjp_two_pass` | 1210818.500 | 1434918.500 | 1.1851 | +18.51% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r4096/vjp_fused` | 18272588.000 | 24618765.000 | 1.3473 | +34.73% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r4096/vjp_two_pass` | 27008455.500 | 28739689.000 | 1.0641 | +6.41% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r1/vjp_fused` | 378.000 | 571.500 | 1.5119 | +51.19% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r1/vjp_two_pass` | 617.000 | 724.000 | 1.1734 | +17.34% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r16/vjp_fused` | 5905.000 | 8969.500 | 1.5190 | +51.90% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r16/vjp_two_pass` | 9166.000 | 10852.500 | 1.1840 | +18.40% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r256/vjp_fused` | 100429.000 | 146295.000 | 1.4567 | +45.67% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r256/vjp_two_pass` | 153269.000 | 178983.500 | 1.1678 | +16.78% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r4096/vjp_fused` | 1955876.500 | 2691348.500 | 1.3760 | +37.60% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r4096/vjp_two_pass` | 2551912.500 | 2993423.500 | 1.1730 | +17.30% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r1/vjp_fused` | 888.000 | 1285.000 | 1.4471 | +44.71% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r1/vjp_two_pass` | 1267.500 | 1473.500 | 1.1625 | +16.25% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r16/vjp_fused` | 14548.500 | 20209.500 | 1.3891 | +38.91% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r16/vjp_two_pass` | 21079.000 | 23935.500 | 1.1355 | +13.55% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r256/vjp_fused` | 244717.000 | 337550.000 | 1.3793 | +37.93% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r256/vjp_two_pass` | 352501.000 | 402445.000 | 1.1417 | +14.17% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r4096/vjp_fused` | 7259692.000 | 7880112.500 | 1.0855 | +8.55% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r4096/vjp_two_pass` | 9109052.500 | 9032028.500 | 0.9915 | -0.85% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r1/vjp_fused` | 1828.500 | 2568.000 | 1.4044 | +40.44% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r1/vjp_two_pass` | 2616.000 | 3028.000 | 1.1575 | +15.75% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r16/vjp_fused` | 32433.000 | 44542.000 | 1.3734 | +37.34% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r16/vjp_two_pass` | 45200.500 | 53263.000 | 1.1784 | +17.84% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r256/vjp_fused` | 530179.500 | 724143.500 | 1.3658 | +36.58% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r256/vjp_two_pass` | 757444.000 | 872480.000 | 1.1519 | +15.19% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r4096/vjp_fused` | 13728864.000 | 16633653.000 | 1.2116 | +21.16% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r4096/vjp_two_pass` | 19995253.000 | 19675389.500 | 0.9840 | -1.60% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r1/vjp_fused` | 3727.000 | 5202.000 | 1.3958 | +39.58% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r1/vjp_two_pass` | 5307.500 | 6111.000 | 1.1514 | +15.14% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r16/vjp_fused` | 66310.000 | 90547.000 | 1.3655 | +36.55% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r16/vjp_two_pass` | 96128.000 | 109991.500 | 1.1442 | +14.42% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r256/vjp_fused` | 1251574.500 | 1710202.000 | 1.3664 | +36.64% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r256/vjp_two_pass` | 2083808.000 | 2015195.000 | 0.9671 | -3.29% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r4096/vjp_fused` | 25990271.000 | 33355586.500 | 1.2834 | +28.34% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r4096/vjp_two_pass` | 43075217.500 | 39354257.500 | 0.9136 | -8.64% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r1/vjp_fused` | 453.500 | 653.000 | 1.4399 | +43.99% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r1/vjp_two_pass` | 671.500 | 779.000 | 1.1601 | +16.01% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r16/vjp_fused` | 7265.500 | 10385.500 | 1.4294 | +42.94% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r16/vjp_two_pass` | 10263.500 | 11960.000 | 1.1653 | +16.53% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r256/vjp_fused` | 138371.000 | 179331.500 | 1.2960 | +29.60% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r256/vjp_two_pass` | 199176.500 | 219224.000 | 1.1007 | +10.07% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r4096/vjp_fused` | 3224771.500 | 4007991.500 | 1.2429 | +24.29% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r4096/vjp_two_pass` | 3668107.000 | 4108243.000 | 1.1200 | +12.00% | yes | yes | exempt |
| 1T | A | `row_families/A/contig/layer_norm/vjp_input` | 1845355.000 | 2130576.000 | 1.1546 | +15.46% | yes | yes | exempt |
| 1T | A | `row_families/A/longrow/layer_norm/vjp_input` | 1868509.000 | 1060392.500 | 0.5675 | -43.25% | no | yes | exempt |
| 1T | A | `row_families/A/strided/layer_norm/vjp_input` | 954746.000 | 1233692.500 | 1.2922 | +29.22% | yes | yes | exempt |
| 1T | C | `row_families/C/contig/log_softmax/masked_fwd` | 1287183.000 | 1290804.000 | 1.0028 | +0.28% | no | no | pass |
| 1T | C | `row_families/C/contig/log_softmax/vjp` | 1216589.000 | 1211507.000 | 0.9958 | -0.42% | no | no | pass |
| 1T | C | `row_families/C/contig/softmax/masked_fwd` | 1272251.000 | 1273743.500 | 1.0012 | +0.12% | no | no | pass |
| 1T | C | `row_families/C/contig/softmax/vjp` | 491236.000 | 491485.000 | 1.0005 | +0.05% | no | no | pass |
| 1T | C | `row_families/C/longrow/log_softmax/masked_fwd` | 1295834.500 | 1294238.000 | 0.9988 | -0.12% | no | no | pass |
| 1T | C | `row_families/C/longrow/log_softmax/vjp` | 1219921.000 | 1219389.000 | 0.9996 | -0.04% | no | no | pass |
| 1T | C | `row_families/C/longrow/softmax/masked_fwd` | 1278292.000 | 1281562.000 | 1.0026 | +0.26% | no | no | pass |
| 1T | C | `row_families/C/longrow/softmax/vjp` | 485218.000 | 487740.500 | 1.0052 | +0.52% | no | no | pass |
| 1T | C | `row_families/C/strided/log_softmax/masked_fwd` | 13059572.000 | 4621909.500 | 0.3539 | -64.61% | no | no | pass |
| 1T | C | `row_families/C/strided/log_softmax/vjp` | 11400091.000 | 2408724.500 | 0.2113 | -78.87% | no | no | pass |
| 1T | C | `row_families/C/strided/softmax/masked_fwd` | 12931541.500 | 4641052.000 | 0.3589 | -64.11% | no | no | pass |
| 1T | C | `row_families/C/strided/softmax/vjp` | 1641358.000 | 1557473.500 | 0.9489 | -5.11% | no | no | pass |
| 1T | C | `row_probe/f32_softmax_long_1048576` | 489993.466 | 520008.294 | 1.0613 | +6.13% | yes | no | FAIL |
| 1T | C | `row_probe/f64_softmax_long_1048576` | 1241822.369 | 1246240.350 | 1.0036 | +0.36% | no | no | pass |
| 1T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% | yes | no | FAIL |
| 1T | B | `softmax_extra/axis/f32/i2-a100001-o1-l0` | 6596000.000 | 6195000.000 | 0.9392 | -6.08% | no | no | pass |
| 1T | B | `softmax_extra/axis/f32/i2-a16384-o1-l0` | 1105500.000 | 1041000.000 | 0.9417 | -5.83% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l0` | 45000.000 | 48000.000 | 1.0667 | +6.67% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l1` | 43500.000 | 46500.000 | 1.0690 | +6.90% | yes | no | FAIL |
| 1T | C | `softmax_extra/row/f32/i1-a1048576-o1-l1` | 502000.000 | 531000.000 | 1.0578 | +5.78% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 8000.000 | 8000.000 | 1.0000 | +0.00% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 8000.000 | 8000.000 | 1.0000 | +0.00% | no | no | pass |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l0` | 498000.000 | 529500.000 | 1.0633 | +6.33% | yes | no | FAIL |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l1` | 502500.000 | 532000.000 | 1.0587 | +5.87% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3000.000 | 4000.000 | 1.3333 | +33.33% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i2-a100001-o1-l0` | 4419500.000 | 1319500.000 | 0.2986 | -70.14% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i2-a100001-o1-l1` | 4390000.000 | 1318500.000 | 0.3003 | -69.97% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i2-a16384-o1-l0` | 744000.000 | 217000.000 | 0.2917 | -70.83% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i2-a16384-o1-l1` | 736000.000 | 212000.000 | 0.2880 | -71.20% | no | no | pass |
| 1T | C | `softmax_extra/row/f32/i4-a262144-o1-l0` | 12583000.000 | 3869000.000 | 0.3075 | -69.25% | no | no | pass |
| 1T | C | `softmax_extra/row/f32/i4-a262144-o1-l1` | 11735500.000 | 3765000.000 | 0.3208 | -67.92% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i1-a1048576-o1-l1` | 1585000.000 | 1582500.000 | 0.9984 | -0.16% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i1-a262144-o4-l0` | 1633000.000 | 1632500.000 | 0.9997 | -0.03% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i1-a262144-o4-l1` | 1572000.000 | 1569000.000 | 0.9981 | -0.19% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i4-a262144-o1-l0` | 15217500.000 | 4907000.000 | 0.3225 | -67.75% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i4-a262144-o1-l1` | 14310500.000 | 5247500.000 | 0.3667 | -63.33% | no | no | pass |
| 8T | A | `row_families/A/contig/layer_norm/vjp_input` | 335058.500 | 374816.500 | 1.1187 | +11.87% | yes | yes | exempt |
| 8T | A | `row_families/A/longrow/layer_norm/vjp_input` | 1864537.500 | 208562.000 | 0.1119 | -88.81% | no | yes | exempt |
| 8T | A | `row_families/A/strided/layer_norm/vjp_input` | 557571.000 | 637519.000 | 1.1434 | +14.34% | yes | yes | exempt |
| 8T | C | `row_families/C/contig/log_softmax/masked_fwd` | 345583.000 | 189574.500 | 0.5486 | -45.14% | no | no | pass |
| 8T | C | `row_families/C/contig/log_softmax/vjp` | 320688.500 | 167412.000 | 0.5220 | -47.80% | no | no | pass |
| 8T | C | `row_families/C/contig/softmax/masked_fwd` | 345992.000 | 196289.000 | 0.5673 | -43.27% | no | no | pass |
| 8T | C | `row_families/C/contig/softmax/vjp` | 141583.000 | 97484.500 | 0.6885 | -31.15% | no | no | pass |
| 8T | C | `row_families/C/longrow/log_softmax/masked_fwd` | 1288894.000 | 189998.000 | 0.1474 | -85.26% | no | no | pass |
| 8T | C | `row_families/C/longrow/log_softmax/vjp` | 1222833.000 | 167457.000 | 0.1369 | -86.31% | no | no | pass |
| 8T | C | `row_families/C/longrow/softmax/masked_fwd` | 1271734.500 | 196281.000 | 0.1543 | -84.57% | no | no | pass |
| 8T | C | `row_families/C/longrow/softmax/vjp` | 480629.000 | 97567.500 | 0.2030 | -79.70% | no | no | pass |
| 8T | C | `row_families/C/strided/log_softmax/masked_fwd` | 13058207.000 | 602896.000 | 0.0462 | -95.38% | no | no | pass |
| 8T | C | `row_families/C/strided/log_softmax/vjp` | 11324068.000 | 352900.000 | 0.0312 | -96.88% | no | no | pass |
| 8T | C | `row_families/C/strided/softmax/masked_fwd` | 12937700.000 | 604987.500 | 0.0468 | -95.32% | no | no | pass |
| 8T | C | `row_families/C/strided/softmax/vjp` | 1742065.000 | 220234.000 | 0.1264 | -87.36% | no | no | pass |
| 8T | C | `row_probe/f32_softmax_long_1048576` | 493379.294 | 95896.691 | 0.1944 | -80.56% | no | no | pass |
| 8T | C | `row_probe/f64_softmax_long_1048576` | 1234654.082 | 189295.816 | 0.1533 | -84.67% | no | no | pass |
| 8T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% | yes | no | FAIL |
| 8T | B | `softmax_extra/axis/f32/i2-a100001-o1-l0` | 6600000.000 | 6193000.000 | 0.9383 | -6.17% | no | no | pass |
| 8T | B | `softmax_extra/axis/f32/i2-a16384-o1-l0` | 1107000.000 | 1041000.000 | 0.9404 | -5.96% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i1-a100001-o1-l0` | 44500.000 | 31000.000 | 0.6966 | -30.34% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i1-a100001-o1-l1` | 43500.000 | 30000.000 | 0.6897 | -31.03% | no | no | pass |
| 8T | C | `softmax_extra/row/f32/i1-a1048576-o1-l1` | 502000.000 | 101500.000 | 0.2022 | -79.78% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 8000.000 | 25500.000 | 3.1875 | +218.75% | yes | no | FAIL |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 8000.000 | 26500.000 | 3.3125 | +231.25% | yes | no | FAIL |
| 8T | C | `softmax_extra/row/f32/i1-a262144-o4-l0` | 142000.000 | 101000.000 | 0.7113 | -28.87% | no | no | pass |
| 8T | C | `softmax_extra/row/f32/i1-a262144-o4-l1` | 143500.000 | 101000.000 | 0.7038 | -29.62% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3000.000 | 4000.000 | 1.3333 | +33.33% | yes | no | FAIL |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3000.000 | 4000.000 | 1.3333 | +33.33% | yes | no | FAIL |
| 8T | B | `softmax_extra/row/f32/i2-a100001-o1-l0` | 4421000.000 | 1625000.000 | 0.3676 | -63.24% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i2-a100001-o1-l1` | 4389500.000 | 1669000.000 | 0.3802 | -61.98% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i2-a16384-o1-l0` | 743000.000 | 478500.000 | 0.6440 | -35.60% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i2-a16384-o1-l1` | 737000.000 | 502000.000 | 0.6811 | -31.89% | no | no | pass |
| 8T | C | `softmax_extra/row/f32/i4-a262144-o1-l0` | 12563500.000 | 532500.000 | 0.0424 | -95.76% | no | no | pass |
| 8T | C | `softmax_extra/row/f32/i4-a262144-o1-l1` | 11726000.000 | 532500.000 | 0.0454 | -95.46% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i1-a1048576-o1-l1` | 1557500.000 | 256000.000 | 0.1644 | -83.56% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i1-a262144-o4-l0` | 406500.000 | 246000.000 | 0.6052 | -39.48% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i1-a262144-o4-l1` | 415500.000 | 244000.000 | 0.5872 | -41.28% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i4-a262144-o1-l0` | 15177000.000 | 675000.000 | 0.0445 | -95.55% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i4-a262144-o1-l1` | 14336500.000 | 678000.000 | 0.0473 | -95.27% | no | no | pass |

## Files

- `harvest.py`: validates the ABBA row layout and writes `summary.tsv` and
  `summary.md`.
- `summary.tsv`, `summary.md`: per-cell medians, ratios, flags and the gate
  failures.
- `results/`: raw rows copied from evo2 (`dryrun.job10344`,
  `threads1.job10345`, `threads8.job10346`; TSV and JSONL).
- `logs/`: `binaries.sha256`, `build.10344.log`, `cells1.10345.log`,
  `cells8.10346.log` (home paths sanitised to `~/`).
- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `jobs.tsv`: the scripts
  and job record that ran the cells.
