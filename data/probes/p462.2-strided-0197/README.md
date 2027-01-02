# strided-rs 0.19.6 vs 0.19.7 f32 softmax_extra/row rows (p462.2, evo2)

Released strided-rs `0.19.6` vs `0.19.7` row cells on evo2. **Direction:**
BEFORE is tag `0.19.6` (`e444120b872dba2a186de3bb5553e3d48f83e8ce`),
AFTER is tag `0.19.7` (`86d8b55671434c1f324b79ba8053e3b4c8dec4bf`).
Ratio = AFTER / BEFORE (>1 means 0.19.7 slower than 0.19.6). The branch name
`rows/p462.2-strided-0197` keeps the p462.2 name even though the baseline is
0.19.6; the comparison direction matches p450.1.

## Revisions and binaries

- BEFORE (tag 0.19.6): `e444120b872dba2a186de3bb5553e3d48f83e8ce`
- AFTER (tag 0.19.7): `86d8b55671434c1f324b79ba8053e3b4c8dec4bf`
- Build: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`,
  `RUSTFLAGS="-C target-cpu=znver5"`, release build; `kache doctor --verify` ran in
  jobs 11251 (`logs/build.11251.log`) and 11273 (`logs/build.11273.log`).
  Binaries are not committed; SHA-256 in `logs/binaries.sha256`,
  `logs/binaries.11273.sha256` and `logs/revisions.tsv`. The rerun binaries
  differ from the first-round ones (the softmax_extra template gained
  `INNER_REPS` support; the two builds also ran in different work folders).

## Host, jobs and rows

- Host EVO-X2 (AMD Ryzen AI MAX+ 395), `nproc --all` = 16, Slurm partition `perf`,
  `--exclusive`, 16 CPUs allocated; nice 23000 and 30 min time limit for the
  first-round jobs and the rerun cell jobs, nice 24500 and 45 min time limit for
  the rerun build job; governor `performance`, boost off, `scaling_max_freq` =
  3000000 kHz; power and idle checks OK before/after every job (idle worst CPU
  busy 0.00 % in all first-round jobs; rerun 1T 0.00 %/0.00 %, rerun 8T
  0.00 %/1.34 %, 5.00 % ceiling).
- Job ids and states (`scontrol show job <id>`, 2027-01-02/03; all COMPLETED,
  exit 0:0). First round (full cell set):

| Job | Kind | State | Start | End | RunTime | TimeLimit | Dependency | Rows |
|---:|---|---|---|---|---|---|---|---:|
| 11251 | build + dryrun (4T) | COMPLETED 0:0 | 2027-01-02T23:09:26+09:00 | 2027-01-02T23:14:50 | 00:05:24 | 00:30:00 | none | 276 |
| 11252 | cells 1T | COMPLETED 0:0 | 2027-01-02T23:14:51+09:00 | 2027-01-02T23:18:12 | 00:03:21 | 00:30:00 | afterok:11251 | 1248 |
| 11253 | cells 8T | COMPLETED 0:0 | 2027-01-02T23:18:13+09:00 | 2027-01-02T23:19:13 | 00:01:00 | 00:30:00 | afterok:11251,afterany:11252 | 480 |

- Re-measurement round (only the 10 short a8192/a16384 cells; jobs 11273-11275):

| Job | Kind | State | Start | End | RunTime | TimeLimit | Dependency | Rows |
|---:|---|---|---|---|---|---|---|---:|
| 11273 | build + dryrun (4T) | COMPLETED 0:0 | 2027-01-03T00:28:12+09:00 | 2027-01-03T00:33:32 | 00:05:20 | 00:45:00 | none | 276 |
| 11274 | cells 1T | COMPLETED 0:0 | 2027-01-03T00:33:32+09:00 | 2027-01-03T00:33:41 | 00:00:09 | 00:30:00 | afterok:11273 | 60 |
| 11275 | cells 8T | COMPLETED 0:0 | 2027-01-03T00:33:41+09:00 | 2027-01-03T00:33:50 | 00:00:09 | 00:30:00 | afterok:11273,afterany:11274 | 60 |

- Raw rows: first round `results/dryrun.job11251.{tsv,jsonl}` (276 rows, 69 cells,
  1 round at 4T), `results/threads1.job11252.{tsv,jsonl}` (1248 rows,
  104 cells x 3 rounds x 4 positions), `results/threads8.job11253.{tsv,jsonl}`
  (480 rows, 40 cells x 3 rounds x 4 positions; `norm_silu` is 1T-only and
  absent at 8T); re-measurement `results/dryrun.job11273.{tsv,jsonl}` (276 rows,
  69 cells, 1 round at 4T), `results/threads1.job11274.{tsv,jsonl}` (60 rows,
  5 cells x 3 rounds x 4 positions), `results/threads8.job11275.{tsv,jsonl}`
  (60 rows, 5 cells x 3 rounds x 4 positions). Total 2004 + 396 rows. No error
  rows in any TSV/JSONL.
- Logs end `BUILD_OK` / `DRIVER_OK` / `THREADS_OK`; idle checks passed
  (3 s window, 5.00 % ceiling): first round build pre 0.00 % / post 0.00 %,
  1T pre 0.00 % / post 0.00 %, 8T pre 0.00 % / post 0.00 %; rerun 1T pre 0.00 % /
  post 0.00 %, 8T pre 0.00 % / post 1.34 %.
- Pins: 1T CPU 0, watch 0, observer 15; 8T CPUs 0-7, watch 0-7, observer 15;
  dryrun 4T CPUs 0-3, watch 0-3, observer 15 (same in both rounds).
- Job accounting note: `jobcomp.log` was not present in the work folder logs;
  job states/exit codes were read with `scontrol show job 11251|11252|11253`
  and `11273|11274|11275`.

### Recorded CPU MHz (caveat)

The driver samples `scaling_cur_freq` around each invocation. In the first
round `freq_check` recorded `min_mhz=2000.000 floor=2850.0 (recorded, not a
refusal)` for both cell jobs; 107 of 480 rows at 8T record
`mhz_median = 2000.000` (the observed frequency floor), as do 258 of 276 dryrun
rows. In the re-measurement round `freq_check` recorded `min_mhz=2967.985` (1T)
and `min_mhz=2912.370` (8T); no rerun cell row has `mhz_median=2000`, while the
4T dryrun (job 11273) still has 258 such rows.

| Job | Rows | MHz median (all) | MHz median (non-2000 rows) | MHz p5-p95 (non-2000) | MHz min (non-2000) | rows with `mhz_median=2000` | rows with `mhz_min=2000` |
|---:|---:|---:|---:|---|---:|---:|---:|
| 11251 | 276 | 2000.000 | 2965.967 | 2485.112-2974.818 | 2485.112 | 258 | 268 |
| 11252 | 1248 | 2979.761 | 2979.761 | 2976.697-2985.623 | 2973.653 | 0 | 3 |
| 11253 | 480 | 2965.936 | 2969.812 | 2954.281-2995.422 | 2938.047 | 107 | 241 |
| 11273 | 276 | 2000.000 | 2967.596 | 2962.730-2974.454 | 2962.730 | 258 | 267 |
| 11274 | 60 | 2985.827 | 2985.827 | 2983.095-2988.115 | 2981.544 | 0 | 0 |
| 11275 | 60 | 2966.151 | 2966.151 | 2957.497-2970.371 | 2948.761 | 0 | 0 |

## Protocol and harvest

- ABBA as recorded in the rows: `driver.py` uses positions `A,B,B,A` with
  `A = before`, `B = after`, 3 rounds per cell, so each cell has 12 rows
  (6 before, 6 after). `harvest.py` validates the `A,B,B,A` sequence per
  (cell, round) in file order and takes the median of the 6 rows per arm.
- Ratio = AFTER / BEFORE (>1 slower); delta = (ratio - 1) x 100.
- Dryrun (jobs 11251 and 11273, 4T, 1 round) is excluded from the summary and
  gate.
- First-round harvest command run in `~/work/p462.2-strided-0197-vs-0196` on
  evo2: `python3 harvest.py --tsv results/threads1.job11252.tsv --tsv results/threads8.job11253.tsv --out summary.tsv --summary-md summary.md`
  (144 cells). The committed `harvest.py` fixes the inherited p399.1
  docstring/title to p462.2 and writes `-` instead of an empty trailing field
  for cells without an output hash (whitespace-clean TSV); the harvested
  numbers are identical to the evo2 run.
- Merged summary: `harvest.py` was run on the first-round rows for the 134
  cells not re-measured plus the re-measured rows from jobs 11274/11275 for the
  10 short cells (144 cells total), producing the committed `summary.tsv` and
  `summary.md`. Running `harvest.py` on the two rerun TSVs alone reproduces the
  10-cell rerun table below.
- Scope classification is the inherited p399.1 classification: (A) LayerNorm
  input VJP cells; (B) f32 softmax_row/axis sums; (C) long rows and row_probe.
- Output hashes (`row_probe` only): f64 `1048576x1` matches before/after
  (`ee3772985199235c`); f32 `1048576x1` differs
  (`b251b86204301ceb` -> `127bd16cd40e2d2f`). Bitwise equality is therefore
  not claimed for the f32 long softmax row cell. All other cells carry no
  output hash (`n/a`).

## Re-measured short cells (jobs 11274/11275)

The 10 cells
`softmax_extra/{axis,row}/f32/i1-a8192-o1-l0`,
`softmax_extra/row/f32/i1-a8192-o1-l1`,
`softmax_extra/row/f32/i1-a16384-o1-l0`,
`softmax_extra/row/f32/i1-a16384-o1-l1` at 1T and 8T had first-round medians
quantised to 1 us (3000-4000 ns). Commit `73bf3a2` changed `driver.py` to loop
each `softmax_extra` sample (`INNER_REPS`) until one sample is >= 1 ms and
restricted the rerun to `--only-short`. Jobs 11274 (1T) and 11275 (8T)
re-measured exactly those 5 cells per thread (10 cells total, 60 rows per job,
3 ABBA rounds). The sample length `median_ns * reps_used` is 1.00-2.01 ms in
both jobs; `reps_used` ranges 124-548 at 1T and 121-500 at 8T (every row has a
sample >= 1 ms).

`summary.tsv` and `summary.md` use these re-measured rows for the 10 cells and
keep the first-round rows for the other 134 cells, including the 1T long f32
cells (`i1-a100001`, `i1-a262144-o4`, `i1-a1048576`) as measured.

| Threads | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | reps_used |
|---:|---|---:|---:|---:|---:|---|
| 1T | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3354.000 | 3914.000 | 1.1670 | +16.70% | 257-301 |
| 1T | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3356.500 | 3568.500 | 1.0632 | +6.32% | 283-305 |
| 1T | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3476.000 | 3664.500 | 1.0542 | +5.42% | 274-548 |
| 1T | `softmax_extra/row/f32/i1-a16384-o1-l0` | 7779.000 | 8236.000 | 1.0587 | +5.87% | 126-135 |
| 1T | `softmax_extra/row/f32/i1-a16384-o1-l1` | 7971.500 | 8380.500 | 1.0513 | +5.13% | 124-132 |
| 8T | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3425.000 | 3997.000 | 1.1670 | +16.70% | 252-500 |
| 8T | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3428.000 | 3639.500 | 1.0617 | +6.17% | 277-297 |
| 8T | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3551.500 | 3748.500 | 1.0555 | +5.55% | 268-287 |
| 8T | `softmax_extra/row/f32/i1-a16384-o1-l0` | 7912.000 | 8387.000 | 1.0600 | +6.00% | 123-133 |
| 8T | `softmax_extra/row/f32/i1-a16384-o1-l1` | 8093.500 | 8519.000 | 1.0526 | +5.26% | 121-130 |

## Gate result

Gate: no cell slower than 3 % except the LayerNorm input VJP cells of (A).
**The gate FAILS**: 16 non-exempt cells have ratio > 1.03 (11 at 1T, 5 at 8T).
All are scope (B)/(C) softmax f32 cells, none is a LayerNorm input VJP cell.
Ten of these are the re-measured short cells (still > 1.03 after >= 1 ms
samples); the other six are unchanged first-round rows. In addition, 31
LayerNorm input VJP cells exceed 1.03 (all at 1T; largest
`norm_silu/f32/w512-r1/vjp_fused` 1T = 1.2384); they are exempt.

Counts by threads: 1T 104 cells (67 A, 13 B, 24 C), 42 cells > 1.03
(31 exempt, 11 gate failures); 8T 40 cells (3 A, 13 B, 24 C), 5 cells > 1.03
(0 exempt, 5 gate failures). Total 47 cells > 1.03.

### All ratios > 1.03

Non-exempt gate failures:

| Threads | Scope | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |
|---:|---|---|---:|---:|---:|---:|
| 1T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3354.000 | 3914.000 | 1.1670 | +16.70% |
| 8T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3425.000 | 3997.000 | 1.1670 | +16.70% |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l1` | 42000.000 | 45000.000 | 1.0714 | +7.14% |
| 1T | C | `row_probe/f32_softmax_long_1048576` | 489798.328 | 520754.724 | 1.0632 | +6.32% |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3356.500 | 3568.500 | 1.0632 | +6.32% |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3428.000 | 3639.500 | 1.0617 | +6.17% |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l0` | 500000.000 | 530000.000 | 1.0600 | +6.00% |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 7912.000 | 8387.000 | 1.0600 | +6.00% |
| 1T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 7779.000 | 8236.000 | 1.0587 | +5.87% |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l0` | 43000.000 | 45500.000 | 1.0581 | +5.81% |
| 1T | C | `softmax_extra/row/f32/i1-a1048576-o1-l1` | 502500.000 | 531000.000 | 1.0567 | +5.67% |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l1` | 504500.000 | 532500.000 | 1.0555 | +5.55% |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3551.500 | 3748.500 | 1.0555 | +5.55% |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3476.000 | 3664.500 | 1.0542 | +5.42% |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 8093.500 | 8519.000 | 1.0526 | +5.26% |
| 1T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 7971.500 | 8380.500 | 1.0513 | +5.13% |

Exempt LayerNorm input VJP cells over 1.03:

| Threads | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta |
|---:|---|---:|---:|---:|---:|
| 1T | `norm_silu/f32/w512-r1/vjp_fused` | 377.500 | 467.500 | 1.2384 | +23.84% |
| 1T | `norm_silu/f32/w1024-r16/vjp_fused` | 11637.000 | 14068.500 | 1.2089 | +20.89% |
| 1T | `norm_silu/f32/w1024-r1/vjp_fused` | 721.500 | 868.500 | 1.2037 | +20.37% |
| 1T | `norm_silu/f32/w4096-r1/vjp_fused` | 2927.000 | 3492.500 | 1.1932 | +19.32% |
| 1T | `norm_silu/f32/w512-r16/vjp_fused` | 5951.000 | 7084.500 | 1.1905 | +19.05% |
| 1T | `norm_silu/f64/w512-r16/vjp_fused` | 7214.000 | 8577.500 | 1.1890 | +18.90% |
| 1T | `norm_silu/f32/w2048-r16/vjp_fused` | 22985.000 | 27248.500 | 1.1855 | +18.55% |
| 1T | `norm_silu/f64/w512-r1/vjp_fused` | 456.000 | 538.000 | 1.1798 | +17.98% |
| 1T | `norm_silu/f32/w2048-r1/vjp_fused` | 1477.000 | 1740.000 | 1.1781 | +17.81% |
| 1T | `norm_silu/f32/w1024-r256/vjp_fused` | 201118.500 | 236065.000 | 1.1738 | +17.38% |
| 1T | `norm_silu/f64/w1024-r16/vjp_fused` | 13811.000 | 16146.500 | 1.1691 | +16.91% |
| 1T | `norm_silu/f32/w512-r256/vjp_fused` | 98540.500 | 114971.000 | 1.1667 | +16.67% |
| 1T | `norm_silu/f32/w4096-r256/vjp_fused` | 811423.000 | 943580.500 | 1.1629 | +16.29% |
| 1T | `norm_silu/f32/w4096-r16/vjp_fused` | 49532.000 | 57535.000 | 1.1616 | +16.16% |
| 1T | `norm_silu/f32/w2048-r256/vjp_fused` | 390942.000 | 453105.000 | 1.1590 | +15.90% |
| 1T | `norm_silu/f64/w1024-r1/vjp_fused` | 908.000 | 1052.000 | 1.1586 | +15.86% |
| 1T | `norm_silu/f64/w4096-r1/vjp_fused` | 3709.500 | 4281.500 | 1.1542 | +15.42% |
| 1T | `norm_silu/f64/w4096-r16/vjp_fused` | 66450.500 | 76652.000 | 1.1535 | +15.35% |
| 1T | `norm_silu/f32/w512-r4096/vjp_fused` | 1736521.000 | 1992233.000 | 1.1473 | +14.73% |
| 1T | `norm_silu/f64/w512-r256/vjp_fused` | 128564.000 | 147366.500 | 1.1463 | +14.63% |
| 1T | `norm_silu/f64/w2048-r1/vjp_fused` | 1846.500 | 2115.000 | 1.1454 | +14.54% |
| 1T | `row_families/A/strided/layer_norm/vjp_input` | 933003.500 | 1060249.500 | 1.1364 | +13.64% |
| 1T | `norm_silu/f64/w2048-r16/vjp_fused` | 31214.500 | 35427.000 | 1.1350 | +13.50% |
| 1T | `norm_silu/f64/w1024-r256/vjp_fused` | 243096.000 | 275865.500 | 1.1348 | +13.48% |
| 1T | `norm_silu/f64/w2048-r256/vjp_fused` | 526110.000 | 590324.000 | 1.1221 | +12.21% |
| 1T | `norm_silu/f64/w4096-r256/vjp_fused` | 1242406.500 | 1386447.000 | 1.1159 | +11.59% |
| 1T | `norm_silu/f32/w1024-r4096/vjp_fused` | 4229844.000 | 4496635.500 | 1.0631 | +6.31% |
| 1T | `norm_silu/f32/w4096-r4096/vjp_fused` | 18150530.000 | 19257836.000 | 1.0610 | +6.10% |
| 1T | `norm_silu/f64/w4096-r4096/vjp_fused` | 26027451.500 | 27575131.000 | 1.0595 | +5.95% |
| 1T | `norm_silu/f32/w1024-r4096/vjp_two_pass` | 5446911.000 | 5669089.000 | 1.0408 | +4.08% |
| 1T | `norm_silu/f64/w512-r4096/vjp_fused` | 3252984.000 | 3355465.500 | 1.0315 | +3.15% |

## Coverage limits

- `norm_silu` is a serial harness run at 1T only; the 8T job covers 40 cells
  without the 64 norm_silu cells.
- `row_families` is f64 only; no f32 `row_families` cells exist in this run.
- The dryrun is 1 round at 4T and is excluded from the summary and gate.
- The first-round f32 `softmax_extra` a8192/a16384 rows were quantised to
  1000 ns; the 10 affected cells were re-measured with >= 1 ms samples in jobs
  11274/11275 (see above) and those rows replace the first-round ones.
- No masked f32 softmax_row harness is present; masked rows are not measured.

## Full table

Ordered as in `summary.tsv`: cells over 1.03 first (worst ratio first), then
1-3 %, then under 1 %. `Gate` is `FAIL` for non-exempt cells > 1.03,
`exempt` for LayerNorm input VJP cells > 1.03, else `pass`.

| Threads | Scope | Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | >1.03 | LayerNorm VJP | Gate |
|---:|---|---|---:|---:|---:|---:|---|---|---|
| 1T | A | `norm_silu/f32/w1024-r1/vjp_fused` | 721.500 | 868.500 | 1.2037 | +20.37% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r1/vjp_two_pass` | 1135.500 | 1093.500 | 0.9630 | -3.70% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r16/vjp_fused` | 11637.000 | 14068.500 | 1.2089 | +20.89% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r16/vjp_two_pass` | 17519.500 | 16781.500 | 0.9579 | -4.21% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r256/vjp_fused` | 201118.500 | 236065.000 | 1.1738 | +17.38% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r256/vjp_two_pass` | 306667.000 | 292846.000 | 0.9549 | -4.51% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r4096/vjp_fused` | 4229844.000 | 4496635.500 | 1.0631 | +6.31% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w1024-r4096/vjp_two_pass` | 5446911.000 | 5669089.000 | 1.0408 | +4.08% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r1/vjp_fused` | 1477.000 | 1740.000 | 1.1781 | +17.81% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r1/vjp_two_pass` | 2157.000 | 2080.500 | 0.9645 | -3.55% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r16/vjp_fused` | 22985.000 | 27248.500 | 1.1855 | +18.55% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r16/vjp_two_pass` | 34508.500 | 32877.500 | 0.9527 | -4.73% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r256/vjp_fused` | 390942.000 | 453105.000 | 1.1590 | +15.90% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r256/vjp_two_pass` | 585293.000 | 552195.500 | 0.9435 | -5.65% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r4096/vjp_fused` | 9561733.000 | 9417613.000 | 0.9849 | -1.51% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w2048-r4096/vjp_two_pass` | 12932597.500 | 11384267.000 | 0.8803 | -11.97% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r1/vjp_fused` | 2927.000 | 3492.500 | 1.1932 | +19.32% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r1/vjp_two_pass` | 4354.500 | 4173.500 | 0.9584 | -4.16% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r16/vjp_fused` | 49532.000 | 57535.000 | 1.1616 | +16.16% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r16/vjp_two_pass` | 73675.000 | 69567.000 | 0.9442 | -5.58% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r256/vjp_fused` | 811423.000 | 943580.500 | 1.1629 | +16.29% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r256/vjp_two_pass` | 1197930.000 | 1148534.500 | 0.9588 | -4.12% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r4096/vjp_fused` | 18150530.000 | 19257836.000 | 1.0610 | +6.10% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w4096-r4096/vjp_two_pass` | 27112313.500 | 23356842.500 | 0.8615 | -13.85% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r1/vjp_fused` | 377.500 | 467.500 | 1.2384 | +23.84% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r1/vjp_two_pass` | 620.500 | 606.500 | 0.9774 | -2.26% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r16/vjp_fused` | 5951.000 | 7084.500 | 1.1905 | +19.05% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r16/vjp_two_pass` | 9182.500 | 8855.500 | 0.9644 | -3.56% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r256/vjp_fused` | 98540.500 | 114971.000 | 1.1667 | +16.67% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r256/vjp_two_pass` | 155110.500 | 147077.500 | 0.9482 | -5.18% | no | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r4096/vjp_fused` | 1736521.000 | 1992233.000 | 1.1473 | +14.73% | yes | yes | exempt |
| 1T | A | `norm_silu/f32/w512-r4096/vjp_two_pass` | 2517772.000 | 2469088.000 | 0.9807 | -1.93% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r1/vjp_fused` | 908.000 | 1052.000 | 1.1586 | +15.86% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r1/vjp_two_pass` | 1259.500 | 1230.000 | 0.9766 | -2.34% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r16/vjp_fused` | 13811.000 | 16146.500 | 1.1691 | +16.91% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r16/vjp_two_pass` | 20247.500 | 19257.000 | 0.9511 | -4.89% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r256/vjp_fused` | 243096.000 | 275865.500 | 1.1348 | +13.48% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r256/vjp_two_pass` | 351608.500 | 333359.500 | 0.9481 | -5.19% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r4096/vjp_fused` | 7236230.000 | 6677818.000 | 0.9228 | -7.72% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w1024-r4096/vjp_two_pass` | 8993450.500 | 8317156.500 | 0.9248 | -7.52% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r1/vjp_fused` | 1846.500 | 2115.000 | 1.1454 | +14.54% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r1/vjp_two_pass` | 2605.000 | 2507.000 | 0.9624 | -3.76% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r16/vjp_fused` | 31214.500 | 35427.000 | 1.1350 | +13.50% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r16/vjp_two_pass` | 44954.500 | 42786.500 | 0.9518 | -4.82% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r256/vjp_fused` | 526110.000 | 590324.000 | 1.1221 | +12.21% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r256/vjp_two_pass` | 747888.500 | 723502.500 | 0.9674 | -3.26% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r4096/vjp_fused` | 13730097.000 | 13806329.000 | 1.0056 | +0.56% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w2048-r4096/vjp_two_pass` | 20107600.500 | 16536515.000 | 0.8224 | -17.76% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r1/vjp_fused` | 3709.500 | 4281.500 | 1.1542 | +15.42% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r1/vjp_two_pass` | 5308.500 | 5112.000 | 0.9630 | -3.70% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r16/vjp_fused` | 66450.500 | 76652.000 | 1.1535 | +15.35% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r16/vjp_two_pass` | 96302.000 | 94381.500 | 0.9801 | -1.99% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r256/vjp_fused` | 1242406.500 | 1386447.000 | 1.1159 | +11.59% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r256/vjp_two_pass` | 2105924.500 | 1664310.500 | 0.7903 | -20.97% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r4096/vjp_fused` | 26027451.500 | 27575131.000 | 1.0595 | +5.95% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w4096-r4096/vjp_two_pass` | 43096326.000 | 33290249.000 | 0.7725 | -22.75% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r1/vjp_fused` | 456.000 | 538.000 | 1.1798 | +17.98% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r1/vjp_two_pass` | 671.500 | 659.500 | 0.9821 | -1.79% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r16/vjp_fused` | 7214.000 | 8577.500 | 1.1890 | +18.90% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r16/vjp_two_pass` | 10188.000 | 9857.000 | 0.9675 | -3.25% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r256/vjp_fused` | 128564.000 | 147366.500 | 1.1463 | +14.63% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r256/vjp_two_pass` | 188719.500 | 181600.500 | 0.9623 | -3.77% | no | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r4096/vjp_fused` | 3252984.000 | 3355465.500 | 1.0315 | +3.15% | yes | yes | exempt |
| 1T | A | `norm_silu/f64/w512-r4096/vjp_two_pass` | 3750208.000 | 3437128.000 | 0.9165 | -8.35% | no | yes | exempt |
| 1T | A | `row_families/A/contig/layer_norm/vjp_input` | 1841258.000 | 1662376.000 | 0.9028 | -9.72% | no | yes | exempt |
| 1T | A | `row_families/A/longrow/layer_norm/vjp_input` | 1857292.500 | 1079017.000 | 0.5810 | -41.90% | no | yes | exempt |
| 1T | A | `row_families/A/strided/layer_norm/vjp_input` | 933003.500 | 1060249.500 | 1.1364 | +13.64% | yes | yes | exempt |
| 1T | C | `row_families/C/contig/log_softmax/masked_fwd` | 1290682.500 | 1293952.000 | 1.0025 | +0.25% | no | no | pass |
| 1T | C | `row_families/C/contig/log_softmax/vjp` | 1212709.500 | 1043572.000 | 0.8605 | -13.95% | no | no | pass |
| 1T | C | `row_families/C/contig/softmax/masked_fwd` | 1271498.000 | 1276902.500 | 1.0043 | +0.43% | no | no | pass |
| 1T | C | `row_families/C/contig/softmax/vjp` | 489533.500 | 491958.000 | 1.0050 | +0.50% | no | no | pass |
| 1T | C | `row_families/C/longrow/log_softmax/masked_fwd` | 1291852.000 | 1290349.000 | 0.9988 | -0.12% | no | no | pass |
| 1T | C | `row_families/C/longrow/log_softmax/vjp` | 1215724.500 | 1043552.000 | 0.8584 | -14.16% | no | no | pass |
| 1T | C | `row_families/C/longrow/softmax/masked_fwd` | 1276035.500 | 1276155.000 | 1.0001 | +0.01% | no | no | pass |
| 1T | C | `row_families/C/longrow/softmax/vjp` | 483601.000 | 484387.500 | 1.0016 | +0.16% | no | no | pass |
| 1T | C | `row_families/C/strided/log_softmax/masked_fwd` | 13084621.000 | 4699628.500 | 0.3592 | -64.08% | no | no | pass |
| 1T | C | `row_families/C/strided/log_softmax/vjp` | 11418053.000 | 2327587.000 | 0.2039 | -79.61% | no | no | pass |
| 1T | C | `row_families/C/strided/softmax/masked_fwd` | 12940711.000 | 4559103.000 | 0.3523 | -64.77% | no | no | pass |
| 1T | C | `row_families/C/strided/softmax/vjp` | 1640331.500 | 1564128.500 | 0.9535 | -4.65% | no | no | pass |
| 1T | C | `row_probe/f32_softmax_long_1048576` | 489798.328 | 520754.724 | 1.0632 | +6.32% | yes | no | FAIL |
| 1T | C | `row_probe/f64_softmax_long_1048576` | 1241627.475 | 1242383.786 | 1.0006 | +0.06% | no | no | pass |
| 1T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3354.000 | 3914.000 | 1.1670 | +16.70% | yes | no | FAIL |
| 1T | B | `softmax_extra/axis/f32/i2-a100001-o1-l0` | 6609500.000 | 6208500.000 | 0.9393 | -6.07% | no | no | pass |
| 1T | B | `softmax_extra/axis/f32/i2-a16384-o1-l0` | 1108000.000 | 1043000.000 | 0.9413 | -5.87% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l0` | 43000.000 | 45500.000 | 1.0581 | +5.81% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a100001-o1-l1` | 42000.000 | 45000.000 | 1.0714 | +7.14% | yes | no | FAIL |
| 1T | C | `softmax_extra/row/f32/i1-a1048576-o1-l1` | 502500.000 | 531000.000 | 1.0567 | +5.67% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 7779.000 | 8236.000 | 1.0587 | +5.87% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 7971.500 | 8380.500 | 1.0513 | +5.13% | yes | no | FAIL |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l0` | 500000.000 | 530000.000 | 1.0600 | +6.00% | yes | no | FAIL |
| 1T | C | `softmax_extra/row/f32/i1-a262144-o4-l1` | 504500.000 | 532500.000 | 1.0555 | +5.55% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3356.500 | 3568.500 | 1.0632 | +6.32% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3476.000 | 3664.500 | 1.0542 | +5.42% | yes | no | FAIL |
| 1T | B | `softmax_extra/row/f32/i2-a100001-o1-l0` | 4427500.000 | 1321500.000 | 0.2985 | -70.15% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i2-a100001-o1-l1` | 4396500.000 | 1301000.000 | 0.2959 | -70.41% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i2-a16384-o1-l0` | 744500.000 | 218000.000 | 0.2928 | -70.72% | no | no | pass |
| 1T | B | `softmax_extra/row/f32/i2-a16384-o1-l1` | 737500.000 | 212000.000 | 0.2875 | -71.25% | no | no | pass |
| 1T | C | `softmax_extra/row/f32/i4-a262144-o1-l0` | 12585500.000 | 3877500.000 | 0.3081 | -69.19% | no | no | pass |
| 1T | C | `softmax_extra/row/f32/i4-a262144-o1-l1` | 11753500.000 | 3774500.000 | 0.3211 | -67.89% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i1-a1048576-o1-l1` | 1569500.000 | 1566500.000 | 0.9981 | -0.19% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i1-a262144-o4-l0` | 1633500.000 | 1628000.000 | 0.9966 | -0.34% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i1-a262144-o4-l1` | 1565500.000 | 1552000.000 | 0.9914 | -0.86% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i4-a262144-o1-l0` | 15193000.000 | 4902500.000 | 0.3227 | -67.73% | no | no | pass |
| 1T | C | `softmax_extra/row/f64/i4-a262144-o1-l1` | 14315000.000 | 5269000.000 | 0.3681 | -63.19% | no | no | pass |
| 8T | A | `row_families/A/contig/layer_norm/vjp_input` | 335726.000 | 291966.000 | 0.8697 | -13.03% | no | yes | exempt |
| 8T | A | `row_families/A/longrow/layer_norm/vjp_input` | 1863039.000 | 205261.500 | 0.1102 | -88.98% | no | yes | exempt |
| 8T | A | `row_families/A/strided/layer_norm/vjp_input` | 564354.000 | 513967.500 | 0.9107 | -8.93% | no | yes | exempt |
| 8T | C | `row_families/C/contig/log_softmax/masked_fwd` | 344613.000 | 189687.500 | 0.5504 | -44.96% | no | no | pass |
| 8T | C | `row_families/C/contig/log_softmax/vjp` | 320677.000 | 147719.000 | 0.4606 | -53.94% | no | no | pass |
| 8T | C | `row_families/C/contig/softmax/masked_fwd` | 344477.000 | 190817.500 | 0.5539 | -44.61% | no | no | pass |
| 8T | C | `row_families/C/contig/softmax/vjp` | 142180.000 | 97132.500 | 0.6832 | -31.68% | no | no | pass |
| 8T | C | `row_families/C/longrow/log_softmax/masked_fwd` | 1286865.000 | 189165.500 | 0.1470 | -85.30% | no | no | pass |
| 8T | C | `row_families/C/longrow/log_softmax/vjp` | 1222087.000 | 147978.000 | 0.1211 | -87.89% | no | no | pass |
| 8T | C | `row_families/C/longrow/softmax/masked_fwd` | 1270076.000 | 190716.000 | 0.1502 | -84.98% | no | no | pass |
| 8T | C | `row_families/C/longrow/softmax/vjp` | 480696.000 | 96397.500 | 0.2005 | -79.95% | no | no | pass |
| 8T | C | `row_families/C/strided/log_softmax/masked_fwd` | 13057642.500 | 600335.000 | 0.0460 | -95.40% | no | no | pass |
| 8T | C | `row_families/C/strided/log_softmax/vjp` | 11327291.000 | 366423.000 | 0.0323 | -96.77% | no | no | pass |
| 8T | C | `row_families/C/strided/softmax/masked_fwd` | 12928311.500 | 590520.000 | 0.0457 | -95.43% | no | no | pass |
| 8T | C | `row_families/C/strided/softmax/vjp` | 1742641.000 | 225358.000 | 0.1293 | -87.07% | no | no | pass |
| 8T | C | `row_probe/f32_softmax_long_1048576` | 493264.555 | 95768.550 | 0.1942 | -80.58% | no | no | pass |
| 8T | C | `row_probe/f64_softmax_long_1048576` | 1231025.695 | 188718.182 | 0.1533 | -84.67% | no | no | pass |
| 8T | B | `softmax_extra/axis/f32/i1-a8192-o1-l0` | 3425.000 | 3997.000 | 1.1670 | +16.70% | yes | no | FAIL |
| 8T | B | `softmax_extra/axis/f32/i2-a100001-o1-l0` | 6598000.000 | 6199500.000 | 0.9396 | -6.04% | no | no | pass |
| 8T | B | `softmax_extra/axis/f32/i2-a16384-o1-l0` | 1108500.000 | 1044000.000 | 0.9418 | -5.82% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i1-a100001-o1-l0` | 43000.000 | 29500.000 | 0.6860 | -31.40% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i1-a100001-o1-l1` | 43000.000 | 30000.000 | 0.6977 | -30.23% | no | no | pass |
| 8T | C | `softmax_extra/row/f32/i1-a1048576-o1-l1` | 501500.000 | 103000.000 | 0.2054 | -79.46% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l0` | 7912.000 | 8387.000 | 1.0600 | +6.00% | yes | no | FAIL |
| 8T | B | `softmax_extra/row/f32/i1-a16384-o1-l1` | 8093.500 | 8519.000 | 1.0526 | +5.26% | yes | no | FAIL |
| 8T | C | `softmax_extra/row/f32/i1-a262144-o4-l0` | 142000.000 | 100000.000 | 0.7042 | -29.58% | no | no | pass |
| 8T | C | `softmax_extra/row/f32/i1-a262144-o4-l1` | 144000.000 | 101000.000 | 0.7014 | -29.86% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l0` | 3428.000 | 3639.500 | 1.0617 | +6.17% | yes | no | FAIL |
| 8T | B | `softmax_extra/row/f32/i1-a8192-o1-l1` | 3551.500 | 3748.500 | 1.0555 | +5.55% | yes | no | FAIL |
| 8T | B | `softmax_extra/row/f32/i2-a100001-o1-l0` | 4432500.000 | 1342500.000 | 0.3029 | -69.71% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i2-a100001-o1-l1` | 4394000.000 | 1333500.000 | 0.3035 | -69.65% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i2-a16384-o1-l0` | 742000.000 | 218000.000 | 0.2938 | -70.62% | no | no | pass |
| 8T | B | `softmax_extra/row/f32/i2-a16384-o1-l1` | 737000.000 | 212000.000 | 0.2877 | -71.23% | no | no | pass |
| 8T | C | `softmax_extra/row/f32/i4-a262144-o1-l0` | 12569500.000 | 531000.000 | 0.0422 | -95.78% | no | no | pass |
| 8T | C | `softmax_extra/row/f32/i4-a262144-o1-l1` | 11726000.000 | 537000.000 | 0.0458 | -95.42% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i1-a1048576-o1-l1` | 1560500.000 | 256500.000 | 0.1644 | -83.56% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i1-a262144-o4-l0` | 404500.000 | 244500.000 | 0.6044 | -39.56% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i1-a262144-o4-l1` | 426000.000 | 248500.000 | 0.5833 | -41.67% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i4-a262144-o1-l0` | 15201500.000 | 675500.000 | 0.0444 | -95.56% | no | no | pass |
| 8T | C | `softmax_extra/row/f64/i4-a262144-o1-l1` | 14314500.000 | 686500.000 | 0.0480 | -95.20% | no | no | pass |

## Files

- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `jobs.tsv`, `harvest.py`:
  the probe scripts and job record that ran the cells on evo2.
- `summary.tsv`, `summary.md`: per-cell medians, ratios, flags and the gate
  failures.
- `results/`: raw rows copied from evo2 (`dryrun.job11251`,
  `threads1.job11252`, `threads8.job11253`, `dryrun.job11273`,
  `threads1.job11274`, `threads8.job11275`; TSV and JSONL).
- `logs/`: `binaries.sha256`, `binaries.11273.sha256`, `revisions.tsv`,
  `env.txt`, `build.11251.log`, `cells1.11252.log`, `cells8.11253.log`,
  `build.11273.log`, `cells1.11274.log`, `cells8.11275.log` (home paths
  sanitised to `~/`).
