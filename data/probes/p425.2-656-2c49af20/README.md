# strided-rs#656 evo2 short-row and long-row rows against main at 2c49af20 (p425.2)

Measurement for `tensor4all/strided-rs#656` (`row_ln_vjp_input` short
`shortrow_1024`, `longrow_16384` and `longrow_1048576` cells, f32 and f64, at
1, 4 and 8 threads), BEFORE main `7750d202` vs AFTER `2c49af20` (the
`strided-rs#656` head, fix round 3).

**These rows are against main (`7750d202`), not against `26264dd5`.**

## Gate result: NOT PASSED

**The gate is not passed.** Owner threshold: no cell more than 3 % slower than
BEFORE (`7750d202`). Cells more than 3 % slower than BEFORE:

- 1 thread: `row_ln_vjp_input/f64/longrow_16384` 1.0528x (+5.28 %).
- 4 threads: `row_ln_vjp_input/f64/longrow_1048576` 1.0522x (+5.22 %),
  `row_ln_vjp_input/f64/longrow_16384` 1.0548x (+5.48 %).
- 8 threads: `row_ln_vjp_input/f64/longrow_1048576` 1.0584x (+5.84 %),
  `row_ln_vjp_input/f64/longrow_16384` 1.0532x (+5.32 %).

All f32 cells and all `shortrow_1024` cells are faster than BEFORE (ratios
0.68-0.93). The flagged cells are all f64: `longrow_16384` at every thread
count (1.0528x-1.0548x) and `longrow_1048576` at 4 and 8 threads
(1.0522x-1.0584x). All five are just above the 1.03 line (5.2 %-5.8 %).

## Revisions and provenance

- BEFORE (main): `7750d2027ad5d7c4819b3ea27bd246612924e448`
- AFTER (`strided-rs#656` head, fix round 3):
  `2c49af2007ce2eff65f534598f179ed76f03e50e` (supersedes `fcd84f18`)
- Record base: `tensor4all/strided-rs-benchmark-suite`
  `06da8bc9f4403cae923b5f7c16fc46012e593559`
- Probe scripts, harness source and jobs: this directory.

## Build configuration

- Both revisions built as baseline builds: `RUSTFLAGS=""` (no
  `-C target-cpu`), release with thin LTO and `codegen-units = 1`,
  `rustc 1.100.0`, `cargo 1.100.0`.
- `kache doctor --verify` passed in job 10819 (5979 entries total, 5979 valid,
  0 corrupted; 10357 blobs, 0 orphaned, 0 missing, 0 checksum failures; blob
  index drift 0; store size 17.5 GiB).
- Binaries (`logs/binaries.sha256`, `logs/revisions.tsv`; binaries themselves
  are not committed):

| Tag | Revision | Binary | SHA-256 |
|---|---|---|---|
| before | `7750d2027ad5d7c4819b3ea27bd246612924e448` | `norm_vjp_probe-before` | `70d309c366023a24fdd10eb919bb205b25a98cd76fb22b49d0dee5d145601d68` |
| after | `2c49af2007ce2eff65f534598f179ed76f03e50e` | `norm_vjp_probe-after` | `8533a68af9699700761c70f39b0e8128fda42607321ea4a80880ceeb6d9e7af6` |

## Host and jobs

- Host: EVO-X2, AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz (3000 MHz).
- `freq_check` minimum `mhz_min` (floor 2850 MHz, recorded, not a refusal):
  2955.179 MHz (job 10820, 1T), 2240.795 MHz (job 10821, 4T), 2120.585 MHz
  (job 10822, 8T). Per cell, `longrow_1048576` ran at about 2961-2974 MHz at
  all thread counts; `shortrow_1024` and `longrow_16384` ran at about
  2241-2246 MHz at 4 threads and 2120-2122 MHz at 8 threads, and at about
  2960-2984 MHz at 1 thread.
- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB.
- Pins: 1 thread on CPU 0, 4 threads on CPUs 0-3, 8 threads on CPUs 0-7;
  watched CPUs 0-7; observer pinned to CPUs 8-15.
- Jobs (from `jobs.tsv` and the scheduler record; states COMPLETED, exit 0:0):

| Job | Name | State | ExitCode | Start | End | RunTime | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---|---|---:|---|
| 10819 | `A-p425.2-656-2c49af20-build` | COMPLETED | 0:0 | 2027-01-01T19:07:18+09:00 | 2027-01-01T19:07:49+09:00 | 00:00:31 | 00:45:00 | 14500 | none |
| 10820 | `A-p425.2-656-2c49af20-cells1` | COMPLETED | 0:0 | 2027-01-01T19:07:49+09:00 | 2027-01-01T19:08:35+09:00 | 00:00:46 | 00:30:00 | 13000 | afterok:10819 |
| 10821 | `A-p425.2-656-2c49af20-cells4` | COMPLETED | 0:0 | 2027-01-01T19:08:35+09:00 | 2027-01-01T19:09:20+09:00 | 00:00:45 | 00:20:00 | 12000 | afterok:10819,afterany:10820 |
| 10822 | `A-p425.2-656-2c49af20-cells8` | COMPLETED | 0:0 | 2027-01-01T19:09:21+09:00 | 2027-01-01T19:10:05+09:00 | 00:00:44 | 00:30:00 | 13000 | afterok:10819,afterany:10821 |

- Idle checks (`limit=5.00%`, worst watched CPU busy): job 10819 pre 0.33 %
  (CPU 0), post 0.00 % (CPU 0); job 10820 pre 0.00 % (CPU 0), post 0.00 %
  (CPU 0); job 10821 pre 4.33 % (CPU 3), post 0.00 % (CPU 0); job 10822 pre
  0.00 % (CPU 0), post 0.00 % (CPU 0).
- Power checks passed before and after every job.
- Job 10819 built the two binaries and ran the dry-run cells
  (`results/dryrun.job10819.tsv`, `results/dryrun.job10819.jsonl`, 24 rows).
  Jobs 10820/10821/10822 ran the 1/4/8-thread cells.

## Protocol and row validity

- Staged cell set (`driver.py`): the same 6 cells at each of 1, 4 and 8
  threads:
  - `row_ln_vjp_input/f32/shortrow_1024`,
    `row_ln_vjp_input/f64/shortrow_1024`
  - `row_ln_vjp_input/f32/longrow_16384`,
    `row_ln_vjp_input/f64/longrow_16384`
  - `row_ln_vjp_input/f32/longrow_1048576`,
    `row_ln_vjp_input/f64/longrow_1048576`
- Each thread count: 3 ABBA rounds per cell, `reps=11`, `min_block_ms=50`.
  Part `ab`: A = BEFORE (`7750d202`), B = AFTER (`2c49af20`). Six rows per arm
  per cell (3 rounds x 2 positions).
- Row counts: `results/dryrun.job10819.tsv` 24 rows,
  `results/threads1.job10820.tsv` 72 rows,
  `results/threads4.job10821.tsv` 72 rows,
  `results/threads8.job10822.tsv` 72 rows; 216 measured rows in total, 18
  cell/thread combinations x 12 rows. No cell is missing.
- No dedicated A/A cell was run. Within-arm duplicates are valid: each
  cell/arm has 6 rows with identical `output_hash` (within-arm hashes match).
  The two same-arm rows per ABBA round differ by a median of 0.43 % (1T
  before, max 1.57 %), 0.11 % (1T after, max 0.40 %), 0.75 % (4T before, max
  27.41 %), 0.11 % (4T after, max 28.84 %), 0.20 % (8T before, max 23.35 %)
  and 0.26 % (8T after, max 21.01 %).
- Output hashes are identical within each arm, and **differ between BEFORE and
  AFTER on all 18 cells** (`hash_match=no` in `results/summary.tsv`). This is
  expected for main vs the `strided-rs#656` branch (two-pass `mean_gc` vs
  one-pass rearrangement; the same as p421.1, where main-vs-PR cells reported
  `hash_match=no`). The probe records `max_rel_err` as `0.0` for these cells
  (it hashes the output and does not compute a reference difference).

## Full tables

Medians are per-arm medians over the six rows; ratio = AFTER / BEFORE
(>1 slower). `>1.03` flags ratio > 1.03. p5-p95 are the 5th-95th percentiles
over the six rows per arm.

### 1 thread: AFTER vs BEFORE (`7750d202`)

| Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | BEFORE p5-p95 (ns) | AFTER p5-p95 (ns) | >1.03 |
|---|---:|---:|---:|---:|---:|---:|---|
| `row_ln_vjp_input/f32/shortrow_1024` | 3256.508 | 2367.241 | 0.7269 | -27.31% | 3247.299-3261.984 | 2364.055-2368.761 | no |
| `row_ln_vjp_input/f64/shortrow_1024` | 2722.961 | 2376.392 | 0.8727 | -12.73% | 2720.967-2735.614 | 2373.587-2383.135 | no |
| `row_ln_vjp_input/f32/longrow_16384` | 8260.630 | 7661.349 | 0.9275 | -7.25% | 8158.185-8295.239 | 7656.514-7673.481 | no |
| `row_ln_vjp_input/f64/longrow_16384` | 16258.448 | 17117.693 | 1.0528 | +5.28% | 16245.415-16367.385 | 17097.951-17142.276 | yes |
| `row_ln_vjp_input/f32/longrow_1048576` | 655276.584 | 489583.309 | 0.7471 | -25.29% | 653455.695-657782.829 | 489185.053-489935.941 | no |
| `row_ln_vjp_input/f64/longrow_1048576` | 1332923.120 | 1192282.179 | 0.8945 | -10.55% | 1324641.128-1340066.460 | 1188515.373-1195760.586 | no |

### 4 threads: AFTER vs BEFORE (`7750d202`)

| Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | BEFORE p5-p95 (ns) | AFTER p5-p95 (ns) | >1.03 |
|---|---:|---:|---:|---:|---:|---:|---|
| `row_ln_vjp_input/f32/shortrow_1024` | 3268.603 | 2373.804 | 0.7262 | -27.38% | 3256.292-3273.145 | 2371.716-2378.968 | no |
| `row_ln_vjp_input/f64/shortrow_1024` | 2731.552 | 2383.131 | 0.8724 | -12.76% | 2726.955-2744.314 | 2382.832-2387.267 | no |
| `row_ln_vjp_input/f32/longrow_16384` | 8278.577 | 7671.838 | 0.9267 | -7.33% | 8160.929-8295.529 | 7669.305-7673.813 | no |
| `row_ln_vjp_input/f64/longrow_16384` | 16255.551 | 17146.657 | 1.0548 | +5.48% | 16250.224-16443.451 | 17140.010-17155.809 | yes |
| `row_ln_vjp_input/f32/longrow_1048576` | 243105.617 | 165967.636 | 0.6827 | -31.73% | 204186.845-247770.066 | 154316.762-196386.378 | no |
| `row_ln_vjp_input/f64/longrow_1048576` | 418878.960 | 440752.725 | 1.0522 | +5.22% | 413136.694-425160.973 | 436778.170-471208.631 | yes |

### 8 threads: AFTER vs BEFORE (`7750d202`)

| Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | BEFORE p5-p95 (ns) | AFTER p5-p95 (ns) | >1.03 |
|---|---:|---:|---:|---:|---:|---:|---|
| `row_ln_vjp_input/f32/shortrow_1024` | 3263.009 | 2373.894 | 0.7275 | -27.25% | 3260.409-3271.742 | 2371.515-2380.296 | no |
| `row_ln_vjp_input/f64/shortrow_1024` | 2739.384 | 2386.763 | 0.8713 | -12.87% | 2733.068-2749.750 | 2386.245-2392.495 | no |
| `row_ln_vjp_input/f32/longrow_16384` | 8290.471 | 7666.508 | 0.9247 | -7.53% | 8278.222-8328.859 | 7659.888-7670.879 | no |
| `row_ln_vjp_input/f64/longrow_16384` | 16256.361 | 17121.578 | 1.0532 | +5.32% | 16243.887-16298.861 | 17113.170-17238.490 | yes |
| `row_ln_vjp_input/f32/longrow_1048576` | 146066.226 | 108597.515 | 0.7435 | -25.65% | 141672.911-171102.580 | 100927.415-122639.368 | no |
| `row_ln_vjp_input/f64/longrow_1048576` | 240816.479 | 254879.298 | 1.0584 | +5.84% | 238691.405-248307.979 | 250389.974-271256.434 | yes |

## Files

- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `submit.py`,
  `harness_template/`: probe scripts and harness source (binaries not
  committed).
- `jobs.tsv`, `slurm-10819.out` .. `slurm-10822.out`: job records and
  sanitized logs.
- `logs/`: `binaries.sha256`, `cells.tsv`, `revisions.tsv`, `test-only.log`.
- `results/`: `dryrun.job10819.{tsv,jsonl}`,
  `threads{1,4,8}.job{10820,10821,10822}.{tsv,jsonl}`, `summary.tsv`.
