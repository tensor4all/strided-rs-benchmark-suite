# strided-rs#656 evo2 VJP input rows at head 26264dd5 (p421.1)

Measurement for `tensor4all/strided-rs#656`: LayerNorm / SiLU VJP input
(`row_ln_vjp_input`, `norm_ln_vjp_input`, `norm_silu_vjp_fused`,
`norm_silu_vjp_two_pass`) at 1, 4 and 8 threads, BEFORE (`main`) vs AFTER
(PR #656 head), plus an extra pre-#646 baseline arm for the five 1024x1024
cells.

## Gate result: NOT PASSED

**The gate is not passed.** The owner has read the rows: not passed (long rows
at 4 and 8 threads). This README does not claim that it passed.

- Against `main` `6bc1d7bc`, cells more than 3 % slower than BEFORE:
  - 1 thread: `row_ln_vjp_input/f32/longrow_16384` 1.0389x (+3.89 %).
  - 4 threads: `row_ln_vjp_input/f32/longrow_1048576` 1.5812x (+58.12 %),
    `row_ln_vjp_input/f64/longrow_1048576` 1.0446x (+4.46 %),
    `row_ln_vjp_input/f32/longrow_16384` 1.0383x (+3.83 %).
  - 8 threads: `row_ln_vjp_input/f32/longrow_1048576` 1.4913x (+49.13 %),
    `row_ln_vjp_input/f64/longrow_1048576` 1.0718x (+7.18 %),
    `row_ln_vjp_input/f32/longrow_16384` 1.0464x (+4.64 %).
- The five #646 cells are not back within 3 % of the pre-#646 baseline
  `2df7b354`: 5/5 over 1.03 at 1 thread (1.0606x-1.1983x), 4/5 at 4 threads
  (1.1102x-1.1514x; `norm_silu_vjp_two_pass` 1.0296x is within 3 %), and 4/5 at
  8 threads (1.0322x-1.1028x; `row_ln_vjp_input/f64/1024x1024/axis0` 1.0229x is
  within 3 %).

## Revisions and provenance

- BEFORE (`main`): `6bc1d7bce7c52a3918ca756a35c4e09f0a197b51`
- AFTER (`tensor4all/strided-rs#656` head):
  `26264dd5d65f06505ab6a83eb0457888b5fde028`
- PRE646 baseline (pre-#646):
  `2df7b354f918a6d0755ef8bd548b14d68927eb92`
- Record base: `tensor4all/strided-rs-benchmark-suite`
  `17e472e526eb16d9b21457d521e284097cc273f7` (branch
  `probe/p421.1-656-26264dd5-rows`)
- Probe scripts, harness source and jobs: this directory.

## Build configuration

- All three revisions built as baseline builds: `RUSTFLAGS=""` (no
  `-C target-cpu`), release with thin LTO and `codegen-units = 1`,
  `rustc 1.100.0`, `cargo 1.100.0`.
- `kache doctor --verify` passed in job 10738 (5776 entries total, 5776 valid,
  0 corrupted; 9842 blobs, 0 checksum failures).
- Binaries (`logs/binaries.sha256`, `logs/revisions.tsv`; binaries themselves
  are not committed):

| Tag | Revision | Binary | SHA-256 |
|---|---|---|---|
| before | `6bc1d7bce7c52a3918ca756a35c4e09f0a197b51` | `norm_vjp_probe-before` | `f363c151288b7af6a64f77e6f4d722073e3fac76843208a8acf49d8037eefb57` |
| after | `26264dd5d65f06505ab6a83eb0457888b5fde028` | `norm_vjp_probe-after` | `2f6e5548057c18cd7b2694a74994eec4ffb6f610f909c665ae89f8b04492724c` |
| pre646 | `2df7b354f918a6d0755ef8bd548b14d68927eb92` | `norm_vjp_probe-pre646` | `4b1e5cdbd2147b2a5d3dd46873684ace9c1ae600dd3789fbe1d2f43c6d988de5` |

## Host and jobs

- Host: EVO-X2, AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz (3000 MHz).
- `freq_check` minimum `mhz_min` (floor 2850 MHz, recorded, not a refusal):
  2957.717 MHz (job 10739), 2241.735 MHz (job 10740), 2121.611 MHz (job 10741).
  The 4- and 8-thread minima are below the floor; `mhz_median` per row ranged
  from 2964.469 to 2977.862 MHz at 1 thread, from 2242.558 to 2973.770 MHz at
  4 threads, and from 2122.071 to 2974.678 MHz at 8 threads.
- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB.
- Pins: 1 thread on CPU 0, 4 threads on CPUs 0-3, 8 threads on CPUs 0-7;
  watched CPUs 0-7; observer pinned to CPU 15.
- Jobs:

| Job | Name | State | ExitCode | Start | End | RunTime | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---|---|---:|---|
| 10738 | `A-p421.1-656-26264dd5-build` | COMPLETED | 0:0 | 2027-01-01T12:26:13+09:00 | 2027-01-01T12:31:00+09:00 | 00:04:47 | 00:45:00 | 14500 | none |
| 10739 | `A-p421.1-656-26264dd5-cells1` | COMPLETED | 0:0 | 2027-01-01T12:31:00+09:00 | 2027-01-01T12:33:11+09:00 | 00:02:11 | 00:30:00 | 13000 | afterok:10738 |
| 10740 | `A-p421.1-656-26264dd5-cells4` | COMPLETED | 0:0 | 2027-01-01T12:33:11+09:00 | 2027-01-01T12:35:15+09:00 | 00:02:04 | 00:20:00 | 12000 | afterok:10738,afterany:10739 |
| 10741 | `A-p421.1-656-26264dd5-cells8` | COMPLETED | 0:0 | 2027-01-01T12:35:15+09:00 | 2027-01-01T12:37:21+09:00 | 00:02:06 | 00:30:00 | 13000 | afterok:10738,afterany:10740 |

- Idle checks (`limit=5.00%`, worst watched CPU busy): job 10738 pre 0.00 %,
  post 1.00 % (CPU 3); job 10739 pre 0.00 %, post 1.33 % (CPU 3); job 10740
  pre 0.00 %, post 0.00 %; job 10741 pre 1.00 % (CPU 3), post 0.00 %.
- Power checks passed before and after every job.
- Job 10738 built the three binaries and ran the dry-run cells
  (`results/dryrun.job10738.tsv`, `results/dryrun.job10738.jsonl`, 52 rows).
  Jobs 10739/10740/10741 ran the 1/4/8-thread cells.

## Protocol and row validity

- 13 cells: `row_ln_vjp_input` f64/f32 on longrow 1048576, 16384, 100001 and
  shortrow 1024 (8 cells), plus five 1024x1024 f64 axis1/axis0 #646 cells:
  `row_ln_vjp_input` axis0/axis1, `norm_ln_vjp_input`,
  `norm_silu_vjp_fused`, `norm_silu_vjp_two_pass`. Cell list:
  `logs/cells.tsv`.
- Each thread count: 3 ABBA rounds per cell, `reps=11`, `min_block_ms=50`.
  Part `ab`: A = BEFORE (`main`), B = AFTER (head). Part `pre646`: A =
  PRE646 baseline, B = AFTER (head). Six rows per arm per cell (3 rounds x 2
  positions).
- Row counts: each of `results/threads{1,4,8}.job{10739,10740,10741}.tsv` has
  216 rows (13 cells x 12 + 5 pre646 cells x 12); 13 cells x 3 thread counts x
  2 arms are present and no cell is missing. `results/summary.tsv` has 54
  summary rows (39 ab + 15 pre646).
- No dedicated A/A cell was run. Within-arm (A/A) duplicates are valid: each
  cell/arm has 6 rows with identical `output_hash`, and the two same-arm rows
  per ABBA round differ by a median of 0.21 % (1 thread, max 13.59 %), 0.64 %
  (4 threads, max 25.04 %) and 0.47 % (8 threads, max 34.73 %); the largest
  drifts are on `row_ln_vjp_input/f32/longrow_1048576`.
- Output hashes are identical within each arm but differ between arms on all
  13 `ab` cells and all 5 `pre646` cells. The probe records `max_rel_err` as
  `0.0` for these cells (it hashes the output and does not compute a reference
  difference), so bitwise output equality across revisions is not established
  by these rows.

## Full tables

Medians are per-arm medians over the six rows; ratio = AFTER / baseline
(>1 slower). `>1.03` flags ratio > 1.03. Hash match is within the table's
baseline-vs-AFTER pair.

### 1 thread: AFTER vs BEFORE (`main` 6bc1d7bc)

| Cell | BEFORE (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `norm_ln_vjp_input/f64/1024x1024/axis1` | 1.914985 | 1.857674 | 0.9701 | -2.99% | no | no |
| `norm_silu_vjp_fused/f64/1024x1024/axis1` | 1.868675 | 1.844966 | 0.9873 | -1.27% | no | no |
| `norm_silu_vjp_two_pass/f64/1024x1024/axis1` | 2.369057 | 2.419487 | 1.0213 | +2.13% | no | no |
| `row_ln_vjp_input/f32/longrow_100001` | 0.054929 | 0.055072 | 1.0026 | +0.26% | no | no |
| `row_ln_vjp_input/f32/longrow_1048576` | 0.604958 | 0.578366 | 0.9560 | -4.40% | no | no |
| `row_ln_vjp_input/f32/longrow_16384` | 0.008685 | 0.009022 | 1.0389 | +3.89% | yes | no |
| `row_ln_vjp_input/f32/shortrow_1024` | 0.002983 | 0.002367 | 0.7933 | -20.67% | no | no |
| `row_ln_vjp_input/f64/1024x1024/axis0` | 1.861460 | 1.486090 | 0.7983 | -20.17% | no | no |
| `row_ln_vjp_input/f64/1024x1024/axis1` | 2.797662 | 2.426870 | 0.8675 | -13.25% | no | no |
| `row_ln_vjp_input/f64/longrow_100001` | 0.140219 | 0.100614 | 0.7176 | -28.24% | no | no |
| `row_ln_vjp_input/f64/longrow_1048576` | 1.523990 | 1.141743 | 0.7492 | -25.08% | no | no |
| `row_ln_vjp_input/f64/longrow_16384` | 0.021404 | 0.014649 | 0.6844 | -31.56% | no | no |
| `row_ln_vjp_input/f64/shortrow_1024` | 0.002733 | 0.002376 | 0.8694 | -13.06% | no | no |

### 1 thread: AFTER vs PRE646 baseline (2df7b354)

| Cell | PRE646 (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `norm_ln_vjp_input/f64/1024x1024/axis1` | 1.681089 | 1.861433 | 1.1073 | +10.73% | yes | no |
| `norm_silu_vjp_fused/f64/1024x1024/axis1` | 1.514479 | 1.814847 | 1.1983 | +19.83% | yes | no |
| `norm_silu_vjp_two_pass/f64/1024x1024/axis1` | 2.141432 | 2.478317 | 1.1573 | +15.73% | yes | no |
| `row_ln_vjp_input/f64/1024x1024/axis0` | 1.422527 | 1.508714 | 1.0606 | +6.06% | yes | no |
| `row_ln_vjp_input/f64/1024x1024/axis1` | 2.163788 | 2.428438 | 1.1223 | +12.23% | yes | no |

### 4 threads: AFTER vs BEFORE (`main` 6bc1d7bc)

| Cell | BEFORE (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `norm_ln_vjp_input/f64/1024x1024/axis1` | 0.503497 | 0.504247 | 1.0015 | +0.15% | no | no |
| `norm_silu_vjp_fused/f64/1024x1024/axis1` | 0.515131 | 0.489729 | 0.9507 | -4.93% | no | no |
| `norm_silu_vjp_two_pass/f64/1024x1024/axis1` | 0.681036 | 0.670430 | 0.9844 | -1.56% | no | no |
| `row_ln_vjp_input/f32/longrow_100001` | 0.054941 | 0.055139 | 1.0036 | +0.36% | no | no |
| `row_ln_vjp_input/f32/longrow_1048576` | 0.193803 | 0.306435 | 1.5812 | +58.12% | yes | no |
| `row_ln_vjp_input/f32/longrow_16384` | 0.008685 | 0.009017 | 1.0383 | +3.83% | yes | no |
| `row_ln_vjp_input/f32/shortrow_1024` | 0.002976 | 0.002369 | 0.7961 | -20.39% | no | no |
| `row_ln_vjp_input/f64/1024x1024/axis0` | 0.547101 | 0.482509 | 0.8819 | -11.81% | no | no |
| `row_ln_vjp_input/f64/1024x1024/axis1` | 0.713861 | 0.618996 | 0.8671 | -13.29% | no | no |
| `row_ln_vjp_input/f64/longrow_100001` | 0.141563 | 0.104862 | 0.7407 | -25.93% | no | no |
| `row_ln_vjp_input/f64/longrow_1048576` | 0.422073 | 0.440890 | 1.0446 | +4.46% | yes | no |
| `row_ln_vjp_input/f64/longrow_16384` | 0.021407 | 0.014659 | 0.6848 | -31.52% | no | no |
| `row_ln_vjp_input/f64/shortrow_1024` | 0.002729 | 0.002376 | 0.8706 | -12.94% | no | no |

### 4 threads: AFTER vs PRE646 baseline (2df7b354)

| Cell | PRE646 (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `norm_ln_vjp_input/f64/1024x1024/axis1` | 0.436968 | 0.503133 | 1.1514 | +15.14% | yes | no |
| `norm_silu_vjp_fused/f64/1024x1024/axis1` | 0.416085 | 0.461924 | 1.1102 | +11.02% | yes | no |
| `norm_silu_vjp_two_pass/f64/1024x1024/axis1` | 0.631637 | 0.650350 | 1.0296 | +2.96% | no | no |
| `row_ln_vjp_input/f64/1024x1024/axis0` | 0.429533 | 0.478865 | 1.1148 | +11.48% | yes | no |
| `row_ln_vjp_input/f64/1024x1024/axis1` | 0.555136 | 0.618046 | 1.1133 | +11.33% | yes | no |

### 8 threads: AFTER vs BEFORE (`main` 6bc1d7bc)

| Cell | BEFORE (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `norm_ln_vjp_input/f64/1024x1024/axis1` | 0.408285 | 0.362100 | 0.8869 | -11.31% | no | no |
| `norm_silu_vjp_fused/f64/1024x1024/axis1` | 0.357038 | 0.324813 | 0.9097 | -9.03% | no | no |
| `norm_silu_vjp_two_pass/f64/1024x1024/axis1` | 0.553321 | 0.510920 | 0.9234 | -7.66% | no | no |
| `row_ln_vjp_input/f32/longrow_100001` | 0.055038 | 0.054998 | 0.9993 | -0.07% | no | no |
| `row_ln_vjp_input/f32/longrow_1048576` | 0.144616 | 0.215664 | 1.4913 | +49.13% | yes | no |
| `row_ln_vjp_input/f32/longrow_16384` | 0.008604 | 0.009004 | 1.0464 | +4.64% | yes | no |
| `row_ln_vjp_input/f32/shortrow_1024` | 0.002976 | 0.002365 | 0.7947 | -20.53% | no | no |
| `row_ln_vjp_input/f64/1024x1024/axis0` | 0.703683 | 0.564221 | 0.8018 | -19.82% | no | no |
| `row_ln_vjp_input/f64/1024x1024/axis1` | 0.534882 | 0.425765 | 0.7960 | -20.40% | no | no |
| `row_ln_vjp_input/f64/longrow_100001` | 0.141328 | 0.104059 | 0.7363 | -26.37% | no | no |
| `row_ln_vjp_input/f64/longrow_1048576` | 0.239334 | 0.256524 | 1.0718 | +7.18% | yes | no |
| `row_ln_vjp_input/f64/longrow_16384` | 0.021408 | 0.014643 | 0.6840 | -31.60% | no | no |
| `row_ln_vjp_input/f64/shortrow_1024` | 0.002728 | 0.002374 | 0.8703 | -12.97% | no | no |

### 8 threads: AFTER vs PRE646 baseline (2df7b354)

| Cell | PRE646 (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `norm_ln_vjp_input/f64/1024x1024/axis1` | 0.340766 | 0.363281 | 1.0661 | +6.61% | yes | no |
| `norm_silu_vjp_fused/f64/1024x1024/axis1` | 0.294019 | 0.324234 | 1.1028 | +10.28% | yes | no |
| `norm_silu_vjp_two_pass/f64/1024x1024/axis1` | 0.494040 | 0.509973 | 1.0322 | +3.22% | yes | no |
| `row_ln_vjp_input/f64/1024x1024/axis0` | 0.550025 | 0.562614 | 1.0229 | +2.29% | no | no |
| `row_ln_vjp_input/f64/1024x1024/axis1` | 0.403774 | 0.424831 | 1.0522 | +5.22% | yes | no |

## Files

- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `submit.py`,
  `harness_template/`: probe scripts and harness source (binaries not
  committed).
- `jobs.tsv`, `slurm-10738.out` .. `slurm-10741.out`: job records and
  sanitized logs.
- `logs/`: `binaries.sha256`, `cells.tsv`, `revisions.tsv`, `test-only.log`.
- `results/`: `dryrun.job10738.{tsv,jsonl}`,
  `threads{1,4,8}.job{10739,10740,10741}.{tsv,jsonl}`, `summary.tsv`.
