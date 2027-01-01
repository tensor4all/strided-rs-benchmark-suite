# strided-rs#656 evo2 long-row repair rows at fcd84f18 vs 26264dd5 (p425.1)

Measurement for `tensor4all/strided-rs#656`: LayerNorm input VJP
(`row_ln_vjp_input`) long-row cells at 1, 4 and 8 threads, BEFORE
`26264dd5` vs AFTER `fcd84f18` (the `#[inline(never)]` long-row split repair).

## Gate result: NOT PASSED

**The gate is not passed.** Owner threshold: no cell more than 3 % slower than
BEFORE (`26264dd5`). Cells more than 3 % slower than BEFORE:

- 1 thread: `row_ln_vjp_input/f32/longrow_1048576` 1.4038x (+40.38 %),
  `row_ln_vjp_input/f64/longrow_1048576` 1.1668x (+16.68 %).
- 4 threads: none (f32 0.5578x, f64 0.9787x).
- 8 threads: `row_ln_vjp_input/f32/longrow_16384` 1.3919x (+39.19 %),
  `row_ln_vjp_input/f64/longrow_16384` 1.3254x (+32.54 %); the 1M rows are
  0.5894x (f32) and 0.9909x (f64).

The split 4T/8T f32 1M path is much faster than BEFORE, but the non-split
whole-unit path (`lane_sum3_vjp_slice` inlined before, out of line now) is
slower at 1 thread on the 1M rows and at 8 threads on the 16384-element rows.

## Revisions and provenance

- BEFORE (previous `strided-rs#656` head):
  `26264dd5d65f06505ab6a83eb0457888b5fde028`
- AFTER (current `strided-rs#656` head):
  `fcd84f18a7df65b81ec5ca73c8d5c3d22801fd8e`
- Source delta between the two revisions: only
  `strided-nn/src/row/norm.rs`, changing `lane_sum3_vjp_slice` from
  `#[inline(always)]` to `#[inline(never)]` (1 file, 5 insertions, 1 deletion).
- Record base: `tensor4all/strided-rs-benchmark-suite`
  `74c45967818a28a27faaa0606537d70a1e706a9b` (branch
  `probe/p425.1-656-fcd84f18-rows`)
- Probe scripts, harness source and jobs: this directory.

## Build configuration

- Both revisions built as baseline builds: `RUSTFLAGS=""` (no
  `-C target-cpu`), release with thin LTO and `codegen-units = 1`,
  `rustc 1.100.0`, `cargo 1.100.0`.
- `kache doctor --verify` passed in job 10753 (5796 entries total, 5796 valid,
  0 corrupted; 9899 blobs, 0 orphaned, 0 missing, 0 checksum failures; blob
  index drift 0; store size 16.0 GiB).
- Binaries (`logs/binaries.sha256`, `logs/revisions.tsv`; binaries themselves
  are not committed):

| Tag | Revision | Binary | SHA-256 |
|---|---|---|---|
| before | `26264dd5d65f06505ab6a83eb0457888b5fde028` | `norm_vjp_probe-before` | `0a36cddc7e3d7e28b10f9b68cdd4f09b84045e45e03248ed16c5dbd620de6f11` |
| after | `fcd84f18a7df65b81ec5ca73c8d5c3d22801fd8e` | `norm_vjp_probe-after` | `9c96c911d2f2f283d7f1a437a988ad1b567452f5aa341ec73b0ee7d400528a94` |

## Host and jobs

- Host: EVO-X2, AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz (3000 MHz).
- `freq_check` minimum `mhz_min` (floor 2850 MHz, recorded, not a refusal):
  2955.202 MHz (job 10754), 2948.709 MHz (job 10755), 2121.022 MHz (job
  10756). `mhz_median` per row ranged from 2960.836 to 2975.349 MHz at
  1 thread, from 2960.029 to 2973.428 MHz at 4 threads, and from 2121.432 to
  2973.386 MHz at 8 threads (the 8-thread `longrow_16384` rows ran at about
  2122 MHz, the `longrow_1048576` rows at about 2965 MHz).
- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB.
- Pins: 1 thread on CPU 0, 4 threads on CPUs 0-3, 8 threads on CPUs 0-7;
  watched CPUs 0-7; observer pinned to CPUs 8-15.
- Jobs (from `jobs.tsv` and `/var/log/slurm/jobcomp.log`):

| Job | Name | State | ExitCode | Start | End | RunTime | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---|---|---:|---|
| 10753 | `A-p425.1-656-fcd84f18-build` | COMPLETED | 0:0 | 2027-01-01T13:52:11+09:00 | 2027-01-01T13:55:52+09:00 | 00:03:41 | 00:45:00 | 14500 | none |
| 10754 | `A-p425.1-656-fcd84f18-cells1` | COMPLETED | 0:0 | 2027-01-01T13:55:52+09:00 | 2027-01-01T13:56:13+09:00 | 00:00:21 | 00:30:00 | 13000 | afterok:10753 |
| 10755 | `A-p425.1-656-fcd84f18-cells4` | COMPLETED | 0:0 | 2027-01-01T13:56:13+09:00 | 2027-01-01T13:56:33+09:00 | 00:00:20 | 00:20:00 | 12000 | afterok:10753,afterany:10754 |
| 10756 | `A-p425.1-656-fcd84f18-cells8` | COMPLETED | 0:0 | 2027-01-01T13:56:34+09:00 | 2027-01-01T13:57:06+09:00 | 00:00:32 | 00:30:00 | 13000 | afterok:10753,afterany:10755 |

- Idle checks (`limit=5.00%`, worst watched CPU busy): job 10753 pre 1.00 %
  (CPU 0), post 0.00 % (CPU 0); job 10754 pre 0.33 % (CPU 3), post 0.00 %
  (CPU 0); job 10755 pre 0.33 % (CPU 0), post 0.00 % (CPU 0); job 10756 pre
  4.67 % (CPU 3), post 0.00 % (CPU 0). The 8-thread pre check was close to the
  5 % ceiling (4.67 %).
- Power checks passed before and after every job.
- Job 10753 built the two binaries and ran the dry-run cells
  (`results/dryrun.job10753.tsv`, `results/dryrun.job10753.jsonl`, 16 rows).
  Jobs 10754/10755/10756 ran the 1/4/8-thread cells.

## Protocol and row validity

- Staged cell set (`driver.py`): 8 cell/thread combinations, 2 cells each at
  1 and 4 threads and 4 cells at 8 threads:
  - 1 thread: `row_ln_vjp_input` f32/f64 `longrow_1048576`
  - 4 threads: `row_ln_vjp_input` f32/f64 `longrow_1048576`
  - 8 threads: `row_ln_vjp_input` f32/f64 `longrow_1048576` and
    f32/f64 `longrow_16384`
  The staged driver did not include `shortrow_1024` or `longrow_16384` at 1
  and 4 threads, so this directory has no rows for those combinations.
- Each thread count: 3 ABBA rounds per cell, `reps=11`, `min_block_ms=50`.
  Part `ab`: A = BEFORE (`26264dd5`), B = AFTER (`fcd84f18`). Six rows per arm
  per cell (3 rounds x 2 positions).
- Row counts: `results/threads1.job10754.tsv` 24 rows,
  `results/threads4.job10755.tsv` 24 rows,
  `results/threads8.job10756.tsv` 48 rows (8 cell/thread combinations x 12);
  no cell is missing. `results/summary.tsv` has 8 summary rows.
- No dedicated A/A cell was run. Within-arm duplicates are valid: each
  cell/arm has 6 rows with identical `output_hash`, and the two same-arm rows
  per ABBA round differ by a median of 0.18 % (1 thread, max 1.59 %), 1.97 %
  (4 threads, max 19.62 %) and 1.28 % (8 threads, max 13.79 %).
- Output hashes are identical within each arm and identical between BEFORE and
  AFTER on all 8 measured cells (hash match yes). The probe records
  `max_rel_err` as `0.0` for these cells (it hashes the output and does not
  compute a reference difference), so bitwise output equality is established
  by the identical `output_hash` values.

## Full tables

Medians are per-arm medians over the six rows; ratio = AFTER / BEFORE
(>1 slower). `>1.03` flags ratio > 1.03.

### 1 thread: AFTER vs BEFORE (`26264dd5`)

| Cell | BEFORE (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `row_ln_vjp_input/f32/longrow_1048576` | 0.416954 | 0.585314 | 1.4038 | +40.38% | yes | yes |
| `row_ln_vjp_input/f64/longrow_1048576` | 1.141133 | 1.331430 | 1.1668 | +16.68% | yes | yes |

### 4 threads: AFTER vs BEFORE (`26264dd5`)

| Cell | BEFORE (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `row_ln_vjp_input/f32/longrow_1048576` | 0.300013 | 0.167352 | 0.5578 | -44.22% | no | yes |
| `row_ln_vjp_input/f64/longrow_1048576` | 0.437501 | 0.428173 | 0.9787 | -2.13% | no | yes |

### 8 threads: AFTER vs BEFORE (`26264dd5`)

| Cell | BEFORE (ms) | AFTER (ms) | Ratio | Delta | >1.03 | Hash match |
|---|---:|---:|---:|---:|---|---|
| `row_ln_vjp_input/f32/longrow_1048576` | 0.203631 | 0.120012 | 0.5894 | -41.06% | no | yes |
| `row_ln_vjp_input/f32/longrow_16384` | 0.006549 | 0.009115 | 1.3919 | +39.19% | yes | yes |
| `row_ln_vjp_input/f64/longrow_1048576` | 0.255891 | 0.253554 | 0.9909 | -0.91% | no | yes |
| `row_ln_vjp_input/f64/longrow_16384` | 0.014657 | 0.019427 | 1.3254 | +32.54% | yes | yes |

## Files

- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `submit.py`,
  `harness_template/`: probe scripts and harness source (binaries not
  committed).
- `jobs.tsv`, `slurm-10753.out` .. `slurm-10756.out`: job records and
  sanitized logs.
- `logs/`: `binaries.sha256`, `cells.tsv`, `revisions.tsv`, `test-only.log`.
- `results/`: `dryrun.job10753.{tsv,jsonl}`,
  `threads{1,4,8}.job{10754,10755,10756}.{tsv,jsonl}`, `summary.tsv`.
