# strided-rs#657 evo2 re-measure rows at head 0dd9d657 (p414.1)

Re-measurement for `tensor4all/strided-rs#657` at head `0dd9d657`:
part (a) new vs reference reductions at AFTER only, part (b) new reductions
BEFORE vs AFTER, and part (c) existing reduction BEFORE vs AFTER. All 52 cells
are measured on linkA (both orientations, small extents, c32/f32, out-of-range
norm `/alltiny` and `/onehuge`, full norm f64/c64), four cells are repeated on
linkB, and the existing `existing_dot/c64/4194304` cell is part (c).

## Revisions and provenance

- AFTER (PR #657 head): `0dd9d6579f5a540de566cb5a2d15b96009dee746` (full 40-hex from the run records)
- BEFORE (base): `57da104e8bbe549342012520f620c89cdf3948c4` (full 40-hex from the run records)
- BEFORE `57da104e` is an ancestor on the PR branch, **not** `main`. At measurement time
  `main` was `6bc1d7bce7c52a3918ca756a35c4e09f0a197b51`, and the PR #657 API base was
  `05e1942ea5cf83d552a81499f5bfec75841e7a39`.
- Record base: `tensor4all/strided-rs-benchmark-suite` `4a765ec19efc80cfe55fd0876e64018611f6e821`
  (branch `p414.1-657-0dd9d657-rows`).
- Probe scripts and jobs: this directory.

## Acceptance reading

f64 cases must be within 3 % of `57da104e`; f32/c32 `abs_sum` and
`squared_norm_into` are exempt only for the part from adding in f64, and waste
is not exempt. The BEFORE head `57da104e` is not `main`.

## Build configuration

- Both revisions built as baseline builds: `RUSTFLAGS=""` (no `-C target-cpu`),
  release with thin LTO and `codegen-units = 1`, `rustc 1.100.0`,
  `cargo 1.100.0`.
- BEFORE: `strided-basic` with harness feature `new-api` (`57da104e` already
  carries the five new reduction functions).
- AFTER linkA: `strided-basic` with `--features new-api`, default link.
- AFTER linkB: same source and feature, rebuilt with
  `-C llvm-args=-align-all-functions=6` so the final link places the AVX-512
  f64 `BlueAcc<false>` `SweepRun` symbol at a different address mod 64.
- `kache doctor --verify` passed (5404 entries total, 5404 valid, 0 corrupted).
- Binaries (`logs/binaries.sha256`, `logs/links.tsv`; binaries themselves are
  not committed):

| Link | Binary | SHA-256 | Symbol address | mod 64 |
|---|---|---|---:|---:|
| before | `norm_probe-before` | `b3759c994f764f03a7872db6766f67f1bb44fa95c519360971c64e71c096828f` | - | - |
| linkA | `norm_probe-after-linkA` | `c6656f352bb14b354dcf165e2abf7f4cb828b500f1c1a0c5fe567ed2b0af2709` | `0x3bd540` | 0 |
| linkB | `norm_probe-after-linkB` | `a36e6480ac65e3c127cdb69567fd4b7e0b1a646fbf7e5c1e1bc861e052c0e75a` | `0x3c17a0` | 32 |

The two AFTER binaries have different SHA-256 and different address mod 64 for
the same symbol
(`<pulp::x86::v4::V4>::vectorize::imp_fastcall::<<pulp::x86::v4::V4 as pulp::Simd>::vectorize::Impl<strided_basic::norm_reduce::SweepRun<strided_basic::norm_reduce::BlueAcc<false>, f64, strided_traits::element_op::Identity>>>`).
`check_link_series.py` is the verbatim build-time checker for this series; it
expects `slot/bin/` from the build job, which is not committed.

## Host and jobs

- Host: EVO-X2, AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz (3000 MHz).
  `freq_check` minimum `mhz_min`: 2955.965 MHz (job 10670) and 2958.296 MHz
  (job 10671), floor 2850 MHz (recorded, not a refusal).
- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB.
- 1 thread, pinned to CPU 0, watched CPUs 0-7, observer pinned to CPU 15.
- Idle checks (`limit=5.00%`): job 10669 pre/post 0.00 %; job 10670 pre/post
  0.00 %; job 10671 pre 0.00 %, post 0.33 % (worst CPU 3).
- Jobs:

| Job | Name | State | ExitCode | Start | End | RunTime | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---|---|---:|---|
| 10669 | `A-p414.1-657-0dd9d657-build` | COMPLETED | 0:0 | 2027-01-01T08:41:50+09:00 | 2027-01-01T08:50:43+09:00 | 00:08:53 | 00:45:00 | 14500 | none |
| 10670 | `A-p414.1-657-0dd9d657-cellsA` | COMPLETED | 0:0 | 2027-01-01T08:50:44+09:00 | 2027-01-01T09:02:17+09:00 | 00:11:33 | 00:30:00 | 13000 | afterok:10669 |
| 10671 | `A-p414.1-657-0dd9d657-cellsB` | COMPLETED | 0:0 | 2027-01-01T09:02:17+09:00 | 2027-01-01T09:03:19+09:00 | 00:01:02 | 00:15:00 | 11500 | afterok:10669,afterany:10670 |

Job 10669 built the three binaries and ran a dry-run cell
(`results/dryrun.job10669.tsv`, `results/dryrun.job10669.jsonl`,
`results/paths-dryrun.job10669.tsv`). Job 10670 ran the linkA cells; job 10671
ran the linkB cells.

## Protocol

- Part (a): new vs reference at AFTER only, 3 ABBA rounds per cell (6 rows per
  side per cell), 52 cells on linkA and 4 cells on linkB.
- Part (b): new reductions BEFORE vs AFTER, 3 ABBA rounds per cell (6 rows per
  side per cell), 52 cells on linkA and 4 cells on linkB.
- Part (c): existing `existing_dot/c64/4194304/axis0/row`, BEFORE vs AFTER,
  5 ABBA rounds (10 rows per side).
- `reps=11`, `min_block_ms=50`.
- Row counts: `results/threads1.job10670.tsv` has 1268 rows (52 linkA part (a)
  cells x 12 + 52 linkA part (b) cells x 12 + 20 part (c)),
  `results/linkB-threads1.job10671.tsv` has 96 rows (4 linkB cells x 12 x 2);
  `results/summary.tsv` has 56 part (a) rows, 56 part (b) rows and 1 part (c)
  row. No cells are missing.
- No dedicated A/A cell was run.

## Results summary

- Part (b) linkA (52 cells): 7 over 1.03, 6 over 1.10, 33 faster (<1.00).
  Slowest: `norm/c64/4194304/axis0/row` 5.7649x (7.277346 -> 41.953366 ms),
  `norm/f64/4194304/axis0/row` 4.9000x (4.426397 -> 21.689181 ms),
  `norm/f64/300x300/axis0/col` 4.5413x (0.093906 -> 0.426452 ms),
  `norm/f64/2048x2048/axis0/row/alltiny` 1.7325x,
  `norm/f64/2048x2048/axis0/row/onehuge` 1.4375x,
  `abs_sum/f64/2x2x16000/axis0/col` 1.1264x,
  `squared_norm_into/f64/2x2x16000/axis0/col` 1.0469x.
- Part (b) linkB (4 cells): 1 over 1.03, 1 over 1.10, 3 faster.
  `norm/f64/2048x2048/axis0/row/alltiny` is 1.6031x on linkB as well; the
  other three are faster (0.4396x, 0.3223x, 0.9258x).
- Part (b) combined (56 rows): 8 over 1.03, 7 over 1.10, 36 faster.
- Part (a) linkA (52 cells): 15 flagged + 5 expected (f32/c32 f64-accumulation
  exemption) over 1.03; 15 over 1.10; 30 faster. Slowest:
  `norm/f64/4194304/axis0/row` 4.8018x, `norm/f64/300x300/axis0/col` 3.7140x,
  `norm/c64/4194304/axis0/row` 2.2017x.
- Part (a) linkB (4 cells): 1 flagged (`alltiny` 1.5272x), 3 faster.
- Part (c): `existing_dot/c64/4194304/axis0/row` ratio 0.9801 (-1.99 %), not
  flagged, output hash matches.
- Part (a) output hashes: all f64 rows match except `norm/f64/4194304` (max rel
  err 9.328e-13) and `norm/c64/4194304` (3.848e-14); f32/c32 `abs_sum` and
  `squared_norm_into` hashes differ as expected from f64 accumulation (max rel
  err 4.469e-09 to 8.879e-05). Part (b) and (c) output hashes match on all
  rows.

The full table (every cell, all parts and links) is in [`table.md`](table.md).

## Cell table and path eligibility

Paths are computed from the layout condition in `norm_reduce.rs`
(`results/paths.job10670.tsv`, `results/paths-linkB.job10671.tsv`). Cells are
named in the harness's row-major convention.

| Cell | Parts | Links | Path |
|---|---|---|---|
| `norm/f64/16x4000/axis0/row` | a, b | linkA linkB | sweep |
| `squared_norm_into/f64/16x4000/axis0/row` | a, b | linkA linkB | sweep |
| `abs_sum/f64/16x4000/axis0/row` | a, b | linkA | sweep |
| `norm/f64/16x4000/axis0/col` | a, b | linkA | short_block |
| `squared_norm_into/f64/16x4000/axis0/col` | a, b | linkA | short_block |
| `abs_sum/f64/16x4000/axis0/col` | a, b | linkA | short_block |
| `norm/f64/4000x16/axis1/row` | a, b | linkA | short_block |
| `squared_norm_into/f64/4000x16/axis1/row` | a, b | linkA | short_block |
| `abs_sum/f64/4000x16/axis1/row` | a, b | linkA | short_block |
| `norm/f64/300x300/axis0/row` | a, b | linkA linkB | sweep |
| `norm/f64/300x300/axis0/col` | a, b | linkA | outputs |
| `squared_norm_into/f64/300x300/axis1/row` | a, b | linkA | outputs |
| `abs_sum/f64/300x300/axis1/row` | a, b | linkA | outputs |
| `squared_norm_into/f64/300x300/axis1/col` | a, b | linkA | sweep |
| `abs_sum/f64/300x300/axis1/col` | a, b | linkA | sweep |
| `norm/f64/16x2x2000/axis0/row` | a, b | linkA | outputs |
| `squared_norm_into/f64/16x2x2000/axis0/row` | a, b | linkA | outputs |
| `abs_sum/f64/16x2x2000/axis0/row` | a, b | linkA | outputs |
| `norm/f64/16x2x2000/axis0/col` | a, b | linkA | outputs |
| `squared_norm_into/f64/16x2x2000/axis0/col` | a, b | linkA | outputs |
| `norm/f64/2x2x16000/axis0/col` | a, b | linkA | outputs |
| `squared_norm_into/f64/2x2x16000/axis0/col` | a, b | linkA | outputs |
| `abs_sum/f64/2x2x16000/axis0/col` | a, b | linkA | outputs |
| `norm/f64/16x9/axis0/col` | a, b | linkA | outputs |
| `squared_norm_into/f64/16x9/axis0/col` | a, b | linkA | outputs |
| `norm/f64/16x12/axis0/col` | a, b | linkA | short_block |
| `squared_norm_into/f64/16x12/axis0/col` | a, b | linkA | short_block |
| `squared_norm_into/f64/16x31/axis0/col` | a, b | linkA | outputs |
| `squared_norm_into/f64/16x33/axis0/col` | a, b | linkA | short_block |
| `norm/f64/16x9/axis0/row` | a, b | linkA | sweep |
| `norm/f64/16x12/axis0/row` | a, b | linkA | sweep |
| `norm/f64/2048x2048/axis0/row/alltiny` | a, b | linkA linkB | sweep |
| `norm/f64/2048x2048/axis0/row/onehuge` | a, b | linkA | sweep |
| `norm/c32/16x4000/axis0/row` | a, b | linkA | sweep |
| `squared_norm_into/c32/16x4000/axis0/row` | a, b | linkA | sweep |
| `abs_sum/c32/16x4000/axis0/row` | a, b | linkA | sweep |
| `norm/c32/16x4000/axis0/col` | a, b | linkA | outputs |
| `squared_norm_into/c32/16x4000/axis0/col` | a, b | linkA | outputs |
| `abs_sum/c32/16x4000/axis0/col` | a, b | linkA | short_block |
| `squared_norm_into/c32/8x8000/axis0/col` | a, b | linkA | outputs |
| `squared_norm_into/c32/31x2064/axis0/col` | a, b | linkA | outputs |
| `norm/c32/4194304/axis0/row` | a, b | linkA | full_reduce |
| `squared_norm_into/c32/4194304/axis0/row` | a, b | linkA | full_reduce |
| `abs_sum/c32/4194304/axis0/row` | a, b | linkA | full_reduce |
| `norm/f32/100000/axis0/row` | a, b | linkA | full_reduce |
| `norm/f32/4194304/axis0/row` | a, b | linkA | full_reduce |
| `abs_sum/f32/100000/axis0/row` | a, b | linkA | full_reduce |
| `abs_sum/f32/4194304/axis0/row` | a, b | linkA | full_reduce |
| `squared_norm_into/f32/100000/axis0/row` | a, b | linkA | full_reduce |
| `squared_norm_into/f32/4194304/axis0/row` | a, b | linkA | full_reduce |
| `norm/f64/4194304/axis0/row` | a, b | linkA | full_reduce |
| `norm/c64/4194304/axis0/row` | a, b | linkA | full_reduce |
| `existing_dot/c64/4194304/axis0/row` | c | linkA | - |

linkB cells: `norm/f64/300x300/axis0/row`, `norm/f64/16x4000/axis0/row`, `squared_norm_into/f64/16x4000/axis0/row`, `norm/f64/2048x2048/axis0/row/alltiny`.

## Raw files

- `results/threads1.job10670.tsv` and `.jsonl`: all linkA part (a), (b), (c) rows.
- `results/linkB-threads1.job10671.tsv` and `.jsonl`: linkB rows.
- `results/dryrun.job10669.tsv` and `.jsonl`: build-job dry-run cell.
- `results/paths.job10670.tsv`, `results/paths-linkB.job10671.tsv`,
  `results/paths-dryrun.job10669.tsv`: path eligibility.
- `results/rows.tsv`, `results/summary.tsv`: generated by `summarize.py`;
  `table.md` is generated from `results/summary.tsv`.
- `logs/binaries.sha256`, `logs/links.tsv`, `logs/existing-cells.tsv`,
  `logs/pairs.tsv`, `logs/paths.tsv`, `logs/test-only.log`: build and listing logs.
- `slurm-10669.out`, `slurm-10670.out`, `slurm-10671.out`: Slurm job logs,
  sanitized of `/home/` paths and user names.
- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `submit.py`,
  `summarize.py`, `check_link_series.py`, `cells-a.txt`, `cells-b.txt`,
  `cells-c.txt`, `cells-linkb.txt`, `jobs.tsv`, `harness_template/`: probe
  scripts, selection files, and harness source verbatim.
