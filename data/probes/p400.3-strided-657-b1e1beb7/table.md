# strided-rs#657 evo2 gate rows at head b1e1beb7 (p400.3)

Re-measurement for `tensor4all/strided-rs#657` at the approved head
`b1e1beb714fe8050aecf329adc1a41bb8be4af4b` against BEFORE
`57da104e8bbe549342012520f620c89cdf3948c4` and the reference reductions
(same cells as job 10670).

## Revisions and provenance

- AFTER (PR #657 approved head): `b1e1beb714fe8050aecf329adc1a41bb8be4af4b`
- BEFORE: `57da104e8bbe549342012520f620c89cdf3948c4`
- Probe scripts and jobs: this directory, branch
  `rows/p400.3-657-b1e1beb7` (based on benchmark-suite
  `0ac29a95d8f0e0e82f1fbca1dbeb60e02c8c7285`).

## Cells

| Cell | Threads | Path |
|---|---:|---|
| `norm/f64/4194304/axis0/row` | 1 | full_reduce |
| `norm/c64/4194304/axis0/row` | 1 | full_reduce |
| `norm/f64/300x300/axis0/col` | 1 | outputs |
| `norm/f64/4194304x1/axis0/row` | 1, 4 | outputs (single-output `[N,1]` fan-out) |

All four cells were measured at 1 thread, and the `[N,1]` row was also
measured at 4 threads. No cell is missing.

## Build configuration

- Both revisions built as baseline builds: `RUSTFLAGS=""` (no `-C target-cpu`),
  release with thin LTO and `codegen-units = 1`, `rustc 1.100.0`,
  `cargo 1.100.0`.
- BEFORE: `strided-basic` with harness feature `new-api` (`57da104e` already
  carries the five new reduction functions).
- AFTER: `strided-basic` with `--features new-api`, default link.
- `kache doctor --verify` on evo2 passed (5644 entries total, 5644 valid,
  0 corrupted) before the build.

Binaries (`logs/binaries.sha256`; binaries themselves are not committed):

| Revision | Binary | SHA-256 |
|---|---|---|
| BEFORE `57da104e` | `norm_probe-before` | `1406c8893dd1d8d25a04a913a179561febe90090535166e43a0c5bb6d694c101` |
| AFTER `b1e1beb7` | `norm_probe-after` | `92e84c1c72cc92f66f62ec8f5743c5605a20cf900e24eb0e5fe7dd97a56f9903` |

## Host and jobs

- Host: EVO-X2, AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz (3000 MHz).
- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB.
- Jobs (all COMPLETED, ExitCode 0:0, from Slurm jobcomp; 2027-01-01):

| Job | Name | State | ExitCode | Start | End | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---|---:|---|
| 10721 | `A-p400.3-657-b1e1beb7-build` | COMPLETED | 0:0 | 11:45:51 | 11:51:55 | 00:30:00 | 13000 | none |
| 10722 | `A-p400.3-657-b1e1beb7-cells1t` | COMPLETED | 0:0 | 11:51:56 | 11:53:00 | 00:20:00 | 12000 | afterok:10721 |
| 10723 | `A-p400.3-657-b1e1beb7-cells4t` | COMPLETED | 0:0 | 11:53:01 | 11:53:20 | 00:15:00 | 11500 | afterok:10721,afterany:10722 |

Job 10721 built the binaries and ran a dry-run cell
(`results/dryrun.job10721.tsv`, `results/dryrun.job10721.jsonl`). Jobs 10722
and 10723 ran the measured 1-thread and 4-thread cells respectively.

Power and idle checks passed before and after both measured jobs (worst
watched CPU busy 0.00% pre and 0.00% post, limit 5.00%). `freq_check`
recorded minimum MHz 2956.094 (job 10722) and 2243.865 (job 10723; the low
tail is from the reference rows), floor 2850.0 recorded, not a refusal.

Per-job CPU frequency (MHz, over `mhz_median` of all rows in that job's
result TSV):

| Job | Kind | Threads | Rows | Median | p5 | p95 |
|---:|---|---:|---:|---:|---:|---:|
| 10721 | dryrun | 1 | 8 | 2976.466 | 2971.272 | 2980.755 |
| 10722 | cells | 1 | 96 | 2980.530 | 2976.614 | 2982.783 |
| 10723 | cells | 4 | 24 | 2963.196 | 2244.942 | 2965.060 |

For job 10723 the AFTER (candidate) rows alone have median 2963.304, p5
2961.852, p95 2964.800 MHz; the low p5 over all rows comes from the
reference rows at about 2244 MHz.

## Protocol

- Part (a): new vs reference reductions at AFTER only, 3 ABBA rounds per cell
  (A=new, B=reference, B=reference, A=new; 6 rows per side per cell).
- Part (b): new reductions BEFORE `57da104e` vs AFTER `b1e1beb7`, 3 ABBA
  rounds per cell (A=before, B=after, B=after, A=before; 6 rows per side).
- `reps=11`, `min_block_ms=50`.
- Pins: 1 thread pinned to CPU 0; 4 threads pinned to CPUs 0-3; watched CPUs
  0-7; observer pinned to CPU 15. Idle gate: 3 s pre/post check, worst watched
  CPU busy <= 5.00%.
- Gate rule: f64 cells within 3 % of `57da104e` and of the reference, i.e.
  ratio AFTER/BEFORE <= 1.03 (and new/reference <= 1.03) PASS. The f32/c32
  `abs_sum`/`squared_norm_into` f64-accumulation exemption is not applicable
  to these cells. **Result: PASS, all 10 summary rows are below 1.03 (all are
  faster than baseline/reference).**

## Results

Row counts: `results/threads1.job10722.tsv` has 96 rows (4 part (a) pairs x
12 + 4 part (b) pairs x 12), `results/threads4.job10723.tsv` has 24 rows (1
part (a) pair x 12 + 1 part (b) pair x 12), and `results/summary.tsv` has 10
rows (5 part (a), 5 part (b)). No part (c) rows exist in this probe.

Gate bands: cells slower than 3 % (ratio > 1.03): none. Cells 1-3 % slower
(1.01 <= ratio <= 1.03): none. Cells under 1 % slower (ratio < 1.01): all 10
rows, all faster (ratios 0.0655-0.3215, deltas -93.45 % to -67.85 %). Tables
below are ordered by ratio (worst/largest first) within each part.

### Reference reductions (part a, AFTER vs reference, median ns)

Ratio = new/reference; <1 is faster.

| Cell | Threads | Path | Reference median (ns) | New median (ns) | Ratio | Delta | Hash match | Max rel err |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `norm/f64/4194304/axis0/row` | 1 | full_reduce | 4716619.272728 | 1039633.887234 | 0.2204 | -77.96% | no | 9.328e-13 |
| `norm/f64/4194304x1/axis0/row` | 1 | outputs | 4744728.818182 | 1029763.108696 | 0.2170 | -78.30% | no | 9.328e-13 |
| `norm/f64/300x300/axis0/col` | 1 | outputs | 123872.279117 | 24031.591317 | 0.1940 | -80.60% | yes | 1.244e-15 |
| `norm/c64/4194304/axis0/row` | 1 | full_reduce | 18253667.166667 | 2351176.003247 | 0.1288 | -87.12% | no | 3.848e-14 |
| `norm/f64/4194304x1/axis0/row` | 4 | outputs | 4708237.545455 | 308579.493392 | 0.0655 | -93.45% | no | 9.328e-13 |

### BEFORE vs AFTER (part b, `57da104e` vs `b1e1beb7`, median ns)

Ratio = AFTER/BEFORE; <=1.03 PASS, <1 is faster.

| Cell | Threads | Path | Before median (ns) | After median (ns) | Ratio | Delta | Hash match | Max rel err |
|---|---:|---|---:|---:|---:|---:|---|---:|
| `norm/c64/4194304/axis0/row` | 1 | full_reduce | 7263536.357143 | 2335426.761905 | 0.3215 | -67.85% | no | 3.032e-14 |
| `norm/f64/4194304x1/axis0/row` | 4 | outputs | 1126817.379546 | 309239.151330 | 0.2744 | -72.56% | yes | 9.328e-13 |
| `norm/f64/300x300/axis0/col` | 1 | outputs | 92940.251397 | 23957.146064 | 0.2578 | -74.22% | yes | 1.244e-15 |
| `norm/f64/4194304x1/axis0/row` | 1 | outputs | 4428130.458333 | 1045070.593750 | 0.2360 | -76.40% | yes | 9.328e-13 |
| `norm/f64/4194304/axis0/row` | 1 | full_reduce | 4430825.958333 | 1025940.335968 | 0.2315 | -76.85% | yes | 9.328e-13 |

### Output hashes and accuracy

- Part (a): `norm/f64/300x300/axis0/col` matches the reference output hash
  (max rel err 1.244e-15). The f64 full-reduce and `[N,1]` rows differ from
  the tenferro reference in hash with max rel err 9.328e-13, and the c64 row
  differs with max rel err 3.848e-14; these are reduction-order differences
  against the reference.
- Part (b): all four f64 rows match their BEFORE output hashes (max rel err
  up to 9.328e-13). The c64 row differs from BEFORE with max rel err
  3.032e-14, consistent with the changed reduction order.

## Raw files

- `results/threads1.job10722.tsv` and `.jsonl`: all 1-thread part (a) and
  part (b) rows.
- `results/threads4.job10723.tsv` and `.jsonl`: all 4-thread part (a) and
  part (b) rows.
- `results/dryrun.job10721.tsv` and `.jsonl`: build-job dry-run rows.
- `results/paths-threads1.job10722.tsv`, `results/paths-threads4.job10723.tsv`,
  `results/paths-dryrun.job10721.tsv`: path eligibility.
- `results/rows.tsv`, `results/summary.tsv`: generated by `summarize.py`.
- `logs/binaries.sha256`, `logs/existing-cells.tsv`, `logs/pairs.tsv`,
  `logs/paths.tsv`, `logs/test-only.log`: build and listing logs.
- `slurm-10721.out`, `slurm-10722.out`, `slurm-10723.out`: Slurm job logs
  verbatim except home paths sanitized to `~`.
- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `submit.py`,
  `summarize.py`, `cells-1t.txt`, `cells-4t.txt`, `jobs.tsv`,
  `harness_template/`: probe scripts, selection files, and harness source.
