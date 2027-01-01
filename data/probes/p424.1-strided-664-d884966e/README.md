# strided-rs#664 log-softmax VJP rows at d884966e (p424.1, evo2)

Measurement for `tensor4all/strided-rs#664` (`perf(strided-nn): L1-strip-mine
log-softmax VJP exp staging and split dispatch`, closes `#663`) at head
`d884966e7facc1dc3677616a49d56e0e1c808bfe`, BEFORE strided-rs main
`6bc1d7bce7c52a3918ca756a35c4e09f0a197b51` (the PR base). All cells are
`f64` `1024x1024` softmax-row VJP rows at 1T and 8T, matching the PR's
evo2 benchmark request.

## Revisions and binaries

- BEFORE (main, PR base): `6bc1d7bce7c52a3918ca756a35c4e09f0a197b51`
- AFTER (PR #664 head): `d884966e7facc1dc3677616a49d56e0e1c808bfe`
- Build: baseline builds with `RUSTFLAGS=""`, release with thin LTO and
  `codegen-units = 1`, `rustc 1.100.0`, `cargo 1.100.0`; `kache doctor
  --verify` passed in job 10758 (5808 entries valid, 0 corrupted).
- Binaries (`logs/binaries.sha256`, `logs/revisions.tsv`; binaries are not
  committed):

| Tag | Revision | Binary | SHA-256 |
|---|---|---|---|
| before | `6bc1d7bce7c52a3918ca756a35c4e09f0a197b51` | `softmax_vjp_probe-before` | `225ef95b3ee20b023b017a0d202b452106d861ac51b3cb966e27c72fc5e61de4` |
| after | `d884966e7facc1dc3677616a49d56e0e1c808bfe` | `softmax_vjp_probe-after` | `0b50e50c9af2a833b9037ef2e1ea5811beefb845d74b4a578ec83e6679a7c596` |

## Cells

The staged probe cell list (`logs/cells.tsv`) has 12 cells, each measured at
1T (job 10759) and 8T (job 10760), 24 cells total:

- `log_softmax/f64/1024x1024/{axis0,axis1}/{vjp,fwd_vjp}`
- `masked_log_softmax/f64/1024x1024/{axis0,axis1}/{vjp,fwd_vjp}`
- `softmax/f64/1024x1024/{axis0,axis1}/{vjp,fwd_vjp}`

The PR's local comparison table lists 10 rows per thread count (it omits the
plain `softmax` `vjp` cells); the probe staged all 12 form/axis/mode
combinations and all 12 were measured at both thread counts. No cell is
missing: `results/threads1.job10759.tsv` and
`results/threads8.job10760.tsv` each have 144 rows (12 cells x 3 rounds x 4
ABBA positions).

## Rule and result

Rule: ratio AFTER/BEFORE <= 1.03 PASS; if an initial ratio is > 1.03, repeat
that cell for 7 rounds. All 24 cells (12 at 1T, 12 at 8T) have initial ratio
<= 1.03, so no 7-round repeat was run. All 24 cells PASS. The largest ratio
is `masked_log_softmax/f64/1024x1024/axis0/fwd_vjp` at 8T, 1.0223 (+2.23 %),
which is in the 1-3 % group; every other cell is under 1 %. All cells are
bitwise equal between BEFORE and AFTER (`results/bitwise.job10759.tsv`,
`results/bitwise.job10760.tsv`), and `max_rel_err` is `0.000e0` on every row.

## Host and per-job CPU MHz

- Host EVO-X2 (AMD Ryzen AI MAX+ 395), `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz; power checks
  passed before and after every job.
- Per-job CPU MHz across all rows (`mhz_median`, `mhz_min` in the JSONL):

| Job | Kind | Rows | MHz median | MHz p5 | MHz p95 | MHz min | `freq_check` min (floor 2850) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10758 | build + dryrun | 48 | 2972.434 | 2966.289 | 2975.826 | 2962.527 | n/a (dryrun) |
| 10759 | cells 1T | 144 | 2972.974 | 2966.279 | 2975.997 | 2960.347 | 2960.347 |
| 10760 | cells 8T | 144 | 2966.113 | 2961.120 | 2973.304 | 2936.651 | 2936.651 |

## Protocol

- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB; host EVO-X2.
- Pins: 1T on CPU 0 (job 10759), 8T on CPUs 0-7 (job 10760); watched CPUs
  0-7; observer/driver pinned to CPU 15.
- Idle gate before and after each job: 3 s window, 5.00 % busy ceiling on
  watched CPUs 0-7. Worst observed: job 10758 pre 0.33 % (CPU 0), post 0.00 %
  (CPU 0); job 10759 pre 0.67 % (CPU 3), post 0.33 % (CPU 0); job 10760 pre
  0.00 % (CPU 0), post 0.00 % (CPU 0).
- ABBA, 3 rounds per cell, `reps=11`, `min_block_ms=50`; A = BEFORE
  `6bc1d7bc`, B = AFTER `d884966e`; 6 rows per arm per cell.
- Dry-run in job 10758: 1 round, `reps=5`, `min_block_ms=20`, 48 rows
  (`results/dryrun.job10758.tsv`, `results/dryrun.job10758.jsonl`).
- Ratio = AFTER / BEFORE (>1 slower); `ratio_p5-ratio_p95` bounds the ratio
  from the 5th/95th percentiles of the per-arm rows.

## Jobs

| Job | Name | State | Start | End | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---:|---|
| 10758 | `A-p424.1-664-d884966e-build` | COMPLETED (BUILD_OK, 0:0) | 2027-01-01T13:57:06 | 2027-01-01T14:01:07 | 00:45:00 | 14500 | none |
| 10759 | `A-p424.1-664-d884966e-cells1` | COMPLETED (THREADS_OK, 0:0) | 2027-01-01T14:01:08 | 2027-01-01T14:02:40 | 00:30:00 | 13000 | afterok:10758 |
| 10760 | `A-p424.1-664-d884966e-cells8` | COMPLETED (THREADS_OK, 0:0) | 2027-01-01T14:02:40 | 2027-01-01T14:04:07 | 00:30:00 | 13000 | afterok:10758,afterany:10759 |

## Full table

Ordered worst first: over 3 % slower, then 1-3 % slower, then under 1 %.
Ratio is AFTER/BEFORE (>1 slower); `ratio_p5-ratio_p95` bounds the ratio from
the 5th/95th percentiles of the per-arm rows. `n before/after` is the number
of rows per arm (6/6 for every cell).

### Over 3 % slower

None.

### 1-3 % slower

| Threads | Cell | Job | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | ratio_p5-ratio_p95 | n before/after | hash match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 8T | `masked_log_softmax/f64/1024x1024/axis0/fwd_vjp` | 10760 | 394316.560 | 403105.175 | 1.0223 | +2.23% | 0.9513-1.2711 | 6/6 | yes |

### Under 1 %

| Threads | Cell | Job | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | ratio_p5-ratio_p95 | n before/after | hash match |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 8T | `softmax/f64/1024x1024/axis0/vjp` | 10760 | 72736.508 | 73372.400 | 1.0087 | +0.87% | 0.9847-1.0289 | 6/6 | yes |
| 1T | `softmax/f64/1024x1024/axis0/vjp` | 10759 | 340806.427 | 339300.145 | 0.9956 | -0.44% | 0.9753-1.0206 | 6/6 | yes |
| 1T | `masked_log_softmax/f64/1024x1024/axis1/vjp` | 10759 | 1256481.337 | 1246376.171 | 0.9920 | -0.80% | 0.9792-0.9987 | 6/6 | yes |
| 1T | `softmax/f64/1024x1024/axis0/fwd_vjp` | 10759 | 1703465.017 | 1687675.400 | 0.9907 | -0.93% | 0.9810-1.0030 | 6/6 | yes |
| 1T | `softmax/f64/1024x1024/axis1/vjp` | 10759 | 606411.414 | 600771.428 | 0.9907 | -0.93% | 0.9743-1.0246 | 6/6 | yes |
| 1T | `masked_log_softmax/f64/1024x1024/axis0/fwd_vjp` | 10759 | 2954523.794 | 2901684.559 | 0.9821 | -1.79% | 0.9724-0.9893 | 6/6 | yes |
| 1T | `masked_log_softmax/f64/1024x1024/axis1/fwd_vjp` | 10759 | 3067540.912 | 2999378.772 | 0.9778 | -2.22% | 0.9709-0.9962 | 6/6 | yes |
| 8T | `masked_log_softmax/f64/1024x1024/axis1/vjp` | 10760 | 287557.871 | 279616.595 | 0.9724 | -2.76% | 0.8032-1.1646 | 6/6 | yes |
| 1T | `softmax/f64/1024x1024/axis1/fwd_vjp` | 10759 | 2247364.783 | 2184705.630 | 0.9721 | -2.79% | 0.9622-1.0033 | 6/6 | yes |
| 8T | `masked_log_softmax/f64/1024x1024/axis0/vjp` | 10760 | 167070.048 | 160610.879 | 0.9613 | -3.87% | 0.9346-0.9791 | 6/6 | yes |
| 8T | `softmax/f64/1024x1024/axis0/fwd_vjp` | 10760 | 297418.494 | 284373.917 | 0.9561 | -4.39% | 0.8304-1.1635 | 6/6 | yes |
| 1T | `masked_log_softmax/f64/1024x1024/axis0/vjp` | 10759 | 1334909.203 | 1270636.411 | 0.9519 | -4.81% | 0.9377-0.9730 | 6/6 | yes |
| 8T | `log_softmax/f64/1024x1024/axis0/fwd_vjp` | 10760 | 352563.600 | 333215.461 | 0.9451 | -5.49% | 0.8561-0.9710 | 6/6 | yes |
| 8T | `masked_log_softmax/f64/1024x1024/axis1/fwd_vjp` | 10760 | 865137.815 | 814908.243 | 0.9419 | -5.81% | 0.8283-1.1609 | 6/6 | yes |
| 1T | `log_softmax/f64/1024x1024/axis0/fwd_vjp` | 10759 | 2594770.900 | 2430120.905 | 0.9365 | -6.35% | 0.9183-0.9473 | 6/6 | yes |
| 1T | `log_softmax/f64/1024x1024/axis1/vjp` | 10759 | 1220005.037 | 1127775.534 | 0.9244 | -7.56% | 0.8993-0.9399 | 6/6 | yes |
| 1T | `log_softmax/f64/1024x1024/axis1/fwd_vjp` | 10759 | 3055640.676 | 2812290.722 | 0.9204 | -7.96% | 0.9112-0.9367 | 6/6 | yes |
| 1T | `log_softmax/f64/1024x1024/axis0/vjp` | 10759 | 1180994.274 | 1066930.266 | 0.9034 | -9.66% | 0.8873-0.9119 | 6/6 | yes |
| 8T | `softmax/f64/1024x1024/axis1/fwd_vjp` | 10760 | 844372.778 | 717368.655 | 0.8496 | -15.04% | 0.7903-0.9102 | 6/6 | yes |
| 8T | `log_softmax/f64/1024x1024/axis1/fwd_vjp` | 10760 | 858384.906 | 704998.394 | 0.8213 | -17.87% | 0.7080-1.0086 | 6/6 | yes |
| 8T | `log_softmax/f64/1024x1024/axis0/vjp` | 10760 | 180581.297 | 141798.115 | 0.7852 | -21.48% | 0.7346-0.9067 | 6/6 | yes |
| 8T | `softmax/f64/1024x1024/axis1/vjp` | 10760 | 423775.402 | 305436.090 | 0.7207 | -27.93% | 0.7109-0.7356 | 6/6 | yes |
| 8T | `log_softmax/f64/1024x1024/axis1/vjp` | 10760 | 365621.851 | 257946.739 | 0.7055 | -29.45% | 0.5920-0.9534 | 6/6 | yes |

## Files

- `build.py`, `driver.py`, `guard.sh`, `job.sbatch`, `submit.py`,
  `harness_template/`: probe scripts and harness source (binaries not
  committed). The staged work folder on evo2 had no README.md or harvest.py
  at harvest time; the cell list is `logs/cells.tsv`, and the summary and
  bitwise rows were produced with the repository's `harvest.py` from
  `data/probes/p436.1-671-eec452ed` (with `--part ab`).
- `jobs.tsv`, `slurm-10758.out`, `slurm-10759.out`, `slurm-10760.out`:
  job records and sanitized logs (home prefix replaced by `~/`).
- `logs/`: `binaries.sha256`, `cells.tsv`, `revisions.tsv`, `test-only.log`.
- `results/`: `dryrun.job10758.{tsv,jsonl}`,
  `threads1.job10759.{tsv,jsonl}`, `threads8.job10760.{tsv,jsonl}`,
  `summary.job10759.tsv`, `summary.job10760.tsv`,
  `bitwise.job10759.tsv`, `bitwise.job10760.tsv`.
- `table.md`: identical to this README.
