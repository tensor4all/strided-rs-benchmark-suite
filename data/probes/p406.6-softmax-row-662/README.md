# strided-rs#662 evo2 before/after rows (p406.6)

Before/after measurement of `tensor4all/strided-rs#662` (`strided-nn` f32
`softmax_row` forward at 8 threads, `inner=1, outer=1, log=0`) on `evo2`
(`EVO-X2`). The candidate revision is `after`; the `v0.19.6` baseline is
`before`.

The probe consists of two sequential Slurm runs on the same two revisions:
1. **First run (`10402`/`10403`)**: all five axis lengths (`8192`, `16384`,
   `32768`, `65536`, `100001`), 3 ABBA rounds, `RUNS=1001`, using the
   unbatched `p399.1` `softmax_extra` harness (`{:.3}` ms output, i.e., 1 us
   quantization).
2. **Batched repeat (`10457`/`10458`)**: high-resolution repeat of the two
   short-row cells that sat at the 1 us quantization step (`8192` and `32768`),
   5 ABBA rounds, `RUNS=201`, using `softmax_extra_batched` with inner call
   batching so every timed sample spans `>= 3.0 ms` (`INNER_ITERS=1000` for
   `8192`, `INNER_ITERS=200` for `32768`) and `{:.6}` ms (1 ns) output
   precision.

## Revisions and provenance

- BEFORE (`before`, v0.19.6): `e444120b872dba2a186de3bb5553e3d48f83e8ce` (full 40-hex from the run records)
- AFTER (`after`, `main` at `tensor4all/strided-rs#662` merge): `6bc1d7bce7c52a3918ca756a35c4e09f0a197b51` (full 40-hex from the run records)
- Benchmark repo head: `tensor4all/strided-rs-benchmark-suite` `c324e1fb841c377f1c0c0beb458daa5e6cf949e4`
- Toolkit commit: `tensor4all/campaign-toolkit` `d43478ef8dbc264e4b96aba78a8f2ec8c7b0c4fc` (repo pin in `requirements.txt`; this standalone probe did not invoke campaign-toolkit)
- Harnesses:
  - `harness-first/`: verbatim `p399.1` `softmax_extra` source (`Cargo.toml`, `Cargo.lock`, `src/main.rs`) used in jobs `10402`/`10403`.
  - `harness-batched/`: batched `softmax_extra` source (`Cargo.toml`, `Cargo.lock`, `src/main.rs`) adding `INNER_ITERS` batching, `black_box(&output)`, and `{:.6}` ms precision, used in jobs `10457`/`10458`.
- Executed Slurm and driver scripts: `slurm-first/` (jobs `10402`/`10403`) and `slurm-batched/` (jobs `10457`/`10458`), verbatim from the run directories.
- Binary SHA-256 checksums recorded by the build jobs:
  - Job `10402` (`first`): `softmax_extra-before` `43a697f597df1834e7a3630a7707f0f747e04b05621a5f62dff96e0a70c4d25a`, `softmax_extra-after` `fc1d4dbec6a6e527269735649369c9beaa366866eb294fe0ffe35985e2a21812`.
  - Job `10457` (`batched-repeat`): `softmax_extra-before` `b13d0b17afe628a6896192fe23df38c794499574f3d9f2dad1838eca6227cbe0`, `softmax_extra-after` `0e3448bf7aed2c82fd5140e91a46d365287083d83c7af1bb25c063092c1f77d0`.

## Host and jobs

- Host: `EVO-X2` (`evo2`), AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor `performance`, boost off (`0`), `scaling_max_freq` = `3000000` kHz. `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `cargo 1.100.0 (3acc79c0c 2026-11-05)`, `RUSTFLAGS="-C target-cpu=znver5"`, release build with thin LTO.
- Slurm partition `perf` (`--exclusive`, 8 threads pinned to CPUs `0-7`, watch CPUs `0-7`, observer pinned to CPU `15`):
  - First run: build `10402` (`00:15:00`, `nice=11500`) -> cells `10403` (`afterok:10402`, `00:10:00`, `nice=11000`); 3 ABBA rounds over 5 lengths (60 rows). Idle checks: pre `worst_busy_pct=0.33%`, post `worst_busy_pct=0.33%` (limit `5.00%`).
  - Batched repeat: build `10457` (`00:15:00`, `nice=11500`) -> cells `10458` (`afterok:10457`, `00:08:00`, `nice=10800`); 5 ABBA rounds over `8192` (`INNER_ITERS=1000`, `batch_median_ms` 3.4340–3.6916 ms) and `32768` (`INNER_ITERS=200`, `batch_median_ms` 3.0368–3.2569 ms), 40 rows, 0 steady-state allocations on all 40 rows. Idle checks: pre `worst_busy_pct=0.00%`, post `worst_busy_pct=0.33%` (limit `5.00%`).
- Frequency sampling note: during the longer batched runs (`job 10458`), single-row `8192` and `32768` execute serially on one CPU at `~2978 MHz` (`mhz_max` 2972.431–2983.157 MHz across all 40 rows), while the 7 idle CPUs in `0-7` park at the `2000 MHz` floor (`mhz_median=2000.000`).
- Raw rows: [`results/rows.tsv`](results/rows.tsv) (concatenation of `results/threads8.job10403.tsv` and `results/threads8.job10458.tsv`, 100 rows total). Verbatim per-job TSV and JSONL files are in `results/`. Slurm and guard logs are not included in the repository.

## Combined summary (8T, `softmax_row` f32 forward, `inner=1, outer=1, log=0`)

Uses the batched high-resolution repeat (`job 10458`, 10 rows per revision) for
`8192` and `32768`, and the first run (`job 10403`, 6 rows per revision) for
`16384`, `65536`, and `100001`. Ratio = `after / before` (`>1` slower).

| Axis len | Job | Harness | Rounds (rows/arm) | Before median (ns) | After median (ns) | After/before | Delta |
|---:|---:|---|---:|---:|---:|---:|---:|
| 8192 | 10458 | `softmax_extra_batched` (`INNER_ITERS=1000`, `RUNS=201`) | 5 (10) | 3448.500 | 3660.000 | 1.0613 | +6.13% |
| 16384 | 10403 | `softmax_extra` (`RUNS=1001`) | 3 (6) | 8000.000 | 8000.000 | 1.0000 | +0.00% |
| 32768 | 10458 | `softmax_extra_batched` (`INNER_ITERS=200`, `RUNS=201`) | 5 (10) | 15199.500 | 16208.500 | 1.0664 | +6.64% |
| 65536 | 10403 | `softmax_extra` (`RUNS=1001`) | 3 (6) | 28000.000 | 22000.000 | 0.7857 | -21.43% |
| 100001 | 10403 | `softmax_extra` (`RUNS=1001`) | 3 (6) | 43500.000 | 24000.000 | 0.5517 | -44.83% |

The batched repeat resolves both short-row cells cleanly above the 1 us
formatting/clock quantization step:
- `8192`: `3.449 us -> 3.660 us` (`+6.13%`, per-round ratio `1.0585`–`1.0660`,
  consistent across all 5 rounds; down from the quantized `+14.29%` in job `10403`).
- `32768`: `15.200 us -> 16.209 us` (`+6.64%`, per-round ratio `1.0652`–`1.0686`,
  confirming the `+6.67%` observed in job `10403`).
- Parallel fan-out at `65536` and `100001` yields `-21.43%` (`0.7857x`) and
  `-44.83%` (`0.5517x`).

## First run summary (job 10403, all 5 lengths, 3 ABBA rounds, `RUNS=1001`)

| Axis len | Before median (ns) | After median (ns) | After/before | Delta | Before range (ns) | After range (ns) |
|---:|---:|---:|---:|---:|---|---|
| 8192 | 3500.000 | 4000.000 | 1.1429 | +14.29% | 3000.0–4000.0 | 4000.0–4000.0 |
| 16384 | 8000.000 | 8000.000 | 1.0000 | +0.00% | 8000.0–8000.0 | 8000.0–8000.0 |
| 32768 | 15000.000 | 16000.000 | 1.0667 | +6.67% | 15000.0–15000.0 | 16000.0–16000.0 |
| 65536 | 28000.000 | 22000.000 | 0.7857 | -21.43% | 28000.0–28000.0 | 22000.0–22000.0 |
| 100001 | 43500.000 | 24000.000 | 0.5517 | -44.83% | 42000.0–44000.0 | 24000.0–24000.0 |

## Per-round rows (median of the two before/after rows in each round)

### Batched repeat: `axis_len=8192` — 8T, `INNER_ITERS=1000`, `RUNS=201` (job 10458)

| Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---|---|
| 1 | 3455.500 | 3678.000 | 1.0644 | A 3442.000, A 3469.000 | B 3664.000, B 3692.000 |
| 2 | 3442.000 | 3669.000 | 1.0660 | A 3436.000, A 3448.000 | B 3679.000, B 3659.000 |
| 3 | 3442.000 | 3658.500 | 1.0629 | A 3435.000, A 3449.000 | B 3652.000, B 3665.000 |
| 4 | 3451.500 | 3653.500 | 1.0585 | A 3451.000, A 3452.000 | B 3661.000, B 3646.000 |
| 5 | 3442.000 | 3646.500 | 1.0594 | A 3434.000, A 3450.000 | B 3647.000, B 3646.000 |

### Batched repeat: `axis_len=32768` — 8T, `INNER_ITERS=200`, `RUNS=201` (job 10458)

| Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---|---|
| 1 | 15189.500 | 16211.500 | 1.0673 | A 15184.000, A 15195.000 | B 16214.000, B 16209.000 |
| 2 | 15191.000 | 16195.500 | 1.0661 | A 15195.000, A 15187.000 | B 16191.000, B 16200.000 |
| 3 | 15203.000 | 16246.500 | 1.0686 | A 15199.000, A 15207.000 | B 16285.000, B 16208.000 |
| 4 | 15211.000 | 16202.000 | 1.0652 | A 15203.000, A 15219.000 | B 16216.000, B 16188.000 |
| 5 | 15207.000 | 16203.500 | 1.0655 | A 15214.000, A 15200.000 | B 16165.000, B 16242.000 |

### First run: all 5 lengths — 8T, `RUNS=1001` (job 10403)

| Axis len | Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---:|---|---|
| 8192 | 1 | 3000.000 | 4000.000 | 1.3333 | A 3000.000, A 3000.000 | B 4000.000, B 4000.000 |
| 8192 | 2 | 4000.000 | 4000.000 | 1.0000 | A 4000.000, A 4000.000 | B 4000.000, B 4000.000 |
| 8192 | 3 | 3500.000 | 4000.000 | 1.1429 | A 3000.000, A 4000.000 | B 4000.000, B 4000.000 |
| 16384 | 1 | 8000.000 | 8000.000 | 1.0000 | A 8000.000, A 8000.000 | B 8000.000, B 8000.000 |
| 16384 | 2 | 8000.000 | 8000.000 | 1.0000 | A 8000.000, A 8000.000 | B 8000.000, B 8000.000 |
| 16384 | 3 | 8000.000 | 8000.000 | 1.0000 | A 8000.000, A 8000.000 | B 8000.000, B 8000.000 |
| 32768 | 1 | 15000.000 | 16000.000 | 1.0667 | A 15000.000, A 15000.000 | B 16000.000, B 16000.000 |
| 32768 | 2 | 15000.000 | 16000.000 | 1.0667 | A 15000.000, A 15000.000 | B 16000.000, B 16000.000 |
| 32768 | 3 | 15000.000 | 16000.000 | 1.0667 | A 15000.000, A 15000.000 | B 16000.000, B 16000.000 |
| 65536 | 1 | 28000.000 | 22000.000 | 0.7857 | A 28000.000, A 28000.000 | B 22000.000, B 22000.000 |
| 65536 | 2 | 28000.000 | 22000.000 | 0.7857 | A 28000.000, A 28000.000 | B 22000.000, B 22000.000 |
| 65536 | 3 | 28000.000 | 22000.000 | 0.7857 | A 28000.000, A 28000.000 | B 22000.000, B 22000.000 |
| 100001 | 1 | 43000.000 | 24000.000 | 0.5581 | A 44000.000, A 42000.000 | B 24000.000, B 24000.000 |
| 100001 | 2 | 43500.000 | 24000.000 | 0.5517 | A 43000.000, A 44000.000 | B 24000.000, B 24000.000 |
| 100001 | 3 | 43500.000 | 24000.000 | 0.5517 | A 43000.000, A 44000.000 | B 24000.000, B 24000.000 |
