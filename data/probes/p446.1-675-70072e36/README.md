# strided-rs#675 (#672) evo2 four-input before/after rows at 70072e36 (p446.1)

Measurement for `tensor4all/strided-rs#675` (`perf/672-pack-cost-gate`, closes
`#672`) at head `70072e3654cf5ea117228ce078217a1c2d112c7b`, BEFORE
`bfd4f4421c8212a2e14bd40154015401ac4afd71` (strided-rs main, PR #675 base).

## Harness

The PR's benchmark request is the repository's own bench:
`cargo bench --profile release -p strided-multilinear --bench four_inputs`
(copy `strided-multilinear/benches/four_inputs.rs` from the candidate into the
base; public API only, it builds there). The `GATE` constant in that file is
the shape list and there is no CLI filter in `four_inputs.rs`.

`harness_template/` is a standalone probe binary (`four_inputs_probe`) that
reproduces `benches/four_inputs.rs` at `70072e36` row for row: the same
`Placed` heap placement, payload, paths/coefficients, `run`/`compile`,
`SAMPLES = 15` x `SAMPLE_TARGET = 10 ms` timing, median/q1/q3 and output
`bits` hash, for every arity row, gate row, `cubic/f32` and
`distance/{direct,composed}/f32`. It adds `--cells` row selection and per-row
CPU MHz + TSV metadata for the evo2 ABBA driver. It links
`strided-basic`/`strided-multilinear` by path and builds against both
revisions; the cell list is identical between the two binaries.

## Shapes

`GATE` at `70072e36` has **22** entries; 21 was the PR body's count, and the
new `gate-4x4x128` row is the extra one. Names are
`arity-{1,2,3}/gate-PxSxU[-wide]/{f32,f64}` with `-wide` for lane stride 16:

- `gate-1x1x128`, `gate-1x2x128` (stride 2 and `-wide`), `gate-1x4x128`,
  `gate-1x16x128`, `gate-1x64x128` (stride 2 and `-wide`), `gate-1x256x128`
- `gate-1x64x8`, `gate-1x256x8`
- `gate-4x4x128`, `gate-4x16x8`, `gate-4x16x128`
- `gate-32x32x8`, `gate-32x32x32`, `gate-32x32x128`
- `gate-32x64x4`, `gate-32x64x8`, `gate-32x64x128` (stride 2 and `-wide`)
- `gate-64x64x4`, `gate-64x64x128`

Guard rows: all other rows of `four_inputs.rs` (arity 1-5
`dense-128`/`dense-8`/`unit-lane`/`packed-128`/`splat-128`, arity 3-5
`packed-sparse`, `cubic/f32`, `distance/{direct,composed}/f32`).

Route from the PR's "Count Before You Time" table: the new path (packed
kernel) runs on every gate shape except `gate-1x64x8` and `gate-1x256x8`,
where the cost gate keeps the scalar loop (`64 -> 0` rows on the packed
kernel; those two are controls, reported apart and judged against 1.05).
`arity-3/packed-sparse` copies 3 segments instead of 192. No other row
changes route or copies.

## Short-first cells (f64, 1T)

- `arity-{1,2,3}/gate-1x1x128/f64`
- `arity-{1,2,3}/gate-4x4x128/f64`
- controls: `arity-3/gate-1x64x8/f64`, `arity-3/gate-1x256x8/f64`
  (new path not run, scalar route), `arity-3/gate-32x32x128/f64` (all
  segments named, copies unchanged)

## Gate rule and result

Rule: no case more than 3 % slower (AFTER/BEFORE) for the merge; controls
(`gate-1x64x8`, `gate-1x256x8`) are judged against 1.05; output bits must be
equal between BEFORE and AFTER.

Result: **NOT MET** on the 3 % rule. After the repeat (job 10890),
`arity-3/gate-4x4x128/f64` is **+4.66 %** (ratio 1.0466) and
`arity-2/gate-4x4x128/f64` is **+4.52 %** (ratio 1.0452), both over 3 % and
both with ratio intervals above 1. The controls are within 1.05 (both are
much faster, 0.1067 and 0.0296, because AFTER keeps the scalar route there).
All 9 measured cells are bitwise equal between BEFORE and AFTER
(`results/bitwise.job10888.tsv`, `results/bitwise-repeat-job10890.tsv`).

## First run (job 10888, 3 ABBA rounds, 6 launches per arm)

All 9 cells are bitwise equal between BEFORE and AFTER; power check passed,
median MHz 2966.4-2969.3, `freq_check` min 2958.388 MHz (floor 2850.0,
recorded, not a refusal).

| Cell | Route | BEFORE ns | AFTER ns | Ratio | Delta |
|---|---|---:|---:|---:|---:|
| `arity-1/gate-1x1x128/f64` | gate: packed kernel both | 8486.507 | 8567.145 | 1.0095 | +0.95% |
| `arity-2/gate-1x1x128/f64` | gate: packed kernel both | 11010.877 | 11074.408 | 1.0058 | +0.58% |
| `arity-3/gate-1x1x128/f64` | gate: packed kernel both | 13648.633 | 13800.147 | 1.0111 | +1.11% |
| `arity-3/gate-1x64x8/f64` | control: new path not run (scalar route) | 39532.493 | 4217.122 | 0.1067 | -89.33% |
| `arity-3/gate-1x256x8/f64` | control: new path not run (scalar route) | 142852.107 | 4228.745 | 0.0296 | -97.04% |
| `arity-1/gate-4x4x128/f64` | gate: packed kernel both | 17047.571 | 17848.666 | 1.0470 | +4.70% |
| `arity-2/gate-4x4x128/f64` | gate: packed kernel both | 28052.608 | 29318.767 | 1.0451 | +4.51% |
| `arity-3/gate-4x4x128/f64` | gate: packed kernel both | 40000.485 | 42506.055 | 1.0626 | +6.26% |
| `arity-3/gate-32x32x128/f64` | gate: packed kernel both | 298313.529 | 307581.214 | 1.0311 | +3.11% |

The two control shapes are another part of the change (the cost gate keeps
the scalar loop there, so AFTER no longer runs the packed path); their
ratios are reported apart. Five cells were over 1 % slower (four of them over
3 %): `arity-3/gate-1x1x128/f64`, all three `gate-4x4x128/f64` rows and
`arity-3/gate-32x32x128/f64`. They were repeated with 15 ABBA rounds in job
10890 (`A-p446.1-675-70072e36-repeat`).

## Repeat run (job 10890, 15 ABBA rounds, 30 launches per arm)

Same binaries and protocol as the first run. `freq_check` min 2964.600 MHz
(floor 2850.0, recorded, not a refusal); power check passed; all 5 repeated
cells bitwise equal (`results/bitwise-repeat-job10890.tsv`).

| Cell | BEFORE ns | AFTER ns | Ratio | Delta | ratio_p5-ratio_p95 |
|---|---:|---:|---:|---:|---:|
| `arity-3/gate-1x1x128/f64` | 13776.817 | 13851.868 | 1.0054 | +0.54% | 0.9658-1.0428 |
| `arity-1/gate-4x4x128/f64` | 17401.443 | 17737.334 | 1.0193 | +1.93% | 0.9520-1.1222 |
| `arity-2/gate-4x4x128/f64` | 27892.228 | 29152.737 | 1.0452 | +4.52% | 1.0114-1.0922 |
| `arity-3/gate-4x4x128/f64` | 40071.330 | 41939.642 | 1.0466 | +4.66% | 1.0137-1.0783 |
| `arity-3/gate-32x32x128/f64` | 294740.882 | 299165.279 | 1.0150 | +1.50% | 0.9817-1.0699 |

## Final table

Repeat values are used for the 5 repeated cells (30 rows per arm); the other
4 cells are from the first run (6 rows per arm). Ordered: over 3 % slower,
then 1-3 % slower, then under 1 %, with the controls apart. Ratio is
AFTER/BEFORE (>1 slower); `ratio_p5-ratio_p95` bounds the ratio from the
5th/95th percentiles of the per-arm rows.

### Over 3 % slower

| Cell | Source | BEFORE ns | AFTER ns | Ratio | Delta | ratio_p5-ratio_p95 | n before/after | hash match |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `arity-3/gate-4x4x128/f64` | repeat 10890 | 40071.330 | 41939.642 | 1.0466 | +4.66% | 1.0137-1.0783 | 30/30 | yes |
| `arity-2/gate-4x4x128/f64` | repeat 10890 | 27892.228 | 29152.737 | 1.0452 | +4.52% | 1.0114-1.0922 | 30/30 | yes |

### 1-3 % slower

| Cell | Source | BEFORE ns | AFTER ns | Ratio | Delta | ratio_p5-ratio_p95 | n before/after | hash match |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `arity-1/gate-4x4x128/f64` | repeat 10890 | 17401.443 | 17737.334 | 1.0193 | +1.93% | 0.9520-1.1222 | 30/30 | yes |
| `arity-3/gate-32x32x128/f64` | repeat 10890 | 294740.882 | 299165.279 | 1.0150 | +1.50% | 0.9817-1.0699 | 30/30 | yes |

### Under 1 %

| Cell | Source | BEFORE ns | AFTER ns | Ratio | Delta | ratio_p5-ratio_p95 | n before/after | hash match |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `arity-1/gate-1x1x128/f64` | first run 10888 | 8486.507 | 8567.145 | 1.0095 | +0.95% | 0.9849-1.0336 | 6/6 | yes |
| `arity-2/gate-1x1x128/f64` | first run 10888 | 11010.877 | 11074.408 | 1.0058 | +0.58% | 0.9835-1.0234 | 6/6 | yes |
| `arity-3/gate-1x1x128/f64` | repeat 10890 | 13776.817 | 13851.868 | 1.0054 | +0.54% | 0.9658-1.0428 | 30/30 | yes |

### Controls (judged against 1.05)

| Cell | Source | BEFORE ns | AFTER ns | Ratio | Delta | ratio_p5-ratio_p95 | n before/after | hash match |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `arity-3/gate-1x64x8/f64` | first run 10888 | 39532.493 | 4217.122 | 0.1067 | -89.33% | 0.1057-0.1074 | 6/6 | yes |
| `arity-3/gate-1x256x8/f64` | first run 10888 | 142852.107 | 4228.745 | 0.0296 | -97.04% | 0.0293-0.0300 | 6/6 | yes |

## Host, CPU MHz and nproc

- Host EVO-X2 (AMD Ryzen AI MAX+ 395), `nproc --all` = 16,
  `Cpus_allowed_list` = 0-15, governor `performance`, boost off,
  `scaling_max_freq` = 3000000 kHz.
- Power checks passed before and after every job.
- Per-job CPU MHz (across all rows of the job; `mhz_median` column):

| Job | Rows | MHz median | MHz p5 | MHz p95 | MHz min | `freq_check` min (floor 2850) |
|---:|---:|---:|---:|---:|---:|---:|
| 10888 | 108 | 2967.560 | 2964.800 | 2969.844 | 2958.388 | 2958.388 |
| 10890 | 300 | 2980.774 | 2978.213 | 2982.830 | 2964.600 | 2964.600 |

## Protocol

- Host EVO-X2, Slurm partition `perf`, `--exclusive`, 16 CPUs / 29 GB. 1T
  only: the four-input bench is serial.
- Builds: baseline `RUSTFLAGS=""` (fixed profile), release with thin LTO and
  `codegen-units = 1`, `CARGO_BUILD_JOBS=4`, `-j4`, on the evo2 build job;
  `kache doctor --verify` before building (repair if verify fails).
- Each launch: one process, `taskset -c 0` (measured CPU 0), driver/observer
  pinned to CPUs 8-15, watched CPUs 0-7. `Exec::serial()`.
- ABBA: A = BEFORE `bfd4f442`, B = AFTER `70072e36`; first run 3 ABBA rounds
  (6 launches per arm per cell), repeat 15 ABBA rounds (30 launches per arm
  per cell).
- Before every launch: 3 s idle gate on CPUs 0-7
  (`BENCHMARK_IDLE_WINDOW_SECONDS=3`, `BENCHMARK_IDLE_MAX_BUSY=0.05`); worst
  watched CPU busy 2.99 % (job 10888) and 1.33 % (job 10890), limit 5.00 %.
- Recorded per row: host, `nproc --all`, threads, `Cpus_allowed_list`,
  thread-limit env vars SET/UNSET, exact command, binary sha256, job id,
  median/q1/q3, output `bits`, CPU MHz median/p5/p95/min.
- Gate: no row more than 3 % slower (AFTER/BEFORE); controls judged against
  1.05; bits equal. A row over 1 % is repeated with more rounds; the full grid
  runs only if a row is still over 3 % after the repeat or core asks.

## Revisions and binaries

- BEFORE: `bfd4f4421c8212a2e14bd40154015401ac4afd71` (main, PR base),
  `four_inputs_probe-before`
  sha256 `f998e100950aeff85706bfb9718ed1b716a093ea5014f93352d75eb8ec737e1c`
- AFTER: `70072e3654cf5ea117228ce078217a1c2d112c7b` (PR head),
  `four_inputs_probe-after`
  sha256 `902b84f53c825c63148b51b174019036912fdcd36ff4f582ba03a583a0bdc096`
- Provenance: `logs/binaries.sha256`, `logs/revisions.tsv`.

## Jobs

| Job | Name | State | Start | End | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---:|---|
| 10887 | `A-p446.1-675-70072e36-build` | COMPLETED (BUILD_OK, 0:0) | 2027-01-02T01:58:29+09:00 | 2027-01-02T02:00:38+09:00 | 00:45:00 | 14500 | none |
| 10888 | `A-p446.1-675-70072e36-cells1t` | COMPLETED (DRIVER_OK, 0:0) | 2027-01-02T02:00:38+09:00 | 2027-01-02T02:01:32+09:00 | 00:30:00 | 13000 | afterok:10887 |
| 10890 | `A-p446.1-675-70072e36-repeat` | COMPLETED (DRIVER_OK, 0:0) | 2027-01-02T02:06:39+09:00 | 2027-01-02T02:10:26+09:00 | 00:30:00 | 13000 | none |

Submitted from the work folder `~/work/p446.1-675-70072e36` on evo2;
`jobs.tsv` is copied with the results at harvest. The first build (10883)
failed to compile the probe (`paths` formatted with `{}`); its dependent cells
job (10884) was cancelled and the probe fixed (`paths.len()`), then both were
resubmitted as 10887/10888. Job 10887 also ran the 8-cell dry-run
(`results/dryrun.job10887.tsv`, `results/bitwise-dryrun.job10887.tsv`).

## Files

- `build.py`, `driver.py`, `guard.sh`, `harvest.py`, `job.sbatch`,
  `submit.py`, `harness_template/`: probe scripts and harness source.
- `jobs.tsv`, `slurm-10883.out`, `slurm-10887.out`, `slurm-10888.out`,
  `slurm-10890.out`: job records and sanitized logs.
- `logs/`: `binaries.sha256`, `cells.tsv`, `revisions.tsv`, env files,
  `idle-gates.log`, `commands.log`, `launch-*.log`, `test-only.log`
  (sanitized: host home prefix replaced by `~/`).
- `results/`: `dryrun.job10887.tsv`, `bitwise-dryrun.job10887.tsv`,
  `threads1.job10888.tsv`, `summary.job10888.tsv`, `bitwise.job10888.tsv`,
  `threads1-repeat-job10890.tsv`, `summary-repeat-job10890.tsv`,
  `bitwise-repeat-job10890.tsv`.
- `table.md`: identical to this README.
