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

`GATE` at `70072e36` has **22** entries (the brief says 21; the new
`gate-4x4x128` row is the extra one). Names are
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
kernel; those two are controls, reported apart). `arity-3/packed-sparse`
copies 3 segments instead of 192. No other row changes route or copies.

## Short-first cells (f64, 1T)

- `arity-{1,2,3}/gate-1x1x128/f64`
- `arity-{1,2,3}/gate-4x4x128/f64`
- controls: `arity-3/gate-1x64x8/f64`, `arity-3/gate-1x256x8/f64`
  (new path not run, scalar route), `arity-3/gate-32x32x128/f64` (all
  segments named, copies unchanged)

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
ratios are reported apart. Five cells are over 1 % slower (and four of them
over 3 %): `arity-3/gate-1x1x128/f64` and all three `gate-4x4x128/f64` rows
plus `arity-3/gate-32x32x128/f64`. They are repeated with 15 ABBA rounds in
job 10890 (`A-p446.1-675-70072e36-repeat`). The full grid runs only if a
row is still over 3 % after that repeat or core asks.

## Protocol

- Host EVO-X2 (AMD Ryzen AI MAX+ 395), Slurm partition `perf`, `--exclusive`,
  16 CPUs / 29 GB. 1T only: the four-input bench is serial.
- Builds: baseline `RUSTFLAGS=""`, release with thin LTO and
  `codegen-units = 1`, `CARGO_BUILD_JOBS=4`, `-j4`, on the evo2 build job;
  `kache doctor --verify` before building (repair if verify fails).
- Each launch: one process, `taskset -c 0` (measured CPU 0), driver/observer
  pinned to CPUs 8-15, watched CPUs 0-7. `Exec::serial()`.
- ABBA: A = BEFORE `bfd4f442`, B = AFTER `70072e36`; 3 rounds = 6 launches per
  arm per job (more rounds on repeat).
- Before every launch: 3 s idle gate on CPUs 0-7
  (`BENCHMARK_IDLE_WINDOW_SECONDS=3`, `BENCHMARK_IDLE_MAX_BUSY=0.05`).
- Recorded per row: host, `nproc --all`, threads, `Cpus_allowed_list`,
  thread-limit env vars SET/UNSET, exact command, binary sha256, job id,
  median/q1/q3, output `bits`, CPU MHz median/p5/p95/min.
- Gate: no row more than 3 % slower (AFTER/BEFORE); bits equal. A row over
  1 % is repeated with more rounds; the full grid only if a row is over 3 %
  after the repeat or core asks.

## Revisions

- BEFORE: `bfd4f4421c8212a2e14bd40154015401ac4afd71` (main, PR base)
- AFTER: `70072e3654cf5ea117228ce078217a1c2d112c7b` (PR head)
- Binary sha256 and revisions: `logs/binaries.sha256`, `logs/revisions.tsv`
  (once the build job has run).

## Jobs

| Job | Name | TimeLimit | Nice | Dependency |
|---:|---|---|---:|---|
| 10887 | `A-p446.1-675-70072e36-build` | 00:45:00 | 14500 | none |
| 10888 | `A-p446.1-675-70072e36-cells1t` | 00:30:00 | 13000 | afterok:10887 |
| 10890 | `A-p446.1-675-70072e36-repeat` | 00:30:00 | 13000 | none |

Submitted from the work folder `~/work/p446.1-675-70072e36` on evo2;
`jobs.tsv` is copied with the results at harvest. The first build (10883)
failed to compile the probe (`paths` formatted with `{}`); its dependent cells
job (10884) was cancelled and the probe fixed (`paths.len()`), then both were
resubmitted as 10887/10888.

## Files

- `build.py`, `driver.py`, `guard.sh`, `harvest.py`, `job.sbatch`,
  `submit.py`, `harness_template/`: probe scripts and harness source.
- `logs/`, `results/`: copied at harvest.
