# strided-rs#671 (#666) evo2 four-input rows at eec452ed (p436.1)

Measurement for `tensor4all/strided-rs#671` (four-input operations on the
default-on lane path, closes `#666`) at head
`eec452ed9ecfe9a18c61d42ebfc424a36b10c5ba`, BEFORE strided-rs main at build
time (`d6a342ef139df8344d6fa24e82c9b9a56310942b`, resolved from the staged
bundle in the build job).

The four-input bench is serial (`Everything is serial` in
`strided-multilinear/benches/four_inputs.rs`), and the PR's Count Before You
Time table is one pinned core, so the measurement is 1 thread only.

These rows are diagnostic: the host was the quiet evo2 `perf` allocation with
the usual idle, power and frequency checks, and the repeat run exists because
the first run's `packed-sparse/f32` control exceeded 1.05; both
`packed-sparse/{f32,f64}` control cells were repeated together in job 10846.

## Gate result (initial 3-round run): NOT PASSED (control `packed-sparse/f32` above 1.05)

Owner criteria: target ratio 0.80 or better, upper end of the interval below
1, no control above 1.05, bitwise same as the scalar loop.

- Target ratio <= 0.80: **met** on all 12 non-control cells (ratios 0.0402 to
  0.4906). Their ratio intervals (p5/p95 arm bounds) are all below 1.
- Bitwise same as the scalar loop: **met** on all 14 cells. BEFORE main's
  four-input operations take the scalar loop, so BEFORE's hash is the
  scalar-loop reference; AFTER's hash equals it on every cell
  (`results/bitwise.tsv`).
- No control above 1.05: **not met** on `arity-4/packed-sparse/f32`, the
  gated scalar control, at ratio **1.0635** (+6.35%, interval
  1.0135-1.0884). Every AFTER sample is above every BEFORE sample
  (BEFORE 17999.9-18840.3 ns, AFTER 19076.0-19706.6 ns). The f64 control is
  1.0306 (+3.06%, interval 0.9718-1.0715), within 1.05.

The remaining 12 non-control cells are all 51 %-96 % faster than BEFORE.

Final status after the repeat run: the 12 non-control cells are 0.0402-0.4906
with ratio intervals below 1, both controls are <= 1.05, and all cells are
bitwise identical to the scalar loop, so the gate criteria are met.

## Repeat run of the two control cells (job 10846)

Repeat job `A-p436.1-671-eec452ed-repeat` (10846), 15 ABBA rounds per cell
(30 rows per arm per cell), same binaries and protocol as the initial run:

| Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | ratio_p5-ratio_p95 | hash match |
|---|---:|---:|---:|---:|---:|---|
| `arity-4/packed-sparse/f32` (control) | 18510.884 | 19158.042 | 1.0350 | +3.50% | 0.9726-1.0965 | yes |
| `arity-4/packed-sparse/f64` (control) | 22700.066 | 23490.498 | 1.0348 | +3.48% | 0.9803-1.0965 | yes |

Both control ratios are <= 1.05 in the repeat. Bitwise hashes match BEFORE
and AFTER on both cells (`results/bitwise-repeat.tsv`), and `max_rel_err` is
`0.000e0` on every row. Host EVO-X2, power check passed, median MHz 2979.147
(f32) and 2978.449 (f64), `freq_check` min 2975.143 MHz (floor 2850.0,
recorded, not a refusal). Job state COMPLETED, exit code 0:0, start
2027-01-01T21:14:01+09:00, end 2027-01-01T21:15:13+09:00.

## Cells

Exact names and sizes from `strided-multilinear/benches/four_inputs.rs` at
`eec452ed`:

- `cubic/f32` (367 terms, `NODES=128`, `CHANNELS=128`)
- `distance/direct/f32` (86 paths, `EDGES=128*46=5888`)
- `arity-4/dense-128/{f32,f64}` (u=128, 32 paths, 16 segments, batch 64)
- `arity-4/dense-8/{f32,f64}` (u=8, 32 paths)
- `arity-4/unit-lane/{f32,f64}` (u=1, 32 paths)
- `arity-4/splat-128/{f32,f64}` (u=128, 32 paths, input 0 splat)
- `arity-4/packed-128/{f32,f64}` (u=128, lane step 2, 32 paths)
- `arity-4/packed-sparse/{f32,f64}` (u=128, 64 segments, lane step 2,
  1 path; the gated scalar control)

`logs/cells.tsv` prints `segments=16` in the `dims` label for every arity-4
cell because the harness formats the global `SEGMENTS` constant; the
`packed-sparse` measurement itself uses 64 segments as in the bench
(`Input { segments: 64, ... }`).

## Revisions and provenance

- BEFORE (main at build time):
  `d6a342ef139df8344d6fa24e82c9b9a56310942b`
- AFTER (`strided-rs#671` / `#666` head):
  `eec452ed9ecfe9a18c61d42ebfc424a36b10c5ba`
- Record base: `tensor4all/strided-rs-benchmark-suite`
  `e7c55ecb2e697f7922f2efa927e4af67fd74db99`
- Probe branch: `probe/p436.1-671-eec452ed-rows`
- Probe scripts, harness source and jobs: this directory.

## Build configuration

- Both revisions built from source as baseline builds: `RUSTFLAGS=""` (no
  `-C target-cpu`), release with thin LTO and `codegen-units = 1`,
  `rustc 1.100.0`, `cargo 1.100.0`.
- `kache doctor --verify` passed in job 10833 (5981 entries total, 5981 valid,
  0 corrupted; 10357 blobs, 0 orphaned, 0 missing, 0 checksum failures; store
  size 17.5 GiB).
- Binaries (`logs/binaries.sha256`, `logs/revisions.tsv`; binaries themselves
  are not committed):

| Tag | Revision | Binary | SHA-256 |
|---|---|---|---|
| before | `d6a342ef139df8344d6fa24e82c9b9a56310942b` | `four_inputs_probe-before` | `438515fb9bf987737725760adf9b95313ebe4cd0c451a4d5139451b101b8f6e2` |
| after | `eec452ed9ecfe9a18c61d42ebfc424a36b10c5ba` | `four_inputs_probe-after` | `0070a5a3cdfe6cbaf760bdbe0ad8bac2a2558e94ec457294f3f817b9aa955f36` |

## Host and jobs

- Host: EVO-X2, AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor
  `performance`, boost off, `scaling_max_freq` = 3000000 kHz (3000 MHz).
- `freq_check` minimum `mhz_min` (floor 2850 MHz, recorded, not a refusal):
  2960.828 MHz (job 10834).
- Slurm partition `perf`, `--exclusive`, 16 CPUs, 29 GB.
- Pins: 1 thread on CPU 0, watched CPUs 0-7, observer pinned to CPUs 8-15.
- Jobs (from `jobs.tsv` and the job logs; the accounting DB is disabled, so
  end times are the log/result write times):

| Job | Name | State | Start | End | TimeLimit | Nice | Dependency |
|---:|---|---|---|---|---|---:|---|
| 10833 | `A-p436.1-671-eec452ed-build` | COMPLETED (BUILD_OK) | 2027-01-01T20:03:45+09:00 | 2027-01-01T20:07:27+09:00 | 00:45:00 | 14500 | none |
| 10834 | `A-p436.1-671-eec452ed-cells1` | COMPLETED (THREADS_OK) | 2027-01-01T20:07:28+09:00 | 2027-01-01T20:09:13+09:00 | 00:30:00 | 13000 | afterok:10833 |
| 10846 | `A-p436.1-671-eec452ed-repeat` | COMPLETED (THREADS_OK, exit 0:0) | 2027-01-01T21:14:01+09:00 | 2027-01-01T21:15:13+09:00 | 00:30:00 | 13000 | none |

- Idle checks (`limit=5.00%`, worst watched CPU busy): job 10833 pre 0.00 %
  (CPU 0), post 0.33 % (CPU 3); job 10834 pre 0.00 % (CPU 0), post 0.00 %
  (CPU 0); job 10846 pre 1.34 % (CPU 3), post 0.00 % (CPU 0).
- Power checks passed before and after every job.
- Job 10833 built the two binaries and ran the dry-run cells
  (`results/dryrun.job10833.tsv`, `results/dryrun.job10833.jsonl`, 56 rows).
  Job 10834 ran the 1-thread cells (`results/threads1.job10834.tsv`,
  `results/threads1.job10834.jsonl`, 168 rows).
  Job 10846 ran the two control cells for 15 rounds (`results/threads1-repeat-job10846.tsv`,
  `results/threads1-repeat-job10846.jsonl`, 120 rows).

## Protocol and row validity

- Staged cell set (`driver.py`): all 14 cells at 1 thread.
- ABBA, 3 rounds per cell, `reps=11`, `min_block_ms=50`. Part `ab`:
  A = BEFORE (`d6a342ef`), B = AFTER (`eec452ed`). Six rows per arm per cell
  (3 rounds x 2 positions).
- Row counts: `results/dryrun.job10833.tsv` 56 rows,
  `results/threads1.job10834.tsv` 168 rows (14 cells x 12 rows). No cell is
  missing. `max_rel_err` is `0.000e0` on every row.
- Output hashes are identical within each arm and between BEFORE and AFTER on
  all 14 cells (`hash_match=yes` in `results/summary.tsv` and
  `results/bitwise.tsv`).

## Full table

Medians are per-arm medians over the six rows; ratio = AFTER / BEFORE
(>1 slower). `ratio_p5`/`ratio_p95` bound the ratio using the 5th/95th
percentiles of the per-arm rows. `>1.03` flags ratio > 1.03.

| Cell | BEFORE median (ns) | AFTER median (ns) | Ratio | Delta | ratio_p5-ratio_p95 | >1.03 | hash match |
|---|---:|---:|---:|---:|---:|---|---|
| `cubic/f32` | 10291868.100 | 697515.583 | 0.0678 | -93.22% | 0.0674-0.0682 | no | yes |
| `distance/direct/f32` | 110792185.500 | 6801111.375 | 0.0614 | -93.86% | 0.0604-0.0617 | no | yes |
| `arity-4/dense-128/f32` | 461459.282 | 51738.022 | 0.1121 | -88.79% | 0.1113-0.1132 | no | yes |
| `arity-4/dense-128/f64` | 462163.229 | 101253.139 | 0.2191 | -78.09% | 0.2160-0.2219 | no | yes |
| `arity-4/dense-8/f32` | 53842.835 | 26417.042 | 0.4906 | -50.94% | 0.4860-0.4988 | no | yes |
| `arity-4/dense-8/f64` | 50361.925 | 9662.875 | 0.1919 | -80.81% | 0.1904-0.1932 | no | yes |
| `arity-4/unit-lane/f32` | 20197.978 | 5925.047 | 0.2933 | -70.67% | 0.2907-0.3008 | no | yes |
| `arity-4/unit-lane/f64` | 20252.243 | 6005.108 | 0.2965 | -70.35% | 0.2915-0.3020 | no | yes |
| `arity-4/splat-128/f32` | 448720.823 | 18046.403 | 0.0402 | -95.98% | 0.0392-0.0418 | no | yes |
| `arity-4/splat-128/f64` | 448192.930 | 38612.057 | 0.0862 | -91.38% | 0.0841-0.0886 | no | yes |
| `arity-4/packed-128/f32` | 469137.432 | 160751.898 | 0.3427 | -65.73% | 0.3373-0.3484 | no | yes |
| `arity-4/packed-128/f64` | 482065.023 | 214579.174 | 0.4451 | -55.49% | 0.4416-0.4543 | no | yes |
| `arity-4/packed-sparse/f32` (control) | 18205.814 | 19361.105 | 1.0635 | +6.35% | 1.0135-1.0884 | yes | yes |
| `arity-4/packed-sparse/f64` (control) | 22713.360 | 23409.494 | 1.0306 | +3.06% | 0.9718-1.0715 | yes | yes |

## Files

- `build.py`, `driver.py`, `guard.sh`, `harvest.py`, `job.sbatch`,
  `submit.py`, `harness_template/`: probe scripts and harness source (binaries
  not committed).
- `jobs.tsv`, `slurm-10833.out`, `slurm-10834.out`, `slurm-10846.out`: job
  records and sanitized logs.
- `logs/`: `binaries.sha256`, `cells.tsv`, `revisions.tsv`.
- `results/`: `dryrun.job10833.{tsv,jsonl}`,
  `threads1.job10834.{tsv,jsonl}`, `threads1-repeat-job10846.{tsv,jsonl}`,
  `bitwise.tsv`, `bitwise-repeat.tsv`, `summary.tsv`, `summary-repeat.tsv`.
