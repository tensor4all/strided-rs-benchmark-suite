# strided-rs#675 (#672) evo2 four-input before/after rows at 75e92429 (p448.1)

Measurement for `tensor4all/strided-rs#675` (`perf/672-pack-cost-gate`, closes
`#672`) at head `75e924297b5749faaf50f92bb917e77ed1ab9fd2`, BEFORE
`bfd4f4421c8212a2e14bd40154015401ac4afd71` (strided-rs main, PR #675 base).

Note: the brief requested head `75e92429`; after that commit the PR gained
`df02dd85` ("copy all-named packed operands with the whole-block loop") and
`88e5f698` (worklog docs), which are not part of this probe.

## Revisions and binaries

- BEFORE: `bfd4f4421c8212a2e14bd40154015401ac4afd71` (main, PR base)
- AFTER: `75e924297b5749faaf50f92bb917e77ed1ab9fd2` (requested PR head)

Binary sha256s are recorded by the build job `10911` in
`logs/binaries.sha256` and `logs/revisions.tsv` (pending at this initial
commit; filled in at harvest).

## Harness

`harness_template/` is the standalone probe binary `four_inputs_probe`
reproducing `strided-multilinear/benches/four_inputs.rs` row for row (same
`Placed` heap placement, payload, paths/coefficients, `run`/`compile`,
`SAMPLES = 15` x `SAMPLE_TARGET = 10 ms` timing, median/q1/q3 and output
`bits` hash). The bench file is unchanged between `70072e36` and `75e92429`.
It adds `--cells` row selection and per-row CPU MHz + TSV metadata for the
evo2 ABBA driver. It links `strided-basic`/`strided-multilinear` by path and
builds against both revisions.

## Short-first cells (1T, 3 ABBA rounds = 6 launches per arm)

The change touches the `gate-4x4x128` rows:

- `arity-{1,2,3}/gate-4x4x128/f64`
- `arity-{1,2,3}/gate-4x4x128/f32`

Other previously over-1 % cells:

- `arity-3/gate-1x1x128/f64`
- `arity-1/gate-1x1x128/f64`
- `arity-2/gate-1x1x128/f64`
- `arity-3/gate-32x32x128/f64`

Controls (new path not run, scalar route; judged against 1.05):

- `arity-3/gate-1x64x8/f64`
- `arity-3/gate-1x256x8/f64`

Rule: no case more than 3 % slower (AFTER/BEFORE) for the merge; controls
judged against 1.05; output bits equal between BEFORE and AFTER. A cell over
1 % is repeated with 15 ABBA rounds; the full 22-shape grid only if a row
stays over 3 % after the repeat (or core asks).

## Protocol

- Host EVO-X2, Slurm partition `perf`, `--exclusive`, 16 CPUs / 29 GB. 1T
  only: the four-input bench is serial.
- Build job `10911` (`A-p448.1-675-build`, 00:30:00, nice 13000): 4 CPUs,
  `-j4`, baseline `RUSTFLAGS=""`, release thin LTO, `codegen-units = 1`;
  `kache doctor --verify` before building (repair if verify fails).
- Measurement job `10912` (`A-p448.1-675-cells1t`, 00:30:00, nice 13000,
  afterok:10911): one process per launch, `taskset -c 0` (measured CPU 0),
  driver/observer pinned to CPUs 8-15, watched CPUs 0-7.
- Before every launch: 3 s idle gate on CPUs 0-7
  (`BENCHMARK_IDLE_WINDOW_SECONDS=3`, `BENCHMARK_IDLE_MAX_BUSY=0.05`).
- Fixed profile: governor `performance`, boost `0`, `scaling_max_freq`
  3000000 kHz, plain env; per-row CPU MHz recorded.
- ABBA: A = BEFORE `bfd4f442`, B = AFTER `75e92429`; 3 ABBA rounds
  (6 launches per arm per cell). Rows fsync'd per cell; per-job CPU MHz.
- Recorded per row: host, `nproc --all`, threads, `Cpus_allowed_list`,
  thread-limit env vars SET/UNSET, exact command, binary sha256, job id,
  median/q1/q3, output `bits`, CPU MHz median/p5/p95/min.

## Jobs

| Job | Name | State | TimeLimit | Nice | Dependency |
|---:|---|---|---|---:|---|
| 10911 | `A-p448.1-675-build` | PENDING | 00:30:00 | 13000 | none |
| 10912 | `A-p448.1-675-cells1t` | PENDING | 00:30:00 | 13000 | afterok:10911 |

A repeat job `A-p448.1-675-repeat` (15 ABBA rounds) is submitted for cells
over 1 % after job 10912 is harvested, with `afterany` if chained.

## Harvest command

After the jobs end, on evo2 in `~/work/p448.1-675-75e92429`:

```sh
python3 harvest.py --tsv results/threads1.job10912.tsv \
  --out results/summary.job10912.tsv --part ab --threads 1
```

Repeat job (if submitted, `<ID>` = repeat job id):

```sh
python3 harvest.py --tsv results/threads1-repeat-job<ID>.tsv \
  --out results/summary-repeat-job<ID>.tsv --part ab --threads 1
```

Then copy `results/`, `logs/` (sanitized), `jobs.tsv`, `slurm-*.out` into
this directory, rebuild summaries, update README.md/table.md.

## Files

- `build.py`, `driver.py`, `guard.sh`, `harvest.py`, `job.sbatch`,
  `submit.py`, `harness_template/`: probe scripts and harness source.
- `jobs.tsv`: submitted job records.
