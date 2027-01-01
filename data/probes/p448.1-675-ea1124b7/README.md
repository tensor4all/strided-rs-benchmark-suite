# strided-rs#675 (#672) evo2 four-input before/after rows at ea1124b7 (p448.1)

Measurement for `tensor4all/strided-rs#675` (`perf/672-pack-cost-gate`, closes
`#672`) at head `ea1124b79c3892a0d1d9b05895c64bfb461251b6`, BEFORE
`bfd4f4421c8212a2e14bd40154015401ac4afd71` (strided-rs main, PR #675 base).

Supersedes the `75e92429` round (branch `rows/p448.1-675-75e92429`, not merged). After
`75e92429` the PR gained three commits (no force-push, fast-forward):
`df02dd85` ("copy all-named packed operands with the whole-block loop"),
`88e5f698` (worklog docs), `ea1124b7` ("iterate named-run segments as u64",
the 32-bit isize wrap fix found in review). The `75e92429` jobs `10911`
(`A-p448.1-675-build`) and `10912` (`A-p448.1-675-cells1t`) had already
COMPLETED (03:58 and 03:59) when the queue was checked at 04:07, so nothing
was cancelled; their rows are superseded and are not used for the merge.

## Revisions and binaries

- BEFORE: `bfd4f4421c8212a2e14bd40154015401ac4afd71` (main, PR base)
- AFTER: `ea1124b79c3892a0d1d9b05895c64bfb461251b6` (PR #675 head)

Binary sha256s are recorded by the build job `10923` in
`logs/binaries.sha256` and `logs/revisions.tsv` (pending at this initial
commit; filled in at harvest).

## Harness

`harness_template/` is the standalone probe binary `four_inputs_probe`
reproducing `strided-multilinear/benches/four_inputs.rs` row for row (same
`Placed` heap placement, payload, paths/coefficients, `run`/`compile`,
`SAMPLES = 15` x `SAMPLE_TARGET = 10 ms` timing, median/q1/q3 and output
`bits` hash). The bench file is unchanged between `70072e36` and `ea1124b7`.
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
- Build job `10923` (`A-p448.1-675-ea-build`, 00:30:00, nice 13000): 4 CPUs,
  `-j4`, baseline `RUSTFLAGS=""`, release thin LTO, `codegen-units = 1`;
  `kache doctor --verify` before building (repair if verify fails).
- Measurement job `10924` (`A-p448.1-675-ea-cells1t`, 00:30:00, nice 13000,
  afterok:10923): one process per launch, `taskset -c 0` (measured CPU 0),
  driver/observer pinned to CPUs 8-15, watched CPUs 0-7.
- Before every launch: 3 s idle gate on CPUs 0-7
  (`BENCHMARK_IDLE_WINDOW_SECONDS=3`, `BENCHMARK_IDLE_MAX_BUSY=0.05`).
- Fixed profile: governor `performance`, boost `0`, `scaling_max_freq`
  3000000 kHz, plain env; per-row CPU MHz recorded.
- ABBA: A = BEFORE `bfd4f442`, B = AFTER `ea1124b7`; 3 ABBA rounds
  (6 launches per arm per cell). Rows fsync'd per cell; per-job CPU MHz.
- Recorded per row: host, `nproc --all`, threads, `Cpus_allowed_list`,
  thread-limit env vars SET/UNSET, exact command, binary sha256, job id,
  median/q1/q3, output `bits`, CPU MHz median/p5/p95/min.

## Jobs

| Job | Name | State | TimeLimit | Nice | Dependency |
|---:|---|---|---|---:|---|
| 10923 | `A-p448.1-675-ea-build` | PENDING | 00:30:00 | 13000 | none |
| 10924 | `A-p448.1-675-ea-cells1t` | PENDING | 00:30:00 | 13000 | afterok:10923 |

A repeat job `A-p448.1-675-ea-repeat` (15 ABBA rounds) is submitted for cells
over 1 % after job 10924 is harvested, with `afterany` if chained.

## Harvest command

After the jobs end, on evo2 in `~/work/p448.1-675-ea1124b7`:

```sh
python3 harvest.py --tsv results/threads1.job10924.tsv \
  --out results/summary.job10924.tsv --part ab --threads 1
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
