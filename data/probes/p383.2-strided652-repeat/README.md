# strided-rs#652 evo2 repeat rows for the three flagged cells (p383.2)

Repeat measurement of the three cells that were slower than 3% in the evo2
before/after probe recorded in [`p383.1-strided652`](../p383.1-strided652/README.md)
(follow-up of tensor4all/strided-rs-benchmark-suite#83; part of
`tensor4all/strided-rs#652`). The candidate revision is `after`; the pre-fix
baseline is `before`.

## Revisions and provenance

- BEFORE (`before`): `b9153f83148a34a820b2eab723e6fb9506618639` (full 40-hex from the run records)
- AFTER (`after`): `0e515421f2b2a02dc323cbd1f88f07474384e48b` (full 40-hex from the run records)
- Benchmark repo head: `tensor4all/strided-rs-benchmark-suite` `3c4e8713d2a225335f3df79311ce9b1ef110ea19` (record base, after #83)
- Harness: `harness-template/` here is byte-identical to the `harness/` committed in p383.1 (`b97436dfb38dcf60b18b2c611842d56d838dedb3`; original harness commit `8e087a5e5fd67a2dd8335294f84f3449f82d2ea2`)
- Toolkit commit: `tensor4all/campaign-toolkit` `d43478ef8dbc264e4b96aba78a8f2ec8c7b0c4fc` (repo pin in `requirements.txt`; this standalone probe did not invoke campaign-toolkit)
- `slurm/` holds the parameterized scripts executed on evo2. They are identical to the executed copies except that the default `SLOT_ROOT` was rewritten to `$WORK_ROOT/slot` to keep slot paths out of tracked files.

## Host and jobs

- Host: EVO-X2 (`evo2`), AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor `performance`, boost off, `scaling_max_freq` = 3000000 kHz. `rustc 1.100.0`, `cargo 1.100.0`, `RUSTFLAGS="-C target-cpu=znver5"`, release build with thin LTO.
- Jobs on Slurm partition `perf` (`--exclusive`, 16 CPUs, 29 GB): build+dry-run `10249`; 1T measurement `10250` (pin CPU 8, observer CPU 0, watch 8-15, cells `f32_norm_long_1048576`, `f32_norm_long_262144`); 4T measurement `10251` (pin CPUs 8-11, observer CPU 0, watch 8-15, cell `f64_norm_short_4096x1024`); 4T repeat `10261` (same script and parameters as `10251`, run unchanged).
- `10251` measured all 3 ABBA rounds but failed at its final idle check (`idle_check(post): worst_cpu=15 worst_busy_pct=7.80% limit=5.00%`, exit 75) and is excluded; its rows are archived on evo2 and superseded by `10261`.
- `10261` COMPLETED: `idle_check(post): worst_cpu=15 worst_busy_pct=2.01% limit=5.00%`, `freq_check: min_mhz=2931.190 floor=2850.0`.
- Both successful measurement jobs ran 3 rounds of ABBA (A=before, B=after), 11 reps, 100 ms minimum block.
- Raw rows: [`results/rows.tsv`](results/rows.tsv) (concatenation of `results/threads1.job10250.tsv` and `results/threads4.job10261.tsv`). Per-job TSV/JSONL and the dry-run rows are in `results/`. Slurm and guard logs are not included in the repository.

## Results for the three flagged cells (median of the 6 rows per revision; ratio = after/before, >1 slower)

| Threads | Cell | Shape (rows x axis_len) | Job | Before median (ns) | After median (ns) | After/before | Delta |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `f32_norm_long_1048576` | `1x1048576` | 10250 | 1678718.056 | 409602.971 | 0.2440 | -75.60% |
| 1 | `f32_norm_long_262144` | `1x262144` | 10250 | 429837.403 | 106389.789 | 0.2475 | -75.25% |
| 4 | `f64_norm_short_4096x1024` | `4096x1024` | 10261 | 1686744.627 | 1678794.360 | 0.9953 | -0.47% |

The two 1T long-row cells that were +4.51% and +3.82% in p383.1 are now
0.2440x and 0.2475x of before. The 4T short-row cell that was +10.55% in p383.1
is 0.9953x (within 0.5%), matching the 0.993 ratio measured by the failed
`10251` run. Output hashes are identical between before and after for all three
cells.

## Per-round rows (median of the two before/after rows in each round)

### `f32_norm_long_1048576` — 1T, `1x1048576` (job 10250)

| Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---|---|
| 1 | 1678425.410 | 409556.406 | 0.2440 | A 1683764.426, A 1673086.393 | B 410944.565, B 408168.248 |
| 2 | 1681700.803 | 409926.884 | 0.2438 | A 1686396.311, A 1677005.295 | B 411290.477, B 408563.291 |
| 3 | 1677103.433 | 408917.577 | 0.2438 | A 1680430.817, A 1673776.049 | B 407192.504, B 410642.651 |

### `f32_norm_long_262144` — 1T, `1x262144` (job 10250)

| Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---|---|
| 1 | 435233.014 | 107209.817 | 0.2463 | A 431812.212, A 438653.815 | B 107120.113, B 107299.521 |
| 2 | 427394.749 | 106329.731 | 0.2488 | A 427862.593, A 426926.905 | B 105753.737, B 106905.725 |
| 3 | 430077.891 | 105729.767 | 0.2458 | A 426167.365, A 433988.417 | B 105873.853, B 105585.682 |

### `f64_norm_short_4096x1024` — 4T, `4096x1024` (job 10261)

| Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---|---|
| 1 | 1691653.000 | 1686998.277 | 0.9972 | A 1685285.949, A 1698020.050 | B 1694513.317, B 1679483.237 |
| 2 | 1686744.627 | 1702155.358 | 1.0091 | A 1685823.898, A 1687665.356 | B 1729855.552, B 1674455.164 |
| 3 | 1702906.217 | 1675925.216 | 0.9842 | A 1724647.367, A 1681165.068 | B 1673744.949, B 1678105.483 |
