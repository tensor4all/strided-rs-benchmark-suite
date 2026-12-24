# strided-rs#590 Pre-Fix Baseline Probe on EVO-X2 (2026-12-23)

Pre-fix baseline measurement for `tensor4all/strided-rs#590` (small-tile
transposed `[n, n, B]` zip and copy acceptance rows from closed `#526`) on
`evo2` (`EVO-X2`, AMD Ryzen AI MAX+ 395, Zen 5, `nproc --all = 16`, SMT off,
governor `performance`, per-CPU `boost = 0`, `scaling_max_freq = 3000000`).

- **Library revision**: `7cf0f8cc9c1135e7c350405c91f467d86039ec31` (`tensor4all/strided-rs` `main`, pre-fix; build job `1704` verified the pinned revision and a clean tracked checkout via `git status --porcelain --untracked-files=no`, and each cell job `1706`–`1721` verified the pinned revision via `git rev-parse HEAD`)
- **Suite HEAD**: `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` (carried in every row of both tables below and in every per-cell JSON/TSV record)
- **Compiler & build**: `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `--release`, `RUSTFLAGS="-C target-cpu=znver5"`, built inside exclusive Slurm job `1704` (`perf`, 40s, `ExitCode=0:0`)
- **Isolation & Slurm allocation evidence**: One exclusive Slurm `perf` job per cell (`1706`–`1721`, 14–16s each, non-overlapping sequential execution, all `JobState=COMPLETED ExitCode=0:0`). Archived under `slurm/` (private home-directory paths redacted; see [Path Redaction](#path-redaction)):
  - `slurm/scontrol_jobs.txt`: `scontrol show job -dd` for build job `1704` and all 16 cell jobs `1706`–`1721`, confirming `Partition=perf`, `NodeList=EVO-X2`, `NumNodes=1`, `NumCPUs=16`, `CPU_IDs=0-15`, `Mem=29000M`, `OverSubscribe=NO`, `JobState=COMPLETED`, `ExitCode=0:0`.
  - `slurm/scontrol_partition_perf.txt`: `scontrol show partition perf` confirming `OverSubscribe=EXCLUSIVE` on `Nodes=EVO-X2` (`TotalCPUs=16 TotalNodes=1`).
  - `slurm/jobcomp.log`: `/var/log/slurm/jobcomp.log` completion records for `1704` and `1706`–`1721`.
  - `slurm/build.sbatch` and `slurm/run_cell.sbatch`: batch scripts executed on `evo2` (private home-directory paths redacted; both specify `#SBATCH --exclusive` and `#SBATCH --partition=perf`).
  - `logs/*.log`: Slurm stdout logs (private home-directory paths redacted; all power/idle/timing lines unmodified) confirming pre/post `performance` governor, per-CPU `boost = 0`, `scaling_max_freq = 3000000` across CPUs `0..15`, and pre/post 3-second `< 5.0%` busy idle gates on CPUs `8..15`.
- **Affinity evidence & honest gap**: `slurm/run_cell.sbatch` launches the worker under `taskset -c 8` and the idle observer under `taskset -c 0` (and `slurm/build.sbatch` launches `--verify-all` under `taskset -c 8`) inside the exclusive `CPU_IDs=0-15` allocation. **However, runtime effective affinity readback (`taskset -pc`, `numactl --show`, or `/proc/<pid>/status` `Cpus_allowed_list`) was NOT captured during execution for build job `1704` or any of the 16 cell jobs (`1706`–`1721`, i.e., all 16 cells `f64_2x2x4096` through `c64_8x8x16384`).** Capturing runtime effective affinity readback for the worker and observer would require a rerun; no readback values were synthesized retroactively.
- **Harness & calibration target vs observed block durations**: Single-cell selector derived from upstream `strided-basic/benches/small_tile_526.rs`, adding `naiveCopyT` alongside `naiveZipT`, contiguous `uninit` control, bitwise (`to_bits`) verification of all 6 strided arms before timing, and 11 timed blocks per arm with `Exec::serial()`.
  - Each arm performs a one-shot post-warmup calibration (`calibration_target_block_ms = 100`, minimum `calls = ceil(2^21 / elements)` probed once after 2 warmup calls and linearly scaled to 100 ms). **100 ms is a calibration target, not an enforced lower bound on observed block duration.**
  - Because the short initial probe ran slower than steady state on fast arms (notably contiguous `copy`), observed steady-state block durations (`calls * elements * sample_ns / 1e6`) across all 16 cells (128 cell-arms, 1408 timed blocks) span **`24.88–128.92 ms`** (`68/128` cell-arms had at least one block `< 100 ms`). The shortest median blocks are `f64_2x2x16384` `copy` (`25.14 ms`, range `24.88–48.82 ms`), `f64_4x4x4096` `copy` (`26.45 ms`, range `26.35–27.43 ms`), `c64_3x3x4096` `copy` (`62.08 ms`, range `61.92–62.15 ms`), and `c64_8x8x16384` `naiveZipT` (`72.09 ms`, range `70.88–97.36 ms`). Per-cell observed ranges are stored in `observed_block_ms` in each JSON and reproduced by `summarize.py`. Because `100 ms` is not a hard validity minimum (every block executed `>= 24.88 ms` and `>= 2.5e7` elements with tight steady-state repeatability), no cells were invalidated or re-run.
- **Frequency sampling & corrected median aggregation**: `scaling_cur_freq` was read on CPU 8 immediately after each timed block (88 active samples per cell across 8 arms × 11 reps, archived verbatim in `samples_khz`). The raw harness binary emitted the upper median (`sorted[88/2] = sorted[44]`, 0-based) into its stdout TSV line preserved verbatim in `logs/*.log`. In `results/*.json`, `results/*.tsv`, this report, and `summarize.py`, `measured_mhz.median` is corrected to the standard even-sample median `(sorted[43] + sorted[44]) / 2 / 1000.0` (e.g. `2980.5565 MHz` for `f64_4x4x4096` job `1720`, vs `2980.695 MHz` upper median in raw `logs/f64_4x4x4096.1720.log`). `summarize.py` verifies both the corrected median in `results/` and the original upper median in `logs/` (whose measurement lines are unmodified). No raw timing samples, frequency samples, arm medians, or ratios were modified.
- **Archive**: Raw per-cell JSON/TSV records (`results/`), Slurm stdout logs (`logs/`, home-directory paths redacted), Slurm allocation records and batch scripts (`slurm/`, home-directory paths redacted), and validator (`summarize.py`) are stored in this directory; the original run tree is retained on `evo2` under `<home>/work/strided590/`.

## Slurm Submission Lines

```bash
# Exclusive build job (submitted as job 1704):
sbatch --parsable --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive --time=00:10:00 \
  --job-name=strided590-build --output=<home>/work/strided590/logs/build.%j.log \
  <home>/work/strided590/build.sbatch

# Exclusive single-cell measurement jobs (submitted as jobs 1706..1721):
sbatch --parsable --dependency=afterok:1704 --partition=perf --nodes=1 --ntasks=1 --cpus-per-task=16 --mem=29000M --exclusive --time=00:05:00 \
  --job-name=strided590-<CELL> --output=<home>/work/strided590/logs/<CELL>.%j.log \
  <home>/work/strided590/run_cell.sbatch <CELL>
```

## Measured Values (ns/element, median of 11 timed blocks; 100 ms calibration target, observed 24.9–128.9 ms, `Exec::serial()`)

| Revision | Suite HEAD | Host | nproc | Measured MHz (med [min,max]) | Job | Cell | zipT | zip | naiveZipT | copyT | copy | naiveCopyT | uninitT | uninit |
|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2982.2 [2972.2,2992.0] | 1709 | `f64_2x2x4096` | 0.534 | 0.160 | 0.905 | 0.396 | 0.088 | 0.855 | 0.394 | 0.126 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2981.9 [2977.9,2993.5] | 1710 | `c64_2x2x4096` | 0.742 | 0.347 | 1.118 | 0.472 | 0.173 | 1.177 | 0.471 | 0.187 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2980.3 [2977.4,2989.5] | 1711 | `f64_2x2x16384` | 0.591 | 0.282 | 0.903 | 0.392 | 0.105 | 0.859 | 0.399 | 0.146 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2984.1 [2973.1,2987.8] | 1708 | `c64_2x2x16384` | 0.881 | 0.605 | 1.199 | 0.638 | 0.375 | 1.180 | 0.634 | 0.386 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2979.7 [2975.0,2982.8] | 1713 | `f64_3x3x4096` | 0.589 | 0.165 | 0.625 | 0.416 | 0.086 | 0.648 | 0.412 | 0.093 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2983.6 [2976.5,2985.9] | 1706 | `c64_3x3x4096` | 0.998 | 0.570 | 0.728 | 0.604 | 0.235 | 0.861 | 0.604 | 0.321 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2984.2 [2967.6,2989.1] | 1707 | `f64_3x3x16384` | 0.682 | 0.303 | 0.668 | 0.504 | 0.192 | 0.653 | 0.505 | 0.198 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2981.8 [2973.7,2989.7] | 1712 | `c64_3x3x16384` | 0.910 | 0.533 | 0.762 | 0.613 | 0.377 | 0.873 | 0.624 | 0.399 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2980.6 [2973.9,2983.2] | 1720 | `f64_4x4x4096` | 0.747 | 0.282 | 0.532 | 0.459 | 0.101 | 0.555 | 0.469 | 0.145 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2977.7 [2970.5,2979.9] | 1721 | `c64_4x4x4096` | 1.084 | 0.605 | 0.664 | 0.724 | 0.379 | 0.720 | 0.716 | 0.384 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2978.5 [2966.7,2988.5] | 1716 | `f64_4x4x16384` | 0.706 | 0.268 | 0.526 | 0.510 | 0.191 | 0.554 | 0.508 | 0.209 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2976.3 [2969.1,2982.0] | 1718 | `c64_4x4x16384` | 1.057 | 0.528 | 0.695 | 0.712 | 0.352 | 0.717 | 0.702 | 0.355 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2977.5 [2965.1,2980.8] | 1719 | `f64_8x8x4096` | 1.448 | 0.274 | 0.544 | 0.944 | 0.210 | 0.507 | 0.946 | 0.209 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2977.2 [2966.0,2987.4] | 1717 | `c64_8x8x4096` | 1.548 | 0.527 | 1.114 | 0.992 | 0.355 | 0.462 | 0.991 | 0.367 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2979.4 [2976.5,2986.3] | 1715 | `f64_8x8x16384` | 1.338 | 0.282 | 0.706 | 0.937 | 0.175 | 0.555 | 0.937 | 0.176 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2978.5 [2974.8,2986.9] | 1714 | `c64_8x8x16384` | 1.618 | 0.780 | 2.865 | 1.123 | 0.435 | 0.642 | 1.234 | 0.443 |

## Ratios (paired within each exclusive cell job; `< 1.00x` beats naive)

| Revision | Suite HEAD | Host | nproc | Measured MHz (med [min,max]) | Job | Cell | zipT/zip | zipT/naiveZipT | copyT/copy | copyT/naiveCopyT | uninitT/copy | uninitT/uninit | uninitT/naiveCopyT |
|---|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2982.2 [2972.2,2992.0] | 1709 | `f64_2x2x4096` | 3.35x | 0.59x | 4.50x | 0.46x | 4.49x | 3.12x | 0.46x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2981.9 [2977.9,2993.5] | 1710 | `c64_2x2x4096` | 2.14x | 0.66x | 2.74x | 0.40x | 2.73x | 2.51x | 0.40x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2980.3 [2977.4,2989.5] | 1711 | `f64_2x2x16384` | 2.09x | 0.65x | 3.72x | 0.46x | 3.79x | 2.74x | 0.46x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2984.1 [2973.1,2987.8] | 1708 | `c64_2x2x16384` | 1.46x | 0.73x | 1.70x | 0.54x | 1.69x | 1.64x | 0.54x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2979.7 [2975.0,2982.8] | 1713 | `f64_3x3x4096` | 3.58x | 0.94x | 4.83x | 0.64x | 4.78x | 4.42x | 0.64x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2983.6 [2976.5,2985.9] | 1706 | `c64_3x3x4096` | 1.75x | 1.37x | 2.57x | 0.70x | 2.58x | 1.88x | 0.70x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2984.2 [2967.6,2989.1] | 1707 | `f64_3x3x16384` | 2.25x | 1.02x | 2.63x | 0.77x | 2.64x | 2.55x | 0.77x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2981.8 [2973.7,2989.7] | 1712 | `c64_3x3x16384` | 1.71x | 1.19x | 1.62x | 0.70x | 1.65x | 1.56x | 0.71x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2980.6 [2973.9,2983.2] | 1720 | `f64_4x4x4096` | 2.65x | 1.40x | 4.55x | 0.83x | 4.65x | 3.23x | 0.84x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2977.7 [2970.5,2979.9] | 1721 | `c64_4x4x4096` | 1.79x | 1.63x | 1.91x | 1.01x | 1.89x | 1.86x | 0.99x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2978.5 [2966.7,2988.5] | 1716 | `f64_4x4x16384` | 2.64x | 1.34x | 2.67x | 0.92x | 2.66x | 2.43x | 0.92x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2976.3 [2969.1,2982.0] | 1718 | `c64_4x4x16384` | 2.00x | 1.52x | 2.02x | 0.99x | 1.99x | 1.98x | 0.98x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2977.5 [2965.1,2980.8] | 1719 | `f64_8x8x4096` | 5.29x | 2.66x | 4.49x | 1.86x | 4.49x | 4.52x | 1.87x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2977.2 [2966.0,2987.4] | 1717 | `c64_8x8x4096` | 2.94x | 1.39x | 2.79x | 2.15x | 2.79x | 2.70x | 2.15x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2979.4 [2976.5,2986.3] | 1715 | `f64_8x8x16384` | 4.75x | 1.90x | 5.34x | 1.69x | 5.34x | 5.32x | 1.69x |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` | EVO-X2 | 16 | 2978.5 [2974.8,2986.9] | 1714 | `c64_8x8x16384` | 2.07x | 0.56x | 2.58x | 1.75x | 2.83x | 2.79x | 1.92x |

## Summary Notes

- **vs contiguous (~2x target on `n = 2..4`, `B >= 4096`)**: `f64` exceeds 2x on every `n = 2..4` row (`zipT/zip` `2.09x–3.58x`, `copyT/copy` `2.63x–4.83x`). `c64` `zipT/zip` is within ~2x (`1.46x–2.14x`), while `copyT/copy` exceeds 2x at `B = 4096` for `n = 2` (`2.74x`) and `n = 3` (`2.57x`).
- **vs naive pointer loop (`< 1.00x` beats naive)**: `zipT` is slower than `naiveZipT` on `c64` `n = 3, 4` (`1.19x–1.63x`), `f64` `n = 4` (`1.34x–1.40x`), and `f64_3x3x16384` (`1.02x`). `copyT`/`uninitT` beat `naiveCopyT` on `n = 2, 3` (`0.40x–0.77x`), tie on `c64 n = 4` (`0.98x–1.01x`), and slightly beat naive on `f64 n = 4` (`0.83x–0.92x`).
- **`n = 8`**: `zipT` is `1.39x–2.66x` slower than `naiveZipT` on `[8,8,4096]` and `f64 [8,8,16384]`; `copyT`/`uninitT` are `1.69x–2.15x` slower than `naiveCopyT` across all `n = 8` cells.

## Path Redaction

To avoid publishing private home-directory paths, every private home-directory prefix (both absolute and tilde forms) in the archived text files was replaced consistently with the single placeholder `<home>` across the following 22 files:

- `REPORT.md`
- `logs/build.1704.log` and all 16 cell logs (`logs/*.log`)
- `slurm/build.sbatch`, `slurm/run_cell.sbatch`, `slurm/scontrol_jobs.txt`, and `slurm/jobcomp.log`

No measurement data changed: all `results/*.json` and `results/*.tsv` files, the Values and Ratios tables above, embedded stdout statistics in `logs/*.log`, sample arrays, medians, ratios, Slurm job IDs, timestamps, and durations are untouched.
