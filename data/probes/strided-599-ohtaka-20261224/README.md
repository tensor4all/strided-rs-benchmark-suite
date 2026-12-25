# ohtaka Rome AVX2 `copy_into` A/B campaign record (`strided-rs#599`, p142.8)

## Revisions (full 40-hex)

- `7cf0f8cc9c1135e7c350405c91f467d86039ec31` — `tensor4all/strided-rs` Arm A (`#609` base; provisional AVX2 constants: `0.61` ns/run in-L2 extra, `3.0` ns/element beyond-L2 total, `0.090` base). Current `main` is `52b9bc0c36f55bd088f44e399478bdc856f62bde` (`strided-perm` unchanged).
- `6737a84f939c3ebb25950bb80b55e5a5bed713ba` — `tensor4all/strided-rs` Arm B (PR `#609` head `p770-3-rome-avx2`, provisional Rome fit constants: `1.489` ns/run in-L2 extra, `4.057` ns/element beyond-L2 total, `0.090` base). Branch does not contain `main` commits after `7cf0f8cc9c1135e7c350405c91f467d86039ec31`.
- `65fcb75dd6e132481bbdf359bbf546cb3cc4d4bb` — `tensor4all/strided-rs-benchmark-suite` `main` base for this campaign record.
- `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` — `tensor4all/strided-rs-benchmark-suite` PR `#69` (`result/amd-cpu/strided-599-evo2-2026-12-20.md`), reference for the 18 cell configs (`contiguous`, `strided` 1-element run, `transpose` × combined spans `{8, 32, 128, 4096, 16384, 65536}` KiB on `f64`).

## Driver provenance

`driver/src/main.rs` (`bench_copy_cost_599`) is reconstructed directly from the `#69` (`f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b`) documented timing loop (preallocated `f64` buffers, full destination verification before timing, warm-up, 11 timed blocks of ≥ 100 ms each, median per-call latency, post-block per-CPU MHz sampling), because `evo2:~/work/strided-599-2026-12-20/` is no longer present. No new measurement logic was invented.

## Two-stage owner specification (one `F1cpu --exclusive` job, ≤ 40 min)

All work builds offline and runs inside **one** `ohtaka` `F1cpu` allocation (`-N 1 -n 1 -c 128 --exclusive --time=00:40:00`, AMD EPYC 7702 Rome AVX2, `-C target-cpu=znver2`, boost as-is and recorded, zero compute on login node):

1. **Stage 1 (`stage1_1t`, 1T calibration):** `Exec::serial()` (`exec_kind = serial`, `exec_budget = 1`), pinned to the first CPU of Rome CCD 0 (resolved from sysfs: `node0/cpulist`, `physical_package_id` and `cache/index3/shared_cpu_list`). Measures all 18 `#69` cells on Arm A for constant calibration plus Arm B as a 1T invariance control.
2. **Stage 2 (`stage2_8t`, 8T A/B comparison):** `DispatchKind::Team` (`exec_kind = team`, `exec_budget = 8` via `Pool::builder().threads(8).build().into_team(8)` and `team.exec_mut(8)` + `reborrow()`), pinned to **1 Rome CCD** (`8 CPUs = 2 CCXs × 4 cores` in NUMA node 0, Socket 0). Runs all 18 `#69` cells on Arm A immediately followed by Arm B back-to-back on the same node and CCD (36/36 A/B cells; no trimming needed).
3. **`width_for()` recorded on every row:** Every row in `rows.tsv` records both `width_for_1t` (`Exec::serial().width_for(est, 1)`) and `width_for_8t` (`team_root.width_for(est, 1)`) directly from the linked `strided_perm` crate.

### Why `DispatchKind::Team` with `budget = 8` on 1 Rome CCD

In `strided-perm/src/copy.rs` (`7cf0f8cc9c1135e7c350405c91f467d86039ec31`, lines 127–140), the AVX2 copy-cost constants affect `copy_into` only through `exec.width_for(estimate, 1)`. Under `threadteam 0.7.1`'s `DispatchCosts::for_class(HostClass::X86_64Avx2)`:

- `DispatchKind::Team` uses the Rome-calibrated `AVX2_TEAM` row (`D(2)=1423 ns`, `D(4)=1992 ns`, `D(6)=2329 ns`, `D(8)=2738 ns`, measured on AMD EPYC 7702P).
- `DispatchKind::InPool` (`15_000 ns`) and `DispatchKind::Outside` (`40_000 ns`) both produce **0/18** width transitions at `budget = 8`.
- **`DispatchKind::Team`, `budget = 8`** is therefore the unique 8T dispatch kind that exercises a path/width change between Arm A and Arm B inside 1 Rome CCD:

| Cell (`layout-KiB`) | Span bytes | Elements | `estA` (ns) | `estB` (ns) | `width_for_1t` (A→B) | `width_for_8t` `Team(8)` (A→B) | Path changes at 8T? |
|---|---:|---:|---:|---:|---:|---:|---|
| `contiguous-8` | 8192 | 512 | 46 | 46 | `1→1` | `1→1` | no |
| `strided-8` | 8176 | 341 | 239 | 538 | `1→1` | `1→1` | no |
| `transpose-8` | 8192 | 512 | 358 | 808 | `1→1` | `1→1` | no |
| `contiguous-32` | 32768 | 2048 | 184 | 184 | `1→1` | `1→1` | no |
| `strided-32` | 32752 | 1365 | 955 | 2155 | `1→1` | `1→1` | no |
| `transpose-32` | 32768 | 2048 | 1434 | 3234 | `1→1` | `1→1` | no |
| `contiguous-128` | 131072 | 8192 | 737 | 737 | `1→1` | `1→1` | no |
| **`strided-128`** | 131056 | 5461 | 3823 | 8623 | `1→1` | **`1→7`** | **yes** |
| **`transpose-128`** | 131072 | 8192 | 5734 | 12935 | `1→1` | **`3→8`** | **yes** |
| `contiguous-4096` | 4194304 | 262144 | 23593 | 23593 | `1→1` | `8→8` | no |
| `strided-4096` | 4194280 | 174762 | 524286 | 709009 | `1→1` | `8→8` | no |
| `transpose-4096` | 4194304 | 262144 | 786432 | 1063518 | `1→1` | `8→8` | no |
| `contiguous-16384` | 16777216 | 1048576 | 94372 | 94372 | `1→1` | `8→8` | no |
| `strided-16384` | 16777192 | 699050 | 2097150 | 2836046 | `1→1` | `8→8` | no |
| `transpose-16384` | 16777216 | 1048576 | 3145728 | 4254073 | `1→1` | `8→8` | no |
| `contiguous-65536` | 67108864 | 4194304 | 377487 | 377487 | `1→1` | `8→8` | no |
| `strided-65536` | 67108840 | 2796202 | 8388606 | 11344192 | `1→1` | `8→8` | no |
| `transpose-65536` | 67108864 | 4194304 | 12582912 | 17016291 | `1→1` | `8→8` | no |

## Slurm allocation and frequency observation

- Host / queue: ISSP System B `ohtaka`, paid 1-node CPU partition `F1cpu` (`-N 1 -n 1 -c 128 --exclusive --time=00:40:00`, `nproc=128`). Note: `ohtaka` has no `F2cpu` partition; `F2fat` is FAT nodes and excluded.
- Results directory on host: `~/work/strided-599-ohtaka-20261224/run-<jobid>/` (never in the worker slot directory).
- Frequency observation note: On `ohtaka` `F1cpu`, `scaling_governor`, `cpufreq/boost`, and `scaling_cur_freq` sysfs entries are `missing`. The driver samples `/proc/cpuinfo` `cpu MHz` on the active pinned CPU set before timing and immediately after each of the 11 timed blocks.

## Job history and status

- `3279588` (`F1cpu`, `c18u02n1`): **FAILED** after 19 s, no rows. The CPU-pinning step stopped before either arm was built: ohtaka's `python3` is 3.6, which rejects `subprocess.check_output(..., text=True)`, and the node's `lscpu` does not give the cache columns the script parsed.
- The attempt reported a load average of `25.96 / 29.90 / 14.66` despite `--exclusive`. The cause is not known.
- `3280482` (`F1cpu`, `c18u05n1`, `--select-only`, script at `d7a9db1f1dec0986de1c1e4b9341982c070fe972`): COMPLETED, exit 0, 18 s. Chose CPU `0` (1T) and CPUs `0-7` (8T); `index3/shared_cpu_list` is `0-3` and `4-7`; `cpu_set_check=OK`. Load at job start was `41.29 / 49.40 / 37.53` with one runnable task.
- `3280488` (`F1cpu`, `c18u04n3`, measurement, script at `d7a9db1f1dec0986de1c1e4b9341982c070fe972`): **COMPLETED**, exit `0:0`, elapsed `00:06:22` (`2026-12-25T11:13:38`–`11:20:00` JST). **72/72 rows** recorded (36 `stage1_1t` + 36 `stage2_8t`, 0 missing). Copied verbatim from `ohtaka:~/work/strided-599-ohtaka-20261224/run-3280488/rows.tsv` (SHA-256 `1e05539d2172e0dcac9fa0c0684636d8d379540e0cb0c9101a4f82bd9f9a30ff`).

## Job 3280488 results

- **Hardware / environment**: `c18u04n3` (`F1cpu`, exclusive), 2× AMD EPYC 7702 64-Core Processor, SMT off, `nproc=128`, `-C target-cpu=znver2`, `rustc 1.99.1 (58cf8f9c3 2026-10-13)`, `boost_state=missing` / `governor=missing` (not exposed on `ohtaka`). Post-build load gate settled from `load1=22.15` to `0.93` before Stage 1 timing.
- **Arms**:
  - `arm-a` (base `0.61` / `3.0`): `7cf0f8cc9c1135e7c350405c91f467d86039ec31` (`strided-perm` identical to `main` `52b9bc0c36f55bd088f44e399478bdc856f62bde`)
  - `arm-b` (PR `#609` head `p770-3-rome-avx2`, `1.489` / `4.057`): `6737a84f939c3ebb25950bb80b55e5a5bed713ba`
- **Stage 1 (`stage1_1t`, 1T serial, CPU `0`) Arm A fit** (fixed AVX2 base `0.090` ns/elem): `shared` `in_l2_extra=0.667207`, `beyond_l2_total=1.680772` (`strided`: `0.717870`/`0.932572`; `transpose`: `0.616544`/`2.428972`).
- **Stage 2 (`stage2_8t`, 8T `Team(8)`, CPUs `0-7`) outcome**: `arm-b` widens dispatch on exactly two cells — **`strided-128`** (`w8` `1→7`, `B/A = 1.2619`) and **`transpose-128`** (`w8` `3→8`, `B/A = 1.3081`) — **both regressions**.

| Cell (`layout-KiB`) | `w8` (A→B) | A `ns/elem` | B `ns/elem` | `B/A` | A MHz (`bef/aft/med`) | B MHz (`bef/aft/med`) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `contiguous-8` | `1→1` | 0.356684 | 0.347391 | 0.9739 | 1996.3/1996.3/1996.3 | 1996.3/1996.3/1996.3 |
| `strided-8` | `1→1` | 1.387970 | 1.410111 | 1.0160 | 1996.3/1996.3/1996.3 | 1996.3/1996.3/1996.3 |
| `transpose-8` | `1→1` | 1.078927 | 1.117051 | 1.0353 | 1996.3/1996.3/1996.3 | 1996.3/1996.3/1996.3 |
| `contiguous-32` | `1→1` | 0.200266 | 0.191429 | 0.9559 | 1996.3/1996.3/1996.3 | 1996.3/1996.3/1996.3 |
| `strided-32` | `1→1` | 0.639093 | 0.639037 | 0.9999 | 1996.3/1996.3/1996.3 | 1996.3/1996.3/1996.3 |
| `transpose-32` | `1→1` | 0.585457 | 0.591640 | 1.0106 | 1996.3/1996.3/1996.3 | 1996.3/1996.3/1996.3 |
| `contiguous-128` | `1→1` | 0.175373 | 0.171455 | 0.9777 | 1996.3/1996.3/1996.3 | 1996.3/1996.3/1996.3 |
| **`strided-128`** | **`1→7`** | 0.429346 | 0.541780 | **1.2619** | 1996.3/1996.3/1996.3 | 1996.3/3342.2/3342.3 |
| **`transpose-128`** | **`3→8`** | 0.402960 | 0.527094 | **1.3081** | 1996.3/1996.3/1996.3 | 1996.3/3341.2/3341.0 |
| `contiguous-4096` | `8→8` | 0.030512 | 0.031417 | 1.0297 | 1996.3/3333.1/3327.0 | 3340.0/3332.2/3332.5 |
| `strided-4096` | `8→8` | 0.094818 | 0.093667 | 0.9879 | 3330.0/3337.4/3337.3 | 3332.9/3335.7/3336.0 |
| `transpose-4096` | `8→8` | 0.264407 | 0.254621 | 0.9630 | 3340.4/3340.7/3339.9 | 3335.8/3337.6/3337.6 |
| `contiguous-16384` | `8→8` | 0.035532 | 0.034313 | 0.9657 | 3337.9/3337.3/3336.4 | 3340.7/3337.0/3338.4 |
| `strided-16384` | `8→8` | 0.083609 | 0.082457 | 0.9862 | 3333.2/3332.7/3332.9 | 3339.2/3340.3/3339.5 |
| `transpose-16384` | `8→8` | 0.344312 | 0.345423 | 1.0032 | 3340.5/3340.3/3340.3 | 3340.7/3342.7/3342.3 |
| `contiguous-65536` | `8→8` | 0.726602 | 0.724787 | 0.9975 | 3337.5/3339.9/3339.7 | 3342.4/3342.4/3341.6 |
| `strided-65536` | `8→8` | 1.001928 | 0.990863 | 0.9890 | 3337.6/3341.7/3341.3 | 3341.3/3341.4/3341.4 |
| `transpose-65536` | `8→8` | 0.983329 | 0.975389 | 0.9919 | 3338.6/3340.2/3340.6 | 3337.1/3342.8/3342.3 |

These are **not verified boost-off measurements** and must not be compared with verified boost-off rows. Boost and governor are both recorded as `missing` because ohtaka does not expose their sysfs entries. On the two regression cells, the median sampled frequency was about 3342 MHz for Arm B versus 1996 MHz for Arm A.

## CPU selection check and load gate

- `./submit.sh --select-only` does a `sbatch --test-only` dry run, then submits a job (≤ 5 min) that prints job facts, the selected CPU sets and the load average, without building or timing.
- Every job checks the chosen CPUs before building: package and NUMA node, `cache/index3/shared_cpu_list` forming exactly two 4-CPU groups of 8 adjacent CPUs, the job's `Cpus_allowed_list`, and the affinity `taskset` actually applies. A mismatch stops the job.
- After both builds and before the first timed arm, the job waits up to 600 s for the 1-minute load to drop below `1.0`. If it does not, the job prints the busiest processes and exits with status 3 without timing. Later arms are not gated, because the load then includes the previous arm.

## Files

- `driver/Cargo.toml`, `driver/src/main.rs` — reconstructed `#69` `bench_copy_cost_599` driver (`strided_perm::copy_into`, `parallel` feature enabled).
- `run_ab.sbatch` — single exclusive `F1cpu` two-stage job script (`1T` calibration + `8T` 1-CCD `Team(8)` A/B comparison).
- `submit.sh` — dry-run-first submit wrapper (`sbatch --test-only` before `sbatch --parsable`).
- `rows.tsv` — 72 measured rows from job `3280488` (1 header + 36 `stage1_1t` + 36 `stage2_8t`, including per-row `active_mhz_before`, `active_mhz_after`, and 11 `block_mhz_samples`).
