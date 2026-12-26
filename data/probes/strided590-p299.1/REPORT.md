# p299.1 — EVO-X2 `strided-rs#590` / `strided-rs#621` probe at `main` `026c43ff`

Revision (full 40-hex):
- `main-026c43ff`: `026c43ff45cdbd164227b5f9ed72948842a8363f`

The 16 dtype/shape selections match [PR #70](../strided590-2026-12-23/REPORT.md), [PR #73](../strided590-p253.1/REPORT.md) and [PR #74](../strided590-p225.1/REPORT.md). See [jobs.tsv](jobs.tsv) and [cells.txt](cells.txt). Remote archive: `~/work/strided590/p299.1/` on evo2 (`EVO-X2`, `nproc=16`, SMT off, governor=`performance`, `boost=0`, `scaling_max_freq=3000000`).

[Build job 4308](logs/build.4308.log) built the harness with `RUSTFLAGS="-C target-cpu=znver5"` (unsetting `CARGO_ENCODED_RUSTFLAGS`) and passed `--verify-only` on all 16 cells.

Each cell runs as a separate `sbatch --exclusive` job on partition `perf` pinned to CPU 8 (L3 domain `8-15`), with observer/idle checks running on CPUs `0-7` watching CPUs `8-15` (3 s window, 5.00% busy ceiling). Every cell measures 11 repetitions (`--min-block-ms 100`) across all 8 arms (`zipT`, `zip`, `naiveZipT`, `copyT`, `copy`, `naiveCopyT`, `uninitT`, `uninit`), collecting 88 active frequency samples.

## Campaign status (as collected)

The chain `4308` → `4309` … `4324` → `4350` is still running; only the cells completed so far are reported below.

- `4308` (build): **COMPLETED** (`ExitCode=0:0`).
- `4309` (`c64_3x3x4096`): **FAILED** (`ExitCode=75:0`), `idle_check(post)` worst cpu15 `7.41%` > `5.00%`. Harness failure, not a data point; excluded from the clean table and archived below.
- `4310` (`f64_3x3x16384`): **COMPLETED** (`ExitCode=0:0`), **`CELL_OK`**; `power_check` pre/post OK; `idle_check(pre)` worst cpu14 `2.01%`, `idle_check(post)` worst cpu15 `4.33%`. Its clean row is in the table below.
- `4311` (`c64_2x2x16384`): **PENDING**, `Reason=Priority` (waiting on EVO-X2 priority, not a dependency).
- `4312`–`4324` and `4350` (repeat of `c64_3x3x4096`): **PENDING** behind `afterany` dependencies (`4312` behind `4311`, and each subsequent job behind its predecessor).

## Median ns/element — `main-026c43ff` (`026c43ff45cdbd164227b5f9ed72948842a8363f`, clean `CELL_OK` rows)

| Revision | Host | nproc | Measured MHz median [min, max] | Job | Cell | zipT | zip | naiveZipT | copyT | copy | naiveCopyT | uninitT | uninit |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `026c43ff45cdbd164227b5f9ed72948842a8363f` | EVO-X2 | 16 | 2982.950 [2970.167, 2990.530] | 4310 | `f64_3x3x16384` | 0.318193 | 0.312413 | 0.669672 | 0.206930 | 0.193942 | 0.497737 | 0.204673 | 0.200624 |

## Arm ratios — `main-026c43ff` (`026c43ff45cdbd164227b5f9ed72948842a8363f`, clean `CELL_OK` rows)

| Revision | Host | nproc | Job | Cell | zipT/zip | zipT/naiveZipT | copyT/copy | copyT/naiveCopyT | uninitT/copy | uninitT/uninit |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `026c43ff45cdbd164227b5f9ed72948842a8363f` | EVO-X2 | 16 | 4310 | `f64_3x3x16384` | 1.019 | 0.475 | 1.067 | 0.416 | 1.055 | 1.020 |

## Refused by `idle_check(post)` (exit 75, excluded from clean tables)

| Revision | Host | nproc | Measured MHz median [min, max] | Samples | Pre-idle (worst CPU, busy%) | Post-idle (worst CPU, busy%) | Status | Job | Cell |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | --- |
| `026c43ff45cdbd164227b5f9ed72948842a8363f` | EVO-X2 | 16 | 2984.965 [2977.750, 2995.038] | 88 | cpu14 0.33% | cpu15 7.41% | `idle_check(post)` refused; repeat queued as job 4350 | 4309 | `c64_3x3x4096` |
