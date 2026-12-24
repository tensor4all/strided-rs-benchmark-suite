# ohtaka Rome AVX2 `copy_into` A/B campaign record (`strided-rs#599`, p142.8)

## Revisions (full 40-hex)

- `7cf0f8cc9c1135e7c350405c91f467d86039ec31` — `tensor4all/strided-rs` Arm A (`#609` base; provisional AVX2 constants: `0.61` ns/run in-L2 extra, `3.0` ns/element beyond-L2 total, `0.090` base). Current `main` is `52b9bc0c36f55bd088f44e399478bdc856f62bde` (two commits ahead: `#611` in `strided-basic` and `#614` in `strided-nn`; `strided-perm` is unchanged).
- `6737a84f939c3ebb25950bb80b55e5a5bed713ba` — `tensor4all/strided-rs` Arm B (PR `#609` head `p770-3-rome-avx2`, does not contain `main` commits after `7cf0f8cc9c1135e7c350405c91f467d86039ec31`; provisional Rome fit constants: `1.489` ns/run in-L2 extra, `4.057` ns/element beyond-L2 total, `0.090` base).
- `65fcb75dd6e132481bbdf359bbf546cb3cc4d4bb` — `tensor4all/strided-rs-benchmark-suite` `main` base for this campaign record.
- `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b` — `tensor4all/strided-rs-benchmark-suite` PR `#69` (`result/amd-cpu/strided-599-evo2-2026-12-20.md`), reference for one 18-cell grid (`contiguous`, `strided` 1-element run, `transpose` × combined spans `{8, 32, 128, 4096, 16384, 65536}` KiB).
- `5f2b0ebd771aebbffd59af156e3f38de88a87c78` — `tensor4all/strided-rs-benchmark-suite` PR `#71` (`data/probes/strided-perm-costs-20261221/`), archive of ohtaka job `3270263` (`colmat-benchmark` `4eaa3e6736ecc646631b6959579268ed9c26e924` standalone untiled `probe_perm_copy`, payload sizes `{64, 256, 512 KiB, 2, 8, 32 MiB}`).

## Current status: HOLD (dry-run only; 0 jobs submitted)

Three verified mismatches/holds prevent submission until resolved:

1. **No existing `copy_into` campaign harness in this repository (and `#69` driver source is missing).** This repository has no `scripts/ohtaka/` directory and no committed `#599` `copy_into` driver. The existing `ohtaka` scripts (`~/work/strided-perm-costs-20261221/ops/real.sbatch`, `~/work/stride599-avx2/cell.bash`) invoke `colmat-benchmark@4eaa3e6736ecc646631b6959579268ed9c26e924`'s standalone untiled `probe_perm_copy` binary, which does not link `strided-rs` or call `strided_perm::copy_into` and therefore cannot compare Arm A vs Arm B constants. Meanwhile, `benchmarks/strided_benchmarks/permute/permute.rs` runs `patterns.json` (tensor permutation patterns, not `#599`'s 18 copy-cost cells), and `evo2:~/work/strided-599-2026-12-20/` referenced by PR `#69` is no longer present on `evo2`. Running the production A/B therefore requires either a backup path for the `#69` driver or explicit authorization to add the `bench_copy_cost_599` driver calling `strided_perm::copy_into`.
2. **Cell-grid mismatch across `#599` references.** Three 18-cell size definitions appear across the issue and archive:
   - PR `#69` (`result/amd-cpu/strided-599-evo2-2026-12-20.md`): combined src+dst spans `{8, 32, 128, 4096, 16384, 65536}` KiB.
   - `#599` comments `8018980267` / `8019277021`: target combined src+dst spans `{64, 256, 512 KiB, 2, 8, 32 MiB}`.
   - PR `#71` (`data/probes/strided-perm-costs-20261221/summary.tsv`, job `3270263`): one-way payload sizes `{64, 256, 512 KiB, 2, 8, 32 MiB}` (combined spans `{128 KiB, 512 KiB, 1 MiB, 4 MiB, 16 MiB, 64 MiB}` for contiguous/transpose, 1.5× larger for stride-2 `one-element-run`).
   Please confirm which 18-cell grid is the canonical 36-cell (`18 × 2` arms) matrix.
3. **Owner decision pending on `Exec` budget (token kind, pool size, CPU pinning).** Verified in `strided-perm/src/copy.rs` (`7cf0f8cc9c1135e7c350405c91f467d86039ec31`, lines 127–140): the AVX2 copy-cost constants affect `copy_into` **only** via `exec.width_for(estimate, 1)` (parallel thread width selection; there is no AVX2-vs-fallback SIMD branch gated by these constants). Under `Exec::serial()`, Arm A and Arm B execute the identical serial code path on all 18 cells, making the `#599` A/B path-change criterion void.

## Slurm allocation and dry-run verification

- Host / queue: ISSP System B `ohtaka`, paid 1-node CPU partition `F1cpu` (AMD EPYC 7702 Rome, AVX2, `nproc=128`, 2×64 cores). Note: `#599` comments mention an "F2-class CPU node", but `ohtaka` has no `F2cpu` partition (`sbatch --partition=F2cpu` fails with `Invalid partition name specified`; only `F1cpu`, `F4cpu`, `F16cpu`, `F36cpu`, `F72cpu`, `F144cpu` exist on CPU nodes, while `F2fat` is FAT nodes and excluded).
- Resource request: `sbatch -p F1cpu -N 1 -n 1 -c 128 --exclusive --time=00:40:00` (one job only; no `F2fat`; no compute on login node; boost left as-is and recorded).
- Dry-run check: `sbatch --test-only` passed on `ohtaka` (`F1cpu`, 128 CPUs, `--exclusive`, `--time=00:40:00`, dry-run estimate `Job 3279561` on `c14u18n2`; **0 jobs submitted**). Note: six older Dec 21 jobs (`3271507`–`3271512`, `s599-*`, pinned to `c14u18n4`) remain `PENDING (ReqNodeNotAvail)` in `F1cpu` and were left untouched.
- Frequency observation note: On `ohtaka` `F1cpu` (verified in PR `#71` job `3270263`), `scaling_governor`, `cpufreq/boost`, and `scaling_cur_freq` sysfs entries are unavailable (`missing`), while `/proc/cpuinfo` `cpu MHz` reports per-CPU frequencies (boosted active core ~3.19–3.34 GHz vs idle cores at 1.996 GHz base). Measuring MHz on the **active pinned CPU set** (in addition to node-wide summary) before and after each arm is therefore necessary to detect >2% per-arm clock drift.

## Proposed `Exec` budget: exact `width_for` analysis on Rome EPYC 7702

In `strided-perm/src/copy.rs` (`7cf0f8cc9c1135e7c350405c91f467d86039ec31` and `6737a84f939c3ebb25950bb80b55e5a5bed713ba`), `COPY_NS_PER_RUN_RESIDENT_AVX2` (`0.61` vs `1.489`) and `COPY_BEYOND_L2_NS_PER_RUN_AVX2` (`3.0` vs `4.057`) enter `copy_into` **only** through:

```rust
let estimate = crate::cost::serial_cost_for_layout::<T, U>(
    crate::HostClass::detect(),
    raw.dims,
    raw.dst_strides,
    raw.src_strides,
);
let width = exec.width_for(estimate, 1);
exec.limit(width)
```

Using `threadteam 0.7.4`'s `DispatchCosts::for_class(HostClass::X86_64Avx2)` (`PAYS = 3.0`, objective `D(k) + estimate / k` for `k >= 2` with `estimate >= 3 * D(k)`):

- `DispatchKind::Team` (`AVX2_TEAM`, measured on AMD EPYC 7702P): `D(2)=1423 ns`, `D(4)=1992 ns`, `D(6)=2329 ns`, `D(8)=2738 ns`, `D(12)=3558 ns`, `D(16)=4076 ns`, `D(24)=4292 ns`, `D(32)=4838 ns`, `D(48)=6402 ns`, `D(64)=9333 ns`.
- `DispatchKind::InPool` (generic AVX2 default): `15_000 ns` flat up to width `6`, linear extrapolation `15_000 * w / 6` above width `6`.
- `DispatchKind::Outside` (generic AVX2 default): `40_000 ns` flat up to width `6`, linear extrapolation `40_000 * w / 6` above width `6`.

### Exact Arm A (`0.61 / 3.0`) → Arm B (`1.489 / 4.057`) width transitions across `#69`'s 18 cells

| Cell (`layout-KiB`) | Span bytes | Elements | `estA` (ns) | `estB` (ns) | `Team(4)` | `Team(8)` | `Team(16)` | `Team(64)` | `InPool(16)` | `Outside(16)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `contiguous-8` | 8192 | 512 | 46 | 46 | 1 | 1 | 1 | 1 | 1 | 1 |
| `strided-8` | 8176 | 341 | 239 | 538 | 1 | 1 | 1 | 1 | 1 | 1 |
| `transpose-8` | 8192 | 512 | 358 | 808 | 1 | 1 | 1 | 1 | 1 | 1 |
| `contiguous-32` | 32768 | 2048 | 184 | 184 | 1 | 1 | 1 | 1 | 1 | 1 |
| `strided-32` | 32752 | 1365 | 955 | 2155 | 1 | 1 | 1 | 1 | 1 | 1 |
| `transpose-32` | 32768 | 2048 | 1434 | 3234 | 1 | 1 | 1 | 1 | 1 | 1 |
| `contiguous-128` | 131072 | 8192 | 737 | 737 | 1 | 1 | 1 | 1 | 1 | 1 |
| **`strided-128`** | 131056 | 5461 | 3823 | 8623 | **`1→4`** | **`1→7`** | **`1→7`** | **`1→7`** | 1 | 1 |
| **`transpose-128`** | 131072 | 8192 | 5734 | 12935 | **`3→4`** | **`3→8`** | **`3→8`** | **`3→8`** | 1 | 1 |
| `contiguous-4096` | 4194304 | 262144 | 23593 | 23593 | 4 | 8 | 11 | 24 | 1 | 1 |
| **`strided-4096`** | 4194280 | 174762 | 524286 | 709009 | 4 | 8 | 16 | **`53→62`** | **`14→16`** | **`9→10`** |
| **`transpose-4096`** | 4194304 | 262144 | 786432 | 1063518 | 4 | 8 | 16 | 64 | 16 | **`11→13`** |
| `contiguous-16384` | 16777216 | 1048576 | 94372 | 94372 | 4 | 8 | 16 | 32 | 6 | 1 |
| `strided-16384` | 16777192 | 699050 | 2097150 | 2836046 | 4 | 8 | 16 | 64 | 16 | 16 |
| `transpose-16384` | 16777216 | 1048576 | 3145728 | 4254073 | 4 | 8 | 16 | 64 | 16 | 16 |
| `contiguous-65536` | 67108864 | 4194304 | 377487 | 377487 | 4 | 8 | 16 | 48 | 12 | 8 |
| `strided-65536` | 67108840 | 2796202 | 8388606 | 11344192 | 4 | 8 | 16 | 64 | 16 | 16 |
| `transpose-65536` | 67108864 | 4194304 | 12582912 | 17016291 | 4 | 8 | 16 | 64 | 16 | 16 |

*(Note: `InPool(4)`, `InPool(8)`, `Outside(4)`, `Outside(8)` produce **0/18** width transitions.)*

### Rome EPYC 7702 topology and concrete recommendation

An `ohtaka` `F1cpu` node has 2× AMD EPYC 7702 (Rome, 64 cores/socket, 128 cores total):
- **1 CCX = 4 cores** sharing one **16 MiB L3 slice** (2 CCXs per 8-core CCD).
- **1 NUMA node (NPS4) = 16 cores** (2 CCDs / 4 CCXs) sharing local DRAM channels.

Key finding for the owner's decision: **on `#69`'s 18 cells, no single `(DispatchKind, budget <= 16)` triggers transitions for both constants simultaneously:**

1. **Recommended for clean single-L3 in-L2 testing (`0.61 → 1.489`): `DispatchKind::Team`, `budget = 4`, pinned to 1 Rome CCX (4 cores sharing one 16 MiB L3 slice, verified via `lscpu -e`).**
   - Flips **2/18 cells**: `strided-128` switches from **serial (`w=1`) to parallel (`w=4`)** (`estA=3823 ns < 3×1423 ns`, `estB=8623 ns >= 3×1992 ns`), and `transpose-128` shifts `w=3 → w=4`.
   - Keeps all 4 threads inside one shared L3 slice (zero cross-CCX Infinity Fabric traffic, zero cross-NUMA effects).
   - Caveat: every `>= 4 MiB` cell saturates `w=4` in both arms, so `Team(4)` does not test `3.0 → 4.057`.
2. **Alternative for single-NUMA beyond-L2 testing (`3.0 → 4.057`): `DispatchKind::Outside` (or `Team` + `Outside` as two sub-phases inside the same 40-min job if approved), `budget = 16`, pinned to 1 Rome NUMA node (16 cores, e.g. CPUs `0-15` in NUMA node 0).**
   - `Outside(16)` flips **2/18 beyond-L2 cells** (`strided-4096`: `w=9 → 10`, `transpose-4096`: `w=11 → 13`), while keeping all `<= 128 KiB` cells serial (`1 → 1`).
   - `Team(16)` flips the same 2 in-L2 cells as `Team(4)` (`strided-128`: `1 → 7`, `transpose-128`: `3 → 8`), spreading a 128 KiB copy across 2 CCXs, while still saturating all `>= 4 MiB` strided/transpose cells at `w=16`.

## Files

- `run_ab.sbatch` — single exclusive `F1cpu` job script (`-N 1 -n 1 -c 128 --exclusive --time=00:40:00`) writing results under `$HOME/work/strided-599-ohtaka-20261224/`.
- `submit.sh` — dry-run-first wrapper (`sbatch --test-only` by default; requires explicit `--submit` plus finalized driver and `Exec` parameters).
- `rows.tsv` — schema-checked placeholder row file (0/36 rows landed while on hold).
