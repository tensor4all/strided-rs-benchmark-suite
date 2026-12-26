# `ec043fe6` vs `7cf0f8c` — EVO-X2 strided-rs#621 memory-bound permutation rows

Measurement for tensor4all/strided-rs#621 (residual of #590). The candidate pin is
`ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` (the #611 merge on main); the pre-fix
baseline is `7cf0f8cc9c1135e7c350405c91f467d86039ec31` (its parent). Between the
two commits only `strided-basic` and `CHANGELOG.md` changed: `git diff --stat
7cf0f8c ec043fe6 -- strided-perm strided-view strided-kernel strided-traits` is
empty, so the measured `strided_perm::copy_into` code is identical and
candidate/baseline differences are measurement variation.

## Host and build

- Host: EVO-X2 (`evo2`), AMD Ryzen AI MAX+ 395, `nproc --all` = 16, SMT off,
  governor `performance`, boost off, `scaling_max_freq` = 3000000 kHz.
- Build: `rustc 1.100.0`, `cargo 1.100.0`, release with
  `RUSTFLAGS="-C target-cpu=znver5"` (`CARGO_ENCODED_RUSTFLAGS` unset). Both
  revisions built clean and passed `--verify-only` on all 10 cells
  ([`logs/build.4353.log`](logs/build.4353.log)).
- Threads: every row is serial (`Exec::serial()`), `threads` = 1.
- Placement: benchmark pinned to CPU 8 (L3 domain 8–15); observer and idle gate
  pinned to CPUs 0–7, watching CPUs 8–15.
- Remote archive: `~/work/p302.1-strided621/` on evo2.

## Cells

All cells are in the memory-bound regime (working set past the 1 MiB L2), listed
in [`cells.txt`](cells.txt):

- `f64_512x512_T`, `c64_512x512_T`: #466 `[512,512]` 2-D transpose, perm `[1,0]`,
  `f64` / `Complex64`.
- `f64_1024x1024_T`, `f64_2048x2048_T`: large 2-D transposes (suite permute
  patterns `transpose_2d_1024`, `transpose_2d_2048`).
- `f64_3d_256_201`, `f64_3d_256_102`: `[256,256,256]` rank-3 permutations
  `[2,0,1]` and `[1,0,2]` (suite `transpose_3d_256_201`,
  `transpose_3d_256_102`).
- `f64_6d_rotation`: `[32,32,32,32,16,16]` perm `[5,0,4,1,3,2]` (suite
  `rotation_6d_32_32_32_32_16_16`).
- `f64_20d_reverse`: 2^20 reverse (suite `reverse_20d_2`).
- `f64_24d_scattered`: 24D explicit-stride scattered-to-col-major (suite
  `tn_light_415_24d_scattered_to_colmajor`).
- `f64_24d_contiguous`: 24D contiguous same permutation (suite
  `tn_light_415_24d_contiguous_same_perm`).

## Method

Each cell has three serial arms, interleaved across 11 repetitions in rotating
order: contiguous control (`strided_perm::copy_into` on a contiguous view of the
same element count), naive pointer loop (col-major odometer copy with raw pointer
offsets), and strided/permuted (`strided_perm::copy_into` on the cell's permuted
view). Each timed block targets at least 100 ms; `scaling_cur_freq` is sampled on
CPU 8 immediately after each block (33 active samples per cell). Outputs are
bitwise-verified before timing.

One exclusive Slurm job per (revision, cell) on partition `perf` (`--exclusive`,
16 CPUs, 29 GB, 5 min). The `sbatch --test-only` dry run is in
[`logs/test-only.log`](logs/test-only.log). Build job 4353 ran first; pilot cell
job 4357 (`ec043fe6`, `f64_512x512_T`) was the first cell job in the `afterany`
chain and passed before the chain completed. Every job is chained with `afterany`
(never `afterok`); see [`jobs.tsv`](jobs.tsv) and
[`slurm/scontrol_jobs.txt`](slurm/scontrol_jobs.txt). Host gates: power check
pre/post, 3 s idle gate on CPUs 8–15 at a 5% busy ceiling pre/post, and a
2850 MHz frequency floor on the minimum of the 33 active samples.

## Median ns/element — candidate `ec043fe6` (clean rows)

| Revision | Host | nproc | Measured MHz median [min,max] | Threads | Job | Cell | shape | perm | contig ns | naive ns | strided ns | strided/naive | strided/contig |
|---|---|---:|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2987.1 [2982.8,2996.3] | 1 | 4357 | `f64_512x512_T` | `512,512` | `1,0` | 0.209158 | 6.114100 | 0.787188 | 0.1288 | 3.7636 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2987.3 [2979.4,2991.9] | 1 | 4359 | `c64_512x512_T` | `512,512` | `1,0` | 0.351681 | 5.489754 | 0.986354 | 0.1797 | 2.8047 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2982.5 [2979.1,2989.5] | 1 | 4361 | `f64_1024x1024_T` | `1024,1024` | `1,0` | 0.178559 | 6.227098 | 0.813449 | 0.1306 | 4.5556 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2984.2 [2982.5,2986.2] | 1 | 4363 | `f64_2048x2048_T` | `2048,2048` | `1,0` | 0.264357 | 6.719629 | 1.764904 | 0.2626 | 6.6762 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2984.9 [2981.1,2988.3] | 1 | 4365 | `f64_3d_256_201` | `256,256,256` | `2,0,1` | 0.315036 | 6.955644 | 2.173513 | 0.3125 | 6.8992 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2985.9 [2981.5,2988.8] | 1 | 4367 | `f64_3d_256_102` | `256,256,256` | `1,0,2` | 0.314156 | 1.597748 | 1.860421 | 1.1644 | 5.9220 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2985.7 [2983.1,2988.5] | 1 | 4369 | `f64_6d_rotation` | `32,32,32,32,16,16` | `5,0,4,1,3,2` | 0.289242 | 2.727813 | 1.432553 | 0.5252 | 4.9528 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2984.4 [2980.5,2986.4] | 1 | 4371 | `f64_20d_reverse` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0` | 0.175882 | 4.896434 | 1.622029 | 0.3313 | 9.2223 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2984.3 [2982.3,2987.0] | 1 | 4373 | `f64_24d_scattered` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `0,1,2,3,22,4,23,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21` | 0.324540 | 2.390168 | 0.699830 | 0.2928 | 2.1564 |
| `ec043fe6cc17ddce0fa8602d9e9c7be314b372b6` | EVO-X2 | 16 | 2983.2 [2976.8,2989.8] | 1 | 4375 | `f64_24d_contiguous` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `0,1,2,3,22,4,23,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21` | 0.325343 | 2.273409 | 0.465162 | 0.2046 | 1.4298 |

## Median ns/element — baseline `7cf0f8c` (clean rows)

| Revision | Host | nproc | Measured MHz median [min,max] | Threads | Job | Cell | shape | perm | contig ns | naive ns | strided ns | strided/naive | strided/contig |
|---|---|---:|---|---:|---:|---|---|---|---:|---:|---:|---:|---:|
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2982.4 [2980.1,2987.5] | 1 | 4429 | `f64_512x512_T` | `512,512` | `1,0` | 0.195258 | 6.109868 | 0.799363 | 0.1308 | 4.0939 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2984.6 [2978.5,2991.4] | 1 | 4360 | `c64_512x512_T` | `512,512` | `1,0` | 0.360976 | 5.508330 | 0.987418 | 0.1793 | 2.7354 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2981.0 [2978.6,2987.2] | 1 | 4362 | `f64_1024x1024_T` | `1024,1024` | `1,0` | 0.177083 | 6.223211 | 0.811883 | 0.1305 | 4.5848 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2985.7 [2983.5,2987.4] | 1 | 4364 | `f64_2048x2048_T` | `2048,2048` | `1,0` | 0.263214 | 6.711660 | 1.758816 | 0.2621 | 6.6821 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2986.0 [2983.4,2989.0] | 1 | 4366 | `f64_3d_256_201` | `256,256,256` | `2,0,1` | 0.312035 | 6.007198 | 2.168217 | 0.3609 | 6.9486 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2984.1 [2979.5,2988.6] | 1 | 4368 | `f64_3d_256_102` | `256,256,256` | `1,0,2` | 0.317748 | 1.465796 | 1.874846 | 1.2791 | 5.9004 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2985.2 [2981.9,2988.3] | 1 | 4370 | `f64_6d_rotation` | `32,32,32,32,16,16` | `5,0,4,1,3,2` | 0.302220 | 2.033971 | 1.434744 | 0.7054 | 4.7474 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2984.0 [2980.7,2986.0] | 1 | 4372 | `f64_20d_reverse` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0` | 0.176526 | 4.879300 | 1.572336 | 0.3222 | 8.9071 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2984.1 [2977.0,2989.3] | 1 | 4374 | `f64_24d_scattered` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `0,1,2,3,22,4,23,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21` | 0.324790 | 2.399843 | 0.704242 | 0.2935 | 2.1683 |
| `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 2982.8 [2968.5,2988.4] | 1 | 4376 | `f64_24d_contiguous` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `0,1,2,3,22,4,23,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21` | 0.325477 | 2.275416 | 0.463821 | 0.2038 | 1.4250 |

## Comparison and acceptance

| Cell | shape | perm | Threads | Host | nproc | MHz cand [min,max] | MHz base [min,max] | Jobs cand/base | strided cand | strided base | cand/base | naive | cand/naive | vs naive | vs baseline |
|---|---|---|---:|---|---:|---|---|---|---:|---:|---:|---:|---:|---|---|
| `f64_512x512_T` | `512,512` | `1,0` | 1 | EVO-X2 | 16 | 2987.1 [2982.8,2996.3] | 2982.4 [2980.1,2987.5] | 4357/4429 | 0.787188 | 0.799363 | 0.9848 | 6.114100 | 0.1288 | faster than naive (>5%) | not worse (0.9848x) |
| `c64_512x512_T` | `512,512` | `1,0` | 1 | EVO-X2 | 16 | 2987.3 [2979.4,2991.9] | 2984.6 [2978.5,2991.4] | 4359/4360 | 0.986354 | 0.987418 | 0.9989 | 5.489754 | 0.1797 | faster than naive (>5%) | not worse (0.9989x) |
| `f64_1024x1024_T` | `1024,1024` | `1,0` | 1 | EVO-X2 | 16 | 2982.5 [2979.1,2989.5] | 2981.0 [2978.6,2987.2] | 4361/4362 | 0.813449 | 0.811883 | 1.0019 | 6.227098 | 0.1306 | faster than naive (>5%) | within 5% (raw >1.0) (1.0019x) |
| `f64_2048x2048_T` | `2048,2048` | `1,0` | 1 | EVO-X2 | 16 | 2984.2 [2982.5,2986.2] | 2985.7 [2983.5,2987.4] | 4363/4364 | 1.764904 | 1.758816 | 1.0035 | 6.719629 | 0.2626 | faster than naive (>5%) | within 5% (raw >1.0) (1.0035x) |
| `f64_3d_256_201` | `256,256,256` | `2,0,1` | 1 | EVO-X2 | 16 | 2984.9 [2981.1,2988.3] | 2986.0 [2983.4,2989.0] | 4365/4366 | 2.173513 | 2.168217 | 1.0024 | 6.955644 | 0.3125 | faster than naive (>5%) | within 5% (raw >1.0) (1.0024x) |
| `f64_3d_256_102` | `256,256,256` | `1,0,2` | 1 | EVO-X2 | 16 | 2985.9 [2981.5,2988.8] | 2984.1 [2979.5,2988.6] | 4367/4368 | 1.860421 | 1.874846 | 0.9923 | 1.597748 | 1.1644 | slower than naive (>5%) | not worse (0.9923x) |
| `f64_6d_rotation` | `32,32,32,32,16,16` | `5,0,4,1,3,2` | 1 | EVO-X2 | 16 | 2985.7 [2983.1,2988.5] | 2985.2 [2981.9,2988.3] | 4369/4370 | 1.432553 | 1.434744 | 0.9985 | 2.727813 | 0.5252 | faster than naive (>5%) | not worse (0.9985x) |
| `f64_20d_reverse` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `19,18,17,16,15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0` | 1 | EVO-X2 | 16 | 2984.4 [2980.5,2986.4] | 2984.0 [2980.7,2986.0] | 4371/4372 | 1.622029 | 1.572336 | 1.0316 | 4.896434 | 0.3313 | faster than naive (>5%) | within 5% (raw >1.0) (1.0316x) |
| `f64_24d_scattered` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `0,1,2,3,22,4,23,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21` | 1 | EVO-X2 | 16 | 2984.3 [2982.3,2987.0] | 2984.1 [2977.0,2989.3] | 4373/4374 | 0.699830 | 0.704242 | 0.9937 | 2.390168 | 0.2928 | faster than naive (>5%) | not worse (0.9937x) |
| `f64_24d_contiguous` | `2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2` | `0,1,2,3,22,4,23,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21` | 1 | EVO-X2 | 16 | 2983.2 [2976.8,2989.8] | 2982.8 [2968.5,2988.4] | 4375/4376 | 0.465162 | 0.463821 | 1.0029 | 2.273409 | 0.2046 | faster than naive (>5%) | within 5% (raw >1.0) (1.0029x) |

## Refused rows (excluded from clean tables; repeated once)

| Tag | Revision | Host | nproc | Threads | Job | Cell | Status | pre-idle | post-idle | freq min MHz |
|---|---|---|---:|---:|---:|---|---|---|---:|---:|
| 7cf0f8c | `7cf0f8cc9c1135e7c350405c91f467d86039ec31` | EVO-X2 | 16 | 1 | 4358 | `f64_512x512_T` | idle_check(post) refused | cpu15 3.68% | cpu15 55.22% | - |

## Acceptance summary

- **Tie against the naive pointer loop (5% band):** 9 of 10 candidate cells beat
  the naive loop by more than 5% (ratios 0.1288–0.5252). `f64_3d_256_102` is the
  exception: 1.860421 vs naive 1.597748 ns/element (1.1644x, slower than naive
  by more than 5%); the same row at `7cf0f8c` is 1.874846 vs 1.465796 (1.2791x).
  It is not a tie; no kernel change was made.
- **Against baseline `7cf0f8c`:** candidate strided values are 0.9790–1.0316x
  the baseline values. The largest raw increase is `f64_20d_reverse` at 1.0316x
  (1.622029 vs 1.572336 ns/element); the other raw increases are
  `f64_2048x2048_T` 1.0035x, `f64_24d_contiguous` 1.0029x,
  `f64_3d_256_201` 1.0024x, and `f64_1024x1024_T` 1.0019x. All are within 5%,
  and the measured `strided-perm`/`strided-view`/`strided-traits` source is
  identical between the two commits. No row is worse than baseline by more than
  5%.
- **Refusals:** job 4358 (`7cf0f8c`, `f64_512x512_T`) was refused by
  `idle_check(post)` (CPU 15 55.22% busy > 5% ceiling, ExitCode 75:0) after
  passing pre checks and completing the timed run. It is recorded in the refused
  table and repeated once as job 4429, which passed all gates (`CELL_OK`). No
  frequency-floor refusals occurred; the lowest clean active sample was
  2968.546 MHz (floor 2850 MHz).

## Verification

- 20 clean rows (10 cells × 2 revisions) all `CELL_OK`; 1 refused row (job 4358)
  is excluded from the clean tables and was repeated once as job 4429.
- All clean rows passed pre/post power checks, pre/post idle gates (worst pre
  3.69%, worst post 2.68%), the frequency floor, and bitwise output verification.
- Observed block durations across clean rows: 92.6–738.0 ms (median block per
  cell-arm 100.3–385.1 ms; the 100 ms calibration target is not a hard per-block
  floor).
- Slurm records: 21 clean jobs COMPLETED exit 0:0; refused job 4358 FAILED exit
  75:0; see [`slurm/scontrol_jobs.txt`](slurm/scontrol_jobs.txt).
