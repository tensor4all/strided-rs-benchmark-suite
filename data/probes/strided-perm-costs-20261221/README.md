# AVX2 permutation-copy probe

`4eaa3e6736ecc646631b6959579268ed9c26e924` — clean harness revision used to build `probe_perm_copy` (`target-cpu=znver2`).
This was not a `main` build; the revision was on `p142.6-unrecorded-cpufreq`.
Binary SHA-256: `ef036d0d65b8ffc1be2fc611d15c62a77dc13451f617763020ad6d2198442441` (matches the source manifest).

Source: ohtaka campaign `strided-perm-costs-20261221`, run `measurement-3270263`. Slurm job `3270263` completed on `c18u03n4` (`F1cpu`, AMD EPYC 7702, AVX2). One node × 389 seconds = 0.10806 node-hours. The job recorded `nproc=128` (`nproc --all=128`); the probe was pinned to CPU 0. All 18 rows report 1996.154 MHz as both their start and end median. Governor and boost were not recorded: both sysfs reads reported `missing`. This is diagnostic data, not evidence of a fixed governor or disabled boost.

- `summary.tsv`: 18 timing rows for contiguous, one-element-run and transposing copies, at 64, 256 and 512 KiB below 1 MiB and 2, 8 and 32 MiB above it.
- `records.jsonl`: detailed timing records for the same cells (11 repetitions per cell).
- `self-test.json`: probe self-test output.
- `attempts/*.jsonl`, `*.affinity.txt` and `*.stderr`: per-cell output, affinity, and stderr, respectively.

The timing files are byte-for-byte copies. The source manifest and Slurm log are not included because they contain private paths. This archives the AVX2 half of p142.1 for tensor4all/strided-rs#599; the Xeon AVX-512 half remains open.
