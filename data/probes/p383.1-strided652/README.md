# strided-rs#652 evo2 before/after rows (p383.1)

Before/after measurement of `tensor4all/strided-rs#652` (long-row thread fan-out in `strided-nn` row kernels). The candidate revision is `after`; the pre-fix baseline is `before`.

## Revisions and provenance

- BEFORE (`before`): `de8a1b1bbde4d628ce88dc16534036667d181c38` (full 40-hex from the run records)
- AFTER (`after`): `21df2d6b284fb2620a50813c71208d29dab5288d` (full 40-hex from the run records)
- Harness commit: `tensor4all/strided-rs-benchmark-suite` `b97436dfb38dcf60b18b2c611842d56d838dedb3` (original harness commit `8e087a5e5fd67a2dd8335294f84f3449f82d2ea2`; `harness/` here is byte-identical to `b97436d`, while `slurm/` holds the exact parameterized scripts executed on evo2, which differ from the committed copies by the corrected BEFORE SHA and env-var knobs)
- Toolkit commit: `tensor4all/campaign-toolkit` `d43478ef8dbc264e4b96aba78a8f2ec8c7b0c4fc` (repo pin in `requirements.txt`; this standalone probe did not invoke campaign-toolkit)
- Record base: `tensor4all/strided-rs-benchmark-suite` `f288d3171987463bc05cc92c074703adbd110ff6`

## Host and jobs

- Host: EVO-X2 (`evo2`), AMD Ryzen AI MAX+ 395, `nproc --all` = 16, governor `performance`, boost off, `scaling_max_freq` = 3000000 kHz. `rustc 1.100.0`, `cargo 1.100.0`, `RUSTFLAGS="-C target-cpu=znver5"`, release build with thin LTO.
- Jobs on Slurm partition `perf` (`--exclusive`, 16 CPUs, 29 GB): build+dry-run `10160`; measurements `10161` (1T, pin CPU 8, observer CPU 0, watch 8-15), `10162` (4T, pin CPUs 8-11, observer CPU 0, watch 8-15), `10163` (16T, pin CPUs 0-15, no outside observer, watch 0-15). All three measurement jobs ran 3 rounds of ABBA (A=before, B=after) over all 10 cells; 360 rows total.
- Superseded run: jobs `10105`-`10108` used the wrong BEFORE SHA `79ba247842c3c0d406064de8a0067ab41d6cfde8` and are excluded; see the remote archive on evo2.
- Raw rows: [`all-rows.tsv`](all-rows.tsv) (concatenation of `results/threads{1,4,16}.job*.tsv`). Per-job TSV/JSONL, the harness and the executed Slurm scripts are in this directory. Slurm and guard logs for jobs `10160`–`10163` are not included in the repository.
- Output hashes are constant across rounds and threads within each revision. They differ between before and after only for the two f32 softmax long cells: `f32_softmax_long_262144` (`27b9af7b78b76e88` -> `478468af8a69f535`) and `f32_softmax_long_1048576` (`127bd16cd40e2d2f` -> `b251b86204301ceb`); all other cells match bitwise.

## Per-case before/after (median of the 6 rows per revision; ratio = after/before, >1 slower)

| Threads | Cell | Shape (rows x axis_len) | Before median (ns) | After median (ns) | After/before | Delta |
|---:|---|---|---:|---:|---:|---:|
| 1 | `f32_norm_long_1048576` | `1x1048576` | 1643336.025 | 1717374.533 | 1.0451 | +4.51% |
| 1 | `f32_norm_long_262144` | `1x262144` | 410236.946 | 425903.397 | 1.0382 | +3.82% |
| 1 | `f32_softmax_long_1048576` | `1x1048576` | 517767.722 | 489809.377 | 0.9460 | -5.40% |
| 1 | `f32_softmax_long_262144` | `1x262144` | 133500.566 | 125885.271 | 0.9430 | -5.70% |
| 1 | `f64_norm_long_1048576` | `1x1048576` | 1677183.843 | 1716118.400 | 1.0232 | +2.32% |
| 1 | `f64_norm_long_262144` | `1x262144` | 417416.536 | 415243.541 | 0.9948 | -0.52% |
| 1 | `f64_norm_short_4096x1024` | `4096x1024` | 7095599.507 | 7136936.900 | 1.0058 | +0.58% |
| 1 | `f64_softmax_long_1048576` | `1x1048576` | 1236125.755 | 1237741.372 | 1.0013 | +0.13% |
| 1 | `f64_softmax_long_262144` | `1x262144` | 303636.218 | 303539.457 | 0.9997 | -0.03% |
| 1 | `f64_softmax_short_4096x1024` | `4096x1024` | 5367535.737 | 5368076.289 | 1.0001 | +0.01% |
| 4 | `f32_norm_long_1048576` | `1x1048576` | 1646777.705 | 418752.987 | 0.2543 | -74.57% |
| 4 | `f32_norm_long_262144` | `1x262144` | 411262.476 | 114089.087 | 0.2774 | -72.26% |
| 4 | `f32_softmax_long_1048576` | `1x1048576` | 525783.911 | 153965.253 | 0.2928 | -70.72% |
| 4 | `f32_softmax_long_262144` | `1x262144` | 135689.549 | 46845.519 | 0.3452 | -65.48% |
| 4 | `f64_norm_long_1048576` | `1x1048576` | 1678096.425 | 445557.555 | 0.2655 | -73.45% |
| 4 | `f64_norm_long_262144` | `1x262144` | 415694.773 | 114833.350 | 0.2762 | -72.38% |
| 4 | `f64_norm_short_4096x1024` | `4096x1024` | 1706605.804 | 1886685.756 | 1.1055 | +10.55% |
| 4 | `f64_softmax_long_1048576` | `1x1048576` | 1239725.765 | 336879.896 | 0.2717 | -72.83% |
| 4 | `f64_softmax_long_262144` | `1x262144` | 307605.539 | 97302.556 | 0.3163 | -68.37% |
| 4 | `f64_softmax_short_4096x1024` | `4096x1024` | 1446163.976 | 1451812.447 | 1.0039 | +0.39% |
| 16 | `f32_norm_long_1048576` | `1x1048576` | 1649600.295 | 229348.990 | 0.1390 | -86.10% |
| 16 | `f32_norm_long_262144` | `1x262144` | 410562.422 | 115934.312 | 0.2824 | -71.76% |
| 16 | `f32_softmax_long_1048576` | `1x1048576` | 518016.275 | 115865.498 | 0.2237 | -77.63% |
| 16 | `f32_softmax_long_262144` | `1x262144` | 134048.646 | 58282.304 | 0.4348 | -56.52% |
| 16 | `f64_norm_long_1048576` | `1x1048576` | 1681408.783 | 227597.764 | 0.1354 | -86.46% |
| 16 | `f64_norm_long_262144` | `1x262144` | 417306.397 | 133045.309 | 0.3188 | -68.12% |
| 16 | `f64_norm_short_4096x1024` | `4096x1024` | 925441.525 | 927337.411 | 1.0020 | +0.20% |
| 16 | `f64_softmax_long_1048576` | `1x1048576` | 1231166.140 | 231903.713 | 0.1884 | -81.16% |
| 16 | `f64_softmax_long_262144` | `1x262144` | 304144.306 | 81424.906 | 0.2677 | -73.23% |
| 16 | `f64_softmax_short_4096x1024` | `4096x1024` | 737414.774 | 750931.374 | 1.0183 | +1.83% |

Cases slower than 3%: `f32_norm_long_1048576` 1T (1.0451), `f32_norm_long_262144` 1T (1.0382), `f64_norm_short_4096x1024` 4T (1.1055).

## Per-round rows for the three flagged cells (median of the two before/after rows in each round)

### `f32_norm_long_1048576` — 1T, `1x1048576` (job 10161)

| Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---|---|
| 1 | 1642531.885 | 1720448.242 | 1.0474 | A 1642435.082, A 1642628.689 | B 1718261.467, B 1722635.016 |
| 2 | 1647555.648 | 1714878.459 | 1.0409 | A 1643701.426, A 1651409.869 | B 1717058.475, B 1712698.443 |
| 3 | 1647177.057 | 1714557.402 | 1.0409 | A 1642970.623, A 1651383.492 | B 1717690.590, B 1711424.213 |

### `f32_norm_long_262144` — 1T, `1x262144` (job 10161)

| Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---|---|
| 1 | 410293.704 | 425903.397 | 1.0380 | A 410038.347, A 410549.061 | B 424844.450, B 426962.343 |
| 2 | 410628.092 | 420538.552 | 1.0241 | A 410199.643, A 411056.541 | B 419851.884, B 421225.220 |
| 3 | 410191.269 | 429030.231 | 1.0459 | A 410108.291, A 410274.248 | B 427027.525, B 431032.938 |

### `f64_norm_short_4096x1024` — 4T, `4096x1024` (job 10162)

| Round | Before median (ns) | After median (ns) | After/before | Before rows (pos, ns) | After rows (pos, ns) |
|---:|---:|---:|---:|---|---|
| 1 | 1709434.441 | 1781215.183 | 1.0420 | A 1694174.746, A 1724694.136 | B 1801241.729, B 1761188.638 |
| 2 | 1690909.883 | 1859970.978 | 1.1000 | A 1691440.574, A 1690379.192 | B 1972129.783, B 1747812.172 |
| 3 | 1789084.736 | 2131718.809 | 1.1915 | A 1859132.610, A 1719036.862 | B 2197339.196, B 2066098.422 |

