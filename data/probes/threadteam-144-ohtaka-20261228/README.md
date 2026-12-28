# threadteam-rs#144 ohtaka ISSP block-copy campaign (step p323.1, 2026-12-28)

## Revisions (full 40-hex)

- Harness: `tensor4all/strided-rs-benchmark-suite` `main` `2afd68f6bcc8be59da1c6548e0a8f452445b1159` (merged PR #76; reviewed head `3f4fe930a721365e783b96a7266e09f2dfcbd4eb`). Staged `submit.sh`, `run.sbatch` and `harness/src/main.rs` on ohtaka were verified byte-identical (sha256) to this commit before collecting the rows.
- `a-218dfad`: `218dfad62f7d3758676693671eb28cc51f7e215c` (0.6.1 line; `old_api`; default `PinStrategy::Spread` node-round-robin order)
- `b-d9fea5f`: `d9fea5f5b85ddc39d7e75e971362355ba97ed5df` (0.7.5; `new_api`; default `Places::Threads` + `[ProcBind::Auto, ProcBind::Close]`)
- `c-pr146`: `6c4536de491e157fd7cb5affed2857d124ed52ec` (PR #146 head `borrow-parent-placement` by Ryo-wtnb11; squash-merged as `fdc57b07825ba66746c43b9c9e85a3dfff460d2c` with the same tree; `new_api`)

All three arms were built on the compute node with rustc 1.99.1, `--release`, and the node target: `znver2` on the AMD Rome `cpu` node, `cascadelake` on the Intel Xeon 8280 `fat` node. The only API adaptation is the harness's `old_api`/`new_api` cfg feature.

## Jobs (exactly four, submitted once)

| job | id | queue | node | state | exit | elapsed | start (JST) | end (JST) | result |
|---|---:|---|---|---|---|---:|---|---|---|
| `tt144-smoke-cpu` | 3288930 | `i8cpu` | c15u02n2 | COMPLETED | 0:0 | 00:01:39 | 2026-12-28T07:42:52 | 07:44:31 | PASS (`smoke-cpu.PASS`), 156 rows |
| `tt144-smoke-fat` | 3288931 | `i1fat` | c18fat3 | COMPLETED | 0:0 | 00:01:28 | 2026-12-28T08:02:45 | 08:04:13 | PASS (`smoke-fat.PASS`), 156 rows |
| `tt144-cpu-1` | 3288934 | `F1cpu` | c18u01n1 | COMPLETED | 0:0 | 00:04:16 | 2026-12-28T08:04:38 | 08:08:54 | PASS, 312 rows |
| `tt144-fat-1` | 3288935 | `F2fat` | c18fat3 | COMPLETED | 0:0 | 00:04:33 | 2026-12-28T08:04:14 | 08:08:47 | PASS, 312 rows |

- Total billed walltime: 11 min 56 s = **0.199 node-hours** (hard cap 1.5 node-hours). Requested walltime was 00:15:00 for each smoke and 00:30:00 for each full job, per the corrected four sbatch lines. No `B*` queue was used; no compute was run on the login node; no fifth job was submitted and nothing was cancelled.
- The full jobs carried `--dependency=afterany:3288930:3288931` and additionally require both `smoke-cpu.PASS` / `smoke-fat.PASS` files (both written `PASS`). The recorded smoke IDs in `~/work/threadteam-144/smoke-jobids` are 3288930 (cpu) and 3288931 (fat).
- Results and logs remain on ohtaka under `~/work/threadteam-144/run-<jobid>/` and `~/work/threadteam-144/logs/`.

## Machines and topology actually observed inside the jobs

- **cpu, job 3288934 (`F1cpu`, c18u01n1)**: 2x AMD EPYC 7702 64-Core Processor, SMT off, `nproc=128`, 8 NUMA nodes x 16 CPUs (node0 `0-15`, ..., node7 `112-127`), L3 16 MiB per 4-core CCX group. `governor=missing`, `boost=missing`; in `meta.tsv` (16 cpu invocations), sampled `/proc/cpuinfo` `mhz_before_min` drops to `1913.974` (`c-pr146 default one-node pass 1`), `mhz_before_med` is `1996.271` across all 16 invocations, and `mhz_before_max` reaches `3344.458` (`a-218dfad default one-node pass 2`); in `rows.tsv` (312 cpu rows), per-row `mhz_before_med`/`mhz_after_med` span `1996.271-3341.582` MHz (row min `1996.271`, row max `3343.736`). `loadavg_start=1.71 54.00 94.86`, `loadavg_end=42.79 44.26 81.10`.
- **fat, job 3288935 (`F2fat`, c18fat3)**: 4x Intel Xeon Platinum 8280 @ 2.70 GHz, SMT off, `nproc=112`, 4 NUMA nodes x 28 CPUs with **interleaved CPU numbering**: node0 `0,4,8,...,108`, node1 `1,5,...,109`, node2 `2,6,...,110`, node3 `3,7,...,111`; L3 39424K. `governor=performance`, `boost=missing`; in `meta.tsv` (16 fat invocations), `mhz_before_med` and `mhz_before_max` are `4000.000`, while `mhz_before_min` drops to `1153.154` (range `1153.154-3402.414`); in `rows.tsv` (312 fat rows), 162 of 312 rows have `mhz_before_med` or `mhz_after_med` below `4000.000` MHz (down to `3299.065` MHz median, row min `1373.830` MHz, max `4000.000` MHz), showing active frequency scaling under multi-core load. `loadavg_start=22.27 78.68 82.48`, `loadavg_end=40.93 54.41 71.03`.
- The high load average on both `--exclusive` jobs matches the earlier ohtaka observation; it is recorded rather than hidden. Boost is not exposed on either node (and governor is missing on cpu), and both nodes show active frequency scaling in `meta.tsv`/`rows.tsv`, so these are not verified boost-off rows and absolute times should not be compared with verified boost-off machines.
- **Topology note / documentation inconsistency**: because the fat node interleaves its NUMA nodes in CPU-number space, the old 0.6.1 node-round-robin order over the ascending mask equals the ascending mask order itself. `predictions.tsv` confirms `old_nodes_used == new_nodes_used` for every fat cell (for example P=112 q=28 has both old and new leaders `0,4,8,...,108`, all node0; P=112 q=112 has both `0..111` across 4 nodes). The predicted-node columns in the fat grid table of `benchmarks/threadteam_144/README.md` (which claim old leaders 1/2 nodes vs new 4 nodes) do not match the actual interleaved topology; the harness itself derives nodes from sysfs and its placement assertions passed.

## Mapping verification

- `mapping.tsv.gz` contains 3936 cpu + 4680 fat per-lane observations. Every lane CPU matched the expected prediction: old order for `a-218dfad default` and `c-pr146 old_order`, new default for `b-d9fea5f default` and `c-pr146 default` (0 mismatches; all one-node rows agree under both orders).
- Representative cpu mappings at P=96 q=24: `a-218dfad` and `c-pr146 old_order` leaders `0,64,1,65,...,11,75` (nodes 0 and 4, 2 nodes); `b-d9fea5f` and `c-pr146 default` leaders `0,8,16,...,56,64,68,72,...,124` (stride changes from 8 to 4 at CPU 64; nodes 0-7, 8 nodes).
- At P=128 q=16: old/old_order leaders `0..15` (node0 only); new/default leaders `0,8,16,...,120` (8 nodes).
- On the fat node, P=112 q=28 maps all four arms to the same CPUs `0,4,8,...,108` (node0); P=112 q=112 maps all four to `0..111`. P=96 q=24 maps old/old_order to `0,4,8,...,92` and new/default to `0,8,16,...,32,36,40,...,108` (stride changes from 8 to 4 at CPU 32), both all within node0.

## Measurement method (unchanged from merged harness)

One contiguous 24^4 f64 block (2,654,208 bytes) is copied from a source first-touched on leader CPU `mask[0]` to a destination split into `q` contiguous bands, one per lane, forked with `Exec::fork_sized` using `P/q + (l < P%q)` shares; every child does two `reborrow()` calls, black-boxed. Timing boundary is `fork_sized` (copy + join) on a team held across calls. `warm` reuses a destination pre-touched on `mask[0]`; `fresh` creates a new anonymous `mmap` destination before the call and unmaps after it, so writers first-touch pages inside timing; `empty` uses the same shares and reborrows with no copy. Each invocation is a calibrated warm-up plus 11 blocks of 50 ms; two passes run in alternating arm order (`a,b,c,c-old` then `c-old,c,b,a`). Correctness (warm/fresh against a naive reference) and the paired empty fork are checked outside timing. Values below are medians in **nanoseconds** of all 22 block medians per arm/cell/mode (two passes x 11 blocks); ratios use those medians. Raw per-block samples are in `rows.tsv`.

## Results

### cpu (F1cpu, job 3288934, AMD EPYC 7702, 128 CPUs, 8 NUMA nodes x 16)

#### cpu warm copy (median ns)

| scope | P | q | a-218dfad | b-d9fea5f | c-pr146 default | c-pr146 old_order | b/a | c_def/a | c_old/a | c_old/c_def |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 96 | 16 | 11346.9 | 12833.4 | 12234.0 | 11461.1 | 1.13 | 1.08 | 1.01 | 0.94 |
| full | 96 | 24 | 9334.7 | 15054.5 | 12809.1 | 9893.5 | 1.61 | 1.37 | 1.06 | 0.77 |
| full | 96 | 32 | 14431.9 | 16546.0 | 14598.7 | 14429.8 | 1.15 | 1.01 | 1.00 | 0.99 |
| full | 96 | 48 | 8237.2 | 19483.4 | 12378.4 | 9495.2 | 2.37 | 1.50 | 1.15 | 0.77 |
| full | 96 | 96 | 11774.6 | 24121.1 | 12660.8 | 13080.7 | 2.05 | 1.08 | 1.11 | 1.03 |
| full | 128 | 8 | 10615.9 | 26770.5 | 31446.3 | 11151.1 | 2.52 | 2.96 | 1.05 | 0.35 |
| full | 128 | 16 | 7175.6 | 12491.5 | 11610.9 | 7328.9 | 1.74 | 1.62 | 1.02 | 0.63 |
| full | 128 | 32 | 11243.8 | 17892.5 | 14975.3 | 12498.7 | 1.59 | 1.33 | 1.11 | 0.83 |
| full | 128 | 64 | 9225.8 | 21359.0 | 12160.9 | 9625.5 | 2.32 | 1.32 | 1.04 | 0.79 |
| full | 128 | 128 | 13191.2 | 26833.6 | 13070.3 | 15125.3 | 2.03 | 0.99 | 1.15 | 1.16 |
| one-node | 16 | 4 | 18074.3 | 18883.5 | 18854.6 | 26926.2 | 1.04 | 1.04 | 1.49 | 1.43 |
| one-node | 16 | 8 | 10096.3 | 11081.6 | 10437.8 | 10448.2 | 1.10 | 1.03 | 1.03 | 1.00 |
| one-node | 16 | 16 | 6541.2 | 8002.2 | 7187.5 | 6980.2 | 1.22 | 1.10 | 1.07 | 0.97 |

#### cpu paired empty fork (median ns)

| scope | P | q | a-218dfad | b-d9fea5f | c-pr146 default | c-pr146 old_order | b/a | c_def/a | c_old/a | c_old/c_def |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 96 | 16 | 5892.9 | 10406.7 | 8108.1 | 7024.5 | 1.77 | 1.38 | 1.19 | 0.87 |
| full | 96 | 24 | 6082.3 | 13391.4 | 9779.4 | 6892.1 | 2.20 | 1.61 | 1.13 | 0.70 |
| full | 96 | 32 | 9426.2 | 14139.6 | 9777.1 | 10821.0 | 1.50 | 1.04 | 1.15 | 1.11 |
| full | 96 | 48 | 6456.0 | 15747.7 | 10036.6 | 7332.1 | 2.44 | 1.55 | 1.14 | 0.73 |
| full | 96 | 96 | 9272.5 | 19179.9 | 11293.2 | 10545.5 | 2.07 | 1.22 | 1.14 | 0.93 |
| full | 128 | 8 | 2665.2 | 6545.2 | 5814.8 | 2937.9 | 2.46 | 2.18 | 1.10 | 0.51 |
| full | 128 | 16 | 2718.4 | 10094.7 | 7419.8 | 3114.9 | 3.71 | 2.73 | 1.15 | 0.42 |
| full | 128 | 32 | 8377.6 | 14910.7 | 10575.4 | 8992.4 | 1.78 | 1.26 | 1.07 | 0.85 |
| full | 128 | 64 | 7578.2 | 17202.1 | 10106.4 | 8334.0 | 2.27 | 1.33 | 1.10 | 0.82 |
| full | 128 | 128 | 10927.7 | 21255.3 | 11482.3 | 11932.7 | 1.95 | 1.05 | 1.09 | 1.04 |
| one-node | 16 | 4 | 1946.9 | 2715.6 | 2127.5 | 2207.0 | 1.39 | 1.09 | 1.13 | 1.04 |
| one-node | 16 | 8 | 2429.4 | 3070.6 | 2493.5 | 2493.1 | 1.26 | 1.03 | 1.03 | 1.00 |
| one-node | 16 | 16 | 2365.0 | 3491.0 | 2631.6 | 2652.9 | 1.48 | 1.11 | 1.12 | 1.01 |

#### cpu fresh copy (median ns; noisy, see Reading)

| scope | P | q | a-218dfad | b-d9fea5f | c-pr146 default | c-pr146 old_order | b/a | c_def/a | c_old/a | c_old/c_def |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 96 | 16 | 1285527.5 | 431360.9 | 471372.4 | 367981.6 | 0.34 | 0.37 | 0.29 | 0.78 |
| full | 96 | 24 | 269742.4 | 465748.7 | 469130.2 | 507303.6 | 1.73 | 1.74 | 1.88 | 1.08 |
| full | 96 | 32 | 1744023.4 | 722826.8 | 426544.3 | 387002.8 | 0.41 | 0.24 | 0.22 | 0.91 |
| full | 96 | 48 | 779858.9 | 841291.3 | 419304.2 | 352723.8 | 1.08 | 0.54 | 0.45 | 0.84 |
| full | 96 | 96 | 1612791.3 | 871176.7 | 392878.7 | 365022.5 | 0.54 | 0.24 | 0.23 | 0.93 |
| full | 128 | 8 | 447936.5 | 447742.9 | 445701.2 | 317498.4 | 1.00 | 1.00 | 0.71 | 0.71 |
| full | 128 | 16 | 807211.8 | 824669.6 | 445843.4 | 409557.9 | 1.02 | 0.55 | 0.51 | 0.92 |
| full | 128 | 32 | 996413.0 | 900541.0 | 444950.4 | 594746.8 | 0.90 | 0.45 | 0.60 | 1.34 |
| full | 128 | 64 | 1193755.9 | 1202960.1 | 407550.6 | 747037.3 | 1.01 | 0.34 | 0.63 | 1.83 |
| full | 128 | 128 | 1816114.8 | 1032073.1 | 360597.6 | 976376.5 | 0.57 | 0.20 | 0.54 | 2.71 |
| one-node | 16 | 4 | 335924.0 | 283467.4 | 422422.6 | 283953.4 | 0.84 | 1.26 | 0.85 | 0.67 |
| one-node | 16 | 8 | 368131.4 | 197653.8 | 503611.7 | 197600.1 | 0.54 | 1.37 | 0.54 | 0.39 |
| one-node | 16 | 16 | 486881.7 | 168312.7 | 859065.4 | 171554.1 | 0.35 | 1.76 | 0.35 | 0.20 |

### fat (F2fat, job 3288935, Intel Xeon Platinum 8280, 112 CPUs, 4 NUMA nodes x 28, interleaved)

#### fat warm copy (median ns)

| scope | P | q | a-218dfad | b-d9fea5f | c-pr146 default | c-pr146 old_order | b/a | c_def/a | c_old/a | c_old/c_def |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 96 | 24 | 7989.0 | 10821.5 | 7756.1 | 8866.7 | 1.35 | 0.97 | 1.11 | 1.14 |
| full | 96 | 28 | 13608.5 | 17189.5 | 12194.7 | 15727.6 | 1.26 | 0.90 | 1.16 | 1.29 |
| full | 96 | 48 | 16735.8 | 22806.2 | 14324.6 | 19332.7 | 1.36 | 0.86 | 1.16 | 1.35 |
| full | 96 | 65 | 21025.8 | 32524.5 | 16896.5 | 24183.8 | 1.55 | 0.80 | 1.15 | 1.43 |
| full | 96 | 96 | 37994.7 | 45784.2 | 22395.5 | 32713.1 | 1.21 | 0.59 | 0.86 | 1.46 |
| full | 112 | 14 | 8380.2 | 9766.5 | 7862.4 | 8723.5 | 1.17 | 0.94 | 1.04 | 1.11 |
| full | 112 | 28 | 8554.9 | 11654.4 | 8240.6 | 9796.3 | 1.36 | 0.96 | 1.15 | 1.19 |
| full | 112 | 56 | 19506.5 | 27782.0 | 15817.3 | 22920.6 | 1.42 | 0.81 | 1.18 | 1.45 |
| full | 112 | 65 | 22174.3 | 30142.5 | 17871.5 | 24879.7 | 1.36 | 0.81 | 1.12 | 1.39 |
| full | 112 | 112 | 46037.8 | 51655.1 | 25252.9 | 31450.4 | 1.12 | 0.55 | 0.68 | 1.25 |
| one-node | 28 | 7 | 14702.6 | 14969.5 | 14932.1 | 15098.4 | 1.02 | 1.02 | 1.03 | 1.01 |
| one-node | 28 | 14 | 8418.9 | 10891.0 | 9094.1 | 9250.0 | 1.29 | 1.08 | 1.10 | 1.02 |
| one-node | 28 | 28 | 7642.1 | 11716.1 | 9443.3 | 9604.7 | 1.53 | 1.24 | 1.26 | 1.02 |

#### fat paired empty fork (median ns)

| scope | P | q | a-218dfad | b-d9fea5f | c-pr146 default | c-pr146 old_order | b/a | c_def/a | c_old/a | c_old/c_def |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 96 | 24 | 4210.4 | 6867.7 | 3622.4 | 4597.2 | 1.63 | 0.86 | 1.09 | 1.27 |
| full | 96 | 28 | 10134.8 | 12042.4 | 8145.0 | 11004.0 | 1.19 | 0.80 | 1.09 | 1.35 |
| full | 96 | 48 | 15717.2 | 17678.2 | 11286.5 | 16357.5 | 1.12 | 0.72 | 1.04 | 1.45 |
| full | 96 | 65 | 21272.7 | 26486.6 | 15458.8 | 22929.9 | 1.25 | 0.73 | 1.08 | 1.48 |
| full | 96 | 96 | 36906.2 | 39048.6 | 22533.9 | 34375.3 | 1.06 | 0.61 | 0.93 | 1.53 |
| full | 112 | 14 | 2673.9 | 4397.2 | 2651.2 | 3391.0 | 1.64 | 0.99 | 1.27 | 1.28 |
| full | 112 | 28 | 4873.6 | 7961.3 | 4059.3 | 5457.5 | 1.63 | 0.83 | 1.12 | 1.34 |
| full | 112 | 56 | 18522.3 | 22131.9 | 13630.6 | 20648.5 | 1.19 | 0.74 | 1.11 | 1.51 |
| full | 112 | 65 | 22352.3 | 26062.7 | 15187.1 | 23452.3 | 1.17 | 0.68 | 1.05 | 1.54 |
| full | 112 | 112 | 43841.7 | 47934.0 | 23954.4 | 32446.7 | 1.09 | 0.55 | 0.74 | 1.35 |
| one-node | 28 | 7 | 1389.5 | 2444.2 | 1671.4 | 1878.0 | 1.76 | 1.20 | 1.35 | 1.12 |
| one-node | 28 | 14 | 2238.6 | 4233.4 | 2792.9 | 3222.0 | 1.89 | 1.25 | 1.44 | 1.15 |
| one-node | 28 | 28 | 3730.2 | 7264.5 | 4620.5 | 5451.6 | 1.95 | 1.24 | 1.46 | 1.18 |

#### fat fresh copy (median ns; noisy, see Reading)

| scope | P | q | a-218dfad | b-d9fea5f | c-pr146 default | c-pr146 old_order | b/a | c_def/a | c_old/a | c_old/c_def |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full | 96 | 24 | 198304.7 | 191449.7 | 187762.5 | 181505.4 | 0.97 | 0.95 | 0.92 | 0.97 |
| full | 96 | 28 | 343938.1 | 351117.2 | 307946.0 | 328034.1 | 1.02 | 0.90 | 0.95 | 1.07 |
| full | 96 | 48 | 351099.5 | 346965.4 | 316608.4 | 351648.9 | 0.99 | 0.90 | 1.00 | 1.11 |
| full | 96 | 65 | 417760.8 | 412379.9 | 367563.0 | 408368.7 | 0.99 | 0.88 | 0.98 | 1.11 |
| full | 96 | 96 | 458843.5 | 459801.6 | 422627.8 | 453953.6 | 1.00 | 0.92 | 0.99 | 1.07 |
| full | 112 | 14 | 185051.1 | 183133.5 | 175411.8 | 171590.6 | 0.99 | 0.95 | 0.93 | 0.98 |
| full | 112 | 28 | 218301.4 | 214192.7 | 203877.6 | 192235.5 | 0.98 | 0.93 | 0.88 | 0.94 |
| full | 112 | 56 | 408274.2 | 403750.0 | 375247.2 | 354746.0 | 0.99 | 0.92 | 0.87 | 0.95 |
| full | 112 | 65 | 449694.4 | 434211.5 | 413565.4 | 393622.3 | 0.97 | 0.92 | 0.88 | 0.95 |
| full | 112 | 112 | 522645.4 | 522823.2 | 472830.0 | 466218.5 | 1.00 | 0.90 | 0.89 | 0.99 |
| one-node | 28 | 7 | 197160.1 | 306774.2 | 256829.6 | 244978.5 | 1.56 | 1.30 | 1.24 | 0.95 |
| one-node | 28 | 14 | 171015.2 | 318261.1 | 230316.7 | 249352.1 | 1.86 | 1.35 | 1.46 | 1.08 |
| one-node | 28 | 28 | 202480.1 | 494916.2 | 339657.6 | 335884.9 | 2.44 | 1.68 | 1.66 | 0.99 |

### Scatter for key cells (warm copy and paired empty fork)

| node | scope | P | q | arm/placement | workload | pass 1 median ns | pass 2 median ns | all 22-block median ns | block min ns | block max ns |
|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| cpu | full | 96 | 24 | a-218dfad default | copy | 9278.2 | 9353.4 | 9334.7 | 9101.2 | 11041.4 |
| cpu | full | 96 | 24 | a-218dfad default | empty | 5379.3 | 6643.6 | 6082.3 | 5039.6 | 6771.8 |
| cpu | full | 96 | 24 | b-d9fea5f default | copy | 14895.8 | 15083.3 | 15054.5 | 14662.8 | 15444.6 |
| cpu | full | 96 | 24 | b-d9fea5f default | empty | 13284.6 | 14420.7 | 13391.4 | 12766.0 | 14728.9 |
| cpu | full | 96 | 24 | c-pr146 default | copy | 13483.9 | 11940.9 | 12809.1 | 11783.1 | 14154.9 |
| cpu | full | 96 | 24 | c-pr146 default | empty | 9651.9 | 10123.2 | 9779.4 | 9601.4 | 10168.5 |
| cpu | full | 96 | 24 | c-pr146 old_order | copy | 10150.7 | 9553.4 | 9893.5 | 9318.3 | 10735.3 |
| cpu | full | 96 | 24 | c-pr146 old_order | empty | 6840.1 | 6947.4 | 6892.1 | 6822.5 | 6975.9 |
| cpu | full | 128 | 8 | a-218dfad default | copy | 10640.1 | 10546.7 | 10615.9 | 10510.4 | 11390.6 |
| cpu | full | 128 | 8 | a-218dfad default | empty | 2733.8 | 2595.5 | 2665.2 | 2588.6 | 2758.1 |
| cpu | full | 128 | 8 | b-d9fea5f default | copy | 31845.9 | 15021.1 | 26770.5 | 14775.1 | 32120.1 |
| cpu | full | 128 | 8 | b-d9fea5f default | empty | 6646.8 | 6284.2 | 6545.2 | 6261.1 | 6679.3 |
| cpu | full | 128 | 8 | c-pr146 default | copy | 33572.0 | 25812.2 | 31446.3 | 17796.1 | 34224.9 |
| cpu | full | 128 | 8 | c-pr146 default | empty | 5778.7 | 5849.8 | 5814.8 | 5728.9 | 5945.8 |
| cpu | full | 128 | 8 | c-pr146 old_order | copy | 11267.5 | 10910.1 | 11151.1 | 10880.2 | 12069.8 |
| cpu | full | 128 | 8 | c-pr146 old_order | empty | 2926.7 | 2941.1 | 2937.9 | 2920.4 | 3026.0 |
| cpu | full | 128 | 16 | a-218dfad default | copy | 7140.3 | 7268.2 | 7175.6 | 7043.6 | 7464.6 |
| cpu | full | 128 | 16 | a-218dfad default | empty | 2665.8 | 2746.2 | 2718.4 | 2646.1 | 2772.0 |
| cpu | full | 128 | 16 | b-d9fea5f default | copy | 12567.0 | 12429.8 | 12491.5 | 11933.3 | 12839.5 |
| cpu | full | 128 | 16 | b-d9fea5f default | empty | 10164.3 | 9935.9 | 10094.7 | 9701.9 | 10194.9 |
| cpu | full | 128 | 16 | c-pr146 default | copy | 12097.2 | 11569.7 | 11610.9 | 10517.2 | 12186.5 |
| cpu | full | 128 | 16 | c-pr146 default | empty | 7356.8 | 7446.0 | 7419.8 | 7318.0 | 7512.1 |
| cpu | full | 128 | 16 | c-pr146 old_order | copy | 7086.2 | 7560.9 | 7328.9 | 7042.1 | 7623.3 |
| cpu | full | 128 | 16 | c-pr146 old_order | empty | 3128.2 | 3094.2 | 3114.9 | 3075.7 | 3138.6 |
| cpu | full | 128 | 64 | a-218dfad default | copy | 8727.5 | 9556.8 | 9225.8 | 8672.3 | 9971.3 |
| cpu | full | 128 | 64 | a-218dfad default | empty | 8010.0 | 7292.1 | 7578.2 | 7280.2 | 8166.5 |
| cpu | full | 128 | 64 | b-d9fea5f default | copy | 21157.1 | 22531.6 | 21359.0 | 21092.4 | 22612.7 |
| cpu | full | 128 | 64 | b-d9fea5f default | empty | 17135.8 | 17291.4 | 17202.1 | 17085.5 | 17342.2 |
| cpu | full | 128 | 64 | c-pr146 default | copy | 12757.8 | 11699.6 | 12160.9 | 11469.6 | 13102.0 |
| cpu | full | 128 | 64 | c-pr146 default | empty | 10041.9 | 10112.8 | 10106.4 | 9904.0 | 10431.6 |
| cpu | full | 128 | 64 | c-pr146 old_order | copy | 9475.8 | 9762.6 | 9625.5 | 9308.4 | 9963.2 |
| cpu | full | 128 | 64 | c-pr146 old_order | empty | 7942.7 | 8679.2 | 8334.0 | 7796.8 | 8850.1 |
| cpu | one-node | 16 | 16 | a-218dfad default | copy | 6583.1 | 6525.3 | 6541.2 | 6455.3 | 6617.8 |
| cpu | one-node | 16 | 16 | a-218dfad default | empty | 2335.5 | 2398.1 | 2365.0 | 2328.8 | 2444.5 |
| cpu | one-node | 16 | 16 | b-d9fea5f default | copy | 7891.0 | 8063.2 | 8002.2 | 7824.8 | 8238.3 |
| cpu | one-node | 16 | 16 | b-d9fea5f default | empty | 3506.9 | 3469.6 | 3491.0 | 3447.0 | 3540.4 |
| cpu | one-node | 16 | 16 | c-pr146 default | copy | 7246.7 | 7052.3 | 7187.5 | 6927.9 | 7291.2 |
| cpu | one-node | 16 | 16 | c-pr146 default | empty | 2611.6 | 2649.3 | 2631.6 | 2379.4 | 2658.0 |
| cpu | one-node | 16 | 16 | c-pr146 old_order | copy | 7022.3 | 6920.2 | 6980.2 | 6843.5 | 7050.9 |
| cpu | one-node | 16 | 16 | c-pr146 old_order | empty | 2643.4 | 2663.6 | 2652.9 | 2623.0 | 2681.5 |
| fat | full | 96 | 24 | a-218dfad default | copy | 8152.6 | 7678.5 | 7989.0 | 7153.5 | 9272.7 |
| fat | full | 96 | 24 | a-218dfad default | empty | 4631.2 | 3898.1 | 4210.4 | 3568.3 | 4812.7 |
| fat | full | 96 | 24 | b-d9fea5f default | copy | 11010.9 | 10315.8 | 10821.5 | 9780.0 | 12193.8 |
| fat | full | 96 | 24 | b-d9fea5f default | empty | 7653.3 | 6077.4 | 6867.7 | 5992.3 | 7969.6 |
| fat | full | 96 | 24 | c-pr146 default | copy | 6666.2 | 8526.5 | 7756.1 | 6285.2 | 9445.0 |
| fat | full | 96 | 24 | c-pr146 default | empty | 3124.5 | 4531.0 | 3622.4 | 2754.4 | 4980.3 |
| fat | full | 96 | 24 | c-pr146 old_order | copy | 8475.2 | 9079.2 | 8866.7 | 8015.8 | 10171.6 |
| fat | full | 96 | 24 | c-pr146 old_order | empty | 4460.3 | 4821.6 | 4597.2 | 4061.0 | 5062.2 |
| fat | full | 112 | 28 | a-218dfad default | copy | 8742.6 | 8466.7 | 8554.9 | 7845.2 | 9765.0 |
| fat | full | 112 | 28 | a-218dfad default | empty | 5114.4 | 4646.6 | 4873.6 | 4552.9 | 5433.5 |
| fat | full | 112 | 28 | b-d9fea5f default | copy | 11795.6 | 11315.0 | 11654.4 | 10810.3 | 12998.6 |
| fat | full | 112 | 28 | b-d9fea5f default | empty | 8539.3 | 7342.3 | 7961.3 | 6869.2 | 8730.9 |
| fat | full | 112 | 28 | c-pr146 default | copy | 7084.6 | 8849.8 | 8240.6 | 6612.7 | 9826.6 |
| fat | full | 112 | 28 | c-pr146 default | empty | 3396.5 | 4903.5 | 4059.3 | 2740.1 | 5102.7 |
| fat | full | 112 | 28 | c-pr146 old_order | copy | 8945.1 | 9976.3 | 9796.3 | 8521.0 | 11068.1 |
| fat | full | 112 | 28 | c-pr146 old_order | empty | 5373.8 | 5828.5 | 5457.5 | 4996.3 | 6124.5 |
| fat | full | 112 | 112 | a-218dfad default | copy | 47728.2 | 44524.4 | 46037.8 | 37573.9 | 49927.5 |
| fat | full | 112 | 112 | a-218dfad default | empty | 46638.6 | 41773.2 | 43841.7 | 36120.5 | 49771.2 |
| fat | full | 112 | 112 | b-d9fea5f default | copy | 54945.3 | 48928.9 | 51655.1 | 45801.7 | 56314.1 |
| fat | full | 112 | 112 | b-d9fea5f default | empty | 55087.6 | 40137.9 | 47934.0 | 35230.9 | 57061.4 |
| fat | full | 112 | 112 | c-pr146 default | copy | 18161.1 | 30362.6 | 25252.9 | 13110.2 | 31871.2 |
| fat | full | 112 | 112 | c-pr146 default | empty | 18817.1 | 31340.4 | 23954.4 | 11511.9 | 32701.6 |
| fat | full | 112 | 112 | c-pr146 old_order | copy | 30274.8 | 35217.1 | 31450.4 | 28787.1 | 56875.9 |
| fat | full | 112 | 112 | c-pr146 old_order | empty | 31157.6 | 35770.9 | 32446.7 | 29370.6 | 43308.4 |
| fat | one-node | 28 | 28 | a-218dfad default | copy | 8767.8 | 5565.5 | 7642.1 | 5335.2 | 9872.3 |
| fat | one-node | 28 | 28 | a-218dfad default | empty | 5036.0 | 2531.3 | 3730.2 | 2479.8 | 5245.9 |
| fat | one-node | 28 | 28 | b-d9fea5f default | copy | 10336.5 | 12777.1 | 11716.1 | 10024.8 | 13366.6 |
| fat | one-node | 28 | 28 | b-d9fea5f default | empty | 6306.1 | 8403.9 | 7264.5 | 6268.5 | 9008.0 |
| fat | one-node | 28 | 28 | c-pr146 default | copy | 9109.1 | 9785.1 | 9443.3 | 8476.0 | 10196.3 |
| fat | one-node | 28 | 28 | c-pr146 default | empty | 4816.8 | 4559.0 | 4620.5 | 4061.7 | 5309.7 |
| fat | one-node | 28 | 28 | c-pr146 old_order | copy | 9022.7 | 9752.7 | 9604.7 | 8465.2 | 10833.9 |
| fat | one-node | 28 | 28 | c-pr146 old_order | empty | 5228.6 | 5829.1 | 5451.6 | 4831.3 | 6036.8 |

## Reading

1. **Old order vs new order at the same q (cpu, Rome).** The leading hypothesis is supported on this machine. At every full-scope cell where the old and new node sets differ, the 0.7.5 default (`b-d9fea5f`) is slower than the 0.6.1 line (`a-218dfad`) in warm copy and in the paired empty fork: at the reporter cell P=96 q=24, warm copy is 9.33 us old vs 15.05 us new (1.61x), empty fork 6.08 vs 13.39 us (2.20x); P=96 q=48 is 2.37x / 2.44x; P=128 q=8 is 2.52x / 2.46x (untrustworthy: ~2.1x pass-to-pass scatter on `b-d9fea5f` copy, see #2); P=128 q=16 is 1.74x / 3.71x; P=128 q=64 is 2.32x / 2.27x. At P=96 q=96 and P=128 q=128 both orders use 8 nodes but the participant-to-CPU mapping still differs, and new is still 2.05x / 2.03x slower in warm copy (2.07x / 1.95x empty). PR #146 (`c-pr146`) default is intermediate at many cells (P=96 q=24 1.37x old; q=48 1.50x; P=128 q=16 1.62x; q=32 1.33x; q=64 1.32x) and matches old at full width (P=96 q=96 1.08x; P=128 q=128 0.99x), while at P=128 q=8 it is 2.96x old with large pass/block scatter (pass medians 33.6/25.8 us, block range 17.8-34.2 us, vs `b-d9fea5f` 31.8/15.0 us). Holding P, q, shares and memory fixed and changing only PR #146's place order to the old node-round-robin `Places::List` (`c-pr146 old_order`) restores the old lane leaders (verified in `mapping.tsv.gz`) and restores old timing: `c_old/a` is 1.00-1.15 across all full-scope cells (P=96 q=24 1.06x, P=128 q=16 1.02x, P=128 q=64 1.04x), and 0.35-0.94x of PR #146 default across all seven cells where old and new node sets differ (P=96 q=16 0.94x, q=24 0.77x, q=48 0.77x, P=128 q=8 0.35x [noisy], q=16 0.63x, q=32 0.83x, q=64 0.79x). Note, however, the caveat in #4 below: `c-pr146 old_order` carries an extra cost or run-order bias on identical CPUs, so small differences between `c-pr146 default` and `c-pr146 old_order` (such as P=96 q=16 at 0.94x or P=128 q=128 at 1.16x) are not interpretable.

2. **Paired empty fork.** Most of the cpu gap follows the empty fork, not the copied bytes: at P=96 q=24 the warm-copy gap is 5.72 us while the empty-fork gap is 7.31 us; at P=128 q=16 it is 5.32 us vs 7.38 us; at P=128 q=64 12.13 us vs 9.62 us. Copy-minus-empty is ~3.0-4.5 us for old/old_order at P=96 q=24 and P=128 q=16 (and ~1.3-1.7 us at P=128 q=64), i.e. the actual 2.53 MiB copy cost is small and stable. At P=128 q=8 the combined copy gap (16.15 us) appears larger than the empty-fork gap (3.88 us), but **P=128 q=8 is untrustworthy due to ~2.1x pass-to-pass scatter** on `b-d9fea5f default` warm copy (31.85 us pass 1 vs 15.02 us pass 2, 2.12x; `c-pr146 default` warm copy also spans 17.80-34.22 us across blocks, pass medians 33.57 vs 25.81 us). In pass 2, `b-d9fea5f` copy-minus-empty is 15.02 - 6.28 = 8.74 us vs 10.55 - 2.60 = 7.95 us for `a-218dfad` (only a 0.79 us difference), and at the other small-q cell (P=128 q=16), copy-minus-empty is smaller for `b-d9fea5f` (2.40 us) than for `a-218dfad` (4.46 us). Therefore P=128 q=8 cannot be used as evidence of a small-q remote-NUMA/page-locality component; the reproducible cpu regression is predominantly fork/join overhead (group placement, parking, oversubscription), and the copy loop itself is unchanged.

3. **An order-independent 0.7.5 overhead is also visible.** In the one-node controls where old and new map every participant to the same CPU, new is still slower than old: cpu P=16 q=16 warm 6.54 vs 8.00 us (1.22x) and empty 2.37 vs 3.49 us (1.48x), with PR #146 default at 7.19 / 2.63 us (1.10x / 1.11x); fat P=28 q=28 (identical CPUs `0,4,8,...,108` for all arms) warm 7.64 vs 11.72 us (1.53x) and empty 3.73 vs 7.26 us (1.95x), PR #146 default 9.44 / 4.62 us (1.24x). So placement order explains the amplification on Rome, but not all of the 0.6.1 -> 0.7.5 difference.

4. **Fat node (Xeon 8280): node order is not a factor, and `c-pr146 old_order` carries a non-CPU-order confound.** Because the fat NUMA nodes are interleaved in CPU numbering, old and new orders produce the same leader node sets for every cell (`old_nodes_used == new_nodes_used` in `predictions.tsv`). Nevertheless `b-d9fea5f` is slower than `a-218dfad` in warm copy/empty fork on fat full-scope cells (warm 1.12-1.55x, empty 1.06-1.64x; e.g. P=96 q=24 warm 7.99 vs 10.82 us, empty 4.21 vs 6.87 us). Here PR #146 default is consistently faster than the old line on full-scope cells (warm 0.55-0.97x old; empty 0.55-0.99x). Critically, **at P=112 on the fat node, `c-pr146 default` and `c-pr146 old_order` ran on the exact same CPUs** (verified in `mapping.tsv.gz`: 0 differences in `observed_cpu`, `observed_node`, or `Exec::place(0)` across all five P=112 cells q=14, 28, 56, 65, 112 in both passes) **and still differ by up to 1.45x in warm copies** (q=56: 15.82 vs 22.92 us, 1.45x; warm range 1.11-1.45x across P=112; paired empty fork 1.28-1.54x, e.g. q=56 13.63 vs 20.65 us, 1.51x). In the harness source (`benchmarks/threadteam_144/harness/src/main.rs:780-797`), the only code difference between these two invocations is that `c-pr146 default` leaves `PoolBuilder::places` unset (using threadteam's default `Places::Threads` + `[ProcBind::Auto, ProcBind::Close]`), whereas `c-pr146 old_order` passes `builder.places(&[threadteam::Places::List(list)])` with a single-level list of P singleton mask-position entries (`old_order_positions`). Although `run.sbatch` alternates arm order across passes (pass 1 `default` then `old_order`, pass 2 `old_order` then `default`), `old_order` is slower in both passes (q=56 warm: pass 1 12.36 vs 21.31 us [1.72x], pass 2 20.39 vs 24.28 us [1.19x]; across P=112 warm `old_order/default` is 1.10-1.80x in pass 1 and 1.11-1.20x in pass 2, while `default` itself shifts upward from pass 1 to pass 2 by up to 1.77x at q=65). Thus `old_order` carries some other cost (from passing explicit single-level `Places::List` instead of default `Places::Threads`) or a run-order/drift bias, so **small differences between `c-pr146 default` and `c-pr146 old_order` are not interpretable** as pure CPU-order effects. Why PR #146 default beats old on fat, and why the explicit `Places::List` path is slower than `Places::Threads` there, remain open.

5. **Warm vs fresh (first touch).** Warm reuse gives a clean, repeatable ordering (most pass medians agree within ~10-15%, with larger pass scatter at P=128 q=8, P=96 q=16 and the one-node P=16 q=4 outlier). Fresh mode is dominated by page-fault/allocation cost: on cpu, per-pass medians range from ~0.16 ms to ~2.19 ms (combined medians ~0.17-1.82 ms) with huge pass-to-pass scatter (e.g. P=96 q=16 old pass 380.9 / 2190.7 us; P=96 q=24 `c-pr146 old_order` 316.1 / 706.5 us, while P=96 q=24 old is 283.4 / 234.1 us and new is 465.5 / 467.2 us; arm ordering varies, b/a 0.34-1.73), so no consistent order effect can be read from it. On fat full scope, fresh combined medians are ~0.17-0.52 ms and flat across arms (b/a 0.97-1.02), with large one-node scatter. Page placement/first-touch is therefore not isolated as the cause; the fresh numbers do not contradict the warm/empty result, but they cannot resolve page locality.

6. **Which hypothesis is supported, and what stays open.**
   - Supported on the Rome cpu node: the leading NUMA-node-order hypothesis (old node-round-robin vs new ascending mask order) changes the lane leaders' nodes (verified mapping) and accounts for the amplification; restoring only the place order on PR #146 restores old timing. The paired empty fork places most of the added time in fork/join overhead rather than the copy, pointing at group placement/parking/oversubscription (hypothesis 4) as the next inspection target.
   - Not supported as a complete explanation / methodological caveats: an order-independent 0.7.5 API/fork overhead remains in one-node controls with identical mapping, and on the fat node (where node sets are identical) the warm/empty regression still appears; PR #146's default removes it there. In addition, on fat at P=112 `c-pr146 default` and `c-pr146 old_order` ran on the same CPUs and still differ by up to 1.45x in warm copies (q=56: 15.8 vs 22.9 us), showing `old_order` carries another cost (`Places::List` vs default `Places::Threads` in `benchmarks/threadteam_144/harness/src/main.rs`) or a run-order bias, so small differences between those two arms are not interpretable.
   - Still open: the exact fork/join mechanism (dispatch-group placement vs parking vs oversubscription) is not separated; a small-q copy/page-locality component is not established (`P=128 q=8` is untrustworthy due to ~2.1x pass scatter on `b-d9fea5f`, 31.85 vs 15.02 us, and `P=128 q=16` shows smaller copy-minus-empty for `b-d9fea5f` than `a-218dfad`); first-touch/page placement is unresolved because fresh timing is noise-dominated on cpu; the secondary `domain_map` cache lead was not exercised (no nested fork); why PR #146 default is slower than d9fea5f at cpu P=128 q=8 is not resolved beyond pass scatter; why PR #146 default beats old and why explicit `Places::List` (`old_order`) is slower than `Places::Threads` on fat; and boost is not exposed on either node (cpu `governor`/`boost` missing, `meta.tsv` `1913.974-3344.458` MHz / `rows.tsv` medians `1996.271-3341.582` MHz; fat `boost` missing, `meta.tsv` min `1153.154` MHz and 162/312 rows below `4000` MHz down to `3299.065` MHz median / `1373.830` MHz min) with high load averages on both `--exclusive` nodes.
   - **The reporter's original 96-core Xeon (four contiguous 24-CPU nodes) is a different machine** from both ohtaka node types here (128-CPU AMD EPYC 7702 Rome with 8x16 nodes, and 112-thread Intel Xeon Platinum 8280 with 4 interleaved 28-CPU nodes). These runs test whether the mechanism transfers to ISSP; they do not measure that machine's absolute 28 us vs 50 us, and the original machine's cause remains open.

## Provenance and files

- `rows.tsv`: 624 measured rows = 312 from job 3288934 (cpu) + 312 from job 3288935 (fat), copied verbatim from ohtaka `~/work/threadteam-144/run-3288934/rows.tsv` (sha256 `1e3a6960b9dfdb2a08dcc0f7fefa169b4b2be73a076120afb9cb20e903cf0ced`) and `run-3288935/rows.tsv` (sha256 `5e4176b5118502086af20000c8d74aafae974cccae179610e76b839611418b8a`); combined file sha256 `f050744160998a74a51dacacc08df0e9c84c1568186990ef8032bbff351d50fc`.
- `predictions.tsv`: per-cell predicted old/new leader CPUs and node sets (208 rows: 104 cpu + 104 fat), combined from the two full runs.
- `meta.tsv`: per-invocation environment/topology/frequency/serial-copy metadata (32 rows).
- `mapping.tsv.gz`: per-lane observed CPUs/nodes, shares, predicted old/new CPUs and `Exec::place(0)` fields (8616 data rows), compressed; combined from the two full runs.
- Smoke job rows remain on ohtaka (`run-3288930`, `run-3288931`) as pipeline validation and are not part of the timing rows above. Logs remain on ohtaka under `~/work/threadteam-144/logs/`.
- Harness and submit scripts: `benchmarks/threadteam_144/` in this repository at `2afd68f6bcc8be59da1c6548e0a8f452445b1159`.
