# threadteam-rs#144 on ISSP ohtaka (step p323.1)

Harness and four Slurm jobs for the 24^4 f64 block-copy regression in
`tensor4all/threadteam-rs#144` (paired with an empty fork).  This directory
contains no downstream crate: the workload is a small Rust program that depends
only on `threadteam`.

## Revisions (full 40-hex)

Every row and report starts with the full 40-hex revision sha.

| label | threadteam-rs revision | API build feature |
|---|---|---|
| `a-218dfad` | `218dfad62f7d3758676693671eb28cc51f7e215c` (0.6.1 line) | `old_api` (`PinStrategy::Spread` default, no `Places`) |
| `b-d9fea5f` | `d9fea5f5b85ddc39d7e75e971362355ba97ed5df` (0.7.5) | `new_api` (`Places::Threads` + `[Auto, Close]` default) |
| `c-pr146` | `6c4536de491e157fd7cb5affed2857d124ed52ec` (PR #146 head `borrow-parent-placement` by Ryo-wtnb11; merged 2026-12-27T13:51:21Z as `fdc57b07825ba66746c43b9c9e85a3dfff460d2c` with the same tree; pinned PR head sha) | `new_api` |

All three arms use the same compiler, `--release`, and the same
`RUSTFLAGS="-C target-cpu=..."` per node type (`znver2` on Rome, `cascadelake`
on Xeon 8280).  The only API adaptation is the source-level `old_api` /
`new_api` cfg feature: 218dfad has `PinStrategy` and no `Places`/`proc_bind`,
while d9fea5f and PR #146 have `Places`/`ProcBind` and no `PinStrategy`.
`old_order` placement exists only on `new_api` (the old build's default is the
old node-round-robin order).

### Contains main

Current `tensor4all/threadteam-rs` main is
`fdc57b07825ba66746c43b9c9e85a3dfff460d2c` (PR #146 squash merge).  None of
the three pinned arms contains that main commit:

- `a-218dfad` (`218dfad62f7d3758676693671eb28cc51f7e215c`) is a historical
  ancestor of main (25 commits behind) and does **not** contain main
  `fdc57b07825ba66746c43b9c9e85a3dfff460d2c`.
- `b-d9fea5f` (`d9fea5f5b85ddc39d7e75e971362355ba97ed5df`) is a historical
  ancestor of main (1 commit behind) and does **not** contain main
  `fdc57b07825ba66746c43b9c9e85a3dfff460d2c`.
- `c-pr146` (`6c4536de491e157fd7cb5affed2857d124ed52ec`) contains pre-merge
  main `d9fea5f5b85ddc39d7e75e971362355ba97ed5df`, was squash-merged as
  `fdc57b07825ba66746c43b9c9e85a3dfff460d2c` with identical tree
  `7e9a402ccefacdc5849b3775c2dac567672b1635`, and does **not** contain that
  main commit or later main commits.

## Workload and timing boundary

- One contiguous block of `24^4 = 331,776` `f64` values (2,654,208 bytes,
  ~2.53 MiB) copied from a source initialized once before timing to a
  destination split into `q` contiguous bands, one band per copy lane.  The
  source (and the warm destination) is first-touched on the leader's home CPU
  `S[0]` by a helper thread pinned there, so every arm/placement process starts
  from the same page placement while the main thread keeps the whole affinity
  mask; the warm destination is allocated and initialized to `-1.0` element by
  element on `S[0]` so every page is faulted there, not by the copy lanes, and
  fresh destinations are first-touched by their lane writers.
- `P` is the pool/team budget; `q` copy lanes are forked with
  `Exec::fork_sized(&shares, ...)` using the same split as the downstream
  `split_leaves`: `q` shares `P/q + (l < P%q)`.  Child `l` runs on the first
  participant of its share (`split_raw`), as in #144.
- Every child does exactly **two reborrows** of its token
  (`child.reborrow()` twice, black-boxed), then copies its band.  The paired
  empty fork uses identical shares and the same two reborrows with an empty
  body.
- The team is held across calls (`Pool::builder().threads(P).build()` ->
  `into_team(P)` -> one root `Exec`; each call is `root.reborrow().fork_sized`).
- Timing boundary is the `fork_sized` call (copy + join).  For `fresh` mode a
  new anonymous `mmap` destination is created before the call and unmapped
  after it, so every destination page is first-touched by its writer inside
  the call; `warm` reuses one pre-touched destination.  `empty` has no copy.
  Correctness against a naive reference and the paired empty fork are checked
  outside timing before any timed block.
- Each measurement is a calibrated warm-up plus 11 blocks (50 ms each in the
  full jobs; 20 ms x 3 in the smokes); rows report median/min/max/p25/p75 and
  all block samples.  Full jobs run two passes in alternating arm order
  (`a,b,c,c-old` then `c-old,c,b,a`), tagged by `pass`.

## Placement variants

- `default`: 218dfad default `PinStrategy::Spread` (old node-round-robin over
  the affinity mask); d9fea5f / PR #146 default `Places::Threads` with
  `[ProcBind::Auto, ProcBind::Close]`.  `Auto` resolves `Close` when
  `P <= node capacity`, otherwise `Spread` over singleton CPU places.
- `old_order` (PR #146 only): `Places::List` of singleton **mask positions** in
  the old 0.6.1 node-round-robin order (first `P` entries of the old order over
  the process affinity mask).  This holds `P`, `q`, shares and memory policy
  fixed and changes only the place order, verifying whether the List restores
  the old lane leaders.
- Mapping is measured outside timing: each lane records its share, its
  `sched_getcpu()` CPU/node and (new API) `Exec::place(0)` node/domain fields;
  the harness asserts every observed lane CPU equals the prediction for the
  selected variant (old order for 218dfad / `old_order`, new default for
  d9fea5f / PR #146 default).

## Topology observed and used

`ssh ohtaka` login node (read-only `lscpu` and `numactl -H` only):

- **normal node type** (login node): `AMD EPYC 7702 64-Core Processor`,
  2 sockets x 64 cores, **SMT on** (`Thread(s) per core: 2`, 256 logical CPUs),
  **8 NUMA nodes** of 16 cores (32 hardware threads) each: node0 CPUs
  `0-15,128-143`, node1 `16-31,144-159`, ..., node7 `112-127,240-255`;
  `lscpu` reports `L3 cache: 16384K` (per L3/CCX cache instance; 4-core
  sharing groups).
- **normal compute node** (documented / previous F1cpu allocation): same
  2x EPYC 7702, **SMT off**, `nproc=128`, 8 NUMA nodes x 16 CPUs, 4-core L3
  sharing groups.
- **fat node** (documented specs, not the login node): 4x Intel Xeon Platinum
  8280, 4 sockets x 28 cores = **112 threads**, 4 NUMA nodes x 28 cores
  (SMT off).  The job records the actual `lscpu` / `numactl -H` in
  `run-<jobid>/job_facts.txt` and refuses to run if the node does not match.

The login node is the normal (AMD Rome) type, not the fat type.  No compute was
run on the login node.

## Grid per node type and why each cell is present

Predicted lane leaders (old node-round-robin vs new ascending/Spread order) on
the full node mask; `auto` cells record the `q` chosen by
`Exec::width_for(serial_copy_estimate, 1)` on that team (deduplicated with a
fixed cell if equal).

### Normal node (P up to 128; 8 NUMA nodes x 16 CPUs)

| P | q | old leader nodes | new leader nodes | why in the grid |
|---:|---:|---|---|---|
| 128 | 8 | `{0}` (1) | `{0..7}` (8) | half local node capacity (8 of 16): maximum old/new node difference |
| 128 | 16 | `{0}` (1) | `{0..7}` (8) | local node capacity (16): maximum old/new node difference |
| 128 | 32 | `{0,4}` (2) | `{0..7}` (8) | P/4 (owner grid): predicted leaders differ 2 vs 8 nodes |
| 128 | 64 | `{0,2,4,6}` (4) | `{0..7}` (8) | P/2 (owner grid): predicted leaders differ 4 vs 8 nodes |
| 128 | 128 | `{0..7}` (8) | `{0..7}` (8) | full width P (issue step 3): same node count, mapping differs |
| 128 | auto | chosen at run time | chosen at run time | automatic width (issue step 3) |
| 96 | 24 | `{0,4}` (2) | `{0..7}` (8) | reporter cell P=96 q=24 = P/4 (owner grid; 128-CPU mask) |
| 96 | 16 | `{0,2,4,6}` (4) | `{0..7}` (8) | local node capacity (16) at P=96 |
| 96 | 48 | `{0,2,4,6}` (4) | `{0..7}` (8) | P/2 at reporter P=96 (owner grid) |
| 96 | 96 | `{0..7}` (8) | `{0..7}` (8) | full width q=96 at P=96 (same node count, mapping differs) |
| 96 | auto | chosen at run time | chosen at run time | automatic width at reporter P=96 |
| 16 | 4 | `{0}` (1) | `{0}` (1) | one-node control P=16 q=4 (P/4), mask 16 CPUs |
| 16 | 8 | `{0}` (1) | `{0}` (1) | one-node control P=16 q=8 (P/2), mask 16 CPUs |
| 16 | 16 | `{0}` (1) | `{0}` (1) | one-node control P=16 q=16 (local capacity/full width, same q as cross-node q=16) |
| 16 | auto | chosen at run time | chosen at run time | one-node control automatic width |

### Fat node (P up to 112; 4 NUMA nodes x 28 CPUs)

| P | q | old leader nodes | new leader nodes | why in the grid |
|---:|---:|---|---|---|
| 112 | 14 | `{0}` (1) | `{0..3}` (4) | half local node capacity (14 of 28): maximum old/new node difference |
| 112 | 28 | `{0}` (1) | `{0..3}` (4) | P/4 = local node capacity (28): predicted leaders differ 1 vs 4 nodes |
| 112 | 56 | `{0,2}` (2) | `{0..3}` (4) | P/2 (owner grid): predicted leaders differ 2 vs 4 nodes |
| 112 | 112 | `{0..3}` (4) | `{0..3}` (4) | full width P (issue step 3): same node count, mapping differs |
| 112 | auto | chosen at run time | chosen at run time | automatic width (issue step 3) |
| 96 | 24 | `{0}` (1) | `{0..3}` (4) | reporter cell P=96 q=24 on 112-CPU mask (owner grid) |
| 96 | 28 | `{0,1,2,3}` (4) | `{0..3}` (4) | local node capacity (28) at P=96: uneven shares, mapping differs |
| 96 | 48 | `{0,2}` (2) | `{0..3}` (4) | P/2 at reporter P=96 (owner grid) |
| 96 | 96 | `{0..3}` (4) | `{0..3}` (4) | full width q=96 at P=96 (same node count, mapping differs) |
| 96 | auto | chosen at run time | chosen at run time | automatic width at reporter P=96 |
| 28 | 7 | `{0}` (1) | `{0}` (1) | one-node control P=28 q=7 (P/4), mask 28 CPUs |
| 28 | 14 | `{0}` (1) | `{0}` (1) | one-node control P=28 q=14 (P/2), mask 28 CPUs |
| 28 | 28 | `{0}` (1) | `{0}` (1) | one-node control P=28 q=28 (local capacity/full width, same q as cross-node q=28) |
| 28 | auto | chosen at run time | chosen at run time | one-node control automatic width |

## Rehearsal on evo (correctness only, no timing claims)

Built all three revisions (`old_api` for 218dfad, `new_api` for d9fea5f and
PR #146) with rustc 1.99.0 on evo (12 CPUs, 1 NUMA node), pinned to the slot's
single-NUMA-node affinity `4-11`.  All three builds succeeded; the harness ran
mapping + warm/fresh naive-reference correctness + paired empty fork + the
timed loop for all arms (including `old_order` on PR #146) with zero panics
and every observed lane CPU matching the predicted mapping.  A 3-cell
rehearsal with 50 ms x 11 blocks took 6.65 s (cold build ~35 s per arm); the
full grid (15 normal / 14 fat cells x 4 arm/placement combos x 3 workloads x
2 passes) is estimated at ~4.5 min of timing plus ~2 min of builds on evo,
comfortably inside the 15 min smoke / 30 min full limits (smoke uses 20 ms x
3 blocks and one pass).  No timing numbers are reported from the
rehearsal.

## Slurm jobs (four sbatch lines, 1.5 node-hour hard cap)

Dry run first: `./submit.sh --dry-run` stages `~/work/threadteam-144/` on
ohtaka, clones/fetches `threadteam-rs` (all three commits), and runs
`sbatch --test-only` on the smoke lines (and on the full lines with their
recorded `afterany` dependency once `--submit-smoke` has recorded job IDs).
`./submit.sh --submit-smoke` dry-runs and submits only the two smoke jobs,
records their job IDs in `~/work/threadteam-144/smoke-jobids`, and clears stale
PASS markers.  After both smokes finish, `./submit.sh --submit-full` reads those
IDs, dry-runs and submits the two full jobs with
`--dependency=afterany:<smoke_cpu_jobid>:<smoke_fat_jobid>` (afterany, never
afterok).  In addition, `run.sbatch` in full mode exits early (exit 3) unless
both `~/work/threadteam-144/smoke-cpu.PASS` and
`~/work/threadteam-144/smoke-fat.PASS` contain `PASS`; a smoke job writes its
PASS marker only after its whole pipeline succeeds.  The four lines (also
printed by `./submit.sh --print`, with the recorded IDs substituted when
available; `<smoke_cpu_jobid>` / `<smoke_fat_jobid>` are the IDs printed by
`--submit-smoke`):

```bash
sbatch -p i8cpu -N 1 -n 1 -c 128 --exclusive --time=00:15:00 -J tt144-smoke-cpu -D $HOME/work/threadteam-144 -o $HOME/work/threadteam-144/logs/%x.%j.out -e $HOME/work/threadteam-144/logs/%x.%j.err $HOME/work/threadteam-144/run.sbatch smoke cpu
sbatch -p i1fat -N 1 -n 1 -c 112 --exclusive --time=00:15:00 -J tt144-smoke-fat -D $HOME/work/threadteam-144 -o $HOME/work/threadteam-144/logs/%x.%j.out -e $HOME/work/threadteam-144/logs/%x.%j.err $HOME/work/threadteam-144/run.sbatch smoke fat
sbatch -p F1cpu -N 1 -n 1 -c 128 --exclusive --time=00:30:00 -J tt144-cpu-1 --dependency=afterany:<smoke_cpu_jobid>:<smoke_fat_jobid> -D $HOME/work/threadteam-144 -o $HOME/work/threadteam-144/logs/%x.%j.out -e $HOME/work/threadteam-144/logs/%x.%j.err $HOME/work/threadteam-144/run.sbatch full cpu
sbatch -p F2fat -N 1 -n 1 -c 112 --exclusive --time=00:30:00 -J tt144-fat-1 --dependency=afterany:<smoke_cpu_jobid>:<smoke_fat_jobid> -D $HOME/work/threadteam-144 -o $HOME/work/threadteam-144/logs/%x.%j.out -e $HOME/work/threadteam-144/logs/%x.%j.err $HOME/work/threadteam-144/run.sbatch full fat
```

Compute-node builds try `cargo build --release --offline` first and fall back
only if network is available, so `~/.cargo` on ohtaka must contain the Rust
toolchain (`~/.cargo/bin/rustc`, `~/.cargo/bin/cargo`) and cached crate sources
for the harness (`cargo fetch` in the staged harness on the login node before
submitting).

Hard walltime cap: `0:15 + 0:15 + 0:30 + 0:30 = 1.5 node-hours` (billing is
actual run time).  Each job is one `--exclusive` node:

- `tt144-smoke-cpu` / `tt144-smoke-fat`: build all three arms; full grid
  mapping + correctness + paired empty fork + short timing (20 ms x 3 blocks,
  one pass) on `cpu` / `fat`, validating the full pipeline inside 15 min, then
  write the corresponding smoke PASS marker.
- `tt144-cpu-1` / `tt144-fat-1`: gated on both smoke PASS markers and both
  smoke jobs via `afterany`; build all three arms; full grid timing
  (50 ms x 11 blocks, two alternating passes, full + one-node scopes) on the
  normal / fat node type.

Results are written on ohtaka under `~/work/threadteam-144/run-<jobid>/`
(never in the worker slot): `rows.tsv` (timing), `mapping.tsv` (per-lane
shares, predicted and observed CPU/node, `Exec::place(0)` for new API),
`predictions.tsv` (per-cell predicted leaders/nodes), `meta.tsv` (header and
one row per invocation: environment, allowed CPUs, NUMA node cpulists, MHz
before timing, serial copy estimate) and `job_facts.txt` (`lscpu`,
`numactl -H`, rustc/cargo, load).  Every TSV row begins with the full 40-hex
threadteam revision sha; `rows.tsv` also carries per-measurement MHz before and
after timing.
