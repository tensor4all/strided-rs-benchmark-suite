# Kernel scaling

Coverage for [tensor4all/strided-rs#269](https://github.com/tensor4all/strided-rs/issues/269):
elementwise, ternary select and clamp, reduction, and structural copy kernels measured through the erased
entries, the typed entries, and a raw pointer baseline, at 1 and 4 threads,
next to Julia Base and Strided.jl. A gate script turns the four defect classes
of the issue into threshold checks:

| Defect in #269 | Cases that expose it | Gate |
|---|---|---|
| Erased elementwise entries dispatch the op per element | `ew_*` erased and erased_uninit versus typed and raw | (b), (c) |
| Parallel reduce paths use a scalar single accumulator leaf | `red_*_all_*`, `red_*_axis0_*` versus raw 8 lane accumulators | (a), (c) |
| Contiguous axis reductions with a strided output take the scalar general path | `red_*_axis1_*` (and axis0 with its compact output) | (b), (c), (d) |
| CopyPlan structural ops have no parallel branch | `copy_*` at 4T versus 1T | (a) |
| Erased select validated the bool predicate with a byte by byte `find` (2/3 of its time) and erased clamp tested NaN at each of the maximum and minimum steps; both only visible past the LLC ([strided-rs#277](https://github.com/tensor4all/strided-rs/pull/277)) | `ter_select_*`, `ter_clamp_*` erased_uninit versus typed and raw | (b), (c) |

The single-axis erased plans of
[strided-rs-benchmark-suite#45](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/45)
(`ErasedScanPlan`, `ErasedArgReducePlan`, `ErasedNormPlan`, strided-basic
0.4.6) get their own families: `scan_*`, `arg*` and `norm_*`. They have no
typed plan counterpart, so each row pairs the erased plan with a raw pointer
loop and, where Base has the operation, with Julia.

## Files

- `kernel_scaling.rs`: Rust binary (`[[bin]] kernel_scaling`, feature `parallel`).
- `kernel_scaling.jl`: Julia counterpart with the same case names and shapes.
- `run.sh`: builds against any strided-rs tree, writes the CSVs, and writes the
  row manifest (`manifest_<language>_<threads>t.csv`) of every run beside it.
- `gate.py`: reads the CSVs and the manifests, prints a table, and exits nonzero
  on flags (Python stdlib only).
- `test_gate.py`: the gate's own tests (`python3 -m unittest test_gate` in this
directory; no third-party dependency).
- `recompute_tmul_medians.py`: verifies committed `rep1/`–`rep5/` CSVs against `run.log`, recomputes `median_over_5_reps/*.csv`, and checks the summary table in `results/p222-2-tmul-evo2-45a45d95cae8.md` (`--check` verifies without rewriting; Python stdlib only).

## Building against a strided-rs tree

The suite `Cargo.toml` uses the published strided 0.7.0 crates. To measure any
strided-rs checkout without editing tracked files, `run.sh` writes a standalone
manifest under `target/kernel-scaling/<rev>/` (gitignored) whose only path
dependency is `$STRIDED_RS_DIR/strided-kernel` with features `parallel,simd`.
The strided-rs revision is taken from `git rev-parse` in that tree, suffixed
with `-dirty` when it has uncommitted tracked changes, compiled into the binary,
printed in its header, and used in the output directory name
`data/results/kernel-scaling-<rev>/`. `RUSTFLAGS` defaults to
`-C target-cpu=native`.

```sh
page=benchmarks/strided_benchmarks/kernel_scaling
export STRIDED_RS_DIR=/path/to/strided-rs

$page/run.sh build            # compile only
$page/run.sh check 4          # correctness of every case at 4T, no timing
$page/run.sh rust 1           # data/results/kernel-scaling-<rev>/rust_1t.csv
$page/run.sh rust 4           # data/results/kernel-scaling-<rev>/rust_4t.csv
$page/run.sh julia 1          # data/results/kernel-scaling-<rev>/julia_1t.csv
$page/run.sh julia 4          # data/results/kernel-scaling-<rev>/julia_4t.csv
python3 $page/gate.py data/results/kernel-scaling-<rev>
```

Each `rust` and `julia` run also writes `manifest_<language>_<threads>t.csv`
next to its CSV: the `case,variant,threads` row set the harness covers,
printed with `--manifest` (which ignores `BENCH_FILTER`, so the manifest
describes the whole harness even when the run was filtered). The gate treats
that set as the expected rows of the run, so a crash, a killed run or a filter
that leaves a declared row unmeasured fails instead of passing silently. A
manifest can also be written on its own with `run.sh manifest [T]` or
`run.sh manifest-julia [T]`.

Run the four timing commands one after another, never concurrently, on a quiet
host. On Linux the runs are pinned with `taskset -c ${CPUS:-0-(T-1)}`. On macOS
`taskset` does not exist and the script says that pinning was not applied.
`OUTPUT_DIR` overrides the result directory. Julia uses `julia --project=.`
at the suite root (Strided 2.6.1, StridedViews 0.5.2 from `Manifest.toml`; Julia
1.13.4 in the recorded run below). Those four commands produce a single rep
(`BENCH_RUNS=11` inner samples per CSV); to reproduce the committed 5-rep
`tmul_` layout (`rep1/`–`rep5/`, `run.log`, and `median_over_5_reps/*.csv`),
see [Reproducing the 5-rep layout](#reproducing-the-5-rep-layout) below.

With a local strided-rs checkout patched in (see the top-level README), the binary can also be built in tree:
`cargo build --release --features parallel --bin kernel_scaling`, then
`target/release/kernel_scaling --threads 4 [--time]`.

### Binary options

| Setting | Default | Meaning |
|---|---|---|
| `--threads N` | required | thread budget, enforced (see below) |
| `--time` | off | without it every case runs once and is checked; with it the CSV is printed |
| `--manifest` | off | run every case once (correctness checks included) and print `case,variant,threads`; ignores `BENCH_FILTER`; exclusive with `--time` |
| `BENCH_RUNS` | 11 | timed samples per row; the median is reported |
| `BENCH_WARMUP` | 2 | untimed warmup calls per row |
| `KERNEL_SCALING_SHRINK` | 1 | divides every 2D extent by S and every 1D length by S squared (smoke runs, for example 16) |
| `BENCH_FILTER` | empty | only cases whose name contains this substring |

The Julia script reads the same environment variables and `--time`.

### Thread enforcement

The Rust binary builds one `strided_kernel::Pool` with exactly N workers (none
at 1T) and mints an `Exec` token per call: `Exec::serial()` at 1T and
`Exec::new(&pool, N)` otherwise, passed by value as the last argument of every
strided entry. The raw baselines fan out through `Exec::for_ranges` on the same
pool. Nothing reads `RAYON_NUM_THREADS` or the global Rayon pool. Before any
case the binary asserts that a 4M element typed `map_into` probe touched at
most N distinct threads and that the process has at most N + 1 OS threads
(`/proc/self/status` on Linux, `ps -M` on macOS). The header line on stderr
prints these. The caller is outside the pool by default (as an engine calls
strided); `KERNEL_SCALING_IN_POOL=1` runs the body on a pool worker through
`Exec::external`, which removes the per-call pool entry (about 8 us at 4T). For
example:

```
# threads: requested=4 probe_workers=4 os_threads=5
```

The Julia script asserts `Threads.nthreads() == JULIA_NUM_THREADS` and sets
`Strided.set_num_threads(N)`.

## Protocol

Inputs, outputs, erased descriptors, compiled plans, and views are created
before timing. Each row is `BENCH_WARMUP` untimed calls followed by
`BENCH_RUNS` timed calls; the median is reported. Inputs and outputs pass
through `black_box`. After each variant is timed its output is compared on
every element with a plain sequential reference (exact for elementwise f64,
copies and max/min, relative 1e-12 for complex elementwise, relative 1e-9 for
sum and prod). Check mode runs the same comparisons with a single call.
The typed axis rows write into a destination allocated in `prepare`
(`reduce_axis_into`), so their timed region holds no output allocation. The
allocating `reduce_axis` entry returns a freshly allocated `StridedArray` and is
measured separately as the `allocating` variant, whose allocation is inside its
timed region by construction of the API.

CSV columns: `case,variant,threads,median_ns,samples`.

## Cases

Sizes are nominal (`KERNEL_SCALING_SHRINK=1`). All arrays are column major f64
unless stated.

| Family | Case | Shape |
|---|---|---|
| Elementwise | `ew_{add,sub,mul,div,max,min,neg,abs}_f64_contig` | 1D, 33554432 elements |
| Elementwise | `ew_{add,sub,mul,div,max,min,neg,abs}_f64_trans` | 8192 x 4096; lhs is row major (strides `[4096, 1]`), rhs and destination column major |
| Elementwise | `ew_{add,mul,div,neg,conj,abs}_c64_contig` | 1D, 33554432 Complex64 (abs writes f64) |
| Elementwise | `ew_conj_c64_trans` | 8192 x 4096 Complex64, transposed source |
| Cast | `cast_f64_i32_{contig,trans}` | 1D, 33554432 elements; 8192 x 4096 with the source row major and destination column major; checked `f64 -> i32` range validation |
| Ternary | `ter_{select,clamp}_f64_contig` | 1D, 33554432 elements |
| Ternary | `ter_{select,clamp}_f64_trans` | 8192 x 4096; the first operand (predicate or x) is row major, the other operands and the destination column major |
| Reduction | `red_{sum,prod,max,min}_{all,axis0,axis1}_{8192x4096,2048x2048}` | column major source; axis0 reduces the contiguous axis, axis1 the strided axis |
| Scan | `scan_cumsum_{unit,strided}_2048x2048`, `scan_cumprod_{unit,strided}_2048x2048` | column major f64, 2048 x 2048; the scan axis is 0 (unit stride) or 1 (stride 2048) |
| Scan | `scan_cumsum_excl_unit_2048x2048`, `scan_cumsum_rev_unit_2048x2048` | the `ScanOptions` flags once each (exclusive, reverse); Base has no counterpart, so these rows have no Julia variant |
| Arg-reduction | `arg{max,min}_{unit,strided}_2048x2048`, `arg{max,min}_abs_unit_2048x2048` | 2048 x 2048 f64 in, one `i64` index per line out |
| Fused norm | `norm_{layer,rms}_{unit,strided}_2048x2048` | 2048 x 2048 f64 with weight and bias along the operation axis, `eps = 1e-5` |
| Transposed multiply | `tmul_{f64,c64}_{2048x2048,32x32x32x32}_{bt,at}` | destination and one operand column major, the other operand row major relative to the destination: `bt` transposes the rhs (B), `at` the lhs (A). Rank 4 reverses all four strides |
| Structural | `copy_slice_step2` | 8192 x 4096 to 4096 x 4096, step `[2, 1]` |
| Structural | `copy_reverse_axis0`, `copy_reverse_axis1` | 4096 x 4096 |
| Structural | `copy_concat_axis0`, `copy_concat_axis1` | two halves into 4096 x 4096 |
| Structural | `copy_dynslice_rank1` | length 33554432 operand, 16777216 window, start 5592405 |
| Structural | `copy_dynslice_rank2` | 4608 x 4608 operand, 4096 x 4096 window, starts `[100, 200]` (i64) |
| Structural | `copy_pad` | 4000 x 4000 padded by 48 on every side to 4096 x 4096, fill 0 |
| Replay | `replay_crop_r2` | rows 128..3968 of every column of a stored 4096 x 4096 block, into a compact 3840 x 4096 destination |
| Replay | `replay_reverse_r2` | 4096 x 4096, source axis 0 reversed (strides `[-1, 4096]`) |
| Replay | `replay_perm_r4` | 64^4, destination column major, source axes reversed (strides `[262144, 4096, 64, 1]`) |
| Replay | `replay_perm_r8` | 8^8, destination column major, source axes reversed |

Binary max and min are NaN propagating, matching `ErasedZipOp::Maximum` and
`Minimum`; the typed and raw closures use the same function.

Select reads a bool predicate with the irregular pattern `(i*7919)%13 < 6`
(0 based `i`), picking the lhs generator where true and the rhs generator
otherwise. Clamp reads x from the lhs generator with a NaN at every 1021st
element and full arrays `lo = -0.25`, `hi = 0.25` (the lhs generator hits both
bounds exactly, so ties are exercised). The typed and raw closures use the
strided semantics: `raised = lo >= x ? lo : x`, `lowered = hi <= raised ? hi :
raised`, and NaN when any operand is NaN. Julia `clamp` agrees on these inputs
because only x carries NaN.

## Variants

| Variant | Rust entry | Julia API |
|---|---|---|
| `raw` | slice loops the compiler vectorizes (three input slices for select and clamp; casts validate the range in a branchless fold before converting), split into contiguous chunks over the same Rayon pool; 64 x 64 tiles for transposed reads; 8 lane accumulators (with a NaN flag for max/min) for reductions; `copy_nonoverlapping` or per column loops for copies. The `scan_*`, `arg*` and `norm_*` rows (`raw` is their only loop baseline) are one sequential per-line fold / arg / norm loop over a line of the operation axis, with the lines fanned out across the same pool — one accumulator per line, no vector accumulator | |
| `typed` | `zip_map2_into`, `map_into`, `cast_into`, `zip_map3_into` (select, clamp), `reduce`, `reduce_axis_into` (axis rows, destination allocated in `prepare`), `SlicePlan`, `ReversePlan`, `ConcatenatePlan`, `DynamicSlicePlan`, `PadPlan` with an `Exec` token | |
| `allocating` | `reduce_axis`, which allocates its output `StridedArray` inside the timed region (reduction axis rows only; the allocating counterpart of `julia_alloc`). Reported but not gated: it is not comparable to the preallocated rows | |
| `erased` | `erased_zip_into`, `erased_map_into`, `erased_cast_into` (select and clamp have no initialized erased entry), `ErasedReducePlan::compile` or `compile_axes`, `Erased{Slice,Reverse,Concatenate,DynamicSlice,Pad}Plan::execute`, `ErasedScanPlan`, `ErasedArgReducePlan`, `ErasedNormPlan` (compiled before timing) | |
| `erased_uninit` | `erased_zip_into_uninit`, `erased_map_into_uninit`, `erased_cast_into_uninit`, `erased_select_into_uninit`, `erased_clamp_into_uninit` (elementwise, cast and ternary only) | |
| `mul_into` | `mul_into` with an `Exec` token (`tmul_*` only) | |
| `replay` | `replay_copy_raw` with an `Exec` token (`replay_*` only); `typed` on these rows is `CopyPlan::execute`, compiled before timing, on the same layout | |
| `replay_uninit` | `replay_copy_raw_uninit` into an uninitialized destination (`replay_*` only) | |
| `zip_map2_into` | `zip_map2_into` with the closure `x * y` with an `Exec` token (`tmul_*` only) | |
| `julia_base` | | elementwise: `out .= f.(a, b)` into a preallocated array; cast: `out .= cast_i32.(a)` with `cast_i32(x) = trunc(Int32, x)`; ternary: `out .= ifelse.(p, a, b)`, `out .= clamp.(x, lo, hi)`; reductions: `sum(A)` etc. for all, `sum!(out, A)` etc. for dims |
| `julia_strided` | | elementwise, ternary, cast, and copies: `@strided so .= ...` on `StridedView`s (cast: `@strided so .= cast_i32.(sa)` with the same `trunc(Int32, x)`); reductions: `sum(StridedView(A))` for all, `sum!(StridedView(out), StridedView(A))` for dims |
| `julia_alloc` | | allocating Base call: `sum(A; dims=d)`, `cumsum`/`cumprod(A; dims=d)`, `argmax`/`argmin(A; dims=d)`, `A[1:2:end, :]`, `reverse(A; dims=d)`, `vcat` or `hcat`, `A[s+1:s+W, ...]` |
| `julia_copyto` | | copies: `copyto!(out, view(A, ...))`; concat: two `copyto!` into views of `out`; pad: zero the four border strips, then `copyto!` the interior |

The Julia reductions use `sum`, `prod`, `maximum`, `minimum` and their
in place forms. Julia has no pad or dynamic slice primitive, so those rows use
the preallocated copies listed above. Base has no exclusive or reverse
`cumsum`, no magnitude `argmax`/`argmin` and no fused layer/RMS norm with
weight and bias, so `scan_cumsum_{excl,rev}_*`, `arg{max,min}_abs_*` and
`norm_*` are plain `@inbounds` loops over one line at a time (`julia_base`),
checked against the same reference; keeping the two loop nests specialised
with a `Val` axis (see `axget`/`axset!` in `kernel_scaling.jl`) is what makes
them comparable rather than dispatch-bound.

## Gate

```sh
python3 benchmarks/strided_benchmarks/kernel_scaling/gate.py DIR... [--suite LANG:THREADS[,...]] [--report-only] [--partial --manifest FILE]
```

A run directory is the normal argument: one run of the complete suite
(`<language>_<threads>t.csv` beside `manifest_<language>_<threads>t.csv`). Each
directory is checked against its own manifests, so a row missing from the first
of two directories is flagged even when the second has it. A loose CSV
argument carries no manifest, so it is refused without `--report-only`: a
selected subset needs `--partial --manifest FILE`, and a historic record
without manifests can only be gated with `--report-only` (which skips the
row-set layer and says so).

Strided variants are `typed`, `erased`, `erased_uninit`, `mul_into`, `zip_map2_into`,
`replay`, and `replay_uninit`. `allocating` is printed as a column but is
deliberately absent from that list: it performs the output allocation the others
do not, so a ratio against `typed` or `raw` would measure the harness's semantics
rather than a kernel. Flags:

| Flag | Condition | Default |
|---|---|---|
| (a) | a strided variant is not at least 1.3x faster at 4T than at 1T, for cases whose 1T median is at least 1 ms (tensor sized); the raw scaling of the same case is printed for context | `--scaling 1.3 --threads 4 --min-scaling-ns 1e6` |
| (b) | a non-typed strided variant is more than 1.25x slower than typed at the same thread count | `--erased 1.25` |
| (b2) | typed is more than 1.25x slower than the exact `erased` variant at the same thread count | opt-in: `--typed-erased-check --typed-erased 1.25` |
| (c) | a strided variant is more than 1.5x slower than `raw` at the same thread count | `--raw 1.5` |
| (d) | a strided variant is more than 2x slower than the fastest Julia variant at the same thread count | `--julia 2.0` |
| (m) | a row of the run's manifest, or a whole `(language, threads)` run of the expected run set (rust and julia at 1T and 4T unless `--suite` says otherwise), is absent | always on; `--suite rust:1,rust:4,julia:1,julia:4` |
| (x) | a CSV row that its run's manifest does not declare (a stale manifest) | always on |

The row-set checks (tensor4all/strided-rs-benchmark-suite#41) are what stop the
false pass the issue recorded: a CSV holding a single `typed/1T` row used to
print `no flags` and exit 0. A complete run now has to cover the manifest of
every one of its runs, and every directory is validated against its own
manifests; the gate also refuses a directory whose run has no manifest and
says how to regenerate one, with `OUTPUT_DIR=<dir>` so that the manifest lands
in the directory being gated (`run.sh manifest [T]`, `run.sh manifest-julia
[T]`; without `OUTPUT_DIR` run.sh writes to
`data/results/kernel-scaling-<rev>`). `--suite` sets the expected run set, so a
recording at another thread pair or a single-thread smoke directory is complete
for its own profile (`--suite rust:1`). A selected subset (a filtered or
single-thread smoke run) is only accepted as `--partial --manifest FILE`,
which prints `scope: partial` and checks that explicit row set instead of the
suite; `--report-only` on a historic result directory without manifests reports
that the row-set check was skipped rather than aborting, since its exit code is
advisory anyway. `test_gate.py` holds the tests of both layers, including a run
on the committed gate demo of the recorded one-row false pass.

`--min-ns` skips (b), (b2), (c) and (d) when the numerator is below that many ns
(default 0). (b2) applies only when both `typed` and `erased` are present;
`--typed-erased` alone does not enable it. `--filter` restricts to matching cases. The script exits 1 when
anything is flagged unless `--report-only` is given.

## Transposed multiply rows

The `tmul_*` rows ([strided-rs#285](https://github.com/tensor4all/strided-rs/pull/285))
cover the case where `mul_into` leaves a transposed input to the blocked
kernel instead of the contiguous range fast path. They need strided-rs at or
after `0a94a7a` (on `main` since `af851bf`; measured against `7baaad2` for the
smoke check). The suite `Cargo.toml` uses the published strided 0.7.0 crates, so there is no
pin to bump here; point `STRIDED_RS_DIR` at a checkout that contains `0a94a7a`. They also serve as the baseline for the
`compute_block_sizes` tile tuning follow-up. The 5-rep baseline timing pass on
`evo2` (`strided-rs` `45a45d95cae8`, 2026-12-07) is recorded in
[results/p222-2-tmul-evo2-45a45d95cae8.md](results/p222-2-tmul-evo2-45a45d95cae8.md).
The gate applies (a) and (d) to `mul_into` and `zip_map2_into`; these rows have
no `raw` or `erased` variants.

### Reproducing the 5-rep layout

The committed `tmul_` results directory
(`results/p222-2-tmul-evo2-45a45d95cae8/`) has three parts:

- `rep1/` through `rep5/`, each containing `rust_1t.csv`, `rust_4t.csv`,
  `julia_1t.csv`, and `julia_4t.csv` (written by `run.sh`'s `tee "$csv"`).
- `run.log`, capturing the full sequential session via `tee` (telemetry header
  and footer, per-rep `START`/`DONE` markers, and each command's `[stderr]` and
  `[stdout]` lines).
- `median_over_5_reps/{rust,julia}_{1t,4t}.csv`, the per-row medians across the
  5 reps computed by `recompute_tmul_medians.py` (CRLF line endings from
  Python's `csv.writer`).

Two measurement details matter before running:

- **CPU pinning (`taskset`)**: on Linux, `run.sh` pins every Rust and Julia
  invocation with `taskset -c "${CPUS:-0-$((threads - 1))}"` (`0-0` at 1T and
  `0-3` at 4T by default). Pick idle cores inside a single L3/CCD domain
  (check `lscpu -e` and `top`) and set `CPUS` explicitly so 1T and 4T do not
  migrate across CCDs. The committed `evo2` pass pinned 1T to `CPUS=2`
  (`taskset -c 2`) and 4T to `CPUS=0-3` (`taskset -c 0-3`), with
  `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`, and `JULIA_NUM_THREADS` matching the
  thread count. On macOS, `taskset` is unavailable and `run.sh` reports that
  pinning was not applied.
- **`BENCH_RUNS=11` vs. 5 reps**: these are two separate levels of repetition.
  `BENCH_RUNS=11` (after `BENCH_WARMUP=2` untimed calls) is the number of timed
  samples **inside a single process invocation**; each `rep<k>/*.csv` row
  records the median of those 11 samples (`samples=11`). The 5-rep outer loop
  runs five independent sequential passes (`rep1/`–`rep5/`, strict order
  `Rust 1T -> Rust 4T -> Julia 1T -> Julia 4T`, never concurrently) to expose
  run-to-run variation across process launches and memory placements;
  `recompute_tmul_medians.py` then takes the median of those 5 per-rep medians
  and writes `median_over_5_reps/*.csv` with `samples=5`.

On a quiet host (with the `strided-rs` checkout clean and committed), run the
5-rep loop in bash and capture `run.log` with `tee`:

```bash
set -euo pipefail

page=benchmarks/strided_benchmarks/kernel_scaling
export STRIDED_RS_DIR=/path/to/strided-rs
rev=$(git -C "$STRIDED_RS_DIR" rev-parse --short=12 HEAD)
out="data/results/tmul-$(hostname -s)-$rev"
mkdir -p "$out/median_over_5_reps"

# Pick idle cores within one L3/CCD domain (inspect `lscpu -e` and `top`).
# The committed evo2 pass used CPUS_1T=2 and CPUS_4T=0-3.
CPUS_1T=2
CPUS_4T=0-3

# Build once before timing so rep1 does not pay compilation cost.
BENCH_FILTER=tmul_ "$page/run.sh" build

log_run() {
  local rep=$1 lang=$2 threads=$3 cpus=$4
  local tag="${lang^^} ${threads}T"
  local tmp_out tmp_err
  tmp_out=$(mktemp)
  tmp_err=$(mktemp)
  echo "--- REP $rep $tag (taskset -c $cpus, RAYON_NUM_THREADS=$threads, OMP_NUM_THREADS=$threads) START $(date -Iseconds) ---"
  OUTPUT_DIR="$out/rep$rep" \
    CPUS="$cpus" \
    BENCH_FILTER=tmul_ \
    BENCH_RUNS=11 \
    BENCH_WARMUP=2 \
    KERNEL_SCALING_SHRINK=1 \
    RAYON_NUM_THREADS="$threads" \
    OMP_NUM_THREADS="$threads" \
    "$page/run.sh" "$lang" "$threads" >"$tmp_out" 2>"$tmp_err"
  sed 's/^/[stderr] /' "$tmp_err"
  sed 's/^/[stdout] /' "$tmp_out"
  rm -f "$tmp_out" "$tmp_err"
  echo "--- REP $rep $tag DONE $(date -Iseconds) ---"
}

{
  echo "=== TELEMETRY START ($(date -Iseconds)) ==="
  echo "strided_rs_commit=$(git -C "$STRIDED_RS_DIR" rev-parse HEAD)"
  echo "benchmark_suite_commit=$(git rev-parse HEAD)"
  echo "nproc=$(nproc)"
  for rep in 1 2 3 4 5; do
    log_run "$rep" rust  1 "$CPUS_1T"
    log_run "$rep" rust  4 "$CPUS_4T"
    log_run "$rep" julia 1 "$CPUS_1T"
    log_run "$rep" julia 4 "$CPUS_4T"
  done
  echo "=== TELEMETRY END ($(date -Iseconds)) ==="
} | tee "$out/run.log"
```

Then compute (or verify) `median_over_5_reps/*.csv` and run the gate on the
5-rep medians:

```sh
# Recompute median_over_5_reps/*.csv from rep1..rep5 and cross-check run.log + report:
python3 benchmarks/strided_benchmarks/kernel_scaling/recompute_tmul_medians.py

# Verify committed median_over_5_reps/*.csv, run.log, and report without modifying files:
python3 benchmarks/strided_benchmarks/kernel_scaling/recompute_tmul_medians.py --check

# Gate the 5-rep medians:
python3 benchmarks/strided_benchmarks/kernel_scaling/gate.py --report-only "$out/median_over_5_reps"
```

`recompute_tmul_medians.py` currently targets the committed
`results/p222-2-tmul-evo2-45a45d95cae8` directory and its `.md` report via
`RUN_DIR` and `REPORT_MD` at the top of the script; to aggregate a new run
directory `$out`, point those two constants at the new directory and report
file. Keep the CRLF line endings written by `recompute_tmul_medians.py` intact
on committed median CSVs so `--check` passes byte-for-byte.

## Replay rows

The `replay_*` rows ([strided-rs#365](https://github.com/tensor4all/strided-rs/issues/365))
measure the plan-free replay entries `replay_copy_raw` and
`replay_copy_raw_uninit` against a compiled `CopyPlan` (`typed`) on the same
layout, a raw baseline and Julia. The layouts are given already fused and
sorted by destination stride, as those entries expect: the replay performs the
same traversal as the plan and only skips plan compilation. The raw baseline
splits the outermost destination axis over the pool and walks the other axes
with an incremental odometer around a slice loop (contiguous or reversed
source) or a strided read. Julia has no plan-free strided copy, so its rows are
`copyto!` and `@strided .=` on the corresponding view or `PermutedDimsArray`.
The rows need a strided-rs checkout that contains #365.

Results (2026-11-07): one exclusive 96-CPU x86_64 Linux node, runs pinned with
`taskset` to CPUs `0` and `0-3`, `RUSTFLAGS=-C target-cpu=native`, rustc
1.96.0, `BENCH_RUNS=11`, Julia 1.12.5 with Strided from the suite manifest.
strided-rs `9549eeb` (the #365 branch; measured on the same source before its rebase onto `97e6e41`, which changes only versions). Each cell is the median over three full runs of the
per-run medians (ms):

| case | T | typed | replay | replay_uninit | raw | Julia `copyto!` | Julia `@strided` |
|---|---|---|---|---|---|---|---|
| `replay_crop_r2` | 1 | 19.31 | 19.33 | 19.09 | 23.32 | 22.94 | 21.00 |
| `replay_crop_r2` | 4 | 5.30 | 5.30 | 5.27 | 7.02 | 22.44 | 5.58 |
| `replay_reverse_r2` | 1 | 20.36 | 20.44 | 20.23 | 20.28 | 224.24 | 23.48 |
| `replay_reverse_r2` | 4 | 5.76 | 5.69 | 5.59 | 5.80 | 223.22 | 6.46 |
| `replay_perm_r4` | 1 | 188.94 | 189.11 | 189.57 | 186.78 | 264.02 | 90.74 |
| `replay_perm_r4` | 4 | 50.54 | 50.63 | 50.66 | 51.48 | 268.65 | 23.96 |
| `replay_perm_r8` | 1 | 192.84 | 192.91 | 193.86 | 196.79 | 531.42 | 195.18 |
| `replay_perm_r8` | 4 | 62.87 | 62.91 | 63.04 | 68.10 | 508.20 | 48.93 |

The replay entries match the compiled plan within 3% on every row, as
expected from the shared traversal. The gate flags only (d) on
`replay_perm_r4`, at 2.02x to 2.13x of Julia `@strided` in each run. It flags
`typed` equally, and the raw baseline is as slow: the full axis reversal
makes the unit-stride destination axis the largest source stride, and the
copy traversal has no cache blocking for that case, while Strided.jl blocks
it. That gap belongs to the shared copy kernel, not to the replay entries.
On an unpinned macOS host the same rows varied by up to 7x between runs at 4T,
so they are not recorded here.

## Not covered

- Complex elementwise is limited to add, mul, div, neg, conj, abs on the
  contiguous layout plus conj on the transposed layout. Complex sub is
  omitted, and erased max and min do not accept complex inputs.
- Uninitialized destination entries of the structural plans are not measured.
- The typed axis rows use `reduce_axis_into`, whose destination is one
  column-major rank-1 buffer; a strided destination layout is not measured.
- Only f64 and Complex64 are exercised; f32 and integer dtypes are not.
- Select and clamp are f64 only, and clamp bounds are full arrays rather
  than stride 0 broadcasts. The results below predate the ternary cases;
  their timings are pending.

## Results

### Single-axis rows and the complete-suite gate (2026-12-11)

Screening run of the whole harness on `minisforum` (i9-13900HX, 24 CPUs) with
`strided-rs` `99b5b9e137cc`, `BENCH_RUNS=3`, one run per language and thread
count, `taskset -c 6` (1T) and `-c 4-7` (4T), Julia 1.13.4 with Strided 2.6.1
and StridedViews 0.5.2. It is the publication for
[tensor4all/strided-rs-benchmark-suite#41](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/41):
the four runs plus their manifests satisfy the complete-suite check (918
rows expected and measured), and the same directory is the before/after of the
#41 false pass. The write-up, the four CSVs, the manifests and the gate demo
are in
[`results/kernel-scaling-minisforum-99b5b9e137cc`](results/kernel-scaling-minisforum-99b5b9e137cc)
and
[`results/kernel-scaling-minisforum-99b5b9e137cc.md`](results/kernel-scaling-minisforum-99b5b9e137cc.md).
A summary of the rows added for
[tensor4all/strided-rs-benchmark-suite#45](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/45)
(median ms):

| case | T | raw loop | erased plan | Julia |
|---|---|---|---|---|
| `scan_cumsum_strided_2048x2048` | 1 | 74.38 | 6.73 | 16.62 |
| `scan_cumsum_strided_2048x2048` | 4 | 27.45 | 3.40 | 16.16 |
| `scan_cumsum_unit_2048x2048` | 1 | 6.91 | 4.10 | 16.89 |
| `norm_layer_strided_2048x2048` | 1 | 119.22 | 12.34 | 120.63 |
| `norm_layer_strided_2048x2048` | 4 | 43.93 | 6.01 | 117.07 |
| `norm_rms_unit_2048x2048` | 1 | 11.21 | 4.26 | 10.87 |
| `argmax_unit_2048x2048` | 1 | 7.61 | 2.95 | 11.62 |
| `argmax_strided_2048x2048` | 1 | 24.35 | 4.73 | 9.83 |
| `argmax_abs_unit_2048x2048` | 1 | 18.02 | 3.06 | 18.25 |

On the strided axis the plans are 5x to 11x faster than the same access
written as a plain loop (`scan_*_strided` at the top, `arg{max,min}_strided` at
4.9x to 5.8x); on the unit axis they are 1.0x to 6.0x faster — the two
`scan_*_unit` folds are the closest rows (`scan_cumprod_unit` only 3 % faster
at 1T, the family 3 % to 41 %), while `arg{max,min}_abs_unit` reach 5.9x and
6.0x at 1T (the full 32-row table, with both thread counts, is in the record).
Julia's plain-loop rows track the raw loop (see `norm_layer_strided`, 120.6 ms
against 119.2 ms), so the plans win there by the same margin; Julia's
`cumsum`/`argmax`/`argmin` are 2x to 11x slower than the plans. The governor
was `powersave` with `no_turbo=1` (max 2200 MHz) on a shared host — recorded in
the session notes, not as a committed artifact — so these are screening
numbers: no case of the new families is flagged, but a pass/fail claim needs
the confirm profile on an idle host.

### Earlier records

Host: Apple M5 Max, macOS (Darwin 25.5.0). CPU pinning is unavailable on
macOS, so no run was pinned. `RUSTFLAGS=-C target-cpu=native`,
`BENCH_RUNS=11`, runs executed sequentially on an otherwise idle host.

- Before: strided-rs `c1c14a6` (v0.4.2 release commit).
- After: strided-rs `2b66201` (main with #271, #272, #273).
- Julia: Strided 2.6.1, best of the Julia variants; Julia does not depend on
  strided-rs, so the same Julia CSVs serve both columns.

The gate (`gate.py --report-only`) reports 341 flags at `c1c14a6` and 31
at `2b66201`. The remaining flags are typed `reduce_axis` along axis 1 at 1T
(1.5x to 2.1x of raw), `copy_pad` at 4T (1.7x of raw), and transposed
elementwise cases at 4T, where medians vary between runs (for example erased
`ew_add_f64_trans` at 4T measured 30.2 ms against 20.7 ms before, with raw at
20.3 ms). They are tracked in tensor4all/strided-rs#274.

1 thread (median ms):

| case | typed before | typed after | erased before | erased after | raw | Julia |
|---|---|---|---|---|---|---|
| `ew_add_f64_contig` | 6.40 | 6.86 | 21.17 | 6.88 | 6.67 | 6.47 |
| `ew_add_f64_trans` | 57.87 | 54.36 | 61.06 | 55.62 | 61.95 | 46.28 |
| `ew_max_f64_contig` | 6.95 | 6.56 | 24.28 | 6.73 | 6.53 | 6.47 |
| `red_sum_all_8192x4096` | 17.30 | 2.96 | 3.21 | 3.09 | 3.05 | 2.99 |
| `red_max_all_8192x4096` | 31.27 | 5.23 | 8.50 | 4.10 | 4.45 | 2.91 |
| `red_sum_axis0_8192x4096` | 19.10 | 2.95 | 32.69 | 3.08 | 3.06 | 2.99 |
| `red_sum_axis1_8192x4096` | 9.23 | 5.38 | 133.42 | 3.20 | 4.48 | 4.46 |
| `red_max_axis0_8192x4096` | 46.77 | 5.00 | 46.88 | 4.13 | 4.46 | 2.91 |
| `red_max_axis1_8192x4096` | 15.75 | 9.06 | 138.29 | 4.40 | 4.31 | 4.46 |
| `copy_concat_axis0` | 2.16 | 2.12 | 2.17 | 2.16 | 1.76 | 3.90 |
| `copy_reverse_axis0` | 4.79 | 3.24 | 4.77 | 3.22 | 3.30 | 4.57 |
| `copy_slice_step2` | 4.20 | 4.03 | 5.86 | 4.00 | 3.44 | 3.98 |
| `copy_pad` | 2.80 | 2.77 | 2.80 | 2.78 | 2.12 | 6.04 |
| `copy_dynslice_rank2` | 26.49 | 2.22 | 28.35 | 2.23 | 2.04 | 3.87 |

4 threads (median ms):

| case | typed before | typed after | erased before | erased after | raw | Julia |
|---|---|---|---|---|---|---|
| `ew_add_f64_contig` | 2.62 | 2.60 | 5.90 | 2.49 | 2.56 | 3.05 |
| `ew_add_f64_trans` | 22.02 | 21.51 | 20.68 | 30.19 | 20.30 | 13.55 |
| `ew_max_f64_contig` | 2.50 | 2.52 | 6.68 | 2.49 | 2.47 | 3.43 |
| `red_sum_all_8192x4096` | 5.20 | 0.94 | 5.14 | 0.96 | 1.10 | 2.63 |
| `red_max_all_8192x4096` | 7.96 | 1.65 | 11.78 | 1.34 | 1.51 | 2.04 |
| `red_sum_axis0_8192x4096` | 18.89 | 1.13 | 32.91 | 0.99 | 1.10 | 2.45 |
| `red_sum_axis1_8192x4096` | 10.83 | 2.17 | 126.12 | 1.72 | 2.64 | 2.84 |
| `red_max_axis0_8192x4096` | 45.49 | 1.73 | 46.55 | 1.36 | 1.51 | 2.05 |
| `red_max_axis1_8192x4096` | 15.71 | 2.68 | 136.12 | 1.82 | 2.84 | 2.92 |
| `copy_concat_axis0` | 2.19 | 0.81 | 2.17 | 0.81 | 0.77 | 1.32 |
| `copy_reverse_axis0` | 5.07 | 1.13 | 4.73 | 1.11 | 1.14 | 1.60 |
| `copy_slice_step2` | 5.41 | 1.34 | 4.53 | 1.32 | 1.31 | 1.63 |
| `copy_pad` | 2.85 | 1.29 | 2.89 | 1.30 | 0.77 | 2.09 |
| `copy_dynslice_rank2` | 10.12 | 0.85 | 10.52 | 0.84 | 0.80 | 1.30 |

### Ternary cases (2026-09-23)

Same host and settings, `BENCH_FILTER=ter_`. Before: strided-rs `b93cb6b`
(main after v0.4.3). After: strided-rs `2570533` (v0.4.4 release commit, with
tensor4all/strided-rs#277). Julia is the better of `julia_base` and
`julia_strided`.

| case | T | typed before | typed after | erased_uninit before | erased_uninit after | raw | Julia |
|---|---|---|---|---|---|---|---|
| `ter_select_f64_contig` | 1 | 7.82 | 7.80 | 15.68 | 8.21 | 7.83 | 7.81 |
| `ter_select_f64_contig` | 4 | 3.40 | 3.37 | 11.55 | 3.78 | 3.30 | 3.63 |
| `ter_clamp_f64_contig` | 1 | 11.06 | 10.96 | 20.63 | 10.98 | 10.98 | 8.76 |
| `ter_clamp_f64_contig` | 4 | 3.75 | 3.71 | 5.37 | 3.72 | 3.74 | 4.50 |
| `ter_select_f64_trans` | 1 | 32.16 | 30.55 | 39.82 | 30.80 | 40.71 | 36.67 |
| `ter_select_f64_trans` | 4 | 14.51 | 13.16 | 24.44 | 25.05 | 19.59 | 12.00 |
| `ter_clamp_f64_trans` | 1 | 62.68 | 63.37 | 58.85 | 61.58 | 76.00 | 54.92 |
| `ter_clamp_f64_trans` | 4 | 20.00 | 18.93 | 19.99 | 20.00 | 22.78 | 15.59 |

The gate flags only `ter_select_f64_trans` at 4T in the after run (erased
1.90x of typed). That median does not reproduce: three reruns of the case alone
gave erased/typed 1.22, 1.09, and 1.11, a rerun of all `ter_` cases 1.05, and
80 samples 1.00 (15.27 ms against 15.30 ms). Transposed cases at 4T vary
between runs on this unpinned host, as noted above for `ew_add_f64_trans`.

<!-- BEGIN generated: typed-reduce-alloc -->
### Typed reduction output allocation (2026-11-17)

Raw data: `results/{before,after}-{1t,4t}.csv`, provenance in `results/run-info.txt`; regenerate this section with `python3 benchmarks/strided_benchmarks/kernel_scaling/summarize_reduce.py`.

- strided-rs `3cbc000b1cd8a9a07a503c7c639a0a4cfb025ae7`, rustc `rustc 1.100.0 (0ef1bc386 2026-11-09)`, `-C target-cpu=native`, `BENCH_RUNS=31`, `BENCH_WARMUP=3`.
- AMD RYZEN AI MAX+ 395 w/ Radeon 8060S, 32 CPUs, two L3 domains (0-7,16-23 and 8-15,24-31); Linux 7.0.0-42-generic x86_64; no isolated CPUs; one measurement at a time.
- Runs pinned with `taskset` to CPUs 2 (1T) and 1,2,5,6 (4T) inside one L3 domain; the observing process ran on CPUs 8-15.
- Julia is not installed on this host (`command -v julia` is empty), so the table has Rust rows only and the gate's (d) check cannot fire for it.
- Two runs per binary and thread count in the counterbalanced order before, after, after, before, because the second process of a pair measured faster on this host; each cell is the median over the two runs of its binary, each run a median of 31 samples, and results/raw/ keeps the eight per-run CSVs.

`typed` is the primary row: `reduce_axis_into` with a destination allocated in `prepare`, so the timed region holds no output allocation. `allocating` is the same binary's `reduce_axis` row, whose output allocation is inside the timed region; it exists for the axis rows only because `reduce` returns a scalar for `all`. `typed before` is the old primary row of the unmodified harness, which was this same allocating entry under the `typed` label.

| case | T | typed before (allocating) | typed after (preallocated) | allocating after | raw after | typed/allocating |
|---|---|---|---|---|---|---|
| `red_sum_all_8192x4096` | 1 | 7.86 | 7.84 | - | 7.74 | - |
| `red_sum_all_8192x4096` | 4 | 4.85 | 5.01 | - | 5.32 | - |
| `red_prod_all_8192x4096` | 1 | 7.72 | 7.86 | - | 8.06 | - |
| `red_prod_all_8192x4096` | 4 | 4.91 | 4.95 | - | 5.26 | - |
| `red_max_all_8192x4096` | 1 | 10.02 | 10.03 | - | 7.90 | - |
| `red_max_all_8192x4096` | 4 | 4.89 | 4.95 | - | 4.90 | - |
| `red_min_all_8192x4096` | 1 | 9.91 | 10.03 | - | 7.91 | - |
| `red_min_all_8192x4096` | 4 | 4.87 | 4.89 | - | 4.86 | - |
| `red_sum_axis0_8192x4096` | 1 | 7.79 | 7.82 | 7.69 | 7.89 | 1.02 |
| `red_sum_axis0_8192x4096` | 4 | 4.85 | 4.98 | 4.87 | 5.32 | 1.02 |
| `red_prod_axis0_8192x4096` | 1 | 7.70 | 7.30 | 7.32 | 8.05 | 1.00 |
| `red_prod_axis0_8192x4096` | 4 | 4.95 | 4.86 | 4.91 | 5.20 | 0.99 |
| `red_max_axis0_8192x4096` | 1 | 10.03 | 10.00 | 9.96 | 7.41 | 1.00 |
| `red_max_axis0_8192x4096` | 4 | 4.93 | 5.00 | 5.00 | 4.97 | 1.00 |
| `red_min_axis0_8192x4096` | 1 | 10.03 | 10.00 | 10.00 | 7.48 | 1.00 |
| `red_min_axis0_8192x4096` | 4 | 4.98 | 4.94 | 4.93 | 4.89 | 1.00 |
| `red_sum_axis1_8192x4096` | 1 | 11.20 | 11.85 | 11.95 | 11.03 | 0.99 |
| `red_sum_axis1_8192x4096` | 4 | 5.41 | 5.47 | 5.45 | 5.62 | 1.00 |
| `red_prod_axis1_8192x4096` | 1 | 12.00 | 11.29 | 11.35 | 11.00 | 1.00 |
| `red_prod_axis1_8192x4096` | 4 | 5.49 | 5.53 | 5.49 | 5.61 | 1.01 |
| `red_max_axis1_8192x4096` | 1 | 20.41 | 17.11 | 17.12 | 12.12 | 1.00 |
| `red_max_axis1_8192x4096` | 4 | 6.18 | 5.84 | 5.86 | 6.30 | 1.00 |
| `red_min_axis1_8192x4096` | 1 | 16.44 | 17.11 | 17.06 | 12.11 | 1.00 |
| `red_min_axis1_8192x4096` | 4 | 5.83 | 5.87 | 5.86 | 6.27 | 1.00 |
| `red_sum_all_2048x2048` | 1 | 0.75 | 0.73 | - | 0.76 | - |
| `red_sum_all_2048x2048` | 4 | 0.22 | 0.22 | - | 0.22 | - |
| `red_prod_all_2048x2048` | 1 | 0.70 | 0.70 | - | 0.77 | - |
| `red_prod_all_2048x2048` | 4 | 0.20 | 0.20 | - | 0.21 | - |
| `red_max_all_2048x2048` | 1 | 1.20 | 1.20 | - | 0.78 | - |
| `red_max_all_2048x2048` | 4 | 0.32 | 0.32 | - | 0.23 | - |
| `red_min_all_2048x2048` | 1 | 1.20 | 1.20 | - | 0.79 | - |
| `red_min_all_2048x2048` | 4 | 0.33 | 0.33 | - | 0.23 | - |
| `red_sum_axis0_2048x2048` | 1 | 0.80 | 0.80 | 0.80 | 0.69 | 1.00 |
| `red_sum_axis0_2048x2048` | 4 | 0.22 | 0.23 | 0.23 | 0.21 | 0.98 |
| `red_prod_axis0_2048x2048` | 1 | 0.73 | 0.73 | 0.75 | 0.73 | 0.98 |
| `red_prod_axis0_2048x2048` | 4 | 0.21 | 0.21 | 0.21 | 0.20 | 1.02 |
| `red_max_axis0_2048x2048` | 1 | 1.30 | 1.28 | 1.28 | 0.76 | 1.00 |
| `red_max_axis0_2048x2048` | 4 | 0.34 | 0.34 | 0.34 | 0.23 | 1.00 |
| `red_min_axis0_2048x2048` | 1 | 1.30 | 1.28 | 1.29 | 0.76 | 0.99 |
| `red_min_axis0_2048x2048` | 4 | 0.35 | 0.34 | 0.34 | 0.23 | 1.01 |
| `red_sum_axis1_2048x2048` | 1 | 1.48 | 1.62 | 1.62 | 1.04 | 1.00 |
| `red_sum_axis1_2048x2048` | 4 | 0.47 | 0.46 | 0.46 | 0.54 | 0.99 |
| `red_prod_axis1_2048x2048` | 1 | 1.58 | 1.54 | 1.55 | 1.06 | 0.99 |
| `red_prod_axis1_2048x2048` | 4 | 0.47 | 0.48 | 0.48 | 0.56 | 0.98 |
| `red_max_axis1_2048x2048` | 1 | 2.41 | 2.96 | 2.36 | 1.00 | 1.25 |
| `red_max_axis1_2048x2048` | 4 | 0.66 | 0.67 | 0.70 | 0.57 | 0.97 |
| `red_min_axis1_2048x2048` | 1 | 2.29 | 2.37 | 2.40 | 1.00 | 0.99 |
| `red_min_axis1_2048x2048` | 4 | 0.65 | 0.65 | 0.64 | 0.56 | 1.01 |

The `raw` rows run identical code in both binaries and still move by 0.78x to 1.06x (median 1.00x) between the two binaries; 35 of the 48 cells stay within 5%, and the wider ones are the column-strided `axis1` 8192x4096 cells, where the address and huge-page placement of the 268 MB source array dominates. So both the server noise and that placement, not the allocation, are the resolution of the before/after columns.
In the 32 axis cells that carry both rows, the same run's `typed`/`allocating` ratio has median 1.00x, with 31 cells within 5% of 1.00 and the rest scattered between 0.97x and 1.25x in both directions where the co-tenant load hit one of the two rows. The removed work is one 16-64 KiB allocation against a kernel of 0.2-17 ms, so the allocation is below this host's measurement resolution; the change fixes what the row means, not its speed.

The earlier tables above were measured on an Apple M5 Max against strided-rs `c1c14a6` and `2b66201`, and their raw CSVs were never retained (`data/results/` is gitignored), so their typed axis-reduction numbers cannot be regenerated here. Those numbers are this table's `allocating` rows: the old harness timed the allocating entry under the `typed` label.
<!-- END generated: typed-reduce-alloc -->
