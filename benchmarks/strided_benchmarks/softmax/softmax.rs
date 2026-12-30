//! Fused axis-0 softmax throughput for `strided-nn`.
//!
//! The kernel takes contiguous column-major slices, caller scratch and an
//! explicit `Exec` placement token, so this bench reports the time of one call
//! at a fixed thread budget, not of an engine pipeline around it.
//!
//! Run thread-count variants one at a time; never run benchmark processes in
//! parallel. Set `THREADS` (default 1), `AXIS_LENS`, `COLUMNS` and `RUNS` to
//! narrow the matrix.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use strided_kernel::{Exec, Pool};
use strided_nn::{scratch_len, softmax_axis0_f32, softmax_axis0_f64};

/// Counts allocations so steady-state calls can be shown to allocate nothing.
struct CountingAlloc;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();

/// Mint a fresh placement token (tokens are not `Clone`); the pool is built once.
fn exec(threads: usize) -> Exec<'static> {
    if threads == 1 {
        return Exec::serial();
    }
    let pool = POOL.get_or_init(|| {
        Pool::builder()
            .threads(threads)
            .build()
            .expect("bench pool")
    });
    Exec::new(pool, threads).expect("exec")
}

#[derive(Clone, Copy)]
struct Stats {
    best_ms: f64,
    median_ms: f64,
    iqr_ms: f64,
    max_abs_err: f64,
    tolerance: f64,
    allocations: usize,
}

/// Absolute tolerances for the f64 reference check in `verify`.
const F32_TOLERANCE: f64 = 1e-5;
const F64_TOLERANCE: f64 = 1e-11;

fn parse_list(name: &str, default: &[usize]) -> Vec<usize> {
    let Ok(value) = std::env::var(name) else {
        return default.to_vec();
    };
    if value.trim() == "all" {
        return default.to_vec();
    }
    value
        .split(',')
        .map(|entry| entry.trim().parse().expect("invalid list entry"))
        .collect()
}

fn stats(samples: &mut [Duration]) -> (f64, f64, f64) {
    samples.sort();
    let best = samples[0].as_secs_f64() * 1e3;
    let median = samples[samples.len() / 2].as_secs_f64() * 1e3;
    let p25 = samples[samples.len() / 4].as_secs_f64() * 1e3;
    let p75 = samples[samples.len() * 3 / 4].as_secs_f64() * 1e3;
    (best, median, p75 - p25)
}

/// Best and median of `runs` timed calls, after `prime_ms` of untimed, time-based priming.
fn bench(mut call: impl FnMut(), prime_ms: u64, runs: usize) -> (f64, f64, f64, usize) {
    let until = Instant::now() + Duration::from_millis(prime_ms);
    // At least one untimed call even when priming is 0, so the timed loop sees the
    // steady state (the allocation column and the first sample).
    loop {
        call();
        if Instant::now() >= until {
            break;
        }
    }
    let runs = runs.max(1);
    let mut samples = Vec::with_capacity(runs);
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    for _ in 0..runs {
        let start = Instant::now();
        call();
        samples.push(start.elapsed());
    }
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;
    let (best_ms, median_ms, iqr_ms) = stats(&mut samples);
    (best_ms, median_ms, iqr_ms, allocations)
}

fn max_abs_error_f32(axis_len: usize, input: &[f32], output: &[f32]) -> f64 {
    let mut worst = 0.0f64;
    for (x_col, y_col) in input.chunks(axis_len).zip(output.chunks(axis_len)) {
        let max = x_col
            .iter()
            .copied()
            .map(f64::from)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        for &x in x_col {
            sum += (f64::from(x) - max).exp();
        }
        for (&x, &y) in x_col.iter().zip(y_col) {
            let want = (f64::from(x) - max).exp() / sum;
            let err = (f64::from(y) - want).abs();
            if !err.is_finite() {
                return f64::INFINITY;
            }
            if err > worst {
                worst = err;
            }
        }
    }
    worst
}

fn max_abs_error_f64(axis_len: usize, input: &[f64], output: &[f64]) -> f64 {
    let mut worst = 0.0f64;
    for (x_col, y_col) in input.chunks(axis_len).zip(output.chunks(axis_len)) {
        let max = x_col.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut sum = 0.0f64;
        for &x in x_col {
            sum += (x - max).exp();
        }
        for (&x, &y) in x_col.iter().zip(y_col) {
            let want = (x - max).exp() / sum;
            let err = (y - want).abs();
            if !err.is_finite() {
                return f64::INFINITY;
            }
            if err > worst {
                worst = err;
            }
        }
    }
    worst
}

fn main() {
    let threads = std::env::var("THREADS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1usize);
    let axis_lens = parse_list("AXIS_LENS", &[64, 256, 1024, 4096, 16384]);
    let columns_list = parse_list("COLUMNS", &[1, 64, 1024]);
    let runs = std::env::var("RUNS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(5usize);
    let prime_ms: u64 = std::env::var("PRIME_MS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(500);
    // Above this many elements one case would dominate the run time.
    let max_elements: usize = std::env::var("MAX_ELEMENTS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(1 << 24);

    // Build the pool and mint one token before any timed region, so the first
    // sample does not pay for the pool's one-time allocations.
    let _ = black_box(exec(threads));

    println!(
        "| dtype | axis_len | columns | elements | threads | best_ms | median_ms | iqr_ms | max_abs_err | tolerance | GB/s | allocations |"
    );
    println!("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |");
    for &axis_len in &axis_lens {
        for &columns in &columns_list {
            let elements = axis_len * columns;
            if elements > max_elements {
                continue;
            }
            let row_f32 = measure_f32(threads, axis_len, columns, runs, prime_ms);
            report(
                "f32",
                axis_len,
                columns,
                elements,
                threads,
                row_f32,
                elements * 8,
            );
            let row_f64 = measure_f64(threads, axis_len, columns, runs, prime_ms);
            report(
                "f64",
                axis_len,
                columns,
                elements,
                threads,
                row_f64,
                elements * 16,
            );
        }
    }
}

fn report(
    dtype: &str,
    axis_len: usize,
    columns: usize,
    elements: usize,
    threads: usize,
    stats: Stats,
    bytes: usize,
) {
    let gb_per_s = if stats.best_ms > 0.0 {
        bytes as f64 / (stats.best_ms * 1e-3) / 1e9
    } else {
        0.0
    };
    println!(
        "| {dtype} | {axis_len} | {columns} | {elements} | {threads} | {:.9} | {:.9} | {:.9} | {:.3e} | {:.1e} | {:.2} | {} |",
        stats.best_ms,
        stats.median_ms,
        stats.iqr_ms,
        stats.max_abs_err,
        stats.tolerance,
        gb_per_s,
        stats.allocations
    );
}

fn measure_f32(
    threads: usize,
    axis_len: usize,
    columns: usize,
    runs: usize,
    prime_ms: u64,
) -> Stats {
    let len = axis_len * columns;
    let input: Vec<f32> = (0..len)
        .map(|i| ((i % axis_len) as f32) * 0.01 - 0.5)
        .collect();
    let mut output = vec![std::mem::MaybeUninit::<f32>::uninit(); len];
    let mut scratch = vec![0.0f32; scratch_len::<f32>(axis_len, len, threads)];
    let (best_ms, median_ms, iqr_ms, allocations) = bench(
        || {
            softmax_axis0_f32(
                axis_len,
                black_box(&input),
                &mut output,
                &mut scratch,
                exec(threads),
            )
            .expect("valid softmax");
        },
        prime_ms,
        runs,
    );
    // SAFETY: `bench` ran the kernel at least once (runs >= 1) and every successful call
    // wrote all `len` elements of `output`.
    let output: &[f32] = unsafe { std::slice::from_raw_parts(output.as_ptr().cast::<f32>(), len) };
    Stats {
        best_ms,
        median_ms,
        iqr_ms,
        max_abs_err: max_abs_error_f32(axis_len, &input, output),
        tolerance: F32_TOLERANCE,
        allocations,
    }
}

fn measure_f64(
    threads: usize,
    axis_len: usize,
    columns: usize,
    runs: usize,
    prime_ms: u64,
) -> Stats {
    let len = axis_len * columns;
    let input: Vec<f64> = (0..len)
        .map(|i| ((i % axis_len) as f64) * 0.01 - 0.5)
        .collect();
    let mut output = vec![std::mem::MaybeUninit::<f64>::uninit(); len];
    let mut scratch = vec![0.0f64; scratch_len::<f64>(axis_len, len, threads)];
    let (best_ms, median_ms, iqr_ms, allocations) = bench(
        || {
            softmax_axis0_f64(
                axis_len,
                black_box(&input),
                &mut output,
                &mut scratch,
                exec(threads),
            )
            .expect("valid softmax");
        },
        prime_ms,
        runs,
    );
    // SAFETY: `bench` ran the kernel at least once (runs >= 1) and every successful call
    // wrote all `len` elements of `output`.
    let output: &[f64] = unsafe { std::slice::from_raw_parts(output.as_ptr().cast::<f64>(), len) };
    Stats {
        best_ms,
        median_ms,
        iqr_ms,
        max_abs_err: max_abs_error_f64(axis_len, &input, output),
        tolerance: F64_TOLERANCE,
        allocations,
    }
}
