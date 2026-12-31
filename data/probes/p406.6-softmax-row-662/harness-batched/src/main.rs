//! Extra softmax cases with batched timing (>= 1 ms per timed sample) for p406.6 repeat.
//!
//! One case per process: `softmax_extra <axis|row> <f32|f64> <inner> <axis_len> <outer> [log]`.
//! Env `THREADS` (default 1), `RUNS` (default 201), and `INNER_ITERS` (default 1).
//! Each timed sample runs `INNER_ITERS` back-to-back calls inside a single `Instant::now()`
//! window so short calls are well above clock resolution, then divides by `INNER_ITERS`.
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use strided_kernel::{Exec, Pool};
use strided_nn::row::{
    softmax_row_forward, softmax_row_scratch_len, AxisShape, SoftmaxEntry, SoftmaxRow,
};
use strided_nn::{softmax_axis_f32, softmax_axis_f64, softmax_axis_scratch_len};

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

static POOL: OnceLock<Pool> = OnceLock::new();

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
    median_ms: f64,
    iqr_ms: f64,
    batch_median_ms: f64,
    batch_iqr_ms: f64,
    inner_iters: usize,
    allocations: usize,
}

fn stats(samples: &mut [Duration]) -> (f64, f64) {
    samples.sort();
    let median = samples[samples.len() / 2].as_secs_f64() * 1e3;
    let p25 = samples[samples.len() / 4].as_secs_f64() * 1e3;
    let p75 = samples[samples.len() * 3 / 4].as_secs_f64() * 1e3;
    (median, p75 - p25)
}

fn bench(mut call: impl FnMut(), warmup: usize, runs: usize, inner_iters: usize) -> Stats {
    for _ in 0..warmup {
        for _ in 0..inner_iters {
            call();
        }
    }
    let mut samples = Vec::with_capacity(runs);
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    for _ in 0..runs {
        let start = Instant::now();
        for _ in 0..inner_iters {
            call();
        }
        samples.push(start.elapsed());
    }
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;
    let (batch_median_ms, batch_iqr_ms) = stats(&mut samples);
    let denom = inner_iters as f64;
    Stats {
        median_ms: batch_median_ms / denom,
        iqr_ms: batch_iqr_ms / denom,
        batch_median_ms,
        batch_iqr_ms,
        inner_iters,
        allocations,
    }
}

fn report(
    api: &str,
    dtype: &str,
    inner: usize,
    axis_len: usize,
    outer: usize,
    log: usize,
    elements: usize,
    threads: usize,
    st: Stats,
    bytes: usize,
) {
    let gb_per_s = if st.median_ms > 0.0 {
        bytes as f64 / (st.median_ms * 1e-3) / 1e9
    } else {
        0.0
    };
    println!(
        "{api}\t{dtype}\t{inner}\t{axis_len}\t{outer}\t{log}\t{elements}\t{threads}\t{:.6}\t{:.6}\t{:.2}\t{}\t{}\t{:.4}\t{:.4}",
        st.median_ms,
        st.iqr_ms,
        gb_per_s,
        st.allocations,
        st.inner_iters,
        st.batch_median_ms,
        st.batch_iqr_ms
    );
}

macro_rules! measure_axis {
    ($t:ty, $func:ident, $dtype:literal, $inner:expr, $axis_len:expr, $outer:expr, $threads:expr, $runs:expr, $inner_iters:expr) => {{
        let shape = AxisShape {
            inner: $inner,
            axis_len: $axis_len,
            outer: $outer,
        };
        let len = $inner * $axis_len * $outer;
        let input: Vec<$t> = (0..len)
            .map(|i| ((i % $axis_len) as $t) * 0.01 - 0.5)
            .collect();
        let mut output = vec![std::mem::MaybeUninit::<$t>::uninit(); len];
        let mut scratch = vec![0.0 as $t; softmax_axis_scratch_len::<$t>(shape, $threads)];
        let st = bench(
            || {
                $func(
                    shape,
                    black_box(&input),
                    &mut output,
                    &mut scratch,
                    exec($threads),
                )
                .expect("valid softmax_axis");
                black_box(&output);
            },
            3,
            $runs,
            $inner_iters,
        );
        report(
            "softmax_axis",
            $dtype,
            $inner,
            $axis_len,
            $outer,
            0,
            len,
            $threads,
            st,
            len * 2 * std::mem::size_of::<$t>(),
        );
    }};
}

macro_rules! measure_row {
    ($t:ty, $dtype:literal, $inner:expr, $axis_len:expr, $outer:expr, $log:expr, $threads:expr, $runs:expr, $inner_iters:expr) => {{
        let spec = SoftmaxRow { log: $log != 0 };
        let shape = AxisShape {
            inner: $inner,
            axis_len: $axis_len,
            outer: $outer,
        };
        let len = $inner * $axis_len * $outer;
        let input: Vec<$t> = (0..len)
            .map(|i| ((i % $axis_len) as $t) * 0.01 - 0.5)
            .collect();
        let mut output = vec![std::mem::MaybeUninit::<$t>::uninit(); len];
        let mut scratch = vec![
            std::mem::MaybeUninit::<$t>::uninit();
            softmax_row_scratch_len::<$t>(spec, shape, SoftmaxEntry::Forward, $threads)
        ];
        let st = bench(
            || {
                softmax_row_forward(
                    spec,
                    shape,
                    black_box(&input),
                    None,
                    &mut output,
                    &mut scratch,
                    exec($threads),
                )
                .expect("valid softmax_row");
                black_box(&output);
            },
            3,
            $runs,
            $inner_iters,
        );
        report(
            "softmax_row",
            $dtype,
            $inner,
            $axis_len,
            $outer,
            $log,
            len,
            $threads,
            st,
            len * 2 * std::mem::size_of::<$t>(),
        );
    }};
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!(
            "usage: {} <axis|row> <f32|f64> <inner> <axis_len> <outer> [log]",
            args[0]
        );
        std::process::exit(2);
    }
    let api = args[1].as_str();
    let dtype = args[2].as_str();
    let inner: usize = args[3].parse().expect("inner");
    let axis_len: usize = args[4].parse().expect("axis_len");
    let outer: usize = args[5].parse().expect("outer");
    let log: usize = args.get(6).map(|s| s.parse().expect("log")).unwrap_or(0);
    let threads = std::env::var("THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1usize);
    let runs = std::env::var("RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(201usize);
    let inner_iters = std::env::var("INNER_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&v| v >= 1)
        .unwrap_or(1usize);
    println!("api\tdtype\tinner\taxis_len\touter\tlog\telements\tthreads\tmedian_ms\tiqr_ms\tgb_per_s\tallocations\tinner_iters\tbatch_median_ms\tbatch_iqr_ms");
    match (api, dtype) {
        ("axis", "f32") => {
            measure_axis!(f32, softmax_axis_f32, "f32", inner, axis_len, outer, threads, runs, inner_iters)
        }
        ("axis", "f64") => {
            measure_axis!(f64, softmax_axis_f64, "f64", inner, axis_len, outer, threads, runs, inner_iters)
        }
        ("row", "f32") => {
            measure_row!(f32, "f32", inner, axis_len, outer, log, threads, runs, inner_iters)
        }
        ("row", "f64") => {
            measure_row!(f64, "f64", inner, axis_len, outer, log, threads, runs, inner_iters)
        }
        _ => {
            eprintln!("unknown api/dtype: {api} {dtype}");
            std::process::exit(2);
        }
    }
}
