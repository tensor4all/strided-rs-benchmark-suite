//! Temporary extra softmax cases for strided-rs PR #649 (f32 forward sums in f64).
//!
//! One case per process: `softmax_extra <axis|row> <f32|f64> <inner> <axis_len> <outer> [log]`.
//! Env `THREADS` (default 1), `RUNS` (default 20) and `INNER_REPS` (default 1).
//! Timing follows the suite's `softmax` binary: warmup 3, median/IQR of one
//! sample, allocations in the timed loop. One sample is `INNER_REPS` back-to-back
//! calls and the reported median is the per-call time derived from that sample.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use strided_kernel::{Exec, Pool};
use strided_nn::row::{
    softmax_row_forward, softmax_row_scratch_len, AxisShape, SoftmaxEntry, SoftmaxRow,
};
use strided_nn::{
    softmax_axis_f32, softmax_axis_f64, softmax_axis_scratch_len,
};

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
    allocations: usize,
}

fn stats(samples: &mut [Duration]) -> (f64, f64) {
    samples.sort();
    let median = samples[samples.len() / 2].as_secs_f64() * 1e3;
    let p25 = samples[samples.len() / 4].as_secs_f64() * 1e3;
    let p75 = samples[samples.len() * 3 / 4].as_secs_f64() * 1e3;
    (median, p75 - p25)
}

fn bench(mut call: impl FnMut(), warmup: usize, runs: usize, inner_reps: usize) -> Stats {
    for _ in 0..warmup {
        call();
    }
    let mut samples = Vec::with_capacity(runs);
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    for _ in 0..runs {
        let start = Instant::now();
        for _ in 0..inner_reps {
            call();
        }
        samples.push(start.elapsed() / inner_reps as u32);
    }
    let allocations = ALLOCATIONS.load(Ordering::Relaxed) - before;
    let (median_ms, iqr_ms) = stats(&mut samples);
    Stats {
        median_ms,
        iqr_ms,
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
        "{api}\t{dtype}\t{inner}\t{axis_len}\t{outer}\t{log}\t{elements}\t{threads}\t{:.6}\t{:.6}\t{:.2}\t{}",
        st.median_ms, st.iqr_ms, gb_per_s, st.allocations
    );
}

macro_rules! measure_axis {
    ($t:ty, $func:ident, $dtype:literal, $inner:expr, $axis_len:expr, $outer:expr, $threads:expr, $runs:expr, $inner_reps:expr) => {{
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
            },
            3,
            $runs,
            $inner_reps,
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
    ($t:ty, $dtype:literal, $inner:expr, $axis_len:expr, $outer:expr, $log:expr, $threads:expr, $runs:expr, $inner_reps:expr) => {{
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
            },
            3,
            $runs,
            $inner_reps,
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
        .unwrap_or(20usize);
    let inner_reps = std::env::var("INNER_REPS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&v| v >= 1)
        .unwrap_or(1usize);

    println!("api\tdtype\tinner\taxis_len\touter\tlog\telements\tthreads\tmedian_ms\tiqr_ms\tgb_per_s\tallocations");
    match (api, dtype) {
        ("axis", "f32") => measure_axis!(f32, softmax_axis_f32, "f32", inner, axis_len, outer, threads, runs, inner_reps),
        ("axis", "f64") => measure_axis!(f64, softmax_axis_f64, "f64", inner, axis_len, outer, threads, runs, inner_reps),
        ("row", "f32") => measure_row!(f32, "f32", inner, axis_len, outer, log, threads, runs, inner_reps),
        ("row", "f64") => measure_row!(f64, "f64", inner, axis_len, outer, log, threads, runs, inner_reps),
        _ => {
            eprintln!("unknown api/dtype: {api} {dtype}");
            std::process::exit(2);
        }
    }
}
