//! Time, allocations, peak live bytes and effective workers of one stage.
//!
//! Timed samples run with the counters off; allocations come from one separate
//! call, so the counting never sits inside a published time.

use serde::Serialize;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// Install with `#[global_allocator]` in the binary that measures.
pub struct Counting;

static ON: AtomicBool = AtomicBool::new(false);
static CALLS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
// Relative to the start of the counted call; negative when it frees older data.
static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);

fn grow(bytes: usize) {
    CALLS.fetch_add(1, Relaxed);
    BYTES.fetch_add(bytes as u64, Relaxed);
}
fn live(delta: i64) {
    PEAK.fetch_max(LIVE.fetch_add(delta, Relaxed) + delta, Relaxed);
}

// SAFETY: every request is forwarded unchanged to `System`.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ON.load(Relaxed) {
            grow(layout.size());
            live(layout.size() as i64);
        }
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ON.load(Relaxed) {
            grow(layout.size());
            live(layout.size() as i64);
        }
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        if ON.load(Relaxed) {
            live(-(layout.size() as i64));
        }
        unsafe { System.dealloc(pointer, layout) }
    }
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        if ON.load(Relaxed) {
            grow(size);
            live(size as i64 - layout.size() as i64);
        }
        unsafe { System.realloc(pointer, layout, size) }
    }
}

/// User plus system time of the process, all threads.
fn cpu_seconds() -> f64 {
    #[cfg(unix)]
    {
        let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
        // SAFETY: `getrusage` fills the struct when it returns zero.
        unsafe {
            if libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) == 0 {
                let u = usage.assume_init();
                let s = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 * 1e-6;
                return s(u.ru_utime) + s(u.ru_stime);
            }
        }
    }
    f64::NAN
}

#[derive(Clone, Debug, Serialize)]
pub struct Stage {
    pub stage: String,
    pub samples_ms: Vec<f64>,
    pub median_ms: f64,
    pub p95_ms: f64,
    pub alloc_calls: u64,
    pub alloc_bytes: u64,
    /// Above what was live when the call started.
    pub peak_live_bytes: i64,
    /// Process CPU time over wall time during the timed samples.
    pub effective_workers: f64,
}

/// Nearest-rank quantile.
pub fn quantile(samples: &[f64], q: f64) -> f64 {
    let mut v = samples.to_vec();
    v.sort_by(f64::total_cmp);
    let rank = (q * v.len() as f64).ceil() as usize;
    v[rank.clamp(1, v.len()) - 1]
}

pub fn median(samples: &[f64]) -> f64 {
    let mut v = samples.to_vec();
    v.sort_by(f64::total_cmp);
    (v[(v.len() - 1) / 2] + v[v.len() / 2]) / 2.0
}

/// Run `call` once to count, `warm` times to warm up, then `samples` times.
pub fn stage<R>(name: &str, warm: usize, samples: usize, mut call: impl FnMut() -> R) -> Stage {
    for _ in 0..warm {
        std::hint::black_box(call());
    }
    CALLS.store(0, Relaxed);
    BYTES.store(0, Relaxed);
    LIVE.store(0, Relaxed);
    PEAK.store(0, Relaxed);
    ON.store(true, Relaxed);
    let counted = std::hint::black_box(call());
    ON.store(false, Relaxed);
    drop(counted);
    let mut samples_ms = Vec::with_capacity(samples);
    let (cpu, wall) = (cpu_seconds(), Instant::now());
    for _ in 0..samples {
        let start = Instant::now();
        let out = std::hint::black_box(call());
        samples_ms.push(start.elapsed().as_secs_f64() * 1e3);
        drop(out);
    }
    let effective_workers = (cpu_seconds() - cpu) / wall.elapsed().as_secs_f64();
    Stage {
        stage: name.into(),
        median_ms: median(&samples_ms),
        p95_ms: quantile(&samples_ms, 0.95),
        samples_ms,
        alloc_calls: CALLS.load(Relaxed),
        alloc_bytes: BYTES.load(Relaxed),
        peak_live_bytes: PEAK.load(Relaxed),
        effective_workers,
    }
}
