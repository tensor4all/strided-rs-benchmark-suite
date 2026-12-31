//! Kernel scaling coverage for strided-rs#269.
//!
//! Elementwise and ternary select/clamp (erased, typed, raw), reductions (erased plan, typed reduce,
//! raw multi-accumulator) and structural copy plans (erased plan, typed plan,
//! raw memcpy/loop) at an enforced thread count. The `replay_*` cases
//! (strided-rs#365) compare the plan-free `replay_copy_raw` entries with a
//! compiled `CopyPlan` on the same caller-fused layout. Setup, allocation, descriptor
//! construction and correctness checks are outside timed regions. The typed axis
//! rows write into a destination allocated in prepare (`reduce_axis_into`); the
//! allocating `reduce_axis` entry is kept as the separate `allocating` row, whose
//! output allocation is inside its timed region by construction of the API.
//!
//! Usage: `kernel_scaling --threads N [--time|--manifest]`. Without either
//! flag every case is checked once and nothing is timed. With `--time` the CSV
//! `case,variant,threads,median_ns,samples` is printed on stdout; diagnostics
//! go to stderr. With `--manifest` the same run is checked once and
//! `case,variant,threads` is printed for every case it covers, ignoring
//! `BENCH_FILTER`: that row set is the manifest the performance gate requires a
//! recorded CSV to contain (tensor4all/strided-rs-benchmark-suite#41).
//!
//! Environment: `BENCH_RUNS` (timed samples, default 11), `BENCH_WARMUP`
//! (default 2), `KERNEL_SCALING_SHRINK` (divide every 2D extent by this
//! factor and every 1D length by its square, default 1, for smoke runs),
//! `BENCH_FILTER` (substring filter on case names).
use num_complex::Complex64;
use std::{
    env,
    hint::black_box,
    mem::MaybeUninit,
    time::Instant,
};
use strided_kernel::{
    cast_into, erased_cast_into, erased_cast_into_uninit, erased_clamp_into_uninit,
    erased_map_into, erased_map_into_uninit, erased_select_into_uninit, erased_zip_into,
    erased_zip_into_uninit, map_into, mul_into, reduce, reduce_axis, reduce_axis_into,
    zip_map2_into, zip_map3_into, ArgReduceOp, ConcatenatePlan, DynamicSlicePlan,
    ErasedArgReducePlan, ErasedConcatenatePlan, ErasedDynamicSlicePlan, ErasedMapOp, ErasedNormPlan,
    ErasedPadPlan, ErasedRawStridedMut, ErasedRawStridedPtr, ErasedRawStridedRef,
    ErasedRawStridedUninitMut, ErasedReducePlan, ErasedReversePlan, ErasedScanPlan, ErasedSlicePlan,
    ErasedZipOp, Exec, NormSpec, Pool, KernelDType, KernelStorageElement, PadPlan, RawStridedMut,
    RawStridedRef, ReduceOp, ReversePlan, ScanOp, ScanOptions, SlicePlan, StridedView,
    StridedViewMut,
};
use strided_kernel::{replay_copy_raw, replay_copy_raw_uninit, CopyPlan};

// ---------------------------------------------------------------------------
// Configuration, thread enforcement and timing
// ---------------------------------------------------------------------------

struct Cfg {
    threads: usize,
    timing: bool,
    manifest: bool,
    runs: usize,
    warmup: usize,
    shrink: usize,
    filter: Option<String>,
}

/// The one worker pool of the process, built once in `main` outside any timed
/// region. Thread count is a property of this pool, not of the global rayon pool.
static POOL: std::sync::OnceLock<Pool> = std::sync::OnceLock::new();

/// Mint a placement token for `threads` workers (tokens are not `Clone`).
fn exec_for(threads: usize) -> Exec<'static> {
    if threads == 1 {
        Exec::serial()
    } else {
        Exec::new(POOL.get().expect("pool built in main"), threads).unwrap()
    }
}

impl Cfg {
    fn exec(&self) -> Exec<'static> {
        exec_for(self.threads)
    }

    fn enabled(&self, case: &str) -> bool {
        // A manifest describes the whole harness, whatever this run selected.
        self.manifest
            || self.filter.as_deref().map_or(true, |f| case.contains(f))
    }

    /// Run `f` once (check mode) or `warmup` + `runs` times and print the median.
    fn measure(&self, case: &str, variant: &str, mut f: impl FnMut()) {
        if !self.timing {
            f();
            if self.manifest {
                println!("{case},{variant},{}", self.threads);
            }
            return;
        }
        for _ in 0..self.warmup {
            f();
        }
        let mut ns = Vec::with_capacity(self.runs);
        for _ in 0..self.runs {
            let start = Instant::now();
            f();
            ns.push(start.elapsed().as_nanos());
        }
        ns.sort_unstable();
        let n = ns.len();
        let median = if n % 2 == 1 {
            ns[n / 2]
        } else {
            (ns[n / 2 - 1] + ns[n / 2]) / 2
        };
        println!("{case},{variant},{},{median},{n}", self.threads);
    }

    fn ok(&self, case: &str, variant: &str) {
        if !self.manifest {
            eprintln!("CHECK {case} {variant} threads={} ok", self.threads);
        }
    }

    fn d(&self, extent: usize) -> usize {
        (extent / self.shrink).max(1)
    }

    fn n1(&self, len: usize) -> usize {
        (len / (self.shrink * self.shrink)).max(1)
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    env::var(name)
        .ok()
        .map(|v| v.parse().unwrap_or_else(|_| panic!("{name} must be an integer")))
        .unwrap_or(default)
}

static SEEN_WORKER: std::sync::Mutex<Vec<std::thread::ThreadId>> = std::sync::Mutex::new(Vec::new());

/// Number of OS threads in this process, when the platform exposes it.
fn os_thread_count() -> Option<usize> {
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        return status
            .lines()
            .find_map(|l| l.strip_prefix("Threads:"))
            .and_then(|v| v.trim().parse().ok());
    }
    // macOS: `ps -M` prints one header line plus one line per thread.
    let out = std::process::Command::new("ps")
        .args(["-M", "-p", &std::process::id().to_string()])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let lines = String::from_utf8_lossy(&out.stdout).lines().count();
    lines.checked_sub(1)
}

/// Verify that the effective thread budget is `cfg.threads`.
fn verify_threads(cfg: &Cfg) {
    // Probe: a large typed map records which threads executed elements.
    let n = 1 << 22;
    let src = vec![1.0f64; n];
    let mut dst = vec![0.0f64; n];
    let dims = [n];
    let sv: StridedView<f64> = StridedView::new(&src, &dims, &[1], 0).unwrap();
    let mut dv = StridedViewMut::new(&mut dst, &dims, &[1], 0).unwrap();
    SEEN_WORKER.lock().unwrap().clear();
    map_into(
        &mut dv,
        &sv,
        |x| {
            let id = std::thread::current().id();
            let mut seen = SEEN_WORKER.lock().unwrap();
            if !seen.contains(&id) {
                seen.push(id);
            }
            x
        },
        cfg.exec(),
    )
    .unwrap();
    let observed = SEEN_WORKER.lock().unwrap().len();
    assert!(
        observed <= cfg.threads,
        "probe observed {observed} workers > requested {}",
        cfg.threads
    );
    let os = os_thread_count();
    eprintln!(
        "# threads: requested={} probe_workers={observed} os_threads={}",
        cfg.threads,
        os.map_or("unknown".to_string(), |v| v.to_string())
    );
    if let Some(os) = os {
        // Main thread (blocked in the pool entry) plus the pool workers.
        assert!(
            os <= cfg.threads + 1,
            "process has {os} OS threads, more than main + {} workers",
            cfg.threads
        );
    }
    if cfg.threads > 1 && observed == 1 {
        eprintln!("# warning: typed map_into probe stayed on one worker at {} threads", cfg.threads);
    }
}

// ---------------------------------------------------------------------------
// Raw-pointer helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline(always)]
    fn get(self) -> *mut T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SendConst<T>(*const T);
unsafe impl<T> Send for SendConst<T> {}
unsafe impl<T> Sync for SendConst<T> {}
impl<T> SendConst<T> {
    #[inline(always)]
    fn get(self) -> *const T {
        self.0
    }
}

/// Split `0..n` into `threads` chunks (multiples of `align`) and run `f(start, end)`.
fn par_ranges(threads: usize, n: usize, align: usize, f: impl Fn(usize, usize) + Sync) {
    if threads == 1 || n <= align {
        f(0, n);
        return;
    }
    let per = n.div_ceil(threads).div_ceil(align) * align;
    exec_for(threads).for_ranges(n, per.try_into().unwrap(), |r| f(r.start, r.end));
}

/// Same as `par_ranges`, returning per-chunk results in chunk order.
fn par_map_ranges<R: Send + Default + Clone>(
    threads: usize,
    n: usize,
    align: usize,
    f: impl Fn(usize, usize) -> R + Sync,
) -> Vec<R> {
    if threads == 1 || n <= align {
        return vec![f(0, n)];
    }
    let per = n.div_ceil(threads).div_ceil(align) * align;
    let chunks = n.div_ceil(per);
    let out = std::sync::Mutex::new(vec![R::default(); chunks]);
    exec_for(threads).for_ranges(n, per.try_into().unwrap(), |r| {
        let v = f(r.start, r.end);
        out.lock().unwrap()[r.start / per] = v;
    });
    out.into_inner().unwrap()
}

/// Parallel memcpy of `len` elements.
fn par_copy<T: Copy>(threads: usize, dst: *mut T, src: *const T, len: usize) {
    let (d, s) = (SendPtr(dst), SendConst(src));
    par_ranges(threads, len, 4096, |a, b| unsafe {
        std::ptr::copy_nonoverlapping(s.get().add(a), d.get().add(a), b - a);
    });
}

// ---------------------------------------------------------------------------
// Element types
// ---------------------------------------------------------------------------

trait Elem: KernelStorageElement + Copy + Send + Sync + std::fmt::Debug {
    const NAME: &'static str;
    fn gen(i: usize, which: u32) -> Self;
    fn sentinel() -> Self;
    fn close(a: Self, b: Self) -> bool;
}

impl Elem for f64 {
    const NAME: &'static str = "f64";
    fn gen(i: usize, which: u32) -> Self {
        match which {
            // lhs: mixed sign
            0 => ((i % 97) as f64 - 48.0) / 32.0,
            // rhs: strictly positive, safe divisor
            _ => 0.5 + (i % 89) as f64 / 64.0,
        }
    }
    fn sentinel() -> Self {
        f64::NAN
    }
    fn close(a: Self, b: Self) -> bool {
        a == b || (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
    }
}

impl Elem for Complex64 {
    const NAME: &'static str = "c64";
    fn gen(i: usize, which: u32) -> Self {
        Complex64::new(f64::gen(i, which), f64::gen(i + 13, 1 - which.min(1)))
    }
    fn sentinel() -> Self {
        Complex64::new(f64::NAN, f64::NAN)
    }
    fn close(a: Self, b: Self) -> bool {
        a == b || (a - b).norm() <= 1e-12 * a.norm().max(b.norm())
    }
}

fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

fn nan_min(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a <= b {
        a
    } else {
        b
    }
}

fn check_all<T: Copy + std::fmt::Debug>(
    case: &str,
    variant: &str,
    out: &[T],
    close: impl Fn(T, T) -> bool,
    expected: impl Fn(usize) -> T,
) {
    for (k, &v) in out.iter().enumerate() {
        let e = expected(k);
        assert!(close(v, e), "{case} {variant}: index {k}: got {v:?}, expected {e:?}");
    }
}

/// Read a fully overwritten uninitialized buffer.
fn assume_init<T>(buf: &[MaybeUninit<T>]) -> &[T] {
    // SAFETY: callers only use this after a kernel returned Ok and fully
    // overwrote every reachable slot of a compact destination.
    unsafe { std::slice::from_raw_parts(buf.as_ptr().cast::<T>(), buf.len()) }
}

// ---------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    /// 1D compact operands.
    Contig,
    /// 2D column-major destination and rhs, row-major (transposed) lhs.
    Trans,
}

struct EwShape {
    dims: Vec<usize>,
    lhs_strides: Vec<isize>,
    col_strides: Vec<isize>,
    len: usize,
    rows: usize,
    cols: usize,
}

fn ew_shape(cfg: &Cfg, layout: Layout) -> EwShape {
    match layout {
        Layout::Contig => {
            let n = cfg.n1(33_554_432);
            EwShape {
                dims: vec![n],
                lhs_strides: vec![1],
                col_strides: vec![1],
                len: n,
                rows: n,
                cols: 1,
            }
        }
        Layout::Trans => {
            let (r, c) = (cfg.d(8192), cfg.d(4096));
            EwShape {
                dims: vec![r, c],
                lhs_strides: vec![c as isize, 1],
                col_strides: vec![1, r as isize],
                len: r * c,
                rows: r,
                cols: c,
            }
        }
    }
}

/// Offset in the lhs buffer of destination linear index `k` (column-major).
#[inline(always)]
fn lhs_offset(s: &EwShape, k: usize) -> usize {
    if s.cols == 1 {
        k
    } else {
        let (i, j) = (k % s.rows, k / s.rows);
        j + i * s.cols
    }
}

const TILE: usize = 64;

fn layout_label(layout: Layout) -> &'static str {
    match layout {
        Layout::Contig => "contig",
        Layout::Trans => "trans",
    }
}

fn bench_binary<T: Elem>(
    cfg: &Cfg,
    opname: &str,
    layout: Layout,
    op: ErasedZipOp,
    f: impl Fn(T, T) -> T + Sync + Send + Copy,
) {
    let case = format!("ew_{opname}_{}_{}", T::NAME, layout_label(layout));
    if !cfg.enabled(&case) {
        return;
    }
    let s = ew_shape(cfg, layout);
    let a: Vec<T> = (0..s.len).map(|i| T::gen(i, 0)).collect();
    let b: Vec<T> = (0..s.len).map(|i| T::gen(i, 1)).collect();
    let mut out = vec![T::sentinel(); s.len];
    let expected = |k: usize| f(a[lhs_offset(&s, k)], b[k]);

    // raw
    {
        let (pa, pb, pd) = (SendConst(a.as_ptr()), SendConst(b.as_ptr()), SendPtr(out.as_mut_ptr()));
        let (rows, cols, len) = (s.rows, s.cols, s.len);
        let threads = cfg.threads;
        cfg.measure(&case, "raw", || {
            if cols == 1 {
                par_ranges(threads, len, 4096, |lo, hi| unsafe {
                    let d = std::slice::from_raw_parts_mut(pd.get().add(lo), hi - lo);
                    let x = std::slice::from_raw_parts(pa.get().add(lo), hi - lo);
                    let y = std::slice::from_raw_parts(pb.get().add(lo), hi - lo);
                    for ((d, &x), &y) in d.iter_mut().zip(x).zip(y) {
                        *d = f(x, y);
                    }
                });
            } else {
                // Tiled transpose-read loop, parallel over column tiles.
                par_ranges(threads, cols, TILE, |c0, c1| unsafe {
                    let (a, b, d) = (pa.get(), pb.get(), pd.get());
                    for jb in (c0..c1).step_by(TILE) {
                        let je = (jb + TILE).min(c1);
                        for ib in (0..rows).step_by(TILE) {
                            let ie = (ib + TILE).min(rows);
                            for j in jb..je {
                                for i in ib..ie {
                                    *d.add(i + j * rows) = f(*a.add(j + i * cols), *b.add(i + j * rows));
                                }
                            }
                        }
                    }
                });
            }
            black_box(pd.get());
        });
    }
    check_all(&case, "raw", &out, T::close, expected);
    cfg.ok(&case, "raw");

    // typed
    out.fill(T::sentinel());
    {
        let av: StridedView<T> = StridedView::new(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let bv: StridedView<T> = StridedView::new(&b, &s.dims, &s.col_strides, 0).unwrap();
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "typed", || {
            { zip_map2_into(&mut dv, black_box(&av), black_box(&bv), f, cfg.exec()).unwrap() };
            black_box(&mut dv);
        });
    }
    check_all(&case, "typed", &out, T::close, expected);
    cfg.ok(&case, "typed");

    // erased (initialized destination)
    out.fill(T::sentinel());
    {
        let ar = ErasedRawStridedRef::from_slice(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let br = ErasedRawStridedRef::from_slice(&b, &s.dims, &s.col_strides, 0).unwrap();
        let (ap, bp) = (ErasedRawStridedPtr::from_ref(&ar), ErasedRawStridedPtr::from_ref(&br));
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "erased", || {
            erased_zip_into(T::DTYPE, op, &mut dest, black_box(&ap), black_box(&bp), cfg.exec()).unwrap();
            black_box(&mut dest);
        });
    }
    check_all(&case, "erased", &out, T::close, expected);
    cfg.ok(&case, "erased");
    drop(out);

    // erased (uninitialized destination)
    let mut out_u = vec![MaybeUninit::<T>::uninit(); s.len];
    {
        let ar = ErasedRawStridedRef::from_slice(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let br = ErasedRawStridedRef::from_slice(&b, &s.dims, &s.col_strides, 0).unwrap();
        let (ap, bp) = (ErasedRawStridedPtr::from_ref(&ar), ErasedRawStridedPtr::from_ref(&br));
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut out_u, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "erased_uninit", || {
            erased_zip_into_uninit(T::DTYPE, op, &mut dest, black_box(&ap), black_box(&bp), cfg.exec())
                .unwrap();
            black_box(&mut dest);
        });
    }
    check_all(&case, "erased_uninit", assume_init(&out_u), T::close, expected);
    cfg.ok(&case, "erased_uninit");
}

fn bench_unary<T: Elem, U: Elem>(
    cfg: &Cfg,
    opname: &str,
    layout: Layout,
    op: ErasedMapOp,
    f: impl Fn(T) -> U + Sync + Send + Copy,
) {
    let case = format!("ew_{opname}_{}_{}", T::NAME, layout_label(layout));
    if !cfg.enabled(&case) {
        return;
    }
    let s = ew_shape(cfg, layout);
    let a: Vec<T> = (0..s.len).map(|i| T::gen(i, 0)).collect();
    let mut out = vec![U::sentinel(); s.len];
    let expected = |k: usize| f(a[lhs_offset(&s, k)]);

    {
        let (pa, pd) = (SendConst(a.as_ptr()), SendPtr(out.as_mut_ptr()));
        let (rows, cols, len) = (s.rows, s.cols, s.len);
        let threads = cfg.threads;
        cfg.measure(&case, "raw", || {
            if cols == 1 {
                par_ranges(threads, len, 4096, |lo, hi| unsafe {
                    let d = std::slice::from_raw_parts_mut(pd.get().add(lo), hi - lo);
                    let x = std::slice::from_raw_parts(pa.get().add(lo), hi - lo);
                    for (d, &x) in d.iter_mut().zip(x) {
                        *d = f(x);
                    }
                });
            } else {
                par_ranges(threads, cols, TILE, |c0, c1| unsafe {
                    let (a, d) = (pa.get(), pd.get());
                    for jb in (c0..c1).step_by(TILE) {
                        let je = (jb + TILE).min(c1);
                        for ib in (0..rows).step_by(TILE) {
                            let ie = (ib + TILE).min(rows);
                            for j in jb..je {
                                for i in ib..ie {
                                    *d.add(i + j * rows) = f(*a.add(j + i * cols));
                                }
                            }
                        }
                    }
                });
            }
            black_box(pd.get());
        });
    }
    check_all(&case, "raw", &out, U::close, expected);
    cfg.ok(&case, "raw");

    out.fill(U::sentinel());
    {
        let av: StridedView<T> = StridedView::new(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "typed", || {
            { map_into(&mut dv, black_box(&av), f, cfg.exec()).unwrap() };
            black_box(&mut dv);
        });
    }
    check_all(&case, "typed", &out, U::close, expected);
    cfg.ok(&case, "typed");

    out.fill(U::sentinel());
    {
        let ar = ErasedRawStridedRef::from_slice(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let ap = ErasedRawStridedPtr::from_ref(&ar);
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "erased", || {
            erased_map_into(T::DTYPE, op, &mut dest, black_box(&ap), cfg.exec()).unwrap();
            black_box(&mut dest);
        });
    }
    check_all(&case, "erased", &out, U::close, expected);
    cfg.ok(&case, "erased");
    drop(out);

    let mut out_u = vec![MaybeUninit::<U>::uninit(); s.len];
    {
        let ar = ErasedRawStridedRef::from_slice(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let ap = ErasedRawStridedPtr::from_ref(&ar);
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut out_u, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "erased_uninit", || {
            erased_map_into_uninit(T::DTYPE, op, &mut dest, black_box(&ap), cfg.exec()).unwrap();
            black_box(&mut dest);
        });
    }
    check_all(&case, "erased_uninit", assume_init(&out_u), U::close, expected);
    cfg.ok(&case, "erased_uninit");
}

fn elementwise(cfg: &Cfg) {
    for layout in [Layout::Contig, Layout::Trans] {
        bench_binary::<f64>(cfg, "add", layout, ErasedZipOp::Add, |a, b| a + b);
        bench_binary::<f64>(cfg, "sub", layout, ErasedZipOp::Subtract, |a, b| a - b);
        bench_binary::<f64>(cfg, "mul", layout, ErasedZipOp::Multiply, |a, b| a * b);
        bench_binary::<f64>(cfg, "div", layout, ErasedZipOp::Divide, |a, b| a / b);
        bench_binary::<f64>(cfg, "max", layout, ErasedZipOp::Maximum, nan_max);
        bench_binary::<f64>(cfg, "min", layout, ErasedZipOp::Minimum, nan_min);
        bench_unary::<f64, f64>(cfg, "neg", layout, ErasedMapOp::Negate, |a| -a);
        bench_unary::<f64, f64>(cfg, "abs", layout, ErasedMapOp::Abs, |a| a.abs());
    }
    let c = Layout::Contig;
    bench_binary::<Complex64>(cfg, "add", c, ErasedZipOp::Add, |a, b| a + b);
    bench_binary::<Complex64>(cfg, "mul", c, ErasedZipOp::Multiply, |a, b| a * b);
    bench_binary::<Complex64>(cfg, "div", c, ErasedZipOp::Divide, |a, b| a / b);
    bench_unary::<Complex64, Complex64>(cfg, "neg", c, ErasedMapOp::Negate, |a| -a);
    bench_unary::<Complex64, Complex64>(cfg, "conj", c, ErasedMapOp::Conj, |a| a.conj());
    bench_unary::<Complex64, f64>(cfg, "abs", c, ErasedMapOp::Abs, |a| a.norm());
    bench_unary::<Complex64, Complex64>(cfg, "conj", Layout::Trans, ErasedMapOp::Conj, |a| a.conj());
}

// ---------------------------------------------------------------------------
// Checked dtype cast (strided-rs#654): f64 -> i32 with range validation
// ---------------------------------------------------------------------------

/// `cast_f64_i32_{contig,trans}`: the typed `cast_into`, the erased
/// `erased_cast_into` / `erased_cast_into_uninit`, and a raw pointer loop that
/// validates the whole range in a branchless fold before converting, so a
/// refusal never writes the destination.
fn bench_cast(cfg: &Cfg, layout: Layout) {
    let case = format!("cast_f64_i32_{}", layout_label(layout));
    if !cfg.enabled(&case) {
        return;
    }
    let s = ew_shape(cfg, layout);
    let a: Vec<f64> = (0..s.len).map(|i| f64::gen(i, 0)).collect();
    let expected = |k: usize| a[lhs_offset(&s, k)] as i32;
    let invalid = |value: f64| {
        !value.is_finite() || value < i32::MIN as f64 || value > i32::MAX as f64
    };

    // raw: validate the whole range, then convert.
    let mut out = vec![i32::MIN; s.len];
    {
        let (pa, pd) = (SendConst(a.as_ptr()), SendPtr(out.as_mut_ptr()));
        let (rows, cols, len) = (s.rows, s.cols, s.len);
        let threads = cfg.threads;
        cfg.measure(&case, "raw", || {
            if cols == 1 {
                let any_bad = par_map_ranges(threads, len, 4096, |lo, hi| unsafe {
                    let x = std::slice::from_raw_parts(pa.get().add(lo), hi - lo);
                    let mut bad = false;
                    for &v in x {
                        bad |= invalid(v);
                    }
                    bad
                })
                .into_iter()
                .any(|bad| bad);
                assert!(!any_bad, "raw cast input out of range");
                par_ranges(threads, len, 4096, |lo, hi| unsafe {
                    let x = std::slice::from_raw_parts(pa.get().add(lo), hi - lo);
                    let d = std::slice::from_raw_parts_mut(pd.get().add(lo), hi - lo);
                    for (d, &v) in d.iter_mut().zip(x) {
                        *d = v as i32;
                    }
                });
            } else {
                let any_bad = par_map_ranges(threads, cols, TILE, |c0, c1| unsafe {
                    let a = pa.get();
                    let mut bad = false;
                    for jb in (c0..c1).step_by(TILE) {
                        let je = (jb + TILE).min(c1);
                        for ib in (0..rows).step_by(TILE) {
                            let ie = (ib + TILE).min(rows);
                            for j in jb..je {
                                for i in ib..ie {
                                    bad |= invalid(*a.add(j + i * cols));
                                }
                            }
                        }
                    }
                    bad
                })
                .into_iter()
                .any(|bad| bad);
                assert!(!any_bad, "raw cast input out of range");
                par_ranges(threads, cols, TILE, |c0, c1| unsafe {
                    let (a, d) = (pa.get(), pd.get());
                    for jb in (c0..c1).step_by(TILE) {
                        let je = (jb + TILE).min(c1);
                        for ib in (0..rows).step_by(TILE) {
                            let ie = (ib + TILE).min(rows);
                            for j in jb..je {
                                for i in ib..ie {
                                    *d.add(i + j * rows) = *a.add(j + i * cols) as i32;
                                }
                            }
                        }
                    }
                });
            }
            black_box(pd.get());
        });
    }
    check_all(&case, "raw", &out, |x, y| x == y, expected);
    cfg.ok(&case, "raw");

    // typed
    out.fill(i32::MIN);
    {
        let av: StridedView<f64> = StridedView::new(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "typed", || {
            cast_into(&mut dv, black_box(&av), cfg.exec()).unwrap();
            black_box(&mut dv);
        });
    }
    check_all(&case, "typed", &out, |x, y| x == y, expected);
    cfg.ok(&case, "typed");

    // erased (initialized destination)
    out.fill(i32::MIN);
    {
        let ar = ErasedRawStridedRef::from_slice(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let ap = ErasedRawStridedPtr::from_ref(&ar);
        let mut dest =
            ErasedRawStridedMut::from_slice_mut(&mut out, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "erased", || {
            erased_cast_into(&mut dest, black_box(&ap), cfg.exec()).unwrap();
            black_box(&mut dest);
        });
    }
    check_all(&case, "erased", &out, |x, y| x == y, expected);
    cfg.ok(&case, "erased");
    drop(out);

    // erased (uninitialized destination)
    let mut out_u = vec![MaybeUninit::<i32>::uninit(); s.len];
    {
        let ar = ErasedRawStridedRef::from_slice(&a, &s.dims, &s.lhs_strides, 0).unwrap();
        let ap = ErasedRawStridedPtr::from_ref(&ar);
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut out_u, &s.dims, &s.col_strides, 0)
                .unwrap();
        cfg.measure(&case, "erased_uninit", || {
            erased_cast_into_uninit(&mut dest, black_box(&ap), cfg.exec()).unwrap();
            black_box(&mut dest);
        });
    }
    check_all(&case, "erased_uninit", assume_init(&out_u), |x, y| x == y, expected);
    cfg.ok(&case, "erased_uninit");
}

fn casts(cfg: &Cfg) {
    for layout in [Layout::Contig, Layout::Trans] {
        bench_cast(cfg, layout);
    }
}

// ---------------------------------------------------------------------------
// Transposed-operand multiply (strided-rs#285 range-path change)
// ---------------------------------------------------------------------------

/// `mul_into` and `zip_map2_into` with the destination and one operand column
/// major and the other operand transposed (row major relative to the
/// destination). `at`: the lhs is transposed; `bt`: the rhs is transposed.
fn bench_tmul<T: Elem + std::ops::Mul<Output = T>>(
    cfg: &Cfg,
    dims: &[usize],
    transposed_lhs: bool,
) {
    let nominal = if dims.len() == 2 {
        "2048x2048"
    } else {
        "32x32x32x32"
    };
    let side = if transposed_lhs { "at" } else { "bt" };
    let case = format!("tmul_{}_{nominal}_{side}", T::NAME);
    if !cfg.enabled(&case) {
        return;
    }
    let len: usize = dims.iter().product();
    let col: Vec<isize> = {
        let mut acc = 1isize;
        dims.iter()
            .map(|&d| {
                let s = acc;
                acc *= d as isize;
                s
            })
            .collect()
    };
    let row: Vec<isize> = {
        let mut acc = 1isize;
        let mut v: Vec<isize> = dims
            .iter()
            .rev()
            .map(|&d| {
                let s = acc;
                acc *= d as isize;
                s
            })
            .collect();
        v.reverse();
        v
    };
    let (a_strides, b_strides) = if transposed_lhs {
        (&row, &col)
    } else {
        (&col, &row)
    };
    let a: Vec<T> = (0..len).map(|i| T::gen(i, 0)).collect();
    let b: Vec<T> = (0..len).map(|i| T::gen(i, 1)).collect();
    let mut out = vec![T::sentinel(); len];
    // Buffer offset of destination linear index `k` (column major) under `strides`.
    let offset = |k: usize, strides: &[isize]| {
        let mut k = k;
        let mut off = 0isize;
        for (&d, &s) in dims.iter().zip(strides) {
            off += (k % d) as isize * s;
            k /= d;
        }
        off as usize
    };
    let expected = |k: usize| a[offset(k, a_strides)] * b[offset(k, b_strides)];

    let av: StridedView<T> = StridedView::new(&a, dims, a_strides, 0).unwrap();
    let bv: StridedView<T> = StridedView::new(&b, dims, b_strides, 0).unwrap();
    {
        let mut dv = StridedViewMut::new(&mut out, dims, &col, 0).unwrap();
        cfg.measure(&case, "mul_into", || {
            { mul_into(&mut dv, black_box(&av), black_box(&bv), cfg.exec()).unwrap() };
            black_box(&mut dv);
        });
    }
    check_all(&case, "mul_into", &out, T::close, expected);
    cfg.ok(&case, "mul_into");

    out.fill(T::sentinel());
    {
        let mut dv = StridedViewMut::new(&mut out, dims, &col, 0).unwrap();
        cfg.measure(&case, "zip_map2_into", || {
            { {
                zip_map2_into(&mut dv, black_box(&av), black_box(&bv), |x, y| x * y, cfg.exec()).unwrap()
            } };
            black_box(&mut dv);
        });
    }
    check_all(&case, "zip_map2_into", &out, T::close, expected);
    cfg.ok(&case, "zip_map2_into");
}

fn transposed_mul(cfg: &Cfg) {
    let shapes = [vec![cfg.d(2048), cfg.d(2048)], vec![cfg.d(32); 4]];
    for dims in &shapes {
        for transposed_lhs in [false, true] {
            bench_tmul::<f64>(cfg, dims, transposed_lhs);
            bench_tmul::<Complex64>(cfg, dims, transposed_lhs);
        }
    }
}

// ---------------------------------------------------------------------------
// Ternary elementwise: select and clamp
// ---------------------------------------------------------------------------

/// Irregular predicate pattern shared with the Julia script (0-based `i`).
fn gen_pred(i: usize) -> bool {
    (i * 7919) % 13 < 6
}

/// Clamp operand: the lhs generator with a sparse NaN to exercise propagation.
fn gen_clamp_x(i: usize) -> f64 {
    if i % 1021 == 0 {
        f64::NAN
    } else {
        f64::gen(i, 0)
    }
}

/// Scalar clamp with the strided semantics: any NaN operand gives NaN, ties
/// return the bound, and `lo > hi` returns `hi`.
#[inline(always)]
fn nan_clamp(x: f64, lo: f64, hi: f64) -> f64 {
    let raised = if lo >= x { lo } else { x };
    let lowered = if hi <= raised { hi } else { raised };
    if x.is_nan() | lo.is_nan() | hi.is_nan() {
        f64::NAN
    } else {
        lowered
    }
}

/// Exact comparison that treats every NaN as equal.
fn same_f64(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// `out[k] = f(p[lhs(k)], b[k], c[k])` with f64 output. The first operand uses
/// the lhs layout (row major for `Trans`), the others and the destination are
/// column major. There is no initialized erased select or clamp entry, so the
/// erased rows use the uninitialized destination entries only.
#[allow(clippy::too_many_arguments)]
fn bench_ternary<P: KernelStorageElement + Send + Sync + std::fmt::Debug>(
    cfg: &Cfg,
    opname: &str,
    layout: Layout,
    gen_p: impl Fn(usize) -> P,
    gen_b: impl Fn(usize) -> f64,
    gen_c: impl Fn(usize) -> f64,
    f: impl Fn(P, f64, f64) -> f64 + Sync + Send + Copy,
    erased: impl Fn(
        &mut ErasedRawStridedUninitMut<'_>,
        &ErasedRawStridedPtr<'_>,
        &ErasedRawStridedPtr<'_>,
        &ErasedRawStridedPtr<'_>,
        Exec<'_>,
    ),
) {
    let case = format!("ter_{opname}_f64_{}", layout_label(layout));
    if !cfg.enabled(&case) {
        return;
    }
    let s = ew_shape(cfg, layout);
    let p: Vec<P> = (0..s.len).map(gen_p).collect();
    let b: Vec<f64> = (0..s.len).map(gen_b).collect();
    let c: Vec<f64> = (0..s.len).map(gen_c).collect();
    let mut out = vec![f64::NAN; s.len];
    let expected = |k: usize| f(p[lhs_offset(&s, k)], b[k], c[k]);
    let sentinel = -12345.0;

    // raw
    out.fill(sentinel);
    {
        let (pp, pb, pc, pd) = (
            SendConst(p.as_ptr()),
            SendConst(b.as_ptr()),
            SendConst(c.as_ptr()),
            SendPtr(out.as_mut_ptr()),
        );
        let (rows, cols, len) = (s.rows, s.cols, s.len);
        let threads = cfg.threads;
        cfg.measure(&case, "raw", || {
            if cols == 1 {
                par_ranges(threads, len, 4096, |lo, hi| unsafe {
                    let d = std::slice::from_raw_parts_mut(pd.get().add(lo), hi - lo);
                    let x = std::slice::from_raw_parts(pp.get().add(lo), hi - lo);
                    let y = std::slice::from_raw_parts(pb.get().add(lo), hi - lo);
                    let z = std::slice::from_raw_parts(pc.get().add(lo), hi - lo);
                    for (((d, &x), &y), &z) in d.iter_mut().zip(x).zip(y).zip(z) {
                        *d = f(x, y, z);
                    }
                });
            } else {
                par_ranges(threads, cols, TILE, |c0, c1| unsafe {
                    let (p, b, c, d) = (pp.get(), pb.get(), pc.get(), pd.get());
                    for jb in (c0..c1).step_by(TILE) {
                        let je = (jb + TILE).min(c1);
                        for ib in (0..rows).step_by(TILE) {
                            let ie = (ib + TILE).min(rows);
                            for j in jb..je {
                                for i in ib..ie {
                                    let k = i + j * rows;
                                    *d.add(k) = f(*p.add(j + i * cols), *b.add(k), *c.add(k));
                                }
                            }
                        }
                    }
                });
            }
            black_box(pd.get());
        });
    }
    check_all(&case, "raw", &out, same_f64, expected);
    cfg.ok(&case, "raw");

    // typed
    out.fill(sentinel);
    {
        let pv: StridedView<P> = StridedView::new(&p, &s.dims, &s.lhs_strides, 0).unwrap();
        let bv: StridedView<f64> = StridedView::new(&b, &s.dims, &s.col_strides, 0).unwrap();
        let cv: StridedView<f64> = StridedView::new(&c, &s.dims, &s.col_strides, 0).unwrap();
        let mut dv = StridedViewMut::new(&mut out, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "typed", || {
            { {
                zip_map3_into(&mut dv, black_box(&pv), black_box(&bv), black_box(&cv), f, cfg.exec()).unwrap()
            } };
            black_box(&mut dv);
        });
    }
    check_all(&case, "typed", &out, same_f64, expected);
    cfg.ok(&case, "typed");
    drop(out);

    // erased (uninitialized destination)
    let mut out_u = vec![MaybeUninit::<f64>::uninit(); s.len];
    {
        let pr = ErasedRawStridedRef::from_slice(&p, &s.dims, &s.lhs_strides, 0).unwrap();
        let br = ErasedRawStridedRef::from_slice(&b, &s.dims, &s.col_strides, 0).unwrap();
        let cr = ErasedRawStridedRef::from_slice(&c, &s.dims, &s.col_strides, 0).unwrap();
        let (pp, bp, cp) = (
            ErasedRawStridedPtr::from_ref(&pr),
            ErasedRawStridedPtr::from_ref(&br),
            ErasedRawStridedPtr::from_ref(&cr),
        );
        let mut dest =
            ErasedRawStridedUninitMut::from_uninit_slice(&mut out_u, &s.dims, &s.col_strides, 0).unwrap();
        cfg.measure(&case, "erased_uninit", || {
            erased(&mut dest, black_box(&pp), black_box(&bp), black_box(&cp), cfg.exec());
            black_box(&mut dest);
        });
    }
    check_all(&case, "erased_uninit", assume_init(&out_u), same_f64, expected);
    cfg.ok(&case, "erased_uninit");
}

fn ternary(cfg: &Cfg) {
    for layout in [Layout::Contig, Layout::Trans] {
        bench_ternary(
            cfg,
            "select",
            layout,
            gen_pred,
            |i| f64::gen(i, 0),
            |i| f64::gen(i, 1),
            |p: bool, a: f64, b: f64| if p { a } else { b },
            |dest, p, a, b, ctx| {
                erased_select_into_uninit(KernelDType::F64, dest, p, a, b, ctx).unwrap()
            },
        );
        bench_ternary(
            cfg,
            "clamp",
            layout,
            gen_clamp_x,
            |_| -0.25,
            |_| 0.25,
            nan_clamp,
            |dest, x, lo, hi, ctx| {
                erased_clamp_into_uninit(KernelDType::F64, dest, x, lo, hi, ctx).unwrap()
            },
        );
    }
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Red {
    Sum,
    Prod,
    Max,
    Min,
}

impl Red {
    fn label(self) -> &'static str {
        match self {
            Red::Sum => "sum",
            Red::Prod => "prod",
            Red::Max => "max",
            Red::Min => "min",
        }
    }
    fn op(self) -> ReduceOp {
        match self {
            Red::Sum => ReduceOp::Sum,
            Red::Prod => ReduceOp::Product,
            Red::Max => ReduceOp::Max,
            Red::Min => ReduceOp::Min,
        }
    }
    fn init(self) -> f64 {
        match self {
            Red::Sum => 0.0,
            Red::Prod => 1.0,
            Red::Max => f64::NEG_INFINITY,
            Red::Min => f64::INFINITY,
        }
    }
    #[inline(always)]
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Red::Sum => a + b,
            Red::Prod => a * b,
            Red::Max => nan_max(a, b),
            Red::Min => nan_min(a, b),
        }
    }
    fn gen(self, i: usize) -> f64 {
        match self {
            Red::Prod => 1.0 + ((i % 1013) as f64 - 506.0) * 1e-9,
            _ => 0.5 + (i % 1013) as f64 / 1013.0 + (i % 7) as f64 * 1e-3,
        }
    }
    fn close(self, a: f64, b: f64) -> bool {
        match self {
            Red::Max | Red::Min => a == b,
            _ => a == b || (a - b).abs() <= 1e-9 * a.abs().max(b.abs()),
        }
    }
}

/// Eight-lane contiguous reduction leaf; max/min use select plus a NaN flag.
#[inline(always)]
fn raw_reduce_contig(red: Red, x: &[f64]) -> f64 {
    let mut acc = [red.init(); 8];
    let mut nan = false;
    let chunks = x.chunks_exact(8);
    let tail = chunks.remainder();
    match red {
        Red::Sum => {
            for c in chunks {
                for l in 0..8 {
                    acc[l] += c[l];
                }
            }
        }
        Red::Prod => {
            for c in chunks {
                for l in 0..8 {
                    acc[l] *= c[l];
                }
            }
        }
        Red::Max => {
            let mut flag = [false; 8];
            for c in chunks {
                for l in 0..8 {
                    flag[l] |= c[l].is_nan();
                    acc[l] = if c[l] > acc[l] { c[l] } else { acc[l] };
                }
            }
            nan = flag.iter().any(|&f| f);
        }
        Red::Min => {
            let mut flag = [false; 8];
            for c in chunks {
                for l in 0..8 {
                    flag[l] |= c[l].is_nan();
                    acc[l] = if c[l] < acc[l] { c[l] } else { acc[l] };
                }
            }
            nan = flag.iter().any(|&f| f);
        }
    }
    let mut r = red.init();
    for &v in acc.iter().chain(tail) {
        r = red.apply(r, v);
    }
    if nan {
        f64::NAN
    } else {
        r
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Axes {
    All,
    Axis0,
    Axis1,
}

fn bench_reduce(cfg: &Cfg, red: Red, axes: Axes, rows0: usize, cols0: usize) {
    let axes_label = match axes {
        Axes::All => "all",
        Axes::Axis0 => "axis0",
        Axes::Axis1 => "axis1",
    };
    let case = format!("red_{}_{axes_label}_{rows0}x{cols0}", red.label());
    if !cfg.enabled(&case) {
        return;
    }
    let (rows, cols) = (cfg.d(rows0), cfg.d(cols0));
    let n = rows * cols;
    let dims = [rows, cols];
    let strides = [1isize, rows as isize];
    let a: Vec<f64> = (0..n).map(|i| red.gen(i)).collect();
    let out_len = match axes {
        Axes::All => 1,
        Axes::Axis0 => cols,
        Axes::Axis1 => rows,
    };
    // Plain sequential reference.
    let reference: Vec<f64> = match axes {
        Axes::All => vec![a.iter().fold(red.init(), |acc, &x| red.apply(acc, x))],
        Axes::Axis0 => (0..cols)
            .map(|j| a[j * rows..(j + 1) * rows].iter().fold(red.init(), |acc, &x| red.apply(acc, x)))
            .collect(),
        Axes::Axis1 => (0..rows)
            .map(|i| (0..cols).fold(red.init(), |acc, j| red.apply(acc, a[i + j * rows])))
            .collect(),
    };
    let check = |variant: &str, out: &[f64]| {
        check_all(&case, variant, out, |x, y| red.close(x, y), |k| reference[k]);
        cfg.ok(&case, variant);
    };
    let threads = cfg.threads;
    let mut out = vec![f64::NAN; out_len];

    // raw
    {
        let pa = SendConst(a.as_ptr());
        let pd = SendPtr(out.as_mut_ptr());
        cfg.measure(&case, "raw", || {
            match axes {
                Axes::All => {
                    let parts = par_map_ranges(threads, n, 4096, |lo, hi| unsafe {
                        raw_reduce_contig(red, std::slice::from_raw_parts(pa.get().add(lo), hi - lo))
                    });
                    let r = parts.into_iter().fold(red.init(), |acc, v| red.apply(acc, v));
                    unsafe { *pd.get() = r };
                }
                Axes::Axis0 => par_ranges(threads, cols, 1, |c0, c1| unsafe {
                    for j in c0..c1 {
                        let col = std::slice::from_raw_parts(pa.get().add(j * rows), rows);
                        *pd.get().add(j) = raw_reduce_contig(red, col);
                    }
                }),
                Axes::Axis1 => par_ranges(threads, rows, 512, |r0, r1| unsafe {
                    let d = std::slice::from_raw_parts_mut(pd.get().add(r0), r1 - r0);
                    d.fill(red.init());
                    let mut nan = false;
                    for j in 0..cols {
                        let x = std::slice::from_raw_parts(pa.get().add(r0 + j * rows), r1 - r0);
                        match red {
                            Red::Sum => d.iter_mut().zip(x).for_each(|(d, &x)| *d += x),
                            Red::Prod => d.iter_mut().zip(x).for_each(|(d, &x)| *d *= x),
                            Red::Max => d.iter_mut().zip(x).for_each(|(d, &x)| {
                                nan |= x.is_nan();
                                *d = if x > *d { x } else { *d };
                            }),
                            Red::Min => d.iter_mut().zip(x).for_each(|(d, &x)| {
                                nan |= x.is_nan();
                                *d = if x < *d { x } else { *d };
                            }),
                        }
                    }
                    if nan {
                        // Rare path: recompute with exact NaN propagation.
                        for (k, d) in d.iter_mut().enumerate() {
                            let i = r0 + k;
                            *d = (0..cols).fold(red.init(), |acc, j| red.apply(acc, *pa.get().add(i + j * rows)));
                        }
                    }
                }),
            }
            black_box(pd.get());
        });
    }
    check("raw", &out);

    // typed, destination allocated in prepare so the timed region holds no
    // output allocation
    let mut typed_out = vec![f64::NAN; out_len];
    {
        let av: StridedView<f64> = StridedView::new(&a, &dims, &strides, 0).unwrap();
        let dest_dims = [out_len];
        let dest_strides = [1isize];
        {
            let mut dest = StridedViewMut::new(&mut typed_out, &dest_dims, &dest_strides, 0).unwrap();
            cfg.measure(&case, "typed", || {
                match axes {
                    Axes::All => {
                        let f = move |p, q| red.apply(p, q);
                        let r = reduce(black_box(&av), |x| x, f, red.init(), cfg.exec()).unwrap();
                        dest.set(&[0], r);
                    }
                    Axes::Axis0 | Axes::Axis1 => {
                        let axis = if axes == Axes::Axis0 { 0 } else { 1 };
                        let f = move |p, q| red.apply(p, q);
                        reduce_axis_into(&mut dest, black_box(&av), axis, |x| x, f, red.init(), cfg.exec())
                            .unwrap();
                    }
                }
                black_box(&mut dest);
            });
        }
        check("typed", &typed_out);

        // allocating comparison: `reduce_axis` owns its output, so the allocation
        // is inside the timed region. Only the axis rows have such an entry.
        if axes != Axes::All {
            let axis = if axes == Axes::Axis0 { 0 } else { 1 };
            let mut last = Vec::new();
            cfg.measure(&case, "allocating", || {
                let f = move |p, q| red.apply(p, q);
                let arr = reduce_axis(black_box(&av), axis, |x| x, f, red.init(), cfg.exec()).unwrap();
                last = black_box(arr.into_data());
            });
            check("allocating", &last);
        }
    }

    // erased plan
    out.fill(f64::NAN);
    {
        let (dest_dims, dest_strides): (Vec<usize>, Vec<isize>) = match axes {
            Axes::All => (vec![1], vec![1]),
            Axes::Axis0 => (vec![cols], vec![1]),
            Axes::Axis1 => (vec![rows], vec![1]),
        };
        let plan = match axes {
            Axes::All => ErasedReducePlan::compile(KernelDType::F64, red.op(), &dims, &strides).unwrap(),
            _ => ErasedReducePlan::compile_axes(
                KernelDType::F64,
                red.op(),
                &dims,
                &strides,
                &dest_dims,
                &dest_strides,
                &[if axes == Axes::Axis0 { 0 } else { 1 }],
            )
            .unwrap(),
        };
        let src = ErasedRawStridedRef::from_slice(&a, &dims, &strides, 0).unwrap();
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &dest_dims, &dest_strides, 0).unwrap();
        cfg.measure(&case, "erased", || {
            plan.execute(&mut dest, black_box(&src), cfg.exec()).unwrap();
            black_box(&mut dest);
        });
    }
    check("erased", &out);
}

fn reductions(cfg: &Cfg) {
    for (r, c) in [(8192, 4096), (2048, 2048)] {
        for axes in [Axes::All, Axes::Axis0, Axes::Axis1] {
            for red in [Red::Sum, Red::Prod, Red::Max, Red::Min] {
                bench_reduce(cfg, red, axes, r, c);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single-axis erased plans: scan, arg-reduction and fused norm
// (tensor4all/strided-rs-benchmark-suite#45)
// ---------------------------------------------------------------------------
//
// The three public erased families of strided-basic 0.4.6 have no typed plan
// counterpart, so each case pairs the erased plan with a raw pointer loop over
// the same lines and with the Julia counterpart of the same case name. Every
// case is one `2048 x 2048` column-major source whose operation axis is 0 (unit
// stride) or 1 (strided), the axis choice of `strided-kernel/benches/axis_ops.rs`,
// measured at 1 and 4 threads. The matrix is deliberately small: both scan ops
// on both axes plus each `ScanOptions` flag once, all four arg-reduction ops,
// and both norm kinds with weight and bias on both axes.

/// Side of the single-axis cases: 32 MiB per f64 array, past the LLC of the
/// reference host.
const AXIS_SIDE: usize = 2048;

/// `(dims, strides, lines, axis_len)` of a `AXIS_SIDE x AXIS_SIDE`
/// column-major case operating along `axis`.
fn axis_shape(cfg: &Cfg, axis: usize) -> ([usize; 2], [isize; 2], usize, usize) {
    let side = cfg.d(AXIS_SIDE);
    let dims = [side, side];
    let strides = [1isize, side as isize];
    (dims, strides, dims[1 - axis], dims[axis])
}

/// Offset of the `k`-th element of `line` along `axis`; `line` is the flattened
/// index over the other axis.
#[inline(always)]
fn axis_offset(rows: usize, axis: usize, line: usize, k: usize) -> usize {
    if axis == 0 {
        k + line * rows
    } else {
        line + k * rows
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Scan {
    Sum,
    Prod,
}

impl Scan {
    fn plan(self) -> ScanOp {
        match self {
            Scan::Sum => ScanOp::Sum,
            Scan::Prod => ScanOp::Product,
        }
    }

    fn init(self) -> f64 {
        match self {
            Scan::Sum => 0.0,
            Scan::Prod => 1.0,
        }
    }

    #[inline(always)]
    fn apply(self, acc: f64, x: f64) -> f64 {
        match self {
            Scan::Sum => acc + x,
            Scan::Prod => acc * x,
        }
    }
}

/// Scan input values. The product inputs stay within `1 +/- 5e-4` so a
/// 2048-element `cumprod` cannot overflow.
fn gen_scan(op: Scan, i: usize) -> f64 {
    match op {
        Scan::Sum => f64::gen(i, 0),
        Scan::Prod => 1.0 + ((i % 1013) as f64 - 506.0) * 1e-6,
    }
}

/// Sequential left fold of one line in scan order. The plan documents the same
/// order with no reassociation, so the reference, the raw loop and the plan
/// agree bit for bit.
#[inline(always)]
fn scan_line(
    op: Scan,
    exclusive: bool,
    reverse: bool,
    n: usize,
    mut read: impl FnMut(usize) -> f64,
    mut write: impl FnMut(usize, f64),
) {
    let mut acc = op.init();
    for step in 0..n {
        let k = if reverse { n - 1 - step } else { step };
        if exclusive {
            write(k, acc);
            acc = op.apply(acc, read(k));
        } else {
            acc = op.apply(acc, read(k));
            write(k, acc);
        }
    }
}

fn bench_scan(cfg: &Cfg, case: &str, op: Scan, exclusive: bool, reverse: bool, axis: usize) {
    if !cfg.enabled(case) {
        return;
    }
    let (dims, strides, lines, n) = axis_shape(cfg, axis);
    let rows = dims[0];
    let a: Vec<f64> = (0..rows * dims[1]).map(|i| gen_scan(op, i)).collect();

    let mut reference = vec![f64::NAN; a.len()];
    for line in 0..lines {
        let dst = &mut reference;
        scan_line(
            op,
            exclusive,
            reverse,
            n,
            |k| a[axis_offset(rows, axis, line, k)],
            |k, v| dst[axis_offset(rows, axis, line, k)] = v,
        );
    }

    let mut out = vec![f64::NAN; a.len()];
    {
        let (pa, pd, t) = (SendConst(a.as_ptr()), SendPtr(out.as_mut_ptr()), cfg.threads);
        cfg.measure(case, "raw", || {
            par_ranges(t, lines, 1, |l0, l1| unsafe {
                for line in l0..l1 {
                    scan_line(
                        op,
                        exclusive,
                        reverse,
                        n,
                        |k| *pa.get().add(axis_offset(rows, axis, line, k)),
                        |k, v| *pd.get().add(axis_offset(rows, axis, line, k)) = v,
                    );
                }
            });
            black_box(pd.get());
        });
    }
    check_all(case, "raw", &out, <f64 as Elem>::close, |k| reference[k]);
    cfg.ok(case, "raw");

    out.fill(f64::NAN);
    {
        let options = ScanOptions::new()
            .exclusive(exclusive)
            .reverse(reverse);
        let plan = ErasedScanPlan::compile(
            KernelDType::F64,
            op.plan(),
            &dims,
            &strides,
            &strides,
            axis,
            options,
        )
        .unwrap();
        let src = ErasedRawStridedRef::from_slice(&a, &dims, &strides, 0).unwrap();
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &dims, &strides, 0).unwrap();
        cfg.measure(case, "erased", || {
            plan.execute(&mut dest, black_box(&src), cfg.exec()).unwrap();
            black_box(&mut dest);
        });
    }
    check_all(case, "erased", &out, <f64 as Elem>::close, |k| reference[k]);
    cfg.ok(case, "erased");
}

#[derive(Clone, Copy, PartialEq)]
enum Arg {
    Max,
    Min,
    MaxAbs,
    MinAbs,
}

impl Arg {
    fn plan(self) -> ArgReduceOp {
        match self {
            Arg::Max => ArgReduceOp::Max,
            Arg::Min => ArgReduceOp::Min,
            Arg::MaxAbs => ArgReduceOp::MaxAbs,
            Arg::MinAbs => ArgReduceOp::MinAbs,
        }
    }

    /// Strict comparison, so a tie keeps the lowest index, as the plan
    /// documents.
    #[inline(always)]
    fn better(self, x: f64, best: f64) -> bool {
        match self {
            Arg::Max => x > best,
            Arg::Min => x < best,
            Arg::MaxAbs => x.abs() > best.abs(),
            Arg::MinAbs => x.abs() < best.abs(),
        }
    }
}

#[inline(always)]
fn arg_line(op: Arg, n: usize, mut read: impl FnMut(usize) -> f64) -> i64 {
    let mut best = 0;
    let mut best_v = read(0);
    for k in 1..n {
        let v = read(k);
        if op.better(v, best_v) {
            best = k;
            best_v = v;
        }
    }
    best as i64
}

fn bench_arg(cfg: &Cfg, case: &str, op: Arg, axis: usize) {
    if !cfg.enabled(case) {
        return;
    }
    let (dims, strides, lines, n) = axis_shape(cfg, axis);
    let rows = dims[0];
    let a: Vec<f64> = (0..rows * dims[1]).map(|i| f64::gen(i, 0)).collect();
    let dest_dims = [lines];
    let dest_strides = [1isize];

    let reference: Vec<i64> = (0..lines)
        .map(|line| arg_line(op, n, |k| a[axis_offset(rows, axis, line, k)]))
        .collect();

    let mut out = vec![i64::MIN; lines];
    {
        let (pa, pd, t) = (SendConst(a.as_ptr()), SendPtr(out.as_mut_ptr()), cfg.threads);
        cfg.measure(case, "raw", || {
            par_ranges(t, lines, 1, |l0, l1| unsafe {
                for line in l0..l1 {
                    let idx = arg_line(op, n, |k| *pa.get().add(axis_offset(rows, axis, line, k)));
                    *pd.get().add(line) = idx;
                }
            });
            black_box(pd.get());
        });
    }
    check_all(case, "raw", &out, |a, b| a == b, |k| reference[k]);
    cfg.ok(case, "raw");

    out.fill(i64::MIN);
    {
        let plan = ErasedArgReducePlan::compile(
            KernelDType::F64,
            KernelDType::I64,
            op.plan(),
            &dims,
            &strides,
            &dest_dims,
            &dest_strides,
            axis,
        )
        .unwrap();
        let src = ErasedRawStridedRef::from_slice(&a, &dims, &strides, 0).unwrap();
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &dest_dims, &dest_strides, 0).unwrap();
        cfg.measure(case, "erased", || {
            plan.execute(&mut dest, black_box(&src), cfg.exec()).unwrap();
            black_box(&mut dest);
        });
    }
    check_all(case, "erased", &out, |a, b| a == b, |k| reference[k]);
    cfg.ok(case, "erased");
}

const NORM_EPS: f64 = 1e-5;

#[derive(Clone, Copy, PartialEq)]
enum Norm {
    Layer,
    Rms,
}

impl Norm {
    fn spec(self) -> NormSpec {
        match self {
            Norm::Layer => NormSpec::layer_norm(NORM_EPS),
            Norm::Rms => NormSpec::rms_norm(NORM_EPS),
        }
        .with_weight(1)
        .with_bias(1)
    }
}

/// Weight and bias of the norm cases, indexed by position along the axis.
fn gen_norm_weight(k: usize) -> f64 {
    0.5 + (k % 89) as f64 / 64.0
}

fn gen_norm_bias(k: usize) -> f64 {
    ((k % 97) as f64 - 48.0) / 32.0
}

/// One line of the raw norm baseline: plain two-pass layer norm or single-pass
/// RMS norm in f64, with the affine term.
#[inline(always)]
fn norm_line(
    kind: Norm,
    n: usize,
    mut read: impl FnMut(usize) -> f64,
    weight: impl Fn(usize) -> f64,
    bias: impl Fn(usize) -> f64,
    mut write: impl FnMut(usize, f64),
) {
    let count = n as f64;
    match kind {
        Norm::Layer => {
            let mut sum = 0.0;
            for k in 0..n {
                sum += read(k);
            }
            let mean = sum / count;
            let mut var = 0.0;
            for k in 0..n {
                let d = read(k) - mean;
                var += d * d;
            }
            let inv = 1.0 / (var / count + NORM_EPS).sqrt();
            for k in 0..n {
                write(k, (read(k) - mean) * inv * weight(k) + bias(k));
            }
        }
        Norm::Rms => {
            let mut square = 0.0;
            for k in 0..n {
                let x = read(k);
                square += x * x;
            }
            let inv = 1.0 / (square / count + NORM_EPS).sqrt();
            for k in 0..n {
                write(k, read(k) * inv * weight(k) + bias(k));
            }
        }
    }
}

/// Norm outputs can differ in the last bits from the raw form (the plan uses the
/// shifted two-pass form and eight partial sums on a unit-stride axis).
fn close_norm(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * (1.0 + a.abs().max(b.abs()))
}

fn bench_norm(cfg: &Cfg, case: &str, kind: Norm, axis: usize) {
    if !cfg.enabled(case) {
        return;
    }
    let (dims, strides, lines, n) = axis_shape(cfg, axis);
    let rows = dims[0];
    let x: Vec<f64> = (0..rows * dims[1]).map(|i| f64::gen(i, 1)).collect();
    let weight: Vec<f64> = (0..n).map(gen_norm_weight).collect();
    let bias: Vec<f64> = (0..n).map(gen_norm_bias).collect();

    let mut reference = vec![f64::NAN; x.len()];
    for line in 0..lines {
        let dst = &mut reference;
        norm_line(
            kind,
            n,
            |k| x[axis_offset(rows, axis, line, k)],
            |k| weight[k],
            |k| bias[k],
            |k, v| dst[axis_offset(rows, axis, line, k)] = v,
        );
    }

    let mut out = vec![f64::NAN; x.len()];
    {
        let (px, pw, pb, pd, t) = (
            SendConst(x.as_ptr()),
            SendConst(weight.as_ptr()),
            SendConst(bias.as_ptr()),
            SendPtr(out.as_mut_ptr()),
            cfg.threads,
        );
        cfg.measure(case, "raw", || {
            par_ranges(t, lines, 1, |l0, l1| unsafe {
                for line in l0..l1 {
                    norm_line(
                        kind,
                        n,
                        |k| *px.get().add(axis_offset(rows, axis, line, k)),
                        |k| *pw.get().add(k),
                        |k| *pb.get().add(k),
                        |k, v| *pd.get().add(axis_offset(rows, axis, line, k)) = v,
                    );
                }
            });
            black_box(pd.get());
        });
    }
    check_all(case, "raw", &out, close_norm, |k| reference[k]);
    cfg.ok(case, "raw");

    out.fill(f64::NAN);
    {
        let weights = [n];
        let weight_stride = [1isize];
        let plan = ErasedNormPlan::compile(KernelDType::F64, kind.spec(), &dims, &strides, &strides, axis)
            .unwrap();
        let src = ErasedRawStridedRef::from_slice(&x, &dims, &strides, 0).unwrap();
        let w = ErasedRawStridedRef::from_slice(&weight, &weights, &weight_stride, 0).unwrap();
        let b = ErasedRawStridedRef::from_slice(&bias, &weights, &weight_stride, 0).unwrap();
        let mut dest = ErasedRawStridedMut::from_slice_mut(&mut out, &dims, &strides, 0).unwrap();
        cfg.measure(case, "erased", || {
            plan.execute(&mut dest, black_box(&src), Some(black_box(&w)), Some(black_box(&b)), cfg.exec())
                .unwrap();
            black_box(&mut dest);
        });
    }
    check_all(case, "erased", &out, close_norm, |k| reference[k]);
    cfg.ok(case, "erased");
}

fn axis_plans(cfg: &Cfg) {
    // Scan: both operations on both axes, then each `ScanOptions` flag once.
    bench_scan(cfg, "scan_cumsum_unit_2048x2048", Scan::Sum, false, false, 0);
    bench_scan(cfg, "scan_cumsum_strided_2048x2048", Scan::Sum, false, false, 1);
    bench_scan(cfg, "scan_cumsum_excl_unit_2048x2048", Scan::Sum, true, false, 0);
    bench_scan(cfg, "scan_cumsum_rev_unit_2048x2048", Scan::Sum, false, true, 0);
    bench_scan(cfg, "scan_cumprod_unit_2048x2048", Scan::Prod, false, false, 0);
    bench_scan(cfg, "scan_cumprod_strided_2048x2048", Scan::Prod, false, false, 1);
    // Arg-reduction: all four ops, the two directions on both axes.
    bench_arg(cfg, "argmax_unit_2048x2048", Arg::Max, 0);
    bench_arg(cfg, "argmax_strided_2048x2048", Arg::Max, 1);
    bench_arg(cfg, "argmin_unit_2048x2048", Arg::Min, 0);
    bench_arg(cfg, "argmin_strided_2048x2048", Arg::Min, 1);
    bench_arg(cfg, "argmax_abs_unit_2048x2048", Arg::MaxAbs, 0);
    bench_arg(cfg, "argmin_abs_unit_2048x2048", Arg::MinAbs, 0);
    // Fused norm: both kinds, weight and bias, both axes.
    bench_norm(cfg, "norm_layer_unit_2048x2048", Norm::Layer, 0);
    bench_norm(cfg, "norm_layer_strided_2048x2048", Norm::Layer, 1);
    bench_norm(cfg, "norm_rms_unit_2048x2048", Norm::Rms, 0);
    bench_norm(cfg, "norm_rms_strided_2048x2048", Norm::Rms, 1);
}

// ---------------------------------------------------------------------------
// Structural copy plans
// ---------------------------------------------------------------------------

fn gen_copy(i: usize) -> f64 {
    i as f64 * 0.5 + 1.0
}

/// Destination column-major `rows x cols`, checked against `expected(i, j)`.
fn check_2d(cfg: &Cfg, case: &str, variant: &str, out: &[f64], rows: usize, expected: impl Fn(usize, usize) -> f64) {
    check_all(case, variant, out, |a, b| a == b, |k| expected(k % rows, k / rows));
    cfg.ok(case, variant);
}

fn struct_slice_step2(cfg: &Cfg) {
    let case = "copy_slice_step2";
    if !cfg.enabled(case) {
        return;
    }
    let (r, c) = (cfg.d(8192), cfg.d(4096));
    let (dr, dc) = (r / 2, c);
    let a: Vec<f64> = (0..r * c).map(gen_copy).collect();
    let (od, os) = ([r, c], [1isize, r as isize]);
    let (dd, ds) = ([dr, dc], [1isize, dr as isize]);
    let (starts, limits, steps) = ([0usize, 0], [r, c], [2usize, 1]);
    let expected = |i: usize, j: usize| a[2 * i + j * r];
    let mut out = vec![f64::NAN; dr * dc];
    {
        let (pa, pd, t) = (SendConst(a.as_ptr()), SendPtr(out.as_mut_ptr()), cfg.threads);
        cfg.measure(case, "raw", || {
            par_ranges(t, dc, 1, |c0, c1| unsafe {
                for j in c0..c1 {
                    let d = std::slice::from_raw_parts_mut(pd.get().add(j * dr), dr);
                    let s = std::slice::from_raw_parts(pa.get().add(j * r), 2 * dr);
                    for (d, s) in d.iter_mut().zip(s.chunks_exact(2)) {
                        *d = s[0];
                    }
                }
            });
            black_box(pd.get());
        });
    }
    check_2d(cfg, case, "raw", &out, dr, expected);
    out.fill(f64::NAN);
    {
        let plan = SlicePlan::compile(&od, &os, &dd, &ds, &starts, &limits, &steps).unwrap();
        let src = RawStridedRef::new(&a, &od, &os, 0).unwrap();
        let mut dst = RawStridedMut::new(&mut out, &dd, &ds, 0).unwrap();
        cfg.measure(case, "typed", || {
            { plan.execute(&mut dst, black_box(&src), cfg.exec()).unwrap() };
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "typed", &out, dr, expected);
    out.fill(f64::NAN);
    {
        let plan = ErasedSlicePlan::compile(KernelDType::F64, &od, &os, &dd, &ds, &starts, &limits, &steps).unwrap();
        let src = ErasedRawStridedRef::from_slice(&a, &od, &os, 0).unwrap();
        let mut dst = ErasedRawStridedMut::from_slice_mut(&mut out, &dd, &ds, 0).unwrap();
        cfg.measure(case, "erased", || {
            plan.execute(&mut dst, black_box(&src), cfg.exec()).unwrap();
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "erased", &out, dr, expected);
}

fn struct_reverse(cfg: &Cfg, axis: usize) {
    let case = if axis == 0 { "copy_reverse_axis0" } else { "copy_reverse_axis1" };
    if !cfg.enabled(case) {
        return;
    }
    let (r, c) = (cfg.d(4096), cfg.d(4096));
    let a: Vec<f64> = (0..r * c).map(gen_copy).collect();
    let (dims, st) = ([r, c], [1isize, r as isize]);
    let expected = |i: usize, j: usize| if axis == 0 { a[(r - 1 - i) + j * r] } else { a[i + (c - 1 - j) * r] };
    let mut out = vec![f64::NAN; r * c];
    {
        let (pa, pd, t) = (SendConst(a.as_ptr()), SendPtr(out.as_mut_ptr()), cfg.threads);
        cfg.measure(case, "raw", || {
            par_ranges(t, c, 1, |c0, c1| unsafe {
                for j in c0..c1 {
                    let d = std::slice::from_raw_parts_mut(pd.get().add(j * r), r);
                    if axis == 0 {
                        let s = std::slice::from_raw_parts(pa.get().add(j * r), r);
                        for (d, &s) in d.iter_mut().zip(s.iter().rev()) {
                            *d = s;
                        }
                    } else {
                        let s = std::slice::from_raw_parts(pa.get().add((c - 1 - j) * r), r);
                        d.copy_from_slice(s);
                    }
                }
            });
            black_box(pd.get());
        });
    }
    check_2d(cfg, case, "raw", &out, r, expected);
    out.fill(f64::NAN);
    {
        let plan = ReversePlan::compile(&dims, &st, &st, &[axis]).unwrap();
        let src = RawStridedRef::new(&a, &dims, &st, 0).unwrap();
        let mut dst = RawStridedMut::new(&mut out, &dims, &st, 0).unwrap();
        cfg.measure(case, "typed", || {
            { plan.execute(&mut dst, black_box(&src), cfg.exec()).unwrap() };
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "typed", &out, r, expected);
    out.fill(f64::NAN);
    {
        let plan = ErasedReversePlan::compile(KernelDType::F64, &dims, &st, &st, &[axis]).unwrap();
        let src = ErasedRawStridedRef::from_slice(&a, &dims, &st, 0).unwrap();
        let mut dst = ErasedRawStridedMut::from_slice_mut(&mut out, &dims, &st, 0).unwrap();
        cfg.measure(case, "erased", || {
            plan.execute(&mut dst, black_box(&src), cfg.exec()).unwrap();
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "erased", &out, r, expected);
}

fn struct_concat(cfg: &Cfg, axis: usize) {
    let case = if axis == 0 { "copy_concat_axis0" } else { "copy_concat_axis1" };
    if !cfg.enabled(case) {
        return;
    }
    let (r, c) = (cfg.d(4096), cfg.d(4096));
    let (hr, hc) = if axis == 0 { (r / 2, c) } else { (r, c / 2) };
    let a1: Vec<f64> = (0..hr * hc).map(gen_copy).collect();
    let a2: Vec<f64> = (0..hr * hc).map(|i| -gen_copy(i)).collect();
    let (hd, hs) = ([hr, hc], [1isize, hr as isize]);
    let (dd, ds) = ([r, c], [1isize, r as isize]);
    let expected = |i: usize, j: usize| {
        if axis == 0 {
            if i < hr { a1[i + j * hr] } else { a2[(i - hr) + j * hr] }
        } else if j < hc {
            a1[i + j * hr]
        } else {
            a2[i + (j - hc) * hr]
        }
    };
    let mut out = vec![f64::NAN; r * c];
    {
        let (p1, p2, pd, t) = (SendConst(a1.as_ptr()), SendConst(a2.as_ptr()), SendPtr(out.as_mut_ptr()), cfg.threads);
        cfg.measure(case, "raw", || {
            if axis == 0 {
                par_ranges(t, c, 1, |c0, c1| unsafe {
                    for j in c0..c1 {
                        std::ptr::copy_nonoverlapping(p1.get().add(j * hr), pd.get().add(j * r), hr);
                        std::ptr::copy_nonoverlapping(p2.get().add(j * hr), pd.get().add(j * r + hr), hr);
                    }
                });
            } else {
                par_copy(t, pd.get(), p1.get(), hr * hc);
                par_copy(t, unsafe { pd.get().add(hr * hc) }, p2.get(), hr * hc);
            }
            black_box(pd.get());
        });
    }
    check_2d(cfg, case, "raw", &out, r, expected);
    out.fill(f64::NAN);
    let in_dims: [&[usize]; 2] = [&hd, &hd];
    let in_strides: [&[isize]; 2] = [&hs, &hs];
    {
        let plan = ConcatenatePlan::compile(&in_dims, &in_strides, &dd, &ds, axis).unwrap();
        let inputs = [
            RawStridedRef::new(&a1, &hd, &hs, 0).unwrap(),
            RawStridedRef::new(&a2, &hd, &hs, 0).unwrap(),
        ];
        let mut dst = RawStridedMut::new(&mut out, &dd, &ds, 0).unwrap();
        cfg.measure(case, "typed", || {
            { plan.execute(&mut dst, black_box(&inputs), cfg.exec()).unwrap() };
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "typed", &out, r, expected);
    out.fill(f64::NAN);
    {
        let plan = ErasedConcatenatePlan::compile(KernelDType::F64, &in_dims, &in_strides, &dd, &ds, axis).unwrap();
        let inputs = [
            ErasedRawStridedRef::from_slice(&a1, &hd, &hs, 0).unwrap(),
            ErasedRawStridedRef::from_slice(&a2, &hd, &hs, 0).unwrap(),
        ];
        let mut dst = ErasedRawStridedMut::from_slice_mut(&mut out, &dd, &ds, 0).unwrap();
        cfg.measure(case, "erased", || {
            plan.execute(&mut dst, black_box(&inputs), cfg.exec()).unwrap();
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "erased", &out, r, expected);
}

fn struct_dynamic_slice(cfg: &Cfg, rank: usize) {
    let case = if rank == 1 { "copy_dynslice_rank1" } else { "copy_dynslice_rank2" };
    if !cfg.enabled(case) {
        return;
    }
    // (operand dims, window dims, starts)
    let (od, wd, starts): (Vec<usize>, Vec<usize>, Vec<i64>) = if rank == 1 {
        let w = cfg.n1(16_777_216);
        (vec![2 * w], vec![w], vec![(w / 3) as i64])
    } else {
        let (o, w) = (cfg.d(4608), cfg.d(4096));
        (vec![o, o], vec![w, w], vec![(cfg.d(100)) as i64, (cfg.d(200)) as i64])
    };
    let os = strided_kernel::col_major_strides(&od);
    let ws = strided_kernel::col_major_strides(&wd);
    let (sd, ss) = ([rank], [1isize]);
    let a: Vec<f64> = (0..od.iter().product()).map(gen_copy).collect();
    let wr = wd[0];
    let wc = if rank == 1 { 1 } else { wd[1] };
    let or = od[0];
    let (s0, s1) = (starts[0] as usize, if rank == 1 { 0 } else { starts[1] as usize });
    let expected = |i: usize, j: usize| a[(i + s0) + (j + s1) * or];
    let mut out = vec![f64::NAN; wr * wc];
    {
        let (pa, pd, t) = (SendConst(a.as_ptr()), SendPtr(out.as_mut_ptr()), cfg.threads);
        cfg.measure(case, "raw", || {
            if rank == 1 {
                par_copy(t, pd.get(), unsafe { pa.get().add(s0) }, wr);
            } else {
                par_ranges(t, wc, 1, |c0, c1| unsafe {
                    for j in c0..c1 {
                        std::ptr::copy_nonoverlapping(pa.get().add(s0 + (j + s1) * or), pd.get().add(j * wr), wr);
                    }
                });
            }
            black_box(pd.get());
        });
    }
    check_2d(cfg, case, "raw", &out, wr, expected);
    out.fill(f64::NAN);
    {
        let plan = DynamicSlicePlan::compile(&od, &os, &sd, &ss, &wd, &ws, &wd).unwrap();
        let src = RawStridedRef::new(&a, &od, &os, 0).unwrap();
        let st = RawStridedRef::new(&starts, &sd, &ss, 0).unwrap();
        let mut dst = RawStridedMut::new(&mut out, &wd, &ws, 0).unwrap();
        cfg.measure(case, "typed", || {
            { plan.execute(&mut dst, black_box(&src), black_box(&st), cfg.exec()).unwrap() };
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "typed", &out, wr, expected);
    out.fill(f64::NAN);
    {
        let plan =
            ErasedDynamicSlicePlan::compile(KernelDType::F64, KernelDType::I64, &od, &os, &sd, &ss, &wd, &ws, &wd)
                .unwrap();
        let src = ErasedRawStridedRef::from_slice(&a, &od, &os, 0).unwrap();
        let st = ErasedRawStridedRef::from_slice(&starts, &sd, &ss, 0).unwrap();
        let mut dst = ErasedRawStridedMut::from_slice_mut(&mut out, &wd, &ws, 0).unwrap();
        cfg.measure(case, "erased", || {
            plan.execute(&mut dst, black_box(&src), black_box(&st), cfg.exec()).unwrap();
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "erased", &out, wr, expected);
}

fn struct_pad(cfg: &Cfg) {
    let case = "copy_pad";
    if !cfg.enabled(case) {
        return;
    }
    let (dr, dc) = (cfg.d(4096), cfg.d(4096));
    let p = cfg.d(48);
    let (r, c) = (dr - 2 * p, dc - 2 * p);
    let a: Vec<f64> = (0..r * c).map(gen_copy).collect();
    let (od, os) = ([r, c], [1isize, r as isize]);
    let (dd, ds) = ([dr, dc], [1isize, dr as isize]);
    let (lo, hi, interior) = ([p as i64; 2], [p as i64; 2], [0i64; 2]);
    let expected = |i: usize, j: usize| {
        if i >= p && i < p + r && j >= p && j < p + c {
            a[(i - p) + (j - p) * r]
        } else {
            0.0
        }
    };
    let mut out = vec![f64::NAN; dr * dc];
    {
        let (pa, pd, t) = (SendConst(a.as_ptr()), SendPtr(out.as_mut_ptr()), cfg.threads);
        cfg.measure(case, "raw", || {
            par_ranges(t, dc, 1, |c0, c1| unsafe {
                for j in c0..c1 {
                    let d = std::slice::from_raw_parts_mut(pd.get().add(j * dr), dr);
                    if j < p || j >= p + c {
                        d.fill(0.0);
                    } else {
                        d[..p].fill(0.0);
                        d[p..p + r].copy_from_slice(std::slice::from_raw_parts(pa.get().add((j - p) * r), r));
                        d[p + r..].fill(0.0);
                    }
                }
            });
            black_box(pd.get());
        });
    }
    check_2d(cfg, case, "raw", &out, dr, expected);
    out.fill(f64::NAN);
    {
        let plan = PadPlan::compile(&od, &os, &dd, &ds, &lo, &hi, &interior).unwrap();
        let src = RawStridedRef::new(&a, &od, &os, 0).unwrap();
        let mut dst = RawStridedMut::new(&mut out, &dd, &ds, 0).unwrap();
        cfg.measure(case, "typed", || {
            { plan.execute(&mut dst, black_box(&src), 0.0, cfg.exec()).unwrap() };
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "typed", &out, dr, expected);
    out.fill(f64::NAN);
    {
        let plan = ErasedPadPlan::compile(KernelDType::F64, &od, &os, &dd, &ds, &lo, &hi, &interior).unwrap();
        let src = ErasedRawStridedRef::from_slice(&a, &od, &os, 0).unwrap();
        let mut dst = ErasedRawStridedMut::from_slice_mut(&mut out, &dd, &ds, 0).unwrap();
        let fill = 0.0f64.to_ne_bytes();
        cfg.measure(case, "erased", || {
            plan.execute(&mut dst, black_box(&src), &fill, cfg.exec()).unwrap();
            black_box(&mut dst);
        });
    }
    check_2d(cfg, case, "erased", &out, dr, expected);
}

// ---------------------------------------------------------------------------
// Plan-free replay of caller-fused layouts (strided-rs#365)
// ---------------------------------------------------------------------------

/// One copy layout: destination column major over `dims`, source strides and
/// offset given per destination axis (already fused and sorted by destination
/// stride, as the replay entries expect).
struct ReplayCase {
    name: &'static str,
    dims: Vec<usize>,
    src_strides: Vec<isize>,
    src_offset: isize,
    src_len: usize,
}

/// Highest rank among the `replay_*` cases; the raw cursor is a stack array.
const MAX_REPLAY_RANK: usize = 8;

fn col_major(dims: &[usize]) -> Vec<isize> {
    let mut acc = 1isize;
    dims.iter()
        .map(|&d| {
            let s = acc;
            acc *= d as isize;
            s
        })
        .collect()
}

/// Raw baseline: split the outermost destination axis across the pool; inside
/// a chunk an odometer advances both offsets incrementally, and the inner run
/// is a slice loop (contiguous source) or a strided read.
fn raw_replay(threads: usize, c: &ReplayCase, dst_strides: &[isize], dst: *mut f64, src: *const f64) {
    let rank = c.dims.len();
    assert!(rank <= MAX_REPLAY_RANK);
    let outer = c.dims[rank - 1];
    let inner = c.dims[0];
    let (pd, ps) = (SendPtr(dst), SendConst(src));
    par_ranges(threads, outer, 1, |o0, o1| unsafe {
        let mut idx = [0usize; MAX_REPLAY_RANK];
        idx[rank - 1] = o0;
        let mut d = o0 as isize * dst_strides[rank - 1];
        let mut s = c.src_offset + o0 as isize * c.src_strides[rank - 1];
        let runs = (o1 - o0) * c.dims[1..rank - 1].iter().product::<usize>();
        for _ in 0..runs {
            let dr = std::slice::from_raw_parts_mut(pd.get().offset(d), inner);
            match c.src_strides[0] {
                1 => dr.copy_from_slice(std::slice::from_raw_parts(ps.get().offset(s), inner)),
                -1 => {
                    let sr = std::slice::from_raw_parts(ps.get().offset(s - (inner as isize - 1)), inner);
                    for (x, &y) in dr.iter_mut().zip(sr.iter().rev()) {
                        *x = y;
                    }
                }
                st => {
                    for (k, x) in dr.iter_mut().enumerate() {
                        *x = *ps.get().offset(s + k as isize * st);
                    }
                }
            }
            let mut a = 1;
            while a < rank {
                idx[a] += 1;
                d += dst_strides[a];
                s += c.src_strides[a];
                if idx[a] < c.dims[a] || a == rank - 1 {
                    break;
                }
                d -= c.dims[a] as isize * dst_strides[a];
                s -= c.dims[a] as isize * c.src_strides[a];
                idx[a] = 0;
                a += 1;
            }
        }
    });
}

fn replay_cases(cfg: &Cfg) -> Vec<ReplayCase> {
    let (r, c) = (cfg.d(4096), cfg.d(4096));
    let lo = r / 32;
    let rows = r - 2 * lo;
    let perm = |rank: usize, side: usize| {
        let dims = vec![side; rank];
        let mut src = col_major(&dims);
        src.reverse();
        let len = dims.iter().product();
        (dims, src, len)
    };
    let (d4, s4, l4) = perm(4, cfg.d(64).max(2));
    let (d8, s8, l8) = perm(8, if cfg.shrink == 1 { 8 } else { 4 });
    vec![
        // Interior rows of every column of a stored r x c block.
        ReplayCase {
            name: "replay_crop_r2",
            dims: vec![rows, c],
            src_strides: vec![1, r as isize],
            src_offset: lo as isize,
            src_len: r * c,
        },
        ReplayCase {
            name: "replay_reverse_r2",
            dims: vec![r, c],
            src_strides: vec![-1, r as isize],
            src_offset: r as isize - 1,
            src_len: r * c,
        },
        ReplayCase { name: "replay_perm_r4", dims: d4, src_strides: s4, src_offset: 0, src_len: l4 },
        ReplayCase { name: "replay_perm_r8", dims: d8, src_strides: s8, src_offset: 0, src_len: l8 },
    ]
}

fn replay(cfg: &Cfg) {
    for c in replay_cases(cfg) {
        if !cfg.enabled(c.name) {
            continue;
        }
        let a: Vec<f64> = (0..c.src_len).map(gen_copy).collect();
        let n: usize = c.dims.iter().product();
        let dst_strides = col_major(&c.dims);
        let expected: Vec<f64> = {
            let mut e = vec![f64::NAN; n];
            for (k, slot) in e.iter_mut().enumerate() {
                let mut rest = k;
                let mut off = c.src_offset;
                for (&d, &s) in c.dims.iter().zip(&c.src_strides) {
                    off += (rest % d) as isize * s;
                    rest /= d;
                }
                *slot = a[off as usize];
            }
            e
        };
        let check = |variant: &str, out: &[f64]| {
            check_all(c.name, variant, out, |x, y| x == y, |k| expected[k]);
            cfg.ok(c.name, variant);
        };
        let mut out = vec![f64::NAN; n];
        {
            let (pd, pa) = (out.as_mut_ptr(), a.as_ptr());
            cfg.measure(c.name, "raw", || {
                raw_replay(cfg.threads, &c, &dst_strides, black_box(pd), black_box(pa));
            });
        }
        check("raw", &out);
        let src = RawStridedRef::new(&a, &c.dims, &c.src_strides, c.src_offset).unwrap();
        out.fill(f64::NAN);
        {
            let plan = CopyPlan::compile(&c.dims, &dst_strides, &c.src_strides).unwrap();
            let mut dst = RawStridedMut::new(&mut out, &c.dims, &dst_strides, 0).unwrap();
            cfg.measure(c.name, "typed", || {
                plan.execute(&mut dst, black_box(&src), cfg.exec()).unwrap();
                black_box(&mut dst);
            });
        }
        check("typed", &out);
        out.fill(f64::NAN);
        {
            let mut dst = RawStridedMut::new(&mut out, &c.dims, &dst_strides, 0).unwrap();
            cfg.measure(c.name, "replay", || {
                replay_copy_raw(&mut dst, black_box(&src), cfg.exec()).unwrap();
                black_box(&mut dst);
            });
        }
        check("replay", &out);
        let mut uninit = vec![MaybeUninit::<f64>::uninit(); n];
        {
            let mut dst = RawStridedMut::new(&mut uninit, &c.dims, &dst_strides, 0).unwrap();
            cfg.measure(c.name, "replay_uninit", || {
                replay_copy_raw_uninit(&mut dst, black_box(&src), cfg.exec()).unwrap();
                black_box(&mut dst);
            });
        }
        check("replay_uninit", assume_init(&uninit));
    }
}

fn structural(cfg: &Cfg) {
    struct_slice_step2(cfg);
    struct_reverse(cfg, 0);
    struct_reverse(cfg, 1);
    struct_concat(cfg, 0);
    struct_concat(cfg, 1);
    struct_dynamic_slice(cfg, 1);
    struct_dynamic_slice(cfg, 2);
    struct_pad(cfg);
}

// ---------------------------------------------------------------------------

fn main() {
    let args: Vec<String> = env::args().collect();
    let timing = args.iter().any(|a| a == "--time");
    let manifest = args.iter().any(|a| a == "--manifest");
    let threads: usize = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|p| args.get(p + 1))
        .and_then(|v| v.parse().ok())
        .expect("usage: kernel_scaling --threads N [--time|--manifest]");
    assert!(threads >= 1 && threads < 255);
    assert!(!(timing && manifest), "--time and --manifest are exclusive");
    let runs = env_usize("BENCH_RUNS", 11);
    let warmup = env_usize("BENCH_WARMUP", 2);
    let shrink = env_usize("KERNEL_SCALING_SHRINK", 1).max(1);
    assert!(runs > 0);
    let filter = env::var("BENCH_FILTER").ok().filter(|f| !f.is_empty());

    // Thread count is a property of this pool only; nothing reads
    // RAYON_NUM_THREADS or the global Rayon pool.
    if threads > 1 {
        POOL.set(Pool::builder().threads(threads).build().expect("pool"))
            .ok()
            .expect("pool set once");
    }
    let cfg = Cfg {
        threads,
        timing,
        manifest,
        runs,
        warmup,
        shrink,
        filter,
    };
    eprintln!(
        "# kernel_scaling strided-rs={} threads={threads} timing={timing} manifest={manifest} runs={runs} warmup={warmup} shrink={shrink}",
        option_env!("STRIDED_RS_REV").unwrap_or("unknown")
    );

    // Placement of the calling thread. The default calls strided from outside
    // the pool, as an engine does. `KERNEL_SCALING_IN_POOL=1` runs the whole
    // body on a pool worker instead, so entries find themselves in the pool and
    // never install (the old harness always ran this way).
    let body = || {
        verify_threads(&cfg);
        if timing {
            println!("case,variant,threads,median_ns,samples");
        } else if manifest {
            println!("case,variant,threads");
        }
        elementwise(&cfg);
        casts(&cfg);
        transposed_mul(&cfg);
        ternary(&cfg);
        reductions(&cfg);
        axis_plans(&cfg);
        structural(&cfg);
                replay(&cfg);
    };
    if threads > 1 && env::var("KERNEL_SCALING_IN_POOL").as_deref() == Ok("1") {
        Exec::new(POOL.get().unwrap(), threads).unwrap().external(|_| body());
    } else {
        body();
    }
    eprintln!("# done");
}
