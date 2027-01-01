//! Four-input probe for tensor4all/strided-rs#675 / #672 (head 70072e36).
//!
//! It reproduces the rows, payload, heap placement (`Placed`), timing
//! (`SAMPLES = 15`, `SAMPLE_TARGET = 10 ms`, median/q1/q3) and output hash of
//! `strided-multilinear/benches/four_inputs.rs` at 70072e36, with row selection
//! (`--cells`) and per-row CPU MHz + TSV output for the evo2 ABBA driver.
//! Everything is serial, as in the bench.

use std::alloc::{GlobalAlloc, Layout as Block, System};
use std::cell::RefCell;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::time::{Duration, Instant};

use strided_basic::{conj_dot, Exec, RawStridedMut, RawStridedRef};
use strided_multilinear::IndexMode::{Batched, Gather, Shared};
use strided_multilinear::{IndexMode, Layout, Operation, Path, SegPolyElem, SegPolyPlan, Spec};

/// The system allocator with fixed block placement, whatever was allocated before.
struct Placed;

fn placed(block: Block) -> Block {
    let align = if block.size() < 4096 { 64 } else { 4096 };
    block.align_to(align).expect("a small alignment")
}

// SAFETY: the default `realloc` and `alloc_zeroed` go through these two methods, and
// both reach `System` with the same adjusted layout for the same requested one, which is at least
// as strict as the one the caller asked for.
unsafe impl GlobalAlloc for Placed {
    unsafe fn alloc(&self, block: Block) -> *mut u8 {
        unsafe { System.alloc(placed(block)) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, block: Block) {
        unsafe { System.dealloc(pointer, placed(block)) }
    }
}

#[global_allocator]
static ALLOCATOR: Placed = Placed;

/// Wall time one sample aims for.
const SAMPLE_TARGET: Duration = Duration::from_millis(10);
/// Samples per row; the median and the quartiles are reported.
const SAMPLES: usize = 15;
const PATHS: usize = 32;
const SEGMENTS: usize = 16;
const BATCH: usize = 64;

fn payload<T: SegPolyElem>(len: usize, seed: u64) -> Vec<T> {
    (0..len as u64)
        .map(|index| {
            let key = (index + seed * 7919).wrapping_mul(2_654_435_761) % 65_537;
            T::from_coefficient(key as f64 / 65_536.0 - 0.5)
        })
        .collect()
}

fn hash<T: SegPolyElem + Into<f64>>(values: &[T]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &value| {
        (hash ^ value.into().to_bits()).wrapping_mul(0x0100_0000_01b3)
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }
    let k = (n - 1) as f64 * p;
    let lo = k.floor() as usize;
    let hi = k.ceil() as usize;
    sorted[lo] + (sorted[hi] - sorted[lo]) * (k - lo as f64)
}

struct Ctx {
    cells: Option<Vec<String>>,
    tag: String,
    sha: String,
    binary_sha: String,
    job_id: String,
    host: String,
    nproc_all: String,
    threads: usize,
    cpus_allowed: String,
    thread_env: String,
    round: usize,
    position: String,
    cpus: Vec<usize>,
    tsv_out: String,
}

impl Ctx {
    fn wanted(&self, name: &str) -> bool {
        match &self.cells {
            None => true,
            Some(list) => list.iter().any(|c| c == name),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit(
        &self,
        cell: &str,
        family: &str,
        dtype: &str,
        dims: &str,
        median_ns: f64,
        q1_ns: f64,
        q3_ns: f64,
        mhz_median: f64,
        mhz_p5: f64,
        mhz_p95: f64,
        mhz_min: f64,
        bits: u64,
    ) {
        let header = "tag\tstrided_rs_sha\tbinary_sha256\tjob_id\thost\tnproc_all\tthreads\tcpus_allowed\tthread_env\tround\tposition\tcell\tfamily\tdtype\tdims\tmedian_ns\tq1_ns\tq3_ns\tmhz_median\tmhz_p5\tmhz_p95\tmhz_min\tbits\n";
        let row = format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{:.3}\t{:.3}\t{:.3}\t{:.3}\t{:016x}\n",
            self.tag,
            self.sha,
            self.binary_sha,
            self.job_id,
            self.host,
            self.nproc_all,
            self.threads,
            self.cpus_allowed,
            self.thread_env,
            self.round,
            self.position,
            cell,
            family,
            dtype,
            dims,
            median_ns,
            q1_ns,
            q3_ns,
            mhz_median,
            mhz_p5,
            mhz_p95,
            mhz_min,
            bits,
        );
        let need_header = fs::metadata(&self.tsv_out)
            .map(|m| m.len() == 0)
            .unwrap_or(true);
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.tsv_out)
            .expect("open tsv");
        if need_header {
            file.write_all(header.as_bytes()).expect("write header");
        }
        file.write_all(row.as_bytes()).expect("write row");
    }
}

/// Time `call` and print its row; `bits` hashes the result afterwards.
fn report(
    ctx: &Ctx,
    name: &str,
    family: &str,
    dtype: &str,
    dims: &str,
    mut call: impl FnMut(),
    bits: impl FnOnce() -> u64,
) {
    call(); // warm up: fault in the pages the samples reuse
    let mut times: Vec<f64> = Vec::with_capacity(SAMPLES);
    let mut mhzs: Vec<f64> = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let start = Instant::now();
        let mut calls = 0u32;
        while calls == 0 || start.elapsed() < SAMPLE_TARGET {
            call();
            calls += 1;
        }
        times.push(start.elapsed().as_secs_f64() * 1e6 / f64::from(calls));
        let mut sum_khz = 0u64;
        let mut n = 0u64;
        for &cpu in &ctx.cpus {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
            if let Ok(text) = fs::read_to_string(&path) {
                if let Ok(v) = text.trim().parse::<u64>() {
                    sum_khz += v;
                    n += 1;
                }
            }
        }
        if n > 0 {
            mhzs.push((sum_khz as f64 / n as f64) / 1000.0);
        }
    }
    times.sort_by(f64::total_cmp);
    let at = |quarter: usize| times[(SAMPLES - 1) * quarter / 4];
    let median_us = at(2);
    let q1_us = at(1);
    let q3_us = at(3);
    let bits = bits();
    println!(
        "{name:<34} {:>10.2} {:>10.2} {:>10.2}  {bits:016x}",
        median_us, q1_us, q3_us
    );
    mhzs.sort_by(f64::total_cmp);
    let mhz_median = percentile(&mhzs, 0.5);
    let mhz_p5 = percentile(&mhzs, 0.05);
    let mhz_p95 = percentile(&mhzs, 0.95);
    let mhz_min = mhzs.first().copied().unwrap_or(f64::NAN);
    ctx.emit(
        name,
        family,
        dtype,
        dims,
        median_us * 1000.0,
        q1_us * 1000.0,
        q3_us * 1000.0,
        mhz_median,
        mhz_p5,
        mhz_p95,
        mhz_min,
        bits,
    );
}

/// One overwriting serial call.
fn run<T: SegPolyElem>(
    plan: &SegPolyPlan<T>,
    (out, dims, strides): (&mut [T], &[usize; 3], &[isize; 3]),
    inputs: &[RawStridedRef<'_, T>],
    indexes: &[&[IndexMode<'_>]],
    scratch: &mut [T],
) {
    let mut view = [RawStridedMut::new(out, dims, strides, 0).expect("output")];
    let exec = black_box(Exec::serial());
    plan.execute_into(&mut view, inputs, indexes, &[], scratch, exec)
        .expect("executes");
}

fn compile<T: SegPolyElem>(
    buffers: &[u32],
    paths: &[Path<'_>],
    indexes: &[&[IndexMode<'_>]],
    layouts: &[Layout<'_>],
) -> SegPolyPlan<T> {
    let (output, inputs) = layouts.split_last().expect("an output layout");
    SegPolyPlan::compile(
        &Spec {
            num_batch_axes: 1,
            operations: &[Operation {
                buffers,
                path_start: 0,
                num_paths: paths.len() as u32,
            }],
            paths,
            indexes,
        },
        inputs,
        std::slice::from_ref(output),
    )
    .expect("compiles")
}

/// One input buffer of an operation row.
#[derive(Clone, Copy)]
struct Input {
    segments: usize,
    lanes: usize,
    step: usize,
}

/// One batched operation row over `inputs`, one distinct buffer each.
fn operation_row<T: SegPolyElem + Into<f64>>(
    ctx: &Ctx,
    name: &str,
    family: &str,
    dtype: &str,
    inputs: &[Input],
    u: usize,
    paths: usize,
) {
    let arity = inputs.len();
    let (mut dims, mut strides) = (Vec::new(), Vec::new());
    for input in inputs {
        let segment = input.lanes * input.step;
        dims.push([BATCH, input.segments, input.lanes]);
        strides.push([
            (input.segments * segment) as isize,
            segment as isize,
            input.step as isize,
        ]);
    }
    let data: Vec<Vec<T>> = (0..arity)
        .map(|t| payload(BATCH * strides[t][0] as usize, t as u64))
        .collect();
    dims.push([BATCH, 4, u]);
    strides.push([4 * u as isize, u as isize, 1]);
    let ids: Vec<Vec<u32>> = (0..paths)
        .map(|path| {
            let input = |t: usize| ((path * (2 * t + 1) + t) % inputs[t].segments) as u32;
            (0..arity).map(input).chain([path as u32 % 4]).collect()
        })
        .collect();
    let paths: Vec<Path<'_>> = ids
        .iter()
        .enumerate()
        .map(|(path, segments)| Path {
            segments,
            coefficient: 0.1 + path as f64 / 7.0,
        })
        .collect();
    let buffers: Vec<u32> = (0..=arity as u32).collect();
    let indexes: Vec<&[IndexMode<'_>]> = vec![&[Batched]; arity + 1];
    let layouts: Vec<Layout<'_>> = dims
        .iter()
        .zip(&strides)
        .map(|(dims, strides)| Layout { dims, strides })
        .collect();
    let plan = compile::<T>(&buffers, &paths, &indexes, &layouts);
    let views: Vec<RawStridedRef<'_, T>> = data
        .iter()
        .enumerate()
        .map(|(t, data)| RawStridedRef::new(data, &dims[t], &strides[t], 0).expect("input"))
        .collect();
    let mut scratch = vec![T::zero(); plan.scratch_len(1, BATCH)];
    let out = RefCell::new(vec![T::zero(); BATCH * 4 * u]);
    let dims_label = format!(
        "batch={BATCH},segments={},lanes={},step={},paths={}",
        inputs[0].segments, inputs[0].lanes, inputs[0].step, paths.len()
    );
    report(
        ctx,
        name,
        family,
        dtype,
        &dims_label,
        || {
            let out = &mut out.borrow_mut()[..];
            let output = (out, &dims[arity], &strides[arity]);
            run(&plan, output, &views, &indexes, &mut scratch);
        },
        || hash(&out.borrow()),
    );
}

/// The layouts of tensor4all/strided-rs#672: paths, segments, lanes, lane stride.
const GATE: [(usize, usize, usize, usize); 22] = [
    (1, 1, 128, 2),
    (1, 2, 128, 2),
    (1, 2, 128, 16),
    (4, 16, 8, 2),
    (1, 4, 128, 2),
    (1, 16, 128, 2),
    (1, 64, 128, 2),
    (1, 256, 128, 2),
    (1, 64, 8, 2),
    (1, 256, 8, 2),
    (4, 16, 128, 2),
    (4, 4, 128, 2),
    (32, 32, 128, 2),
    (32, 64, 128, 2),
    (64, 64, 128, 2),
    (32, 64, 8, 2),
    (32, 32, 8, 2),
    (32, 32, 32, 2),
    (64, 64, 4, 2),
    (32, 64, 4, 2),
    (1, 64, 128, 16),
    (32, 64, 128, 16),
];

fn gate_name(arity: usize, paths: usize, segments: usize, lanes: usize, step: usize, dtype: &str) -> String {
    let wide = if step == 2 { "" } else { "-wide" };
    format!("arity-{arity}/gate-{paths}x{segments}x{lanes}{wide}/{dtype}")
}

fn gate_rows<T: SegPolyElem + Into<f64>>(ctx: &Ctx, dtype: &str) {
    for (paths, segments, lanes, step) in GATE {
        let input = Input {
            segments,
            lanes,
            step,
        };
        for arity in 1..=3 {
            let name = gate_name(arity, paths, segments, lanes, step, dtype);
            if ctx.wanted(&name) {
                operation_row::<T>(ctx, &name, "gate", dtype, &vec![input; arity], lanes, paths);
            }
        }
    }
}

fn arity_rows<T: SegPolyElem + Into<f64>>(ctx: &Ctx, dtype: &str) {
    let input = |segments, lanes, step| Input {
        segments,
        lanes,
        step,
    };
    for arity in 1..=5 {
        for (layout, u, step) in [
            ("dense-128", 128, 1),
            ("dense-8", 8, 1),
            ("unit-lane", 1, 1),
            ("packed-128", 128, 2),
        ] {
            let name = format!("arity-{arity}/{layout}/{dtype}");
            if ctx.wanted(&name) {
                let inputs = vec![input(SEGMENTS, u, step); arity];
                operation_row::<T>(ctx, &name, "arity", dtype, &inputs, u, PATHS);
            }
        }
        let name = format!("arity-{arity}/splat-128/{dtype}");
        if ctx.wanted(&name) {
            let mut inputs = vec![input(SEGMENTS, 1, 1); arity];
            inputs[0] = input(SEGMENTS, 128, 1);
            operation_row::<T>(ctx, &name, "arity", dtype, &inputs, 128, PATHS);
        }
    }
    for arity in 3..=5 {
        let name = format!("arity-{arity}/packed-sparse/{dtype}");
        if ctx.wanted(&name) {
            operation_row::<T>(ctx, &name, "arity", dtype, &vec![input(64, 128, 2); arity], 128, 1);
        }
    }
}

const NODES: usize = 128;
const DEGREE: usize = 46;
const EDGES: usize = NODES * DEGREE;
const CHANNELS: usize = 128;

/// `out[n,o,c] += coeff[p,c] * x[n,a,c] * x[n,b,c] * x[n,d,c]` over 367 terms.
fn cubic(ctx: &Ctx) {
    if !ctx.wanted("cubic/f32") {
        return;
    }
    let terms = 367usize;
    let ids: Vec<[u32; 5]> = (0..16u32)
        .flat_map(|a| (a..16).flat_map(move |b| (b..16).map(move |d| (a, b, d))))
        .take(terms)
        .enumerate()
        .map(|(p, (a, b, d))| [p as u32, a, b, d, p as u32 % 4])
        .collect();
    let paths: Vec<Path<'_>> = ids
        .iter()
        .map(|segments| Path {
            segments,
            coefficient: 1.0,
        })
        .collect();
    let dims = [
        [1, terms, CHANNELS],
        [NODES, 16, CHANNELS],
        [NODES, 4, CHANNELS],
    ];
    let strides = dims.map(|d| [(d[1] * d[2]) as isize, d[2] as isize, 1]);
    let layouts: [Layout<'_>; 3] = std::array::from_fn(|i| Layout {
        dims: &dims[i],
        strides: &strides[i],
    });
    let indexes: [&[IndexMode<'_>]; 3] = [&[Shared], &[Batched], &[Batched]];
    let plan = compile::<f32>(&[0, 1, 1, 1, 2], &paths, &indexes, &layouts);
    let coefficients = payload::<f32>(terms * CHANNELS, 1);
    let x = payload::<f32>(NODES * 16 * CHANNELS, 2);
    let views = [
        RawStridedRef::new(&coefficients, &dims[0], &strides[0], 0).expect("coefficients"),
        RawStridedRef::new(&x, &dims[1], &strides[1], 0).expect("x"),
    ];
    let mut scratch = vec![0.0f32; plan.scratch_len(1, NODES)];
    let out = RefCell::new(vec![0.0f32; NODES * 4 * CHANNELS]);
    report(
        ctx,
        "cubic/f32",
        "cubic",
        "f32",
        "terms=367,nodes=128,channels=128",
        || {
            let output = (&mut out.borrow_mut()[..], &dims[2], &strides[2]);
            run(&plan, output, &views, &indexes, &mut scratch);
        },
        || hash(&out.borrow()),
    );
}

/// `dr[e] += a * x[src[e],i,c] * y[e,j] * m[dst[e],o,c] * w'[e,k,c]`, summed over
/// 86 paths and the channels: directly, and through the materialised `bar_w`.
fn distance(ctx: &Ctx) {
    let want_direct = ctx.wanted("distance/direct/f32");
    let want_composed = ctx.wanted("distance/composed/f32");
    if !want_direct && !want_composed {
        return;
    }
    let ids: Vec<[u32; 5]> = (0..86u32)
        .map(|t| [t % 4, (3 * t + 1) % 16, (7 * t) % 40, (t / 4) % 10, 0])
        .collect();
    let table = |operands: usize| -> Vec<Path<'_>> {
        ids.iter()
            .enumerate()
            .map(|(path, ids)| Path {
                segments: &ids[..operands],
                coefficient: (path % 7) as f64 / 16.0 - 0.1,
            })
            .collect()
    };
    let to: Vec<i32> = (0..EDGES).map(|e| (e / DEGREE) as i32).collect();
    let from: Vec<i32> = (0..EDGES)
        .map(|e| ((e / DEGREE + 1 + e % DEGREE) % NODES) as i32)
        .collect();
    let indexes: [&[IndexMode<'_>]; 5] = [
        &[Gather(&from)],
        &[Batched],
        &[Gather(&to)],
        &[Batched],
        &[Batched],
    ];
    let dims = [
        [NODES, 4, CHANNELS],
        [EDGES, 16, 1],
        [NODES, 40, CHANNELS],
        [EDGES, 10, CHANNELS],
        [EDGES, 1, 1],
    ];
    let strides = dims.map(|d| [(d[1] * d[2]) as isize, d[2] as isize, 1]);
    let layouts: [Layout<'_>; 5] = std::array::from_fn(|i| Layout {
        dims: &dims[i],
        strides: &strides[i],
    });
    let gradient = compile::<f32>(&[0, 1, 2, 3], &table(4), &indexes[..4], &layouts[..4]);
    let direct = compile::<f32>(&[0, 1, 2, 3, 4], &table(5), &indexes, &layouts);
    let data: [Vec<f32>; 4] =
        std::array::from_fn(|i| payload(dims[i].iter().product(), 3 + i as u64));
    let views: [RawStridedRef<'_, f32>; 4] = std::array::from_fn(|i| {
        RawStridedRef::new(&data[i], &dims[i], &strides[i], 0).expect("input")
    });
    let out = RefCell::new(vec![0.0f32; EDGES]);

    let mut scratch = vec![0.0f32; direct.scratch_len(1, EDGES)];
    if want_direct {
        report(
            ctx,
            "distance/direct/f32",
            "distance_direct",
            "f32",
            "edges=5888,channels=128",
            || {
                let output = (&mut out.borrow_mut()[..], &dims[4], &strides[4]);
                run(&direct, output, &views, &indexes, &mut scratch);
            },
            || hash(&out.borrow()),
        );
    }
    let direct_bytes = std::mem::size_of_val(&scratch[..]);
    let direct_values = out.borrow().clone();

    let row = 10 * CHANNELS;
    let mut bar_w = vec![0.0f32; EDGES * row];
    let mut scratch = vec![0.0f32; gradient.scratch_len(1, EDGES)];
    let composed_bytes = std::mem::size_of_val(&bar_w[..]) + std::mem::size_of_val(&scratch[..]);
    if want_composed {
        report(
            ctx,
            "distance/composed/f32",
            "distance_composed",
            "f32",
            "edges=5888,channels=128",
            || {
                let output = (&mut bar_w[..], &dims[3], &strides[3]);
                run(&gradient, output, &views[..3], &indexes[..4], &mut scratch);
                let mut out = out.borrow_mut();
                let rows = bar_w.chunks_exact(row).zip(data[3].chunks_exact(row));
                for (slot, (bar, slope)) in out.iter_mut().zip(rows) {
                    *slot = conj_dot(bar, slope).expect("equal lengths");
                }
            },
            || hash(&out.borrow()),
        );
    }
    if want_direct && want_composed {
        // The two group the sum differently, so they agree to rounding only.
        let worst = direct_values
            .iter()
            .zip(out.borrow().iter())
            .fold(0.0f32, |worst, (a, b)| worst.max((a - b).abs()));
        assert!(worst < 1e-4, "direct and composed differ by {worst:e}");
        println!(
            "distance temporaries: {direct_bytes} B direct, {composed_bytes} B composed; \
             max |direct - composed| {worst:.2e}"
        );
    }
}

fn all_cell_names() -> Vec<String> {
    let mut out = Vec::new();
    for dtype in ["f32", "f64"] {
        for arity in 1..=5 {
            for (layout, _u, _step) in [
                ("dense-128", 128usize, 1usize),
                ("dense-8", 8, 1),
                ("unit-lane", 1, 1),
                ("packed-128", 128, 2),
            ] {
                out.push(format!("arity-{arity}/{layout}/{dtype}"));
            }
            out.push(format!("arity-{arity}/splat-128/{dtype}"));
        }
        for arity in 3..=5 {
            out.push(format!("arity-{arity}/packed-sparse/{dtype}"));
        }
    }
    for dtype in ["f32", "f64"] {
        for (paths, segments, lanes, step) in GATE {
            for arity in 1..=3 {
                out.push(gate_name(arity, paths, segments, lanes, step, dtype));
            }
        }
    }
    out.push("cubic/f32".to_string());
    out.push("distance/direct/f32".to_string());
    out.push("distance/composed/f32".to_string());
    out
}

fn parse_cpus(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            let a: usize = a.parse().expect("cpu range start");
            let b: usize = b.parse().expect("cpu range end");
            out.extend(a..=b);
        } else if !part.is_empty() {
            out.push(part.parse().expect("cpu"));
        }
    }
    out
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if argv.iter().any(|a| a == "--list-cells") {
        for name in all_cell_names() {
            println!("{name}");
        }
        return;
    }
    let mut cells: Option<Vec<String>> = None;
    let mut tag = String::new();
    let mut sha = String::new();
    let mut binary_sha = String::new();
    let mut job_id = String::new();
    let mut host = String::new();
    let mut nproc_all = String::new();
    let mut threads = 1usize;
    let mut cpus_allowed = String::new();
    let mut thread_env = String::new();
    let mut round = 0usize;
    let mut position = String::new();
    let mut cpus_str = String::new();
    let mut tsv_out = String::new();
    let mut i = 1;
    while i < argv.len() {
        let key = argv[i].clone();
        let val = || -> String {
            argv.get(i + 1)
                .unwrap_or_else(|| panic!("missing value for {key}"))
                .clone()
        };
        match key.as_str() {
            "--cells" => {
                let raw = val();
                cells = Some(
                    raw.split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                );
                i += 2;
            }
            "--tag" => {
                tag = val();
                i += 2;
            }
            "--strided-rs-sha" => {
                sha = val();
                i += 2;
            }
            "--binary-sha256" => {
                binary_sha = val();
                i += 2;
            }
            "--job-id" => {
                job_id = val();
                i += 2;
            }
            "--host" => {
                host = val();
                i += 2;
            }
            "--nproc-all" => {
                nproc_all = val();
                i += 2;
            }
            "--threads" => {
                threads = val().parse().expect("threads");
                i += 2;
            }
            "--cpus-allowed" => {
                cpus_allowed = val();
                i += 2;
            }
            "--thread-env" => {
                thread_env = val();
                i += 2;
            }
            "--round" => {
                round = val().parse().expect("round");
                i += 2;
            }
            "--position" => {
                position = val();
                i += 2;
            }
            "--cpus" => {
                cpus_str = val();
                i += 2;
            }
            "--tsv-out" => {
                tsv_out = val();
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    assert_eq!(sha.len(), 40, "--strided-rs-sha must be a full 40-hex sha");
    assert!(!tag.is_empty(), "--tag is required");
    assert!(!binary_sha.is_empty(), "--binary-sha256 is required");
    assert!(!job_id.is_empty(), "--job-id is required");
    assert!(!host.is_empty(), "--host is required");
    assert!(!nproc_all.is_empty(), "--nproc-all is required");
    assert!(!cpus_str.is_empty(), "--cpus is required");
    assert!(!tsv_out.is_empty(), "--tsv-out is required");
    let cpus = parse_cpus(&cpus_str);
    if let Some(list) = &cells {
        let all = all_cell_names();
        for name in list {
            if !all.iter().any(|c| c == name) {
                panic!("unknown cell {name}");
            }
        }
    }
    let ctx = Ctx {
        cells,
        tag,
        sha,
        binary_sha,
        job_id,
        host,
        nproc_all,
        threads,
        cpus_allowed,
        thread_env,
        round,
        position,
        cpus,
        tsv_out,
    };
    println!(
        "{:<34} {:>10} {:>10} {:>10}  bits",
        "row", "median us", "q1", "q3"
    );
    arity_rows::<f32>(&ctx, "f32");
    arity_rows::<f64>(&ctx, "f64");
    gate_rows::<f32>(&ctx, "f32");
    gate_rows::<f64>(&ctx, "f64");
    cubic(&ctx);
    distance(&ctx);
}
