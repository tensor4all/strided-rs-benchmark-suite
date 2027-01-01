//! Four-input probe for tensor4all/strided-rs#671 / #666.
//!
//! It reproduces the shapes, payload, summation setup and output hash of
//! `strided-multilinear/benches/four_inputs.rs` at eec452ed, but exposes one
//! cell per invocation so the ABBA driver can alternate before/after binaries.
//! Everything is serial, as in the bench.

use std::cell::RefCell;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use strided_basic::{Exec, RawStridedMut, RawStridedRef};
use strided_multilinear::IndexMode::{Batched, Gather, Shared};
use strided_multilinear::{IndexMode, Layout, Operation, Path, SegPolyElem, SegPolyPlan, Spec};

const PATHS: usize = 32;
const SEGMENTS: usize = 16;
const BATCH: usize = 64;
const NODES: usize = 128;
const DEGREE: usize = 46;
const EDGES: usize = NODES * DEGREE;
const CHANNELS: usize = 128;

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

/// One overwriting serial call, exactly as the bench's `run`.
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dtype {
    F32,
    F64,
}

impl Dtype {
    fn as_str(self) -> &'static str {
        match self {
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LayoutKind {
    Dense128,
    Dense8,
    UnitLane,
    Splat128,
    Packed128,
    PackedSparse,
}

impl LayoutKind {
    fn as_str(self) -> &'static str {
        match self {
            LayoutKind::Dense128 => "dense-128",
            LayoutKind::Dense8 => "dense-8",
            LayoutKind::UnitLane => "unit-lane",
            LayoutKind::Splat128 => "splat-128",
            LayoutKind::Packed128 => "packed-128",
            LayoutKind::PackedSparse => "packed-sparse",
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Shape {
    Cubic,
    DistanceDirect,
    Arity { layout: LayoutKind },
}

#[derive(Clone, Debug)]
struct Cell {
    name: String,
    family: String,
    dtype: Dtype,
    shape: Shape,
    dims: String,
    elements: usize,
}

fn cells() -> Vec<Cell> {
    let mut out = Vec::new();
    out.push(Cell {
        name: "cubic/f32".to_string(),
        family: "cubic".to_string(),
        dtype: Dtype::F32,
        shape: Shape::Cubic,
        dims: "367x128x128".to_string(),
        elements: NODES * 4 * CHANNELS,
    });
    out.push(Cell {
        name: "distance/direct/f32".to_string(),
        family: "distance_direct".to_string(),
        dtype: Dtype::F32,
        shape: Shape::DistanceDirect,
        dims: "5888x10x128".to_string(),
        elements: EDGES,
    });
    for dtype in [Dtype::F32, Dtype::F64] {
        for layout in [
            LayoutKind::Dense128,
            LayoutKind::Dense8,
            LayoutKind::UnitLane,
            LayoutKind::Splat128,
            LayoutKind::Packed128,
            LayoutKind::PackedSparse,
        ] {
            let (u, paths) = match layout {
                LayoutKind::Dense128 => (128, PATHS),
                LayoutKind::Dense8 => (8, PATHS),
                LayoutKind::UnitLane => (1, PATHS),
                LayoutKind::Splat128 => (128, PATHS),
                LayoutKind::Packed128 => (128, PATHS),
                LayoutKind::PackedSparse => (128, 1),
            };
            let name = format!("arity-4/{}/{dtype}", layout.as_str(), dtype = dtype.as_str());
            out.push(Cell {
                name,
                family: "arity4".to_string(),
                dtype,
                shape: Shape::Arity { layout },
                dims: format!("batch={BATCH},segments={SEGMENTS},u={u},paths={paths}"),
                elements: BATCH * 4 * u,
            });
        }
    }
    out
}

struct Args {
    cell: String,
    threads: usize,
    sha: String,
    tag: String,
    part: String,
    pair: String,
    host: String,
    nproc_all: String,
    job_id: String,
    cpus: Vec<usize>,
    reps: usize,
    min_block_ms: f64,
    round: usize,
    position: String,
    tsv_out: String,
    jsonl_out: String,
    link: String,
}

fn parse_cpus(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.split(',') {
        let part = part.trim();
        if let Some((a, b)) = part.split_once('-') {
            let a: usize = a.parse().expect("cpu range start");
            let b: usize = b.parse().expect("cpu range end");
            out.extend(a..=b);
        } else {
            out.push(part.parse().expect("cpu"));
        }
    }
    out
}

fn parse_args() -> Option<Args> {
    let argv: Vec<String> = std::env::args().collect();
    if argv.iter().any(|a| a == "--list-cells") {
        for c in cells() {
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}",
                c.name, c.family, c.dtype.as_str(), c.dims, "0", c.elements
            );
        }
        return None;
    }
    let mut cell = None;
    let mut threads = 1usize;
    let mut sha = String::new();
    let mut tag = String::new();
    let mut part = String::new();
    let mut pair = String::new();
    let mut host = String::new();
    let mut nproc_all = String::new();
    let mut job_id = String::new();
    let mut cpu_list = String::new();
    let mut reps = 11usize;
    let mut min_block_ms = 50.0f64;
    let mut round = 0usize;
    let mut position = String::new();
    let mut tsv_out = String::new();
    let mut jsonl_out = String::new();
    let mut link = "main".to_string();
    let mut i = 1;
    while i < argv.len() {
        let key = &argv[i];
        let val = || -> String {
            argv.get(i + 1)
                .unwrap_or_else(|| panic!("missing value for {key}"))
                .clone()
        };
        match key.as_str() {
            "--cell" => {
                cell = Some(val());
                i += 2;
            }
            "--threads" => {
                threads = val().parse().expect("threads");
                i += 2;
            }
            "--sha" => {
                sha = val();
                i += 2;
            }
            "--tag" => {
                tag = val();
                i += 2;
            }
            "--part" => {
                part = val();
                i += 2;
            }
            "--pair" => {
                pair = val();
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
            "--job-id" => {
                job_id = val();
                i += 2;
            }
            "--cpu-list" => {
                cpu_list = val();
                i += 2;
            }
            "--reps" => {
                reps = val().parse().expect("reps");
                i += 2;
            }
            "--min-block-ms" => {
                min_block_ms = val().parse().expect("min-block-ms");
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
            "--tsv-out" => {
                tsv_out = val();
                i += 2;
            }
            "--jsonl-out" => {
                jsonl_out = val();
                i += 2;
            }
            "--link" => {
                link = val();
                i += 2;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    let cell = cell.expect("--cell is required");
    assert!(sha.len() == 40, "--sha must be a full 40-hex sha");
    assert!(!tag.is_empty(), "--tag is required");
    assert!(!part.is_empty(), "--part is required");
    assert!(!pair.is_empty(), "--pair is required");
    assert!(!host.is_empty(), "--host is required");
    assert!(!nproc_all.is_empty(), "--nproc-all is required");
    assert!(!job_id.is_empty(), "--job-id is required");
    assert!(!cpu_list.is_empty(), "--cpu-list is required");
    assert!(!tsv_out.is_empty(), "--tsv-out is required");
    assert!(!jsonl_out.is_empty(), "--jsonl-out is required");
    Some(Args {
        cell,
        threads,
        sha,
        tag,
        part,
        pair,
        host,
        nproc_all,
        job_id,
        cpus: parse_cpus(&cpu_list),
        reps,
        min_block_ms,
        round,
        position,
        tsv_out,
        jsonl_out,
        link,
    })
}

struct Timing {
    median_ns: f64,
    min_ns: f64,
    max_ns: f64,
    calls: usize,
    inner_reps: usize,
    mhz_median: f64,
    mhz_min: f64,
    mhz_max: f64,
}

fn time_loop(args: &Args, call: &mut impl FnMut()) -> Timing {
    let t = Instant::now();
    call();
    let one_ns = t.elapsed().as_nanos().max(1) as f64;
    let target_ns = args.min_block_ms * 1e6;
    let inner_reps = ((target_ns / one_ns).ceil() as usize).max(1);
    let mut samples_ns = Vec::with_capacity(args.reps);
    let mut samples_mhz = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let t = Instant::now();
        for _ in 0..inner_reps {
            call();
        }
        let elapsed = t.elapsed().as_nanos() as f64;
        samples_ns.push(elapsed / inner_reps as f64);
        let mut sum_khz = 0u64;
        for &cpu in &args.cpus {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq");
            if let Ok(text) = fs::read_to_string(&path) {
                if let Ok(v) = text.trim().parse::<u64>() {
                    sum_khz += v;
                }
            }
        }
        if !args.cpus.is_empty() {
            samples_mhz.push((sum_khz as f64 / args.cpus.len() as f64) / 1000.0);
        }
    }
    samples_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples_mhz.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let (mhz_median, mhz_min, mhz_max) = if samples_mhz.is_empty() {
        (f64::NAN, f64::NAN, f64::NAN)
    } else {
        (
            samples_mhz[samples_mhz.len() / 2],
            samples_mhz[0],
            samples_mhz[samples_mhz.len() - 1],
        )
    };
    Timing {
        median_ns: samples_ns[samples_ns.len() / 2],
        min_ns: samples_ns[0],
        max_ns: samples_ns[samples_ns.len() - 1],
        calls: inner_reps * args.reps,
        inner_reps,
        mhz_median,
        mhz_min,
        mhz_max,
    }
}

/// One input buffer of an operation row (the bench's `Input`).
#[derive(Clone, Copy)]
struct Input {
    segments: usize,
    lanes: usize,
    step: usize,
}

fn measure_arity<T: SegPolyElem + Into<f64>>(
    layout: LayoutKind,
    args: &Args,
) -> (Timing, String) {
    let arity = 4usize;
    let input = |segments, lanes, step| Input {
        segments,
        lanes,
        step,
    };
    let (inputs, u, paths_count): (Vec<Input>, usize, usize) = match layout {
        LayoutKind::Dense128 => (vec![input(SEGMENTS, 128, 1); arity], 128, PATHS),
        LayoutKind::Dense8 => (vec![input(SEGMENTS, 8, 1); arity], 8, PATHS),
        LayoutKind::UnitLane => (vec![input(SEGMENTS, 1, 1); arity], 1, PATHS),
        LayoutKind::Splat128 => {
            let mut inputs = vec![input(SEGMENTS, 1, 1); arity];
            inputs[0] = input(SEGMENTS, 128, 1);
            (inputs, 128, PATHS)
        }
        LayoutKind::Packed128 => (vec![input(SEGMENTS, 128, 2); arity], 128, PATHS),
        LayoutKind::PackedSparse => (vec![input(64, 128, 2); arity], 128, 1),
    };
    let (mut dims, mut strides) = (Vec::new(), Vec::new());
    for input in &inputs {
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
    let ids: Vec<Vec<u32>> = (0..paths_count)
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
    let mut call = || {
        let out = &mut out.borrow_mut()[..];
        let output = (out, &dims[arity], &strides[arity]);
        run(&plan, output, &views, &indexes, &mut scratch);
    };
    for _ in 0..3 {
        call();
    }
    let timing = time_loop(args, &mut call);
    let bits = hash(&out.borrow());
    (timing, format!("{bits:016x}"))
}

/// `out[n,o,c] += coeff[p,c] * x[n,a,c] * x[n,b,c] * x[n,d,c]` over 367 terms.
fn measure_cubic(args: &Args) -> (Timing, String) {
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
    let mut call = || {
        let output = (&mut out.borrow_mut()[..], &dims[2], &strides[2]);
        run(&plan, output, &views, &indexes, &mut scratch);
    };
    for _ in 0..3 {
        call();
    }
    let timing = time_loop(args, &mut call);
    let bits = hash(&out.borrow());
    (timing, format!("{bits:016x}"))
}

/// `dr[e] += a * x[src[e],i,c] * y[e,j] * m[dst[e],o,c] * w'[e,k,c]`, direct.
fn measure_distance_direct(args: &Args) -> (Timing, String) {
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
    let direct = compile::<f32>(&[0, 1, 2, 3, 4], &table(5), &indexes, &layouts);
    let data: [Vec<f32>; 4] =
        std::array::from_fn(|i| payload(dims[i].iter().product(), 3 + i as u64));
    let views: [RawStridedRef<'_, f32>; 4] = std::array::from_fn(|i| {
        RawStridedRef::new(&data[i], &dims[i], &strides[i], 0).expect("input")
    });
    let out = RefCell::new(vec![0.0f32; EDGES]);
    let mut scratch = vec![0.0f32; direct.scratch_len(1, EDGES)];
    let mut call = || {
        let output = (&mut out.borrow_mut()[..], &dims[4], &strides[4]);
        run(&direct, output, &views, &indexes, &mut scratch);
    };
    for _ in 0..3 {
        call();
    }
    let timing = time_loop(args, &mut call);
    let bits = hash(&out.borrow());
    (timing, format!("{bits:016x}"))
}

fn measure_cell(cell: &Cell, args: &Args) -> (Timing, String) {
    match (cell.shape, cell.dtype) {
        (Shape::Cubic, Dtype::F32) => measure_cubic(args),
        (Shape::DistanceDirect, Dtype::F32) => measure_distance_direct(args),
        (Shape::Arity { layout }, Dtype::F32) => measure_arity::<f32>(layout, args),
        (Shape::Arity { layout }, Dtype::F64) => measure_arity::<f64>(layout, args),
        _ => panic!("unsupported cell {:?}", cell.name),
    }
}

fn main() {
    let Some(args) = parse_args() else {
        return;
    };
    assert_eq!(args.threads, 1, "the four_inputs bench is serial");
    let cell = cells()
        .into_iter()
        .find(|c| c.name == args.cell)
        .unwrap_or_else(|| panic!("unknown cell {}", args.cell));
    let (timing, output_hash) = measure_cell(&cell, &args);

    let tsv_header = "part\tpair\tstrided_rs_sha\ttag\tlink\thost\tnproc_all\tjob_id\tthreads\tcell\tfamily\tdtype\tdims\taxes\telements\tround\tposition\tmedian_ns\tmin_ns\tmax_ns\tcalls\tinner_reps\tmhz_median\tmhz_min\tmhz_max\tmax_rel_err\toutput_hash\n";
    let tsv_row = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3e}\t{}\n",
        args.part,
        args.pair,
        args.sha,
        args.tag,
        args.link,
        args.host,
        args.nproc_all,
        args.job_id,
        args.threads,
        args.cell,
        cell.family,
        cell.dtype.as_str(),
        cell.dims,
        "0",
        cell.elements,
        args.round,
        args.position,
        timing.median_ns,
        timing.min_ns,
        timing.max_ns,
        timing.calls,
        timing.inner_reps,
        timing.mhz_median,
        timing.mhz_min,
        timing.mhz_max,
        0.0,
        output_hash,
    );
    let need_header = fs::metadata(&args.tsv_out)
        .map(|m| m.len() == 0)
        .unwrap_or(true);
    let mut tsv = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.tsv_out)
        .expect("open tsv");
    if need_header {
        tsv.write_all(tsv_header.as_bytes()).expect("write header");
    }
    tsv.write_all(tsv_row.as_bytes()).expect("write tsv row");

    let json_line = format!(
        "{{\"part\":\"{}\",\"pair\":\"{}\",\"strided_rs_sha\":\"{}\",\"tag\":\"{}\",\"link\":\"{}\",\"host\":\"{}\",\"nproc_all\":\"{}\",\"job_id\":\"{}\",\"threads\":{},\"cell\":\"{}\",\"family\":\"{}\",\"dtype\":\"{}\",\"dims\":\"{}\",\"axes\":\"{}\",\"elements\":{},\"round\":{},\"position\":\"{}\",\"median_ns\":{:.6},\"min_ns\":{:.6},\"max_ns\":{:.6},\"calls\":{},\"inner_reps\":{},\"mhz_median\":{:.3},\"mhz_min\":{:.3},\"mhz_max\":{:.3},\"max_rel_err\":{:.6e},\"output_hash\":\"{}\"}}\n",
        args.part,
        args.pair,
        args.sha,
        args.tag,
        args.link,
        args.host,
        args.nproc_all,
        args.job_id,
        args.threads,
        args.cell,
        cell.family,
        cell.dtype.as_str(),
        cell.dims,
        "0",
        cell.elements,
        args.round,
        args.position,
        timing.median_ns,
        timing.min_ns,
        timing.max_ns,
        timing.calls,
        timing.inner_reps,
        timing.mhz_median,
        timing.mhz_min,
        timing.mhz_max,
        0.0,
        output_hash,
    );
    let mut jsonl = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.jsonl_out)
        .expect("open jsonl");
    jsonl.write_all(json_line.as_bytes()).expect("write jsonl");
}
