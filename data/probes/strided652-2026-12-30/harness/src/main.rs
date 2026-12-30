//! Row-kernel probe for tensor4all/strided-rs#652 (long-row thread fan-out).
//!
//! One invocation measures one cell for one revision at one thread budget and
//! appends a row to a TSV and a JSONL record. The driver script alternates the
//! before/after binaries (ABBA) inside one Slurm job per thread count.
//!
//! Cells: contiguous single long row (`inner=1, outer=1`) and many short rows
//! (`inner=1, outer=4096, axis_len=1024`), `softmax_row_forward` and
//! `norm_row_forward` (LayerNorm with weight/bias and stats).

use core::mem::MaybeUninit;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use strided_basic::{Exec, Pool};
use strided_nn::row::{
    norm_row_forward, norm_row_scratch_len, softmax_row_forward, softmax_row_scratch_len,
    AxisShape, NormEntry, NormRow, NormStats, SoftmaxEntry, SoftmaxRow, RowFloat,
};

trait ProbeFloat: RowFloat + Copy + 'static {
    fn from_f64(v: f64) -> Self;
    fn to_bits_u64(self) -> u64;
    fn is_finite(self) -> bool;
}

impl ProbeFloat for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_bits_u64(self) -> u64 {
        self.to_bits() as u64
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
}

impl ProbeFloat for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_bits_u64(self) -> u64 {
        self.to_bits()
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
}

#[derive(Clone, Copy)]
enum Kernel {
    Softmax,
    Norm,
}

impl Kernel {
    fn name(self) -> &'static str {
        match self {
            Kernel::Softmax => "softmax_row_forward",
            Kernel::Norm => "norm_row_forward",
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    name: &'static str,
    dtype: &'static str,
    kernel: Kernel,
    rows: usize,
    axis_len: usize,
}

const CELLS: &[Cell] = &[
    Cell {
        name: "f64_softmax_long_262144",
        dtype: "f64",
        kernel: Kernel::Softmax,
        rows: 1,
        axis_len: 262_144,
    },
    Cell {
        name: "f64_softmax_long_1048576",
        dtype: "f64",
        kernel: Kernel::Softmax,
        rows: 1,
        axis_len: 1_048_576,
    },
    Cell {
        name: "f64_norm_long_262144",
        dtype: "f64",
        kernel: Kernel::Norm,
        rows: 1,
        axis_len: 262_144,
    },
    Cell {
        name: "f64_norm_long_1048576",
        dtype: "f64",
        kernel: Kernel::Norm,
        rows: 1,
        axis_len: 1_048_576,
    },
    Cell {
        name: "f64_softmax_short_4096x1024",
        dtype: "f64",
        kernel: Kernel::Softmax,
        rows: 4096,
        axis_len: 1024,
    },
    Cell {
        name: "f64_norm_short_4096x1024",
        dtype: "f64",
        kernel: Kernel::Norm,
        rows: 4096,
        axis_len: 1024,
    },
    Cell {
        name: "f32_softmax_long_262144",
        dtype: "f32",
        kernel: Kernel::Softmax,
        rows: 1,
        axis_len: 262_144,
    },
    Cell {
        name: "f32_softmax_long_1048576",
        dtype: "f32",
        kernel: Kernel::Softmax,
        rows: 1,
        axis_len: 1_048_576,
    },
    Cell {
        name: "f32_norm_long_262144",
        dtype: "f32",
        kernel: Kernel::Norm,
        rows: 1,
        axis_len: 262_144,
    },
    Cell {
        name: "f32_norm_long_1048576",
        dtype: "f32",
        kernel: Kernel::Norm,
        rows: 1,
        axis_len: 1_048_576,
    },
];

const TSV_HEADER: &str = "strided_rs_sha\ttag\thost\tnproc_all\tjob_id\tthreads\tcell\tdtype\tkernel\trows\taxis_len\telements\tround\tposition\tmedian_ns\tmin_ns\tmax_ns\tcalls\tinner_reps\tmeasured_mhz_median\tmeasured_mhz_min\tmeasured_mhz_max\tmhz_samples\toutput_hash\n";

struct Args {
    cell: String,
    threads: usize,
    sha: String,
    tag: String,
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
        for c in CELLS {
            println!("{}", c.name);
        }
        return None;
    }
    let mut cell = None;
    let mut threads = 1usize;
    let mut sha = String::new();
    let mut tag = String::new();
    let mut host = String::new();
    let mut nproc_all = String::new();
    let mut job_id = String::new();
    let mut cpu_list = String::new();
    let mut reps = 11usize;
    let mut min_block_ms = 100.0f64;
    let mut round = 0usize;
    let mut position = String::new();
    let mut tsv_out = String::new();
    let mut jsonl_out = String::new();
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
            other => panic!("unknown argument {other}"),
        }
    }
    let cell = cell.expect("--cell is required");
    assert!(sha.len() == 40, "--sha must be a full 40-hex sha");
    assert!(!tag.is_empty(), "--tag is required");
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
    })
}

fn sample_min_khz(cpus: &[usize]) -> u64 {
    let mut min = u64::MAX;
    for &c in cpus {
        let path = format!("/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq");
        let s = fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let v: u64 = s.trim().parse().expect("scaling_cur_freq");
        min = min.min(v);
    }
    min
}

fn median(sorted: &[f64]) -> f64 {
    sorted[sorted.len() / 2]
}

struct ResultRow {
    median_ns: f64,
    min_ns: f64,
    max_ns: f64,
    calls: usize,
    inner_reps: usize,
    mhz_median: f64,
    mhz_min: f64,
    mhz_max: f64,
    samples_ns: Vec<f64>,
    samples_khz: Vec<u64>,
    output_hash: u64,
}

fn output_hash_and_check<T: ProbeFloat>(y: &[MaybeUninit<T>]) -> (u64, usize) {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut nonfinite = 0usize;
    for v in y {
        // SAFETY: the forward call wrote every output element before this check.
        let x = unsafe { v.assume_init() };
        if !x.is_finite() {
            nonfinite += 1;
        }
        let bits = x.to_bits_u64();
        for b in bits.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    (h, nonfinite)
}

fn measure_softmax<T: ProbeFloat>(
    args: &Args,
    shape: AxisShape,
    mut exec: Exec<'_>,
) -> ResultRow {
    let len = shape.inner * shape.axis_len * shape.outer;
    let x: Vec<T> = (0..len)
        .map(|i| T::from_f64(((i.wrapping_mul(2654435761) % 1000) as f64) / 40.0 - 12.0))
        .collect();
    let mut y = vec![MaybeUninit::<T>::uninit(); len];
    let spec = SoftmaxRow { log: false };
    let mut scratch = vec![
        MaybeUninit::<T>::uninit();
        softmax_row_scratch_len::<T>(spec, shape, SoftmaxEntry::Forward, args.threads)
    ];

    let mut call = || {
        softmax_row_forward(
            spec,
            shape,
            black_box(&x),
            None,
            &mut y,
            &mut scratch,
            exec.reborrow(),
        )
        .expect("softmax_row_forward");
    };
    for _ in 0..3 {
        call();
    }
    let mut result = time_loop(args, &mut call);
    drop(call);
    let (output_hash, nonfinite) = output_hash_and_check(&y);
    assert_eq!(nonfinite, 0, "non-finite softmax output");
    result.output_hash = output_hash;
    result
}

fn measure_norm<T: ProbeFloat>(
    args: &Args,
    shape: AxisShape,
    mut exec: Exec<'_>,
) -> ResultRow {
    let len = shape.inner * shape.axis_len * shape.outer;
    let rows = shape.inner * shape.outer;
    let x: Vec<T> = (0..len)
        .map(|i| T::from_f64(((i.wrapping_mul(2654435761) % 1000) as f64) / 40.0 - 12.0))
        .collect();
    let w: Vec<T> = (0..shape.axis_len)
        .map(|j| T::from_f64(1.0 + j as f64 * 1e-3))
        .collect();
    let b: Vec<T> = (0..shape.axis_len)
        .map(|j| T::from_f64(j as f64 * 1e-3))
        .collect();
    let mut y = vec![MaybeUninit::<T>::uninit(); len];
    let mut mean = vec![T::from_f64(0.0); rows];
    let mut inv = vec![T::from_f64(0.0); rows];
    let spec = NormRow { center: true };
    let eps = T::from_f64(1e-5);
    let mut scratch = vec![
        MaybeUninit::<T>::uninit();
        norm_row_scratch_len::<T>(spec, shape, NormEntry::Forward, args.threads)
    ];

    let mut call = || {
        let stats = NormStats {
            mean: Some(&mut mean),
            inv: &mut inv,
        };
        norm_row_forward(
            spec,
            shape,
            eps,
            black_box(&x),
            Some(&w),
            Some(&b),
            &mut y,
            Some(stats),
            &mut scratch,
            exec.reborrow(),
        )
        .expect("norm_row_forward");
    };
    for _ in 0..3 {
        call();
    }
    let mut result = time_loop(args, &mut call);
    drop(call);
    let (output_hash, nonfinite) = output_hash_and_check(&y);
    assert_eq!(nonfinite, 0, "non-finite norm output");
    result.output_hash = output_hash;
    result
}

fn time_loop(args: &Args, call: &mut impl FnMut()) -> ResultRow {
    let t = Instant::now();
    call();
    let one_ns = t.elapsed().as_nanos().max(1) as f64;
    let target_ns = args.min_block_ms * 1e6;
    let inner_reps = ((target_ns / one_ns).ceil() as usize).max(1);

    let mut samples_ns = Vec::with_capacity(args.reps);
    let mut samples_khz = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let t = Instant::now();
        for _ in 0..inner_reps {
            call();
        }
        let elapsed = t.elapsed().as_nanos() as f64;
        samples_ns.push(elapsed / inner_reps as f64);
        samples_khz.push(sample_min_khz(&args.cpus));
    }
    let mut sorted_ns = samples_ns.clone();
    sorted_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut sorted_khz: Vec<f64> = samples_khz.iter().map(|&v| v as f64 / 1000.0).collect();
    sorted_khz.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ResultRow {
        median_ns: median(&sorted_ns),
        min_ns: sorted_ns[0],
        max_ns: sorted_ns[sorted_ns.len() - 1],
        calls: inner_reps * args.reps,
        inner_reps,
        mhz_median: median(&sorted_khz),
        mhz_min: sorted_khz[0],
        mhz_max: sorted_khz[sorted_khz.len() - 1],
        samples_ns,
        samples_khz,
        output_hash: 0,
    }
}

fn measure_cell<T: ProbeFloat>(args: &Args, cell: &Cell, exec: Exec<'_>) -> ResultRow {
    let shape = AxisShape {
        inner: 1,
        axis_len: cell.axis_len,
        outer: cell.rows,
    };
    match cell.kernel {
        Kernel::Softmax => measure_softmax::<T>(args, shape, exec),
        Kernel::Norm => measure_norm::<T>(args, shape, exec),
    }
}

fn main() {
    let Some(args) = parse_args() else {
        return;
    };
    let cell = CELLS
        .iter()
        .find(|c| c.name == args.cell)
        .unwrap_or_else(|| panic!("unknown cell {}", args.cell));
    let result = if args.threads == 1 {
        let exec = Exec::serial();
        dispatch(&args, cell, exec)
    } else {
        let pool = Pool::builder()
            .threads(args.threads)
            .build()
            .expect("threadteam pool");
        let exec = Exec::new(&pool, args.threads).expect("exec token");
        dispatch(&args, cell, exec)
    };

    let elements = cell.rows * cell.axis_len;
    let tsv_row = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{}\t{:016x}\n",
        args.sha,
        args.tag,
        args.host,
        args.nproc_all,
        args.job_id,
        args.threads,
        cell.name,
        cell.dtype,
        cell.kernel.name(),
        cell.rows,
        cell.axis_len,
        elements,
        args.round,
        args.position,
        result.median_ns,
        result.min_ns,
        result.max_ns,
        result.calls,
        result.inner_reps,
        result.mhz_median,
        result.mhz_min,
        result.mhz_max,
        result
            .samples_khz
            .iter()
            .map(|v| format!("{:.3}", *v as f64 / 1000.0))
            .collect::<Vec<_>>()
            .join(";"),
        result.output_hash,
    );

    let need_header = fs::metadata(&args.tsv_out).map(|m| m.len() == 0).unwrap_or(true);
    let mut tsv = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.tsv_out)
        .expect("open tsv");
    if need_header {
        tsv.write_all(TSV_HEADER.as_bytes()).expect("write header");
    }
    tsv.write_all(tsv_row.as_bytes()).expect("write tsv row");

    let json_line = format!(
        "{{\"strided_rs_sha\":\"{}\",\"tag\":\"{}\",\"host\":\"{}\",\"nproc_all\":\"{}\",\"job_id\":\"{}\",\"threads\":{},\"cell\":\"{}\",\"dtype\":\"{}\",\"kernel\":\"{}\",\"rows\":{},\"axis_len\":{},\"elements\":{},\"round\":{},\"position\":\"{}\",\"median_ns\":{:.6},\"min_ns\":{:.6},\"max_ns\":{:.6},\"calls\":{},\"inner_reps\":{},\"measured_mhz\":{{\"median\":{:.3},\"min\":{:.3},\"max\":{:.3},\"samples\":{}}},\"samples_ns\":[{}],\"samples_khz\":[{}],\"output_hash\":\"{:016x}\"}}\n",
        args.sha,
        args.tag,
        args.host,
        args.nproc_all,
        args.job_id,
        args.threads,
        cell.name,
        cell.dtype,
        cell.kernel.name(),
        cell.rows,
        cell.axis_len,
        elements,
        args.round,
        args.position,
        result.median_ns,
        result.min_ns,
        result.max_ns,
        result.calls,
        result.inner_reps,
        result.mhz_median,
        result.mhz_min,
        result.mhz_max,
        result.samples_khz.len(),
        result
            .samples_ns
            .iter()
            .map(|v| format!("{:.6}", v))
            .collect::<Vec<_>>()
            .join(","),
        result
            .samples_khz
            .iter()
            .map(|v| v.to_string())
            .collect::<Vec<_>>()
            .join(","),
        result.output_hash,
    );
    let mut jsonl = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.jsonl_out)
        .expect("open jsonl");
    jsonl.write_all(json_line.as_bytes()).expect("write jsonl");
}

fn dispatch(args: &Args, cell: &Cell, exec: Exec<'_>) -> ResultRow {
    match (cell.dtype, cell.kernel) {
        ("f64", _) => measure_cell::<f64>(args, cell, exec),
        ("f32", _) => measure_cell::<f32>(args, cell, exec),
        _ => panic!("unsupported dtype"),
    }
}
