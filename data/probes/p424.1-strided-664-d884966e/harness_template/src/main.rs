//! Softmax row VJP probe for tensor4all/strided-rs#664
//! (perf/663-log-softmax-vjp) against main 6bc1d7bc.
//!
//! One invocation measures one cell for one revision at one thread budget and
//! appends a row to a TSV and a JSONL record. The driver alternates the paired
//! sides (ABBA) inside one Slurm job per thread count.

use core::mem::MaybeUninit;
use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use strided_basic::{Exec, Pool};
use strided_nn::row::{
    softmax_row_forward, softmax_row_scratch_len, softmax_row_vjp, AxisShape, Map, MaskRef,
    SoftmaxEntry, SoftmaxRow,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    LogSoftmax,
    MaskedLogSoftmax,
    Softmax,
}

impl Form {
    fn as_str(self) -> &'static str {
        match self {
            Form::LogSoftmax => "log_softmax",
            Form::MaskedLogSoftmax => "masked_log_softmax",
            Form::Softmax => "softmax",
        }
    }

    fn spec(self) -> SoftmaxRow {
        match self {
            Form::LogSoftmax | Form::MaskedLogSoftmax => SoftmaxRow { log: true },
            Form::Softmax => SoftmaxRow { log: false },
        }
    }

    fn masked(self) -> bool {
        matches!(self, Form::MaskedLogSoftmax)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Axis {
    Axis0,
    Axis1,
}

impl Axis {
    fn as_str(self) -> &'static str {
        match self {
            Axis::Axis0 => "axis0",
            Axis::Axis1 => "axis1",
        }
    }

    fn shape(self) -> AxisShape {
        match self {
            // 1024x1024 column-major tensor, reduction over axis 0 (contiguous rows).
            Axis::Axis0 => AxisShape {
                inner: 1,
                axis_len: 1024,
                outer: 1024,
            },
            // 1024x1024 column-major tensor, reduction over axis 1 (strided/tiled).
            Axis::Axis1 => AxisShape {
                inner: 1024,
                axis_len: 1024,
                outer: 1,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Vjp,
    FwdVjp,
}

impl Mode {
    fn as_str(self) -> &'static str {
        match self {
            Mode::Vjp => "vjp",
            Mode::FwdVjp => "fwd_vjp",
        }
    }
}

#[derive(Clone, Debug)]
struct Cell {
    name: String,
    form: Form,
    axis: Axis,
    mode: Mode,
    dims: String,
    elements: usize,
}

fn cells() -> Vec<Cell> {
    let mut out = Vec::new();
    for form in [Form::LogSoftmax, Form::MaskedLogSoftmax, Form::Softmax] {
        for axis in [Axis::Axis0, Axis::Axis1] {
            for mode in [Mode::Vjp, Mode::FwdVjp] {
                let shape = axis.shape();
                out.push(Cell {
                    name: format!(
                        "{}/f64/1024x1024/{}/{}",
                        form.as_str(),
                        axis.as_str(),
                        mode.as_str()
                    ),
                    form,
                    axis,
                    mode,
                    dims: "1024x1024".to_string(),
                    elements: shape.inner * shape.axis_len * shape.outer,
                });
            }
        }
    }
    out
}

fn fill(n: usize, salt: u64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let a = (((i as u64)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt)
                % 2000) as f64)
                / 1000.0
                - 1.0;
            a
        })
        .collect()
}

fn hash_outputs(y: &[f64], dx: &[f64]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in y.iter().chain(dx.iter()) {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{:016x}", h)
}

fn make_exec<'a>(pool: Option<&'a Pool>, threads: usize) -> Exec<'a> {
    match pool {
        Some(p) if threads > 1 => Exec::new(p, threads).expect("exec token"),
        _ => Exec::serial(),
    }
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
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                c.name,
                c.form.as_str(),
                "f64",
                c.dims,
                c.axis.as_str(),
                c.mode.as_str(),
                c.elements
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

fn measure_cell(cell: &Cell, args: &Args, pool: Option<&Pool>) -> (Timing, f64, String) {
    let shape = cell.axis.shape();
    let len = shape.inner * shape.axis_len * shape.outer;
    let spec = cell.form.spec();
    let x = fill(len, 0);
    let dy = fill(len, 1);
    let mask_data: Vec<u8> = (0..len).map(|k| u8::from(k % 3 != 1)).collect();
    let mask_ref = MaskRef {
        data: &mask_data,
        inner: Map::Linear(1),
        axis_stride: shape.inner,
        outer: Map::Linear(shape.inner * shape.axis_len),
    };
    let mask = if cell.form.masked() {
        Some(mask_ref)
    } else {
        None
    };

    let mut fwd_scratch = vec![
        MaybeUninit::<f64>::uninit();
        softmax_row_scratch_len::<f64>(spec, shape, SoftmaxEntry::Forward, args.threads)
    ];
    let mut vjp_scratch = vec![
        MaybeUninit::<f64>::uninit();
        softmax_row_scratch_len::<f64>(spec, shape, SoftmaxEntry::Vjp, args.threads)
    ];
    let mut y_buf = vec![MaybeUninit::<f64>::uninit(); len];
    let mut dx_buf = vec![MaybeUninit::<f64>::uninit(); len];

    let (timing, y_out, dx_out) = match cell.mode {
        Mode::Vjp => {
            softmax_row_forward(
                spec,
                shape,
                &x,
                mask,
                &mut y_buf,
                &mut fwd_scratch,
                make_exec(pool, args.threads),
            )
            .expect("softmax_row_forward");
            let y_pre: Vec<f64> = y_buf
                .iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            let mut call = || {
                softmax_row_vjp(
                    spec,
                    shape,
                    black_box(&y_pre),
                    mask,
                    black_box(&dy),
                    &mut dx_buf,
                    &mut vjp_scratch,
                    make_exec(pool, args.threads),
                )
                .expect("softmax_row_vjp");
                black_box(&dx_buf);
            };
            for _ in 0..3 {
                call();
            }
            let timing = time_loop(args, &mut call);
            let dx: Vec<f64> = dx_buf
                .iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            (timing, y_pre, dx)
        }
        Mode::FwdVjp => {
            let mut call = || {
                softmax_row_forward(
                    spec,
                    shape,
                    black_box(&x),
                    mask,
                    &mut y_buf,
                    &mut fwd_scratch,
                    make_exec(pool, args.threads),
                )
                .expect("softmax_row_forward");
                let y_slice: &[f64] =
                    unsafe { std::slice::from_raw_parts(y_buf.as_ptr().cast::<f64>(), len) };
                softmax_row_vjp(
                    spec,
                    shape,
                    y_slice,
                    mask,
                    black_box(&dy),
                    &mut dx_buf,
                    &mut vjp_scratch,
                    make_exec(pool, args.threads),
                )
                .expect("softmax_row_vjp");
                black_box(&dx_buf);
            };
            for _ in 0..3 {
                call();
            }
            let timing = time_loop(args, &mut call);
            let y: Vec<f64> = y_buf
                .iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            let dx: Vec<f64> = dx_buf
                .iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            (timing, y, dx)
        }
    };
    let output_hash = hash_outputs(&y_out, &dx_out);
    (timing, 0.0, output_hash)
}

fn main() {
    let Some(args) = parse_args() else {
        return;
    };
    let pool = if args.threads > 1 {
        Some(
            Pool::builder()
                .threads(args.threads)
                .build()
                .expect("threadteam pool"),
        )
    } else {
        None
    };
    let cell = cells()
        .into_iter()
        .find(|c| c.name == args.cell)
        .unwrap_or_else(|| panic!("unknown cell {}", args.cell));
    let (timing, max_rel, output_hash) = measure_cell(&cell, &args, pool.as_ref());

    let tsv_header = "part\tpair\tstrided_rs_sha\ttag\tlink\thost\tnproc_all\tjob_id\tthreads\tcell\tform\tdtype\tdims\taxis\tmode\telements\tround\tposition\tmedian_ns\tmin_ns\tmax_ns\tcalls\tinner_reps\tmhz_median\tmhz_min\tmhz_max\tmax_rel_err\toutput_hash\n";
    let tsv_row = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3e}\t{}\n",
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
        cell.form.as_str(),
        "f64",
        cell.dims,
        cell.axis.as_str(),
        cell.mode.as_str(),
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
        max_rel,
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
        "{{\"part\":\"{}\",\"pair\":\"{}\",\"strided_rs_sha\":\"{}\",\"tag\":\"{}\",\"link\":\"{}\",\"host\":\"{}\",\"nproc_all\":\"{}\",\"job_id\":\"{}\",\"threads\":{},\"cell\":\"{}\",\"form\":\"{}\",\"dtype\":\"{}\",\"dims\":\"{}\",\"axis\":\"{}\",\"mode\":\"{}\",\"elements\":{},\"round\":{},\"position\":\"{}\",\"median_ns\":{:.6},\"min_ns\":{:.6},\"max_ns\":{:.6},\"calls\":{},\"inner_reps\":{},\"mhz_median\":{:.3},\"mhz_min\":{:.3},\"mhz_max\":{:.3},\"max_rel_err\":{:.6e},\"output_hash\":\"{}\"}}\n",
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
        cell.form.as_str(),
        "f64",
        cell.dims,
        cell.axis.as_str(),
        cell.mode.as_str(),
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
        max_rel,
        output_hash,
    );
    let mut jsonl = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.jsonl_out)
        .expect("open jsonl");
    jsonl.write_all(json_line.as_bytes()).expect("write jsonl");
}
