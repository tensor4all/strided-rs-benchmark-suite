//! strided_nn::row softmax and norm probe for the 0.19.6 vs 0.19.7 comparison.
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
    norm_row_forward, norm_row_scratch_len, norm_row_vjp_input, norm_row_vjp_params, softmax_row_forward,
    softmax_row_scratch_len, softmax_row_vjp, AxisShape, Map, MaskRef, NormEntry, NormRow, NormStats,
    NormStatsRef, RowFloat, SoftmaxEntry, SoftmaxRow,
};

trait ProbeFloat: RowFloat + Copy + 'static {
    fn from_f64(v: f64) -> Self;
}

impl ProbeFloat for f32 {
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl ProbeFloat for f64 {
    fn from_f64(v: f64) -> Self {
        v
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    SoftmaxRow,
    NormRow,
}

impl Family {
    fn as_str(self) -> &'static str {
        match self {
            Family::SoftmaxRow => "softmax_row",
            Family::NormRow => "norm_row",
        }
    }
}

#[derive(Clone, Debug)]
struct Cell {
    name: String,
    family: Family,
    form: &'static str,
    dtype: &'static str,
    dims: &'static str,
    axis: &'static str,
    mode: &'static str,
    shape: AxisShape,
    elements: usize,
    masked: bool,
    log: bool,
    center: bool,
    has_bias: bool,
}

fn shape_of(dims: &str, axis: &str) -> AxisShape {
    match (dims, axis) {
        ("1024x1024", "axis0") => AxisShape {
            inner: 1,
            axis_len: 1024,
            outer: 1024,
        },
        ("1024x1024", "axis1") => AxisShape {
            inner: 1024,
            axis_len: 1024,
            outer: 1,
        },
        ("16x16", "axis0") => AxisShape {
            inner: 1,
            axis_len: 16,
            outer: 16,
        },
        ("16x16", "axis1") => AxisShape {
            inner: 16,
            axis_len: 16,
            outer: 1,
        },
        ("8x4096", "axis0") => AxisShape {
            inner: 1,
            axis_len: 8,
            outer: 4096,
        },
        ("1048576x1", "axis0") => AxisShape {
            inner: 1,
            axis_len: 1048576,
            outer: 1,
        },
        ("262144x4", "axis0") => AxisShape {
            inner: 1,
            axis_len: 262144,
            outer: 4,
        },
        ("16384x1", "axis0") => AxisShape {
            inner: 1,
            axis_len: 16384,
            outer: 1,
        },
        other => panic!("unknown shape/axis {other:?}"),
    }
}

fn softmax_flags(form: &str) -> (bool, bool) {
    match form {
        "softmax" => (false, false),
        "log_softmax" => (true, false),
        "masked_softmax" => (false, true),
        "masked_log_softmax" => (true, true),
        other => panic!("unknown softmax form {other}"),
    }
}

fn norm_flags(form: &str) -> (bool, bool) {
    match form {
        "layer_norm" => (true, true),
        "rms_norm" => (false, false),
        other => panic!("unknown norm form {other}"),
    }
}

fn cells() -> Vec<Cell> {
    let mut out = Vec::new();

    let core_shapes = [("1024x1024", "axis0"), ("1024x1024", "axis1")];
    let all_softmax_forms = [
        "softmax",
        "log_softmax",
        "masked_softmax",
        "masked_log_softmax",
    ];
    let extra_shapes = [
        ("16x16", "axis0"),
        ("8x4096", "axis0"),
        ("1048576x1", "axis0"),
        ("262144x4", "axis0"),
        ("16384x1", "axis0"),
    ];
    let plain_softmax_forms = ["softmax", "log_softmax"];

    for dtype in ["f32", "f64"] {
        for form in all_softmax_forms {
            let (log, masked) = softmax_flags(form);
            for mode in ["forward", "vjp"] {
                for (dims, axis) in core_shapes {
                    let shape = shape_of(dims, axis);
                    out.push(Cell {
                        name: format!("softmax_row/{form}/{dtype}/{dims}/{axis}/{mode}"),
                        family: Family::SoftmaxRow,
                        form,
                        dtype,
                        dims,
                        axis,
                        mode,
                        shape,
                        elements: shape.inner * shape.axis_len * shape.outer,
                        masked,
                        log,
                        center: false,
                        has_bias: false,
                    });
                }
            }
        }
        for form in plain_softmax_forms {
            let (log, masked) = softmax_flags(form);
            for mode in ["forward", "vjp"] {
                for (dims, axis) in extra_shapes {
                    let shape = shape_of(dims, axis);
                    out.push(Cell {
                        name: format!("softmax_row/{form}/{dtype}/{dims}/{axis}/{mode}"),
                        family: Family::SoftmaxRow,
                        form,
                        dtype,
                        dims,
                        axis,
                        mode,
                        shape,
                        elements: shape.inner * shape.axis_len * shape.outer,
                        masked,
                        log,
                        center: false,
                        has_bias: false,
                    });
                }
            }
        }
    }

    let norm_shapes = [
        ("1024x1024", "axis0"),
        ("1024x1024", "axis1"),
        ("262144x4", "axis0"),
        ("1048576x1", "axis0"),
    ];
    for dtype in ["f32", "f64"] {
        for form in ["layer_norm", "rms_norm"] {
            let (center, has_bias) = norm_flags(form);
            for mode in ["forward", "vjp_input", "vjp_params"] {
                for (dims, axis) in norm_shapes {
                    let shape = shape_of(dims, axis);
                    out.push(Cell {
                        name: format!("norm_row/{form}/{dtype}/{dims}/{axis}/{mode}"),
                        family: Family::NormRow,
                        form,
                        dtype,
                        dims,
                        axis,
                        mode,
                        shape,
                        elements: shape.inner * shape.axis_len * shape.outer,
                        masked: false,
                        log: false,
                        center,
                        has_bias,
                    });
                }
            }
        }
    }
    out
}

fn fill<T: ProbeFloat>(n: usize, salt: u64) -> Vec<T> {
    (0..n)
        .map(|i| {
            let a = (((i as u64)
                .wrapping_mul(2_654_435_761)
                .wrapping_add(salt)
                % 2000) as f64)
                / 1000.0
                - 1.0;
            T::from_f64(a)
        })
        .collect()
}

fn hash_slices<T: Copy>(slices: &[&[T]]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for slice in slices {
        let bytes = unsafe {
            std::slice::from_raw_parts(
                slice.as_ptr().cast::<u8>(),
                slice.len() * core::mem::size_of::<T>(),
            )
        };
        for &b in bytes {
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
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                c.name,
                c.family.as_str(),
                c.form,
                c.dtype,
                c.dims,
                c.axis,
                c.mode,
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

fn measure_softmax<T: ProbeFloat>(
    cell: &Cell,
    args: &Args,
    pool: Option<&Pool>,
) -> (Timing, String) {
    let shape = cell.shape;
    let len = cell.elements;
    let spec = SoftmaxRow { log: cell.log };
    let x = fill::<T>(len, 0);
    let dy = fill::<T>(len, 1);
    let mask_data: Vec<u8> = if cell.masked {
        (0..len).map(|k| u8::from(k % 3 != 1)).collect()
    } else {
        Vec::new()
    };
    let mask_ref = MaskRef {
        data: &mask_data,
        inner: Map::Linear(1),
        axis_stride: shape.inner,
        outer: Map::Linear(shape.inner * shape.axis_len),
    };
    let mask = if cell.masked { Some(mask_ref) } else { None };
    let mut fwd_scratch = vec![
        MaybeUninit::<T>::uninit();
        softmax_row_scratch_len::<T>(spec, shape, SoftmaxEntry::Forward, args.threads)
    ];
    let mut vjp_scratch = vec![
        MaybeUninit::<T>::uninit();
        softmax_row_scratch_len::<T>(spec, shape, SoftmaxEntry::Vjp, args.threads)
    ];
    let mut y_buf = vec![MaybeUninit::<T>::uninit(); len];
    let mut dx_buf = vec![MaybeUninit::<T>::uninit(); len];

    match cell.mode {
        "forward" => {
            let timing = {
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
                    black_box(&y_buf);
                };
                for _ in 0..3 {
                    call();
                }
                time_loop(args, &mut call)
            };
            let y: Vec<T> = y_buf
                .iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            (timing, hash_slices(&[&y]))
        }
        "vjp" => {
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
            let y_pre: Vec<T> = y_buf
                .iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            let timing = {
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
                time_loop(args, &mut call)
            };
            let dx: Vec<T> = dx_buf
                .iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            (timing, hash_slices(&[&y_pre, &dx]))
        }
        other => panic!("unknown softmax mode {other}"),
    }
}

fn measure_norm<T: ProbeFloat>(cell: &Cell, args: &Args, pool: Option<&Pool>) -> (Timing, String) {
    let shape = cell.shape;
    let len = cell.elements;
    let rows = shape.inner * shape.outer;
    let axis_len = shape.axis_len;
    let spec = NormRow {
        center: cell.center,
    };
    let x = fill::<T>(len, 0);
    let dy = fill::<T>(len, 1);
    let weight = fill::<T>(axis_len, 2);
    let bias = if cell.has_bias {
        Some(fill::<T>(axis_len, 3))
    } else {
        None
    };
    let eps = T::from_f64(1e-5);
    let mut mean_buf = if cell.center {
        vec![T::from_f64(0.0); rows]
    } else {
        Vec::new()
    };
    let mut inv_buf = vec![T::from_f64(0.0); rows];
    let mut y_buf = vec![MaybeUninit::<T>::uninit(); len];
    let mut fwd_scratch = vec![
        MaybeUninit::<T>::uninit();
        norm_row_scratch_len::<T>(spec, shape, NormEntry::Forward, args.threads)
    ];
    let mut vjp_in_scratch = vec![
        MaybeUninit::<T>::uninit();
        norm_row_scratch_len::<T>(spec, shape, NormEntry::VjpInput, args.threads)
    ];
    let mut vjp_par_scratch = vec![
        MaybeUninit::<T>::uninit();
        norm_row_scratch_len::<T>(spec, shape, NormEntry::VjpParams, args.threads)
    ];

    match cell.mode {
        "forward" => {
            let timing = {
                let mut call = || {
                    let mean = if cell.center {
                        Some(&mut mean_buf[..])
                    } else {
                        None
                    };
                    let stats = NormStats {
                        mean,
                        inv: &mut inv_buf[..],
                    };
                    norm_row_forward(
                        spec,
                        shape,
                        eps,
                        black_box(&x),
                        Some(&weight[..]),
                        bias.as_deref(),
                        &mut y_buf,
                        Some(stats),
                        &mut fwd_scratch,
                        make_exec(pool, args.threads),
                    )
                    .expect("norm_row_forward");
                    black_box(&y_buf);
                };
                for _ in 0..3 {
                    call();
                }
                time_loop(args, &mut call)
            };
            let y: Vec<T> = y_buf
                .iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            (timing, hash_slices(&[&y, &inv_buf, &mean_buf]))
        }
        "vjp_input" | "vjp_params" => {
            {
                let mean = if cell.center {
                    Some(&mut mean_buf[..])
                } else {
                    None
                };
                let stats = NormStats {
                    mean,
                    inv: &mut inv_buf[..],
                };
                norm_row_forward(
                    spec,
                    shape,
                    eps,
                    &x,
                    Some(&weight[..]),
                    bias.as_deref(),
                    &mut y_buf,
                    Some(stats),
                    &mut fwd_scratch,
                    make_exec(pool, args.threads),
                )
                .expect("norm_row_forward");
            }
            let stats_ref = NormStatsRef {
                mean: if cell.center {
                    Some(&mean_buf[..])
                } else {
                    None
                },
                inv: &inv_buf[..],
            };
            if cell.mode == "vjp_input" {
                let mut dx_buf = vec![MaybeUninit::<T>::uninit(); len];
                let timing = {
                    let mut call = || {
                        norm_row_vjp_input(
                            spec,
                            shape,
                            black_box(&x),
                            stats_ref,
                            Some(&weight[..]),
                            black_box(&dy),
                            &mut dx_buf,
                            &mut vjp_in_scratch,
                            make_exec(pool, args.threads),
                        )
                        .expect("norm_row_vjp_input");
                        black_box(&dx_buf);
                    };
                    for _ in 0..3 {
                        call();
                    }
                    time_loop(args, &mut call)
                };
                let dx: Vec<T> = dx_buf
                    .iter()
                    .map(|v| unsafe { v.assume_init() })
                    .collect();
                (timing, hash_slices(&[&dx]))
            } else {
                let mut dweight = vec![T::from_f64(0.0); axis_len];
                let mut dbias = if cell.has_bias {
                    vec![T::from_f64(0.0); axis_len]
                } else {
                    Vec::new()
                };
                let timing = if cell.has_bias {
                    let mut call = || {
                        let dw = &mut dweight[..];
                        let db = &mut dbias[..];
                        norm_row_vjp_params(
                            spec,
                            shape,
                            black_box(&x),
                            stats_ref,
                            black_box(&dy),
                            Some(dw),
                            Some(db),
                            &mut vjp_par_scratch,
                            make_exec(pool, args.threads),
                        )
                        .expect("norm_row_vjp_params");
                        black_box(dw.as_ptr());
                        black_box(db.as_ptr());
                    };
                    for _ in 0..3 {
                        call();
                    }
                    time_loop(args, &mut call)
                } else {
                    let mut call = || {
                        let dw = &mut dweight[..];
                        norm_row_vjp_params(
                            spec,
                            shape,
                            black_box(&x),
                            stats_ref,
                            black_box(&dy),
                            Some(dw),
                            None,
                            &mut vjp_par_scratch,
                            make_exec(pool, args.threads),
                        )
                        .expect("norm_row_vjp_params");
                        black_box(dw.as_ptr());
                    };
                    for _ in 0..3 {
                        call();
                    }
                    time_loop(args, &mut call)
                };
                (timing, hash_slices(&[&dweight, &dbias]))
            }
        }
        other => panic!("unknown norm mode {other}"),
    }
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
    let (timing, output_hash) = match cell.dtype {
        "f32" => match cell.family {
            Family::SoftmaxRow => measure_softmax::<f32>(&cell, &args, pool.as_ref()),
            Family::NormRow => measure_norm::<f32>(&cell, &args, pool.as_ref()),
        },
        "f64" => match cell.family {
            Family::SoftmaxRow => measure_softmax::<f64>(&cell, &args, pool.as_ref()),
            Family::NormRow => measure_norm::<f64>(&cell, &args, pool.as_ref()),
        },
        other => panic!("unknown dtype {other}"),
    };

    let tsv_header = "part\tpair\tstrided_rs_sha\ttag\tlink\thost\tnproc_all\tjob_id\tthreads\tcell\tfamily\tform\tdtype\tdims\taxis\tmode\telements\tround\tposition\tmedian_ns\tmin_ns\tmax_ns\tcalls\tinner_reps\tmhz_median\tmhz_min\tmhz_max\tmax_rel_err\toutput_hash\n";
    let tsv_row = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3e}\t{}\n",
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
        cell.family.as_str(),
        cell.form,
        cell.dtype,
        cell.dims,
        cell.axis,
        cell.mode,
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
        "{{\"part\":\"{}\",\"pair\":\"{}\",\"strided_rs_sha\":\"{}\",\"tag\":\"{}\",\"link\":\"{}\",\"host\":\"{}\",\"nproc_all\":\"{}\",\"job_id\":\"{}\",\"threads\":{},\"cell\":\"{}\",\"family\":\"{}\",\"form\":\"{}\",\"dtype\":\"{}\",\"dims\":\"{}\",\"axis\":\"{}\",\"mode\":\"{}\",\"elements\":{},\"round\":{},\"position\":\"{}\",\"median_ns\":{:.6},\"min_ns\":{:.6},\"max_ns\":{:.6},\"calls\":{},\"inner_reps\":{},\"mhz_median\":{:.3},\"mhz_min\":{:.3},\"mhz_max\":{:.3},\"max_rel_err\":{:.6e},\"output_hash\":\"{}\"}}\n",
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
        cell.family.as_str(),
        cell.form,
        cell.dtype,
        cell.dims,
        cell.axis,
        cell.mode,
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
