//! Reconstructed #69 copy_into benchmark driver for tensor4all/strided-rs#599.
//!
//! Faithfully reconstructs the timing loop documented in
//! `result/amd-cpu/strided-599-evo2-2026-12-20.md` (PR #69,
//! `f01d41d0308d17ca3b0f9f36d2ae3ee08a08ce8b`):
//! - 18 cells: {contiguous, strided (1-element run), transpose} x combined
//!   source+destination spans {8, 32, 128, 4096, 16384, 65536} KiB on `f64`
//! - preallocated buffers with full destination verification before timing
//! - warm-up followed by 11 timed blocks of >= 100 ms each, reporting the
//!   median per-call time and sampling per-CPU frequency after each block
//! - records both `width_for_1t` and `width_for_8t` via `Exec::width_for`.

use std::env;
use std::fs::{self, File};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

use strided_perm::{
    copy_into, copy_ns_per_element_for_plan, copy_ns_per_element_of, Exec, HostClass, Pool,
};
use strided_view::{StridedView, StridedViewMut};

const BLOCKS: usize = 11;
const MIN_BLOCK_SECS: f64 = 0.100;
const TARGET_BLOCK_SECS: f64 = 0.115;

#[derive(Clone, Copy, Debug)]
enum LayoutKind {
    Contiguous,
    Strided,
    Transpose,
}

impl LayoutKind {
    fn as_str(self) -> &'static str {
        match self {
            Self::Contiguous => "contiguous",
            Self::Strided => "strided",
            Self::Transpose => "transpose",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CellSpec {
    layout: LayoutKind,
    target_kib: usize,
    /// For transpose: (rows, cols) of source col-major matrix; unused for 1D layouts.
    transpose_shape: (usize, usize),
    elements: usize,
    span_bytes: usize,
}

fn cells_69() -> Vec<CellSpec> {
    let specs: &[(usize, usize, usize, (usize, usize))] = &[
        (8, 512, 341, (32, 16)),
        (32, 2048, 1365, (64, 32)),
        (128, 8192, 5461, (128, 64)),
        (4096, 262_144, 174_762, (512, 512)),
        (16384, 1_048_576, 699_050, (1024, 1024)),
        (65536, 4_194_304, 2_796_202, (2048, 2048)),
    ];
    let mut out = Vec::with_capacity(18);
    for &(kib, dense_n, strided_n, (r, c)) in specs {
        debug_assert_eq!(r * c, dense_n);
        let dense_span = dense_n * 2 * std::mem::size_of::<f64>();
        let strided_span = (3 * strided_n - 1) * std::mem::size_of::<f64>();
        out.push(CellSpec {
            layout: LayoutKind::Contiguous,
            target_kib: kib,
            transpose_shape: (0, 0),
            elements: dense_n,
            span_bytes: dense_span,
        });
        out.push(CellSpec {
            layout: LayoutKind::Strided,
            target_kib: kib,
            transpose_shape: (0, 0),
            elements: strided_n,
            span_bytes: strided_span,
        });
        out.push(CellSpec {
            layout: LayoutKind::Transpose,
            target_kib: kib,
            transpose_shape: (r, c),
            elements: dense_n,
            span_bytes: dense_span,
        });
    }
    out
}

fn serial_estimate(host: HostClass, cell: CellSpec) -> Duration {
    let rate = match cell.layout {
        LayoutKind::Contiguous => copy_ns_per_element_of(host),
        LayoutKind::Strided | LayoutKind::Transpose => {
            copy_ns_per_element_for_plan(host, cell.span_bytes, 1)
        }
    };
    Duration::from_secs_f64(cell.elements as f64 * rate * 1e-9)
}

fn parse_cpu_list(spec: &str) -> Vec<usize> {
    let mut cpus = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        if let Some((lo, hi)) = p.split_once('-') {
            let lo: usize = lo.trim().parse().expect("invalid cpu range start");
            let hi: usize = hi.trim().parse().expect("invalid cpu range end");
            for c in lo..=hi {
                cpus.push(c);
            }
        } else {
            cpus.push(p.parse().expect("invalid cpu id"));
        }
    }
    cpus
}

fn sample_pinned_mhz(wanted: &[usize]) -> f64 {
    let text = match fs::read_to_string("/proc/cpuinfo") {
        Ok(t) => t,
        Err(_) => return f64::NAN,
    };
    let mut vals = Vec::with_capacity(wanted.len());
    let mut cur_cpu: Option<usize> = None;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("processor") {
            if let Some((_, rhs)) = rest.split_once(':') {
                cur_cpu = rhs.trim().parse::<usize>().ok();
            }
        } else if line.to_ascii_lowercase().starts_with("cpu mhz") {
            if let Some((_, rhs)) = line.split_once(':') {
                if let (Some(cpu), Ok(v)) = (cur_cpu, rhs.trim().parse::<f64>()) {
                    if wanted.contains(&cpu) {
                        vals.push(v);
                    }
                }
            }
        }
    }
    if vals.is_empty() {
        return f64::NAN;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        0.5 * (vals[mid - 1] + vals[mid])
    }
}

fn median_f64(vals: &[f64]) -> f64 {
    let mut sorted = vals.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[sorted.len() / 2]
}

fn init_val(idx: usize) -> f64 {
    (idx as f64) * 0.25 + 1.0
}

struct MeasuredCell {
    spec: CellSpec,
    iters_per_block: usize,
    median_ns: f64,
    ns_per_element: f64,
    mhz_before: f64,
    mhz_after: f64,
    block_mhz: Vec<f64>,
}

fn run_cell<F>(cell: CellSpec, pin_cpus: &[usize], mut exec_fn: F) -> MeasuredCell
where
    F: FnMut(&mut StridedViewMut<'_, f64>, &StridedView<'_, f64>),
{
    let (src_buf, mut dst_buf, dims, src_strides, dst_strides) = match cell.layout {
        LayoutKind::Contiguous => {
            let n = cell.elements;
            let src: Vec<f64> = (0..n).map(init_val).collect();
            let dst = vec![f64::NAN; n];
            (src, dst, vec![n], vec![1isize], vec![1isize])
        }
        LayoutKind::Strided => {
            let n = cell.elements;
            let src_len = 2 * n - 1;
            let src: Vec<f64> = (0..src_len).map(init_val).collect();
            let dst = vec![f64::NAN; n];
            (src, dst, vec![n], vec![2isize], vec![1isize])
        }
        LayoutKind::Transpose => {
            let (r, c) = cell.transpose_shape;
            let n = r * c;
            let src: Vec<f64> = (0..n).map(init_val).collect();
            let dst = vec![f64::NAN; n];
            (
                src,
                dst,
                vec![c, r],
                vec![r as isize, 1],
                vec![1, c as isize],
            )
        }
    };

    // Destination verification before timing.
    {
        let src_view = StridedView::new(&src_buf, &dims, &src_strides, 0).expect("src view");
        let mut dst_view =
            StridedViewMut::new(&mut dst_buf, &dims, &dst_strides, 0).expect("dst view");
        exec_fn(&mut dst_view, &src_view);
    }
    match cell.layout {
        LayoutKind::Contiguous => {
            for i in 0..cell.elements {
                assert_eq!(
                    dst_buf[i].to_bits(),
                    src_buf[i].to_bits(),
                    "contiguous verify mismatch at {i}"
                );
            }
        }
        LayoutKind::Strided => {
            for i in 0..cell.elements {
                assert_eq!(
                    dst_buf[i].to_bits(),
                    src_buf[2 * i].to_bits(),
                    "strided verify mismatch at {i}"
                );
            }
        }
        LayoutKind::Transpose => {
            let (r, c) = cell.transpose_shape;
            for i in 0..c {
                for j in 0..r {
                    assert_eq!(
                        dst_buf[i + j * c].to_bits(),
                        src_buf[i * r + j].to_bits(),
                        "transpose verify mismatch at ({i},{j})"
                    );
                }
            }
        }
    }

    let src_view = StridedView::new(&src_buf, &dims, &src_strides, 0).expect("src view");
    let mut dst_view = StridedViewMut::new(&mut dst_buf, &dims, &dst_strides, 0).expect("dst view");

    // Warm-up and calibrate iterations so each timed block runs for >= 100 ms.
    let mut iters: usize = 1;
    loop {
        let t0 = Instant::now();
        for _ in 0..iters {
            exec_fn(black_box(&mut dst_view), black_box(&src_view));
        }
        let secs = t0.elapsed().as_secs_f64();
        if secs >= MIN_BLOCK_SECS {
            break;
        }
        let next = if secs < 1e-4 {
            iters.saturating_mul(16)
        } else {
            ((iters as f64) * (TARGET_BLOCK_SECS / secs)).ceil() as usize
        };
        iters = next.max(iters.saturating_mul(2));
    }

    let mhz_before = sample_pinned_mhz(pin_cpus);
    let mut per_call_ns = Vec::with_capacity(BLOCKS);
    let mut block_mhz = Vec::with_capacity(BLOCKS);

    for _ in 0..BLOCKS {
        let t0 = Instant::now();
        for _ in 0..iters {
            exec_fn(black_box(&mut dst_view), black_box(&src_view));
        }
        let elapsed_ns = t0.elapsed().as_secs_f64() * 1e9;
        let mhz = sample_pinned_mhz(pin_cpus);
        per_call_ns.push(elapsed_ns / (iters as f64));
        block_mhz.push(mhz);
    }

    let mhz_after = *block_mhz.last().unwrap_or(&f64::NAN);
    let median_ns = median_f64(&per_call_ns);
    let ns_per_element = median_ns / (cell.elements as f64);

    MeasuredCell {
        spec: cell,
        iters_per_block: iters,
        median_ns,
        ns_per_element,
        mhz_before,
        mhz_after,
        block_mhz,
    }
}

struct Args {
    stage: String,
    arm: String,
    strided_sha: String,
    exec_kind: String,
    exec_budget: usize,
    pin_cpus: String,
    host: String,
    partition: String,
    nproc: String,
    boost_state: String,
    governor: String,
    branch_note: String,
    out: PathBuf,
}

fn parse_args() -> Args {
    let mut stage = String::new();
    let mut arm = String::new();
    let mut strided_sha = String::new();
    let mut exec_kind = String::new();
    let mut exec_budget: usize = 1;
    let mut pin_cpus = String::new();
    let mut host = String::from("unknown");
    let mut partition = String::from("unknown");
    let mut nproc = String::from("0");
    let mut boost_state = String::from("missing");
    let mut governor = String::from("missing");
    let mut branch_note = String::new();
    let mut out = PathBuf::new();

    let mut it = env::args().skip(1);
    while let Some(flag) = it.next() {
        let val = it.next().unwrap_or_else(|| panic!("missing value for {flag}"));
        match flag.as_str() {
            "--stage" => stage = val,
            "--arm" => arm = val,
            "--strided-sha" => strided_sha = val,
            "--exec-kind" => exec_kind = val,
            "--exec-budget" => exec_budget = val.parse().expect("invalid --exec-budget"),
            "--pin-cpus" => pin_cpus = val,
            "--host" => host = val,
            "--partition" => partition = val,
            "--nproc" => nproc = val,
            "--boost-state" => boost_state = val,
            "--governor" => governor = val,
            "--branch-note" => branch_note = val,
            "--out" => out = PathBuf::from(val),
            other => panic!("unknown argument: {other}"),
        }
    }
    assert!(!stage.is_empty(), "--stage required");
    assert!(!arm.is_empty(), "--arm required");
    assert_eq!(strided_sha.len(), 40, "--strided-sha must be full 40-hex");
    assert!(!exec_kind.is_empty(), "--exec-kind required");
    assert!(!pin_cpus.is_empty(), "--pin-cpus required");
    assert!(!out.as_os_str().is_empty(), "--out required");

    Args {
        stage,
        arm,
        strided_sha,
        exec_kind,
        exec_budget,
        pin_cpus,
        host,
        partition,
        nproc,
        boost_state,
        governor,
        branch_note,
        out,
    }
}

fn main() {
    let args = parse_args();
    let host_class = HostClass::detect();
    assert_eq!(
        host_class,
        HostClass::X86_64Avx2,
        "expected HostClass::X86_64Avx2 on ohtaka Rome, detected {:?}",
        host_class
    );

    let pin_cpus = parse_cpu_list(&args.pin_cpus);
    assert!(!pin_cpus.is_empty(), "parsed pin_cpus is empty");

    let cells = cells_69();
    let mut measured = Vec::with_capacity(cells.len());
    let mut widths_1t = Vec::with_capacity(cells.len());
    let mut widths_8t = Vec::with_capacity(cells.len());

    match args.exec_kind.as_str() {
        "serial" => {
            assert_eq!(args.exec_budget, 1, "serial exec requires budget=1");
            // Time all 18 cells with zero worker threads alive.
            for &cell in &cells {
                let m = run_cell(cell, &pin_cpus, |dst, src| {
                    copy_into(dst, src, Exec::serial()).expect("copy_into serial");
                });
                let est = serial_estimate(host_class, cell);
                widths_1t.push(Exec::serial().width_for(est, 1).get());
                measured.push(m);
            }
            // After all 1T timing completes, query exact Team(8) width_for() for every cell.
            let pool = Pool::builder()
                .threads(8)
                .acquire_timeout(Duration::from_secs(10))
                .build()
                .expect("pool(8) build for width_for query");
            let mut team = pool.into_team(8).expect("into_team(8) for width_for query");
            assert_eq!(team.size().get(), 8, "parallel feature must be enabled");
            let root = team.exec_mut(8);
            for &cell in &cells {
                let est = serial_estimate(host_class, cell);
                widths_8t.push(root.width_for(est, 1).get());
            }
        }
        "team" => {
            assert_eq!(args.exec_budget, 8, "stage 2 team exec requires budget=8");
            let pool = Pool::builder()
                .threads(args.exec_budget)
                .acquire_timeout(Duration::from_secs(10))
                .build()
                .expect("pool(8) build");
            let mut team = pool
                .into_team(args.exec_budget)
                .expect("into_team(8) failed");
            assert_eq!(
                team.size().get(),
                args.exec_budget,
                "team size mismatch (check parallel feature)"
            );
            let mut root = team.exec_mut(args.exec_budget);
            for &cell in &cells {
                let est = serial_estimate(host_class, cell);
                widths_1t.push(Exec::serial().width_for(est, 1).get());
                widths_8t.push(root.width_for(est, 1).get());
                let m = run_cell(cell, &pin_cpus, |dst, src| {
                    copy_into(dst, src, root.reborrow()).expect("copy_into team");
                });
                measured.push(m);
            }
        }
        other => panic!("unsupported --exec-kind: {other} (expected serial or team)"),
    }

    let file = File::create(&args.out).expect("create output tsv");
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "strided_rs_sha\tstage\tarm\tcopy_layout\ttarget_kib\tspan_bytes\telements\texec_kind\texec_budget\twidth_for_1t\twidth_for_8t\titers_per_block\tmedian_ns\tns_per_element\thost\tpartition\tnproc\tpin_cpus\tactive_mhz_before\tactive_mhz_after\tblock_mhz_samples\tboost_state\tgovernor\tbranch_note"
    )
    .expect("write header");

    for ((m, w1), w8) in measured
        .iter()
        .zip(widths_1t.iter())
        .zip(widths_8t.iter())
    {
        let samples_str = m
            .block_mhz
            .iter()
            .map(|v| format!("{v:.3}"))
            .collect::<Vec<_>>()
            .join(",");
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.6}\t{}\t{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}",
            args.strided_sha,
            args.stage,
            args.arm,
            m.spec.layout.as_str(),
            m.spec.target_kib,
            m.spec.span_bytes,
            m.spec.elements,
            args.exec_kind,
            args.exec_budget,
            w1,
            w8,
            m.iters_per_block,
            m.median_ns,
            m.ns_per_element,
            args.host,
            args.partition,
            args.nproc,
            args.pin_cpus,
            m.mhz_before,
            m.mhz_after,
            samples_str,
            args.boost_state,
            args.governor,
            args.branch_note,
        )
        .expect("write row");
    }
    w.flush().expect("flush output");
}
