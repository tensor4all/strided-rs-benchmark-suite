//! Norm-reduction probe for tensor4all/strided-rs#657 (norm reductions, #648).
//!
//! One invocation measures one cell for one revision at one thread budget and
//! appends a row to a TSV and a JSONL record. The driver alternates the
//! before/after binaries (ABBA) inside one Slurm job per thread count.
//!
//! Built against BEFORE (the merge base, which predates the new API) the
//! five families run the reference equivalent built from `reduce_axis` /
//! `reduce_axis_into`. Built with `--features new-api` against AFTER they run
//! `norm`, `norm_into`, `abs_sum`, `abs_sum_into` and `squared_norm_into`.
//! `reduce_axis/*` cells run the reference on both revisions.

use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use num_complex::{Complex32, Complex64, ComplexFloat};
use num_traits::{Float, Zero};
use strided_basic::{reduce_axis, reduce_axis_into, Exec, Pool, StridedArray};
#[cfg(feature = "new-api")]
use strided_basic::{abs_sum, abs_sum_into, norm, norm_into, squared_norm_into};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Dtype {
    F64,
    F32,
    C64,
    C32,
}

impl Dtype {
    fn as_str(self) -> &'static str {
        match self {
            Dtype::F64 => "f64",
            Dtype::F32 => "f32",
            Dtype::C64 => "c64",
            Dtype::C32 => "c32",
        }
    }
    fn tol(self) -> f64 {
        match self {
            Dtype::F64 | Dtype::C64 => 1e-9,
            Dtype::F32 | Dtype::C32 => 1e-3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    Norm,
    NormInto,
    AbsSum,
    AbsSumInto,
    SquaredNormInto,
    RefAbsSum,
    RefNorm,
}

impl Family {
    fn as_str(self) -> &'static str {
        match self {
            Family::Norm => "norm",
            Family::NormInto => "norm_into",
            Family::AbsSum => "abs_sum",
            Family::AbsSumInto => "abs_sum_into",
            Family::SquaredNormInto => "squared_norm_into",
            Family::RefAbsSum => "reduce_axis_abs_sum",
            Family::RefNorm => "reduce_axis_norm",
        }
    }
    fn op(self) -> Op {
        match self {
            Family::AbsSum | Family::AbsSumInto | Family::RefAbsSum => Op::Abs,
            Family::Norm | Family::NormInto | Family::SquaredNormInto | Family::RefNorm => {
                Op::Squared
            }
        }
    }
    fn is_norm(self) -> bool {
        matches!(self, Family::Norm | Family::NormInto | Family::RefNorm)
    }
    fn is_into(self) -> bool {
        matches!(
            self,
            Family::NormInto | Family::AbsSumInto | Family::SquaredNormInto
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Abs,
    Squared,
}

#[derive(Clone, Debug)]
struct Shape {
    dtype: Dtype,
    dims: Vec<usize>,
    axes: Vec<usize>,
}

impl Shape {
    fn label(&self) -> String {
        let dims = self
            .dims
            .iter()
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join("x");
        let axes = if self.axes.len() == 1 {
            format!("axis{}", self.axes[0])
        } else {
            format!(
                "axes{}",
                self.axes
                    .iter()
                    .map(|a| a.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            )
        };
        format!("{}/{}/{}", self.dtype.as_str(), dims, axes)
    }
    fn kept_dims(&self) -> Vec<usize> {
        self.dims
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.axes.contains(i))
            .map(|(_, &d)| d)
            .collect()
    }
}

#[derive(Clone, Debug)]
struct Cell {
    name: String,
    shape: Shape,
    family: Family,
}

const SHAPES: &[(&str, Dtype, &[usize], &[usize])] = &[
    ("2048x2048 axis1", Dtype::F64, &[2048, 2048], &[1]),
    ("2000x2000 axis1", Dtype::F64, &[2000, 2000], &[1]),
    ("300x300 axis1", Dtype::F64, &[300, 300], &[1]),
    ("4000x16 axis1", Dtype::F64, &[4000, 16], &[1]),
    ("128x128x256 axes1,2", Dtype::F64, &[128, 128, 256], &[1, 2]),
    ("300x300 axis0", Dtype::F64, &[300, 300], &[0]),
    ("16x4000 axis0", Dtype::F64, &[16, 4000], &[0]),
    ("1x2048x2048 axis2", Dtype::F64, &[1, 2048, 2048], &[2]),
    ("64x64x1024 axis2", Dtype::F64, &[64, 64, 1024], &[2]),
    ("1024x64x64 axis0", Dtype::F64, &[1024, 64, 64], &[0]),
    ("100000 axis0", Dtype::F32, &[100_000], &[0]),
    ("4194304 axis0 f32", Dtype::F32, &[4_194_304], &[0]),
    ("4194304 axis0 c32", Dtype::C32, &[4_194_304], &[0]),
    ("4194304 axis0 f64", Dtype::F64, &[4_194_304], &[0]),
    ("4194304 axis0 c64", Dtype::C64, &[4_194_304], &[0]),
];

fn all_cells() -> Vec<Cell> {
    let mut cells = Vec::new();
    for (_, dtype, dims, axes) in SHAPES {
        let shape = Shape {
            dtype: *dtype,
            dims: dims.to_vec(),
            axes: axes.to_vec(),
        };
        let label = shape.label();
        for family in [
            Family::Norm,
            Family::NormInto,
            Family::AbsSum,
            Family::AbsSumInto,
            Family::SquaredNormInto,
            Family::RefAbsSum,
            Family::RefNorm,
        ] {
            cells.push(Cell {
                name: format!("{}/{}", family.as_str(), label),
                shape: shape.clone(),
                family,
            });
        }
    }
    cells
}

trait ProbeScalar: ComplexFloat + Default + Copy + Send + Sync + 'static {
    const DTYPE: Dtype;
    fn from_pair(re: f64, im: f64) -> Self;
    fn re_f64(self) -> f64;
    fn im_f64(self) -> f64;
}

impl ProbeScalar for f64 {
    const DTYPE: Dtype = Dtype::F64;
    fn from_pair(re: f64, _im: f64) -> Self {
        re
    }
    fn re_f64(self) -> f64 {
        self
    }
    fn im_f64(self) -> f64 {
        0.0
    }
}

impl ProbeScalar for f32 {
    const DTYPE: Dtype = Dtype::F32;
    fn from_pair(re: f64, _im: f64) -> Self {
        re as f32
    }
    fn re_f64(self) -> f64 {
        self as f64
    }
    fn im_f64(self) -> f64 {
        0.0
    }
}

impl ProbeScalar for Complex64 {
    const DTYPE: Dtype = Dtype::C64;
    fn from_pair(re: f64, im: f64) -> Self {
        Complex64::new(re, im)
    }
    fn re_f64(self) -> f64 {
        self.re
    }
    fn im_f64(self) -> f64 {
        self.im
    }
}

impl ProbeScalar for Complex32 {
    const DTYPE: Dtype = Dtype::C32;
    fn from_pair(re: f64, im: f64) -> Self {
        Complex32::new(re as f32, im as f32)
    }
    fn re_f64(self) -> f64 {
        self.re as f64
    }
    fn im_f64(self) -> f64 {
        self.im as f64
    }
}

struct ExecBudget<'a> {
    pool: Option<&'a Pool>,
    threads: usize,
}

impl<'a> ExecBudget<'a> {
    fn exec(&self) -> Exec<'a> {
        match self.pool {
            Some(pool) if self.threads > 1 => Exec::new(pool, self.threads).expect("exec token"),
            _ => Exec::serial(),
        }
    }
}

fn map_abs<T: ProbeScalar>(x: T) -> f64 {
    if T::DTYPE == Dtype::C64 || T::DTYPE == Dtype::C32 {
        x.re_f64().hypot(x.im_f64())
    } else {
        x.re_f64().abs()
    }
}

fn map_abs_real<T: ProbeScalar>(x: T) -> T::Real {
    x.abs()
}

fn map_sq<T: ProbeScalar>(x: T) -> f64 {
    let re = x.re_f64();
    let im = x.im_f64();
    re * re + im * im
}

fn map_sq_real<T: ProbeScalar>(x: T) -> T::Real {
    let re = x.re();
    let im = x.im();
    re * re + im * im
}

fn extract<T: Float>(arr: &StridedArray<T>, out_dims: &[usize]) -> Vec<f64> {
    if out_dims.is_empty() {
        return vec![arr.data()[0].to_f64().unwrap()];
    }
    let total: usize = out_dims.iter().product();
    let mut out = Vec::with_capacity(total);
    let mut coords = vec![0usize; out_dims.len()];
    loop {
        out.push(arr.get(&coords).to_f64().unwrap());
        let mut axis = out_dims.len();
        loop {
            if axis == 0 {
                return out;
            }
            axis -= 1;
            coords[axis] += 1;
            if coords[axis] < out_dims[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }
}

fn naive_expected<T: ProbeScalar>(src: &StridedArray<T>, shape: &Shape, op: Op, sqrt: bool) -> Vec<f64> {
    let out_dims = shape.kept_dims();
    let total_out: usize = out_dims.iter().product::<usize>().max(1);
    let mut out = vec![0.0f64; total_out];
    let rank = shape.dims.len();
    let mut kept_stride = vec![0usize; rank];
    let mut stride = 1usize;
    for axis in (0..rank).rev() {
        if !shape.axes.contains(&axis) {
            kept_stride[axis] = stride;
            stride *= shape.dims[axis];
        }
    }
    let mut coords = vec![0usize; rank];
    for &value in src.data() {
        let mut kept_idx = 0usize;
        for axis in 0..rank {
            if !shape.axes.contains(&axis) {
                kept_idx += coords[axis] * kept_stride[axis];
            }
        }
        let contribution = match op {
            Op::Abs => map_abs(value),
            Op::Squared => map_sq(value),
        };
        out[kept_idx] += contribution;
        let mut axis = rank;
        loop {
            if axis == 0 {
                break;
            }
            axis -= 1;
            coords[axis] += 1;
            if coords[axis] < shape.dims[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }
    if sqrt {
        for v in &mut out {
            *v = v.sqrt();
        }
    }
    out
}

fn hash_outputs(values: &[f64]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for v in values {
        for b in v.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    format!("{:016x}", h)
}

// ---- reference equivalents on top of reduce_axis / reduce_axis_into ----

fn ref_alloc_axes<T: ProbeScalar>(
    src: &StridedArray<T>,
    axes: &[usize],
    op: Op,
    sqrt: bool,
    budget: &ExecBudget<'_>,
) -> StridedArray<f64> {
    let mut sorted = axes.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let map_first = move |x: T| match op {
        Op::Abs => map_abs(x),
        Op::Squared => map_sq(x),
    };
    let mut cur = match sorted[0] {
        axis => reduce_axis(
            &src.view(),
            axis,
            map_first,
            |a: f64, b: f64| a + b,
            0.0f64,
            budget.exec(),
        )
        .expect("reduce_axis"),
    };
    for &axis in &sorted[1..] {
        cur = reduce_axis(
            &cur.view(),
            axis,
            |x: f64| x,
            |a: f64, b: f64| a + b,
            0.0f64,
            budget.exec(),
        )
        .expect("reduce_axis chain");
    }
    if sqrt {
        for v in cur.data_mut() {
            *v = Float::sqrt(*v);
        }
    }
    cur
}

fn ref_into_axes<T: ProbeScalar>(
    dest: &mut StridedArray<T::Real>,
    src: &StridedArray<T>,
    axes: &[usize],
    op: Op,
    sqrt: bool,
    budget: &ExecBudget<'_>,
) where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
{
    let mut sorted = axes.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let map_first = move |x: T| match op {
        Op::Abs => map_abs_real(x),
        Op::Squared => map_sq_real(x),
    };
    let zero = T::Real::zero();
    let add = |a: T::Real, b: T::Real| a + b;
    if sorted.len() == 1 {
        reduce_axis_into(
            &mut dest.view_mut(),
            &src.view(),
            sorted[0],
            map_first,
            add,
            zero,
            budget.exec(),
        )
        .expect("reduce_axis_into");
    } else {
        let mut cur: Option<StridedArray<T::Real>> = None;
        for (i, &axis) in sorted.iter().enumerate() {
            let last = i + 1 == sorted.len();
            if i == 0 {
                if last {
                    reduce_axis_into(
                        &mut dest.view_mut(),
                        &src.view(),
                        axis,
                        map_first,
                        add,
                        zero,
                        budget.exec(),
                    )
                    .expect("reduce_axis_into");
                } else {
                    cur = Some(
                        reduce_axis(
                            &src.view(),
                            axis,
                            map_first,
                            add,
                            zero,
                            budget.exec(),
                        )
                        .expect("reduce_axis"),
                    );
                }
            } else {
                let input = cur.as_ref().expect("intermediate");
                if last {
                    reduce_axis_into(
                        &mut dest.view_mut(),
                        &input.view(),
                        axis,
                        |x: T::Real| x,
                        add,
                        zero,
                        budget.exec(),
                    )
                    .expect("reduce_axis_into");
                } else {
                    cur = Some(
                        reduce_axis(
                            &input.view(),
                            axis,
                            |x: T::Real| x,
                            add,
                            zero,
                            budget.exec(),
                        )
                        .expect("reduce_axis"),
                    );
                }
            }
        }
    }
    if sqrt {
        for v in dest.data_mut() {
            *v = Float::sqrt(*v);
        }
    }
}

fn run_op<T: ProbeScalar, const EXTRACT: bool>(
    cell: &Cell,
    src: &StridedArray<T>,
    dest: &mut StridedArray<T::Real>,
    budget: &ExecBudget<'_>,
) -> Option<Vec<f64>>
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
{
    let out_dims = cell.shape.kept_dims();
    let axes = &cell.shape.axes;
    let op = cell.family.op();
    let sqrt = cell.family.is_norm();

    match cell.family {
        Family::RefAbsSum | Family::RefNorm => {
            let out = ref_alloc_axes(src, axes, op, sqrt, budget);
            if EXTRACT {
                Some(extract(&out, &out_dims))
            } else {
                black_box(&out);
                None
            }
        }
        _ => {
            #[cfg(feature = "new-api")]
            {
                run_new_op::<T, EXTRACT>(cell, src, dest, budget)
            }
            #[cfg(not(feature = "new-api"))]
            {
                if cell.family.is_into() {
                    ref_into_axes(dest, src, axes, op, sqrt, budget);
                    if EXTRACT {
                        Some(extract(dest, &out_dims))
                    } else {
                        black_box(&dest);
                        None
                    }
                } else {
                    let out = ref_alloc_axes(src, axes, op, sqrt, budget);
                    if EXTRACT {
                        Some(extract(&out, &out_dims))
                    } else {
                        black_box(&out);
                        None
                    }
                }
            }
        }
    }
}

#[cfg(feature = "new-api")]
fn run_new_op<T: ProbeScalar, const EXTRACT: bool>(
    cell: &Cell,
    src: &StridedArray<T>,
    dest: &mut StridedArray<T::Real>,
    budget: &ExecBudget<'_>,
) -> Option<Vec<f64>>
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
{
    let out_dims = cell.shape.kept_dims();
    let axes = &cell.shape.axes;
    match cell.family {
        Family::Norm => {
            let out = norm(&src.view(), axes, budget.exec()).expect("norm");
            if EXTRACT {
                Some(extract(&out, &out_dims))
            } else {
                black_box(&out);
                None
            }
        }
        Family::NormInto => {
            norm_into(&mut dest.view_mut(), &src.view(), axes, budget.exec())
                .expect("norm_into");
            if EXTRACT {
                Some(extract(dest, &out_dims))
            } else {
                black_box(&dest);
                None
            }
        }
        Family::AbsSum => {
            let out = abs_sum(&src.view(), axes, budget.exec()).expect("abs_sum");
            if EXTRACT {
                Some(extract(&out, &out_dims))
            } else {
                black_box(&out);
                None
            }
        }
        Family::AbsSumInto => {
            abs_sum_into(&mut dest.view_mut(), &src.view(), axes, budget.exec())
                .expect("abs_sum_into");
            if EXTRACT {
                Some(extract(dest, &out_dims))
            } else {
                black_box(&dest);
                None
            }
        }
        Family::SquaredNormInto => {
            squared_norm_into(&mut dest.view_mut(), &src.view(), axes, budget.exec())
                .expect("squared_norm_into");
            if EXTRACT {
                Some(extract(dest, &out_dims))
            } else {
                black_box(&dest);
                None
            }
        }
        _ => unreachable!(),
    }
}

fn fill_src<T: ProbeScalar>(shape: &Shape) -> StridedArray<T> {
    let mut src = StridedArray::<T>::row_major(&shape.dims);
    for (i, v) in src.data_mut().iter_mut().enumerate() {
        let a = ((i.wrapping_mul(2_654_435_761) % 2000) as f64) / 1000.0 - 1.0;
        let b = (((i.wrapping_mul(40_503) + 7) % 2000) as f64) / 1000.0 - 1.0;
        *v = T::from_pair(a, b);
    }
    src
}

struct Args {
    cell: String,
    threads: usize,
    sha: String,
    tag: String,
    host: String,
    nproc_all: String,
    job_id: String,
    reps: usize,
    min_block_ms: f64,
    round: usize,
    position: String,
    tsv_out: String,
    jsonl_out: String,
}

fn parse_args() -> Option<Args> {
    let argv: Vec<String> = std::env::args().collect();
    if argv.iter().any(|a| a == "--list-cells") {
        for c in all_cells() {
            let dims = c
                .shape
                .dims
                .iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let axes = c
                .shape
                .axes
                .iter()
                .map(|a| a.to_string())
                .collect::<Vec<_>>()
                .join(",");
            println!(
                "{}\t{}\t{}\t{}\t{}",
                c.name,
                c.shape.dtype.as_str(),
                dims,
                axes,
                c.family.as_str()
            );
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
    let mut min_block_ms = 50.0f64;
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
        reps,
        min_block_ms,
        round,
        position,
        tsv_out,
        jsonl_out,
    })
}

struct Timing {
    median_ns: f64,
    min_ns: f64,
    max_ns: f64,
    calls: usize,
    inner_reps: usize,
}

fn time_loop(args: &Args, call: &mut impl FnMut()) -> Timing {
    let t = Instant::now();
    call();
    let one_ns = t.elapsed().as_nanos().max(1) as f64;
    let target_ns = args.min_block_ms * 1e6;
    let inner_reps = ((target_ns / one_ns).ceil() as usize).max(1);

    let mut samples_ns = Vec::with_capacity(args.reps);
    for _ in 0..args.reps {
        let t = Instant::now();
        for _ in 0..inner_reps {
            call();
        }
        let elapsed = t.elapsed().as_nanos() as f64;
        samples_ns.push(elapsed / inner_reps as f64);
    }
    samples_ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    Timing {
        median_ns: samples_ns[samples_ns.len() / 2],
        min_ns: samples_ns[0],
        max_ns: samples_ns[samples_ns.len() - 1],
        calls: inner_reps * args.reps,
        inner_reps,
    }
}

fn measure_cell<T: ProbeScalar>(args: &Args, cell: &Cell, budget: &ExecBudget<'_>) -> (Timing, f64, String, usize)
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
{
    let src = fill_src::<T>(&cell.shape);
    let out_dims = cell.shape.kept_dims();
    let mut dest = StridedArray::<T::Real>::col_major(&out_dims);

    let mut call = || {
        let _ = run_op::<T, false>(cell, &src, &mut dest, budget);
    };
    for _ in 0..3 {
        call();
    }
    let timing = time_loop(args, &mut call);
    let actual = run_op::<T, true>(cell, &src, &mut dest, budget).expect("extract");
    let expected = naive_expected(&src, &cell.shape, cell.family.op(), cell.family.is_norm());
    assert_eq!(actual.len(), expected.len());
    let mut max_rel = 0.0f64;
    let mut nonfinite = 0usize;
    for (a, e) in actual.iter().zip(expected.iter()) {
        if !a.is_finite() {
            nonfinite += 1;
        }
        let denom = e.abs().max(1.0);
        max_rel = max_rel.max((a - e).abs() / denom);
    }
    assert!(
        nonfinite == 0,
        "non-finite output for {}",
        cell.name
    );
    assert!(
        max_rel <= T::DTYPE.tol(),
        "correctness failed for {}: max_rel={} tol={}",
        cell.name,
        max_rel,
        T::DTYPE.tol()
    );
    let hash = hash_outputs(&actual);
    (timing, max_rel, hash, nonfinite)
}

fn dispatch<T: ProbeScalar>(args: &Args, cell: &Cell, budget: &ExecBudget<'_>) -> (Timing, f64, String, usize)
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
{
    let _ = T::DTYPE;
    measure_cell::<T>(args, cell, budget)
}

fn main() {
    let Some(args) = parse_args() else {
        return;
    };
    let cells = all_cells();
    let cell = cells
        .iter()
        .find(|c| c.name == args.cell)
        .unwrap_or_else(|| panic!("unknown cell {}", args.cell));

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
    let budget = ExecBudget {
        pool: pool.as_ref(),
        threads: args.threads,
    };

    let (timing, max_rel, output_hash, nonfinite) = match cell.shape.dtype {
        Dtype::F64 => dispatch::<f64>(&args, cell, &budget),
        Dtype::F32 => dispatch::<f32>(&args, cell, &budget),
        Dtype::C64 => dispatch::<Complex64>(&args, cell, &budget),
        Dtype::C32 => dispatch::<Complex32>(&args, cell, &budget),
    };

    let dims = cell
        .shape
        .dims
        .iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x");
    let axes = cell
        .shape
        .axes
        .iter()
        .map(|a| a.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let elements: usize = cell.shape.dims.iter().product();

    let tsv_header = "strided_rs_sha\ttag\thost\tnproc_all\tjob_id\tthreads\tcell\tfamily\tdtype\tdims\taxes\telements\tround\tposition\tmedian_ns\tmin_ns\tmax_ns\tcalls\tinner_reps\tmax_rel_err\toutput_hash\tnonfinite\n";
    let tsv_row = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{:.3e}\t{}\t{}\n",
        args.sha,
        args.tag,
        args.host,
        args.nproc_all,
        args.job_id,
        args.threads,
        cell.name,
        cell.family.as_str(),
        cell.shape.dtype.as_str(),
        dims,
        axes,
        elements,
        args.round,
        args.position,
        timing.median_ns,
        timing.min_ns,
        timing.max_ns,
        timing.calls,
        timing.inner_reps,
        max_rel,
        output_hash,
        nonfinite,
    );
    let need_header = fs::metadata(&args.tsv_out).map(|m| m.len() == 0).unwrap_or(true);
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
        "{{\"strided_rs_sha\":\"{}\",\"tag\":\"{}\",\"host\":\"{}\",\"nproc_all\":\"{}\",\"job_id\":\"{}\",\"threads\":{},\"cell\":\"{}\",\"family\":\"{}\",\"dtype\":\"{}\",\"dims\":\"{}\",\"axes\":\"{}\",\"elements\":{},\"round\":{},\"position\":\"{}\",\"median_ns\":{:.6},\"min_ns\":{:.6},\"max_ns\":{:.6},\"calls\":{},\"inner_reps\":{},\"max_rel_err\":{:.6e},\"output_hash\":\"{}\",\"nonfinite\":{}}}\n",
        args.sha,
        args.tag,
        args.host,
        args.nproc_all,
        args.job_id,
        args.threads,
        cell.name,
        cell.family.as_str(),
        cell.shape.dtype.as_str(),
        dims,
        axes,
        elements,
        args.round,
        args.position,
        timing.median_ns,
        timing.min_ns,
        timing.max_ns,
        timing.calls,
        timing.inner_reps,
        max_rel,
        output_hash,
        nonfinite,
    );
    let mut jsonl = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&args.jsonl_out)
        .expect("open jsonl");
    jsonl.write_all(json_line.as_bytes()).expect("write jsonl");
}
