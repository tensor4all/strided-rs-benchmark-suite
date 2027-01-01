//! Norm-reduction probe for tensor4all/strided-rs#657 (norm reductions, #648).
//!
//! Part (a), AFTER only: the five new functions (`norm`, `norm_into`,
//! `abs_sum`, `abs_sum_into`, `squared_norm_into`) against reference cells:
//! `reduce_axis` / `reduce_axis_into` for abs_sum and a tenferro-style reduce
//! (Blue's three-bucket accumulator for f64/c64, f64 sums of squares for
//! f32/c32) for norm / squared_norm.
//!
//! Part (b), BEFORE vs AFTER: existing reductions (`reduce`, `reduce_axis`,
//! `reduce_axis_into`, `zip_reduce`, `squared_norm`, `conj_dot`, `sum`, `dot`).
//!
//! One invocation measures one cell for one revision at one thread budget and
//! appends a row to a TSV and a JSONL record. The driver alternates the paired
//! sides (ABBA) inside one Slurm job per thread count.

use std::fs::{self, OpenOptions};
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use num_complex::{Complex32, Complex64, ComplexFloat};
use num_traits::{Float, ToPrimitive, Zero};
use strided_basic::{
    conj_dot, dot, reduce, reduce_axis, reduce_axis_into, squared_norm, sum, zip_reduce, Exec,
    Pool, StridedArray,
};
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
    fn is_complex(self) -> bool {
        matches!(self, Dtype::C64 | Dtype::C32)
    }
    fn tol(self) -> f64 {
        match self {
            Dtype::F64 | Dtype::C64 => 1e-9,
            Dtype::F32 | Dtype::C32 => 1e-3,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NewFamily {
    Norm,
    NormInto,
    AbsSum,
    AbsSumInto,
    SquaredNormInto,
    NormInfoReduceAxis,
}

impl NewFamily {
    fn as_str(self) -> &'static str {
        match self {
            NewFamily::Norm => "norm",
            NewFamily::NormInto => "norm_into",
            NewFamily::AbsSum => "abs_sum",
            NewFamily::AbsSumInto => "abs_sum_into",
            NewFamily::SquaredNormInto => "squared_norm_into",
            NewFamily::NormInfoReduceAxis => "norm_info_vs_reduce_axis",
        }
    }
    fn ref_family(self) -> RefFamily {
        match self {
            NewFamily::Norm => RefFamily::TenferroNorm,
            NewFamily::NormInto => RefFamily::TenferroNormInto,
            NewFamily::AbsSum => RefFamily::ReduceAxisAbsSum,
            NewFamily::AbsSumInto => RefFamily::ReduceAxisAbsSumInto,
            NewFamily::SquaredNormInto => RefFamily::TenferroSquaredNormInto,
            NewFamily::NormInfoReduceAxis => RefFamily::ReduceAxisNorm,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RefFamily {
    ReduceAxisAbsSum,
    ReduceAxisAbsSumInto,
    TenferroNorm,
    TenferroNormInto,
    TenferroSquaredNormInto,
    ReduceAxisNorm,
}

impl RefFamily {
    fn as_str(self) -> &'static str {
        match self {
            RefFamily::ReduceAxisAbsSum => "ref_reduce_axis_abs_sum",
            RefFamily::ReduceAxisAbsSumInto => "ref_reduce_axis_abs_sum_into",
            RefFamily::TenferroNorm => "ref_tenferro_norm",
            RefFamily::TenferroNormInto => "ref_tenferro_norm_into",
            RefFamily::TenferroSquaredNormInto => "ref_tenferro_squared_norm_into",
            RefFamily::ReduceAxisNorm => "ref_reduce_axis_norm",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExistingFamily {
    ReduceSum,
    ReduceAxisSum,
    ReduceAxisIntoSum,
    ZipReduce,
    SquaredNorm,
    ConjDot,
    Sum,
    Dot,
}

impl ExistingFamily {
    fn as_str(self) -> &'static str {
        match self {
            ExistingFamily::ReduceSum => "existing_reduce_sum",
            ExistingFamily::ReduceAxisSum => "existing_reduce_axis_sum",
            ExistingFamily::ReduceAxisIntoSum => "existing_reduce_axis_into_sum",
            ExistingFamily::ZipReduce => "existing_zip_reduce",
            ExistingFamily::SquaredNorm => "existing_squared_norm",
            ExistingFamily::ConjDot => "existing_conj_dot",
            ExistingFamily::Sum => "existing_sum",
            ExistingFamily::Dot => "existing_dot",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Abs,
    Squared,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Row,
    Col,
}

impl Layout {
    fn as_str(self) -> &'static str {
        match self {
            Layout::Row => "row",
            Layout::Col => "col",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DataMode {
    Moderate,
    AllTiny,
    OneHugePerColumn,
}

impl DataMode {
    fn as_str(self) -> &'static str {
        match self {
            DataMode::Moderate => "moderate",
            DataMode::AllTiny => "alltiny",
            DataMode::OneHugePerColumn => "onehuge",
        }
    }
}

#[derive(Clone, Debug)]
struct Shape {
    dtype: Dtype,
    dims: Vec<usize>,
    axes: Vec<usize>,
    layout: Layout,
    data: DataMode,
}

impl Shape {
    fn new(dtype: Dtype, dims: &[usize], axes: &[usize], layout: Layout, data: DataMode) -> Self {
        Self {
            dtype,
            dims: dims.to_vec(),
            axes: axes.to_vec(),
            layout,
            data,
        }
    }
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
        let base = format!("{}/{}/{}", self.dtype.as_str(), dims, axes);
        match self.data {
            DataMode::Moderate => format!("{}/{}", base, self.layout.as_str()),
            other => format!("{}/{}/{}", base, self.layout.as_str(), other.as_str()),
        }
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

fn row_major_strides(dims: &[usize]) -> Vec<isize> {
    let mut out = vec![1isize; dims.len()];
    for i in (0..dims.len()).rev() {
        if i + 1 < dims.len() {
            out[i] = out[i + 1] * dims[i + 1] as isize;
        }
    }
    out
}

fn col_major_strides(dims: &[usize]) -> Vec<isize> {
    let mut out = vec![1isize; dims.len()];
    for i in 1..dims.len() {
        out[i] = out[i - 1] * dims[i - 1] as isize;
    }
    out
}

fn shapes() -> Vec<Shape> {
    use DataMode::*;
    use Dtype::*;
    use Layout::*;
    let mut out = Vec::new();
    let mut add = |dtype, dims: &[usize], axes: &[usize], layout, data| {
        out.push(Shape::new(dtype, dims, axes, layout, data));
    };
    // f64 key shapes, both orientations and the small-extent gate boundaries.
    add(F64, &[16, 4000], &[0], Row, Moderate);
    add(F64, &[16, 4000], &[0], Col, Moderate);
    add(F64, &[4000, 16], &[1], Row, Moderate);
    add(F64, &[300, 300], &[0], Row, Moderate);
    add(F64, &[300, 300], &[0], Col, Moderate);
    add(F64, &[300, 300], &[1], Row, Moderate);
    add(F64, &[300, 300], &[1], Col, Moderate);
    add(F64, &[16, 2, 2000], &[0], Row, Moderate);
    add(F64, &[16, 2, 2000], &[0], Col, Moderate);
    add(F64, &[2, 2, 16000], &[0], Col, Moderate);
    add(F64, &[16, 9], &[0], Row, Moderate);
    add(F64, &[16, 9], &[0], Col, Moderate);
    add(F64, &[16, 12], &[0], Row, Moderate);
    add(F64, &[16, 12], &[0], Col, Moderate);
    add(F64, &[16, 31], &[0], Col, Moderate);
    add(F64, &[16, 33], &[0], Col, Moderate);
    add(F64, &[8, 8000], &[0], Col, Moderate);
    add(F64, &[31, 2064], &[0], Col, Moderate);
    // Out-of-range norm cells (row-major sweep fallback).
    add(F64, &[2048, 2048], &[0], Row, AllTiny);
    add(F64, &[2048, 2048], &[0], Row, OneHugePerColumn);
    // Full reductions.
    add(F64, &[4_194_304], &[0], Row, Moderate);
    add(C64, &[4_194_304], &[0], Row, Moderate);
    // [N,1] single-output partial reduction (kept axis has extent one).
    add(F64, &[4_194_304, 1], &[0], Row, Moderate);
    add(C32, &[4_194_304], &[0], Row, Moderate);
    add(F32, &[4_194_304], &[0], Row, Moderate);
    add(F32, &[100_000], &[0], Row, Moderate);
    // c32 partial cells.
    add(C32, &[16, 4000], &[0], Row, Moderate);
    add(C32, &[16, 4000], &[0], Col, Moderate);
    add(C32, &[8, 8000], &[0], Col, Moderate);
    add(C32, &[31, 2064], &[0], Col, Moderate);
    out
}

/// Which internal reduction path `reduce_into` takes for this probe shape,
/// using the same condition as `strided_basic::norm_reduce::select_path`.
fn changed_path(shape: &Shape, family: NewFamily) -> &'static str {
    const LANES: usize = 16;
    let kept: Vec<usize> = (0..shape.dims.len())
        .filter(|a| !shape.axes.contains(a))
        .collect();
    if kept.is_empty() {
        return "full_reduce";
    }
    let src_strides = match shape.layout {
        Layout::Row => row_major_strides(&shape.dims),
        Layout::Col => col_major_strides(&shape.dims),
    };
    let dest_dims: Vec<usize> = kept.iter().map(|&a| shape.dims[a]).collect();
    let dest_strides = col_major_strides(&dest_dims);
    let kept0 = kept[0];
    let extent = shape.dims[kept0];
    let red_lead_stride = if shape.axes.is_empty() {
        1
    } else {
        src_strides[shape.axes[0]]
    };
    let block_path = match (shape.dtype, family) {
        (
            Dtype::C32,
            NewFamily::Norm
            | NewFamily::NormInto
            | NewFamily::SquaredNormInto
            | NewFamily::NormInfoReduceAxis,
        ) => false,
        _ => true,
    };
    let sweep = src_strides[kept0] == 1
        && dest_strides[0] == 1
        && extent >= 2
        && !shape.axes.is_empty()
        && red_lead_stride != 1;
    let short_block = block_path
        && dest_strides[0] == 1
        && extent >= 8
        && (extent % 4 == 0 || extent >= 32)
        && shape.axes.len() == 1
        && red_lead_stride == 1
        && src_strides[kept0] == shape.dims[shape.axes[0]] as isize
        && shape.dims[shape.axes[0]] < 2 * LANES;
    if sweep {
        "sweep"
    } else if short_block {
        "short_block"
    } else {
        "outputs"
    }
}

#[derive(Clone, Debug)]
struct PairCell {
    pair: String,
    new_name: String,
    ref_name: String,
    shape: Shape,
    family: NewFamily,
}

fn pairs() -> Vec<PairCell> {
    let mut out = Vec::new();
    for shape in shapes() {
        let label = shape.label();
        for family in [
            NewFamily::Norm,
            NewFamily::NormInto,
            NewFamily::AbsSum,
            NewFamily::AbsSumInto,
            NewFamily::SquaredNormInto,
        ] {
            let pair = format!("{}/{}", family.as_str(), label);
            out.push(PairCell {
                pair: pair.clone(),
                new_name: pair.clone(),
                ref_name: format!("{}/{}", family.ref_family().as_str(), label),
                shape: shape.clone(),
                family,
            });
        }
        let info = NewFamily::NormInfoReduceAxis;
        let info_pair = format!("{}/{}", info.as_str(), label);
        out.push(PairCell {
            pair: info_pair.clone(),
            new_name: info_pair,
            ref_name: format!("{}/{}", info.ref_family().as_str(), label),
            shape: shape.clone(),
            family: info,
        });
    }
    out
}

#[derive(Clone, Debug)]
struct ExistingCell {
    name: String,
    family: ExistingFamily,
    dtype: Dtype,
    dims: Vec<usize>,
    axes: Vec<usize>,
}

impl ExistingCell {
    fn label(&self) -> String {
        self.name.clone()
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

fn plain_shape(dtype: Dtype, dims: &[usize], axes: &[usize]) -> Shape {
    Shape::new(dtype, dims, axes, Layout::Row, DataMode::Moderate)
}

fn existing_cells() -> Vec<ExistingCell> {
    let mut out = Vec::new();
    let mut add = |name: String, family: ExistingFamily, dtype: Dtype, dims: &[usize], axes: &[usize]| {
        out.push(ExistingCell {
            name,
            family,
            dtype,
            dims: dims.to_vec(),
            axes: axes.to_vec(),
        });
    };
    // Full reduce: 1D 4M all dtypes + 2D 2048x2048 f64.
    for (dtype, dims, axes) in [
        (Dtype::F32, vec![4_194_304], vec![0]),
        (Dtype::F64, vec![4_194_304], vec![0]),
        (Dtype::C32, vec![4_194_304], vec![0]),
        (Dtype::C64, vec![4_194_304], vec![0]),
        (Dtype::F64, vec![2048, 2048], vec![0, 1]),
    ] {
        let label = plain_shape(dtype, &dims, &axes).label();
        add(
            format!("{}/{}", ExistingFamily::ReduceSum.as_str(), label),
            ExistingFamily::ReduceSum,
            dtype,
            &dims,
            &axes,
        );
    }
    // reduce_axis sum on the probe shapes, using the shape's first reduced axis.
    for shape in shapes() {
        if shape.axes.is_empty() {
            continue;
        }
        let axis = shape.axes[0];
        let label = shape.label();
        add(
            format!("{}/{}", ExistingFamily::ReduceAxisSum.as_str(), label),
            ExistingFamily::ReduceAxisSum,
            shape.dtype,
            &shape.dims,
            &[axis],
        );
    }
    // reduce_axis_into sum on two f64 shapes.
    for (dims, axes) in [
        (vec![2048, 2048], vec![1]),
        (vec![300, 300], vec![0]),
    ] {
        let label = plain_shape(Dtype::F64, &dims, &axes).label();
        add(
            format!("{}/{}", ExistingFamily::ReduceAxisIntoSum.as_str(), label),
            ExistingFamily::ReduceAxisIntoSum,
            Dtype::F64,
            &dims,
            &axes,
        );
    }
    // zip_reduce on 2048x2048 f64 and 4M f64.
    for dims in [vec![2048, 2048], vec![4_194_304]] {
        let label = plain_shape(Dtype::F64, &dims, &[]).label();
        add(
            format!("{}/{}", ExistingFamily::ZipReduce.as_str(), label),
            ExistingFamily::ZipReduce,
            Dtype::F64,
            &dims,
            &[],
        );
    }
    // contiguous-slice and view reductions on 1D 4M all dtypes.
    for (dtype, dims, axes) in [
        (Dtype::F32, vec![4_194_304], vec![0]),
        (Dtype::F64, vec![4_194_304], vec![0]),
        (Dtype::C32, vec![4_194_304], vec![0]),
        (Dtype::C64, vec![4_194_304], vec![0]),
    ] {
        let label = plain_shape(dtype, &dims, &axes).label();
        for family in [
            ExistingFamily::SquaredNorm,
            ExistingFamily::ConjDot,
            ExistingFamily::Sum,
            ExistingFamily::Dot,
        ] {
            add(
                format!("{}/{}", family.as_str(), label),
                family,
                dtype,
                &dims,
                &axes,
            );
        }
    }
    out
}

trait ProbeScalar: ComplexFloat + Default + Copy + Send + Sync + 'static {
    const DTYPE: Dtype;
    fn from_pair(re: f64, im: f64) -> Self;
    fn re_f64(self) -> f64;
    fn im_f64(self) -> f64;
    fn from_real_f64(v: f64) -> Self::Real;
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
    fn from_real_f64(v: f64) -> f64 {
        v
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
    fn from_real_f64(v: f64) -> f32 {
        v as f32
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
    fn from_real_f64(v: f64) -> f64 {
        v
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
    fn from_real_f64(v: f64) -> f32 {
        v as f32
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
    if T::DTYPE.is_complex() {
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

fn extract_real<T: Float>(arr: &StridedArray<T>, out_dims: &[usize]) -> Vec<f64> {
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

fn push_scalar<T: ProbeScalar>(out: &mut Vec<f64>, v: T) {
    out.push(v.re_f64());
    if T::DTYPE.is_complex() {
        out.push(v.im_f64());
    }
}

fn extract_scalar<T: ProbeScalar>(arr: &StridedArray<T>, out_dims: &[usize]) -> Vec<f64> {
    let mut out = Vec::new();
    if out_dims.is_empty() {
        push_scalar(&mut out, arr.data()[0]);
        return out;
    }
    let mut coords = vec![0usize; out_dims.len()];
    loop {
        push_scalar(&mut out, arr.get(&coords));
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

fn kept_index_setup(dims: &[usize], axes: &[usize]) -> (usize, Vec<usize>) {
    let rank = dims.len();
    let mut kept_stride = vec![0usize; rank];
    let mut stride = 1usize;
    let mut total = 1usize;
    for axis in (0..rank).rev() {
        if !axes.contains(&axis) {
            kept_stride[axis] = stride;
            stride *= dims[axis];
            total *= dims[axis];
        }
    }
    (total, kept_stride)
}

fn naive_real<T: ProbeScalar>(src: &StridedArray<T>, dims: &[usize], axes: &[usize], op: Op, sqrt: bool) -> Vec<f64> {
    let (total_out, kept_stride) = kept_index_setup(dims, axes);
    let out_len = total_out.max(1);
    let rank = dims.len();
    let strides = src.strides();
    let data = src.data();
    let total_elems: usize = dims.iter().product();
    let mut coords = vec![0usize; rank];
    let mut out = vec![0.0f64; out_len];
    if sqrt && matches!(op, Op::Squared) {
        // Scaled sum of squares so out-of-range magnitudes (1e-200 / 1e200)
        // give a finite expected value for the correctness check.
        let mut scale = vec![0.0f64; out_len];
        let mut sumsq = vec![0.0f64; out_len];
        for _ in 0..total_elems {
            let mut off = 0usize;
            for axis in 0..rank {
                off += coords[axis] * strides[axis] as usize;
            }
            let value = data[off];
            let mut kept_idx = 0usize;
            for axis in 0..rank {
                if !axes.contains(&axis) {
                    kept_idx += coords[axis] * kept_stride[axis];
                }
            }
            let re = value.re_f64();
            let im = value.im_f64();
            let mag = re.abs().max(im.abs());
            if mag > 0.0 {
                if mag > scale[kept_idx] {
                    let r = scale[kept_idx] / mag;
                    let sr = re / mag;
                    let si = im / mag;
                    sumsq[kept_idx] = sumsq[kept_idx] * r * r + sr * sr + si * si;
                    scale[kept_idx] = mag;
                } else {
                    let sc = scale[kept_idx];
                    let sr = re / sc;
                    let si = im / sc;
                    sumsq[kept_idx] += sr * sr + si * si;
                }
            }
            let mut axis = rank;
            loop {
                if axis == 0 {
                    break;
                }
                axis -= 1;
                coords[axis] += 1;
                if coords[axis] < dims[axis] {
                    break;
                }
                coords[axis] = 0;
            }
        }
        for i in 0..out_len {
            out[i] = scale[i] * sumsq[i].sqrt();
        }
        return out;
    }
    for _ in 0..total_elems {
        let mut off = 0usize;
        for axis in 0..rank {
            off += coords[axis] * strides[axis] as usize;
        }
        let value = data[off];
        let mut kept_idx = 0usize;
        for axis in 0..rank {
            if !axes.contains(&axis) {
                kept_idx += coords[axis] * kept_stride[axis];
            }
        }
        out[kept_idx] += match op {
            Op::Abs => map_abs(value),
            Op::Squared => map_sq(value),
        };
        let mut axis = rank;
        loop {
            if axis == 0 {
                break;
            }
            axis -= 1;
            coords[axis] += 1;
            if coords[axis] < dims[axis] {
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

fn naive_sum<T: ProbeScalar>(src: &StridedArray<T>, dims: &[usize], axes: &[usize]) -> Vec<f64> {
    let (total_out, kept_stride) = kept_index_setup(dims, axes);
    let mut re = vec![0.0f64; total_out.max(1)];
    let mut im = vec![0.0f64; total_out.max(1)];
    let rank = dims.len();
    let strides = src.strides();
    let data = src.data();
    let total_elems: usize = dims.iter().product();
    let mut coords = vec![0usize; rank];
    for _ in 0..total_elems {
        let mut off = 0usize;
        for axis in 0..rank {
            off += coords[axis] * strides[axis] as usize;
        }
        let value = data[off];
        let mut kept_idx = 0usize;
        for axis in 0..rank {
            if !axes.contains(&axis) {
                kept_idx += coords[axis] * kept_stride[axis];
            }
        }
        re[kept_idx] += value.re_f64();
        im[kept_idx] += value.im_f64();
        let mut axis = rank;
        loop {
            if axis == 0 {
                break;
            }
            axis -= 1;
            coords[axis] += 1;
            if coords[axis] < dims[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }
    let mut out = Vec::new();
    for i in 0..total_out.max(1) {
        out.push(re[i]);
        if T::DTYPE.is_complex() {
            out.push(im[i]);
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

// ---- tenferro-style norm reference (Blue accumulator for f64/c64) ----

#[derive(Clone, Copy)]
struct BlueAccum {
    sbig: f64,
    smed: f64,
    ssml: f64,
}

impl BlueAccum {
    const fn pow2(exp: i32) -> f64 {
        let bits = ((1023_i32 + exp) as u64) << 52;
        f64::from_bits(bits)
    }
    const TSML: f64 = Self::pow2(-511);
    const TBIG: f64 = Self::pow2(486);
    const SSML: f64 = Self::pow2(563);
    const SBIG: f64 = Self::pow2(-563);
    fn zero() -> Self {
        Self { sbig: 0.0, smed: 0.0, ssml: 0.0 }
    }
    fn push(&mut self, x: f64) {
        let ax = x.abs();
        if ax.is_nan() {
            self.smed += ax;
        } else if ax > Self::TBIG {
            let v = ax * Self::SBIG;
            self.sbig += v * v;
        } else if ax < Self::TSML {
            let v = ax * Self::SSML;
            self.ssml += v * v;
        } else {
            self.smed += ax * ax;
        }
    }
    fn combine(self, rhs: Self) -> Self {
        Self {
            sbig: self.sbig + rhs.sbig,
            smed: self.smed + rhs.smed,
            ssml: self.ssml + rhs.ssml,
        }
    }
    fn finish(self) -> f64 {
        if self.sbig.is_nan() || self.smed.is_nan() || self.ssml.is_nan() {
            return f64::NAN;
        }
        if self.sbig > 0.0 {
            if self.sbig.is_infinite() {
                return f64::INFINITY;
            }
            let abig = self.sbig.sqrt();
            if self.smed > 0.0 {
                let amed = self.smed.sqrt() * Self::SBIG;
                let (ymax, ymin) = if abig >= amed { (abig, amed) } else { (amed, abig) };
                return (ymax * (1.0 + (ymin / ymax).powi(2)).sqrt()) / Self::SBIG;
            }
            return abig / Self::SBIG;
        }
        if self.smed > 0.0 {
            if self.smed.is_infinite() {
                return f64::INFINITY;
            }
            let ymed = self.smed.sqrt();
            if self.ssml > 0.0 {
                let ysml = self.ssml.sqrt() / Self::SSML;
                let (ymax, ymin) = if ymed >= ysml { (ymed, ysml) } else { (ysml, ymed) };
                return ymax * (1.0 + (ymin / ymax).powi(2)).sqrt();
            }
            return ymed;
        }
        if self.ssml > 0.0 {
            return self.ssml.sqrt() / Self::SSML;
        }
        0.0
    }
}

#[derive(Clone, Copy)]
struct F64SqAccum(f64);

trait TenferroNorm<T: ProbeScalar>: Sized {
    type Acc: Clone + Copy + Send + Sync + 'static;
    fn from_value(x: T) -> Self::Acc;
    fn combine(a: Self::Acc, b: Self::Acc) -> Self::Acc;
    fn acc_zero() -> Self::Acc;
    fn finish(acc: Self::Acc) -> T::Real;
}

impl TenferroNorm<f64> for f64 {
    type Acc = BlueAccum;
    fn from_value(x: f64) -> BlueAccum {
        let mut acc = BlueAccum::zero();
        acc.push(x);
        acc
    }
    fn combine(a: BlueAccum, b: BlueAccum) -> BlueAccum {
        a.combine(b)
    }
    fn acc_zero() -> BlueAccum {
        BlueAccum::zero()
    }
    fn finish(acc: BlueAccum) -> f64 {
        acc.finish()
    }
}

impl TenferroNorm<Complex64> for Complex64 {
    type Acc = BlueAccum;
    fn from_value(z: Complex64) -> BlueAccum {
        let mut acc = BlueAccum::zero();
        acc.push(z.re);
        acc.push(z.im);
        acc
    }
    fn combine(a: BlueAccum, b: BlueAccum) -> BlueAccum {
        a.combine(b)
    }
    fn acc_zero() -> BlueAccum {
        BlueAccum::zero()
    }
    fn finish(acc: BlueAccum) -> f64 {
        acc.finish()
    }
}

impl TenferroNorm<f32> for f32 {
    type Acc = F64SqAccum;
    fn from_value(x: f32) -> F64SqAccum {
        let v = x as f64;
        F64SqAccum(v * v)
    }
    fn combine(a: F64SqAccum, b: F64SqAccum) -> F64SqAccum {
        F64SqAccum(a.0 + b.0)
    }
    fn acc_zero() -> F64SqAccum {
        F64SqAccum(0.0)
    }
    fn finish(acc: F64SqAccum) -> f32 {
        acc.0.sqrt() as f32
    }
}

impl TenferroNorm<Complex32> for Complex32 {
    type Acc = F64SqAccum;
    fn from_value(z: Complex32) -> F64SqAccum {
        let re = z.re as f64;
        let im = z.im as f64;
        F64SqAccum(re * re + im * im)
    }
    fn combine(a: F64SqAccum, b: F64SqAccum) -> F64SqAccum {
        F64SqAccum(a.0 + b.0)
    }
    fn acc_zero() -> F64SqAccum {
        F64SqAccum(0.0)
    }
    fn finish(acc: F64SqAccum) -> f32 {
        acc.0.sqrt() as f32
    }
}

// ---- reference equivalents on top of reduce_axis / reduce_axis_into ----

fn ref_alloc_axes<T: ProbeScalar>(
    src: &StridedArray<T>,
    axes: &[usize],
    op: Op,
    budget: &ExecBudget<'_>,
) -> StridedArray<f64> {
    let mut sorted = axes.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let map_first = move |x: T| match op {
        Op::Abs => map_abs(x),
        Op::Squared => map_sq(x),
    };
    let mut cur = reduce_axis(
        &src.view(),
        sorted[0],
        map_first,
        |a: f64, b: f64| a + b,
        0.0f64,
        budget.exec(),
    )
    .expect("reduce_axis");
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
                        reduce_axis(&src.view(), axis, map_first, add, zero, budget.exec())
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

fn ref_tenferro_norm_alloc<T: ProbeScalar + TenferroNorm<T>>(
    src: &StridedArray<T>,
    shape: &Shape,
    budget: &ExecBudget<'_>,
) -> StridedArray<T::Real>
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
{
    let out_dims = shape.kept_dims();
    if out_dims.is_empty() {
        let acc = reduce(
            &src.view(),
            T::from_value,
            T::combine,
            T::acc_zero(),
            budget.exec(),
        )
        .expect("tenferro reduce");
        let value = T::finish(acc);
        let mut out = StridedArray::<T::Real>::col_major(&[]);
        out.data_mut()[0] = value;
        return out;
    }
    let mut sorted = shape.axes.clone();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let mut cur = reduce_axis(
        &src.view(),
        sorted[0],
        T::from_value,
        T::combine,
        T::acc_zero(),
        budget.exec(),
    )
    .expect("reduce_axis");
    for &axis in &sorted[1..] {
        cur = reduce_axis(
            &cur.view(),
            axis,
            |x| x,
            T::combine,
            T::acc_zero(),
            budget.exec(),
        )
        .expect("reduce_axis chain");
    }
    let mut out = StridedArray::<T::Real>::col_major(&out_dims);
    for (dst, &acc) in out.data_mut().iter_mut().zip(cur.data().iter()) {
        *dst = T::finish(acc);
    }
    out
}

fn ref_tenferro_norm_into<T: ProbeScalar + TenferroNorm<T>>(
    dest: &mut StridedArray<T::Real>,
    src: &StridedArray<T>,
    shape: &Shape,
    budget: &ExecBudget<'_>,
) where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
{
    let out_dims = shape.kept_dims();
    if out_dims.is_empty() {
        let acc = reduce(
            &src.view(),
            T::from_value,
            T::combine,
            T::acc_zero(),
            budget.exec(),
        )
        .expect("tenferro reduce");
        dest.data_mut()[0] = T::finish(acc);
        return;
    }
    let mut sorted = shape.axes.clone();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let mut cur = reduce_axis(
        &src.view(),
        sorted[0],
        T::from_value,
        T::combine,
        T::acc_zero(),
        budget.exec(),
    )
    .expect("reduce_axis");
    for &axis in &sorted[1..] {
        cur = reduce_axis(
            &cur.view(),
            axis,
            |x| x,
            T::combine,
            T::acc_zero(),
            budget.exec(),
        )
        .expect("reduce_axis chain");
    }
    for (dst, &acc) in dest.data_mut().iter_mut().zip(cur.data().iter()) {
        *dst = T::finish(acc);
    }
}

// ---- part (a): new functions and references (AFTER only) ----

#[cfg(feature = "new-api")]
fn run_pair_new<T: ProbeScalar, const EXTRACT: bool>(
    pair: &PairCell,
    src: &StridedArray<T>,
    dest: &mut StridedArray<T::Real>,
    budget: &ExecBudget<'_>,
) -> Option<Vec<f64>>
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    T: TenferroNorm<T>,
{
    let out_dims = pair.shape.kept_dims();
    let axes = &pair.shape.axes;
    match pair.family {
        NewFamily::Norm | NewFamily::NormInfoReduceAxis => {
            let out = norm(&src.view(), axes, budget.exec()).expect("norm");
            if EXTRACT { Some(extract_real(&out, &out_dims)) } else { black_box(&out); None }
        }
        NewFamily::NormInto => {
            norm_into(&mut dest.view_mut(), &src.view(), axes, budget.exec()).expect("norm_into");
            if EXTRACT { Some(extract_real(dest, &out_dims)) } else { black_box(&dest); None }
        }
        NewFamily::AbsSum => {
            let out = abs_sum(&src.view(), axes, budget.exec()).expect("abs_sum");
            if EXTRACT { Some(extract_real(&out, &out_dims)) } else { black_box(&out); None }
        }
        NewFamily::AbsSumInto => {
            abs_sum_into(&mut dest.view_mut(), &src.view(), axes, budget.exec()).expect("abs_sum_into");
            if EXTRACT { Some(extract_real(dest, &out_dims)) } else { black_box(&dest); None }
        }
        NewFamily::SquaredNormInto => {
            squared_norm_into(&mut dest.view_mut(), &src.view(), axes, budget.exec())
                .expect("squared_norm_into");
            if EXTRACT { Some(extract_real(dest, &out_dims)) } else { black_box(&dest); None }
        }
    }
}

#[cfg(feature = "new-api")]
fn run_pair_ref<T: ProbeScalar, const EXTRACT: bool>(
    pair: &PairCell,
    src: &StridedArray<T>,
    dest: &mut StridedArray<T::Real>,
    budget: &ExecBudget<'_>,
) -> Option<Vec<f64>>
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    T: TenferroNorm<T>,
{
    let out_dims = pair.shape.kept_dims();
    let axes = &pair.shape.axes;
    match pair.family.ref_family() {
        RefFamily::ReduceAxisAbsSum => {
            let out = ref_alloc_axes(src, axes, Op::Abs, budget);
            if EXTRACT { Some(extract_real(&out, &out_dims)) } else { black_box(&out); None }
        }
        RefFamily::ReduceAxisAbsSumInto => {
            ref_into_axes(dest, src, axes, Op::Abs, false, budget);
            if EXTRACT { Some(extract_real(dest, &out_dims)) } else { black_box(&dest); None }
        }
        RefFamily::TenferroNorm => {
            let out = ref_tenferro_norm_alloc(src, &pair.shape, budget);
            if EXTRACT { Some(extract_real(&out, &out_dims)) } else { black_box(&out); None }
        }
        RefFamily::TenferroNormInto => {
            ref_tenferro_norm_into(dest, src, &pair.shape, budget);
            if EXTRACT { Some(extract_real(dest, &out_dims)) } else { black_box(&dest); None }
        }
        RefFamily::TenferroSquaredNormInto => {
            ref_into_axes(dest, src, axes, Op::Squared, false, budget);
            if EXTRACT { Some(extract_real(dest, &out_dims)) } else { black_box(&dest); None }
        }
        RefFamily::ReduceAxisNorm => {
            let mut out = ref_alloc_axes(src, axes, Op::Squared, budget);
            for v in out.data_mut() {
                *v = Float::sqrt(*v);
            }
            if EXTRACT { Some(extract_real(&out, &out_dims)) } else { black_box(&out); None }
        }
    }
}

// ---- part (b): existing reductions (both revisions) ----

fn fill_src<T: ProbeScalar>(
    dims: &[usize],
    axes: &[usize],
    layout: Layout,
    data_mode: DataMode,
    salt: u64,
) -> StridedArray<T> {
    let mut src = match layout {
        Layout::Row => StridedArray::<T>::row_major(dims),
        Layout::Col => StridedArray::<T>::col_major(dims),
    };
    let rank = dims.len();
    let total_elems: usize = dims.iter().product();
    let strides: Vec<isize> = src.strides().to_vec();
    let mut coords = vec![0usize; rank];
    let data = src.data_mut();
    for logical in 0..total_elems {
        let mut off = 0usize;
        for axis in 0..rank {
            off += coords[axis] * strides[axis] as usize;
        }
        let a = (((logical.wrapping_mul(2_654_435_761).wrapping_add(salt as usize)) % 2000)
            as f64)
            / 1000.0
            - 1.0;
        let b = (((logical.wrapping_mul(40_503).wrapping_add(7 + salt as usize)) % 2000)
            as f64)
            / 1000.0
            - 1.0;
        data[off] = match data_mode {
            DataMode::Moderate => T::from_pair(a, b),
            DataMode::AllTiny => T::from_pair(1e-200, 0.0),
            DataMode::OneHugePerColumn => {
                let first_red = axes.iter().all(|&axis| coords[axis] == 0);
                if first_red {
                    T::from_pair(1e200, 0.0)
                } else {
                    T::from_pair(a, b)
                }
            }
        };
        let mut axis = rank;
        loop {
            if axis == 0 {
                break;
            }
            axis -= 1;
            coords[axis] += 1;
            if coords[axis] < dims[axis] {
                break;
            }
            coords[axis] = 0;
        }
    }
    src
}

fn scalar_vec<T: ProbeScalar>(v: T) -> Vec<f64> {
    let mut out = Vec::new();
    push_scalar(&mut out, v);
    out
}

fn run_existing<T: ProbeScalar, const EXTRACT: bool>(
    cell: &ExistingCell,
    src: &StridedArray<T>,
    src2: &StridedArray<T>,
    dest: &mut StridedArray<T>,
    budget: &ExecBudget<'_>,
) -> Option<Vec<f64>>
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    T: MaybeScalarOps,
{
    let out_dims = cell.kept_dims();
    match cell.family {
        ExistingFamily::ReduceSum => {
            let value = reduce(&src.view(), |x| x, |a, b| a + b, T::zero(), budget.exec())
                .expect("reduce");
            if EXTRACT { Some(scalar_vec(value)) } else { black_box(&value); None }
        }
        ExistingFamily::ReduceAxisSum => {
            let out = reduce_axis(
                &src.view(),
                cell.axes[0],
                |x| x,
                |a, b| a + b,
                T::zero(),
                budget.exec(),
            )
            .expect("reduce_axis");
            if EXTRACT { Some(extract_scalar(&out, &out_dims)) } else { black_box(&out); None }
        }
        ExistingFamily::ReduceAxisIntoSum => {
            reduce_axis_into(
                &mut dest.view_mut(),
                &src.view(),
                cell.axes[0],
                |x| x,
                |a, b| a + b,
                T::zero(),
                budget.exec(),
            )
            .expect("reduce_axis_into");
            if EXTRACT { Some(extract_scalar(dest, &out_dims)) } else { black_box(&dest); None }
        }
        ExistingFamily::ZipReduce => {
            let value = zip_reduce(
                &src.view(),
                &src2.view(),
                |x: T, y: T| x * y,
                |a, b| a + b,
                T::zero(),
                budget.exec(),
            )
            .expect("zip_reduce");
            if EXTRACT { Some(scalar_vec(value)) } else { black_box(&value); None }
        }
        ExistingFamily::SquaredNorm => {
            let value = squared_norm(src.data());
            if EXTRACT { Some(vec![value.to_f64().unwrap()]) } else { black_box(&value); None }
        }
        ExistingFamily::ConjDot => {
            let value = conj_dot(src.data(), src2.data()).expect("conj_dot");
            if EXTRACT { Some(scalar_vec(value)) } else { black_box(&value); None }
        }
        ExistingFamily::Sum => {
            let value = sum(&src.view(), budget.exec()).expect("sum");
            if EXTRACT { Some(scalar_vec(value)) } else { black_box(&value); None }
        }
        ExistingFamily::Dot => {
            let value: T = dot(&src.view(), &src2.view()).expect("dot");
            if EXTRACT { Some(scalar_vec(value)) } else { black_box(&value); None }
        }
    }
}

// Helper trait so the existing-reduction generic needs only the ops it uses.
trait MaybeScalarOps:
    Copy
    + Send
    + Sync
    + 'static
    + Zero
    + std::ops::Add<Output = Self>
    + std::ops::Mul<Output = Self>
    + strided_basic::MaybeSimdOps
    + ProbeScalar
{
}
impl<T> MaybeScalarOps for T where
    T: Copy
        + Send
        + Sync
        + 'static
        + Zero
        + std::ops::Add<Output = T>
        + std::ops::Mul<Output = T>
        + strided_basic::MaybeSimdOps
        + ProbeScalar
{
}

fn naive_existing<T: ProbeScalar>(
    cell: &ExistingCell,
    src: &StridedArray<T>,
    src2: &StridedArray<T>,
) -> Vec<f64> {
    match cell.family {
        ExistingFamily::ReduceSum | ExistingFamily::Sum => {
            naive_sum(src, &cell.dims, &(0..cell.dims.len()).collect::<Vec<_>>())
        }
        ExistingFamily::ReduceAxisSum | ExistingFamily::ReduceAxisIntoSum => {
            naive_sum(src, &cell.dims, &cell.axes)
        }
        ExistingFamily::ZipReduce | ExistingFamily::Dot => {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (&a, &b) in src.data().iter().zip(src2.data().iter()) {
                let (ar, ai) = (a.re_f64(), a.im_f64());
                let (br, bi) = (b.re_f64(), b.im_f64());
                re += ar * br - ai * bi;
                im += ar * bi + ai * br;
            }
            let mut out = vec![re];
            if T::DTYPE.is_complex() {
                out.push(im);
            }
            out
        }
        ExistingFamily::SquaredNorm => {
            let mut s = 0.0f64;
            for &a in src.data() {
                s += a.re_f64() * a.re_f64() + a.im_f64() * a.im_f64();
            }
            vec![s]
        }
        ExistingFamily::ConjDot => {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (&a, &b) in src.data().iter().zip(src2.data().iter()) {
                let (ar, ai) = (a.re_f64(), a.im_f64());
                let (br, bi) = (b.re_f64(), b.im_f64());
                // conj(a) * b = (ar - i ai)(br + i bi)
                re += ar * br + ai * bi;
                im += ar * bi - ai * br;
            }
            let mut out = vec![re];
            if T::DTYPE.is_complex() {
                out.push(im);
            }
            out
        }
    }
}

// ---- argument parsing / measurement loop ----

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
    if argv.iter().any(|a| a == "--list-pairs") {
        for p in pairs() {
            let dims = p.shape.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            let axes = p.shape.axes.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(",");
            println!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                p.pair,
                p.new_name,
                p.ref_name,
                p.family.as_str(),
                p.shape.dtype.as_str(),
                dims,
                axes
            );
        }
        return None;
    }
    if argv.iter().any(|a| a == "--list-existing-cells") {
        for c in existing_cells() {
            let dims = c.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
            let axes = c.axes.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(",");
            println!(
                "{}\t{}\t{}\t{}\t{}",
                c.name,
                c.family.as_str(),
                c.dtype.as_str(),
                dims,
                axes
            );
        }
        return None;
    }
    if argv.iter().any(|a| a == "--list-paths") {
        for p in pairs() {
            println!("{}\t{}", p.pair, changed_path(&p.shape, p.family));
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
            argv.get(i + 1).unwrap_or_else(|| panic!("missing value for {key}")).clone()
        };
        match key.as_str() {
            "--cell" => { cell = Some(val()); i += 2; }
            "--threads" => { threads = val().parse().expect("threads"); i += 2; }
            "--sha" => { sha = val(); i += 2; }
            "--tag" => { tag = val(); i += 2; }
            "--part" => { part = val(); i += 2; }
            "--pair" => { pair = val(); i += 2; }
            "--host" => { host = val(); i += 2; }
            "--nproc-all" => { nproc_all = val(); i += 2; }
            "--job-id" => { job_id = val(); i += 2; }
            "--cpu-list" => { cpu_list = val(); i += 2; }
            "--reps" => { reps = val().parse().expect("reps"); i += 2; }
            "--min-block-ms" => { min_block_ms = val().parse().expect("min-block-ms"); i += 2; }
            "--round" => { round = val().parse().expect("round"); i += 2; }
            "--position" => { position = val(); i += 2; }
            "--tsv-out" => { tsv_out = val(); i += 2; }
            "--jsonl-out" => { jsonl_out = val(); i += 2; }
            "--link" => { link = val(); i += 2; }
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
        cell, threads, sha, tag, part, pair, host, nproc_all, job_id,
        cpus: parse_cpus(&cpu_list),
        reps, min_block_ms, round, position, tsv_out, jsonl_out, link,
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

fn check_and_hash(actual: &[f64], expected: &[f64], tol: f64, label: &str) -> (f64, String) {
    assert_eq!(actual.len(), expected.len(), "output length mismatch for {label}");
    let mut max_rel = 0.0f64;
    for (a, e) in actual.iter().zip(expected.iter()) {
        let denom = e.abs().max(1.0);
        max_rel = max_rel.max((a - e).abs() / denom);
    }
    assert!(
        max_rel <= tol,
        "correctness failed for {label}: max_rel={max_rel} tol={tol}"
    );
    (max_rel, hash_outputs(actual))
}

fn measure_pair<T: ProbeScalar>(args: &Args, pair: &PairCell, budget: &ExecBudget<'_>) -> (Timing, f64, String)
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    T: TenferroNorm<T> + MaybeScalarOps,
{
    let src = fill_src::<T>(&pair.shape.dims, &pair.shape.axes, pair.shape.layout, pair.shape.data, 0);
    let out_dims = pair.shape.kept_dims();
    let mut dest = StridedArray::<T::Real>::col_major(&out_dims);

    #[cfg(feature = "new-api")]
    {
        let is_new = args.part == "b" || args.tag == "new";
        let mut call = || {
            if is_new {
                let _ = run_pair_new::<T, false>(pair, &src, &mut dest, budget);
            } else {
                let _ = run_pair_ref::<T, false>(pair, &src, &mut dest, budget);
            }
        };
        for _ in 0..3 {
            call();
        }
        let timing = time_loop(args, &mut call);
        let actual = if is_new {
            run_pair_new::<T, true>(pair, &src, &mut dest, budget).expect("extract")
        } else {
            run_pair_ref::<T, true>(pair, &src, &mut dest, budget).expect("extract")
        };
        let op = match pair.family {
            NewFamily::AbsSum | NewFamily::AbsSumInto => Op::Abs,
            _ => Op::Squared,
        };
        let sqrt = matches!(
            pair.family,
            NewFamily::Norm | NewFamily::NormInto | NewFamily::NormInfoReduceAxis
        ) || matches!(
            pair.family.ref_family(),
            RefFamily::TenferroNorm | RefFamily::TenferroNormInto | RefFamily::ReduceAxisNorm
        );
        let expected = naive_real(&src, &pair.shape.dims, &pair.shape.axes, op, sqrt);
        let (max_rel, hash) = check_and_hash(&actual, &expected, T::DTYPE.tol(), &args.cell);
        (timing, max_rel, hash)
    }
    #[cfg(not(feature = "new-api"))]
    {
        let _ = (args, pair, budget, src, dest);
        panic!("part (a) requires the new-api build");
    }
}

fn measure_existing<T: ProbeScalar>(args: &Args, cell: &ExistingCell, budget: &ExecBudget<'_>) -> (Timing, f64, String)
where
    T::Real: Float + Default + Zero + Send + Sync + 'static,
    T: MaybeScalarOps,
{
    let src = fill_src::<T>(&cell.dims, &cell.axes, Layout::Row, DataMode::Moderate, 0);
    let src2 = fill_src::<T>(&cell.dims, &cell.axes, Layout::Row, DataMode::Moderate, 1);
    let out_dims = cell.kept_dims();
    let mut dest = StridedArray::<T>::col_major(&out_dims);
    let mut call = || {
        let _ = run_existing::<T, false>(cell, &src, &src2, &mut dest, budget);
    };
    for _ in 0..3 {
        call();
    }
    let timing = time_loop(args, &mut call);
    let actual = run_existing::<T, true>(cell, &src, &src2, &mut dest, budget).expect("extract");
    let expected = naive_existing(cell, &src, &src2);
    let tol = match T::DTYPE {
        Dtype::F64 | Dtype::C64 => 1e-9,
        Dtype::F32 | Dtype::C32 => 1e-2,
    };
    let (max_rel, hash) = check_and_hash(&actual, &expected, tol, &args.cell);
    (timing, max_rel, hash)
}

fn main() {
    let Some(args) = parse_args() else {
        return;
    };
    let pool = if args.threads > 1 {
        Some(Pool::builder().threads(args.threads).build().expect("threadteam pool"))
    } else {
        None
    };
    let budget = ExecBudget { pool: pool.as_ref(), threads: args.threads };

    let (family, dtype, dims, axes, elements, timing, max_rel, output_hash) = if args.part == "a" || args.part == "b" {
        let pair = pairs()
            .into_iter()
            .find(|p| p.new_name == args.cell || p.ref_name == args.cell)
            .unwrap_or_else(|| panic!("unknown part-{} cell {}", args.part, args.cell));
        let family = if args.part == "a" && args.tag != "new" {
            pair.family.ref_family().as_str().to_string()
        } else {
            pair.family.as_str().to_string()
        };
        let dtype = pair.shape.dtype;
        let dims = pair.shape.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");
        let axes = pair.shape.axes.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(",");
        let elements: usize = pair.shape.dims.iter().product();
        let (timing, max_rel, output_hash) = match dtype {
            Dtype::F64 => measure_pair::<f64>(&args, &pair, &budget),
            Dtype::F32 => measure_pair::<f32>(&args, &pair, &budget),
            Dtype::C64 => measure_pair::<Complex64>(&args, &pair, &budget),
            Dtype::C32 => measure_pair::<Complex32>(&args, &pair, &budget),
        };
        (family, dtype, dims, axes, elements, timing, max_rel, output_hash)
    } else {
        let cell = existing_cells()
            .into_iter()
            .find(|c| c.name == args.cell)
            .unwrap_or_else(|| panic!("unknown part-c cell {}", args.cell));
        let family = cell.family.as_str().to_string();
        let dtype = cell.dtype;
        let dims = cell.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("x");
        let axes = cell.axes.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(",");
        let elements: usize = cell.dims.iter().product();
        let (timing, max_rel, output_hash) = match dtype {
            Dtype::F64 => measure_existing::<f64>(&args, &cell, &budget),
            Dtype::F32 => measure_existing::<f32>(&args, &cell, &budget),
            Dtype::C64 => measure_existing::<Complex64>(&args, &cell, &budget),
            Dtype::C32 => measure_existing::<Complex32>(&args, &cell, &budget),
        };
        (family, dtype, dims, axes, elements, timing, max_rel, output_hash)
    };

    let tsv_header = "part\tpair\tstrided_rs_sha\ttag\tlink\thost\tnproc_all\tjob_id\tthreads\tcell\tfamily\tdtype\tdims\taxes\telements\tround\tposition\tmedian_ns\tmin_ns\tmax_ns\tcalls\tinner_reps\tmhz_median\tmhz_min\tmhz_max\tmax_rel_err\toutput_hash\n";
    let tsv_row = format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{:.6}\t{:.6}\t{}\t{}\t{:.3}\t{:.3}\t{:.3}\t{:.3e}\t{}\n",
        args.part, args.pair, args.sha, args.tag, args.link, args.host, args.nproc_all, args.job_id,
        args.threads, args.cell, family, dtype.as_str(), dims, axes, elements,
        args.round, args.position, timing.median_ns, timing.min_ns, timing.max_ns,
        timing.calls, timing.inner_reps, timing.mhz_median, timing.mhz_min, timing.mhz_max,
        max_rel, output_hash,
    );
    let need_header = fs::metadata(&args.tsv_out).map(|m| m.len() == 0).unwrap_or(true);
    let mut tsv = OpenOptions::new().create(true).append(true).open(&args.tsv_out).expect("open tsv");
    if need_header {
        tsv.write_all(tsv_header.as_bytes()).expect("write header");
    }
    tsv.write_all(tsv_row.as_bytes()).expect("write tsv row");

    let json_line = format!(
        "{{\"part\":\"{}\",\"pair\":\"{}\",\"strided_rs_sha\":\"{}\",\"tag\":\"{}\",\"link\":\"{}\",\"host\":\"{}\",\"nproc_all\":\"{}\",\"job_id\":\"{}\",\"threads\":{},\"cell\":\"{}\",\"family\":\"{}\",\"dtype\":\"{}\",\"dims\":\"{}\",\"axes\":\"{}\",\"elements\":{},\"round\":{},\"position\":\"{}\",\"median_ns\":{:.6},\"min_ns\":{:.6},\"max_ns\":{:.6},\"calls\":{},\"inner_reps\":{},\"mhz_median\":{:.3},\"mhz_min\":{:.3},\"mhz_max\":{:.3},\"max_rel_err\":{:.6e},\"output_hash\":\"{}\"}}\n",
        args.part, args.pair, args.sha, args.tag, args.link, args.host, args.nproc_all, args.job_id,
        args.threads, args.cell, family, dtype.as_str(), dims, axes, elements,
        args.round, args.position, timing.median_ns, timing.min_ns, timing.max_ns,
        timing.calls, timing.inner_reps, timing.mhz_median, timing.mhz_min, timing.mhz_max,
        max_rel, output_hash,
    );
    let mut jsonl = OpenOptions::new().create(true).append(true).open(&args.jsonl_out).expect("open jsonl");
    jsonl.write_all(json_line.as_bytes()).expect("write jsonl");
}
