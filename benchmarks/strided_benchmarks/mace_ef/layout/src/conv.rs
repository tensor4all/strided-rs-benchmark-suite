//! The sparse convolution and its reverse as `strided-multilinear` plans.
//!
//! ```text
//! m[dst, o, c]     += a * x[src, i, c] * y[e, j] * w[row, k, c]
//! bar_x[src, i, c] += a * bar_m[dst, o, c] * y[e, j] * w[row, k, c]
//! bar_y[e, j]      += a * sum_c bar_m * x * w
//! bar_w[e, k, c]   += a * bar_m * x * y        bar_r[e] += a * sum_c bar_m * x * y * dw/dr
//! ```
//!
//! A plan is compiled once per layout. Nodes, edges, radial rows and both run
//! indexes are arguments of a call.

use crate::pack::{each_node, put, take, Form, Shape};
use crate::topology::Topology;
use crate::{text, Num, Parts, Result};
use arrayvec::ArrayVec;
use mace_ef::fixture::{require, CouplingPath};
use std::num::NonZeroUsize;
use strided_basic::{Exec, RawStridedMut, RawStridedRef, RunIndex};
use strided_multilinear::{
    IndexMode, Layout, Operation, Path, SegPolyPlan, Spec, TopologySlot, MAX_INPUTS, MAX_OUTPUTS,
};

/// How the convolution sees the sender features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum XForm {
    /// `[N,1,C]` strides `[4C,1,1]` and `[N,3,C]` offset `C` strides
    /// `[4C,1,3]`, both on the model's own buffer.
    View,
    /// `[N,4,C]` strides `[4C,C,1]`, copied once per node.
    Packed,
}

/// What the reverse keeps of the weight adjoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slope {
    /// `bar_w` of every edge, contracted with dw/dr afterwards.
    Weights,
    /// `bar_r` directly, one scalar per edge.
    Distance,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Sender,
    Receiver,
    Row,
    Edge,
    Scatter,
}

/// A `[batch, segments, lanes]` buffer; the batch extent comes with the call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Buffer {
    pub extents: [usize; 2],
    pub strides: [isize; 3],
    pub offset: isize,
    pub mode: Mode,
}

/// The extents and maps of one call; a map no buffer uses may be empty.
#[derive(Clone, Copy)]
pub(crate) struct Index<'a> {
    pub nodes: usize,
    pub edges: usize,
    pub rows: usize,
    pub src: &'a [i32],
    pub dst: &'a [i32],
    pub row: &'a [i32],
}

impl<'a> From<&'a Topology> for Index<'a> {
    fn from(t: &'a Topology) -> Self {
        Self {
            nodes: t.nodes(),
            edges: t.len(),
            rows: t.first().len(),
            src: t.src(),
            dst: t.dst(),
            row: t.row(),
        }
    }
}

thread_local! {
    /// Plans this thread compiled: changing a graph must not add to it.
    pub static COMPILES: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// A compiled plan with the geometry its calls need.
pub(crate) struct Program<T> {
    inputs: Vec<Buffer>,
    outputs: Vec<Buffer>,
    pub plan: SegPolyPlan<T>,
}

/// Operand buffers, then one segment per operand, of one term.
pub(crate) type Term = ([u32; 5], [u32; 5], f64);

impl<T: Num> Program<T> {
    /// `terms` of one operation list `arity` operands, the output last.
    /// Consecutive terms on the same buffers become one operation.
    pub fn compile(
        inputs: Vec<Buffer>,
        outputs: Vec<Buffer>,
        terms: &[(usize, Vec<Term>)],
    ) -> Result<Self> {
        let all = || inputs.iter().chain(&outputs);
        let modes: Vec<[IndexMode; 1]> = all()
            .map(|b| {
                [match b.mode {
                    Mode::Edge => IndexMode::Batched,
                    Mode::Scatter => IndexMode::Scatter(TopologySlot(0)),
                    _ => IndexMode::Gather(&[]),
                }]
            })
            .collect();
        let indexes: Vec<&[IndexMode]> = modes.iter().map(|m| &m[..]).collect();
        let dims: Vec<[usize; 3]> = all().map(|b| [1, b.extents[0], b.extents[1]]).collect();
        let layouts: Vec<Layout> = all()
            .zip(&dims)
            .map(|(b, dims)| Layout {
                dims,
                strides: &b.strides,
            })
            .collect();
        let (mut operations, mut paths) = (Vec::<Operation>::new(), Vec::new());
        for (arity, terms) in terms {
            let mut last: Option<&[u32]> = None;
            for (buffers, segments, coefficient) in terms {
                let buffers = &buffers[..*arity];
                if last != Some(buffers) {
                    let path_start = u32::try_from(paths.len()).map_err(text)?;
                    operations.push(Operation {
                        buffers,
                        path_start,
                        num_paths: 0,
                    });
                    last = Some(buffers);
                }
                operations.last_mut().expect("pushed above").num_paths += 1;
                paths.push(Path {
                    segments: &segments[..*arity],
                    coefficient: *coefficient,
                });
            }
        }
        let spec = Spec {
            num_batch_axes: 1,
            operations: &operations,
            paths: &paths,
            indexes: &indexes,
        };
        let (a, b) = layouts.split_at(inputs.len());
        let plan = SegPolyPlan::compile(&spec, a, b).map_err(text)?;
        COMPILES.set(COMPILES.get() + 1);
        Ok(Self {
            inputs,
            outputs,
            plan,
        })
    }

    /// Run on a graph without allocating; `add` keeps the old output.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        t: Index<'_>,
        runs: Option<&RunIndex>,
        inputs: &[&[T]],
        outputs: ArrayVec<&mut [T], MAX_OUTPUTS>,
        add: bool,
        scratch: &mut [T],
        exec: Exec<'_>,
    ) -> Result<()> {
        let batch = |mode| match mode {
            Mode::Sender | Mode::Receiver | Mode::Scatter => t.nodes,
            Mode::Row => t.rows,
            Mode::Edge => t.edges,
        };
        let dims = |b: &Buffer| [batch(b.mode), b.extents[0], b.extents[1]];
        let index = |b: &Buffer| {
            [match b.mode {
                Mode::Sender => IndexMode::Gather(t.src),
                Mode::Receiver => IndexMode::Gather(t.dst),
                Mode::Row => IndexMode::Gather(t.row),
                Mode::Edge => IndexMode::Batched,
                Mode::Scatter => IndexMode::Scatter(TopologySlot(0)),
            }]
        };
        require(
            inputs.len() == self.inputs.len() && outputs.len() == self.outputs.len(),
            || "wrong number of buffers".into(),
        )?;
        let in_dims: ArrayVec<_, MAX_INPUTS> = self.inputs.iter().map(dims).collect();
        let out_dims: ArrayVec<_, MAX_OUTPUTS> = self.outputs.iter().map(dims).collect();
        const ALL: usize = MAX_INPUTS + MAX_OUTPUTS;
        let modes: ArrayVec<[IndexMode; 1], ALL> =
            self.inputs.iter().chain(&self.outputs).map(index).collect();
        let indexes: ArrayVec<&[IndexMode], ALL> = modes.iter().map(|m| &m[..]).collect();
        let mut a = ArrayVec::<_, MAX_INPUTS>::new();
        for ((b, dims), data) in self.inputs.iter().zip(&in_dims).zip(inputs) {
            a.push(RawStridedRef::new(data, dims, &b.strides, b.offset).map_err(text)?);
        }
        let mut z = ArrayVec::<_, MAX_OUTPUTS>::new();
        for ((b, dims), data) in self.outputs.iter().zip(&out_dims).zip(outputs) {
            z.push(RawStridedMut::new(data, dims, &b.strides, b.offset).map_err(text)?);
        }
        let runs: ArrayVec<&RunIndex, 1> = runs.into_iter().collect();
        if add {
            self.plan
                .execute_acc(&mut z, &a, &indexes, &runs, scratch, exec)
        } else {
            self.plan
                .execute_into(&mut z, &a, &indexes, &runs, scratch, exec)
        }
        .map_err(text)
    }
}

/// Edge and node tensors of one frame, in the model's own order.
#[derive(Clone, Copy)]
pub struct Inputs<'a, T> {
    /// The generation of the topology the edge data were computed for.
    pub generation: u64,
    pub x: &'a [T],
    pub y: &'a [T],
    /// One row per radial row of the topology.
    pub w: &'a [T],
    pub w_slope: &'a [T],
}

/// Cotangents; `bar_x` is in the model's own order.
pub struct Cotangents<'a, T> {
    pub bar_x: &'a mut [T],
    pub bar_y: &'a mut [T],
    pub bar_r: &'a mut [T],
}

/// Grown on demand, never shrunk.
#[derive(Clone, Debug, Default)]
pub struct Workspace<T> {
    pub scratch: Vec<T>,
    pub x: Vec<T>,
    pub bar_x: Vec<T>,
    pub bar_w: Vec<T>,
    /// Times a buffer had to grow, and the bytes added.
    pub growths: u64,
    pub grown_bytes: u64,
}

impl<T: Num> Workspace<T> {
    fn bytes(&self) -> usize {
        [&self.scratch, &self.x, &self.bar_x, &self.bar_w]
            .iter()
            .map(|v| v.len() * T::SIZE)
            .sum()
    }
}

/// At least `len` elements; counts an increase.
pub fn grow<T: Num>(v: &mut Vec<T>, len: usize, growths: &mut u64, bytes: &mut u64) {
    if v.len() < len {
        *growths += 1;
        *bytes += ((len - v.len()) * T::SIZE) as u64;
        v.resize(len, T::default());
    }
}

/// Forward and reverse for one choice of layouts.
pub struct Conv<T> {
    pub shape: Shape,
    pub form: Form,
    pub x: XForm,
    pub slope: Slope,
    w_width: usize,
    forward: Program<T>,
    reverse: Program<T>,
}

impl<T: Num> Conv<T> {
    pub fn new(
        paths: &[CouplingPath],
        channels: usize,
        form: Form,
        x: XForm,
        slope: Slope,
    ) -> Result<Self> {
        let (shape, c) = (Shape::new(paths, channels)?, channels);
        let model = paths
            .iter()
            .all(|p| (p.x_base, p.x_dim) == (0, 1) || (p.x_base, p.x_dim) == (c, 3));
        require(model, || {
            "the sender features are not C scalars and C vectors".into()
        })?;
        let lane = c as isize;
        let node = 4 * lane;
        let buffer = |segments, lanes, strides, offset, mode| Buffer {
            extents: [segments, lanes],
            strides,
            offset,
            mode,
        };
        let x_in = match x {
            XForm::View => vec![
                buffer(1, c, [node, 1, 1], 0, Mode::Sender),
                buffer(3, c, [node, 1, 3], lane, Mode::Sender),
            ],
            XForm::Packed => vec![buffer(4, c, [node, lane, 1], 0, Mode::Sender)],
        };
        let m_all = |mode| match form {
            Form::Major | Form::Order => {
                vec![buffer(
                    shape.segments,
                    c,
                    [shape.width() as isize, lane, 1],
                    0,
                    mode,
                )]
            }
            Form::Split => shape
                .groups
                .iter()
                .map(|g| {
                    buffer(
                        g.dim * g.mult,
                        c,
                        [(g.dim * g.mult * c) as isize, lane, 1],
                        0,
                        mode,
                    )
                })
                .collect(),
        };
        let weights = paths
            .iter()
            .map(|p| p.w_base / c)
            .max()
            .map_or(0, |k| k + 1);
        let w = buffer(weights, c, [(weights * c) as isize, lane, 1], 0, Mode::Row);
        let y = buffer(16, 1, [16, 1, 1], 0, Mode::Edge);

        // (x buffer, x segment), (m buffer, m segment), y, w, coefficient;
        // sorted so that an operation is one range.
        let mut all = Vec::new();
        for p in paths {
            let b = shape
                .blocks
                .iter()
                .find(|b| b.base == p.out_base)
                .expect("from the paths");
            for &(i, j, k, v) in &p.cg {
                let x_at = match x {
                    XForm::View => (u32::from(p.x_dim == 3), i as u32),
                    XForm::Packed => (0, (p.x_base / c + i) as u32),
                };
                let group = if form == Form::Split {
                    b.group as u32
                } else {
                    0
                };
                let m_at = (group, shape.segment(form, b, k) as u32);
                let (j, k) = ((p.y_base + j) as u32, (p.w_base / c) as u32);
                all.push((x_at, m_at, j, k, v * p.path_weight));
            }
        }
        all.sort_by_key(|t| (t.1 .0, t.0 .0));
        let terms = |f: &dyn Fn(&_) -> Term| all.iter().map(f).collect::<Vec<Term>>();
        type Entry = ((u32, u32), (u32, u32), u32, u32, f64);

        // Inputs y, w, x.., then the outputs m..
        let nx = x_in.len() as u32;
        let inputs: Vec<Buffer> = [y, w].into_iter().chain(x_in.clone()).collect();
        let first = 2 + nx;
        let forward = terms(&|&(x, m, j, k, v): &Entry| {
            ([0, 2 + x.0, 1, first + m.0, 0], [j, x.1, k, m.1, 0], v)
        });
        let forward = Program::compile(inputs.clone(), m_all(Mode::Scatter), &[(4, forward)])?;

        // Inputs y, w, x.., bar_m.., [dw/dr]; outputs bar_x.., bar_y, bar_w or bar_r.
        let mut inputs = inputs;
        inputs.extend(m_all(Mode::Receiver));
        let slope_at = inputs.len() as u32;
        if slope == Slope::Distance {
            inputs.push(w);
        }
        let out = inputs.len() as u32;
        // Two outputs cannot borrow one buffer, so the view form writes the
        // scalars and the vectors into their own compact parts.
        let mut outputs = match x {
            XForm::View => vec![
                buffer(1, c, [lane, 1, 1], 0, Mode::Scatter),
                buffer(3, c, [3 * lane, 1, 3], 0, Mode::Scatter),
            ],
            XForm::Packed => vec![buffer(4, c, [node, lane, 1], 0, Mode::Scatter)],
        };
        outputs.push(y);
        outputs.push(match slope {
            Slope::Weights => Buffer {
                mode: Mode::Edge,
                ..w
            },
            Slope::Distance => buffer(1, 1, [1, 1, 1], 0, Mode::Edge),
        });
        let bar_x = terms(&|&(x, m, j, k, v): &Entry| {
            ([0, first + m.0, 1, out + x.0, 0], [j, m.1, k, x.1, 0], v)
        });
        let bar_y = terms(&|&(x, m, j, k, v): &Entry| {
            (
                [first + m.0, 2 + x.0, 1, out + nx, 0],
                [m.1, x.1, k, j, 0],
                v,
            )
        });
        let last = match slope {
            Slope::Weights => (
                4,
                terms(&|&(x, m, j, k, v): &Entry| {
                    (
                        [0, first + m.0, 2 + x.0, out + nx + 1, 0],
                        [j, m.1, x.1, k, 0],
                        v,
                    )
                }),
            ),
            Slope::Distance => (
                5,
                terms(&|&(x, m, j, k, v): &Entry| {
                    let buffers = [0, first + m.0, 2 + x.0, slope_at, out + nx + 1];
                    (buffers, [j, m.1, x.1, k, 0], v)
                }),
            ),
        };
        let reverse = Program::compile(inputs, outputs, &[(4, bar_x), (4, bar_y), last])?;
        Ok(Self {
            shape,
            form,
            x,
            slope,
            w_width: weights * c,
            forward,
            reverse,
        })
    }

    /// Elements of temporaries a graph needs at this worker budget.
    fn reserve(&self, t: &Topology, reverse: bool, budget: usize, ws: &mut Workspace<T>) {
        let (nodes, c) = (t.nodes(), self.shape.channels);
        let program = if reverse {
            &self.reverse
        } else {
            &self.forward
        };
        let mut want = [program.plan.scratch_len(budget, t.len()), 0, 0, 0];
        if self.x == XForm::Packed {
            want[1] = 4 * c * nodes;
        }
        if reverse {
            want[2] = 4 * c * nodes;
            if self.slope == Slope::Weights {
                want[3] = t.len() * self.w_width;
            }
        }
        let (n, b) = (&mut ws.growths, &mut ws.grown_bytes);
        for (v, len) in [&mut ws.scratch, &mut ws.x, &mut ws.bar_x, &mut ws.bar_w]
            .into_iter()
            .zip(want)
        {
            grow(v, len, n, b);
        }
    }

    fn check(&self, t: &Topology, f: &Inputs<T>) -> Result<()> {
        t.require_generation(f.generation)?;
        let rows = t.first().len() * self.w_width;
        let fits = f.x.len() == t.nodes() * 4 * self.shape.channels
            && f.y.len() == t.len() * 16
            && f.w.len() == rows
            && f.w_slope.len() == rows;
        require(fits, || "the tensors do not fit the graph".into())
    }

    /// `m` in this convolution's form; with `add` its old value is kept.
    pub fn forward(
        &self,
        t: &Topology,
        f: &Inputs<T>,
        m: &mut [T],
        add: bool,
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) -> Result<()> {
        self.check(t, f)?;
        require(m.len() == t.nodes() * self.shape.width(), || {
            "wrong length of m".into()
        })?;
        self.reserve(t, false, exec.budget().get(), ws);
        let mut inputs = ArrayVec::<&[T], MAX_INPUTS>::new();
        inputs.extend([f.y, f.w]);
        self.x_inputs(f.x, &mut ws.x, &mut inputs, exec.reborrow());
        let outputs = self.m_parts(m, t.nodes());
        let runs = Some(t.receivers());
        self.forward
            .run(t.into(), runs, &inputs, outputs, add, &mut ws.scratch, exec)
    }

    /// Overwrites every cotangent.
    pub fn reverse(
        &self,
        t: &Topology,
        f: &Inputs<T>,
        bar_m: &[T],
        out: Cotangents<'_, T>,
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) -> Result<()> {
        self.check(t, f)?;
        let (nodes, edges, c) = (t.nodes(), t.len(), self.shape.channels);
        let fits = bar_m.len() == nodes * self.shape.width()
            && out.bar_x.len() == 4 * c * nodes
            && out.bar_y.len() == 16 * edges
            && out.bar_r.len() == edges;
        require(fits, || "wrong length of a cotangent".into())?;
        self.reserve(t, true, exec.budget().get(), ws);
        let mut inputs = ArrayVec::<&[T], MAX_INPUTS>::new();
        inputs.extend([f.y, f.w]);
        self.x_inputs(f.x, &mut ws.x, &mut inputs, exec.reborrow());
        let mut at = 0;
        for b in self
            .reverse
            .inputs
            .iter()
            .filter(|b| b.mode == Mode::Receiver)
        {
            let len = nodes * b.strides[0] as usize;
            inputs.push(&bar_m[at..at + len]);
            at += len;
        }
        let mut outputs = ArrayVec::<&mut [T], MAX_OUTPUTS>::new();
        let bar_x = &mut ws.bar_x[..4 * c * nodes];
        if self.x == XForm::View {
            let (scalars, vectors) = bar_x.split_at_mut(c * nodes);
            outputs.extend([scalars, vectors]);
        } else {
            outputs.push(bar_x);
        }
        outputs.push(out.bar_y);
        let runs = Some(t.senders());
        match self.slope {
            Slope::Distance => {
                inputs.push(f.w_slope);
                outputs.push(&mut *out.bar_r);
            }
            Slope::Weights => outputs.push(&mut ws.bar_w[..edges * self.w_width]),
        }
        let scratch = &mut ws.scratch;
        self.reverse.run(
            t.into(),
            runs,
            &inputs,
            outputs,
            false,
            scratch,
            exec.reborrow(),
        )?;
        if self.slope == Slope::Weights {
            dot_rows(
                &ws.bar_w,
                f.w_slope,
                self.w_width,
                t.row(),
                out.bar_r,
                exec.reborrow(),
            );
        }
        self.unpack_x(&ws.bar_x[..4 * c * nodes], out.bar_x, exec);
        Ok(())
    }

    fn x_inputs<'a>(
        &self,
        x: &'a [T],
        packed: &'a mut Vec<T>,
        inputs: &mut ArrayVec<&'a [T], MAX_INPUTS>,
        exec: Exec<'_>,
    ) {
        match self.x {
            XForm::View => inputs.extend([x, x]),
            XForm::Packed => {
                let c = self.shape.channels;
                let parts = Parts::new(&mut packed[..x.len()]);
                each_node(x.len() / (4 * c), exec, |node| {
                    // SAFETY: one node row per call, and every node once.
                    let to = unsafe { parts.part(4 * c * node..4 * c * (node + 1)) };
                    let from = &x[4 * c * node..4 * c * (node + 1)];
                    to[..c].copy_from_slice(&from[..c]);
                    for k in 0..3 {
                        take(&from[c + k..], 3, &mut to[(k + 1) * c..(k + 2) * c]);
                    }
                });
                inputs.push(&packed[..x.len()]);
            }
        }
    }

    fn unpack_x(&self, from: &[T], to: &mut [T], exec: Exec<'_>) {
        let c = self.shape.channels;
        let nodes = to.len() / (4 * c);
        let parts = Parts::new(to);
        each_node(nodes, exec, |node| {
            // SAFETY: one node row per call, and every node once.
            let to = unsafe { parts.part(4 * c * node..4 * c * (node + 1)) };
            if self.x == XForm::View {
                to[..c].copy_from_slice(&from[c * node..c * (node + 1)]);
                let at = c * nodes + 3 * c * node;
                to[c..].copy_from_slice(&from[at..at + 3 * c]);
            } else {
                let from = &from[4 * c * node..4 * c * (node + 1)];
                to[..c].copy_from_slice(&from[..c]);
                for k in 0..3 {
                    put(&from[(k + 1) * c..(k + 2) * c], 3, &mut to[c + k..]);
                }
            }
        });
    }

    fn m_parts<'a>(&self, m: &'a mut [T], nodes: usize) -> ArrayVec<&'a mut [T], MAX_OUTPUTS> {
        let (mut rest, mut parts) = (m, ArrayVec::new());
        for b in &self.forward.outputs {
            let (part, tail) = rest.split_at_mut(nodes * b.strides[0] as usize);
            parts.push(part);
            rest = tail;
        }
        parts
    }

    pub fn workspace_bytes(ws: &Workspace<T>) -> usize {
        ws.bytes()
    }
}

/// `bar_r[e] = bar_w[e] . dw/dr[row[e]]`.
fn dot_rows<T: Num>(
    bar_w: &[T],
    slope: &[T],
    width: usize,
    row: &[i32],
    bar_r: &mut [T],
    exec: Exec<'_>,
) {
    let parts = Parts::new(bar_r);
    exec.for_ranges(row.len(), NonZeroUsize::MIN.saturating_add(63), |range| {
        // SAFETY: the ranges are disjoint.
        let out = unsafe { parts.part(range.clone()) };
        for (out, e) in out.iter_mut().zip(range) {
            let r = row[e] as usize;
            *out = mace_ef::replay::dot(
                &bar_w[e * width..(e + 1) * width],
                &slope[r * width..(r + 1) * width],
            );
        }
    });
}
