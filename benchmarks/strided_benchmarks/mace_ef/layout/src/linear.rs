//! The projection after the convolution: one matrix product per degree.
//!
//! ```text
//! h[node, k, c'] = sum_{b, c} m[node, b, k, c] * W_l[(b, c), c']
//! bar_m          = bar_h * W_l^T
//! ```
//!
//! `h` and `bar_h` are in the model's order `[l][channel][component]`. Every
//! method multiplies by the same row-major `W_l` and writes the same `h`; they
//! differ in what they copy in between:
//!
//! | method | copies |
//! | --- | --- |
//! | [`Method::Model`] | `m` to the model's order, tiles of it to dense, dense to `h` |
//! | [`Method::View`] | none; strided views go to the contraction library |
//! | [`Method::Materialize`] | all of `m` to dense, all of `h` from dense |
//! | [`Method::Tile`] | a tile of nodes to dense and back, next to its product |
//! | [`Method::Grouped`] | `h` from dense; `m` is dense already ([`Form::Split`]) |
//!
//! [`Method::Tile`] on [`Form::Split`] copies only its tile of `h`.

use crate::conv::grow;
use crate::pack::{put, put_add, take, Form, Shape};
use crate::{text, Num, Parts, Result};
use cpueinsum::t4a_desc::gemm::{GemmBatch, GemmJob, GemmOps, Trans};
use cpueinsum::t4a_desc::ScalarKind;
use cpueinsum::tcontract::api::{CSpec, DType, Labels, LayoutSpec, Op, OperandSpec, Problem};
use cpueinsum::tcontract::PlanConfig;
use cpueinsum::SliceAccumulationSource as Source;
use cpueinsum::{ArenaProvider, BatchPolicy, BinaryPlan, GroupedOptions, GroupedPlan};
use mace_ef::fixture::require;
use strided_basic::Exec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    Model,
    View,
    Materialize,
    Tile,
    Grouped,
}

/// Nodes of a tile.
pub const TILE: usize = 32;

/// What one call copied between layouts, and its useful arithmetic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Traffic {
    /// Bytes written by explicit conversions of the message side.
    pub m_bytes: usize,
    /// The same for the projected side.
    pub h_bytes: usize,
    pub multiply_adds: usize,
}

/// Temporaries of the projection.
#[derive(Debug, Default)]
pub struct Workspace<T> {
    dense_m: Vec<T>,
    dense_h: Vec<T>,
    pub growths: u64,
    pub grown_bytes: u64,
    pub arena: ArenaProvider,
}

impl<T: Num> Workspace<T> {
    pub fn bytes(&self) -> usize {
        (self.dense_m.len() + self.dense_h.len()) * T::SIZE + self.arena.retained_bytes()
    }
}

/// Forward and reverse plan of one matrix shape.
struct Pair<T: cpueinsum::Scalar> {
    forward: BinaryPlan<T>,
    reverse: BinaryPlan<T>,
}

/// Prepared for one node count.
pub struct Linear<T: cpueinsum::Scalar> {
    shape: Shape,
    form: Form,
    method: Method,
    nodes: usize,
    /// Per degree: a full tile (or the whole graph), then the rest.
    plans: Vec<[Option<Pair<T>>; 2]>,
    grouped: Option<[GroupedPlan<T>; 2]>,
}

pub fn dtype<T: Num>() -> (DType, ScalarKind) {
    if T::SIZE == 4 {
        (DType::F32, ScalarKind::F32)
    } else {
        (DType::F64, ScalarKind::F64)
    }
}

/// A plan of `d = a * b` or `d += a * b` from `(extents, strides)` and labels.
pub fn binary<T: Num>(
    a: (&[usize], &[isize], &[i64]),
    b: (&[usize], &[isize], &[i64]),
    d: (&[usize], &[isize], &[i64]),
) -> Result<BinaryPlan<T>> {
    let spec = |v: (&[usize], &[isize], &[i64])| {
        LayoutSpec::new(v.0, v.1, 0)
            .map(OperandSpec::new)
            .map_err(text)
    };
    let labels = Labels::new(a.2, b.2, d.2);
    let (x, y, z) = (spec(a)?, spec(b)?, spec(d)?);
    let problem = Problem::from_labels(
        dtype::<T>().0,
        x,
        y,
        CSpec::Output(Op::Identity),
        z,
        &labels,
    );
    BinaryPlan::new(&problem.map_err(text)?, &PlanConfig::default()).map_err(text)
}

/// Lend a worker token and a reusable arena to the contraction library.
pub fn lend<'a>(exec: Exec<'a>, arena: &'a ArenaProvider) -> cpueinsum::Exec<'a> {
    cpueinsum::Exec::from_token(exec, Some(arena), BatchPolicy::default())
}

impl<T: Num> Linear<T> {
    /// # Errors
    ///
    /// A method that cannot read `form`, or a plan the library rejects.
    pub fn new(shape: &Shape, form: Form, method: Method, nodes: usize) -> Result<Self> {
        let fits = match method {
            Method::Model | Method::Materialize => form == Form::Major,
            Method::Grouped => form == Form::Split,
            Method::View | Method::Tile => true,
        };
        require(fits, || format!("{method:?} does not read {form:?}"))?;
        let c = shape.channels;
        let mut plans = Vec::new();
        for g in &shape.groups {
            let (k, s) = (g.mult * c, |v: usize| v as isize);
            plans.push(match method {
                Method::View if nodes > 0 => {
                    let width = if form == Form::Split {
                        g.dim * k
                    } else {
                        shape.width()
                    };
                    let (b, row) = match form {
                        Form::Major => (g.dim * c, c),
                        Form::Order | Form::Split => (c, k),
                    };
                    let w = ([g.mult, c, c], [s(c * c), s(c), 1], [0, 1, 2]);
                    let m = (
                        [g.mult, c, nodes, g.dim],
                        [s(b), 1, s(width), s(row)],
                        [0, 1, 3, 4],
                    );
                    let h_width = shape.groups.iter().map(|g| g.dim * c).sum::<usize>();
                    let h = ([c, nodes, g.dim], [s(g.dim), s(h_width), 1], [2, 3, 4]);
                    let (w, m, h) = (
                        (&w.0[..], &w.1[..], &w.2[..]),
                        (&m.0[..], &m.1[..], &m.2[..]),
                        (&h.0[..], &h.1[..], &h.2[..]),
                    );
                    [
                        Some(Pair {
                            forward: binary(w, m, h)?,
                            reverse: binary(w, h, m)?,
                        }),
                        None,
                    ]
                }
                Method::Model | Method::Tile => {
                    let plan = |nodes: usize| -> Result<Option<Pair<T>>> {
                        if nodes == 0 {
                            return Ok(None);
                        }
                        let rows = nodes * g.dim;
                        let w = (&[c, k][..], &[1, s(c)][..], &[1i64, 0][..]);
                        let m = (&[k, rows][..], &[1, s(k)][..], &[0i64, 2][..]);
                        let h = (&[c, rows][..], &[1, s(c)][..], &[1i64, 2][..]);
                        Ok(Some(Pair {
                            forward: binary(w, m, h)?,
                            reverse: binary(w, h, m)?,
                        }))
                    };
                    [
                        plan(TILE.min(nodes))?,
                        plan(if nodes > TILE { nodes % TILE } else { 0 })?,
                    ]
                }
                _ => [None, None],
            });
        }
        let dense = matches!(method, Method::Materialize | Method::Grouped);
        let grouped = dense.then(|| Self::grouped(shape, nodes)).transpose()?;
        Ok(Self {
            shape: shape.clone(),
            form,
            method,
            nodes,
            plans,
            grouped,
        })
    }

    /// One job per degree on dense operands.
    fn grouped(shape: &Shape, nodes: usize) -> Result<[GroupedPlan<T>; 2]> {
        let c = shape.channels;
        let plan = |ops: GemmOps, reverse: bool| {
            let mut at = [0, 0, 0];
            let mut jobs = Vec::new();
            for g in &shape.groups {
                let (k, rows) = (g.mult * c, nodes * g.dim);
                let (m, k_in) = if reverse { (k, c) } else { (c, k) };
                let offsets = if reverse { [at[0], at[2], at[1]] } else { at };
                jobs.push(GemmJob::compact(ops, offsets, m, rows, k_in));
                at = [at[0] + k * c, at[1] + k * rows, at[2] + c * rows];
            }
            let batch = GemmBatch::new(dtype::<T>().1, ops, jobs).map_err(text)?;
            GroupedPlan::from_gemm_batch(batch, &PlanConfig::default(), GroupedOptions::default())
                .map_err(text)
        };
        let ops = |a| GemmOps { a, b: Trans::N };
        Ok([plan(ops(Trans::N), false)?, plan(ops(Trans::T), true)?])
    }

    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Elements of all `W_l`, row-major and one after the other.
    pub fn weights(shape: &Shape) -> usize {
        shape
            .groups
            .iter()
            .map(|g| g.mult * shape.channels * shape.channels)
            .sum()
    }

    /// Width of a node of `h`.
    pub fn h_width(shape: &Shape) -> usize {
        shape.groups.iter().map(|g| g.dim * shape.channels).sum()
    }

    fn lengths(&self, m: usize, w: usize, h: usize) -> Result<()> {
        let fits = m == self.nodes * self.shape.width()
            && w == Self::weights(&self.shape)
            && h == self.nodes * Self::h_width(&self.shape);
        require(fits, || "wrong buffer length in the projection".into())
    }

    /// Conversions and arithmetic of one direction.
    pub fn traffic(&self) -> Traffic {
        let c = self.shape.channels;
        let m = self.nodes * self.shape.width() * T::SIZE;
        let h = self.nodes * Self::h_width(&self.shape) * T::SIZE;
        let macs = |g: &crate::pack::Group| g.dim * g.mult * c * c * self.nodes;
        Traffic {
            m_bytes: match (self.method, self.form) {
                (Method::Model, _) => 2 * m,
                (Method::View | Method::Grouped, _) | (Method::Tile, Form::Split) => 0,
                _ => m,
            },
            h_bytes: if self.method == Method::View { 0 } else { h },
            multiply_adds: self.shape.groups.iter().map(macs).sum(),
        }
    }

    /// `h = m W`, or `h += m W` with `add`.
    pub fn forward(
        &self,
        m: &[T],
        w: &[T],
        h: &mut [T],
        add: bool,
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) -> Result<()> {
        self.lengths(m.len(), w.len(), h.len())?;
        if self.nodes == 0 {
            return Ok(());
        }
        let (one, zero) = (T::from_f64(1.0), T::default());
        match self.method {
            Method::View => {
                let (mut exec, beta) = (lend(exec, &ws.arena), if add { one } else { zero });
                let (mut w_at, mut h_at) = (0, 0);
                for (g, plans) in self.shape.groups.iter().zip(&self.plans) {
                    let source = if add { Source::Output } else { Source::Absent };
                    let plan = &plans[0].as_ref().expect("prepared").forward;
                    let (a, b) = ((w, w_at as isize), (m, self.view_offset(g)));
                    plan.execute_slices_accum(&mut exec, one, a, b, beta, source, (h, h_at))
                        .map_err(text)?;
                    w_at += g.mult * self.shape.channels.pow(2);
                    h_at += (g.dim * self.shape.channels) as isize;
                }
                Ok(())
            }
            Method::Materialize | Method::Grouped => {
                grow(
                    &mut ws.dense_h,
                    h.len(),
                    &mut ws.growths,
                    &mut ws.grown_bytes,
                );
                let m = if self.method == Method::Materialize {
                    grow(
                        &mut ws.dense_m,
                        m.len(),
                        &mut ws.growths,
                        &mut ws.grown_bytes,
                    );
                    let dense = Parts::new(&mut ws.dense_m[..m.len()]);
                    self.each_row(0..self.nodes, self.nodes, exec.reborrow(), |from, to| {
                        // SAFETY: `each_row` visits every channel row once.
                        unsafe { dense.part(to..to + self.shape.channels) }
                            .copy_from_slice(&m[from..from + self.shape.channels]);
                    });
                    &ws.dense_m[..m.len()]
                } else {
                    m
                };
                let dense = &mut ws.dense_h[..h.len()];
                let plan = &self.grouped.as_ref().expect("prepared")[0];
                plan.execute_into(&mut lend(exec.reborrow(), &ws.arena), one, w, m, dense)
                    .map_err(text)?;
                let h = Parts::new(h);
                let width = Self::h_width(&self.shape);
                crate::pack::each_node(self.nodes, exec, |node| {
                    // SAFETY: one node row per call, and every node once.
                    let h = unsafe { h.part(node * width..(node + 1) * width) };
                    self.h_from_dense(dense, self.nodes, node, h, add);
                });
                Ok(())
            }
            Method::Model => {
                // The other library's consumer wants the model's order.
                grow(
                    &mut ws.dense_h,
                    m.len(),
                    &mut ws.growths,
                    &mut ws.grown_bytes,
                );
                let native = &mut ws.dense_h[..m.len()];
                self.shape.unpack(self.form, m, native, exec.reborrow());
                self.tiles_forward(
                    native,
                    true,
                    w,
                    h,
                    add,
                    &mut ws.dense_m,
                    &ws.arena,
                    exec,
                    (&mut ws.growths, &mut ws.grown_bytes),
                )
            }
            Method::Tile => self.tiles_forward(
                m,
                false,
                w,
                h,
                add,
                &mut ws.dense_m,
                &ws.arena,
                exec,
                (&mut ws.growths, &mut ws.grown_bytes),
            ),
        }
    }

    /// `bar_m = bar_h W^T`, overwriting `bar_m`.
    pub fn reverse(
        &self,
        bar_h: &[T],
        w: &[T],
        bar_m: &mut [T],
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) -> Result<()> {
        self.lengths(bar_m.len(), w.len(), bar_h.len())?;
        if self.nodes == 0 {
            return Ok(());
        }
        let (one, zero, c) = (T::from_f64(1.0), T::default(), self.shape.channels);
        match self.method {
            Method::View => {
                let mut exec = lend(exec, &ws.arena);
                let (mut w_at, mut h_at) = (0, 0);
                for (g, plans) in self.shape.groups.iter().zip(&self.plans) {
                    let plan = &plans[0].as_ref().expect("prepared").reverse;
                    let (a, b) = ((w, w_at as isize), (bar_h, h_at));
                    let d = (&mut *bar_m, self.view_offset(g));
                    plan.execute_slices_accum(&mut exec, one, a, b, zero, Source::Absent, d)
                        .map_err(text)?;
                    w_at += g.mult * c * c;
                    h_at += (g.dim * c) as isize;
                }
                Ok(())
            }
            Method::Materialize | Method::Grouped => {
                grow(
                    &mut ws.dense_h,
                    bar_h.len(),
                    &mut ws.growths,
                    &mut ws.grown_bytes,
                );
                let width = Self::h_width(&self.shape);
                let dense = Parts::new(&mut ws.dense_h[..bar_h.len()]);
                crate::pack::each_node(self.nodes, exec.reborrow(), |node| {
                    let from = &bar_h[node * width..(node + 1) * width];
                    self.h_to_dense(from, self.nodes, node, |at| {
                        // SAFETY: a channel row belongs to one node.
                        unsafe { dense.part(at..at + c) }
                    });
                });
                let plan = &self.grouped.as_ref().expect("prepared")[1];
                let b = &ws.dense_h[..bar_h.len()];
                if self.method == Method::Grouped {
                    plan.execute_into(&mut lend(exec, &ws.arena), one, w, b, bar_m)
                        .map_err(text)?;
                    return Ok(());
                }
                grow(
                    &mut ws.dense_m,
                    bar_m.len(),
                    &mut ws.growths,
                    &mut ws.grown_bytes,
                );
                let dense = &mut ws.dense_m[..bar_m.len()];
                plan.execute_into(&mut lend(exec.reborrow(), &ws.arena), one, w, b, dense)
                    .map_err(text)?;
                let out = Parts::new(bar_m);
                self.each_row(0..self.nodes, self.nodes, exec, |to, from| {
                    // SAFETY: `each_row` visits every channel row once.
                    unsafe { out.part(to..to + c) }.copy_from_slice(&dense[from..from + c]);
                });
                Ok(())
            }
            Method::Model => {
                grow(
                    &mut ws.dense_h,
                    bar_m.len(),
                    &mut ws.growths,
                    &mut ws.grown_bytes,
                );
                let native = &mut ws.dense_h[..bar_m.len()];
                self.tiles_reverse(
                    bar_h,
                    w,
                    native,
                    true,
                    &mut ws.dense_m,
                    &ws.arena,
                    exec.reborrow(),
                    (&mut ws.growths, &mut ws.grown_bytes),
                )?;
                self.shape.pack(self.form, native, bar_m, exec);
                Ok(())
            }
            Method::Tile => self.tiles_reverse(
                bar_h,
                w,
                bar_m,
                false,
                &mut ws.dense_m,
                &ws.arena,
                exec,
                (&mut ws.growths, &mut ws.grown_bytes),
            ),
        }
    }

    /// First element of a degree's view of `m`.
    fn view_offset(&self, g: &crate::pack::Group) -> isize {
        let nodes = if self.form == Form::Split {
            self.nodes
        } else {
            1
        };
        (g.first * self.shape.channels * nodes) as isize
    }

    /// Start of the channel row `(row, slot)` of a dense operand for `nodes`
    /// nodes, degrees one after the other.
    fn dense_at(&self, nodes: usize, g: &crate::pack::Group, row: usize, slot: usize) -> usize {
        (nodes * g.first + row * g.mult + slot) * self.shape.channels
    }

    /// `(element in this form, element in dense)` of every channel row.
    fn each_row(
        &self,
        range: std::ops::Range<usize>,
        nodes: usize,
        exec: Exec<'_>,
        f: impl Fn(usize, usize) + Sync,
    ) {
        let first = range.start;
        crate::pack::each_node(range.len(), exec, |local| {
            for b in &self.shape.blocks {
                let g = &self.shape.groups[b.group];
                for k in 0..b.dim {
                    let from = self
                        .shape
                        .address(self.form, self.nodes, first + local, b, k);
                    f(from, self.dense_at(nodes, g, local * g.dim + k, b.slot));
                }
            }
        });
    }

    fn h_from_dense(&self, dense: &[T], nodes: usize, node: usize, h: &mut [T], add: bool) {
        let (c, mut at, mut start) = (self.shape.channels, 0, 0);
        for g in &self.shape.groups {
            for k in 0..g.dim {
                let row = &dense[start + (node * g.dim + k) * c..][..c];
                let to = &mut h[at + k..at + g.dim * c];
                if add {
                    put_add(row, g.dim, to);
                } else {
                    put(row, g.dim, to);
                }
            }
            at += g.dim * c;
            start += nodes * g.dim * c;
        }
    }

    fn h_to_dense<'a>(&self, h: &[T], nodes: usize, node: usize, row: impl Fn(usize) -> &'a mut [T])
    where
        T: 'a,
    {
        let (c, mut at, mut start) = (self.shape.channels, 0, 0);
        for g in &self.shape.groups {
            for k in 0..g.dim {
                take(&h[at + k..], g.dim, row(start + (node * g.dim + k) * c));
            }
            at += g.dim * c;
            start += nodes * g.dim * c;
        }
    }

    /// Room for one dense tile of `m` and of `h` per task.
    fn tile_room(&self) -> usize {
        TILE * (self.shape.width() + Self::h_width(&self.shape))
    }

    /// Run `f(first node, nodes, tile scratch, token)` for every tile.
    fn each_tile(
        &self,
        scratch: &mut Vec<T>,
        exec: Exec<'_>,
        growth: (&mut u64, &mut u64),
        f: impl Fn(usize, usize, &mut [T], Exec<'_>) -> Result<()> + Sync,
    ) -> Result<()> {
        let tiles = self.nodes.div_ceil(TILE);
        let tasks = exec.budget().get().min(tiles);
        grow(scratch, tasks * self.tile_room(), growth.0, growth.1);
        let scratch = Parts::new(scratch);
        let failed = std::sync::Mutex::new(None);
        // One worker per task: the inner products are small.
        exec.fork(tasks, |task, _| {
            let room = self.tile_room();
            // SAFETY: one region per task.
            let scratch = unsafe { scratch.part(task * room..(task + 1) * room) };
            for tile in tiles * task / tasks..tiles * (task + 1) / tasks {
                let first = tile * TILE;
                let nodes = TILE.min(self.nodes - first);
                if let Err(e) = f(first, nodes, scratch, Exec::serial()) {
                    *failed.lock().expect("no panic while held") = Some(e);
                }
            }
        });
        failed
            .into_inner()
            .expect("no panic while held")
            .map_or(Ok(()), Err)
    }

    /// The plan of a tile with `nodes` nodes.
    fn tile_plan(&self, degree: usize, nodes: usize) -> &Pair<T> {
        let full = nodes == TILE.min(self.nodes);
        self.plans[degree][usize::from(!full)]
            .as_ref()
            .expect("prepared")
    }

    #[allow(clippy::too_many_arguments)]
    fn tiles_forward(
        &self,
        m: &[T],
        model_order: bool,
        w: &[T],
        h: &mut [T],
        add: bool,
        scratch: &mut Vec<T>,
        arena: &ArenaProvider,
        exec: Exec<'_>,
        growth: (&mut u64, &mut u64),
    ) -> Result<()> {
        let (c, width) = (self.shape.channels, Self::h_width(&self.shape));
        let out = Parts::new(h);
        self.each_tile(scratch, exec, growth, |first, nodes, scratch, exec| {
            let (dense_m, dense_h) = scratch.split_at_mut(TILE * self.shape.width());
            let direct = self.form == Form::Split && !model_order;
            if !direct {
                self.tile_m(first, nodes, model_order, |from, step, at| {
                    take(&m[from..], step, &mut dense_m[at..at + c]);
                });
            }
            let mut exec = lend(exec, arena);
            let (mut w_at, mut h_at) = (0, 0);
            for (l, g) in self.shape.groups.iter().enumerate() {
                let (k, rows) = (g.mult * c, nodes * g.dim);
                let b = if direct {
                    &m[(self.nodes * g.first + first * g.dim * g.mult) * c..][..k * rows]
                } else {
                    &dense_m[nodes * g.first * c..][..k * rows]
                };
                let plan = &self.tile_plan(l, nodes).forward;
                let a = (&w[w_at..w_at + k * c], 0);
                let d = (&mut dense_h[h_at..h_at + c * rows], 0);
                let one = T::from_f64(1.0);
                plan.execute_slices(&mut exec, one, a, (b, 0), d)
                    .map_err(text)?;
                w_at += k * c;
                h_at += c * rows;
            }
            for local in 0..nodes {
                let node = first + local;
                // SAFETY: every node belongs to one tile.
                let h = unsafe { out.part(node * width..(node + 1) * width) };
                self.h_from_dense(dense_h, nodes, local, h, add);
            }
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn tiles_reverse(
        &self,
        bar_h: &[T],
        w: &[T],
        bar_m: &mut [T],
        model_order: bool,
        scratch: &mut Vec<T>,
        arena: &ArenaProvider,
        exec: Exec<'_>,
        growth: (&mut u64, &mut u64),
    ) -> Result<()> {
        let (c, width) = (self.shape.channels, Self::h_width(&self.shape));
        let out = Parts::new(bar_m);
        self.each_tile(scratch, exec, growth, |first, nodes, scratch, exec| {
            let (dense_m, dense_h) = scratch.split_at_mut(TILE * self.shape.width());
            {
                let dense = Parts::new(&mut *dense_h);
                for local in 0..nodes {
                    let node = first + local;
                    self.h_to_dense(
                        &bar_h[node * width..(node + 1) * width],
                        nodes,
                        local,
                        |at| {
                            // SAFETY: one channel row at a time.
                            unsafe { dense.part(at..at + c) }
                        },
                    );
                }
            }
            let direct = self.form == Form::Split && !model_order;
            let mut exec = lend(exec, arena);
            let (mut w_at, mut h_at) = (0, 0);
            for (l, g) in self.shape.groups.iter().enumerate() {
                let (k, rows) = (g.mult * c, nodes * g.dim);
                let d = if direct {
                    let at = (self.nodes * g.first + first * g.dim * g.mult) * c;
                    // SAFETY: the rows of this tile's nodes.
                    unsafe { out.part(at..at + k * rows) }
                } else {
                    &mut dense_m[nodes * g.first * c..][..k * rows]
                };
                let plan = &self.tile_plan(l, nodes).reverse;
                let a = (&w[w_at..w_at + k * c], 0);
                let b = (&dense_h[h_at..h_at + c * rows], 0);
                plan.execute_slices(&mut exec, T::from_f64(1.0), a, b, (d, 0))
                    .map_err(text)?;
                w_at += k * c;
                h_at += c * rows;
            }
            if !direct {
                self.tile_m(first, nodes, model_order, |to, step, at| {
                    // SAFETY: elements of this tile's nodes; `put` writes only
                    // the channels of one component of one block.
                    let to = unsafe { out.part(to..to + step * (c - 1) + 1) };
                    put(&dense_m[at..at + c], step, to);
                });
            }
            Ok(())
        })
    }

    /// `(first element, channel step, element in the dense tile)` of every
    /// channel row of a tile, in the model's order or in this form.
    fn tile_m(
        &self,
        first: usize,
        nodes: usize,
        model_order: bool,
        mut f: impl FnMut(usize, usize, usize),
    ) {
        for local in 0..nodes {
            for b in &self.shape.blocks {
                let g = &self.shape.groups[b.group];
                for k in 0..b.dim {
                    let node = first + local;
                    let (at, step) = if model_order {
                        (node * self.shape.width() + b.base + k, b.dim)
                    } else {
                        (self.shape.address(self.form, self.nodes, node, b, k), 1)
                    };
                    f(at, step, self.dense_at(nodes, g, local * g.dim + k, b.slot));
                }
            }
        }
    }
}

/// The definition as loops over the model's order, in f64.
pub fn reference<T: Num>(shape: &Shape, m: &[T], w: &[T], h: &mut [f64]) {
    each_term(shape, m.len() / shape.width(), |m_at, w_at, h_at| {
        h[h_at] += m[m_at].to_f64() * w[w_at].to_f64();
    });
}

/// The transpose as loops over the model's order, in f64.
pub fn reference_reverse<T: Num>(shape: &Shape, bar_h: &[T], w: &[T], bar_m: &mut [f64]) {
    each_term(shape, bar_m.len() / shape.width(), |m_at, w_at, h_at| {
        bar_m[m_at] += bar_h[h_at].to_f64() * w[w_at].to_f64();
    });
}

fn each_term(shape: &Shape, nodes: usize, mut f: impl FnMut(usize, usize, usize)) {
    let c = shape.channels;
    let h_width: usize = shape.groups.iter().map(|g| g.dim * c).sum();
    for node in 0..nodes {
        for b in &shape.blocks {
            let before = &shape.groups[..b.group];
            let w0: usize = before.iter().map(|g| g.mult * c * c).sum();
            let h0: usize = before.iter().map(|g| g.dim * c).sum();
            for (i, j, k) in (0..c * c * b.dim).map(|n| (n / c / b.dim, n / b.dim % c, n % b.dim)) {
                f(
                    node * shape.width() + b.base + i * b.dim + k,
                    w0 + (b.slot * c + i) * c + j,
                    node * h_width + h0 + j * b.dim + k,
                );
            }
        }
    }
}
