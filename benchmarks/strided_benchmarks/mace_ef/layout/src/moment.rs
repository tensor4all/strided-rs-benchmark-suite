//! The products of the first interaction: one per receiver and sender species.
//!
//! ```text
//! phi[g, m, f] = sum_{e in g} y[e, m] * h[row[e], f]      m < 16, f < 64
//! bar_h[e, f]  = sum_m bar_phi[g(e), m, f] * y[e, m]
//! bar_y[e, m]  = sum_f bar_phi[g(e), m, f] * h[row[e], f]
//! ```
//!
//! The inner extent of the forward product is the number `d` of edges of the
//! group, which may be zero. An overwriting call clears such a group, an
//! accumulating call leaves it alone; no product is issued for it.
//!
//! `y`, `bar_y` and `bar_h` are in edge order and `h` is a table of radial
//! rows. An engine that wants contiguous operands copies them itself, so the
//! time of a call contains its conversions.

use crate::conv::{grow, Buffer, Index, Mode, Program, Term};
use crate::linear::{binary, dtype, lend};
use crate::topology::Topology;
use crate::{text, Num, Parts, Result};
use arrayvec::ArrayVec;
use cpueinsum::t4a_desc::gemm::{GemmBatch, GemmJob, GemmOps, Trans};
use cpueinsum::tcontract::PlanConfig;
use cpueinsum::SliceAccumulationSource as Source;
use cpueinsum::{ArenaProvider, BinaryPlan, GroupedExecution, GroupedOptions, GroupedPlan};
use mace_ef::fixture::require;
use std::collections::BTreeMap;
use std::ops::Range;
use strided_basic::{Exec, RunIndex};

/// Spherical components and hidden radial features.
pub const M: usize = 16;
pub const F: usize = 64;
/// Edge counts are rounded up to a multiple of this by [`Engine::Padded`].
pub const PAD: usize = 8;

/// The edges of every product.
#[derive(Clone, Debug)]
pub struct Groups {
    pub count: usize,
    /// Group of every edge.
    pub of_edge: Vec<i32>,
    pub runs: RunIndex,
}

impl Groups {
    pub fn new(of_edge: Vec<i32>, count: usize) -> Result<Self> {
        let runs = RunIndex::from_dest(&of_edge, count).map_err(text)?;
        Ok(Self {
            count,
            of_edge,
            runs,
        })
    }

    /// The nonempty `(receiver, sender species)` pairs in that order, and the
    /// group list.
    pub fn by_species(t: &Topology, species: &[u32]) -> Result<(Self, Vec<(u32, u32)>)> {
        require(species.len() == t.nodes(), || "one species per node".into())?;
        let key = |e: usize| (t.dst()[e] as u32, species[t.src()[e] as usize]);
        let mut pairs: Vec<_> = (0..t.len()).map(key).collect();
        pairs.sort_unstable();
        pairs.dedup();
        let find = |e| pairs.binary_search(&key(e)).expect("listed above") as i32;
        let of_edge = (0..t.len()).map(find).collect();
        Ok((Self::new(of_edge, pairs.len())?, pairs))
    }

    /// `count` products of `d` edges each, edges already in group order.
    pub fn uniform(d: usize, count: usize) -> Result<Self> {
        Self::new((0..count * d).map(|e| (e / d) as i32).collect(), count)
    }

    pub fn edges(&self) -> usize {
        self.of_edge.len()
    }

    pub fn run(&self, g: usize) -> Range<usize> {
        self.runs.ptr()[g]..self.runs.ptr()[g + 1]
    }

    /// Edge ID at a run position.
    fn edge(&self, j: usize) -> usize {
        self.runs.perm().map_or(j, |p| p[j])
    }

    /// Number of groups of every edge count.
    pub fn histogram(&self) -> BTreeMap<usize, usize> {
        let mut out = BTreeMap::new();
        for g in 0..self.count {
            *out.entry(self.run(g).len()).or_default() += 1;
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// Two loops over the edges: the definition.
    Loop,
    /// `strided-multilinear`, no copies.
    SegPoly,
    /// One dense product per group, operands packed next to it.
    Tile,
    /// The same with the edge count rounded up to a multiple of [`PAD`].
    Padded,
    /// All operands packed first, then one grouped call.
    Grouped(GroupedExecution),
}

/// Work and conversions of one direction, in elements of arithmetic and bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Work {
    pub useful_multiply_adds: usize,
    pub padded_multiply_adds: usize,
    pub packed_bytes: usize,
    pub products: usize,
    pub plans: usize,
}

#[derive(Clone, Copy)]
pub struct Inputs<'a, T> {
    /// `[edges, 16]` in edge order.
    pub y: &'a [T],
    /// `[rows, 64]`
    pub h: &'a [T],
    pub row: &'a [i32],
}

#[derive(Debug, Default)]
pub struct Workspace<T> {
    scratch: Vec<T>,
    y: Vec<T>,
    h: Vec<T>,
    pub arena: ArenaProvider,
    pub growths: u64,
    pub grown_bytes: u64,
}

impl<T: Num> Workspace<T> {
    pub fn bytes(&self) -> usize {
        (self.scratch.len() + self.y.len() + self.h.len()) * T::SIZE + self.arena.retained_bytes()
    }
}

/// Forward, reverse to `h`, reverse to `y`.
struct Triple<T: cpueinsum::Scalar>([BinaryPlan<T>; 3]);

enum Prepared<T: cpueinsum::Scalar> {
    Nothing,
    SegPoly(Box<[Program<T>; 2]>),
    /// By edge count.
    Dense(BTreeMap<usize, Triple<T>>),
    Grouped(Box<[GroupedPlan<T>; 3]>),
}

/// An engine prepared for one set of groups.
pub struct Moment<T: cpueinsum::Scalar> {
    engine: Engine,
    prepared: Prepared<T>,
    /// `h` has to be copied: its rows are shared or not in group order.
    gather_h: bool,
    edges: usize,
    count: usize,
    longest: usize,
}

impl<T: Num> Moment<T> {
    /// Plans for the groups' edge counts. `row` is the radial row of each edge.
    pub fn new(engine: Engine, g: &Groups, row: &[i32]) -> Result<Self> {
        require(row.len() == g.edges(), || "one radial row per edge".into())?;
        let degrees = || (0..g.count).map(|i| g.run(i).len()).filter(|&d| d > 0);
        let prepared = match engine {
            Engine::Loop => Prepared::Nothing,
            Engine::SegPoly => Prepared::SegPoly(Box::new(programs()?)),
            Engine::Tile | Engine::Padded => {
                let mut plans = BTreeMap::new();
                for d in degrees().map(|d| engine.extent(d)) {
                    if let std::collections::btree_map::Entry::Vacant(slot) = plans.entry(d) {
                        slot.insert(triple(d)?);
                    }
                }
                Prepared::Dense(plans)
            }
            Engine::Grouped(execution) => {
                let plan = |a, b, job: &dyn Fn(usize, usize, usize) -> ([usize; 3], [usize; 3])| {
                    let ops = GemmOps { a, b };
                    let jobs = (0..g.count).filter(|&i| !g.run(i).is_empty()).map(|i| {
                        let (at, [m, n, k]) = job(i, g.run(i).start, g.run(i).len());
                        GemmJob::compact(ops, at, m, n, k)
                    });
                    let batch =
                        GemmBatch::new(dtype::<T>().1, ops, jobs.collect()).map_err(text)?;
                    let options = GroupedOptions::default().with_execution(execution);
                    GroupedPlan::from_gemm_batch(batch, &PlanConfig::default(), options)
                        .map_err(text)
                };
                Prepared::Grouped(Box::new([
                    plan(Trans::N, Trans::T, &|i, lo, d| {
                        ([F * lo, M * lo, M * F * i], [F, M, d])
                    })?,
                    plan(Trans::N, Trans::N, &|i, lo, d| {
                        ([M * F * i, M * lo, F * lo], [F, d, M])
                    })?,
                    plan(Trans::T, Trans::N, &|i, lo, d| {
                        ([M * F * i, F * lo, M * lo], [M, d, F])
                    })?,
                ]))
            }
        };
        Ok(Self {
            engine,
            prepared,
            gather_h: (0..g.edges()).any(|j| row[g.edge(j)] as usize != j),
            edges: g.edges(),
            count: g.count,
            longest: degrees().max().unwrap_or(0),
        })
    }

    /// Arithmetic of the forward product and the bytes packed for it.
    pub fn work(&self, g: &Groups) -> Work {
        let products = (0..g.count).filter(|&i| !g.run(i).is_empty());
        let rows: usize = products
            .clone()
            .map(|i| self.engine.extent(g.run(i).len()))
            .sum();
        let copied = match self.engine {
            Engine::Loop | Engine::SegPoly => 0,
            Engine::Padded => M + F,
            _ => {
                let y = if g.runs.perm().is_some() { M } else { 0 };
                y + if self.gather_h { F } else { 0 }
            }
        };
        Work {
            useful_multiply_adds: self.edges * M * F,
            padded_multiply_adds: (rows - self.edges) * M * F,
            packed_bytes: rows * copied * T::SIZE,
            products: products.count(),
            plans: match &self.prepared {
                Prepared::Nothing => 0,
                Prepared::SegPoly(_) => 1,
                Prepared::Dense(plans) => plans.len(),
                Prepared::Grouped(_) => 1,
            },
        }
    }

    /// Execution the grouped library selected, if it was asked.
    pub fn selected(&self) -> Option<GroupedExecution> {
        match &self.prepared {
            Prepared::Grouped(plans) => Some(plans[0].selected_execution()),
            _ => None,
        }
    }

    fn check(&self, g: &Groups, f: &Inputs<T>, phi: usize) -> Result<()> {
        let fits = (g.edges(), g.count) == (self.edges, self.count)
            && f.y.len() == M * self.edges
            && f.row.len() == self.edges
            && f.h.len() % F == 0
            && phi == M * F * self.count;
        require(fits, || "the operands do not fit the groups".into())?;
        let rows = f.h.len() / F;
        require(f.row.iter().all(|&r| (r as usize) < rows), || {
            "radial row out of range".into()
        })
    }

    /// `phi`, or `phi +=` with `add`.
    pub fn forward(
        &self,
        g: &Groups,
        f: &Inputs<T>,
        phi: &mut [T],
        add: bool,
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) -> Result<()> {
        self.check(g, f, phi.len())?;
        match &self.prepared {
            Prepared::SegPoly(programs) => {
                let program = &programs[0];
                let want = program.plan.scratch_len(exec.budget().get(), self.edges);
                grow(&mut ws.scratch, want, &mut ws.growths, &mut ws.grown_bytes);
                let mut out = ArrayVec::new();
                out.push(phi);
                let (index, scratch) = (self.index(g, f), &mut ws.scratch);
                program.run(index, Some(&g.runs), &[f.y, f.h], out, add, scratch, exec)
            }
            Prepared::Grouped(plans) => {
                self.pack_all(g, f, true, ws, exec.reborrow());
                let h = if self.gather_h {
                    &ws.h[..F * self.edges]
                } else {
                    &f.h[..F * self.edges]
                };
                let y = if g.runs.perm().is_some() {
                    &ws.y[..M * self.edges]
                } else {
                    f.y
                };
                let mut exec = lend(exec, &ws.arena);
                let one = T::from_f64(1.0);
                if add {
                    plans[0].execute_into_accum(&mut exec, one, h, y, one, phi)
                } else {
                    for i in (0..g.count).filter(|&i| g.run(i).is_empty()) {
                        phi[M * F * i..M * F * (i + 1)].fill(T::default());
                    }
                    plans[0].execute_into(&mut exec, one, h, y, phi)
                }
                .map(|_| ())
                .map_err(text)
            }
            Prepared::Nothing | Prepared::Dense(_) => {
                let phi = Parts::new(phi);
                let (arena, growth) = (&ws.arena, (&mut ws.growths, &mut ws.grown_bytes));
                self.each_group(g, &mut ws.scratch, growth, exec, |i, scratch| {
                    // SAFETY: every group belongs to one task.
                    let phi = unsafe { phi.part(M * F * i..M * F * (i + 1)) };
                    if g.run(i).is_empty() || matches!(self.prepared, Prepared::Nothing) {
                        if !add {
                            phi.fill(T::default());
                        }
                        for j in g.run(i) {
                            let (y, h) = self.edge_rows(g, f, j);
                            for (phi, &y) in phi.chunks_exact_mut(F).zip(y) {
                                phi.iter_mut().zip(h).for_each(|(p, &h)| *p += y * h);
                            }
                        }
                        return Ok(());
                    }
                    let (py, ph) = scratch.split_at_mut(M * self.engine.extent(self.longest));
                    let (y, h) = (self.local_y(g, f, i, py), self.local_h(g, f, i, ph));
                    let plan = &self.triple(g.run(i).len()).0[0];
                    let (one, beta) = (
                        T::from_f64(1.0),
                        if add { T::from_f64(1.0) } else { T::default() },
                    );
                    let source = if add { Source::Output } else { Source::Absent };
                    let mut exec = lend(Exec::serial(), arena);
                    plan.execute_slices_accum(
                        &mut exec,
                        one,
                        (h, 0),
                        (y, 0),
                        beta,
                        source,
                        (phi, 0),
                    )
                    .map(|_| ())
                    .map_err(text)
                })
            }
        }
    }

    /// Overwrites `bar_h` (`[edges, 64]`) and `bar_y`, both in edge order.
    #[allow(clippy::too_many_arguments)]
    pub fn reverse(
        &self,
        g: &Groups,
        f: &Inputs<T>,
        bar_phi: &[T],
        bar_h: &mut [T],
        bar_y: &mut [T],
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) -> Result<()> {
        self.check(g, f, bar_phi.len())?;
        let fits = bar_h.len() == F * self.edges && bar_y.len() == M * self.edges;
        require(fits, || "wrong length of a cotangent".into())?;
        let one = T::from_f64(1.0);
        match &self.prepared {
            Prepared::SegPoly(programs) => {
                let program = &programs[1];
                let want = program.plan.scratch_len(exec.budget().get(), self.edges);
                grow(&mut ws.scratch, want, &mut ws.growths, &mut ws.grown_bytes);
                let out = ArrayVec::from_iter([bar_h, bar_y]);
                let (index, inputs) = (self.index(g, f), [f.y, f.h, bar_phi]);
                program.run(index, None, &inputs, out, false, &mut ws.scratch, exec)
            }
            Prepared::Grouped(plans) => {
                self.pack_all(g, f, true, ws, exec.reborrow());
                let sorted = g.runs.perm().is_none();
                // The results come in group order; a copy restores edge order.
                let n = self.edges;
                if !sorted {
                    grow(
                        &mut ws.scratch,
                        (M + F) * n,
                        &mut ws.growths,
                        &mut ws.grown_bytes,
                    );
                }
                let h = if self.gather_h {
                    &ws.h[..F * n]
                } else {
                    &f.h[..F * n]
                };
                let y = if sorted { f.y } else { &ws.y[..M * n] };
                let (out_h, out_y) = if sorted {
                    (&mut *bar_h, &mut *bar_y)
                } else {
                    ws.scratch[..(M + F) * n].split_at_mut(F * n)
                };
                {
                    let mut lent = lend(exec.reborrow(), &ws.arena);
                    plans[1]
                        .execute_into(&mut lent, one, bar_phi, y, out_h)
                        .map_err(text)?;
                    plans[2]
                        .execute_into(&mut lent, one, bar_phi, h, out_y)
                        .map_err(text)?;
                }
                if !sorted {
                    let (bar_h, bar_y) = (Parts::new(bar_h), Parts::new(bar_y));
                    let (from_h, from_y) = ws.scratch[..(M + F) * n].split_at(F * n);
                    crate::pack::each_node(n, exec, |j| {
                        let e = g.edge(j);
                        // SAFETY: the runs list every edge once.
                        unsafe { bar_h.part(F * e..F * (e + 1)) }
                            .copy_from_slice(&from_h[F * j..F * (j + 1)]);
                        unsafe { bar_y.part(M * e..M * (e + 1)) }
                            .copy_from_slice(&from_y[M * j..M * (j + 1)]);
                    });
                }
                Ok(())
            }
            Prepared::Nothing | Prepared::Dense(_) => {
                let (bar_h, bar_y) = (Parts::new(bar_h), Parts::new(bar_y));
                let (arena, growth) = (&ws.arena, (&mut ws.growths, &mut ws.grown_bytes));
                self.each_group(g, &mut ws.scratch, growth, exec, |i, scratch| {
                    let (jac, run) = (&bar_phi[M * F * i..M * F * (i + 1)], g.run(i));
                    // SAFETY (all parts below): the runs list every edge once.
                    let edge = |j: usize| unsafe {
                        let e = g.edge(j);
                        (
                            bar_h.part(F * e..F * (e + 1)),
                            bar_y.part(M * e..M * (e + 1)),
                        )
                    };
                    if run.is_empty() {
                        return Ok(());
                    }
                    if matches!(self.prepared, Prepared::Nothing) {
                        for j in run {
                            let (y, h) = self.edge_rows(g, f, j);
                            let (bar_h, bar_y) = edge(j);
                            bar_h.fill(T::default());
                            for ((jac, &y), bar_y) in jac.chunks_exact(F).zip(y).zip(bar_y) {
                                bar_h.iter_mut().zip(jac).for_each(|(b, &p)| *b += p * y);
                                *bar_y = mace_ef::replay::dot(jac, h);
                            }
                        }
                        return Ok(());
                    }
                    let rows = self.engine.extent(self.longest);
                    let (py, rest) = scratch.split_at_mut(M * rows);
                    let (ph, rest) = rest.split_at_mut(F * rows);
                    let (y, h) = (self.local_y(g, f, i, py), self.local_h(g, f, i, ph));
                    let plans = &self.triple(run.len()).0;
                    let mut exec = lend(Exec::serial(), arena);
                    let direct = g.runs.perm().is_none() && self.engine == Engine::Tile;
                    let (out_h, out_y) = if direct {
                        // SAFETY: the positions of a run are its edges.
                        unsafe {
                            (
                                bar_h.part(F * run.start..F * run.end),
                                bar_y.part(M * run.start..M * run.end),
                            )
                        }
                    } else {
                        rest.split_at_mut(F * rows)
                    };
                    plans[1]
                        .execute_slices(&mut exec, one, (jac, 0), (y, 0), (out_h, 0))
                        .map_err(text)?;
                    plans[2]
                        .execute_slices(&mut exec, one, (jac, 0), (h, 0), (out_y, 0))
                        .map_err(text)?;
                    if !direct {
                        for (k, j) in run.enumerate() {
                            let (bar_h, bar_y) = edge(j);
                            bar_h.copy_from_slice(&out_h[F * k..F * (k + 1)]);
                            bar_y.copy_from_slice(&out_y[M * k..M * (k + 1)]);
                        }
                    }
                    Ok(())
                })
            }
        }
    }

    fn index<'a>(&self, g: &'a Groups, f: &Inputs<'a, T>) -> Index<'a> {
        Index {
            nodes: g.count,
            edges: self.edges,
            rows: f.h.len() / F,
            src: &[],
            dst: &g.of_edge,
            row: f.row,
        }
    }

    fn triple(&self, d: usize) -> &Triple<T> {
        match &self.prepared {
            Prepared::Dense(plans) => &plans[&self.engine.extent(d)],
            _ => unreachable!("only the dense engines ask"),
        }
    }

    fn edge_rows<'a>(&self, g: &Groups, f: &Inputs<'a, T>, j: usize) -> (&'a [T], &'a [T]) {
        let e = g.edge(j);
        (&f.y[M * e..M * (e + 1)], &f.h[F * f.row[e] as usize..][..F])
    }

    /// `y` of a group as 16 x extent, copied only if it has to be.
    fn local_y<'a>(&self, g: &Groups, f: &Inputs<'a, T>, i: usize, room: &'a mut [T]) -> &'a [T] {
        let run = g.run(i);
        if g.runs.perm().is_none() && self.engine == Engine::Tile {
            return &f.y[M * run.start..M * run.end];
        }
        let room = &mut room[..M * self.engine.extent(run.len())];
        let (used, rest) = room.split_at_mut(M * run.len());
        for (to, j) in used.chunks_exact_mut(M).zip(run) {
            to.copy_from_slice(self.edge_rows(g, f, j).0);
        }
        rest.fill(T::default());
        room
    }

    fn local_h<'a>(&self, g: &Groups, f: &Inputs<'a, T>, i: usize, room: &'a mut [T]) -> &'a [T] {
        let run = g.run(i);
        if !self.gather_h && self.engine == Engine::Tile {
            return &f.h[F * run.start..F * run.end];
        }
        let room = &mut room[..F * self.engine.extent(run.len())];
        let (used, rest) = room.split_at_mut(F * run.len());
        for (to, j) in used.chunks_exact_mut(F).zip(run) {
            to.copy_from_slice(self.edge_rows(g, f, j).1);
        }
        rest.fill(T::default());
        room
    }

    /// Both operands in group order, where they are not already.
    fn pack_all(
        &self,
        g: &Groups,
        f: &Inputs<T>,
        h: bool,
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) {
        if g.runs.perm().is_some() {
            grow(
                &mut ws.y,
                M * self.edges,
                &mut ws.growths,
                &mut ws.grown_bytes,
            );
            let to = Parts::new(&mut ws.y);
            crate::pack::each_node(self.edges, exec.reborrow(), |j| {
                // SAFETY: one row per call.
                unsafe { to.part(M * j..M * (j + 1)) }.copy_from_slice(self.edge_rows(g, f, j).0);
            });
        }
        if h && self.gather_h {
            grow(
                &mut ws.h,
                F * self.edges,
                &mut ws.growths,
                &mut ws.grown_bytes,
            );
            let to = Parts::new(&mut ws.h);
            crate::pack::each_node(self.edges, exec, |j| {
                // SAFETY: one row per call.
                unsafe { to.part(F * j..F * (j + 1)) }.copy_from_slice(self.edge_rows(g, f, j).1);
            });
        }
    }

    /// Every group once; tasks hold about the same number of edges and run
    /// their products on one worker.
    fn each_group(
        &self,
        g: &Groups,
        scratch: &mut Vec<T>,
        growth: (&mut u64, &mut u64),
        exec: Exec<'_>,
        f: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
    ) -> Result<()> {
        if g.count == 0 {
            return Ok(());
        }
        let tasks = exec.budget().get().min(g.count);
        let dense = matches!(self.prepared, Prepared::Dense(_));
        let room = if dense {
            2 * (M + F) * self.engine.extent(self.longest)
        } else {
            0
        };
        grow(scratch, tasks * room, growth.0, growth.1);
        let scratch = Parts::new(scratch);
        let cut = |task: usize| match task {
            0 => 0,
            t if t == tasks => g.count,
            t => g.runs.ptr()[..g.count].partition_point(|&p| p < self.edges * t / tasks),
        };
        let failed = std::sync::Mutex::new(None);
        exec.fork(tasks, |task, _| {
            // SAFETY: one region per task.
            let scratch = unsafe { scratch.part(task * room..(task + 1) * room) };
            for i in cut(task)..cut(task + 1) {
                if let Err(e) = f(i, scratch) {
                    *failed.lock().expect("no panic while held") = Some(e);
                }
            }
        });
        failed
            .into_inner()
            .expect("no panic while held")
            .map_or(Ok(()), Err)
    }
}

impl Engine {
    /// Inner extent of the product for `d` edges.
    fn extent(self, d: usize) -> usize {
        if self == Engine::Padded {
            d.next_multiple_of(PAD)
        } else {
            d
        }
    }
}

/// Column-major operands: `h` 64 x d, `y` 16 x d, `phi` 64 x 16.
fn triple<T: Num>(d: usize) -> Result<Triple<T>> {
    let (by_f, by_m) = ([1, F as isize], [1, M as isize]);
    let h = (&[F, d][..], &by_f[..], &[0i64, 2][..]);
    let y = (&[M, d][..], &by_m[..], &[1i64, 2][..]);
    let phi = (&[F, M][..], &by_f[..], &[0i64, 1][..]);
    Ok(Triple([
        binary(h, y, phi)?,
        binary(phi, y, h)?,
        binary(phi, h, y)?,
    ]))
}

fn programs<T: Num>() -> Result<[Program<T>; 2]> {
    let (m, f) = (M as isize, F as isize);
    let buffer = |extents, strides, mode| Buffer {
        extents,
        strides,
        offset: 0,
        mode,
    };
    let y = buffer([M, 1], [m, 1, 1], Mode::Edge);
    let h = buffer([1, F], [f, f, 1], Mode::Row);
    let phi = |mode| buffer([M, F], [m * f, f, 1], mode);
    let terms = |f: &dyn Fn(u32) -> Term| (0..M as u32).map(f).collect::<Vec<Term>>();
    let forward = terms(&|k| ([0, 1, 2, 0, 0], [k, 0, k, 0, 0], 1.0));
    let bar_h = terms(&|k| ([0, 2, 3, 0, 0], [k, k, 0, 0, 0], 1.0));
    let bar_y = terms(&|k| ([1, 2, 4, 0, 0], [0, k, k, 0, 0], 1.0));
    Ok([
        Program::compile(vec![y, h], vec![phi(Mode::Scatter)], &[(3, forward)])?,
        Program::compile(
            vec![y, h, phi(Mode::Receiver)],
            vec![buffer([1, F], [f, f, 1], Mode::Edge), y],
            &[(3, bar_h), (3, bar_y)],
        )?,
    ])
}
