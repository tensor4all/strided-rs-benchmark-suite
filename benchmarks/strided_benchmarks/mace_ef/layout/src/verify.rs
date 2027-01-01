//! A case with everything the joined layer reads, its f64 reference from
//! explicit loops, and the comparison of a side with it.

use crate::conv::{Conv, Cotangents, Inputs, Workspace as ConvWorkspace};
use crate::layer::{Layer, Side, Workspace};
use crate::linear::{reference, reference_reverse, Linear};
use crate::pack::Shape;
use crate::topology::{Frame, Topology};
use crate::{case::noise, exec, Num, Result};
use mace_ef::check::{compare, Gate, Stats};
use mace_ef::fixture::{Element, Fixture};
use mace_ef::replay::{absolute, Plan};
use strided_basic::Pool;

/// Old output of an accumulating call, and garbage for an overwriting one.
const SEED: f64 = 0.75;

pub struct Case<T> {
    pub f: Fixture<T>,
    pub t: Topology,
    pub shape: Shape,
    /// One row per radial row of `t`.
    pub w: Vec<T>,
    pub w_slope: Vec<T>,
    /// Generated: the fixture format does not contain the linear maps.
    pub weights: Vec<T>,
    /// Generated, for the same reason.
    pub bar_h: Vec<T>,
}

pub fn frame<T>(f: &Fixture<T>) -> Frame<'_> {
    Frame {
        species: &f.species,
        src: &f.src,
        dst: &f.dst,
        image: &f.image,
        vector: &f.vector,
    }
}

/// The rows of a per-case table, one per radial row of the topology.
pub fn radial_rows<T: Copy>(t: &Topology, row: &[u32], table: &[T], width: usize) -> Vec<T> {
    let rows = t.first().iter().map(|&e| row[e as usize] as usize);
    rows.flat_map(|r| &table[r * width..(r + 1) * width])
        .copied()
        .collect()
}

/// `[l][(b, c)][c']` weights with unit-size columns.
pub fn weights<T: Num>(shape: &Shape) -> Vec<T> {
    let width = (3 * shape.channels) as f64;
    let value = |i| T::from_f64((2.0 * noise(11, i as u64) - 1.0) * (3.0 / width).sqrt());
    (0..Linear::<T>::weights(shape)).map(value).collect()
}

/// What the explicit loops give, and the sums of the absolute terms.
pub struct Reference {
    pub h: [Vec<f64>; 2],
    pub bar_x: [Vec<f64>; 2],
    pub bar_y: [Vec<f64>; 2],
    pub bar_r: [Vec<f64>; 2],
}

impl<T: Num> Case<T> {
    pub fn new(f: Fixture<T>) -> Result<Self> {
        let mut t = Topology::new();
        t.update(&frame(&f))?;
        let c = &f.manifest.counts;
        let shape = Shape::new(&f.manifest.paths, c.channels)?;
        let bar_h = (0..c.nodes * Linear::<T>::h_width(&shape))
            .map(|i| T::from_f64(2.0 * noise(13, i as u64) - 1.0))
            .collect();
        Ok(Self {
            w: radial_rows(&t, &f.row, &f.w, c.w_width),
            w_slope: radial_rows(&t, &f.row, &f.w_slope, c.w_width),
            weights: weights(&shape),
            bar_h,
            shape,
            t,
            f,
        })
    }

    pub fn inputs(&self) -> Inputs<'_, T> {
        Inputs {
            generation: self.t.generation(),
            x: &self.f.x,
            y: &self.f.y,
            w: &self.w,
            w_slope: &self.w_slope,
        }
    }

    pub fn reference(&self) -> Reference {
        let wide = |v: &[T]| v.iter().map(|v| v.to_f64()).collect::<Vec<_>>();
        let (w, g) = (wide(&self.weights), wide(&self.bar_h));
        let abs = |v: &[f64]| v.iter().map(|v| v.abs()).collect::<Vec<_>>();
        let (aw, ag) = (abs(&w), abs(&g));
        let one = |mut f: Fixture<f64>, w: &[f64], g: &[f64]| {
            let mut h = vec![0.0; g.len()];
            reference(&self.shape, &Plan::new(&f).forward(&f), w, &mut h);
            f.bar_m = vec![0.0; f.m.len()];
            reference_reverse(&self.shape, g, w, &mut f.bar_m);
            (h, Plan::new(&f).reverse(&f))
        };
        let (h, r) = one(self.f.cast::<f64>(), &w, &g);
        let (ah, ar) = one(absolute(&self.f), &aw, &ag);
        Reference {
            h: [h, ah],
            bar_x: [r.bar_x, ar.bar_x],
            bar_y: [r.bar_y, ar.bar_y],
            bar_r: [r.bar_r, ar.bar_r],
        }
    }

    /// Both directions of a side, overwriting and accumulating.
    pub fn check(&self, side: Side, r: &Reference, pool: Option<&Pool>) -> Result<Vec<Stats>> {
        let c = &self.f.manifest.counts;
        let layer = Layer::new(&self.f.manifest.paths, c.channels, c.nodes, side)?;
        let (mut ws, seed) = (Workspace::default(), T::from_f64(SEED));
        let (gate, dtype) = (Gate::TermScaled, <T as Element>::DTYPE);
        let name = |q: &str| format!("{}: {q}", side.name);
        let mut h = vec![seed; self.bar_h.len()];
        let mut stats = Vec::new();
        for add in [false, true] {
            h.fill(seed);
            let f = self.inputs();
            layer.forward(&self.t, &f, &self.weights, &mut h, add, &mut ws, exec(pool))?;
            let old = if add { SEED } else { 0.0 };
            let want: Vec<f64> = r.h[0].iter().map(|v| v + old).collect();
            let scale: Vec<f64> = r.h[1].iter().map(|v| v + old).collect();
            let q = name(if add { "h (add)" } else { "h" });
            stats.push(compare(&q, gate, dtype, &h, &want, &scale)?);
        }
        let mut out = [
            vec![seed; self.f.x.len()],
            vec![seed; self.f.y.len()],
            vec![seed; self.t.len()],
        ];
        let [bar_x, bar_y, bar_r] = &mut out;
        let bars = Cotangents {
            bar_x,
            bar_y,
            bar_r,
        };
        let f = self.inputs();
        layer.reverse(
            &self.t,
            &f,
            &self.weights,
            &self.bar_h,
            bars,
            &mut ws,
            exec(pool),
        )?;
        for (q, v, r) in [
            ("bar_x", &out[0], &r.bar_x),
            ("bar_y", &out[1], &r.bar_y),
            ("bar_r", &out[2], &r.bar_r),
        ] {
            stats.push(compare(&name(q), gate, dtype, v, &r[0], &r[1])?);
        }
        Ok(stats)
    }

    /// The convolution of a side alone against the recorded production call.
    pub fn check_capture(&self, side: Side, pool: Option<&Pool>) -> Result<Vec<Stats>> {
        let (c, f) = (&self.f.manifest.counts, self.inputs());
        let conv = Conv::new(
            &self.f.manifest.paths,
            c.channels,
            side.form,
            side.x,
            side.slope,
        )?;
        let scale = mace_ef::check::Scales::new(&self.f);
        let mut ws = ConvWorkspace::default();
        let mut packed = vec![T::default(); self.f.m.len()];
        let mut m = packed.clone();
        conv.forward(&self.t, &f, &mut packed, false, &mut ws, exec(pool))?;
        self.shape.unpack(side.form, &packed, &mut m, exec(pool));
        self.shape
            .pack(side.form, &self.f.bar_m, &mut packed, exec(pool));
        let mut out = [
            self.f.x.clone(),
            self.f.y.clone(),
            vec![T::default(); self.t.len()],
        ];
        let [bar_x, bar_y, bar_r] = &mut out;
        let bars = Cotangents {
            bar_x,
            bar_y,
            bar_r,
        };
        conv.reverse(&self.t, &f, &packed, bars, &mut ws, exec(pool))?;
        let name = |q: &str| format!("{}: captured {q}", side.name);
        let (g, d) = (Gate::TermScaled, <T as Element>::DTYPE);
        Ok(vec![
            compare(&name("m"), g, d, &m, &self.f.m, &scale.m)?,
            compare(&name("bar_x"), g, d, &out[0], &self.f.bar_x, &scale.bar_x)?,
            compare(&name("bar_y"), g, d, &out[1], &self.f.bar_y, &scale.bar_y)?,
            compare(&name("bar_r"), g, d, &out[2], &self.f.bar_r, &scale.bar_r)?,
        ])
    }
}
