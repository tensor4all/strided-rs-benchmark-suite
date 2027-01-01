//! Generated cases: no model data, any channel count, several graph shapes.
//!
//! `w(r)` is a smooth analytic function with its exact derivative in
//! `w_slope`, and `y` holds the real harmonics, so a generated case has a true
//! energy whose force a finite difference can check.

use crate::force::harmonics;
use crate::Num;
use mace_ef::fixture::{order_by, Fixture, Manifest};
use mace_ef::smoke::Embedded;

/// Directed edges in `(src, dst, image)` order, as in a fixture.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Graph {
    pub cell: [f64; 3],
    pub positions: Vec<[f64; 3]>,
    pub species: Vec<u32>,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    pub image: Vec<i32>,
    pub vector: Vec<f64>,
}

/// A reproducible number in `[0, 1)`.
pub fn noise(seed: u64, index: u64) -> f64 {
    let mut z = seed
        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
        .wrapping_add(index.wrapping_mul(0xbf58_476d_1ce4_e5b9));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

impl Graph {
    /// Every pair within `cutoff` in an orthorhombic periodic cell.
    pub fn periodic(
        cell: [f64; 3],
        positions: Vec<[f64; 3]>,
        species: Vec<u32>,
        cutoff: f64,
    ) -> Self {
        let reach = cell.map(|l| (cutoff / l).ceil() as i32 + 1);
        let mut g = Self {
            cell,
            species,
            ..Self::default()
        };
        for (s, a) in positions.iter().enumerate() {
            for (d, b) in positions.iter().enumerate() {
                for i in -reach[0]..=reach[0] {
                    let x = b[0] - a[0] + f64::from(i) * cell[0];
                    if x.abs() > cutoff {
                        continue;
                    }
                    for j in -reach[1]..=reach[1] {
                        let y = b[1] - a[1] + f64::from(j) * cell[1];
                        if x * x + y * y > cutoff * cutoff {
                            continue;
                        }
                        for k in -reach[2]..=reach[2] {
                            let z = b[2] - a[2] + f64::from(k) * cell[2];
                            let r2 = x * x + y * y + z * z;
                            if r2 <= cutoff * cutoff && r2 > 0.0 {
                                g.src.push(s as u32);
                                g.dst.push(d as u32);
                                g.image.extend([i, j, k]);
                                g.vector.extend([x, y, z]);
                            }
                        }
                    }
                }
            }
        }
        g.positions = positions;
        g
    }

    /// The same edges after the atoms moved.
    pub fn moved(&self, positions: Vec<[f64; 3]>) -> Self {
        let mut g = self.clone();
        for e in 0..g.src.len() {
            let (a, b) = (positions[g.src[e] as usize], positions[g.dst[e] as usize]);
            for axis in 0..3 {
                g.vector[3 * e + axis] =
                    b[axis] - a[axis] + f64::from(g.image[3 * e + axis]) * g.cell[axis];
            }
        }
        g.positions = positions;
        g
    }

    /// The edges listed in `order`, which may drop or repeat some.
    pub fn select(&self, order: &[usize]) -> Self {
        let triple = |e: &usize| [3 * e, 3 * e + 1, 3 * e + 2];
        Self {
            src: order.iter().map(|&e| self.src[e]).collect(),
            dst: order.iter().map(|&e| self.dst[e]).collect(),
            image: order
                .iter()
                .flat_map(triple)
                .map(|i| self.image[i])
                .collect(),
            vector: order
                .iter()
                .flat_map(triple)
                .map(|i| self.vector[i])
                .collect(),
            ..self.clone()
        }
    }

    /// A deterministic shuffle of the edge order.
    pub fn shuffled(&self, seed: u64) -> Self {
        let mut order: Vec<usize> = (0..self.src.len()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, (noise(seed, i as u64) * (i + 1) as f64) as usize);
        }
        self.select(&order)
    }

    /// Distorted diamond lattice, `8 * reps` sites. `vacancies` removes that
    /// share of the sites; `species` is drawn with the given cumulative shares.
    /// `isolated` adds an atom out of reach of all others.
    pub fn diamond(
        reps: [usize; 3],
        cutoff: f64,
        vacancies: f64,
        species: &[(u32, f64)],
        isolated: bool,
    ) -> Self {
        const A: f64 = 5.43;
        const SITES: [[f64; 3]; 8] = [
            [0.0, 0.0, 0.0],
            [0.25, 0.25, 0.25],
            [0.0, 0.5, 0.5],
            [0.25, 0.75, 0.75],
            [0.5, 0.0, 0.5],
            [0.75, 0.25, 0.75],
            [0.5, 0.5, 0.0],
            [0.75, 0.75, 0.25],
        ];
        let (mut positions, mut kinds, mut site) = (Vec::new(), Vec::new(), 0);
        for x in 0..reps[0] {
            for y in 0..reps[1] {
                for z in 0..reps[2] {
                    for s in SITES {
                        site += 1;
                        if noise(3, site) < vacancies {
                            continue;
                        }
                        let n = 3 * positions.len();
                        let at = |axis: usize, rep: usize| {
                            (rep as f64 + s[axis]) * A + 0.015 * ((n + axis) as f64 * 0.73).sin()
                        };
                        positions.push([at(0, x), at(1, y), at(2, z)]);
                        let draw = noise(5, site);
                        let kind = species.iter().find(|k| draw < k.1);
                        kinds.push(kind.unwrap_or(&species[species.len() - 1]).0);
                    }
                }
            }
        }
        let mut cell = [0, 1, 2].map(|axis| reps[axis] as f64 * A);
        if isolated {
            positions.push([0.1, 0.2, cell[2] + cutoff + 1.0]);
            kinds.push(species[0].0);
            cell[0] = cell[0].max(cutoff + 1.0);
            cell[1] = cell[1].max(cutoff + 1.0);
            cell[2] += 2.0 * cutoff + 2.0;
        }
        Self::periodic(cell, positions, kinds, cutoff)
    }

    /// Three species, a quarter of the sites empty, one isolated atom.
    pub fn mixed(reps: [usize; 3]) -> Self {
        Self::diamond(reps, 6.0, 0.25, &[(14, 0.6), (8, 0.9), (6, 1.0)], true)
    }

    /// One receiver with `spokes` senders; every sender has one edge back.
    pub fn star(spokes: usize) -> Self {
        let mut g = Self {
            cell: [100.0; 3],
            species: vec![14; spokes + 2],
            ..Self::default()
        };
        g.positions.push([0.0; 3]);
        for k in 0..spokes {
            let (t, z) = (k as f64 * 2.4, 1.8 * (k as f64 + 0.5) / spokes as f64 - 0.9);
            let (r, flat) = (2.0 + 3.0 * noise(7, k as u64), (1.0 - z * z).sqrt());
            g.positions
                .push([r * flat * t.cos(), r * flat * t.sin(), r * z]);
        }
        g.positions.push([50.0; 3]);
        for k in 1..=spokes as u32 {
            g.src.extend([0, k]);
            g.dst.extend([k, 0]);
        }
        g.image = vec![0; 6 * spokes];
        g.vector = vec![0.0; 6 * spokes];
        let positions = g.positions.clone();
        g.moved(positions)
    }
}

/// `(w, dw/dr)` of weight column `k`.
fn radial(k: usize, r: f64) -> (f64, f64) {
    let (a, b) = (0.3 + 0.05 * (k % 11) as f64, 0.7 * (k % 17) as f64 + 0.2);
    let (e, t) = ((-a * r).exp(), b + r);
    (e * t.sin(), e * (t.cos() - a * t.sin()))
}

/// A case with the coupling paths of the model, `channels` channels and
/// generated tensors. Radial rows are one per edge and edges keep the order of
/// `g`; the recorded outputs stay empty.
pub fn fixture<T: Num>(g: &Graph, channels: usize, seed: u64) -> Fixture<T> {
    let mut manifest: Manifest = Embedded::new().manifest();
    let old = manifest.counts.channels;
    let scale = |base: usize| base / old * channels;
    for p in &mut manifest.paths {
        p.x_base = scale(p.x_base);
        p.out_base = scale(p.out_base);
        p.w_base = scale(p.w_base);
    }
    let (nodes, edges) = (g.species.len(), g.src.len());
    let c = &mut manifest.counts;
    (c.nodes, c.edges, c.rows) = (nodes, edges, edges);
    (c.channels, c.production_rows) = (channels, edges);
    (c.x_width, c.out_width, c.w_width) = (4 * channels, 40 * channels, 10 * channels);
    let (x_width, out_width, w_width) = (c.x_width, c.out_width, c.w_width);
    manifest.case = format!("generated-{nodes}");
    manifest.dtype = <T as mace_ef::fixture::Element>::DTYPE.into();
    let values = |n: usize, seed: u64| -> Vec<T> {
        (0..n)
            .map(|i| T::from_f64(2.0 * noise(seed, i as u64) - 1.0))
            .collect()
    };
    let (mut y, mut w, mut slope) = (Vec::new(), Vec::new(), Vec::new());
    for v in g.vector.chunks_exact(3) {
        let (r, value, _) = harmonics([v[0], v[1], v[2]]);
        y.extend(value.map(T::from_f64));
        for k in 0..w_width {
            let (a, b) = radial(k, r);
            w.push(T::from_f64(a));
            slope.push(T::from_f64(b));
        }
    }
    Fixture {
        manifest,
        species: g.species.clone(),
        src: g.src.clone(),
        dst: g.dst.clone(),
        image: g.image.clone(),
        vector: g.vector.clone(),
        cell: Vec::new(),
        positions: g.positions.concat(),
        row: (0..edges as u32).collect(),
        forward_order: order_by(&g.dst),
        reverse_order: order_by(&g.src),
        production_order: (0..edges as u32).collect(),
        x: values(nodes * x_width, seed),
        y,
        w,
        w_slope: slope,
        bar_m: values(nodes * out_width, seed + 1),
        m: vec![T::default(); nodes * out_width],
        bar_x: vec![T::default(); nodes * x_width],
        bar_y: vec![T::default(); edges * 16],
        bar_r: Vec::new(),
        forces: Vec::new(),
    }
}
