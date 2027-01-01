//! Real harmonics of an edge, their Jacobian, and the sum of the edge
//! cotangents into atomic forces.
//!
//! Component normalization, degrees 0 to 3, in the order of the captured `y`.
//! Convention: `d = position[dst] + image * cell - position[src]`, so
//! `F[src] += dE/dd` and `F[dst] -= dE/dd`.

use crate::topology::Topology;
use crate::Num;
use std::ops::{Add, Mul, Sub};

/// A value with its gradient in three variables.
#[derive(Clone, Copy)]
struct Dual(f64, [f64; 3]);

impl Dual {
    fn zip(self, o: Self, v: f64, a: f64, b: f64) -> Self {
        Self(v, std::array::from_fn(|i| a * self.1[i] + b * o.1[i]))
    }
}
impl Add for Dual {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        self.zip(o, self.0 + o.0, 1.0, 1.0)
    }
}
impl Sub for Dual {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        self.zip(o, self.0 - o.0, 1.0, -1.0)
    }
}
impl Mul for Dual {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        self.zip(o, self.0 * o.0, o.0, self.0)
    }
}
impl Mul<Dual> for f64 {
    type Output = Dual;
    fn mul(self, o: Dual) -> Dual {
        Dual(self * o.0, o.1.map(|g| self * g))
    }
}

/// `(r, y, dy/dd)` for the displacement `d`.
pub fn harmonics(d: [f64; 3]) -> (f64, [f64; 16], [[f64; 3]; 16]) {
    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    // The unit vector with du_i/dd_j = (delta_ij - u_i u_j) / r.
    let u = d.map(|v| v / r);
    let unit = |i: usize| {
        let delta = |j| if i == j { 1.0 } else { 0.0 };
        Dual(u[i], std::array::from_fn(|j| (delta(j) - u[i] * u[j]) / r))
    };
    // The polar axis is the second Cartesian axis.
    let (x, y, z) = (unit(2), unit(0), unit(1));
    let one = Dual(1.0, [0.0; 3]);
    let s = f64::sqrt;
    let (xx, yy, zz) = (x * x, y * y, z * z);
    let all = [
        one,
        s(3.0) * y,
        s(3.0) * z,
        s(3.0) * x,
        s(15.0) * (x * y),
        s(15.0) * (y * z),
        s(5.0) / 2.0 * (3.0 * zz - one),
        s(15.0) * (x * z),
        s(15.0) / 2.0 * (xx - yy),
        s(35.0 / 8.0) * (y * (3.0 * xx - yy)),
        s(105.0) * (x * y * z),
        s(21.0 / 8.0) * (y * (5.0 * zz - one)),
        s(7.0) / 2.0 * (z * (5.0 * zz - 3.0 * one)),
        s(21.0 / 8.0) * (x * (5.0 * zz - one)),
        s(105.0) / 2.0 * (z * (xx - yy)),
        s(35.0 / 8.0) * (x * (xx - 3.0 * yy)),
    ];
    (r, all.map(|v| v.0), all.map(|v| v.1))
}

/// dE/dd of every edge from the cotangents of its harmonics and its length.
pub fn edge_cotangent<T: Num>(vector: &[f64], bar_y: &[T], bar_r: &[T]) -> Vec<[f64; 3]> {
    vector
        .chunks_exact(3)
        .zip(bar_y.chunks_exact(16))
        .zip(bar_r)
        .map(|((d, by), br)| {
            let (r, _, jacobian) = harmonics([d[0], d[1], d[2]]);
            std::array::from_fn(|i| {
                let angular = by.iter().zip(&jacobian).map(|(b, j)| b.to_f64() * j[i]);
                angular.sum::<f64>() + br.to_f64() * d[i] / r
            })
        })
        .collect()
}

/// Forces through the two run indexes: sender runs add, receiver runs subtract.
pub fn by_runs(t: &Topology, bar_d: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut force = vec![[0.0; 3]; t.nodes()];
    for (runs, sign) in [(t.senders(), 1.0), (t.receivers(), -1.0)] {
        for (f, run) in force.iter_mut().zip(runs.ptr().windows(2)) {
            for j in run[0]..run[1] {
                let e = runs.perm().map_or(j, |p| p[j]);
                for (f, b) in f.iter_mut().zip(bar_d[e]) {
                    *f += sign * b;
                }
            }
        }
    }
    force
}

/// The same sum as one loop over the edges.
pub fn by_edges(nodes: usize, src: &[u32], dst: &[u32], bar_d: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut force = vec![[0.0; 3]; nodes];
    for (e, b) in bar_d.iter().enumerate() {
        for i in 0..3 {
            force[src[e] as usize][i] += b[i];
            force[dst[e] as usize][i] -= b[i];
        }
    }
    force
}
