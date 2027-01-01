//! The direct scalar replay: the definition of layer 1 written as loops.
//!
//! It is the correctness reference of a fixture and a slow comparison side, not
//! a proposal. One worker, no explicit SIMD, no unsafe code. For the coefficient
//! `c = value * path_weight` of every CG entry `(i, j, k)` of every path:
//!
//! ```text
//! m[dst, k, a]  += c * x[src, i, a] * y[e, j] * w[row, a]
//! bar_x[src, i, a] += c * w * y * bar_m          bar_w[e, a] = sum c * x * y * bar_m
//! bar_y[e, j]   += c * sum_a x * w * bar_m       bar_r[e]    = sum bar_w * dw/dr
//! ```
//!
//! Traversals use component-major rows `[component][channel]`; `pack`/`unpack`
//! convert from and to the stored `[channel][component]` segments and are part
//! of every layer timing.

use crate::fixture::{CouplingPath, Fixture, Real};

/// `(i, j, k, coefficient)`, with the path factor multiplied in.
type Entry<T> = (usize, usize, usize, T);

/// The coefficients and the distinct segments to convert.
pub struct Plan<T> {
    paths: Vec<(CouplingPath, Vec<Entry<T>>)>,
    x_segments: Vec<(usize, usize)>,
    out_segments: Vec<(usize, usize)>,
    channels: usize,
    x_width: usize,
    y_width: usize,
    out_width: usize,
    w_width: usize,
}

/// Component-major node rows plus the traversal they are used with.
pub struct Outputs<T> {
    pub bar_x: Vec<T>,
    pub bar_y: Vec<T>,
    pub bar_r: Vec<T>,
}

fn distinct(segments: impl Iterator<Item = (usize, usize)>) -> Vec<(usize, usize)> {
    let mut v: Vec<_> = segments.collect();
    v.sort_unstable();
    v.dedup();
    v
}

impl<T: Real> Plan<T> {
    pub fn new(f: &Fixture<T>) -> Self {
        let (c, paths) = (&f.manifest.counts, &f.manifest.paths);
        Self {
            x_segments: distinct(paths.iter().map(|p| (p.x_base, p.x_dim))),
            out_segments: distinct(paths.iter().map(|p| (p.out_base, p.out_dim))),
            paths: paths
                .iter()
                .map(|p| {
                    let cg = p.cg.iter();
                    let cg = cg.map(|&(i, j, k, v)| (i, j, k, T::from_f64(v * p.path_weight)));
                    (p.clone(), cg.collect())
                })
                .collect(),
            channels: c.channels,
            x_width: c.x_width,
            y_width: c.y_width,
            out_width: c.out_width,
            w_width: c.w_width,
        }
    }

    fn convert(&self, data: &[T], width: usize, segments: &[(usize, usize)], pack: bool) -> Vec<T> {
        let n = self.channels;
        let mut out = vec![T::default(); data.len()];
        for (from, to) in data.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            for &(base, dim) in segments {
                for c in 0..n {
                    for i in 0..dim {
                        let (node, major) = (base + c * dim + i, base + i * n + c);
                        if pack {
                            to[major] = from[node];
                        } else {
                            to[node] = from[major];
                        }
                    }
                }
            }
        }
        out
    }

    pub fn pack_x(&self, x: &[T]) -> Vec<T> {
        self.convert(x, self.x_width, &self.x_segments, true)
    }
    pub fn pack_out(&self, m: &[T]) -> Vec<T> {
        self.convert(m, self.out_width, &self.out_segments, true)
    }
    pub fn unpack_x(&self, x: &[T]) -> Vec<T> {
        self.convert(x, self.x_width, &self.x_segments, false)
    }
    pub fn unpack_out(&self, m: &[T]) -> Vec<T> {
        self.convert(m, self.out_width, &self.out_segments, false)
    }

    /// One edge of the forward; every row is component-major.
    pub fn edge_forward(&self, x: &[T], y: &[T], w: &[T], m: &mut [T], xw: &mut Vec<T>) {
        let n = self.channels;
        for (p, cg) in &self.paths {
            let w = &w[p.w_base..p.w_base + n];
            xw.clear();
            for xi in x[p.x_base..p.x_base + p.x_dim * n].chunks_exact(n) {
                xw.extend(xi.iter().zip(w).map(|(&a, &b)| a * b));
            }
            for &(i, j, k, v) in cg {
                let a = v * y[p.y_base + j];
                let to = &mut m[p.out_base + k * n..p.out_base + (k + 1) * n];
                for (t, &s) in to.iter_mut().zip(&xw[i * n..(i + 1) * n]) {
                    *t += a * s;
                }
            }
        }
    }

    /// One edge of the reverse. `bar_w` receives this edge's weight adjoint.
    #[allow(clippy::too_many_arguments)]
    pub fn edge_reverse(
        &self,
        x: &[T],
        y: &[T],
        w: &[T],
        bar_m: &[T],
        bar_x: &mut [T],
        bar_y: &mut [T],
        bar_w: &mut [T],
        tmp: &mut Vec<T>,
    ) {
        let n = self.channels;
        for (p, cg) in &self.paths {
            let w = &w[p.w_base..p.w_base + n];
            tmp.clear();
            tmp.resize(p.x_dim * n, T::default());
            for &(i, j, k, v) in cg {
                let a = v * y[p.y_base + j];
                let g = &bar_m[p.out_base + k * n..p.out_base + (k + 1) * n];
                let xi = &x[p.x_base + i * n..p.x_base + (i + 1) * n];
                let mut sum = T::default();
                for (((t, &g), &x), &w) in tmp[i * n..(i + 1) * n].iter_mut().zip(g).zip(xi).zip(w)
                {
                    *t += a * g;
                    sum += g * x * w;
                }
                bar_y[p.y_base + j] += v * sum;
            }
            let bar_w = &mut bar_w[p.w_base..p.w_base + n];
            bar_w.fill(T::default());
            for i in 0..p.x_dim {
                let t = &tmp[i * n..(i + 1) * n];
                let at = p.x_base + i * n;
                for c in 0..n {
                    bar_w[c] += x[at + c] * t[c];
                    bar_x[at + c] += w[c] * t[c];
                }
            }
        }
    }

    /// Receiver-grouped traversal on packed rows.
    pub fn traverse_forward(&self, f: &Fixture<T>, x: &[T]) -> Vec<T> {
        let mut m = vec![T::default(); f.m.len()];
        let mut xw = Vec::new();
        for &e in &f.forward_order {
            let e = e as usize;
            let (s, d, r) = (f.src[e] as usize, f.dst[e] as usize, f.row[e] as usize);
            self.edge_forward(
                &x[s * self.x_width..(s + 1) * self.x_width],
                &f.y[e * self.y_width..(e + 1) * self.y_width],
                &f.w[r * self.w_width..(r + 1) * self.w_width],
                &mut m[d * self.out_width..(d + 1) * self.out_width],
                &mut xw,
            );
        }
        m
    }

    /// Sender-grouped traversal on packed rows. With `split` the whole weight
    /// adjoint is stored; otherwise it is contracted with dw/dr edge by edge.
    pub fn traverse_reverse(
        &self,
        f: &Fixture<T>,
        x: &[T],
        bar_m: &[T],
        mut split: Option<&mut [T]>,
    ) -> Outputs<T> {
        let mut bar_x = vec![T::default(); f.x.len()];
        let mut bar_y = vec![T::default(); f.y.len()];
        let mut bar_r = vec![T::default(); if split.is_some() { 0 } else { f.src.len() }];
        let mut local = vec![T::default(); self.w_width];
        let mut tmp = Vec::new();
        for &e in &f.reverse_order {
            let e = e as usize;
            let (s, d, r) = (f.src[e] as usize, f.dst[e] as usize, f.row[e] as usize);
            let bar_w = match split.as_deref_mut() {
                Some(all) => &mut all[e * self.w_width..(e + 1) * self.w_width],
                None => &mut local[..],
            };
            self.edge_reverse(
                &x[s * self.x_width..(s + 1) * self.x_width],
                &f.y[e * self.y_width..(e + 1) * self.y_width],
                &f.w[r * self.w_width..(r + 1) * self.w_width],
                &bar_m[d * self.out_width..(d + 1) * self.out_width],
                &mut bar_x[s * self.x_width..(s + 1) * self.x_width],
                &mut bar_y[e * self.y_width..(e + 1) * self.y_width],
                bar_w,
                &mut tmp,
            );
            if let Some(out) = bar_r.get_mut(e) {
                *out = dot(bar_w, &f.w_slope[r * self.w_width..(r + 1) * self.w_width]);
            }
        }
        Outputs {
            bar_x,
            bar_y,
            bar_r,
        }
    }

    /// The whole forward layer: pack, gather, contract, aggregate, unpack.
    pub fn forward(&self, f: &Fixture<T>) -> Vec<T> {
        let x = self.pack_x(&f.x);
        self.unpack_out(&self.traverse_forward(f, &x))
    }

    /// The whole fused reverse layer.
    pub fn reverse(&self, f: &Fixture<T>) -> Outputs<T> {
        let (x, g) = (self.pack_x(&f.x), self.pack_out(&f.bar_m));
        let mut out = self.traverse_reverse(f, &x, &g, None);
        out.bar_x = self.unpack_x(&out.bar_x);
        out
    }

    /// The split baseline: store bar_W for every edge, then take the dot.
    pub fn reverse_split(&self, f: &Fixture<T>) -> (Outputs<T>, Vec<T>) {
        let (x, g) = (self.pack_x(&f.x), self.pack_out(&f.bar_m));
        let mut bar_w = vec![T::default(); f.src.len() * self.w_width];
        let mut out = self.traverse_reverse(f, &x, &g, Some(&mut bar_w));
        out.bar_x = self.unpack_x(&out.bar_x);
        out.bar_r = dot_rows(f, &bar_w);
        (out, bar_w)
    }
}

/// Eight-lane dot product.
pub fn dot<T: Real>(a: &[T], b: &[T]) -> T {
    let mut lanes = [T::default(); 8];
    for (k, (&a, &b)) in a.iter().zip(b).enumerate() {
        lanes[k % 8] += a * b;
    }
    lanes.into_iter().fold(T::default(), |s, v| s + v)
}

/// `bar_r[e] = bar_w[e] . dw/dr[row[e]]` from a dense weight adjoint in ID order.
pub fn dot_rows<T: Real>(f: &Fixture<T>, bar_w: &[T]) -> Vec<T> {
    let width = f.manifest.counts.w_width;
    bar_w
        .chunks_exact(width)
        .zip(&f.row)
        .map(|(b, &r)| dot(b, &f.w_slope[r as usize * width..(r as usize + 1) * width]))
        .collect()
}

/// The case with every input and coefficient replaced by its absolute value:
/// its replay is the sum of the absolute contributing terms of each output.
pub fn absolute<T: Real>(f: &Fixture<T>) -> Fixture<f64> {
    let mut a = f.cast::<f64>();
    for v in [&mut a.x, &mut a.y, &mut a.w, &mut a.w_slope, &mut a.bar_m] {
        v.iter_mut().for_each(|t| *t = t.abs());
    }
    for p in &mut a.manifest.paths {
        p.path_weight = p.path_weight.abs();
        p.cg.iter_mut().for_each(|e| e.3 = e.3.abs());
    }
    a
}
