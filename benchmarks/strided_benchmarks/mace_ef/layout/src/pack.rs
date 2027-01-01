//! Where a message element lives, and the conversions between the orders.
//!
//! The model stores a node of `m` as blocks `[channel][component]`: element
//! `(c, k)` of block `b` is at `base[b] + c * d + k`. The convolution writes
//! whole channel rows, so all its orders are segment-major and differ only in
//! the numbering of the segments:
//!
//! | form | channel row `(node, b, k)` starts at |
//! | --- | --- |
//! | [`Form::Major`] | `node * width + (base[b] / C + k) * C` |
//! | [`Form::Order`] | `node * width + (first[l] + k * mult[l] + slot[b]) * C` |
//! | [`Form::Split`] | `nodes * first[l] * C + (node * d * mult[l] + k * mult[l] + slot[b]) * C` |
//!
//! `l` is the group of blocks with the same dimension `d`. In `Order` and
//! `Split` the channel rows that one row of the projection reads are adjacent;
//! in `Split` the whole operand of a degree is one dense matrix.

use crate::{Num, Parts, Result};
use mace_ef::fixture::{require, CouplingPath};
use std::num::NonZeroUsize;
use strided_basic::Exec;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Form {
    Major,
    Order,
    Split,
}

/// One irreducible block of a node row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    /// First element inside the node.
    pub base: usize,
    pub dim: usize,
    pub group: usize,
    /// Position among the blocks of its group.
    pub slot: usize,
}

/// The blocks of equal dimension: one matrix product of the projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub dim: usize,
    pub mult: usize,
    /// Segments in front of this group.
    pub first: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Shape {
    pub channels: usize,
    pub blocks: Vec<Block>,
    pub groups: Vec<Group>,
    /// Segments of a node; its width is `segments * channels`.
    pub segments: usize,
}

impl Shape {
    /// The output blocks of the coupling paths, which have to be contiguous
    /// and sorted by dimension.
    pub fn new(paths: &[CouplingPath], channels: usize) -> Result<Self> {
        let mut dims: Vec<(usize, usize)> = paths.iter().map(|p| (p.out_base, p.out_dim)).collect();
        dims.sort_unstable();
        dims.dedup();
        let (mut blocks, mut groups, mut at) = (Vec::new(), Vec::<Group>::new(), 0);
        for (base, dim) in dims {
            require(base == at * channels && dim > 0, || {
                format!("block at {base} leaves a gap")
            })?;
            match groups.last_mut() {
                Some(g) if g.dim == dim => g.mult += 1,
                last => {
                    require(last.is_none_or(|g| g.dim < dim), || {
                        "blocks are not sorted".into()
                    })?;
                    groups.push(Group {
                        dim,
                        mult: 1,
                        first: at,
                    });
                }
            }
            blocks.push(Block {
                base,
                dim,
                group: groups.len() - 1,
                slot: groups[groups.len() - 1].mult - 1,
            });
            at += dim;
        }
        Ok(Self {
            channels,
            blocks,
            groups,
            segments: at,
        })
    }

    pub fn width(&self) -> usize {
        self.segments * self.channels
    }

    /// Segment of `(block, k)`: inside the node, or inside the group's own
    /// node row for [`Form::Split`].
    pub fn segment(&self, form: Form, b: &Block, k: usize) -> usize {
        let g = &self.groups[b.group];
        match form {
            Form::Major => b.base / self.channels + k,
            Form::Order => g.first + k * g.mult + b.slot,
            Form::Split => k * g.mult + b.slot,
        }
    }

    /// First element of the channel row `(node, block, k)`.
    pub fn address(&self, form: Form, nodes: usize, node: usize, b: &Block, k: usize) -> usize {
        let (g, s) = (&self.groups[b.group], self.segment(form, b, k));
        self.channels
            * match form {
                Form::Major | Form::Order => node * self.segments + s,
                Form::Split => nodes * g.first + node * g.dim * g.mult + s,
            }
    }

    /// Block/feature/component order to `form`. Writes every element.
    pub fn pack<T: Num>(&self, form: Form, native: &[T], out: &mut [T], exec: Exec<'_>) {
        let (c, width) = (self.channels, self.width());
        assert!(
            native.len() == out.len() && out.len().is_multiple_of(width),
            "wrong buffer length"
        );
        let (nodes, out) = (out.len() / width, Parts::new(out));
        each_node(nodes, exec, |node| {
            for b in &self.blocks {
                let from = &native[node * width + b.base..][..c * b.dim];
                for k in 0..b.dim {
                    let at = self.address(form, nodes, node, b, k);
                    // SAFETY: `address` gives every channel row its own place.
                    take(&from[k..], b.dim, unsafe { out.part(at..at + c) });
                }
            }
        });
    }

    /// `form` back to block/feature/component order. Writes every element.
    pub fn unpack<T: Num>(&self, form: Form, packed: &[T], out: &mut [T], exec: Exec<'_>) {
        let (c, width) = (self.channels, self.width());
        assert!(
            packed.len() == out.len() && out.len().is_multiple_of(width),
            "wrong buffer length"
        );
        let (nodes, out) = (out.len() / width, Parts::new(out));
        each_node(nodes, exec, |node| {
            // SAFETY: one node row per call, and every node once.
            let to = unsafe { out.part(node * width..(node + 1) * width) };
            for b in &self.blocks {
                for k in 0..b.dim {
                    let at = self.address(form, nodes, node, b, k);
                    put(
                        &packed[at..at + c],
                        b.dim,
                        &mut to[b.base + k..b.base + c * b.dim],
                    );
                }
            }
        });
    }
}

/// Every node once, in ranges of at least 16.
pub(crate) fn each_node(nodes: usize, exec: Exec<'_>, f: impl Fn(usize) + Sync) {
    exec.for_ranges(nodes, NonZeroUsize::MIN.saturating_add(15), |range| {
        range.for_each(&f)
    });
}

/// `row[c] = from[c * step]`; the fixed steps let the compiler vectorize.
pub fn take<T: Copy>(from: &[T], step: usize, row: &mut [T]) {
    fn fixed<T: Copy, const D: usize>(from: &[T], row: &mut [T]) {
        let whole = from.chunks_exact(D);
        let rest = whole.remainder();
        let n = whole.len().min(row.len());
        row.iter_mut().zip(whole).for_each(|(t, s)| *t = s[0]);
        if let (Some(t), Some(&s)) = (row.get_mut(n), rest.first()) {
            *t = s;
        }
    }
    match step {
        1 => row.copy_from_slice(&from[..row.len()]),
        3 => fixed::<T, 3>(from, row),
        5 => fixed::<T, 5>(from, row),
        7 => fixed::<T, 7>(from, row),
        _ => row
            .iter_mut()
            .zip(from.iter().step_by(step))
            .for_each(|(t, &s)| *t = s),
    }
}

/// `to[c * step] = row[c]`.
pub fn put<T: Copy>(row: &[T], step: usize, to: &mut [T]) {
    to.iter_mut()
        .step_by(step)
        .zip(row)
        .for_each(|(t, &s)| *t = s);
}

/// `to[c * step] += row[c]`.
pub fn put_add<T: Num>(row: &[T], step: usize, to: &mut [T]) {
    to.iter_mut()
        .step_by(step)
        .zip(row)
        .for_each(|(t, &s)| *t += s);
}
