//! Convolution and projection joined, in the model's order at both ends.
//!
//! ```text
//! forward:  x, y, w      -> m -> h = m W
//! reverse:  bar_h -> bar_m = bar_h W^T -> bar_x, bar_y, bar_r
//! ```
//!
//! Every side reads and writes the same native `x`, `h`, `bar_h` and `bar_x`,
//! so each pays for the conversions it causes. Left out, on all sides: the
//! density normalization between the two stages and the species-dependent skip.

use crate::conv::{Conv, Cotangents, Inputs, Slope, XForm};
use crate::linear::{Linear, Method};
use crate::pack::Form;
use crate::topology::Topology;
use crate::{conv, linear, Num, Result};
use mace_ef::fixture::{require, CouplingPath};
use strided_basic::Exec;

/// One composition of the existing kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Side {
    pub name: &'static str,
    pub form: Form,
    pub method: Method,
    pub x: XForm,
    pub slope: Slope,
}

const fn side(name: &'static str, form: Form, method: Method, x: XForm, slope: Slope) -> Side {
    Side {
        name,
        form,
        method,
        x,
        slope,
    }
}

/// The first is the control: kernels composed through the model's own order.
pub const SIDES: [Side; 10] = {
    use {Form::*, Method::*, Slope::*, XForm::Packed, XForm::View as Lanes};
    [
        side("model", Major, Model, Lanes, Weights),
        side("materialize", Major, Materialize, Lanes, Weights),
        side("view", Major, View, Lanes, Weights),
        side("tile", Major, Tile, Lanes, Weights),
        side("order-tile", Order, Tile, Lanes, Weights),
        side("split-grouped", Split, Grouped, Lanes, Weights),
        side("split-tile", Split, Tile, Lanes, Weights),
        side("tile+x", Major, Tile, Packed, Weights),
        side("split-tile+x", Split, Tile, Packed, Weights),
        side("tile+x+slope", Major, Tile, Packed, Distance),
    ]
};

pub fn find(name: &str) -> Result<Side> {
    let found = SIDES.iter().find(|s| s.name == name);
    found.copied().ok_or_else(|| format!("no side {name}"))
}

#[derive(Debug, Default)]
pub struct Workspace<T> {
    pub m: Vec<T>,
    pub conv: conv::Workspace<T>,
    pub linear: linear::Workspace<T>,
    pub growths: u64,
    pub grown_bytes: u64,
}

impl<T: Num> Workspace<T> {
    /// Bytes held between calls.
    pub fn bytes(&self) -> usize {
        self.m.len() * T::SIZE + Conv::workspace_bytes(&self.conv) + self.linear.bytes()
    }

    pub fn growths(&self) -> (u64, u64) {
        (
            self.growths + self.conv.growths + self.linear.growths,
            self.grown_bytes + self.conv.grown_bytes + self.linear.grown_bytes,
        )
    }
}

pub struct Layer<T: cpueinsum::Scalar> {
    pub side: Side,
    pub conv: Conv<T>,
    pub linear: Linear<T>,
    /// Plans of the contraction library built since `new`; they depend on N.
    pub linear_builds: u64,
}

impl<T: Num> Layer<T> {
    pub fn new(paths: &[CouplingPath], channels: usize, nodes: usize, side: Side) -> Result<Self> {
        let conv = Conv::new(paths, channels, side.form, side.x, side.slope)?;
        let linear = Linear::new(&conv.shape, side.form, side.method, nodes)?;
        Ok(Self {
            side,
            conv,
            linear,
            linear_builds: 1,
        })
    }

    /// Follow a changed node count. The convolution plan does not change.
    pub fn fit(&mut self, nodes: usize) -> Result<()> {
        if self.linear.nodes() != nodes {
            self.linear = Linear::new(&self.conv.shape, self.side.form, self.side.method, nodes)?;
            self.linear_builds += 1;
        }
        Ok(())
    }

    fn room(&self, t: &Topology, ws: &mut Workspace<T>) -> Result<usize> {
        require(self.linear.nodes() == t.nodes(), || {
            "the projection has another N".into()
        })?;
        let len = t.nodes() * self.conv.shape.width();
        conv::grow(&mut ws.m, len, &mut ws.growths, &mut ws.grown_bytes);
        Ok(len)
    }

    /// `h = m W`; with `add` the old `h` is kept.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        t: &Topology,
        f: &Inputs<T>,
        weights: &[T],
        h: &mut [T],
        add: bool,
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) -> Result<()> {
        let len = self.room(t, ws)?;
        let m = &mut ws.m[..len];
        self.conv
            .forward(t, f, m, false, &mut ws.conv, exec.reborrow())?;
        self.linear
            .forward(m, weights, h, add, &mut ws.linear, exec)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn reverse(
        &self,
        t: &Topology,
        f: &Inputs<T>,
        weights: &[T],
        bar_h: &[T],
        out: Cotangents<'_, T>,
        ws: &mut Workspace<T>,
        mut exec: Exec<'_>,
    ) -> Result<()> {
        let len = self.room(t, ws)?;
        let m = &mut ws.m[..len];
        self.linear
            .reverse(bar_h, weights, m, &mut ws.linear, exec.reborrow())?;
        self.conv.reverse(t, f, m, out, &mut ws.conv, exec)
    }
}
