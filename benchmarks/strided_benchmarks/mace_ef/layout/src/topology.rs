//! The per-frame graph record: both run indexes, their inverse maps and the
//! exact radial rows, updated together or not at all.
//!
//! An edge keeps one physical ID, its position in the caller's list. `update`
//! checks the whole frame, builds every changed part in a second set of
//! buffers, and swaps them in at the end, so an error leaves the old record.
//! Identity is the content of `(src, dst, image)`, never a length.

use crate::{text, Result};
use mace_ef::fixture::require;
use strided_basic::RunIndex;

/// One frame as a neighbor list gives it. Three numbers per edge in `image`
/// and `vector`.
#[derive(Clone, Copy, Debug)]
pub struct Frame<'a> {
    pub species: &'a [u32],
    pub src: &'a [u32],
    pub dst: &'a [u32],
    pub image: &'a [i32],
    pub vector: &'a [f64],
}

impl<'a> From<&'a crate::case::Graph> for Frame<'a> {
    fn from(g: &'a crate::case::Graph) -> Self {
        Self {
            species: &g.species,
            src: &g.src,
            dst: &g.dst,
            image: &g.image,
            vector: &g.vector,
        }
    }
}

/// What `update` had to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Change {
    /// Same edges, same distance bits, same species.
    Nothing,
    /// Same edges; the radial rows were recomputed.
    Rows,
    /// Another edge list: both indexes, the inverse maps and the rows.
    Edges,
}

/// How often each part was built.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Counts {
    pub updates: u64,
    pub run_index_builds: u64,
    pub radial_builds: u64,
}

#[derive(Clone, Debug)]
struct Edges {
    nodes: usize,
    src: Vec<i32>,
    dst: Vec<i32>,
    image: Vec<i32>,
    senders: RunIndex,
    receivers: RunIndex,
    /// Run row of every edge, per direction.
    sender_row: Vec<u32>,
    receiver_row: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
struct Rows {
    /// Sender and receiver species, then the distance bits, by edge.
    key: Vec<(u32, u32, u64)>,
    row: Vec<i32>,
    /// The first edge of every row.
    first: Vec<u32>,
    table: Vec<u32>,
}

/// The record. `generation` counts committed edge lists.
#[derive(Clone, Debug)]
pub struct Topology {
    edges: Edges,
    rows: Rows,
    next_edges: Edges,
    next_rows: Rows,
    generation: u64,
    counts: Counts,
}

const EMPTY: u32 = u32::MAX;

impl Edges {
    fn new() -> Self {
        let none = || RunIndex::from_ptr(vec![0]).expect("one offset");
        Self {
            nodes: 0,
            src: Vec::new(),
            dst: Vec::new(),
            image: Vec::new(),
            senders: none(),
            receivers: none(),
            sender_row: Vec::new(),
            receiver_row: Vec::new(),
        }
    }

    fn is(&self, f: &Frame) -> bool {
        let same = |a: &[i32], b: &[u32]| {
            a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| a as u32 == b)
        };
        self.nodes == f.species.len()
            && same(&self.src, f.src)
            && same(&self.dst, f.dst)
            && self.image == f.image
    }

    fn build(&mut self, f: &Frame) -> Result<()> {
        self.nodes = f.species.len();
        for (to, from) in [(&mut self.src, f.src), (&mut self.dst, f.dst)] {
            to.clear();
            to.extend(from.iter().map(|&i| i as i32));
        }
        self.image.clear();
        self.image.extend_from_slice(f.image);
        for (runs, key, row) in [
            (&mut self.senders, &self.src, &mut self.sender_row),
            (&mut self.receivers, &self.dst, &mut self.receiver_row),
        ] {
            runs.rebuild_from_dest(key, self.nodes).map_err(text)?;
            invert(runs, key, row)?;
        }
        Ok(())
    }
}

/// Run row of every edge, and the round trip row -> edge -> row and node.
pub fn invert(runs: &RunIndex, key: &[i32], row: &mut Vec<u32>) -> Result<()> {
    row.clear();
    row.resize(key.len(), EMPTY);
    for (node, run) in runs.ptr().windows(2).enumerate() {
        for j in run[0]..run[1] {
            let e = runs.perm().map_or(j, |p| p[j]);
            let fits = key.get(e) == Some(&(node as i32)) && row[e] == EMPTY;
            require(fits, || {
                format!("run row {j} does not map back to node {node}")
            })?;
            row[e] = j as u32;
        }
    }
    require(row.iter().all(|&j| j != EMPTY), || {
        "an edge is in no run".into()
    })
}

impl Rows {
    /// Share a row only between equal distance bits and equal species pairs.
    fn build(&mut self) {
        let size = (2 * self.key.len()).next_power_of_two();
        self.table.clear();
        self.table.resize(size, EMPTY);
        self.row.clear();
        self.first.clear();
        for (e, key) in self.key.iter().enumerate() {
            let pair = (u64::from(key.0) << 32) | u64::from(key.1);
            let mixed = (key.2 ^ pair.wrapping_mul(0xff51_afd7_ed55_8ccd))
                .wrapping_mul(0x9e37_79b9_7f4a_7c15);
            let mut slot = (mixed >> 32) as usize & (size - 1);
            let row = loop {
                match self.table[slot] {
                    EMPTY => {
                        self.table[slot] = self.first.len() as u32;
                        self.first.push(e as u32);
                        break self.table[slot];
                    }
                    row if self.key[self.first[row as usize] as usize] == *key => break row,
                    _ => slot = (slot + 1) & (size - 1),
                }
            };
            self.row.push(row as i32);
        }
    }
}

impl Default for Topology {
    fn default() -> Self {
        Self::new()
    }
}

impl Topology {
    /// The record of an empty graph without atoms.
    pub fn new() -> Self {
        Self {
            edges: Edges::new(),
            rows: Rows::default(),
            next_edges: Edges::new(),
            next_rows: Rows::default(),
            generation: 0,
            counts: Counts::default(),
        }
    }

    /// Take over a frame.
    ///
    /// # Errors
    ///
    /// Arrays of different lengths, a node ID out of range, or a displacement
    /// that is zero or not finite. The record is then unchanged.
    pub fn update(&mut self, f: &Frame) -> Result<Change> {
        let (nodes, edges) = (f.species.len(), f.src.len());
        require(nodes < i32::MAX as usize && edges < EMPTY as usize, || {
            "the graph is too large for 32-bit IDs".into()
        })?;
        let whole =
            f.dst.len() == edges && f.image.len() == 3 * edges && f.vector.len() == 3 * edges;
        require(whole, || "the edge arrays have different lengths".into())?;
        let keys = &mut self.next_rows.key;
        keys.clear();
        for (e, v) in f.vector.chunks_exact(3).enumerate() {
            let pair = f
                .species
                .get(f.src[e] as usize)
                .zip(f.species.get(f.dst[e] as usize));
            let (&s, &d) = pair.ok_or_else(|| format!("edge {e}: node ID out of range"))?;
            let r = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            require(r.is_finite() && r > 0.0, || format!("edge {e}: length {r}"))?;
            keys.push((s, d, r.to_bits()));
        }
        let same_edges = self.edges.is(f);
        if same_edges && self.rows.key == self.next_rows.key {
            self.counts.updates += 1;
            return Ok(Change::Nothing);
        }
        self.next_rows.build();
        if !same_edges {
            self.next_edges.build(f)?;
        }
        // Nothing below can fail.
        self.counts.updates += 1;
        self.counts.radial_builds += 1;
        std::mem::swap(&mut self.rows, &mut self.next_rows);
        if same_edges {
            return Ok(Change::Rows);
        }
        self.counts.run_index_builds += 2;
        self.generation += 1;
        std::mem::swap(&mut self.edges, &mut self.next_edges);
        Ok(Change::Edges)
    }

    /// Refuse edge data that belong to another edge list.
    pub fn require_generation(&self, generation: u64) -> Result<()> {
        require(generation == self.generation, || {
            format!(
                "stale edge data: generation {generation}, the graph has {}",
                self.generation
            )
        })
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn counts(&self) -> Counts {
        self.counts
    }
    pub fn nodes(&self) -> usize {
        self.edges.nodes
    }
    pub fn len(&self) -> usize {
        self.edges.src.len()
    }
    pub fn is_empty(&self) -> bool {
        self.edges.src.is_empty()
    }
    pub fn src(&self) -> &[i32] {
        &self.edges.src
    }
    pub fn dst(&self) -> &[i32] {
        &self.edges.dst
    }
    pub fn image(&self) -> &[i32] {
        &self.edges.image
    }
    pub fn senders(&self) -> &RunIndex {
        &self.edges.senders
    }
    pub fn receivers(&self) -> &RunIndex {
        &self.edges.receivers
    }
    pub fn sender_row(&self) -> &[u32] {
        &self.edges.sender_row
    }
    pub fn receiver_row(&self) -> &[u32] {
        &self.edges.receiver_row
    }
    /// Radial row of every edge.
    pub fn row(&self) -> &[i32] {
        &self.rows.row
    }
    /// The first edge of every radial row.
    pub fn first(&self) -> &[u32] {
        &self.rows.first
    }
    pub fn length(&self, e: usize) -> f64 {
        f64::from_bits(self.rows.key[e].2)
    }
}
