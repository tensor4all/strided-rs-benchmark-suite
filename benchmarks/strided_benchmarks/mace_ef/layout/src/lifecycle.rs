//! One record, one compiled layer and one workspace, followed through
//! A -> reordered A -> moved -> one edge more -> one edge less -> empty -> A,
//! and then to another number of atoms.

use crate::case::{fixture, Graph};
use crate::conv::{Cotangents, COMPILES};
use crate::layer::{Layer, Side, Workspace};
use crate::topology::{Change, Counts, Topology};
use crate::verify::{frame, Case};
use crate::{exec, Num, Result};
use strided_basic::Pool;

/// The frames in order. Every one but the last has the same atoms, and A has
/// edges that differ only in their image.
pub fn frames() -> Vec<(&'static str, Graph)> {
    let all = Graph::diamond([1, 1, 1], 5.0, 0.0, &[(14, 0.5), (8, 1.0)], true);
    let n = all.src.len();
    let (extra, gone) = (n / 2, n / 3);
    let a: Vec<usize> = (0..n).filter(|&e| e != extra).collect();
    let reordered = all.select(&a).shuffled(17);
    let positions = all.positions.iter().enumerate();
    let positions = positions.map(|(i, p)| [p[0] + 0.01 * (i as f64).sin(), p[1], p[2] - 0.005]);
    let moved = reordered.moved(positions.collect());
    // The moved frame with the edge A left out at its end.
    let mut added = moved.clone();
    added.src.push(all.src[extra]);
    added.dst.push(all.dst[extra]);
    added
        .image
        .extend_from_slice(&all.image[3 * extra..3 * extra + 3]);
    added.vector.extend([0.0; 3]);
    let added = added.moved(moved.positions.clone());
    let rest: Vec<usize> = (0..n).filter(|&e| e != gone).collect();
    vec![
        ("A", all.select(&a)),
        ("A reordered", reordered),
        ("same order, moved", moved),
        ("one edge added", added.clone()),
        ("one edge deleted", added.select(&rest)),
        ("no edges", all.select(&[])),
        ("A again", all.select(&a)),
        ("more atoms", Graph::mixed([1, 1, 2])),
    ]
}

/// What one step did to the persistent objects.
#[derive(Clone, Debug, serde::Serialize)]
pub struct Step {
    pub frame: &'static str,
    pub nodes: usize,
    pub edges: usize,
    pub radial_rows: usize,
    pub change: Change,
    pub builds: Counts,
    pub segpoly_compiles: u64,
    pub linear_builds: u64,
    pub buffer_growths: u64,
    pub grown_bytes: u64,
    pub workspace_bytes: usize,
}

/// Outputs of both directions.
pub type Outputs<T> = [Vec<T>; 4];

/// The layer on one case with the caller's objects.
pub fn run<T: Num>(
    case: &Case<T>,
    t: &Topology,
    layer: &Layer<T>,
    ws: &mut Workspace<T>,
    pool: Option<&Pool>,
) -> Result<Outputs<T>> {
    let zero = |n: usize| vec![T::default(); n];
    let f = crate::conv::Inputs {
        generation: t.generation(),
        ..case.inputs()
    };
    let mut h = zero(case.bar_h.len());
    layer.forward(t, &f, &case.weights, &mut h, false, ws, exec(pool))?;
    let (mut bar_x, mut bar_y, mut bar_r) = (zero(f.x.len()), zero(f.y.len()), zero(t.len()));
    let bars = Cotangents {
        bar_x: &mut bar_x,
        bar_y: &mut bar_y,
        bar_r: &mut bar_r,
    };
    layer.reverse(t, &f, &case.weights, &case.bar_h, bars, ws, exec(pool))?;
    Ok([h, bar_x, bar_y, bar_r])
}

/// Follow the frames and compare every step with freshly built objects.
pub fn sequence<T: Num>(side: Side, channels: usize, pool: Option<&Pool>) -> Result<Vec<Step>> {
    let mut steps = Vec::new();
    let mut record = Topology::new();
    let mut ws = Workspace::default();
    let mut layer: Option<Layer<T>> = None;
    for (name, graph) in frames() {
        // The case holds the fresh control record.
        let case = Case::new(fixture::<T>(&graph, channels, 1))?;
        let (paths, nodes) = (&case.f.manifest.paths, graph.species.len());
        let (compiled, before) = (COMPILES.get(), record.counts());
        let linear_before = layer.as_ref().map_or(0, |l| l.linear_builds);
        let grown = ws.growths();
        let change = record.update(&frame(&case.f))?;
        let layer = match &mut layer {
            Some(layer) => {
                layer.fit(nodes)?;
                layer
            }
            none => none.insert(Layer::new(paths, channels, nodes, side)?),
        };
        let got = run(&case, &record, layer, &mut ws, pool)?;
        let (after, segpoly_compiles) = (record.counts(), COMPILES.get() - compiled);
        same_record(&record, &case.t).map_err(|e| format!("{name}: {e}"))?;
        let control = Layer::new(paths, channels, nodes, side)?;
        let want = run(&case, &case.t, &control, &mut Workspace::default(), pool)?;
        if got != want {
            return Err(format!("{name}: the reused objects give other bits"));
        }
        steps.push(Step {
            frame: name,
            nodes,
            edges: record.len(),
            radial_rows: record.first().len(),
            change,
            builds: Counts {
                updates: after.updates - before.updates,
                run_index_builds: after.run_index_builds - before.run_index_builds,
                radial_builds: after.radial_builds - before.radial_builds,
            },
            segpoly_compiles,
            linear_builds: layer.linear_builds - linear_before,
            buffer_growths: ws.growths().0 - grown.0,
            grown_bytes: ws.growths().1 - grown.1,
            workspace_bytes: ws.bytes(),
        });
    }
    Ok(steps)
}

/// Every table of two records but the generation.
pub fn same_record(a: &Topology, b: &Topology) -> Result<()> {
    let same = a.nodes() == b.nodes()
        && (a.src(), a.dst(), a.image()) == (b.src(), b.dst(), b.image())
        && (a.senders().ptr(), a.senders().perm()) == (b.senders().ptr(), b.senders().perm())
        && (a.receivers().ptr(), a.receivers().perm())
            == (b.receivers().ptr(), b.receivers().perm())
        && (a.sender_row(), a.receiver_row()) == (b.sender_row(), b.receiver_row())
        && (a.row(), a.first()) == (b.row(), b.first())
        && (0..a.len()).all(|e| a.length(e).to_bits() == b.length(e).to_bits());
    mace_ef::fixture::require(same, || "the updated record differs from a new one".into())
}
