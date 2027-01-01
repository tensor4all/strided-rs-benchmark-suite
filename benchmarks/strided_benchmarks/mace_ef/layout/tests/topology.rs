//! The record through changing graphs, and what it refuses.

use mace_ef_layout::case::Graph;
use mace_ef_layout::force::{by_edges, by_runs};
use mace_ef_layout::layer::SIDES;
use mace_ef_layout::lifecycle::{frames, same_record, sequence};
use mace_ef_layout::topology::{invert, Change, Frame, Topology};
use mace_ef_layout::{pool, Num};
use std::collections::BTreeSet;
use strided_basic::RunIndex;

fn built(g: &Graph) -> Topology {
    let mut t = Topology::new();
    t.update(&g.into()).unwrap();
    t
}

#[test]
fn the_sequence_contains_two_images_of_one_pair_and_an_isolated_atom() {
    let (_, a) = &frames()[0];
    let pairs: BTreeSet<_> = a.src.iter().zip(&a.dst).collect();
    assert!(pairs.len() < a.src.len());
    let t = built(a);
    let last = t.nodes() - 1;
    assert_eq!(t.receivers().ptr()[last], t.receivers().ptr()[last + 1]);
    assert_eq!(t.senders().ptr()[last], t.senders().ptr()[last + 1]);
}

fn follow<T: Num>(threads: usize) {
    let pool = pool(threads).unwrap();
    for side in SIDES {
        let steps = sequence::<T>(side, 8, pool.as_ref()).unwrap();
        let changes: Vec<Change> = steps.iter().map(|s| s.change).collect();
        use Change::{Edges, Rows};
        assert_eq!(
            changes,
            [Edges, Edges, Rows, Edges, Edges, Edges, Edges, Edges]
        );
        // Forward and reverse plan once; no graph compiles another.
        let compiles: Vec<u64> = steps.iter().map(|s| s.segpoly_compiles).collect();
        assert_eq!(compiles, [2, 0, 0, 0, 0, 0, 0, 0], "{}", side.name);
        let linear: Vec<u64> = steps.iter().map(|s| s.linear_builds).collect();
        assert_eq!(linear, [1, 0, 0, 0, 0, 0, 0, 1]);
        assert_eq!(
            steps[6].buffer_growths, 0,
            "the second A fits into the first"
        );
    }
}

#[test]
fn every_step_equals_a_new_record_with_new_plans() {
    std::thread::scope(|s| {
        s.spawn(|| follow::<f32>(1));
        s.spawn(|| follow::<f64>(1));
        s.spawn(|| follow::<f64>(4));
    });
}

#[test]
fn an_unchanged_frame_builds_nothing() {
    let g = Graph::mixed([1, 1, 1]);
    let mut t = built(&g);
    let (counts, generation) = (t.counts(), t.generation());
    assert_eq!(t.update(&(&g).into()).unwrap(), Change::Nothing);
    assert_eq!(t.counts().run_index_builds, counts.run_index_builds);
    assert_eq!(t.counts().radial_builds, counts.radial_builds);
    assert_eq!(t.generation(), generation);
}

#[test]
fn equal_lengths_are_not_the_same_graph() {
    let g = Graph::diamond([1, 1, 1], 5.0, 0.0, &[(14, 1.0)], false);
    let mut t = built(&g);
    // Another image, a swapped pair of edges, an exchanged direction.
    let mut image = g.clone();
    image.image[0] += 1;
    assert_eq!(t.update(&(&image).into()).unwrap(), Change::Edges);
    let mut order: Vec<usize> = (0..g.src.len()).collect();
    order.swap(0, 1);
    assert_eq!(
        t.update(&(&g.select(&order)).into()).unwrap(),
        Change::Edges
    );
    let mut turned = g.clone();
    std::mem::swap(&mut turned.src, &mut turned.dst);
    assert_eq!(t.update(&(&turned).into()).unwrap(), Change::Edges);
    same_record(&t, &built(&turned)).unwrap();
}

#[test]
fn radial_rows_are_shared_only_between_equal_bits_and_species() {
    // Two pairs at the same distance, then one bit more, then another species.
    let mut g = Graph {
        cell: [9.0; 3],
        positions: vec![[0.0; 3]; 4],
        species: vec![14; 4],
        src: vec![0, 1, 2, 3],
        dst: vec![1, 0, 3, 2],
        image: vec![0; 12],
        vector: [1.5, 0.0, 0.0].repeat(4),
    };
    assert_eq!(built(&g).row(), [0, 0, 0, 0]);
    g.vector[6] = f64::from_bits(1.5f64.to_bits() + 1);
    assert_eq!(built(&g).row(), [0, 0, 1, 0]);
    g.species[1] = 8;
    let t = built(&g);
    assert_eq!((t.row(), t.first()), (&[0, 1, 2, 3][..], &[0, 1, 2, 3][..]));
    assert_eq!(t.length(2).to_bits(), 1.5f64.to_bits() + 1);
}

#[test]
fn a_bad_frame_leaves_the_record_alone() {
    let (good, next) = (Graph::mixed([1, 1, 1]), Graph::mixed([1, 1, 2]));
    let mut t = built(&good);
    let before = t.clone();
    let mut bad: Vec<Graph> = Vec::new();
    let mut fault = |change: &dyn Fn(&mut Graph)| {
        let mut g = next.clone();
        change(&mut g);
        bad.push(g);
    };
    let last = next.src.len() - 1;
    fault(&|g| g.src[last] = g.species.len() as u32);
    fault(&|g| g.dst[last] = u32::MAX);
    fault(&|g| g.vector[3 * last] = f64::NAN);
    fault(&|g| g.vector[3 * last..].fill(0.0));
    fault(&|g| g.vector[3 * last + 1] = f64::INFINITY);
    fault(&|g| g.image.truncate(3 * last));
    fault(&|g| g.dst.truncate(last));
    fault(&|g| g.vector.truncate(3 * last));
    for g in &bad {
        t.update(&Frame::from(g)).unwrap_err();
        same_record(&t, &before).unwrap();
        assert_eq!(
            (t.generation(), t.counts()),
            (before.generation(), before.counts())
        );
    }
    assert_eq!(t.update(&(&good).into()).unwrap(), Change::Nothing);
    assert_eq!(t.update(&(&next).into()).unwrap(), Change::Edges);
    same_record(&t, &built(&next)).unwrap();
}

#[test]
fn run_rows_and_edges_map_to_each_other() {
    for g in [Graph::mixed([1, 1, 2]), Graph::star(300), Graph::default()] {
        let t = built(&g.shuffled(2));
        for (runs, rows, key) in [
            (t.senders(), t.sender_row(), t.src()),
            (t.receivers(), t.receiver_row(), t.dst()),
        ] {
            assert_eq!(rows.len(), t.len());
            for (e, &j) in rows.iter().enumerate() {
                let j = j as usize;
                assert_eq!(runs.perm().map_or(j, |p| p[j]), e);
                let node = key[e] as usize;
                assert!((runs.ptr()[node]..runs.ptr()[node + 1]).contains(&j));
            }
        }
    }
}

#[test]
fn a_run_index_of_another_graph_is_refused() {
    let (key, other) = ([0i32, 1, 0, 2], [0i32, 1, 1, 2]);
    let runs = RunIndex::from_dest(&key, 3).unwrap();
    let mut row = Vec::new();
    invert(&runs, &key, &mut row).unwrap();
    assert_eq!(row, [0, 2, 1, 3]);
    invert(&runs, &other, &mut row).unwrap_err();
    invert(&runs, &key[..3], &mut row).unwrap_err();
    invert(&runs, &[0, 1, 0, 2, 2], &mut row).unwrap_err();
}

#[test]
fn stale_edge_data_is_refused() {
    use mace_ef_layout::{case::fixture, exec, layer::*, lifecycle::run, verify::Case};
    let g = Graph::mixed([1, 1, 1]);
    let case = Case::new(fixture::<f64>(&g, 4, 1)).unwrap();
    let side = find("tile").unwrap();
    let layer = Layer::new(&case.f.manifest.paths, 4, g.species.len(), side).unwrap();
    let mut t = built(&g);
    let (old, mut ws) = (t.generation(), Workspace::default());
    run(&case, &t, &layer, &mut ws, None).unwrap();
    // Same lengths, another order.
    t.update(&(&g.shuffled(1)).into()).unwrap();
    let mut h = vec![3.0; case.bar_h.len()];
    let f = mace_ef_layout::conv::Inputs {
        generation: old,
        ..case.inputs()
    };
    let e = layer.forward(&t, &f, &case.weights, &mut h, false, &mut ws, exec(None));
    assert!(e.unwrap_err().contains("stale"));
    assert!(h.iter().all(|&v| v == 3.0), "nothing was written");
}

#[test]
fn forces_through_the_runs_equal_the_edge_loop() {
    for g in [Graph::mixed([1, 1, 2]), Graph::star(300)] {
        let g = g.shuffled(4);
        let value = |e: usize| [0, 1, 2].map(|k| ((3 * e + k) % 97) as f64 - 48.0);
        let bar_d: Vec<[f64; 3]> = (0..g.src.len()).map(value).collect();
        // Integers: both orders of summation are exact.
        let want = by_edges(g.species.len(), &g.src, &g.dst, &bar_d);
        assert_eq!(by_runs(&built(&g), &bar_d), want);
    }
}
