//! The joined layer against explicit loops, and the forces it leads to.

use mace_ef::check::require_pass;
use mace_ef::smoke::Embedded;
use mace_ef_layout::case::{fixture, Graph};
use mace_ef_layout::force::{by_edges, by_runs, edge_cotangent, harmonics};
use mace_ef_layout::layer::{find, Layer, Workspace, SIDES};
use mace_ef_layout::lifecycle::run;
use mace_ef_layout::verify::Case;
use mace_ef_layout::{pool, Num};

fn graphs() -> Vec<Graph> {
    let plain = Graph::diamond([1, 1, 1], 5.0, 0.0, &[(14, 1.0)], false);
    vec![
        plain.shuffled(9),
        plain,
        Graph::mixed([1, 1, 2]),
        Graph::star(300),
        Graph {
            species: vec![14; 3],
            positions: vec![[0.0; 3]; 3],
            ..Graph::default()
        },
        Graph::default(),
    ]
}

fn sides<T: Num>(threads: usize) {
    let pool = pool(threads).unwrap();
    for g in graphs() {
        let case = Case::new(fixture::<T>(&g, 8, 5)).unwrap();
        let reference = case.reference();
        for side in SIDES {
            require_pass(&case.check(side, &reference, pool.as_ref()).unwrap()).unwrap();
        }
    }
}

#[test]
fn every_side_equals_the_loops_on_every_graph() {
    std::thread::scope(|s| {
        s.spawn(|| sides::<f64>(1));
        s.spawn(|| sides::<f32>(1));
        s.spawn(|| sides::<f64>(4));
        s.spawn(|| sides::<f32>(4));
    });
}

#[test]
fn every_side_reproduces_the_embedded_case() {
    let f = mace_ef::fixture::Fixture::<f64>::load(&Embedded::new()).unwrap();
    let case = Case::new(f).unwrap();
    for side in SIDES {
        require_pass(&case.check_capture(side, None).unwrap()).unwrap();
    }
}

/// Energy `<h, bar_h>` of a graph, its `dE/dd` and the forces.
fn energy(g: &Graph, name: &str) -> (f64, Vec<[f64; 3]>) {
    let case = Case::new(fixture::<f64>(g, 4, 5)).unwrap();
    let side = find(name).unwrap();
    let layer = Layer::new(&case.f.manifest.paths, 4, g.species.len(), side).unwrap();
    let [h, _, bar_y, bar_r] =
        run(&case, &case.t, &layer, &mut Workspace::default(), None).unwrap();
    let bar_d = edge_cotangent(&g.vector, &bar_y, &bar_r);
    let force = by_runs(&case.t, &bar_d);
    for (a, b) in force
        .iter()
        .zip(by_edges(g.species.len(), &g.src, &g.dst, &bar_d))
    {
        a.iter()
            .zip(b)
            .for_each(|(a, b)| assert!((a - b).abs() < 1e-11));
    }
    (h.iter().zip(&case.bar_h).map(|(a, b)| a * b).sum(), force)
}

#[test]
fn forces_are_the_negative_slope_of_the_energy() {
    let g = Graph::mixed([1, 1, 1]).shuffled(3);
    for name in ["model", "split-tile+x", "tile+x+slope"] {
        let force = energy(&g, name).1;
        let total: [f64; 3] = [0, 1, 2].map(|k| force.iter().map(|f| f[k]).sum());
        assert!(total.iter().all(|v| v.abs() < 1e-10), "{total:?}");
        assert_eq!(force[g.species.len() - 1], [0.0; 3], "the isolated atom");
        for (atom, axis) in [(0, 0), (1, 1), (3, 2)] {
            let at = |step: f64| {
                let mut p = g.positions.clone();
                p[atom][axis] += step;
                energy(&g.moved(p), name).0
            };
            let slope = (at(1e-5) - at(-1e-5)) / 2e-5;
            let f = force[atom][axis];
            assert!(
                (slope + f).abs() < 1e-6 * (1.0 + f.abs()),
                "{name}: {slope} {f}"
            );
        }
    }
}

#[test]
fn harmonics_are_normalized_and_have_the_right_jacobian() {
    let d = [0.7, -1.1, 0.4];
    let (_, y, jacobian) = harmonics(d);
    for l in 0..4 {
        let norm: f64 = y[l * l..(l + 1) * (l + 1)].iter().map(|v| v * v).sum();
        assert!((norm - (2 * l + 1) as f64).abs() < 1e-12);
    }
    for axis in 0..3 {
        let at = |s: f64| {
            let mut d = d;
            d[axis] += s;
            harmonics(d).1
        };
        let (a, b) = (at(1e-6), at(-1e-6));
        for k in 0..16 {
            assert!(((a[k] - b[k]) / 2e-6 - jacobian[k][axis]).abs() < 1e-8);
        }
    }
}
