//! Packing, the projection and both interactions' products.

use cpueinsum::GroupedExecution;
use mace_ef_layout::case::{fixture, noise, Graph};
use mace_ef_layout::linear::{reference, reference_reverse, Linear, Method, Workspace};
use mace_ef_layout::moment::{self, Engine, Groups, Moment, F, M};
use mace_ef_layout::pack::{Form, Shape};
use mace_ef_layout::topology::Topology;
use mace_ef_layout::{exec, pool, Num};

const FORMS: [Form; 3] = [Form::Major, Form::Order, Form::Split];

fn shape(channels: usize) -> Shape {
    let f = fixture::<f64>(&Graph::star(1), channels, 1);
    Shape::new(&f.manifest.paths, channels).unwrap()
}

fn values<T: Num>(n: usize, seed: u64) -> Vec<T> {
    (0..n)
        .map(|i| T::from_f64(2.0 * noise(seed, i as u64) - 1.0))
        .collect()
}

fn inner<T: Num>(a: &[T], b: &[T]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(a, b)| a.to_f64() * b.to_f64()).sum()
}

#[test]
fn the_shape_is_the_one_of_the_model() {
    let s = shape(128);
    let groups: Vec<_> = s.groups.iter().map(|g| (g.dim, g.mult)).collect();
    assert_eq!(groups, [(1, 2), (3, 3), (5, 3), (7, 2)]);
    assert_eq!(s.width(), 40 * 128);
}

#[test]
fn packing_moves_every_tag_to_its_place_and_back() {
    let (s, nodes) = (shape(6), 5);
    let pools = [pool(1).unwrap(), pool(4).unwrap()];
    let tag: Vec<f64> = (0..nodes * s.width()).map(|i| i as f64).collect();
    for (form, pool) in FORMS
        .into_iter()
        .flat_map(|f| pools.iter().map(move |p| (f, p)))
    {
        let mut packed = vec![-1.0; tag.len()];
        s.pack(form, &tag, &mut packed, exec(pool.as_ref()));
        for node in 0..nodes {
            for (n, b) in s.blocks.iter().enumerate() {
                // The formula of the issue for the plain segment-major order.
                let before: usize = s.blocks[..n].iter().map(|b| b.dim).sum();
                for (c, m) in (0..6 * b.dim).map(|i| (i / b.dim, i % b.dim)) {
                    let at = s.address(form, nodes, node, b, m) + c;
                    assert_eq!(packed[at], tag[node * s.width() + b.base + c * b.dim + m]);
                    if form == Form::Major {
                        assert_eq!(at, node * s.width() + (before + m) * 6 + c);
                    }
                }
            }
        }
        let mut back = vec![-1.0; tag.len()];
        s.unpack(form, &packed, &mut back, exec(pool.as_ref()));
        assert_eq!(back, tag);
        // And the other way round: pack inverts unpack.
        s.unpack(form, &tag, &mut back, exec(pool.as_ref()));
        s.pack(form, &back, &mut packed, exec(pool.as_ref()));
        assert_eq!(packed, tag);
        // <pack x, y> = <x, unpack y>, exactly on integers.
        let y: Vec<f64> = (0..tag.len()).map(|i| (i * 7 % 13) as f64).collect();
        s.pack(form, &tag, &mut packed, exec(pool.as_ref()));
        s.unpack(form, &y, &mut back, exec(pool.as_ref()));
        assert_eq!(inner(&packed, &y), inner(&tag, &back));
    }
}

fn projection<T: Num>(tolerance: f64) {
    let (s, pools) = (shape(8), [pool(1).unwrap(), pool(4).unwrap()]);
    let weights: Vec<T> = mace_ef_layout::verify::weights(&s);
    let all = [
        Method::Model,
        Method::View,
        Method::Materialize,
        Method::Tile,
        Method::Grouped,
    ];
    for nodes in [0, 1, 31, 32, 33, 100] {
        let native: Vec<T> = values(nodes * s.width(), 2);
        let bar_h: Vec<T> = values(nodes * Linear::<T>::h_width(&s), 3);
        let (mut h_ref, mut m_ref) = (vec![0.0; bar_h.len()], vec![0.0; native.len()]);
        reference(&s, &native, &weights, &mut h_ref);
        reference_reverse(&s, &bar_h, &weights, &mut m_ref);
        let mut tried = 0;
        for (form, method) in FORMS.into_iter().flat_map(|f| all.map(|m| (f, m))) {
            let Ok(linear) = Linear::<T>::new(&s, form, method, nodes) else {
                continue;
            };
            tried += 1;
            for pool in &pools {
                let (mut ws, exec) = (Workspace::default(), || exec(pool.as_ref()));
                let mut m = vec![T::default(); native.len()];
                s.pack(form, &native, &mut m, exec());
                let close = |got: &[T], want: &[f64], old: f64| {
                    for (g, w) in got.iter().zip(want) {
                        let e = (g.to_f64() - w - old).abs();
                        assert!(e < tolerance, "{form:?} {method:?} N={nodes}: {e}");
                    }
                };
                let mut h = vec![T::from_f64(f64::NAN); bar_h.len()];
                linear
                    .forward(&m, &weights, &mut h, false, &mut ws, exec())
                    .unwrap();
                close(&h, &h_ref, 0.0);
                h.fill(T::from_f64(0.5));
                linear
                    .forward(&m, &weights, &mut h, true, &mut ws, exec())
                    .unwrap();
                close(&h, &h_ref, 0.5);
                let mut bar_m = vec![T::from_f64(f64::NAN); native.len()];
                linear
                    .reverse(&bar_h, &weights, &mut bar_m, &mut ws, exec())
                    .unwrap();
                let mut back = vec![T::default(); native.len()];
                s.unpack(form, &bar_m, &mut back, exec());
                close(&back, &m_ref, 0.0);
                linear
                    .forward(&m, &weights, &mut h, false, &mut ws, exec())
                    .unwrap();
                let (a, b) = (inner(&h, &bar_h), inner(&m, &bar_m));
                assert!((a - b).abs() <= tolerance * (1.0 + a.abs()), "{a} {b}");
            }
        }
        assert_eq!(tried, 9, "the supported pairs of form and method");
    }
}

#[test]
fn every_projection_equals_the_loops_and_its_transpose() {
    projection::<f64>(1e-12);
    projection::<f32>(3e-4);
}

#[test]
fn a_projection_refuses_wrong_lengths() {
    let s = shape(4);
    let linear = Linear::<f64>::new(&s, Form::Major, Method::Tile, 3).unwrap();
    let weights = mace_ef_layout::verify::weights::<f64>(&s);
    let (m, mut h) = (vec![1.0; 3 * s.width()], vec![9.0; 3 * 16 * 4 + 1]);
    let mut ws = Workspace::default();
    linear
        .forward(&m, &weights, &mut h, false, &mut ws, exec(None))
        .unwrap_err();
    assert!(h.iter().all(|&v| v == 9.0));
    linear
        .forward(&m[1..], &weights, &mut h[1..], false, &mut ws, exec(None))
        .unwrap_err();
    assert!(Linear::<f64>::new(&s, Form::Major, Method::Grouped, 3).is_err());
}

const ENGINES: [Engine; 7] = [
    Engine::Loop,
    Engine::SegPoly,
    Engine::Tile,
    Engine::Padded,
    Engine::Grouped(GroupedExecution::Auto),
    Engine::Grouped(GroupedExecution::PerJob),
    Engine::Grouped(GroupedExecution::Fused),
];

fn products<T: Num>(groups: &Groups, row: &[i32], rows: usize, engines: &[Engine], tolerance: f64) {
    let e = groups.edges();
    let (y, h): (Vec<T>, Vec<T>) = (values(e * M, 1), values(rows * F, 2));
    let bar_phi: Vec<T> = values(groups.count * M * F, 3);
    let f = moment::Inputs { y: &y, h: &h, row };
    let mut phi = vec![0.0; bar_phi.len()];
    let (mut bar_h, mut bar_y) = (vec![0.0; e * F], vec![0.0; e * M]);
    for e in 0..e {
        let (g, r) = (groups.of_edge[e] as usize, row[e] as usize);
        for (m, k) in (0..M * F).map(|i| (i / F, i % F)) {
            let (y, h) = (y[e * M + m].to_f64(), h[r * F + k].to_f64());
            let bar = bar_phi[(g * M + m) * F + k].to_f64();
            phi[(g * M + m) * F + k] += y * h;
            bar_h[e * F + k] += bar * y;
            bar_y[e * M + m] += bar * h;
        }
    }
    let pools = [pool(1).unwrap(), pool(4).unwrap()];
    for (&engine, pool) in engines
        .iter()
        .flat_map(|e| pools.iter().map(move |p| (e, p)))
    {
        let plan = Moment::<T>::new(engine, groups, row).unwrap();
        let (mut ws, exec) = (moment::Workspace::default(), || exec(pool.as_ref()));
        let close = |got: &[T], want: &[f64], old: f64| {
            for (g, w) in got.iter().zip(want) {
                let e = (g.to_f64() - w - old).abs();
                assert!(e <= tolerance, "{engine:?}: {e}");
            }
        };
        let mut out = vec![T::from_f64(f64::NAN); phi.len()];
        plan.forward(groups, &f, &mut out, false, &mut ws, exec())
            .unwrap();
        close(&out, &phi, 0.0);
        out.fill(T::from_f64(0.5));
        plan.forward(groups, &f, &mut out, true, &mut ws, exec())
            .unwrap();
        close(&out, &phi, 0.5);
        let mut bars = [
            vec![T::from_f64(f64::NAN); e * F],
            vec![T::from_f64(f64::NAN); e * M],
        ];
        let [to_h, to_y] = &mut bars;
        plan.reverse(groups, &f, &bar_phi, to_h, to_y, &mut ws, exec())
            .unwrap();
        close(&bars[0], &bar_h, 0.0);
        close(&bars[1], &bar_y, 0.0);
    }
}

#[test]
fn every_moment_engine_equals_the_loops() {
    // Every tail length, an empty group first, in the middle and at the end.
    let degrees = [0usize, 1, 3, 7, 0, 16, 31, 46, 65, 0];
    let key = || {
        degrees
            .iter()
            .enumerate()
            .flat_map(|(g, &d)| vec![g as i32; d])
    };
    let sorted = Groups::new(key().collect(), degrees.len()).unwrap();
    let own: Vec<i32> = (0..sorted.edges() as i32).collect();
    products::<f64>(&sorted, &own, own.len(), &ENGINES, 1e-12);
    products::<f32>(&sorted, &own, own.len(), &ENGINES, 2e-4);
    // Edges out of order, two edges per radial row.
    let mut mixed: Vec<i32> = key().collect();
    mixed.sort_by_key(|&g| (g * 7) % 10);
    let n = mixed.len();
    let mixed: Vec<i32> = (0..n).map(|i| mixed[i * 5 % n]).collect();
    assert_ne!(n % 5, 0, "the stride visits every edge");
    let shared: Vec<i32> = (0..n as i32).map(|e| e / 2).collect();
    let groups = Groups::new(mixed, degrees.len()).unwrap();
    assert!(groups.runs.perm().is_some());
    products::<f64>(&groups, &shared, n.div_ceil(2), &ENGINES, 1e-12);
    products::<f32>(&groups, &shared, n.div_ceil(2), &ENGINES, 2e-4);
    // Equal groups have a batched route; no groups at all have nothing to do.
    let equal = Groups::uniform(31, 6).unwrap();
    let own: Vec<i32> = (0..equal.edges() as i32).collect();
    let runs = [Engine::Grouped(GroupedExecution::StridedRuns)];
    products::<f64>(&equal, &own, own.len(), &runs, 1e-12);
    for count in [0, 3] {
        products::<f64>(&Groups::uniform(0, count).unwrap(), &[], 0, &ENGINES, 0.0);
    }
}

#[test]
fn groups_are_receiver_and_species_pairs() {
    let g = Graph::mixed([1, 1, 2]);
    let mut t = Topology::new();
    t.update(&(&g).into()).unwrap();
    let (groups, pairs) = Groups::by_species(&t, &g.species).unwrap();
    for (e, &k) in groups.of_edge.iter().enumerate() {
        assert_eq!(pairs[k as usize], (g.dst[e], g.species[g.src[e] as usize]));
    }
    let edges: usize = groups.histogram().iter().map(|(d, n)| d * n).sum();
    assert_eq!(edges, g.src.len());
    assert!(groups.histogram().len() > 3, "the degrees vary");
}
