//! The short gate: embedded case, faults, and a write/read round trip.

use mace_ef::check::{compare, replay, require_pass, Gate};
use mace_ef::fixture::{Directory, Fixture};
use mace_ef::smoke::{faults, smoke, Embedded};

fn case() -> Fixture<f64> {
    Fixture::load(&Embedded::new()).unwrap()
}

#[test]
fn golden_result_and_every_fault() {
    let all = smoke().unwrap();
    assert_eq!(all.len(), 2);
    assert!(all
        .iter()
        .all(|(_, s)| s.len() == 7 && s.iter().all(|s| s.pass)));
    assert_eq!(faults().len(), 13);
}

#[test]
fn case_has_the_advertised_shape() {
    let f = case();
    let n = f.manifest.counts.nodes as u32;
    let degree = |v: u32| f.src.iter().chain(&f.dst).filter(|&&a| a == v).count();
    assert!((0..n).any(|v| degree(v) == 0), "no zero-degree node");
    assert!(f.src.windows(2).any(|p| p[0] == p[1]), "no repeated sender");
    let identity: Vec<u32> = (0..f.src.len() as u32).collect();
    for order in [&f.forward_order, &f.reverse_order, &f.production_order] {
        assert_ne!(order, &identity);
    }
    // The isolated atom receives nothing and sends nothing.
    let (c, v) = (
        &f.manifest.counts,
        (0..n).find(|&v| degree(v) == 0).unwrap() as usize,
    );
    assert!(f.m[v * c.out_width..(v + 1) * c.out_width]
        .iter()
        .all(|&a| a == 0.0));
    assert!(f.bar_x[v * c.x_width..(v + 1) * c.x_width]
        .iter()
        .all(|&a| a == 0.0));
}

#[test]
fn round_trip_through_a_directory() {
    let base = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let dir = base.join(format!("round-trip-{}", std::process::id()));
    let f = case();
    f.save(&dir).unwrap();
    assert!(f.save(&dir).is_err(), "an existing fixture was overwritten");
    let g = Fixture::<f64>::load(&Directory(&dir)).unwrap();
    assert_eq!((&f.x, &f.y, &f.w, &f.bar_r), (&g.x, &g.y, &g.w, &g.bar_r));
    assert!(
        Fixture::<f32>::load(&Directory(&dir)).is_err(),
        "dtype was not checked"
    );
    #[cfg(unix)]
    {
        let outside = base.join(format!("outside-{}", std::process::id()));
        std::fs::rename(dir.join("x.bin"), &outside).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("x.bin")).unwrap();
        let e = Fixture::<f64>::load(&Directory(&dir)).unwrap_err();
        assert!(e.contains("leaves the fixture directory"), "{e}");
        std::fs::remove_file(outside).unwrap();
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn a_wrong_edge_is_seen_by_each_output() {
    // Swap the harmonics of two edges that differ in receiver and radial row.
    let mut f = case();
    assert!(f.dst[1] != f.dst[2] && f.row[1] != f.row[2]);
    for j in 0..16 {
        f.y.swap(16 + j, 32 + j);
    }
    let stats = replay(&f, Gate::Normalized).unwrap();
    for name in ["m", "bar_x", "bar_y", "bar_r"] {
        // bar_y does not read y; it must stay right, the others must fail.
        let s = stats.iter().find(|s| s.quantity == name).unwrap();
        assert_eq!(s.pass, name == "bar_y", "{name}");
    }
    assert!(require_pass(&stats).is_err());
}

#[test]
fn nonfinite_and_missing_values_are_errors() {
    let c = |v: &[f64], r: &[f64]| compare("q", Gate::TermScaled, "f64", v, r, &[1.0]);
    assert!(c(&[f64::NAN], &[1.0]).is_err());
    assert!(c(&[1.0, 2.0], &[1.0]).is_err());
    assert!(c(&[1.0], &[1.0]).unwrap().pass);
    assert!(!c(&[1.0 + 1e-9], &[1.0]).unwrap().pass);
}
