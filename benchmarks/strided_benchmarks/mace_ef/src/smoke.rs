//! The embedded generated case, and the faults a reader has to reject.
//!
//! The golden outputs were computed by `scripts/make_smoke.py` from the defining
//! sums, independently of [`crate::replay`]. No file, network or model is used.

use crate::check::{replay, require_pass, Gate, Stats};
use crate::fixture::{Fixture, Manifest, Source};
use crate::Result;
use std::collections::BTreeMap;

macro_rules! files {
    ($($name:literal),* $(,)?) => {
        [$(($name, include_bytes!(concat!("../fixtures/smoke-v1/", $name)).as_slice())),*]
    };
}

/// An in-memory fixture whose bytes a test may damage.
#[derive(Clone)]
pub struct Embedded(pub BTreeMap<String, Vec<u8>>);

impl Embedded {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        let files = files![
            "manifest.json",
            "species.bin",
            "src.bin",
            "dst.bin",
            "image.bin",
            "vector.bin",
            "cell.bin",
            "positions.bin",
            "row.bin",
            "forward_order.bin",
            "reverse_order.bin",
            "production_order.bin",
            "x.bin",
            "y.bin",
            "w.bin",
            "w_slope.bin",
            "bar_m.bin",
            "m.bin",
            "bar_x.bin",
            "bar_y.bin",
            "bar_r.bin",
        ];
        Self(
            files
                .into_iter()
                .map(|(n, b)| (n.to_string(), b.to_vec()))
                .collect(),
        )
    }

    pub fn manifest(&self) -> Manifest {
        serde_json::from_slice(&self.0["manifest.json"]).expect("embedded manifest")
    }

    /// Edit the manifest and store it back.
    pub fn edit(&mut self, change: impl FnOnce(&mut Manifest)) {
        let mut m = self.manifest();
        change(&mut m);
        let text = serde_json::to_vec(&m).expect("serializable manifest");
        self.0.insert("manifest.json".into(), text);
    }

    /// Replace an array and keep its checksum valid.
    pub fn replace(&mut self, name: &str, bytes: Vec<u8>) {
        let sum = crate::fixture::sha256(&bytes);
        self.0.insert(format!("{name}.bin"), bytes);
        self.edit(|m| m.arrays.get_mut(name).expect("array").sha256 = sum);
    }
}

impl Source for Embedded {
    fn read(&self, name: &str) -> Result<Vec<u8>> {
        self.0
            .get(name)
            .cloned()
            .ok_or_else(|| format!("missing array file {name}"))
    }
}

fn run(source: &Embedded) -> Result<Vec<Stats>> {
    let f = Fixture::<f64>::load(source)?;
    let stats = replay(&f, Gate::Normalized)?;
    require_pass(&stats)?;
    Ok(stats)
}

/// Every fault with a fragment of the message that has to name it.
pub fn faults() -> Vec<(&'static str, &'static str, Embedded)> {
    let mut all = Vec::new();
    let mut fault = |name, message, change: &dyn Fn(&mut Embedded)| {
        let mut e = Embedded::new();
        change(&mut e);
        all.push((name, message, e));
    };
    fault("permutation of another graph", "stale permutation", &|e| {
        e.edit(|m| m.orders_graph_sha256 = crate::fixture::sha256(b"older graph"));
    });
    fault(
        "permutation not grouped by receiver",
        "stale permutation",
        &|e| {
            let other = e.0["reverse_order.bin"].clone();
            e.replace("forward_order", other);
        },
    );
    fault("repeated edge ID", "repeated", &|e| {
        let mut b = e.0["forward_order.bin"].clone();
        b.copy_within(0..4, 4);
        e.replace("forward_order", b);
    });
    fault("truncated array", "truncated", &|e| {
        let mut b = e.0["bar_m.bin"].clone();
        b.truncate(b.len() - 8);
        e.replace("bar_m", b);
    });
    fault("damaged array", "checksum", &|e| {
        e.0.get_mut("x.bin").expect("x")[3] ^= 1;
    });
    fault("missing array", "missing array", &|e| {
        e.edit(|m| {
            m.arrays.remove("bar_r");
        });
    });
    fault(
        "path outside the directory",
        "leaves the fixture directory",
        &|e| {
            e.edit(|m| m.arrays.get_mut("x").expect("x").file = "../x.bin".into());
        },
    );
    fault("stride overflow", "extent overflow", &|e| {
        e.edit(|m| m.arrays.get_mut("x").expect("x").strides[0] = usize::MAX);
    });
    fault("nonfinite input", "nonfinite", &|e| {
        let mut b = e.0["x.bin"].clone();
        b[..8].copy_from_slice(&f64::NAN.to_le_bytes());
        e.replace("x", b);
    });
    fault("wrong normalization", "failed its gate", &|e| {
        e.edit(|m| m.paths[3].path_weight = 1.0);
    });
    fault("radial fallback", "radial fallback", &|e| {
        e.edit(|m| {
            m.route.requested_radial = "hermite".into();
            m.route.radial_path = "direct_analytic_native_fp32".into();
        });
    });
    fault("stress output", "stress", &|e| {
        e.edit(|m| m.route.stress = true)
    });
    fault("atom moved after the capture", "frame hash", &|e| {
        let mut b = e.0["positions.bin"].clone();
        b[..8].copy_from_slice(&0.25f64.to_le_bytes());
        e.replace("positions", b);
    });
    all
}

/// Run the case in f64 and f32 and require that every fault is rejected.
pub fn smoke() -> Result<Vec<(&'static str, Vec<Stats>)>> {
    let source = Embedded::new();
    let double = run(&source)?;
    let single = replay(
        &Fixture::<f64>::load(&source)?.cast::<f32>(),
        Gate::Normalized,
    )?;
    require_pass(&single)?;
    for (name, message, damaged) in faults() {
        match run(&damaged) {
            Ok(_) => return Err(format!("accepted a case with: {name}")),
            Err(e) if e.contains(message) => {}
            Err(e) => return Err(format!("{name}: rejected for another reason: {e}")),
        }
    }
    Ok(vec![("f64", double), ("f32", single)])
}
