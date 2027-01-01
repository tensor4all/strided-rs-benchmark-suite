//! What the two binaries share: inputs, graphs, predictions and provenance.

use llmlip::{
    LlmlipModel, Mp0bRadialMode, Prediction, PredictionComputeDtype, PredictionOptions,
    PreparedPredictionWorkspace, Structure,
};
use mace_ef::fixture::{graph_sha256, radial_matches, require, sha256};
use mace_ef::Result;
use std::path::Path;

/// The revision this adapter was written for; any other one is refused.
pub const LLMLIP_PIN: &str = "1929f8ab256257331092467f6bf90ebf1e22ba75";
pub const REVISION: &str = env!("LLMLIP_REVISION");
pub const RUSTC: &str = env!("RUSTC_VERSION");
pub const TARGET: &str = env!("BUILD_TARGET");

/// The MACE-MP-0b3 medium export of the issue.
pub const EXPORT: [(&str, &str); 2] = [
    (
        "manifest.toml",
        "66a8f8cbe307253008c970b4ed7535d6e7917c19b276c42305b4b6a792087e61",
    ),
    (
        "mace_lite.json",
        "e16f3b0094af40fae28099d64744c2b3dfb560f36c935e57c0ce73a12e514973",
    ),
];

pub struct Model {
    pub model: LlmlipModel,
    pub cutoff: f64,
    pub load_ms: f64,
}

pub fn load(dir: &Path) -> Result<Model> {
    require(REVISION == LLMLIP_PIN, || {
        format!("built against llmlip {REVISION}, expected {LLMLIP_PIN}")
    })?;
    for (name, expected) in EXPORT {
        let bytes = std::fs::read(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
        require(sha256(&bytes) == expected, || {
            format!("{name}: not the expected export")
        })?;
    }
    let start = std::time::Instant::now();
    let model = LlmlipModel::load(dir).map_err(|e| e.to_string())?;
    let load_ms = start.elapsed().as_secs_f64() * 1e3;
    let LlmlipModel::MaceLite(inner) = &model else {
        return Err("the export is not a MACE model".into());
    };
    Ok(Model {
        cutoff: inner.cutoff(),
        load_ms,
        model,
    })
}

/// The frames of an extxyz file and the hash of the file.
pub fn frames(path: &Path) -> Result<(Vec<Structure>, String)> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let frames = llmlip::read_extxyz_multi(path).map_err(|e| e.to_string())?;
    require(!frames.is_empty(), || "no frame in the input".into())?;
    for (i, s) in frames.iter().enumerate() {
        let whole = s.pbc == [true; 3] || s.pbc == [false; 3];
        require(whole && !s.is_empty(), || {
            format!("frame {i}: empty or partially periodic")
        })?;
    }
    Ok((frames, sha256(&bytes)))
}

pub fn dtype(name: &str) -> Result<PredictionComputeDtype> {
    match name {
        "f32" => Ok(PredictionComputeDtype::Float32),
        "f64" => Ok(PredictionComputeDtype::Float64),
        _ => Err(format!("unknown dtype {name}")),
    }
}

/// Energy and forces only.
pub fn options() -> PredictionOptions {
    PredictionOptions {
        compute_energy: true,
        compute_forces: true,
        compute_stress: false,
        ..PredictionOptions::default()
    }
}

pub struct Ef {
    pub energy: f64,
    pub forces: Vec<[f64; 3]>,
    pub path: &'static str,
}

impl Ef {
    pub fn same_bits(&self, other: &Self) -> bool {
        let bits =
            |f: &Self| -> Vec<u64> { f.forces.iter().flatten().map(|v| v.to_bits()).collect() };
        self.energy.to_bits() == other.energy.to_bits() && bits(self) == bits(other)
    }
}

/// The checks every result passes before anyone looks at it.
pub fn accept(p: Prediction, path: &'static str, radial: &str, atoms: usize) -> Result<Ef> {
    require(radial_matches(radial, path), || {
        format!("radial fallback: requested {radial}, got {path}")
    })?;
    require(p.stress.is_none(), || {
        "stress in an energy/force call".into()
    })?;
    let energy = p.energy.ok_or("no energy")?;
    let forces = p.forces.ok_or("no forces")?;
    require(forces.len() == atoms, || "wrong force count".into())?;
    require(
        energy.is_finite() && forces.iter().flatten().all(|v| v.is_finite()),
        || "nonfinite energy or force".into(),
    )?;
    Ok(Ef {
        energy,
        forces,
        path,
    })
}

/// One full two-layer call; the only inputs are the structure and the model.
pub fn energy_forces(
    m: &Model,
    s: &Structure,
    dtype: PredictionComputeDtype,
    radial: &str,
    workspace: &mut PreparedPredictionWorkspace,
) -> Result<Ef> {
    let mode: Mp0bRadialMode = radial.parse().map_err(|e: &str| e.to_string())?;
    let (p, path) = m
        .model
        .predict_with_radial_mode(s, &options(), dtype, Some(workspace), mode)
        .map_err(|e| e.to_string())?;
    accept(
        p,
        path.ok_or("no radial receipt")?.as_str(),
        radial,
        s.len(),
    )
}

/// The directed edges in ID order, from llmlip's public cell list.
#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    pub image: Vec<i32>,
}

impl Graph {
    pub fn new(mut edges: Vec<(u32, u32, [i32; 3])>) -> Self {
        edges.sort_unstable();
        Self {
            src: edges.iter().map(|e| e.0).collect(),
            dst: edges.iter().map(|e| e.1).collect(),
            image: edges.iter().flat_map(|e| e.2).collect(),
        }
    }
    pub fn sha256(&self) -> String {
        graph_sha256(&self.src, &self.dst, &self.image)
    }
}

pub fn graph(s: &Structure, cutoff: f64) -> Result<Graph> {
    let list = llmlip::neighbor::cell_list_multi_image_neighbor_list(s, cutoff)
        .map_err(|e| e.to_string())?;
    let edge = |e: &llmlip::Edge| (e.src as u32, e.dst as u32, e.shift);
    Ok(Graph::new(list.edges.iter().map(edge).collect()))
}

/// Size the global pool once; `0` is refused rather than meaning "all".
pub fn workers(threads: &str) -> Result<usize> {
    let n: usize = threads
        .parse()
        .map_err(|_| format!("bad thread count {threads}"))?;
    require(n > 0, || "thread count must be positive".into())?;
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| e.to_string())?;
    Ok(n)
}

/// Instruction sets llmlip may select from at run time.
pub fn cpu_features() -> Vec<String> {
    #[allow(unused_mut)]
    let mut found: Vec<String> = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! probe {
            ($($name:tt),*) => { $(if is_x86_feature_detected!($name) { found.push($name.into()); })* };
        }
        probe!("avx2", "fma", "avx512f", "avx512dq", "avx512vl");
    }
    found
}

/// Refuse settings that change the route or add output to a timing.
pub fn clean_environment() -> Result<()> {
    let set: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| k.into_string().ok())
        .filter(|k| k.starts_with("LLMLIP_"))
        .collect();
    require(set.is_empty(), || {
        format!("unset {} before a timing run", set.join(", "))
    })
}
