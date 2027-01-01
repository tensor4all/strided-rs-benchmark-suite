//! The `mace-ef-v1` on-disk format: `manifest.json` plus flat arrays.
//!
//! Each directed edge of a frame is stored once. Its ID is its position in the
//! lexicographic `(src, dst, image)` order, so it depends on neither traversal;
//! `forward_order`, `reverse_order` and `production_order` list IDs.

use crate::Result;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Component, Path};

pub const SCHEMA: &str = "mace-ef-v1";
pub const IMAGE_CONVENTION: &str = "r = position[dst] + image * cell - position[src]";
pub const MESSAGE_BOUNDARY: &str =
    "m: receiver sum before density normalization and the post-convolution linear map; \
     bar_m: dE/dm at the same place, after their reverse";

/// An element type of a stored array.
pub trait Element: Copy + Default + PartialEq + 'static {
    const DTYPE: &'static str;
    const SIZE: usize;
    fn read(bytes: &[u8]) -> Self;
    fn write(self, out: &mut Vec<u8>);
    fn finite(self) -> bool;
}

macro_rules! element {
    ($t:ty, $name:literal, $finite:expr) => {
        impl Element for $t {
            const DTYPE: &'static str = $name;
            const SIZE: usize = std::mem::size_of::<$t>();
            fn read(bytes: &[u8]) -> Self {
                let mut raw = [0; std::mem::size_of::<$t>()];
                raw.copy_from_slice(bytes);
                <$t>::from_le_bytes(raw)
            }
            fn write(self, out: &mut Vec<u8>) {
                out.extend_from_slice(&self.to_le_bytes());
            }
            fn finite(self) -> bool {
                let check: fn($t) -> bool = $finite;
                check(self)
            }
        }
    };
}
element!(f32, "f32", |v| v.is_finite());
element!(f64, "f64", |v| v.is_finite());
element!(u32, "u32", |_| true);
element!(i32, "i32", |_| true);

/// The working precision of a case.
pub trait Real:
    Element
    + Send
    + Sync
    + std::ops::Add<Output = Self>
    + std::ops::Mul<Output = Self>
    + std::ops::AddAssign
{
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
}
impl Real for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
}
impl Real for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
    fn to_f64(self) -> f64 {
        self
    }
}

/// Correctly rounded f64 fields of the manifest. The default parser of
/// serde_json may be off by one unit in the last place.
mod exact {
    use serde::de::{Deserialize, Deserializer, Error};
    use serde_json::value::RawValue;

    fn parse<E: Error>(raw: &RawValue) -> Result<f64, E> {
        raw.get().parse().map_err(E::custom)
    }
    pub fn number<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        parse(&*Box::<RawValue>::deserialize(d)?)
    }
    pub fn optional<'de, D: Deserializer<'de>>(d: D) -> Result<Option<f64>, D::Error> {
        let raw = Option::<Box<RawValue>>::deserialize(d)?;
        raw.map(|r| parse(&r)).transpose()
    }
    type Entry<V> = (usize, usize, usize, V);
    pub fn entries<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Entry<f64>>, D::Error> {
        let raw = Vec::<Entry<Box<RawValue>>>::deserialize(d)?;
        let entry = |(i, j, k, v): Entry<Box<RawValue>>| Ok((i, j, k, parse(&v)?));
        raw.into_iter().map(entry).collect()
    }
}

/// One coupling path. `value * path_weight` is the coefficient of a CG entry.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CouplingPath {
    pub x_base: usize,
    pub x_dim: usize,
    pub y_base: usize,
    pub y_dim: usize,
    pub out_base: usize,
    pub out_dim: usize,
    pub w_base: usize,
    #[serde(deserialize_with = "exact::number")]
    pub path_weight: f64,
    /// `[i, j, k, value]`.
    #[serde(deserialize_with = "exact::entries")]
    pub cg: Vec<(usize, usize, usize, f64)>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArrayEntry {
    pub file: String,
    pub sha256: String,
    pub dtype: String,
    /// In elements, like `strides`.
    pub offset: usize,
    pub dims: Vec<usize>,
    pub strides: Vec<usize>,
    pub order: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Counts {
    pub nodes: usize,
    pub edges: usize,
    pub rows: usize,
    pub channels: usize,
    pub x_width: usize,
    pub y_width: usize,
    pub out_width: usize,
    pub w_width: usize,
    /// Radial rows the production network evaluated for this frame.
    pub production_rows: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Route {
    pub requested_radial: String,
    /// The receipt of the completed evaluation, not the request.
    pub radial_path: String,
    pub signatures: Vec<String>,
    pub threads: usize,
    pub cpu_features: Vec<String>,
    /// The result contained a stress although only energy and forces were asked.
    pub stress: bool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: String,
    pub case: String,
    /// Seed and generator of a generated case, absent for a capture.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated: Option<String>,
    /// Revisions: `llmlip`, `suite`, and `strided_rs` once a candidate exists.
    pub sources: BTreeMap<String, String>,
    pub export_sha256: BTreeMap<String, String>,
    pub structure_sha256: String,
    /// Cell, periodic axes, species, positions and cutoff of this frame.
    pub frame_sha256: String,
    pub frame: usize,
    pub dtype: String,
    pub units: BTreeMap<String, String>,
    pub pbc: [bool; 3],
    #[serde(deserialize_with = "exact::number")]
    pub cutoff: f64,
    pub image_convention: String,
    pub message_boundary: String,
    pub counts: Counts,
    pub route: Route,
    /// Hash of `(src, dst, image)` in ID order.
    pub graph_sha256: String,
    /// The graph the three orders were built for.
    pub orders_graph_sha256: String,
    pub paths: Vec<CouplingPath>,
    /// Total energy of the production call the capture belongs to.
    #[serde(default, deserialize_with = "exact::optional")]
    pub energy: Option<f64>,
    pub arrays: BTreeMap<String, ArrayEntry>,
}

/// A validated case, dense and row-major.
#[derive(Clone, Debug)]
pub struct Fixture<T> {
    pub manifest: Manifest,
    pub species: Vec<u32>,
    pub src: Vec<u32>,
    pub dst: Vec<u32>,
    pub image: Vec<i32>,
    pub vector: Vec<f64>,
    pub cell: Vec<f64>,
    pub positions: Vec<f64>,
    /// Edge ID to compact radial row.
    pub row: Vec<u32>,
    pub forward_order: Vec<u32>,
    pub reverse_order: Vec<u32>,
    pub production_order: Vec<u32>,
    pub x: Vec<T>,
    pub y: Vec<T>,
    pub w: Vec<T>,
    pub w_slope: Vec<T>,
    pub bar_m: Vec<T>,
    pub m: Vec<T>,
    pub bar_x: Vec<T>,
    pub bar_y: Vec<T>,
    pub bar_r: Vec<f64>,
    pub forces: Vec<f64>,
}

pub fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

pub fn require(ok: bool, message: impl FnOnce() -> String) -> Result<()> {
    if ok {
        Ok(())
    } else {
        Err(message())
    }
}

pub fn graph_sha256(src: &[u32], dst: &[u32], image: &[i32]) -> String {
    let mut bytes = Vec::with_capacity(src.len() * 20);
    for e in 0..src.len() {
        src[e].write(&mut bytes);
        dst[e].write(&mut bytes);
        for &s in &image[3 * e..3 * e + 3] {
            s.write(&mut bytes);
        }
    }
    sha256(&bytes)
}

pub fn frame_sha256(
    cell: &[f64],
    pbc: [bool; 3],
    species: &[u32],
    positions: &[f64],
    cutoff: f64,
) -> String {
    let mut bytes = b"mace-ef-frame-v1".to_vec();
    for v in cell.iter().chain(positions).chain([&cutoff]) {
        v.write(&mut bytes);
    }
    bytes.extend(pbc.map(u8::from));
    for &z in species {
        z.write(&mut bytes);
    }
    sha256(&bytes)
}

/// Edge IDs in `(key, ID)` order: what a topology refresh has to rebuild.
pub fn order_by(key: &[u32]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..key.len() as u32).collect();
    order.sort_by_key(|&e| key[e as usize]);
    order
}

/// Which receipts answer which radial request. Everything else is a fallback.
pub fn radial_matches(requested: &str, path: &str) -> bool {
    match requested {
        "direct" => path.starts_with("direct_analytic_"),
        "hermite" => path.starts_with("hermite_1024"),
        "generated" => path == "generated",
        _ => false,
    }
}

/// Where the bytes come from: a directory or the embedded case.
pub trait Source {
    fn read(&self, name: &str) -> Result<Vec<u8>>;
}

/// A fixture directory. Nothing outside it is ever opened.
pub struct Directory<'a>(pub &'a Path);

impl Source for Directory<'_> {
    fn read(&self, name: &str) -> Result<Vec<u8>> {
        let root = self
            .0
            .canonicalize()
            .map_err(|e| format!("{}: {e}", self.0.display()))?;
        let path = root
            .join(name)
            .canonicalize()
            .map_err(|e| format!("missing array file {name}: {e}"))?;
        require(path.starts_with(&root), || {
            format!("{name} leaves the fixture directory")
        })?;
        std::fs::read(&path).map_err(|e| format!("{name}: {e}"))
    }
}

fn array<T: Element>(
    source: &dyn Source,
    manifest: &Manifest,
    name: &str,
    dims: &[usize],
) -> Result<Vec<T>> {
    let entry = manifest
        .arrays
        .get(name)
        .ok_or_else(|| format!("missing array {name}"))?;
    let plain = !entry.file.is_empty()
        && Path::new(&entry.file)
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
    require(plain, || {
        format!("{name}: {} leaves the fixture directory", entry.file)
    })?;
    require(entry.dtype == T::DTYPE, || {
        format!("{name}: dtype {}, expected {}", entry.dtype, T::DTYPE)
    })?;
    require(entry.dims == dims, || {
        format!("{name}: dims {:?}, expected {dims:?}", entry.dims)
    })?;
    require(entry.strides.len() == dims.len(), || {
        format!(
            "{name}: {} strides for {} axes",
            entry.strides.len(),
            dims.len()
        )
    })?;
    let bytes = source.read(&entry.file)?;
    require(bytes.len() % T::SIZE == 0, || {
        format!("{name}: {} bytes is not a whole element count", bytes.len())
    })?;
    let have = bytes.len() / T::SIZE;
    let count = dims
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| format!("{name}: extent overflow"))?;
    if count != 0 {
        let last = dims
            .iter()
            .zip(&entry.strides)
            .try_fold(entry.offset, |at, (&d, &s)| {
                at.checked_add((d - 1).checked_mul(s)?)
            })
            .ok_or_else(|| format!("{name}: extent overflow"))?;
        require(last < have, || {
            format!("{name}: truncated, element {last} of {have} requested")
        })?;
    }
    require(sha256(&bytes) == entry.sha256, || {
        format!("{name}: checksum mismatch")
    })?;
    let mut out = Vec::with_capacity(count);
    let mut index = vec![0usize; dims.len()];
    for _ in 0..count {
        let at = index
            .iter()
            .zip(&entry.strides)
            .fold(entry.offset, |at, (i, s)| at + i * s);
        let value = T::read(&bytes[at * T::SIZE..(at + 1) * T::SIZE]);
        require(value.finite(), || format!("{name}: nonfinite element {at}"))?;
        out.push(value);
        for axis in (0..dims.len()).rev() {
            index[axis] += 1;
            if index[axis] < dims[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    Ok(out)
}

fn check_order(name: &str, order: &[u32], key: Option<&[u32]>) -> Result<()> {
    let mut seen = vec![false; order.len()];
    for &e in order {
        let slot = seen
            .get_mut(e as usize)
            .ok_or_else(|| format!("{name}: edge ID {e} out of range"))?;
        require(!*slot, || format!("{name}: edge ID {e} repeated"))?;
        *slot = true;
    }
    if let Some(key) = key {
        let sorted = order
            .windows(2)
            .all(|p| key[p[0] as usize] <= key[p[1] as usize]);
        require(sorted, || {
            format!("{name}: stale permutation, the traversal is not grouped by its node")
        })?;
    }
    Ok(())
}

fn check_paths(paths: &[CouplingPath], c: &Counts) -> Result<()> {
    require(!paths.is_empty(), || "no coupling paths".into())?;
    for (n, p) in paths.iter().enumerate() {
        let fits = |base: usize, dim: usize, width: usize| {
            dim != 0
                && dim
                    .checked_mul(c.channels)
                    .and_then(|v| v.checked_add(base))
                    .is_some_and(|end| end <= width)
        };
        let ok = fits(p.x_base, p.x_dim, c.x_width)
            && fits(p.out_base, p.out_dim, c.out_width)
            && fits(p.w_base, 1, c.w_width)
            && p.y_dim != 0
            && p.y_base
                .checked_add(p.y_dim)
                .is_some_and(|v| v <= c.y_width)
            && p.path_weight.is_finite()
            && p.cg
                .iter()
                .all(|&(i, j, k, v)| i < p.x_dim && j < p.y_dim && k < p.out_dim && v.is_finite());
        require(ok, || format!("coupling path {n} is out of range"))?;
    }
    Ok(())
}

impl<T: Real> Fixture<T> {
    pub fn load(source: &dyn Source) -> Result<Self> {
        let manifest: Manifest = serde_json::from_slice(&source.read("manifest.json")?)
            .map_err(|e| format!("manifest.json: {e}"))?;
        Self::from_manifest(source, manifest)
    }

    pub fn from_manifest(source: &dyn Source, m: Manifest) -> Result<Self> {
        require(m.schema == SCHEMA, || {
            format!("unknown schema {}", m.schema)
        })?;
        require(m.dtype == T::DTYPE, || {
            format!("case dtype {}, expected {}", m.dtype, T::DTYPE)
        })?;
        for (quantity, unit) in [
            ("energy", "eV"),
            ("length", "angstrom"),
            ("force", "eV/angstrom"),
        ] {
            require(m.units.get(quantity).is_some_and(|u| u == unit), || {
                format!("{quantity} must be in {unit}")
            })?;
        }
        require(
            radial_matches(&m.route.requested_radial, &m.route.radial_path),
            || {
                format!(
                    "radial fallback: requested {}, got {}",
                    m.route.requested_radial, m.route.radial_path
                )
            },
        )?;
        require(!m.route.stress, || "stress in an energy/force case".into())?;
        require(m.route.threads != 0, || "no workers recorded".into())?;
        require(m.image_convention == IMAGE_CONVENTION, || {
            "unknown image convention".into()
        })?;
        require(m.message_boundary == MESSAGE_BOUNDARY, || {
            "unknown message boundary".into()
        })?;
        require(m.energy.is_none_or(f64::is_finite), || {
            "nonfinite energy".into()
        })?;
        let c = m.counts.clone();
        require(c.nodes != 0 && c.edges != 0 && c.channels != 0, || {
            "empty case".into()
        })?;
        check_paths(&m.paths, &c)?;
        let (n, e) = (c.nodes, c.edges);
        let periodic = m.pbc.iter().any(|&p| p);
        let fixture = Self {
            species: array(source, &m, "species", &[n])?,
            src: array(source, &m, "src", &[e])?,
            dst: array(source, &m, "dst", &[e])?,
            image: array(source, &m, "image", &[e, 3])?,
            vector: array(source, &m, "vector", &[e, 3])?,
            cell: if periodic {
                array(source, &m, "cell", &[3, 3])?
            } else {
                Vec::new()
            },
            positions: array(source, &m, "positions", &[n, 3])?,
            row: array(source, &m, "row", &[e])?,
            forward_order: array(source, &m, "forward_order", &[e])?,
            reverse_order: array(source, &m, "reverse_order", &[e])?,
            production_order: array(source, &m, "production_order", &[e])?,
            x: array(source, &m, "x", &[n, c.x_width])?,
            y: array(source, &m, "y", &[e, c.y_width])?,
            w: array(source, &m, "w", &[c.rows, c.w_width])?,
            w_slope: array(source, &m, "w_slope", &[c.rows, c.w_width])?,
            bar_m: array(source, &m, "bar_m", &[n, c.out_width])?,
            m: array(source, &m, "m", &[n, c.out_width])?,
            bar_x: array(source, &m, "bar_x", &[n, c.x_width])?,
            bar_y: array(source, &m, "bar_y", &[e, c.y_width])?,
            bar_r: array(source, &m, "bar_r", &[e])?,
            forces: if m.energy.is_some() {
                array(source, &m, "forces", &[n, 3])?
            } else {
                Vec::new()
            },
            manifest: m,
        };
        fixture.check_graph()?;
        Ok(fixture)
    }

    fn check_graph(&self) -> Result<()> {
        let (m, c) = (&self.manifest, &self.manifest.counts);
        let in_range = |v: &[u32], limit: usize| v.iter().all(|&i| (i as usize) < limit);
        require(
            in_range(&self.src, c.nodes) && in_range(&self.dst, c.nodes),
            || "edge endpoint out of range".into(),
        )?;
        require(in_range(&self.row, c.rows), || {
            "radial row out of range".into()
        })?;
        let mut used = vec![false; c.rows];
        self.row.iter().for_each(|&r| used[r as usize] = true);
        require(used.iter().all(|&u| u), || "unused radial row".into())?;
        let key = |e: usize| (self.src[e], self.dst[e], &self.image[3 * e..3 * e + 3]);
        require((1..c.edges).all(|e| key(e - 1) < key(e)), || {
            "edge IDs are not in strict (src, dst, image) order".into()
        })?;
        let graph = graph_sha256(&self.src, &self.dst, &self.image);
        require(graph == m.graph_sha256, || "graph hash mismatch".into())?;
        require(m.orders_graph_sha256 == graph, || {
            "stale permutation: the orders belong to another graph".into()
        })?;
        check_order("forward_order", &self.forward_order, Some(&self.dst))?;
        check_order("reverse_order", &self.reverse_order, Some(&self.src))?;
        check_order("production_order", &self.production_order, None)?;
        let frame = frame_sha256(&self.cell, m.pbc, &self.species, &self.positions, m.cutoff);
        require(frame == m.frame_sha256, || "frame hash mismatch".into())?;
        for e in 0..c.edges {
            let (s, d) = (self.src[e] as usize, self.dst[e] as usize);
            let mut r2 = 0.0;
            for axis in 0..3 {
                let mut r = self.positions[3 * d + axis] - self.positions[3 * s + axis];
                if !self.cell.is_empty() {
                    for v in 0..3 {
                        r += f64::from(self.image[3 * e + v]) * self.cell[3 * v + axis];
                    }
                }
                require((r - self.vector[3 * e + axis]).abs() <= 1e-10, || {
                    format!("edge {e}: displacement disagrees with its image")
                })?;
                r2 += r * r;
            }
            require(r2 > 0.0 && r2.sqrt() <= m.cutoff, || {
                format!("edge {e}: length outside (0, cutoff]")
            })?;
        }
        Ok(())
    }

    /// The same case in another precision; recorded outputs are converted too.
    pub fn cast<U: Real>(&self) -> Fixture<U> {
        let c = |v: &[T]| {
            v.iter()
                .map(|a| U::from_f64(a.to_f64()))
                .collect::<Vec<U>>()
        };
        let mut manifest = self.manifest.clone();
        manifest.dtype = U::DTYPE.into();
        Fixture {
            manifest,
            species: self.species.clone(),
            src: self.src.clone(),
            dst: self.dst.clone(),
            image: self.image.clone(),
            vector: self.vector.clone(),
            cell: self.cell.clone(),
            positions: self.positions.clone(),
            row: self.row.clone(),
            forward_order: self.forward_order.clone(),
            reverse_order: self.reverse_order.clone(),
            production_order: self.production_order.clone(),
            x: c(&self.x),
            y: c(&self.y),
            w: c(&self.w),
            w_slope: c(&self.w_slope),
            bar_m: c(&self.bar_m),
            m: c(&self.m),
            bar_x: c(&self.bar_x),
            bar_y: c(&self.bar_y),
            bar_r: self.bar_r.clone(),
            forces: self.forces.clone(),
        }
    }

    /// Write a new fixture directory and return the manifest as stored.
    pub fn save(&self, dir: &Path) -> Result<Manifest> {
        std::fs::create_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut m = self.manifest.clone();
        m.arrays.clear();
        let c = m.counts.clone();
        let (n, e) = (c.nodes, c.edges);
        let mut out = Writer {
            dir,
            arrays: BTreeMap::new(),
        };
        out.put("species", &self.species, &[n], "atomic number by atom")?;
        out.put("src", &self.src, &[e], "sender by edge ID")?;
        out.put("dst", &self.dst, &[e], "receiver by edge ID")?;
        out.put("image", &self.image, &[e, 3], "edge ID, cell vector a/b/c")?;
        out.put("vector", &self.vector, &[e, 3], "edge ID, x/y/z")?;
        if !self.cell.is_empty() {
            out.put("cell", &self.cell, &[3, 3], "cell vector, x/y/z")?;
        }
        out.put("positions", &self.positions, &[n, 3], "atom, x/y/z")?;
        out.put("row", &self.row, &[e], "radial row by edge ID")?;
        out.put(
            "forward_order",
            &self.forward_order,
            &[e],
            "edge IDs grouped by receiver",
        )?;
        out.put(
            "reverse_order",
            &self.reverse_order,
            &[e],
            "edge IDs grouped by sender",
        )?;
        out.put(
            "production_order",
            &self.production_order,
            &[e],
            "edge IDs in production order",
        )?;
        let feature = "atom, then per segment [channel][component]";
        let harmonic = "edge ID, real spherical harmonics l = 0, 1, 2, ...";
        let weight = "radial row, [path][channel]";
        out.put("x", &self.x, &[n, c.x_width], feature)?;
        out.put("y", &self.y, &[e, c.y_width], harmonic)?;
        out.put("w", &self.w, &[c.rows, c.w_width], weight)?;
        out.put("w_slope", &self.w_slope, &[c.rows, c.w_width], weight)?;
        out.put("bar_m", &self.bar_m, &[n, c.out_width], feature)?;
        out.put("m", &self.m, &[n, c.out_width], feature)?;
        out.put("bar_x", &self.bar_x, &[n, c.x_width], feature)?;
        out.put("bar_y", &self.bar_y, &[e, c.y_width], harmonic)?;
        out.put(
            "bar_r",
            &self.bar_r,
            &[e],
            "dE/dr through the layer-1 weights, by edge ID",
        )?;
        if !self.forces.is_empty() {
            out.put("forces", &self.forces, &[n, 3], "atom, x/y/z")?;
        }
        m.arrays = out.arrays;
        let mut text = serde_json::to_string_pretty(&m).map_err(|e| e.to_string())?;
        text.push('\n');
        std::fs::write(dir.join("manifest.json"), text).map_err(|e| e.to_string())?;
        Ok(m)
    }
}

struct Writer<'a> {
    dir: &'a Path,
    arrays: BTreeMap<String, ArrayEntry>,
}

impl Writer<'_> {
    fn put<T: Element>(
        &mut self,
        name: &str,
        data: &[T],
        dims: &[usize],
        order: &str,
    ) -> Result<()> {
        require(data.len() == dims.iter().product::<usize>(), || {
            format!("{name}: {} elements for {dims:?}", data.len())
        })?;
        require(data.iter().all(|v| v.finite()), || {
            format!("{name}: nonfinite value")
        })?;
        let mut bytes = Vec::with_capacity(data.len() * T::SIZE);
        data.iter().for_each(|v| v.write(&mut bytes));
        let mut strides = vec![1; dims.len()];
        for axis in (1..dims.len()).rev() {
            strides[axis - 1] = strides[axis] * dims[axis];
        }
        let file = format!("{name}.bin");
        std::fs::write(self.dir.join(&file), &bytes).map_err(|e| format!("{file}: {e}"))?;
        self.arrays.insert(
            name.into(),
            ArrayEntry {
                file,
                sha256: sha256(&bytes),
                dtype: T::DTYPE.into(),
                offset: 0,
                dims: dims.to_vec(),
                strides,
                order: order.into(),
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The manifest keeps every f64 bit although `float_roundtrip` is off.
    #[test]
    fn manifest_numbers_are_exact() {
        let mut default_parser_is_off = 0;
        for i in 1..20_000u32 {
            let v = (f64::from(i) * 0.618).sin() * 700.0;
            let text = format!(
                r#"{{"x_base":0,"x_dim":1,"y_base":0,"y_dim":1,"out_base":0,"out_dim":1,
                    "w_base":0,"path_weight":{v:?},"cg":[[0,0,0,{v:?}]]}}"#
            );
            let p: CouplingPath = serde_json::from_str(&text).unwrap();
            assert_eq!((p.path_weight, p.cg[0].3), (v, v));
            let plain: f64 = serde_json::from_str(&format!("{v:?}")).unwrap();
            default_parser_is_off += u32::from(plain != v);
        }
        // Were this zero, the feature would be on, for llmlip.rs as well.
        assert!(default_parser_is_off > 0);
    }
}
