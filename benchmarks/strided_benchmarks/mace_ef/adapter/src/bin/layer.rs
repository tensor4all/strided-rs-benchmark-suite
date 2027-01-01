//! The second interaction alone: capture it, check it, time it.
//!
//! ```text
//! layer capture MODEL INPUT FRAME DTYPE RADIAL THREADS OUT_DIR
//! layer check   MODEL FIXTURE THREADS
//! layer time    MODEL FIXTURE THREADS llmlip|scalar [SAMPLES]
//! ```
//!
//! `time` measures one side per process, so that a paired campaign can
//! alternate the sides. Every stage that converts a layout is reported on its
//! own and is included in the `layer:` totals of both sides.

use llmlip::mace_lite::ef_capture::{self, AnyTensors, Capture, Layer1Kernel, Tensors};
use llmlip::{LlmlipModel, MaceLiteModel, PreparedPredictionWorkspace as Workspace};
use mace_ef::check::{compare, replay, require_pass, Gate, Scales, Stats};
use mace_ef::fixture::*;
use mace_ef::measure::{stage, Counting, Stage};
use mace_ef::replay::{dot, dot_rows, Plan};
use mace_ef::Result;
use mace_ef_llmlip::*;
use rayon::prelude::*;
use serde_json::json;
use std::path::Path;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Edges of the inner-loop cell.
const TILE: usize = 64;

fn mace(m: &Model) -> Result<&MaceLiteModel> {
    match &m.model {
        LlmlipModel::MaceLite(inner) => Ok(inner),
        _ => Err("not a MACE model".into()),
    }
}

/// Gather rows of `width` elements.
fn gather<T: Copy>(data: &[T], width: usize, rows: impl Iterator<Item = usize>) -> Vec<T> {
    rows.flat_map(|r| data[r * width..(r + 1) * width].iter().copied())
        .collect()
}

/// Rows in production order back to edge-ID order.
fn by_id<T: Real>(data: &[T], width: usize, production: &[u32]) -> Vec<T> {
    let mut out = vec![T::default(); data.len()];
    for (row, &id) in data.chunks_exact(width).zip(production) {
        let id = id as usize;
        out[id * width..(id + 1) * width].copy_from_slice(row);
    }
    out
}

fn strings<C: FromIterator<(String, String)>>(pairs: &[(&str, &str)]) -> C {
    let own = |&(a, b): &(&str, &str)| (a.to_string(), b.to_string());
    pairs.iter().map(own).collect()
}

fn capture(args: &[&str]) -> Result<()> {
    let [model, input, frame, dt, radial, threads, out] = args else {
        return Err("layer capture MODEL INPUT FRAME DTYPE RADIAL THREADS OUT_DIR".into());
    };
    let threads = workers(threads)?;
    let m = load(Path::new(model))?;
    let (frames, structure_sha256) = frames(Path::new(input))?;
    let frame: usize = frame.parse().map_err(|_| "bad frame number")?;
    let s = frames.get(frame).ok_or("no such frame")?;
    let d = dtype(dt)?;
    let call = || energy_forces(&m, s, d, radial, &mut Workspace::new());

    // The armed call has to give the bits of the calls around it.
    let before = call()?;
    ef_capture::arm();
    let armed = call();
    let captured = ef_capture::take();
    let (armed, after) = (armed?, call()?);
    let neutral = before.same_bits(&armed) && armed.same_bits(&after) && before.path == armed.path;
    require(neutral, || {
        "the capture changed the result or the route".into()
    })?;
    let c = captured.ok_or("the production call never reached the hook")?;
    require(c.threads == threads, || "unexpected worker count".into())?;

    // IDs come from the sorted edges, not from the order production used.
    let key = |e: &llmlip::Edge| (e.src as u32, e.dst as u32, e.shift);
    let mut ids: Vec<usize> = (0..c.edges.len()).collect();
    ids.sort_by_key(|&p| key(&c.edges[p]));
    let g = Graph::new(c.edges.iter().map(key).collect());
    require(g == graph(s, m.cutoff)?, || {
        "the production edges differ from the reference neighbor list".into()
    })?;
    let mut production_order = vec![0u32; ids.len()];
    for (id, &p) in ids.iter().enumerate() {
        production_order[p] = id as u32;
    }

    let positions: Vec<f64> = s.positions.iter().flatten().copied().collect();
    let cell: Vec<f64> = match &s.cell {
        Some(cell) if s.pbc == [true; 3] => [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
            .into_iter()
            .flat_map(|v| cell.cartesian_shift(v))
            .collect(),
        _ => Vec::new(),
    };
    let species: Vec<u32> = c.atomic_numbers.iter().map(|&z| z as u32).collect();
    let paths: Vec<CouplingPath> = c
        .paths
        .iter()
        .map(|p| CouplingPath {
            x_base: p.x_base,
            x_dim: p.x_dim,
            y_base: p.y_base,
            y_dim: p.y_dim,
            out_base: p.out_base,
            out_dim: p.out_dim,
            w_base: p.w_base,
            path_weight: p.path_weight,
            cg: p.cg.clone(),
        })
        .collect();
    let widest = |f: &dyn Fn(&CouplingPath) -> usize| paths.iter().map(f).max().unwrap_or_default();
    let counts = Counts {
        nodes: species.len(),
        edges: c.edges.len(),
        rows: c.row_map.iter().max().map_or(0, |&r| r as usize + 1),
        channels: c.channels,
        x_width: widest(&|p| p.x_base + p.x_dim * c.channels),
        y_width: widest(&|p| p.y_base + p.y_dim),
        out_width: widest(&|p| p.out_base + p.out_dim * c.channels),
        w_width: widest(&|p| p.w_base + c.channels),
        production_rows: c.production_rows,
    };
    let suite = std::env::var("MACE_EF_SUITE_REVISION").unwrap_or_else(|_| "unknown".into());
    let stem = Path::new(input).file_stem().unwrap_or_default();
    let manifest = Manifest {
        schema: SCHEMA.into(),
        case: format!("{}-{frame}-{dt}-{threads}T", stem.to_string_lossy()),
        generated: None,
        sources: strings(&[
            ("llmlip", REVISION),
            ("suite", &suite),
            ("rustc", RUSTC),
            ("target", TARGET),
        ]),
        export_sha256: strings(&EXPORT),
        structure_sha256,
        frame_sha256: frame_sha256(&cell, s.pbc, &species, &positions, m.cutoff),
        frame,
        dtype: dt.to_string(),
        units: strings(&[
            ("energy", "eV"),
            ("length", "angstrom"),
            ("force", "eV/angstrom"),
        ]),
        pbc: s.pbc,
        cutoff: m.cutoff,
        image_convention: IMAGE_CONVENTION.into(),
        message_boundary: MESSAGE_BOUNDARY.into(),
        counts,
        route: Route {
            requested_radial: radial.to_string(),
            radial_path: armed.path.into(),
            signatures: c.route.clone(),
            threads,
            cpu_features: cpu_features(),
            stress: false,
        },
        graph_sha256: g.sha256(),
        orders_graph_sha256: g.sha256(),
        paths,
        energy: Some(armed.energy),
        arrays: Default::default(),
    };
    let domain = Domain {
        manifest,
        graph: g,
        ids,
        production_order,
        species,
        cell,
        positions,
        forces: armed.forces.iter().flatten().copied().collect(),
    };
    match &c.tensors {
        AnyTensors::F32(t) => domain.store(t, &c, Path::new(out)),
        AnyTensors::F64(t) => domain.store(t, &c, Path::new(out)),
    }
}

/// Everything of a capture that does not depend on its precision.
struct Domain {
    manifest: Manifest,
    graph: Graph,
    /// Production position of every edge ID.
    ids: Vec<usize>,
    production_order: Vec<u32>,
    species: Vec<u32>,
    cell: Vec<f64>,
    positions: Vec<f64>,
    forces: Vec<f64>,
}

impl Domain {
    fn store<T: Real>(self, t: &Tensors<T>, c: &Capture, out: &Path) -> Result<()> {
        let y_width = self.manifest.counts.y_width;
        let ids = || self.ids.iter().copied();
        let f = Fixture {
            row: gather(&c.row_map, 1, ids()),
            vector: ids().flat_map(|p| c.edges[p].vector).collect(),
            forward_order: order_by(&self.graph.dst),
            reverse_order: order_by(&self.graph.src),
            x: t.x.clone(),
            y: gather(&t.y, y_width, ids()),
            w: t.w.clone(),
            w_slope: t.w_slope.clone(),
            bar_m: t.bar_m.clone(),
            m: t.m.clone(),
            bar_x: t.bar_x.clone(),
            bar_y: gather(&t.bar_y, y_width, ids()),
            bar_r: gather(&t.bar_r, 1, ids()),
            manifest: self.manifest,
            src: self.graph.src,
            dst: self.graph.dst,
            image: self.graph.image,
            production_order: self.production_order,
            species: self.species,
            cell: self.cell,
            positions: self.positions,
            forces: self.forces,
        };
        f.save(out)?;
        // What a reader will see, with every check of the format.
        let m = Fixture::<T>::load(&Directory(out))?.manifest;
        println!(
            "{}",
            json!({
                "capture": m.case, "neutral": true, "counts": m.counts, "energy_eV": m.energy,
                "route": m.route, "graph_sha256": m.graph_sha256,
            })
        );
        Ok(())
    }
}

/// A fixture in the order and with the dense weights the portable kernels take.
struct Production<T> {
    src: Vec<usize>,
    dst: Vec<usize>,
    row: Vec<usize>,
    y: Vec<T>,
    w: Vec<T>,
}

impl<T: Real> Production<T> {
    fn new(f: &Fixture<T>) -> Self {
        let c = &f.manifest.counts;
        let ids = || f.production_order.iter().map(|&e| e as usize);
        let row: Vec<usize> = ids().map(|e| f.row[e] as usize).collect();
        Self {
            src: ids().map(|e| f.src[e] as usize).collect(),
            dst: ids().map(|e| f.dst[e] as usize).collect(),
            y: gather(&f.y, c.y_width, ids()),
            w: expand(&f.w, c.w_width, &row),
            row,
        }
    }
}

/// One dense weight row per edge, in parallel like the production expansion.
fn expand<T: Real>(rows: &[T], width: usize, map: &[usize]) -> Vec<T> {
    let mut out = vec![T::default(); map.len() * width];
    out.par_chunks_mut(width)
        .zip(map)
        .for_each(|(to, &r)| to.copy_from_slice(&rows[r * width..(r + 1) * width]));
    out
}

fn same<T: Real>(a: &[T], b: &[T]) -> bool {
    let bits = |v: T| v.to_f64().to_bits();
    a.len() == b.len() && a.iter().zip(b).all(|(&a, &b)| bits(a) == bits(b))
}

/// The coefficients of a fixture have to be those of the loaded plan.
fn check_plan(mace: &MaceLiteModel, m: &Manifest) -> Result<()> {
    let (channels, paths) = ef_capture::layer1_paths(mace).map_err(|e| e.to_string())?;
    let equal = channels == m.counts.channels
        && paths.len() == m.paths.len()
        && paths.iter().zip(&m.paths).all(|(a, b)| {
            (a.x_base, a.x_dim, a.y_base, a.y_dim) == (b.x_base, b.x_dim, b.y_base, b.y_dim)
                && (a.out_base, a.out_dim, a.w_base) == (b.out_base, b.out_dim, b.w_base)
                && a.path_weight == b.path_weight
                && a.cg == b.cg
        });
    require(equal, || {
        "the coupling coefficients differ from the model's plan".into()
    })
}

fn check<T: Real + Layer1Kernel>(m: &Model, f: &Fixture<T>, threads: usize) -> Result<()> {
    let (mace, c) = (mace(m)?, &f.manifest.counts);
    check_plan(mace, &f.manifest)?;
    let p = Production::new(f);
    let scale = Scales::new(f);
    let error = |e: llmlip::MaceLiteError| e.to_string();
    let (x, g) = (&f.x, &f.bar_m);
    let forward = T::forward(mace, x, &p.y, &p.w, &p.src, &p.dst, c.nodes).map_err(error)?;
    let whole = T::reverse_production(mace, x, &p.y, &p.w, &p.src, &p.dst, g).map_err(error)?;
    let split = T::reverse_split(mace, x, &p.y, &p.w, &p.src, &p.dst, g).map_err(error)?;
    let id = |v: &[T], width| by_id(v, width, &f.production_order);
    let (whole_y, split_y) = (id(&whole.bar_y, c.y_width), id(&split.bar_y, c.y_width));
    // The production radial reverse never sees dw/dr, so this tests both.
    let bar_r = dot_rows(f, &id(&split.bar_w, c.w_width));

    let case = &f.manifest.case;
    let mut all: Vec<Stats> = Vec::new();
    let mut exact = true;
    let mut row = |side: &str, bits: Option<bool>, s: Stats| {
        println!(
            "{}",
            json!({"case": case, "dtype": T::DTYPE, "threads": threads, "side": side,
                "bitwise_equal_to_capture": bits, "stats": s})
        );
        exact &= bits != Some(false);
        all.push(s);
    };
    let gate = |name, value: &[T], reference: &[T], terms: &[f64]| {
        compare(name, Gate::TermScaled, T::DTYPE, value, reference, terms)
    };
    let kernel = "llmlip, production branch";
    let bits = Some(same(&forward, &f.m));
    row(kernel, bits, gate("m", &forward, &f.m, &scale.m)?);
    let bits = Some(same(&whole.bar_x, &f.bar_x));
    row(
        kernel,
        bits,
        gate("bar_x", &whole.bar_x, &f.bar_x, &scale.bar_x)?,
    );
    let bits = Some(same(&whole_y, &f.bar_y));
    row(
        kernel,
        bits,
        gate("bar_y", &whole_y, &f.bar_y, &scale.bar_y)?,
    );
    let kernel = "llmlip, split bar_w + dot";
    row(
        kernel,
        None,
        gate("bar_x", &split.bar_x, &f.bar_x, &scale.bar_x)?,
    );
    row(
        kernel,
        None,
        gate("bar_y", &split_y, &f.bar_y, &scale.bar_y)?,
    );
    let s = compare(
        "bar_r",
        Gate::TermScaled,
        T::DTYPE,
        &bar_r,
        &f.bar_r,
        &scale.bar_r,
    )?;
    row(kernel, None, s);
    for s in replay(f, Gate::TermScaled)? {
        row("scalar", None, s);
    }
    require(exact || threads != f.manifest.route.threads, || {
        "the replayed production kernel does not reproduce the captured bits".into()
    })?;
    require_pass(&all)
}

/// `TILE` edges, each with its own gathered sender, cotangent and output row, so
/// that only the contraction is left. Setup and layout conversion are outside.
fn inner<T: Real + Layer1Kernel>(
    mace: &MaceLiteModel,
    f: &Fixture<T>,
    llmlip: bool,
    samples: usize,
) -> [Stage; 2] {
    let c = &f.manifest.counts;
    let n = TILE.min(c.edges);
    let ids: Vec<usize> = (0..n).map(|k| k * (c.edges / n)).collect();
    let node = |v: &[u32]| -> Vec<usize> { ids.iter().map(|&e| v[e] as usize).collect() };
    let x = gather(&f.x, c.x_width, node(&f.src).into_iter());
    let g = gather(&f.bar_m, c.out_width, node(&f.dst).into_iter());
    let y = gather(&f.y, c.y_width, ids.iter().copied());
    let w = gather(&f.w, c.w_width, node(&f.row).into_iter());
    let own: Vec<usize> = (0..n).collect();
    let (forward, reverse) = ("inner: forward", "inner: reverse with bar_w");
    if llmlip {
        return [
            stage(forward, 20, samples, || {
                T::forward(mace, &x, &y, &w, &own, &own, n).map(|m| m.len())
            }),
            stage(reverse, 20, samples, || {
                T::reverse_split(mace, &x, &y, &w, &own, &own, &g).map(|r| r.bar_w.len())
            }),
        ];
    }
    let plan = Plan::new(f);
    let (x, g) = (plan.pack_x(&x), plan.pack_out(&g));
    let zeros = |width: usize| vec![T::default(); n * width];
    [
        stage(forward, 20, samples, || {
            let (mut m, mut tmp) = (zeros(c.out_width), Vec::new());
            for (e, m) in m.chunks_exact_mut(c.out_width).enumerate() {
                let (x, y) = (&x[e * c.x_width..], &y[e * c.y_width..]);
                plan.edge_forward(x, y, &w[e * c.w_width..], m, &mut tmp);
            }
            m
        }),
        stage(reverse, 20, samples, || {
            let (mut bx, mut by) = (zeros(c.x_width), zeros(c.y_width));
            let (mut bw, mut tmp) = (zeros(c.w_width), Vec::new());
            for e in 0..n {
                plan.edge_reverse(
                    &x[e * c.x_width..],
                    &y[e * c.y_width..],
                    &w[e * c.w_width..],
                    &g[e * c.out_width..],
                    &mut bx[e * c.x_width..],
                    &mut by[e * c.y_width..],
                    &mut bw[e * c.w_width..],
                    &mut tmp,
                );
            }
            (bx, by, bw)
        }),
    ]
}

fn llmlip_stages<T: Real + Layer1Kernel>(
    mace: &MaceLiteModel,
    f: &Fixture<T>,
    samples: usize,
) -> Result<Vec<Stage>> {
    let c = &f.manifest.counts;
    let (p, width) = (Production::new(f), c.w_width);
    let (x, g) = (&f.x, &f.bar_m);
    let forward = |w: &[T]| T::forward(mace, x, &p.y, w, &p.src, &p.dst, c.nodes);
    let split = || T::reverse_split(mace, x, &p.y, &p.w, &p.src, &p.dst, g);
    let whole = || T::reverse_production(mace, x, &p.y, &p.w, &p.src, &p.dst, g);
    let contract = |bar_w: &[T]| -> Vec<T> {
        let row = |(b, &r): (&[T], &usize)| dot(b, &f.w_slope[r * width..(r + 1) * width]);
        bar_w.par_chunks(width).zip(&p.row).map(row).collect()
    };
    let error = |e: llmlip::MaceLiteError| e.to_string();
    forward(&p.w).map_err(error)?;
    whole().map_err(error)?;
    let bar_w = split().map_err(error)?.bar_w;
    Ok(vec![
        stage("pack: expand w", 1, samples, || expand(&f.w, width, &p.row)),
        stage("kernel: forward", 1, samples, || forward(&p.w).is_ok()),
        stage("kernel: reverse, production branch", 1, samples, || {
            whole().is_ok()
        }),
        stage("kernel: reverse, split", 1, samples, || split().is_ok()),
        stage("dot: bar_w . dw/dr", 1, samples, || contract(&bar_w)),
        stage("layer: forward", 1, samples, || {
            forward(&expand(&f.w, width, &p.row)).is_ok()
        }),
        // Production keeps the expanded weights of the forward for this.
        stage("layer: reverse, split + dot", 1, samples, || {
            split().map(|r| contract(&r.bar_w)).is_ok()
        }),
    ])
}

fn scalar_stages<T: Real>(f: &Fixture<T>, samples: usize) -> Vec<Stage> {
    let plan = Plan::new(f);
    let (x, g) = (plan.pack_x(&f.x), plan.pack_out(&f.bar_m));
    vec![
        stage("prepare: plan", 1, samples, || Plan::new(f)),
        stage("topology: both orders", 1, samples, || {
            (order_by(&f.dst), order_by(&f.src))
        }),
        stage("pack: x and bar_m", 1, samples, || {
            (plan.pack_x(&f.x), plan.pack_out(&f.bar_m))
        }),
        stage("kernel: forward", 1, samples, || {
            plan.traverse_forward(f, &x)
        }),
        stage("kernel: reverse, fused", 1, samples, || {
            plan.traverse_reverse(f, &x, &g, None).bar_r
        }),
        stage("layer: forward", 1, samples, || plan.forward(f)),
        stage("layer: reverse, fused", 1, samples, || {
            plan.reverse(f).bar_r
        }),
        stage("layer: reverse, split + dot", 1, samples, || {
            plan.reverse_split(f).0.bar_r
        }),
    ]
}

fn time<T: Real + Layer1Kernel>(
    m: &Model,
    f: &Fixture<T>,
    threads: usize,
    side: &str,
    samples: usize,
) -> Result<()> {
    let mace = mace(m)?;
    check_plan(mace, &f.manifest)?;
    let mut stages = match side {
        "llmlip" => llmlip_stages(mace, f, samples)?,
        "scalar" => {
            require(threads == 1, || "the scalar replay has one worker".into())?;
            scalar_stages(f, samples)
        }
        _ => return Err(format!("unknown side {side}")),
    };
    if threads == 1 {
        stages.extend(inner(mace, f, side == "llmlip", 200));
    }
    for s in &mut stages {
        if s.stage.starts_with("inner") {
            s.samples_ms.clear(); // 200 short samples; the quantiles stay
        }
        println!(
            "{}",
            json!({"side": side, "case": f.manifest.case, "dtype": T::DTYPE, "threads": threads,
                "llmlip": REVISION, "rustc": RUSTC, "stage": s})
        );
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let (mode, rest) = args
        .split_first()
        .ok_or("usage: layer capture|check|time ...")?;
    if *mode == "capture" {
        return capture(rest);
    }
    let [model, dir, threads, rest @ ..] = rest else {
        return Err("usage: layer check|time MODEL FIXTURE THREADS ...".into());
    };
    let threads = workers(threads)?;
    let m = load(Path::new(model))?;
    let source = Directory(Path::new(dir));
    let manifest: Manifest =
        serde_json::from_slice(&source.read("manifest.json")?).map_err(|e| e.to_string())?;
    let revision = manifest.sources.get("llmlip").map(String::as_str);
    require(revision == Some(REVISION), || {
        "the fixture comes from another llmlip revision".into()
    })?;
    let single = manifest.dtype == "f32";
    match (*mode, rest) {
        ("check", []) if single => check::<f32>(&m, &Fixture::load(&source)?, threads),
        ("check", []) => check::<f64>(&m, &Fixture::load(&source)?, threads),
        ("time", [side, rest @ ..]) => {
            clean_environment()?;
            let samples = rest
                .first()
                .map_or(Ok(9), |n| n.parse())
                .map_err(|_| "bad samples")?;
            require(samples > 0, || "samples must be positive".into())?;
            if single {
                time::<f32>(&m, &Fixture::load(&source)?, threads, side, samples)
            } else {
                time::<f64>(&m, &Fixture::load(&source)?, threads, side, samples)
            }
        }
        _ => Err("usage: layer capture|check|time ...".into()),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("layer: {e}");
        std::process::exit(1);
    }
}
