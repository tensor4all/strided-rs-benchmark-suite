//! The full two-layer energy and force call, built without the capture hooks.
//!
//! ```text
//! ef run  MODEL INPUT DTYPE RADIAL THREADS OUT.jsonl [REPETITIONS]
//! ef time MODEL INPUT DTYPE RADIAL THREADS [SAMPLES]
//! ```
//!
//! `run` writes one row per frame for `scripts/check_ef.py`. `time` measures the
//! first frame: preparation, topology, unchanged coordinates, the 12-frame moved
//! sequence, reordered atoms and a changed graph. Neither reads a fixture, so a
//! captured activation cannot enter a full evaluation.

use llmlip::{PreparedPredictionWorkspace as Workspace, Structure};
use mace_ef::fixture::require;
use mace_ef::measure::{stage, Counting, Stage};
use mace_ef::Result;
use mace_ef_llmlip::*;
use serde_json::{json, Value};
use std::io::Write;
use std::path::Path;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const SEQUENCE: usize = 12;

/// The predeclared displacement of frame `frame` of the moved sequence.
fn moved(s: &Structure, frame: usize) -> Structure {
    let mut out = s.clone();
    for (i, v) in out.positions.iter_mut().flatten().enumerate() {
        *v += 0.02 * (0.37 * frame as f64 + 0.73 * i as f64).sin();
    }
    out
}

/// The same atoms in reverse order.
fn reordered(s: &Structure) -> Structure {
    let mut out = s.clone();
    out.species.reverse();
    out.positions.reverse();
    out
}

fn run(args: &[&str]) -> Result<()> {
    let [model, input, dt, radial, threads, out, rest @ ..] = args else {
        return Err("ef run MODEL INPUT DTYPE RADIAL THREADS OUT.jsonl [REPETITIONS]".into());
    };
    let reps: usize = rest
        .first()
        .map_or(Ok(1), |n| n.parse())
        .map_err(|_| "bad repetitions")?;
    require(reps > 0, || "repetitions must be positive".into())?;
    let threads = workers(threads)?;
    let m = load(Path::new(model))?;
    let (frames, subset) = frames(Path::new(input))?;
    let file = std::fs::File::create_new(out).map_err(|e| format!("{out}: {e}"))?;
    let mut file = std::io::BufWriter::new(file);
    for (index, s) in frames.iter().enumerate() {
        let g = graph(s, m.cutoff)?;
        let mut ws = Workspace::new();
        let mut first: Option<Ef> = None;
        let mut samples = Vec::new();
        for _ in 0..reps {
            let start = std::time::Instant::now();
            let r = energy_forces(&m, s, dtype(dt)?, radial, &mut ws)?;
            samples.push(start.elapsed().as_secs_f64() * 1e3);
            match &first {
                Some(f) => require(f.same_bits(&r), || "a repetition differs".into())?,
                None => first = Some(r),
            }
        }
        let r = first.ok_or("no repetition")?;
        let row = json!({
            "subset_sha256": subset, "index": index, "natoms": s.len(), "species": s.species,
            "dtype": dt, "mode": radial, "path": r.path, "threads": threads,
            "edges": g.src.len(), "graph_sha256": g.sha256(), "llmlip": REVISION,
            "energy": r.energy, "forces": r.forces, "stress": null, "samples_ms": samples,
        });
        writeln!(file, "{row}").map_err(|e| e.to_string())?;
    }
    file.flush().map_err(|e| e.to_string())
}

fn time(args: &[&str]) -> Result<()> {
    let [model, input, dt, radial, threads, rest @ ..] = args else {
        return Err("ef time MODEL INPUT DTYPE RADIAL THREADS [SAMPLES]".into());
    };
    require(!cfg!(feature = "capture"), || {
        "built with the capture hooks; not a timing binary".into()
    })?;
    clean_environment()?;
    let samples: usize = rest
        .first()
        .map_or(Ok(12), |n| n.parse())
        .map_err(|_| "bad samples")?;
    require(samples > 0, || "samples must be positive".into())?;
    let threads = workers(threads)?;
    let m = load(Path::new(model))?;
    let (frames, subset) = frames(Path::new(input))?;
    let s = &frames[0];
    let d = dtype(dt)?;
    let base = graph(s, m.cutoff)?;
    let call = |s: &Structure, ws: &mut Workspace| energy_forces(&m, s, d, radial, ws);
    let cell = json!({
        "side": "llmlip", "input_sha256": subset, "natoms": s.len(), "edges": base.src.len(),
        "dtype": dt, "radial": radial, "threads": threads, "llmlip": REVISION, "rustc": RUSTC,
        "target": TARGET,
    });
    let print = |case: &str, more: Value| {
        let mut row = cell.clone();
        row["case"] = case.into();
        for (k, v) in more.as_object().into_iter().flatten() {
            row[k] = v.clone();
        }
        println!("{row}");
    };
    let report = |case: &str, s: &Stage, extra: Value| {
        print(case, json!({"stage": s, "extra": extra}));
    };

    // The warm-up workspace is dropped, so nothing of it is reused.
    let reference = match call(s, &mut Workspace::new()) {
        Ok(r) => r,
        Err(e) => {
            // An unavailable radial path is a result, never a silent fallback.
            print("unavailable", json!({"reason": e}));
            return Ok(());
        }
    };
    let path = json!({"path": reference.path, "ms": m.load_ms});
    print("prepare: model load", path);
    let t = stage("neighbor list", 1, samples, || graph(s, m.cutoff));
    report("topology: neighbor list", &t, json!({}));
    let prepare = || m.model.prepare_prediction_input_with_options(s, &options());
    let t = stage("prepare input", 1, samples.min(5), || prepare().is_ok());
    report("prepare: prediction input", &t, json!({}));

    // Unchanged coordinates: repeated in one workspace, then with the graph,
    // radial weights and edge features prepared once outside the timing.
    let mut ws = Workspace::new();
    let t = stage("full call", 1, samples, || {
        call(s, &mut ws).map(|r| r.energy)
    });
    report("ef: unchanged coordinates", &t, json!({}));
    let input = prepare().map_err(|e| e.to_string())?;
    let once = || {
        m.model
            .predict_prepared_with_compute_dtype(&input, &options(), d)
    };
    let p = once().map_err(|e| e.to_string())?;
    let p = accept(p, reference.path, radial, s.len())?;
    let t = stage("prepared call", 1, samples, || once().is_ok());
    let de = p.energy - reference.energy;
    report(
        "ef: unchanged, prepared input",
        &t,
        json!({"energy_difference_eV": de}),
    );

    // Every sample is the next frame of the predeclared sequence.
    let sequence: Vec<Structure> = (0..SEQUENCE).map(|f| moved(s, f)).collect();
    let mut same = 0;
    for f in &sequence {
        same += usize::from(graph(f, m.cutoff)? == base);
    }
    let (mut ws, mut calls, mut failed) = (Workspace::new(), 0, false);
    let t = stage("moved frames", 1, SEQUENCE, || {
        // Two untimed calls precede the samples; the first sample is frame 0.
        let r = call(&sequence[(calls + SEQUENCE - 2) % SEQUENCE], &mut ws);
        calls += 1;
        failed |= r.is_err();
        r.map(|r| r.energy)
    });
    require(!failed, || "a moved frame failed".into())?;
    let total: f64 = t.samples_ms.iter().sum();
    let extra = json!({
        "frames_with_the_base_graph": same, "total_ms": total,
        // llmlip has no neighbor cache on this route, so the schedule of the
        // issue (rebuild at frames 0 and 6) cannot be enforced.
        "rebuilds": if cfg!(target_os = "macos") { "not verified" } else { "every frame" },
        "matched_rebuild_schedule": false,
    });
    report("ef: moved sequence", &t, extra);

    // The same physics in another order: remap by atom before comparing.
    let other = reordered(s);
    let mut ws = Workspace::new();
    let r = call(&other, &mut ws)?;
    let (a, b) = (r.forces.iter().rev(), reference.forces.iter());
    let df = a
        .flatten()
        .zip(b.flatten())
        .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
    let t = stage("full call", 1, samples, || {
        call(&other, &mut ws).map(|r| r.energy)
    });
    let extra = json!({
        "energy_difference_eV": (r.energy - reference.energy).abs(),
        "max_force_difference_eV_A": df,
        "same_graph_ids": graph(&other, m.cutoff)? == base,
    });
    report("ef: reordered atoms", &t, extra);

    // One atom far enough away to gain and lose neighbors.
    let mut changed = s.clone();
    changed.positions[0][0] += 0.3;
    let g = graph(&changed, m.cutoff)?;
    let mut ws = Workspace::new();
    let t = stage("full call", 1, samples, || {
        call(&changed, &mut ws).map(|r| r.energy)
    });
    let extra = json!({"new_edges": g.src.len(), "graph_changed": g != base});
    report("ef: changed graph", &t, extra);
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args.split_first() {
        Some((&"run", rest)) => run(rest),
        Some((&"time", rest)) => time(rest),
        _ => Err("usage: ef run|time ...".into()),
    };
    if let Err(e) = result {
        eprintln!("ef: {e}");
        std::process::exit(1);
    }
}
