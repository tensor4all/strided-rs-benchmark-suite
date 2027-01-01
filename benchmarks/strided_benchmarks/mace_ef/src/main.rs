//! Driver without external checkouts: `smoke`, `check DIR`, `time DIR`.

use mace_ef::check::{replay, require_pass, Gate, Stats};
use mace_ef::fixture::{order_by, Directory, Fixture, Real};
use mace_ef::measure::{stage, Counting};
use mace_ef::replay::{dot_rows, Plan};
use mace_ef::{smoke::smoke, Result};
use std::path::Path;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const USAGE: &str = "usage: mace-ef smoke | check DIR | time DIR [SAMPLES]";

fn print(case: &str, dtype: &str, stats: &[Stats]) {
    for s in stats {
        println!(
            "{}",
            serde_json::json!({"case": case, "dtype": dtype, "stats": s})
        );
    }
}

fn check<T: Real>(dir: &Path) -> Result<()> {
    let f = Fixture::<T>::load(&Directory(dir))?;
    let gate = if f.manifest.generated.is_some() {
        Gate::Normalized
    } else {
        Gate::TermScaled
    };
    let stats = replay(&f, gate)?;
    print(&f.manifest.case, T::DTYPE, &stats);
    require_pass(&stats)
}

/// Every stage of the scalar replay on its own, then the two whole layers.
fn time<T: Real>(dir: &Path, samples: usize) -> Result<()> {
    let f = Fixture::<T>::load(&Directory(dir))?;
    let plan = Plan::new(&f);
    let (x, g) = (plan.pack_x(&f.x), plan.pack_out(&f.bar_m));
    let m = plan.traverse_forward(&f, &x);
    let (_, bar_w) = plan.reverse_split(&f);
    let stages = [
        stage("prepare: plan", 1, samples, || Plan::new(&f)),
        stage("topology: both orders", 1, samples, || {
            (order_by(&f.dst), order_by(&f.src))
        }),
        stage("pack: x", 1, samples, || plan.pack_x(&f.x)),
        stage("pack: bar_m", 1, samples, || plan.pack_out(&f.bar_m)),
        stage("unpack: m", 1, samples, || plan.unpack_out(&m)),
        stage("traverse: forward", 1, samples, || {
            plan.traverse_forward(&f, &x)
        }),
        stage("traverse: reverse", 1, samples, || {
            plan.traverse_reverse(&f, &x, &g, None).bar_r
        }),
        stage("dot: bar_w . dw/dr", 1, samples, || dot_rows(&f, &bar_w)),
        stage("layer: forward", 1, samples, || plan.forward(&f)),
        stage("layer: reverse, fused", 1, samples, || {
            plan.reverse(&f).bar_r
        }),
        stage("layer: reverse, split + dot", 1, samples, || {
            plan.reverse_split(&f).0.bar_r
        }),
    ];
    for s in &stages {
        let c = &f.manifest;
        println!(
            "{}",
            serde_json::json!({"case": c.case, "dtype": T::DTYPE, "side": "scalar",
                "threads": 1, "stage": s})
        );
    }
    Ok(())
}

fn dtype(dir: &Path) -> Result<String> {
    let text = std::fs::read_to_string(dir.join("manifest.json")).map_err(|e| e.to_string())?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    Ok(value["dtype"].as_str().unwrap_or_default().to_string())
}

fn run() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["smoke"] => {
            for (dtype, stats) in smoke()? {
                print("smoke", dtype, &stats);
            }
            Ok(())
        }
        ["check", dir] => match dtype(Path::new(dir))?.as_str() {
            "f32" => check::<f32>(Path::new(dir)),
            _ => check::<f64>(Path::new(dir)),
        },
        ["time", dir, ref rest @ ..] => {
            let samples = match rest {
                [] => 15,
                [n] => n.parse().ok().filter(|&n| n > 0).ok_or(USAGE)?,
                _ => return Err(USAGE.into()),
            };
            match dtype(Path::new(dir))?.as_str() {
                "f32" => time::<f32>(Path::new(dir), samples),
                _ => time::<f64>(Path::new(dir), samples),
            }
        }
        _ => Err(USAGE.into()),
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("mace-ef: {e}");
        std::process::exit(1);
    }
}
