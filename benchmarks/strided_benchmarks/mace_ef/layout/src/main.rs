//! Driver of the layout study. Every line of output is one JSON record.
//!
//! CASE is a captured fixture directory (silicon and water of the parent page)
//! or a generated one: `mixed`, `star`, and for `moment` also `d=N`.

use cpueinsum::GroupedExecution;
use mace_ef::check::{require_pass, Stats};
use mace_ef::fixture::{Directory, Element, Fixture};
use mace_ef::measure::{stage, Counting, Stage};
use mace_ef_layout::case::{fixture, noise, Graph};
use mace_ef_layout::conv::Cotangents;
use mace_ef_layout::force::harmonics;
use mace_ef_layout::layer::{find, Layer, Workspace, SIDES};
use mace_ef_layout::lifecycle::{frames, sequence};
use mace_ef_layout::moment::{self, Engine, Groups, Moment, F, M};
use mace_ef_layout::pack::Form;
use mace_ef_layout::topology::Topology;
use mace_ef_layout::verify::Case;
use mace_ef_layout::{exec, pool, text, Num, Result};
use serde_json::{json, Value};
use std::path::Path;
use strided_basic::Pool;

#[global_allocator]
static ALLOCATOR: Counting = Counting;

const USAGE: &str = "usage: mace-ef-layout MODE CASE DTYPE THREADS [SIDE] [SAMPLES]
  sequence CASE=-        the changing-graph sequence, checked and counted
  check    CASE          every side against explicit loops (and the capture)
  degrees  CASE          edges per receiver and sender species
  topology CASE          refresh of the record
  pack     CASE          message conversions alone
  layer    CASE  SIDE    the joined layer and its stages
  moment   CASE  ENGINE  loop segpoly tile padded auto perjob fused runs";

/// Channels of the model.
const CHANNELS: usize = 128;

struct Run<'a> {
    mode: &'a str,
    case: &'a str,
    threads: usize,
    side: &'a str,
    samples: usize,
}

fn graph(name: &str) -> Option<Graph> {
    match name {
        "mixed" => Some(Graph::mixed([3, 3, 2])),
        "star" => Some(Graph::star(1000)),
        _ => None,
    }
}

fn load<T: Num>(name: &str) -> Result<Case<T>> {
    Case::new(match graph(name) {
        Some(g) => fixture(&g, CHANNELS, 1),
        None => Fixture::load(&Directory(Path::new(name)))?,
    })
}

impl Run<'_> {
    fn print<T: Num>(&self, name: &str, more: Value) {
        let mut line = json!({"mode": self.mode, "case": name, "threads": self.threads,
            "dtype": <T as Element>::DTYPE, "side": self.side});
        let (to, from) = (line.as_object_mut().expect("object"), more);
        to.extend(from.as_object().expect("object").clone());
        println!("{line}");
    }

    fn stage<T: Num>(&self, name: &str, s: &Stage) {
        self.print::<T>(name, json!({"stage": s}));
    }

    fn run<T: Num>(&self) -> Result<()> {
        let pool = pool(self.threads)?;
        let pool = pool.as_ref();
        match self.mode {
            "sequence" => self.sequence::<T>(pool),
            "moment" => self.moment::<T>(pool),
            "check" => self.check::<T>(pool),
            "degrees" => {
                let case = load::<T>(self.case)?;
                let (groups, _) = Groups::by_species(&case.t, &case.f.species)?;
                let receivers: Vec<usize> = case
                    .t
                    .receivers()
                    .ptr()
                    .windows(2)
                    .map(|p| p[1] - p[0])
                    .collect();
                let name = &case.f.manifest.case;
                self.print::<T>(name, json!({"nodes": case.t.nodes(), "edges": case.t.len(),
                    "radial_rows": case.t.first().len(), "captured_rows": case.f.manifest.counts.rows,
                    "groups": groups.count, "histogram": groups.histogram(),
                    "longest_receiver_run": receivers.iter().max(),
                    "isolated": receivers.iter().filter(|&&d| d == 0).count()}));
                Ok(())
            }
            "topology" => self.topology(&load::<T>(self.case)?),
            "pack" => self.pack(&load::<T>(self.case)?, pool),
            "layer" => self.layer(&load::<T>(self.case)?, pool),
            _ => Err(USAGE.into()),
        }
    }

    fn check<T: Num>(&self, pool: Option<&Pool>) -> Result<()> {
        let case = load::<T>(self.case)?;
        let name = case.f.manifest.case.clone();
        let captured = case.f.manifest.generated.is_none() && graph(self.case).is_none();
        let (reference, mut all) = (case.reference(), Vec::<Stats>::new());
        for side in SIDES {
            all.extend(case.check(side, &reference, pool)?);
            if captured {
                all.extend(case.check_capture(side, pool)?);
            }
        }
        for s in &all {
            self.print::<T>(&name, json!({"stats": s}));
        }
        if captured {
            // The harmonics the force test relies on are those of the model.
            let y = case
                .f
                .vector
                .chunks_exact(3)
                .flat_map(|d| harmonics([d[0], d[1], d[2]]).1);
            let worst = y
                .zip(&case.f.y)
                .map(|(a, b)| (a - b.to_f64()).abs())
                .fold(0.0, f64::max);
            self.print::<T>(&name, json!({"harmonics_max_abs_error": worst}));
            if worst > if T::SIZE == 4 { 2e-6 } else { 1e-12 } {
                return Err(format!("the harmonics differ by {worst}"));
            }
        }
        require_pass(&all)
    }

    fn sequence<T: Num>(&self, pool: Option<&Pool>) -> Result<()> {
        // Bits, builds and growth of the whole layer.
        for side in SIDES {
            for step in sequence::<T>(side, CHANNELS, pool)? {
                self.print::<T>(step.frame, json!({"layer": side.name, "step": step}));
            }
        }
        // Allocations and bytes of the record alone: first pass, then again.
        let mut record = Topology::new();
        for pass in ["first pass", "second pass", "third pass"] {
            for (name, g) in frames() {
                let s = count(|| record.update(&(&g).into()).map(|_| ()))?;
                self.print::<T>(
                    name,
                    json!({"record": pass, "alloc_calls": s.0, "alloc_bytes": s.1}),
                );
            }
        }
        Ok(())
    }

    /// Index updates do not depend on the element type or the workers.
    fn topology<T: Num>(&self, case: &Case<T>) -> Result<()> {
        let (name, n) = (&case.f.manifest.case, self.samples);
        let f = &case.f;
        let a = Graph {
            cell: [f.cell.first(), f.cell.get(4), f.cell.get(8)].map(|v| v.copied().unwrap_or(0.0)),
            positions: f
                .positions
                .chunks_exact(3)
                .map(|p| [p[0], p[1], p[2]])
                .collect(),
            species: f.species.clone(),
            src: f.src.clone(),
            dst: f.dst.clone(),
            image: f.image.clone(),
            vector: f.vector.clone(),
        };
        let mut moved = a.clone();
        for (i, v) in moved.vector.iter_mut().enumerate() {
            *v += 1e-3 * (noise(23, (i / 3) as u64) - 0.5);
        }
        let shuffled = a.shuffled(5);
        let mut t = Topology::new();
        t.update(&(&a).into())?;
        self.stage::<T>(
            name,
            &timed("record: unchanged", 1, n, || t.update(&(&a).into())),
        );
        let mut flip = false;
        let mut other = |b: &Graph, t: &mut Topology| {
            flip = !flip;
            t.update(&if flip { b } else { &a }.into())
        };
        self.stage::<T>(
            name,
            &timed("record: moved", 4, n, || other(&moved, &mut t)),
        );
        t.update(&(&a).into())?;
        self.stage::<T>(
            name,
            &timed("record: reordered", 4, n, || other(&shuffled, &mut t)),
        );
        let new = || {
            let mut t = Topology::new();
            t.update(&(&a).into()).map(|_| t)
        };
        self.stage::<T>(name, &timed("record: new", 1, n, new));
        let both = || {
            let run = |key| strided_basic::RunIndex::from_dest(key, t.nodes());
            run(t.src())
                .and_then(|a| Ok((a, run(t.dst())?)))
                .map_err(text)
        };
        self.stage::<T>(name, &timed("two new run indexes alone", 1, n, both));
        Ok(())
    }

    fn pack<T: Num>(&self, case: &Case<T>, pool: Option<&Pool>) -> Result<()> {
        let (s, name) = (&case.shape, &case.f.manifest.case);
        let mut out = vec![T::default(); case.f.m.len()];
        let bytes = out.len() * T::SIZE;
        for form in [Form::Major, Form::Order, Form::Split] {
            for (dir, call) in [("pack", true), ("unpack", false)] {
                let s = stage(&format!("{dir}: {form:?}"), 2, self.samples, || {
                    if call {
                        s.pack(form, &case.f.bar_m, &mut out, exec(pool));
                    } else {
                        s.unpack(form, &case.f.bar_m, &mut out, exec(pool));
                    }
                });
                self.print::<T>(name, json!({"stage": s, "bytes_written": bytes}));
            }
        }
        let s = stage("copy", 2, self.samples, || {
            out.copy_from_slice(&case.f.bar_m)
        });
        self.print::<T>(name, json!({"stage": s, "bytes_written": bytes}));
        Ok(())
    }

    fn layer<T: Num>(&self, case: &Case<T>, pool: Option<&Pool>) -> Result<()> {
        let (c, side) = (&case.f.manifest.counts, find(self.side)?);
        let (name, n, t, f) = (&case.f.manifest.case, self.samples, &case.t, case.inputs());
        let layer = Layer::new(&case.f.manifest.paths, c.channels, c.nodes, side)?;
        let mut ws = Workspace::default();
        let zero = |n: usize| vec![T::default(); n];
        let (mut h, mut m) = (zero(case.bar_h.len()), zero(c.nodes * case.shape.width()));
        let mut bars = [zero(f.x.len()), zero(f.y.len()), zero(t.len())];
        let w = &case.weights;
        let forward = |ws: &mut _, h: &mut [T]| layer.forward(t, &f, w, h, false, ws, exec(pool));
        let reverse = |ws: &mut _, [x, y, r]: &mut [Vec<T>; 3]| {
            let bars = Cotangents {
                bar_x: x,
                bar_y: y,
                bar_r: r,
            };
            layer.reverse(t, &f, w, &case.bar_h, bars, ws, exec(pool))
        };
        // Both directions once per sample: what a gate is applied to.
        let total = timed("layer: total", 2, n, || {
            forward(&mut ws, &mut h).and_then(|()| reverse(&mut ws, &mut bars))
        });
        let held = ws.bytes();
        self.print::<T>(
            name,
            json!({"stage": total, "workspace_bytes": held,
            "traffic": layer.linear.traffic()}),
        );
        self.stage::<T>(
            name,
            &timed("layer: forward", 1, n, || forward(&mut ws, &mut h)),
        );
        self.stage::<T>(
            name,
            &timed("layer: reverse", 1, n, || reverse(&mut ws, &mut bars)),
        );
        let s = timed("conv: forward", 1, n, || {
            layer
                .conv
                .forward(t, &f, &mut m, false, &mut ws.conv, exec(pool))
        });
        self.stage::<T>(name, &s);
        let s = timed("linear: forward", 1, n, || {
            layer
                .linear
                .forward(&m, w, &mut h, false, &mut ws.linear, exec(pool))
        });
        self.stage::<T>(name, &s);
        let s = timed("linear: reverse", 1, n, || {
            layer
                .linear
                .reverse(&case.bar_h, w, &mut m, &mut ws.linear, exec(pool))
        });
        self.stage::<T>(name, &s);
        let s = timed("conv: reverse", 1, n, || {
            let [x, y, r] = &mut bars;
            let bars = Cotangents {
                bar_x: x,
                bar_y: y,
                bar_r: r,
            };
            layer
                .conv
                .reverse(t, &f, &m, bars, &mut ws.conv, exec(pool))
        });
        self.stage::<T>(name, &s);
        Ok(())
    }

    fn moment<T: Num>(&self, pool: Option<&Pool>) -> Result<()> {
        let engine = match self.side {
            "loop" => Engine::Loop,
            "segpoly" => Engine::SegPoly,
            "tile" => Engine::Tile,
            "padded" => Engine::Padded,
            "auto" => Engine::Grouped(GroupedExecution::Auto),
            "perjob" => Engine::Grouped(GroupedExecution::PerJob),
            "fused" => Engine::Grouped(GroupedExecution::Fused),
            "runs" => Engine::Grouped(GroupedExecution::StridedRuns),
            _ => return Err(USAGE.into()),
        };
        let random = |n: usize, seed| -> Vec<T> {
            (0..n)
                .map(|i| T::from_f64(2.0 * noise(seed, i as u64) - 1.0))
                .collect()
        };
        let (name, groups, row, y) = if let Some(d) = self.case.strip_prefix("d=") {
            let d: usize = d.parse().map_err(text)?;
            // About as many edges as Si128, already in group order.
            let groups = Groups::uniform(d, if d == 0 { 128 } else { 5888usize.div_ceil(d) })?;
            let row = (0..groups.edges() as i32).collect();
            let y = random(M * groups.edges(), 1);
            (self.case.to_string(), groups, row, y)
        } else {
            let case = load::<T>(self.case)?;
            let (groups, _) = Groups::by_species(&case.t, &case.f.species)?;
            (
                case.f.manifest.case.clone(),
                groups,
                case.t.row().to_vec(),
                case.f.y,
            )
        };
        let rows = row.iter().max().map_or(0, |&r| r as usize + 1);
        let (h, bar_phi) = (random(F * rows, 2), random(M * F * groups.count, 3));
        let f = moment::Inputs {
            y: &y,
            h: &h,
            row: &row,
        };
        let setup = timed("moment: setup", 1, 21, || {
            Moment::<T>::new(engine, &groups, &row)
        });
        let plan = Moment::<T>::new(engine, &groups, &row)?;
        let mut ws = moment::Workspace::default();
        let mut phi = bar_phi.clone();
        let (mut bar_h, mut bar_y) = (vec![T::default(); F * groups.edges()], y.clone());
        let n = self.samples;
        self.stage::<T>(&name, &setup);
        let s = timed("moment: forward", 2, n, || {
            plan.forward(&groups, &f, &mut phi, false, &mut ws, exec(pool))
        });
        self.stage::<T>(&name, &s);
        let s = timed("moment: reverse", 2, n, || {
            plan.reverse(
                &groups,
                &f,
                &bar_phi,
                &mut bar_h,
                &mut bar_y,
                &mut ws,
                exec(pool),
            )
        });
        self.stage::<T>(&name, &s);
        let s = timed("moment: total", 1, n, || {
            plan.forward(&groups, &f, &mut phi, false, &mut ws, exec(pool))?;
            plan.reverse(
                &groups,
                &f,
                &bar_phi,
                &mut bar_h,
                &mut bar_y,
                &mut ws,
                exec(pool),
            )
        });
        let selected = plan.selected().map(|s| format!("{s:?}"));
        self.print::<T>(
            &name,
            json!({"stage": s, "workspace_bytes": ws.bytes(),
            "work": plan.work(&groups), "selected": selected}),
        );
        Ok(())
    }
}

/// A stage whose call may fail; a failed sample is not a time.
fn timed<R>(name: &str, warm: usize, samples: usize, mut call: impl FnMut() -> Result<R>) -> Stage {
    stage(name, warm, samples, || match call() {
        Ok(out) => out,
        Err(e) => panic!("{name}: {e}"),
    })
}

/// Allocator calls and bytes of one call.
fn count(call: impl FnOnce() -> Result<()>) -> Result<(u64, u64)> {
    let (mut call, mut out) = (Some(call), Ok(()));
    let s = stage("count", 0, 1, || {
        if let Some(call) = call.take() {
            out = call();
        }
    });
    out.map(|()| (s.alloc_calls, s.alloc_bytes))
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let run = || -> Result<()> {
        let [mode, case, dtype, threads, ref rest @ ..] = args[..] else {
            return Err(USAGE.into());
        };
        let samples = rest.get(1).map_or(Ok(9), |n| n.parse()).map_err(text)?;
        let run = Run {
            mode,
            case,
            threads: threads.parse().map_err(text)?,
            side: rest.first().copied().unwrap_or("-"),
            samples,
        };
        match dtype {
            "f32" => run.run::<f32>(),
            "f64" => run.run::<f64>(),
            _ => Err(USAGE.into()),
        }
    };
    if let Err(e) = run() {
        eprintln!("mace-ef-layout: {e}");
        std::process::exit(1);
    }
}
