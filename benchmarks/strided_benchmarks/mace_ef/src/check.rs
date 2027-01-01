//! Error statistics and the accuracy gates, fixed before any candidate ran.
//!
//! * A normalized generated case uses the absolute-plus-relative fixture gate.
//! * A captured tensor is not normalized, so an element is compared with the sum
//!   of the absolute terms that contribute to it, at the same relative factor.
//!
//! Energy and forces have their own limits; `scripts/check_ef.py` applies them.

use crate::fixture::{Fixture, Real};
use crate::replay::{absolute, Plan};
use crate::Result;
use serde::Serialize;

/// `(absolute, relative)` limits of a dtype.
pub fn limits(dtype: &str) -> (f64, f64) {
    if dtype == "f64" {
        (1e-11, 1e-10)
    } else {
        (1e-5, 1e-4)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// `|error| <= absolute + relative * |reference|`
    Normalized,
    /// `|error| <= relative * sum |terms|`
    TermScaled,
}

#[derive(Clone, Debug, Serialize)]
pub struct Stats {
    pub quantity: String,
    pub elements: usize,
    pub max_abs_error: f64,
    pub relative_l2: f64,
    pub max_abs_reference: f64,
    /// Largest sum of absolute contributing terms.
    pub max_term_sum: f64,
    /// Largest `|error| / sum |terms|`.
    pub max_error_over_terms: f64,
    /// Largest `|error| / limit`; at most one passes.
    pub worst_gate_ratio: f64,
    pub pass: bool,
}

/// Expected term sums of every output.
pub struct Scales {
    pub m: Vec<f64>,
    pub bar_x: Vec<f64>,
    pub bar_y: Vec<f64>,
    pub bar_r: Vec<f64>,
}

impl Scales {
    pub fn new<T: Real>(f: &Fixture<T>) -> Self {
        let a = absolute(f);
        let plan = Plan::new(&a);
        let r = plan.reverse(&a);
        Self {
            m: plan.forward(&a),
            bar_x: r.bar_x,
            bar_y: r.bar_y,
            bar_r: r.bar_r,
        }
    }
}

/// Compare `value` with `reference`; equal order is the caller's duty.
pub fn compare<A: Real, B: Real>(
    quantity: &str,
    gate: Gate,
    dtype: &str,
    value: &[A],
    reference: &[B],
    terms: &[f64],
) -> Result<Stats> {
    if value.len() != reference.len() || value.len() != terms.len() {
        return Err(format!(
            "{quantity}: {} values, {} references, {} scales",
            value.len(),
            reference.len(),
            terms.len()
        ));
    }
    let (abs, rel) = limits(dtype);
    let mut s = Stats {
        quantity: quantity.into(),
        elements: value.len(),
        max_abs_error: 0.0,
        relative_l2: 0.0,
        max_abs_reference: 0.0,
        max_term_sum: 0.0,
        max_error_over_terms: 0.0,
        worst_gate_ratio: 0.0,
        pass: true,
    };
    let (mut e2, mut r2) = (0.0, 0.0);
    for ((&v, &r), &t) in value.iter().zip(reference).zip(terms) {
        let (v, r) = (v.to_f64(), r.to_f64());
        if !v.is_finite() || !r.is_finite() {
            return Err(format!("{quantity}: nonfinite value"));
        }
        let error = (v - r).abs();
        let limit = match gate {
            Gate::Normalized => abs + rel * r.abs(),
            Gate::TermScaled => rel * t,
        };
        // An element without contributing terms has to be exactly equal.
        let ratio = |by: f64| if error == 0.0 { 0.0 } else { error / by };
        e2 += error * error;
        r2 += r * r;
        s.max_abs_error = s.max_abs_error.max(error);
        s.max_abs_reference = s.max_abs_reference.max(r.abs());
        s.max_term_sum = s.max_term_sum.max(t);
        s.max_error_over_terms = s.max_error_over_terms.max(ratio(t));
        s.worst_gate_ratio = s.worst_gate_ratio.max(ratio(limit));
    }
    s.relative_l2 = if e2 == 0.0 { 0.0 } else { (e2 / r2).sqrt() };
    s.pass = s.worst_gate_ratio <= 1.0;
    Ok(s)
}

/// Replay a case both ways and compare with its recorded outputs.
pub fn replay<T: Real>(f: &Fixture<T>, gate: Gate) -> Result<Vec<Stats>> {
    let plan = Plan::new(f);
    let scale = Scales::new(f);
    let (fused, (split, _)) = (plan.reverse(f), plan.reverse_split(f));
    let m = plan.forward(f);
    let d = T::DTYPE;
    Ok(vec![
        compare("m", gate, d, &m, &f.m, &scale.m)?,
        compare("bar_x", gate, d, &fused.bar_x, &f.bar_x, &scale.bar_x)?,
        compare("bar_y", gate, d, &fused.bar_y, &f.bar_y, &scale.bar_y)?,
        compare("bar_r", gate, d, &fused.bar_r, &f.bar_r, &scale.bar_r)?,
        compare(
            "bar_x (split)",
            gate,
            d,
            &split.bar_x,
            &f.bar_x,
            &scale.bar_x,
        )?,
        compare(
            "bar_y (split)",
            gate,
            d,
            &split.bar_y,
            &f.bar_y,
            &scale.bar_y,
        )?,
        compare(
            "bar_r (split dot)",
            gate,
            d,
            &split.bar_r,
            &f.bar_r,
            &scale.bar_r,
        )?,
    ])
}

/// Fail with the first rejected quantity.
pub fn require_pass(stats: &[Stats]) -> Result<()> {
    match stats.iter().find(|s| !s.pass) {
        None => Ok(()),
        Some(s) => Err(format!(
            "{} failed its gate: max error {:.3e}, {:.3e} times the limit",
            s.quantity, s.max_abs_error, s.worst_gate_ratio
        )),
    }
}
