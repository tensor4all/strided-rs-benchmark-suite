//! Versioned replay (`mace-ef-v1`) of the second MACE-MP-0b3 interaction.
//!
//! * [`fixture`]: the manifest plus flat little-endian arrays, and their checks;
//! * [`replay`]: the direct scalar forward, fused reverse and split reverse;
//! * [`check`]: error statistics and the predeclared accuracy gates;
//! * [`measure`]: allocation counters, effective workers, sample statistics;
//! * [`smoke`]: the embedded generated case and the faults it has to reject.

pub mod check;
pub mod fixture;
pub mod measure;
pub mod replay;
pub mod smoke;

/// Errors are messages for the person running the harness.
pub type Result<T> = std::result::Result<T, String>;
