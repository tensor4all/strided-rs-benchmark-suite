//! What is left between the kernels of the second MACE-MP-0b3 interaction:
//! index updates, copies and small matrix products
//! ([#91](https://github.com/tensor4all/strided-rs-benchmark-suite/issues/91)).
//!
//! * [`case`]: generated periodic, skewed and mixed-species cases;
//! * [`topology`]: the per-frame record with both run indexes and radial rows;
//! * [`conv`]: the sparse convolution and its reverse in `strided-multilinear`;
//! * [`pack`]: block/feature/component order against segment-major orders;
//! * [`linear`]: the projection after the convolution, one matrix per degree;
//! * [`moment`]: the first interaction's products with a variable edge count;
//! * [`layer`]: convolution and projection joined, both directions;
//! * [`force`]: real harmonics, their Jacobian and the force sum;
//! * [`verify`]: a case with its reference, and the comparison of every side;
//! * [`lifecycle`]: one record and one plan followed through changing graphs.

pub mod case;
pub mod conv;
pub mod force;
pub mod layer;
pub mod lifecycle;
pub mod linear;
pub mod moment;
pub mod pack;
pub mod topology;
pub mod verify;

pub use mace_ef::Result;

/// The element types every library here accepts.
pub trait Num:
    mace_ef::fixture::Real + strided_multilinear::SegPolyElem + cpueinsum::Scalar
{
}
impl Num for f32 {}
impl Num for f64 {}

pub fn text<E: std::fmt::Display>(error: E) -> String {
    error.to_string()
}

/// A worker token for `threads`; `None` is the calling thread.
pub fn exec(pool: Option<&strided_basic::Pool>) -> strided_basic::Exec<'_> {
    match pool {
        Some(pool) => strided_basic::Exec::new(pool, pool.width().get()).expect("nonzero budget"),
        None => strided_basic::Exec::serial(),
    }
}

/// The pool of a cell, or `None` for one worker.
pub fn pool(threads: usize) -> Result<Option<strided_basic::Pool>> {
    match threads {
        0 => Err("no workers".into()),
        1 => Ok(None),
        n => strided_basic::Pool::builder()
            .threads(n)
            .build()
            .map(Some)
            .map_err(text),
    }
}

/// Inner product in 16 running sums, a fixed-size loop the compiler vectorizes.
pub fn dot<T: Num>(a: &[T], b: &[T]) -> T {
    let mut sums = [T::default(); 16];
    let (x, y) = (a.chunks_exact(16), b.chunks_exact(16));
    let rest = x.remainder().iter().zip(y.remainder());
    let rest = rest.fold(T::default(), |s, (&a, &b)| s + a * b);
    for (x, y) in x.zip(y) {
        for ((s, &a), &b) in sums.iter_mut().zip(x).zip(y) {
            *s += a * b;
        }
    }
    sums.into_iter().fold(rest, |s, v| s + v)
}

/// A slice whose disjoint parts are written by different workers.
pub(crate) struct Parts<'a, T> {
    pointer: *mut T,
    len: usize,
    _borrow: std::marker::PhantomData<&'a mut [T]>,
}

// SAFETY: access goes through `part`, whose callers keep the ranges disjoint.
unsafe impl<T: Send> Sync for Parts<'_, T> {}

impl<'a, T> Parts<'a, T> {
    pub fn new(data: &'a mut [T]) -> Self {
        Self {
            pointer: data.as_mut_ptr(),
            len: data.len(),
            _borrow: std::marker::PhantomData,
        }
    }

    /// # Safety
    ///
    /// No two live parts may overlap.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, range: std::ops::Range<usize>) -> &mut [T] {
        assert!(range.start <= range.end && range.end <= self.len);
        // SAFETY: inside the borrowed slice; the caller keeps parts disjoint.
        unsafe { std::slice::from_raw_parts_mut(self.pointer.add(range.start), range.len()) }
    }
}
