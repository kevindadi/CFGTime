//! Deterministic multi-threaded execution helpers using `std::thread::scope`.
//!
//! All helpers preserve exact input slice order in their returned results so
//! parallel execution is bit-for-bit deterministic with single-threaded runs.

use std::thread;

/// Minimum slice length before spawning worker threads to avoid thread
/// creation overhead on tiny inputs.
const PARALLEL_THRESHOLD: usize = 8;

/// Returns the bounded worker thread count for `len` items.
#[must_use]
fn worker_count(len: usize) -> usize {
    if len < PARALLEL_THRESHOLD {
        return 1;
    }
    thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(len)
}

/// Maps `f` over `items` in parallel chunks while returning results in exact
/// original index order.
#[must_use]
pub(crate) fn map_slice<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let workers = worker_count(items.len());
    if workers <= 1 {
        return items.iter().map(f).collect();
    }
    let chunk_size = items.len().div_ceil(workers);
    let chunks: Vec<Vec<R>> = thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(chunk_size)
            .map(|chunk| {
                let f_ref = &f;
                scope.spawn(move || chunk.iter().map(f_ref).collect::<Vec<R>>())
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("parallel worker thread panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(items.len());
    for chunk in chunks {
        out.extend(chunk);
    }
    out
}

/// Maps `f` mutably over `items` in parallel disjoint chunks while returning
/// results in exact original index order.
#[must_use]
pub(crate) fn map_slice_mut<T, R, F>(items: &mut [T], f: F) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(&mut T) -> R + Sync,
{
    let workers = worker_count(items.len());
    if workers <= 1 {
        return items.iter_mut().map(f).collect();
    }
    let chunk_size = items.len().div_ceil(workers);
    let chunks: Vec<Vec<R>> = thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks_mut(chunk_size)
            .map(|chunk| {
                let f_ref = &f;
                scope.spawn(move || chunk.iter_mut().map(f_ref).collect::<Vec<R>>())
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("parallel worker thread panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(items.len());
    for chunk in chunks {
        out.extend(chunk);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{map_slice, map_slice_mut};

    #[test]
    fn map_slice_is_deterministic_across_sizes() {
        for len in [0_usize, 1, 7, 8, 33, 257] {
            let input: Vec<u64> = (0..u64::try_from(len).expect("len")).collect();
            let expected: Vec<u64> = input.iter().map(|&x| x.wrapping_mul(31) ^ 0x55).collect();
            let actual = map_slice(&input, |&x| x.wrapping_mul(31) ^ 0x55);
            assert_eq!(actual, expected, "mismatch for len={len}");
        }
    }

    #[test]
    fn map_slice_mut_preserves_order_and_mutations() {
        let mut data: Vec<u64> = (0..128).collect();
        let sums = map_slice_mut(&mut data, |x| {
            *x += 10;
            *x * 2
        });
        for i in 0..128_u64 {
            let idx = usize::try_from(i).expect("idx");
            assert_eq!(data[idx], i + 10);
            assert_eq!(sums[idx], (i + 10) * 2);
        }
    }
}
