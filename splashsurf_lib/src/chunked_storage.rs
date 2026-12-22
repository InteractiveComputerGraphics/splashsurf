//! Storage for the results of many parallel tasks in a few large allocations

use std::cell::RefCell;
use std::sync::atomic::{AtomicUsize, Ordering};
use thread_local::ThreadLocal;

/// Append-only storage for many slices of different lengths in a few large chunks
///
/// Conceptually, this is a `Vec<Vec<T>>` whose inner vectors cannot be modified after they were added. The
/// elements of consecutive slices are packed one after the other into chunks with a fixed capacity (at least
/// [`CHUNK_BYTES`](Self::CHUNK_BYTES)). A slice is always contiguous in memory: if it does not fit into the rest of
/// the current chunk, a new chunk is started, which is allocated larger than usual if required. [`push`](Self::push)
/// returns the location of the slice as a [`ChunkedSlice`], a small handle that is used to access it with
/// [`get`](Self::get). The storage does not keep a list of its slices, so the handles have to be stored by the user.
///
/// Compared to other ways of storing many slices:
///  - A `Vec<Vec<T>>` needs one allocation per slice. Allocating and especially freeing many of them is expensive
///    with some allocators (e.g. medium-sized blocks with the default heap of Windows).
///  - A single flat `Vec<T>` with offsets also avoids these allocations and is preferable if the total size is known
///    in advance. Otherwise, it has to copy all previous elements whenever it grows, and the old and the new
///    allocation exist at the same time. Chunks never grow, so elements are never moved after they were added.
///
/// In exchange, the elements of all slices are not available as one contiguous slice, some capacity stays unused at
/// the end of the chunks, and memory is only freed when the whole storage is dropped.
///
/// This fits algorithms that produce many results whose sizes are only known after computing them, and that keep all
/// of them until they are combined in a later step. The storage has no synchronization, parallel algorithms can use
/// one storage per thread (see [`PerThread`]).
pub(crate) struct ChunkedStorage<T> {
    chunks: Vec<Vec<T>>,
}

impl<T> Default for ChunkedStorage<T> {
    fn default() -> Self {
        Self { chunks: Vec::new() }
    }
}

/// Location of a slice in a [`ChunkedStorage`]
#[derive(Copy, Clone, Default)]
pub(crate) struct ChunkedSlice {
    chunk: u32,
    start: usize,
    len: usize,
}

impl<T: Copy> ChunkedStorage<T> {
    /// Minimum size of a chunk in bytes
    ///
    /// Larger than the default thresholds above which glibc (128 KiB) and the default heap of Windows (about
    /// 512 KiB) allocate directly from the operating system, so freeing a chunk returns it directly. Small
    /// compared to the results of a thread (tens to hundreds of MiB for large inputs), so little memory is
    /// wasted at the end of the last chunk.
    const CHUNK_BYTES: usize = 2 * 1024 * 1024;

    /// Appends a copy of the slice to the storage and returns its location
    pub(crate) fn push(&mut self, data: &[T]) -> ChunkedSlice {
        if data.is_empty() {
            return ChunkedSlice::default();
        }
        let fits = self
            .chunks
            .last()
            .is_some_and(|chunk| chunk.capacity() - chunk.len() >= data.len());
        if !fits {
            let capacity = (Self::CHUNK_BYTES / size_of::<T>().max(1)).max(data.len());
            self.chunks.push(Vec::with_capacity(capacity));
        }
        let chunk = self.chunks.len() - 1;
        let storage = &mut self.chunks[chunk];
        let start = storage.len();
        storage.extend_from_slice(data);
        ChunkedSlice {
            chunk: chunk as u32,
            start,
            len: data.len(),
        }
    }

    pub(crate) fn get(&self, slice: ChunkedSlice) -> &[T] {
        if slice.len == 0 {
            return &[];
        }
        &self.chunks[slice.chunk as usize][slice.start..slice.start + slice.len]
    }
}

/// Numbered values per thread, e.g. the storages for the results of the tasks processed by each thread
///
/// The values are created on first use by a thread and numbered in the order of their creation. The number
/// of the value used by a task depends on the scheduling. Results are therefore deterministic only if they
/// are accessed through a list of their locations (number and location in the value) in the order of the tasks.
pub(crate) struct PerThread<T: Send> {
    values: ThreadLocal<(usize, RefCell<T>)>,
    count: AtomicUsize,
}

impl<T: Send> Default for PerThread<T> {
    fn default() -> Self {
        Self {
            values: ThreadLocal::new(),
            count: AtomicUsize::new(0),
        }
    }
}

impl<T: Send + Default> PerThread<T> {
    /// Calls the function with the number and the value of the current thread
    ///
    /// The function must not wait for other tasks (e.g. with a nested parallel iterator): the thread could
    /// process another task that uses the same value in the meantime, which panics.
    pub(crate) fn with<Out>(&self, f: impl FnOnce(usize, &mut T) -> Out) -> Out {
        let (index, value) = self.values.get_or(|| {
            let index = self.count.fetch_add(1, Ordering::Relaxed);
            (index, RefCell::new(T::default()))
        });
        f(*index, &mut value.borrow_mut())
    }
}

impl<T: Send> PerThread<T> {
    /// Returns the values of all threads, the index of a value is its number
    pub(crate) fn into_values(self) -> Vec<T> {
        let mut values = self.values.into_iter().collect::<Vec<_>>();
        values.sort_unstable_by_key(|(index, _)| *index);
        values
            .into_iter()
            .map(|(_, value)| value.into_inner())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    /// Slices of all sizes (empty, small, larger than a chunk) are stored and returned unchanged
    #[test]
    fn test_chunked_storage() {
        let mut storage = ChunkedStorage::<u64>::default();
        let chunk_len = ChunkedStorage::<u64>::CHUNK_BYTES / size_of::<u64>();
        let lens = [0, 3, chunk_len - 2, 5, 0, 2 * chunk_len + 1, 1, chunk_len];
        let data = lens
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                (0..len as u64)
                    .map(|v| v * 31 + i as u64)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let slices = data.iter().map(|d| storage.push(d)).collect::<Vec<_>>();
        for (d, &slice) in data.iter().zip(&slices) {
            assert_eq!(storage.get(slice), d.as_slice());
        }
        // A slice that does not fit into the current chunk starts a new one (no chunk grows beyond its capacity)
        assert_eq!(
            storage.chunks.iter().map(Vec::len).collect::<Vec<_>>(),
            [3, chunk_len - 2, 5, 2 * chunk_len + 1, 1, chunk_len]
        );
    }

    /// The results of all tasks are found in the storage with the number passed to the task
    #[test]
    fn test_per_thread_storages() {
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let storages = PerThread::<ChunkedStorage<usize>>::default();
            let locations = pool.install(|| {
                (0..1000_usize)
                    .into_par_iter()
                    .map(|i| storages.with(|index, storage| (index, storage.push(&vec![i; i % 7]))))
                    .collect::<Vec<_>>()
            });
            let storages = storages.into_values();
            assert!(storages.len() <= threads);
            for (i, &(index, slice)) in locations.iter().enumerate() {
                assert_eq!(storages[index].get(slice), vec![i; i % 7]);
            }
        }
    }
}
