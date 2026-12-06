//! Functions for interpolating quantities (e.g. normals, scalar fields) by evaluating SPH sums

use crate::kernel::SymmetricKernel3d;
use crate::profile;
use crate::utils::{self, UnsafeSlice, par_filter_map_indices};
use crate::{Aabb3d, Real};
use crate::{ThreadSafe, kernel};
use nalgebra::{SVector, Unit, Vector3};
use rayon::prelude::*;
use std::mem::MaybeUninit;
use std::ops::AddAssign;

/// Acceleration structure for interpolating field quantities of the fluid to arbitrary points using SPH interpolation
pub struct SphInterpolator<R: Real> {
    compact_support_radius: R,
    grid: SortedCellGrid<R>,
}

/// Particles sorted by the cells of a uniform background grid (cell size equal to the compact support radius)
///
/// Only non-empty cells are stored (as sorted flat cell indices), so memory usage does not depend on
/// the size of the domain. Cells are flattened with z as the fastest varying index, so the cells
/// `k-1, k, k+1` of a column of cells are contiguous in the sorted storage.
struct SortedCellGrid<R: Real> {
    /// Lower corner of the grid
    min: Vector3<R>,
    /// Inverse of the cell size
    cell_size_inv: R,
    /// Number of cells per dimension
    n_cells: [i64; 3],
    /// Sorted flat indices of all non-empty cells
    cell_keys: Vec<u64>,
    /// Offsets of the particles of each non-empty cell into the particle arrays (one additional entry at the end)
    cell_starts: Vec<usize>,
    /// For each column of cells (i.e. cells with the same x and y index) the range of its non-empty cells in
    /// `cell_keys` (one additional entry at the end), empty if there are too many columns compared to particles
    column_starts: Vec<u32>,
    /// Positions of the particles, sorted by cell
    positions: Vec<Vector3<R>>,
    /// Volumes of the particles (needed to evaluate SPH sums), sorted by cell
    volumes: Vec<R>,
    /// Indices of the particles in the original particle list, sorted by cell
    indices: Vec<usize>,
}

/// Trait for per-particle quantities that can be interpolated using SPH
trait InterpolationQuantity<R: Real>: Clone + AddAssign + ThreadSafe {
    /// Initializes a value of zero
    fn zero() -> Self;
    /// Scales this quantity by the given factor
    fn scale(&self, factor: R) -> Self;
}

impl<R: Real> InterpolationQuantity<R> for R {
    fn zero() -> R {
        R::zero()
    }

    fn scale(&self, factor: R) -> R {
        *self * factor
    }
}

impl<R: Real, const D: usize> InterpolationQuantity<R> for SVector<R, D> {
    fn zero() -> Self {
        Self::zeros()
    }

    fn scale(&self, factor: R) -> Self {
        Self::scale(self, factor)
    }
}

impl<R: Real> SphInterpolator<R> {
    /// Initializes the acceleration structure for interpolating values of the given fluid particles (sorts the particles into a background grid, multi-threaded)
    pub fn new(
        particle_positions: &[Vector3<R>],
        particle_densities: &[R],
        particle_rest_mass: R,
        compact_support_radius: R,
    ) -> Self {
        assert_eq!(particle_positions.len(), particle_densities.len());
        assert!(
            compact_support_radius > R::zero(),
            "compact support radius has to be positive"
        );

        let grid = SortedCellGrid::new(
            particle_positions,
            particle_densities,
            particle_rest_mass,
            compact_support_radius,
        );

        Self {
            compact_support_radius,
            grid,
        }
    }

    /// Returns the number of particles stored in the interpolator
    pub fn size(&self) -> usize {
        self.grid.positions.len()
    }

    /// Interpolates surface normals (i.e. normalized SPH gradient of the indicator function) of the fluid to the given points using SPH interpolation, appends to the given vector
    ///
    /// Points where the gradient vanishes (e.g. points without neighboring particles) get the zero vector.
    pub fn interpolate_normals_inplace(
        &self,
        interpolation_points: &[Vector3<R>],
        normals: &mut Vec<Unit<Vector3<R>>>,
    ) {
        profile!("interpolate_normals_inplace");

        let squared_support = self.compact_support_radius * self.compact_support_radius;
        let kernel = kernel::CubicSplineKernel::new(self.compact_support_radius);

        interpolation_points
            .par_iter()
            .map_init(NeighborRanges::default, |ranges, x_i| {
                // Compute the gradient of the particle density field which points in the same direction as surface normals
                let mut density_grad = Vector3::zeros();

                // SPH: Iterate over all other particles within the squared support radius
                self.grid.for_each_particle_within(
                    x_i,
                    squared_support,
                    ranges,
                    |x_j, vol_j, _| {
                        // Relative position `dx` and distance `r` of the neighbor particle
                        let dx = x_j - x_i;
                        let r = dx.norm();

                        // Compute the contribution of the neighbor to the gradient of the density field
                        // TODO: Replace this by a discrete gradient norm evaluation
                        let kernel_grad = dx.unscale(r) * kernel.evaluate_gradient_norm(r);
                        density_grad += kernel_grad * vol_j;
                    },
                );

                // Normalize the gradient to get the surface normal (zero if the gradient vanishes, e.g. without neighbors)
                Unit::try_new(density_grad, R::zero())
                    .unwrap_or_else(|| Unit::new_unchecked(Vector3::zeros()))
            })
            .collect_into_vec(normals);
    }

    /// Interpolates surface normals (i.e. normalized SPH gradient of the indicator function) of the fluid to the given points using SPH interpolation
    ///
    /// Points where the gradient vanishes (e.g. points without neighboring particles) get the zero vector.
    pub fn interpolate_normals(
        &self,
        interpolation_points: &[Vector3<R>],
    ) -> Vec<Unit<Vector3<R>>> {
        let mut normals = Vec::with_capacity(interpolation_points.len());
        self.interpolate_normals_inplace(interpolation_points, &mut normals);
        normals
    }

    /// Interpolates a scalar per particle quantity to the given points, panics if the there are less per-particles values than particles, appends to the given vector
    #[allow(non_snake_case)]
    fn interpolate_scalar_quantity_inplace(
        &self,
        particle_quantity: &[R],
        interpolation_points: &[Vector3<R>],
        interpolated_values: &mut Vec<R>,
        first_order_correction: bool,
    ) {
        self.interpolate_quantity_inplace(
            particle_quantity,
            interpolation_points,
            interpolated_values,
            first_order_correction,
        )
    }

    /// Interpolates a scalar per particle quantity to the given points, panics if the there are less per-particles values than particles
    pub fn interpolate_scalar_quantity(
        &self,
        particle_quantity: &[R],
        interpolation_points: &[Vector3<R>],
        first_order_correction: bool,
    ) -> Vec<R> {
        let mut values = Vec::with_capacity(interpolation_points.len());
        self.interpolate_scalar_quantity_inplace(
            particle_quantity,
            interpolation_points,
            &mut values,
            first_order_correction,
        );
        values
    }

    /// Interpolates a vectorial per particle quantity to the given points, panics if the there are less per-particles values than particles, appends to the given vector
    #[allow(non_snake_case)]
    fn interpolate_vector_quantity_inplace<const D: usize>(
        &self,
        particle_quantity: &[SVector<R, D>],
        interpolation_points: &[Vector3<R>],
        interpolated_values: &mut Vec<SVector<R, D>>,
        first_order_correction: bool,
    ) {
        self.interpolate_quantity_inplace(
            particle_quantity,
            interpolation_points,
            interpolated_values,
            first_order_correction,
        )
    }

    /// Interpolates a vectorial per particle quantity to the given points, panics if the there are less per-particles values than particles
    pub fn interpolate_vector_quantity<const D: usize>(
        &self,
        particle_quantity: &[SVector<R, D>],
        interpolation_points: &[Vector3<R>],
        first_order_correction: bool,
    ) -> Vec<SVector<R, D>> {
        let mut values = Vec::with_capacity(interpolation_points.len());
        self.interpolate_vector_quantity_inplace(
            particle_quantity,
            interpolation_points,
            &mut values,
            first_order_correction,
        );
        values
    }

    /// Interpolates a per particle quantity to the given points, panics if the there are less per-particles values than particles, appends to the given vector
    #[allow(non_snake_case)]
    fn interpolate_quantity_inplace<T: InterpolationQuantity<R>>(
        &self,
        particle_quantity: &[T],
        interpolation_points: &[Vector3<R>],
        interpolated_values: &mut Vec<T>,
        first_order_correction: bool,
    ) {
        profile!("interpolate_quantity_inplace");
        assert_eq!(particle_quantity.len(), self.size());

        let squared_support = self.compact_support_radius * self.compact_support_radius;
        let kernel = kernel::CubicSplineKernel::new(self.compact_support_radius);

        interpolation_points
            .par_iter()
            .map_init(NeighborRanges::default, |ranges, x_i| {
                let mut interpolated_value = T::zero();
                let mut correction = R::zero();

                // SPH: Iterate over all other particles within the squared support radius
                self.grid.for_each_particle_within(
                    x_i,
                    squared_support,
                    ranges,
                    |x_j, vol_j, index_j| {
                        // Relative position `dx` and distance `r` of the neighbor particle
                        let dx = x_j - x_i;
                        let r = dx.norm();

                        let A_j = particle_quantity[index_j].clone();
                        let W_ij = kernel.evaluate(r);

                        interpolated_value += A_j.scale(vol_j * W_ij);
                        correction += vol_j * W_ij;
                    },
                );

                // Without any neighbors (`correction == 0`) the interpolated value stays zero
                if first_order_correction && correction > R::zero() {
                    interpolated_value.scale(correction.recip())
                } else {
                    interpolated_value
                }
            })
            .collect_into_vec(interpolated_values);
    }
}

impl<R: Real> SortedCellGrid<R> {
    /// Sorts the given particles into a grid with the given cell size, stores each particle's index and volume
    fn new(
        particle_positions: &[Vector3<R>],
        particle_densities: &[R],
        particle_rest_mass: R,
        cell_size: R,
    ) -> Self {
        Self::new_impl(
            particle_positions,
            particle_densities,
            particle_rest_mass,
            cell_size,
            true,
        )
    }

    /// Implementation of [`Self::new`], `allow_buckets` enables the faster sorting with buckets if possible
    fn new_impl(
        particle_positions: &[Vector3<R>],
        particle_densities: &[R],
        particle_rest_mass: R,
        cell_size: R,
        allow_buckets: bool,
    ) -> Self {
        profile!("build sorted cell grid");
        assert_eq!(particle_positions.len(), particle_densities.len());

        let cell_size_inv = cell_size.recip();
        let (min, n_cells) = if particle_positions.is_empty() {
            (Vector3::zeros(), [1, 1, 1])
        } else {
            let aabb = Aabb3d::par_from_points(particle_positions);
            let extents = (aabb.max() - aabb.min()) * cell_size_inv;
            let n_cells = [0, 1, 2].map(|d| {
                extents[d]
                    .floor()
                    .to_i64()
                    .expect("number of cells of the interpolation grid does not fit into i64")
                    + 1
            });
            (*aabb.min(), n_cells)
        };
        assert!(
            n_cells
                .iter()
                .try_fold(1i64, |acc, n| acc.checked_mul(*n))
                .is_some(),
            "too many cells for the interpolation grid"
        );

        let flat_cell_key = |p: &Vector3<R>| -> u64 {
            let rel = (p - min) * cell_size_inv;
            // Clamp to the grid to be robust against rounding at the upper bound of the AABB
            let c = [0, 1, 2].map(|d| {
                rel[d]
                    .floor()
                    .to_i64()
                    .unwrap_or(0)
                    .clamp(0, n_cells[d] - 1)
            });
            ((c[0] * n_cells[1] + c[1]) * n_cells[2] + c[2]) as u64
        };

        // Sort the particles by cell (and by index within a cell for a deterministic order)
        let num_key_bits = u64::BITS
            - n_cells
                .iter()
                .map(|&n| n as u64)
                .product::<u64>()
                .leading_zeros();
        let volume_of = |i: usize| particle_rest_mass / particle_densities[i];
        let sorted = allow_buckets
            .then(|| {
                SortedParticles::sort_with_buckets(
                    particle_positions,
                    num_key_bits,
                    &flat_cell_key,
                    &volume_of,
                )
            })
            .flatten()
            .unwrap_or_else(|| {
                SortedParticles::sort_globally(
                    particle_positions,
                    num_key_bits,
                    &flat_cell_key,
                    &volume_of,
                )
            });
        let SortedParticles {
            positions,
            volumes,
            indices,
            cell_keys,
            mut cell_starts,
        } = sorted;
        cell_starts.push(positions.len());

        // Index of the non-empty cells per column to avoid searching all cells, only built if the
        // number of columns is not excessive compared to the number of particles
        let n_columns = (n_cells[0] * n_cells[1]) as usize;
        let column_starts = if n_columns
            <= COLUMN_INDEX_BASE_MAX_COLUMNS
                + COLUMN_INDEX_MAX_COLUMNS_PER_PARTICLE * particle_positions.len()
            && cell_keys.len() < u32::MAX as usize
        {
            // Number of non-empty cells in all previous columns (cells of a column are contiguous)
            let column_size = n_cells[2] as u64;
            (0..=n_columns as u64)
                .into_par_iter()
                .map(|column| cell_keys.partition_point(|&key| key < column * column_size) as u32)
                .collect()
        } else {
            Vec::new()
        };

        Self {
            min,
            cell_size_inv,
            n_cells,
            cell_keys,
            cell_starts,
            column_starts,
            positions,
            volumes,
            indices,
        }
    }

    /// Calls `f(position, volume, index)` for all particles with a squared distance of at most `squared_radius`
    /// to the given point (the radius must not be larger than the cell size)
    ///
    /// The ranges of the particles in the cells around the point are stored in `ranges` and reused
    /// for subsequent points in the same cell.
    #[inline]
    fn for_each_particle_within(
        &self,
        point: &Vector3<R>,
        squared_radius: R,
        ranges: &mut NeighborRanges,
        mut f: impl FnMut(&Vector3<R>, R, usize),
    ) {
        let rel = (point - self.min) * self.cell_size_inv;
        let mut cell = [0i64; 3];
        for d in 0..3 {
            // Points that cannot be represented (e.g. NaN) have no neighbors, points far outside
            // of the grid are clamped (their neighborhood ranges are empty in that case)
            let Some(c) = rel[d].floor().to_i64() else {
                return;
            };
            cell[d] = c.clamp(-2, self.n_cells[d] + 1);
        }
        if ranges.cell != Some(cell) {
            self.compute_neighbor_ranges(cell, ranges);
        }

        for &(start, end) in &ranges.ranges[..ranges.num_ranges] {
            // Collect the particles within the radius without branching (most candidates are
            // outside), then call `f` for them in the same order
            let mut within = [0_usize; 32];
            let mut start = start;
            while start < end {
                let chunk_end = (start + within.len()).min(end);
                let mut num_within = 0;
                for p in start..chunk_end {
                    within[num_within] = p;
                    num_within +=
                        ((self.positions[p] - point).norm_squared() <= squared_radius) as usize;
                }
                for &p in &within[..num_within] {
                    f(&self.positions[p], self.volumes[p], self.indices[p]);
                }
                start = chunk_end;
            }
        }
    }

    /// Computes the ranges of the sorted particles in the cells adjacent to the given (clamped) cell
    fn compute_neighbor_ranges(&self, cell: [i64; 3], ranges: &mut NeighborRanges) {
        let n = self.n_cells;
        ranges.cell = Some(cell);
        ranges.num_ranges = 0;

        let k_lo = (cell[2] - 1).max(0);
        let k_hi = (cell[2] + 1).min(n[2] - 1);
        if k_lo > k_hi {
            return;
        }

        for i in (cell[0] - 1).max(0)..=(cell[0] + 1).min(n[0] - 1) {
            for j in (cell[1] - 1).max(0)..=(cell[1] + 1).min(n[1] - 1) {
                // Cells k-1, k, k+1 of this column are contiguous in the sorted storage
                let column_base = (i * n[1] + j) * n[2];
                let key_lo = (column_base + k_lo) as u64;
                let key_hi = (column_base + k_hi) as u64;

                // Search the non-empty cells only in the range of this column (if the column index exists)
                let (search_start, search_end) = if self.column_starts.is_empty() {
                    (0, self.cell_keys.len())
                } else {
                    let column = (i * n[1] + j) as usize;
                    (
                        self.column_starts[column] as usize,
                        self.column_starts[column + 1] as usize,
                    )
                };
                let first_cell = search_start
                    + self.cell_keys[search_start..search_end].partition_point(|&key| key < key_lo);
                let mut end_cell = first_cell;
                while end_cell < self.cell_keys.len() && self.cell_keys[end_cell] <= key_hi {
                    end_cell += 1;
                }

                let range = (self.cell_starts[first_cell], self.cell_starts[end_cell]);
                if range.0 < range.1 {
                    ranges.ranges[ranges.num_ranges] = range;
                    ranges.num_ranges += 1;
                }
            }
        }
    }
}

/// Ranges of the sorted particles in the (up to 3x3) columns of cells `k-1..=k+1` around a cell `(i, j, k)`
#[derive(Clone, Default)]
struct NeighborRanges {
    /// The cell of the stored ranges (`None` if not computed yet)
    cell: Option<[i64; 3]>,
    /// Number of (non-empty) ranges
    num_ranges: usize,
    /// Start and end offsets of the particle ranges
    ranges: [(usize, usize); 9],
}

/// Particles sorted by the flat index of their cell and by their original index within each cell
struct SortedParticles<R: Real> {
    /// Positions of the particles, sorted by cell
    positions: Vec<Vector3<R>>,
    /// Volumes of the particles, sorted by cell
    volumes: Vec<R>,
    /// Indices of the particles in the original particle list, sorted by cell
    indices: Vec<usize>,
    /// Sorted flat indices of all non-empty cells
    cell_keys: Vec<u64>,
    /// Offsets of the first particle of each non-empty cell
    cell_starts: Vec<usize>,
}

/// The particles are distributed to `2^b` buckets of consecutive cells, with `b` chosen such that a bucket has about this many particles on average
const SORT_BUCKET_TARGET_SIZE: usize = 4096;
/// Upper limit for the number of bits of the bucket index
const SORT_MAX_BUCKET_BITS: u32 = 12;
/// Buckets with more particles than this are sorted and gathered in parallel
const SORT_LARGE_BUCKET_SIZE: usize = 1 << 16;

/// The column index of the cell grid is only built if the grid has at most [`COLUMN_INDEX_BASE_MAX_COLUMNS`]
/// plus this number of columns per particle, otherwise its memory and construction time are excessive
const COLUMN_INDEX_MAX_COLUMNS_PER_PARTICLE: usize = 8;
/// Number of columns for which the column index of the cell grid is always built (independent of the number of particles)
const COLUMN_INDEX_BASE_MAX_COLUMNS: usize = 1 << 16;

impl<R: Real> SortedParticles<R> {
    /// Sorts all particles at once by their cell key and index
    fn sort_globally(
        particle_positions: &[Vector3<R>],
        num_key_bits: u32,
        cell_key: &(impl Fn(&Vector3<R>) -> u64 + Sync),
        volume_of: &(impl Fn(usize) -> R + Sync),
    ) -> Self {
        let keyed_particles: Vec<(u64, usize)> = {
            let num_index_bits = usize::BITS - particle_positions.len().leading_zeros();
            if num_index_bits + num_key_bits <= u64::BITS {
                // Pack the key and the index into a single integer for faster sorting (same order)
                let mut packed = particle_positions
                    .par_iter()
                    .enumerate()
                    .map(|(i, p)| (cell_key(p) << num_index_bits) | i as u64)
                    .collect::<Vec<_>>();
                packed.par_sort_unstable();
                let index_mask = (1_u64 << num_index_bits) - 1;
                packed
                    .into_par_iter()
                    .map(|k| (k >> num_index_bits, (k & index_mask) as usize))
                    .collect()
            } else {
                let mut keyed_particles = particle_positions
                    .par_iter()
                    .enumerate()
                    .map(|(i, p)| (cell_key(p), i))
                    .collect::<Vec<_>>();
                keyed_particles.par_sort_unstable();
                keyed_particles
            }
        };

        let (positions, (volumes, indices)): (Vec<_>, (Vec<_>, Vec<_>)) = keyed_particles
            .par_iter()
            .map(|&(_, i)| (particle_positions[i], (volume_of(i), i)))
            .unzip();

        // Extract the non-empty cells (where the key changes) and the offsets of their particles
        let is_cell_start = |offset: usize| {
            offset == 0 || keyed_particles[offset].0 != keyed_particles[offset - 1].0
        };
        let cell_starts =
            par_filter_map_indices(keyed_particles.len(), is_cell_start, |offset| offset);
        let cell_keys = cell_starts
            .par_iter()
            .map(|&offset| keyed_particles[offset].0)
            .collect::<Vec<_>>();

        Self {
            positions,
            volumes,
            indices,
            cell_keys,
            cell_starts,
        }
    }

    /// Sorts the particles by their cell key and index using buckets of consecutive cells
    ///
    /// The particles are distributed to the buckets in parallel, keeping the order of their indices
    /// within each bucket. Then each bucket is sorted separately and its particle data is gathered
    /// while the bucket is still in the cache. Returns `None` if the cell key within a bucket and the
    /// particle index cannot be packed into a single 64-bit integer.
    fn sort_with_buckets(
        particle_positions: &[Vector3<R>],
        num_key_bits: u32,
        cell_key: &(impl Fn(&Vector3<R>) -> u64 + Sync),
        volume_of: &(impl Fn(usize) -> R + Sync),
    ) -> Option<Self> {
        let n = particle_positions.len();
        if n == 0 {
            return None;
        }

        let num_index_bits = usize::BITS - n.leading_zeros();
        let num_bucket_bits = (usize::BITS - (n / SORT_BUCKET_TARGET_SIZE).leading_zeros())
            .min(SORT_MAX_BUCKET_BITS)
            .min(num_key_bits);
        // Number of bits of the cell key within a bucket
        let shift = num_key_bits - num_bucket_bits;
        if shift + num_index_bits > u64::BITS {
            return None;
        }
        let num_buckets = 1_usize << num_bucket_bits;
        let local_key_mask = (1_u64 << shift) - 1;
        let index_mask = u64::MAX >> (u64::BITS - num_index_bits);

        // Count the particles per bucket in each chunk of particles
        let num_chunks = utils::par_num_chunks(n, 4);
        let chunk_size = n.div_ceil(num_chunks);
        let chunk_counts: Vec<Vec<usize>> = particle_positions
            .par_chunks(chunk_size)
            .map(|chunk| {
                let mut counts = vec![0_usize; num_buckets];
                for p in chunk {
                    counts[(cell_key(p) >> shift) as usize] += 1;
                }
                counts
            })
            .collect();

        // Turn the counts into the half-open ranges `next..end` (stored as `[next, end]`) where each chunk writes its particles of each bucket
        let mut bucket_starts = Vec::with_capacity(num_buckets + 1);
        let mut chunk_ranges = vec![vec![[0_usize; 2]; num_buckets]; chunk_counts.len()];
        let mut offset = 0;
        for b in 0..num_buckets {
            bucket_starts.push(offset);
            for (counts, ranges) in chunk_counts.iter().zip(chunk_ranges.iter_mut()) {
                ranges[b] = [offset, offset + counts[b]];
                offset += counts[b];
            }
        }
        bucket_starts.push(offset);
        assert_eq!(offset, n);
        drop(chunk_counts);

        // Distribute the particles to the buckets as (local cell key, index) packed into an integer
        let mut packed = Vec::<u64>::with_capacity(n);
        {
            let packed_out = UnsafeSlice::new(&mut packed.spare_capacity_mut()[..n]);
            particle_positions
                .par_chunks(chunk_size)
                .zip(chunk_ranges.par_iter_mut())
                .enumerate()
                .for_each(|(chunk, (positions, ranges))| {
                    for (j, p) in positions.iter().enumerate() {
                        let i = chunk * chunk_size + j;
                        let key = cell_key(p);
                        let [next, end] = &mut ranges[(key >> shift) as usize];
                        assert!(*next < *end, "cell keys have to be deterministic");
                        // SAFETY: The position is in the range of this chunk and bucket (checked above), the
                        // ranges of all chunks and buckets are disjoint and cover `0..n`
                        unsafe { packed_out.get_mut_unchecked(*next) }
                            .write(((key & local_key_mask) << num_index_bits) | i as u64);
                        *next += 1;
                    }
                });
        }
        // Every chunk has to fill its ranges completely, so that every position in `0..n` was written
        assert!(
            chunk_ranges.iter().flatten().all(|[next, end]| next == end),
            "cell keys have to be deterministic"
        );
        // SAFETY: Every particle was written to exactly one position in `0..n` above (checked above)
        unsafe { packed.set_len(n) };

        // Writes the particle data of the range `start..start + positions.len()` of a sorted bucket,
        // returns the non-empty cells (key and global offset of their first particle) starting in this range
        let gather = |bucket_key: u64,
                      bucket: &[u64],
                      start: usize,
                      global_start: usize,
                      positions: &mut [MaybeUninit<Vector3<R>>],
                      volumes: &mut [MaybeUninit<R>],
                      indices: &mut [MaybeUninit<usize>]| {
            let key_of = |packed: u64| bucket_key | (packed >> num_index_bits);
            let mut cells = Vec::new();
            let mut prev_key = if start > 0 {
                key_of(bucket[start - 1])
            } else {
                u64::MAX
            };
            for (o, &packed) in bucket[start..start + positions.len()].iter().enumerate() {
                let i = (packed & index_mask) as usize;
                positions[o].write(particle_positions[i]);
                volumes[o].write(volume_of(i));
                indices[o].write(i);
                let key = key_of(packed);
                if key != prev_key {
                    cells.push((key, global_start + start + o));
                    prev_key = key;
                }
            }
            cells
        };

        let mut positions = Vec::with_capacity(n);
        let mut volumes = Vec::with_capacity(n);
        let mut indices = Vec::with_capacity(n);
        let bucket_cells: Vec<Vec<(u64, usize)>> = {
            // Split the storage into the ranges of the non-empty buckets
            let mut buckets = Vec::new();
            let mut packed_rest = packed.as_mut_slice();
            let mut positions_rest = &mut positions.spare_capacity_mut()[..n];
            let mut volumes_rest = &mut volumes.spare_capacity_mut()[..n];
            let mut indices_rest = &mut indices.spare_capacity_mut()[..n];
            for b in 0..num_buckets {
                let len = bucket_starts[b + 1] - bucket_starts[b];
                let (bucket_packed, rest) = std::mem::take(&mut packed_rest).split_at_mut(len);
                packed_rest = rest;
                let (bucket_positions, rest) =
                    std::mem::take(&mut positions_rest).split_at_mut(len);
                positions_rest = rest;
                let (bucket_volumes, rest) = std::mem::take(&mut volumes_rest).split_at_mut(len);
                volumes_rest = rest;
                let (bucket_indices, rest) = std::mem::take(&mut indices_rest).split_at_mut(len);
                indices_rest = rest;
                if len > 0 {
                    buckets.push((
                        b,
                        bucket_packed,
                        bucket_positions,
                        bucket_volumes,
                        bucket_indices,
                    ));
                }
            }

            buckets
                .into_par_iter()
                .map(|(b, bucket, positions, volumes, indices)| {
                    let bucket_key = (b as u64) << shift;
                    let global_start = bucket_starts[b];
                    if bucket.len() <= SORT_LARGE_BUCKET_SIZE {
                        bucket.sort_unstable();
                        gather(
                            bucket_key,
                            bucket,
                            0,
                            global_start,
                            positions,
                            volumes,
                            indices,
                        )
                    } else {
                        bucket.par_sort_unstable();
                        let bucket = &*bucket;
                        positions
                            .par_chunks_mut(SORT_LARGE_BUCKET_SIZE)
                            .zip(volumes.par_chunks_mut(SORT_LARGE_BUCKET_SIZE))
                            .zip(indices.par_chunks_mut(SORT_LARGE_BUCKET_SIZE))
                            .enumerate()
                            .map(|(c, ((positions, volumes), indices))| {
                                let start = c * SORT_LARGE_BUCKET_SIZE;
                                gather(
                                    bucket_key,
                                    bucket,
                                    start,
                                    global_start,
                                    positions,
                                    volumes,
                                    indices,
                                )
                            })
                            .collect::<Vec<_>>()
                            .concat()
                    }
                })
                .collect()
        };
        // SAFETY: All buckets cover `0..n` and `gather` wrote every element of each bucket
        unsafe {
            positions.set_len(n);
            volumes.set_len(n);
            indices.set_len(n);
        }

        let cell_keys = bucket_cells
            .par_iter()
            .flat_map_iter(|cells| cells.iter().map(|&(key, _)| key))
            .collect();
        let cell_starts = bucket_cells
            .par_iter()
            .flat_map_iter(|cells| cells.iter().map(|&(_, start)| start))
            .collect();

        Some(Self {
            positions,
            volumes,
            indices,
            cell_keys,
            cell_starts,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernel::CubicSplineKernel;

    /// Compares the interpolation with a brute-force evaluation of the SPH sums
    fn check_against_brute_force(particles: &[Vector3<f64>], points: &[Vector3<f64>], h: f64) {
        // Simple deterministic pseudo-random values per particle
        let densities: Vec<f64> = (0..particles.len())
            .map(|i| 900.0 + ((i * 37) % 200) as f64)
            .collect();
        let values: Vec<f64> = (0..particles.len())
            .map(|i| ((i * 53) % 97) as f64 - 40.0)
            .collect();
        let mass = 0.5;

        let interpolator = SphInterpolator::new(particles, &densities, mass, h);
        let interpolated = interpolator.interpolate_scalar_quantity(&values, points, true);

        let kernel = CubicSplineKernel::new(h);
        for (point, value) in points.iter().zip(interpolated) {
            let (mut sum, mut correction) = (0.0, 0.0);
            for ((x_j, rho_j), a_j) in particles.iter().zip(&densities).zip(&values) {
                let r = (x_j - point).norm();
                if r <= h {
                    let w = mass / rho_j * kernel.evaluate(r);
                    sum += a_j * w;
                    correction += w;
                }
            }
            let expected = sum / correction;
            assert!(
                (value - expected).abs() <= 1e-10 * expected.abs().max(1.0),
                "interpolated value {value} differs from brute-force value {expected}"
            );
        }
    }

    fn particle_block(n: usize, offset: Vector3<f64>, spacing: f64) -> Vec<Vector3<f64>> {
        let mut particles = Vec::new();
        for i in 0..n {
            for j in 0..n {
                for k in 0..n {
                    let jitter = ((i * 7 + j * 13 + k * 29) % 11) as f64 * 0.03 * spacing;
                    particles.push(
                        offset
                            + Vector3::new(i as f64, j as f64, k as f64) * spacing
                            + Vector3::repeat(jitter),
                    );
                }
            }
        }
        particles
    }

    /// Checks that sorting the particles with buckets gives the same grid as sorting all particles at once
    fn check_bucket_sorting(particles: &[Vector3<f64>], h: f64) {
        let densities: Vec<f64> = (0..particles.len())
            .map(|i| 900.0 + ((i * 37) % 200) as f64)
            .collect();
        let with_buckets = SortedCellGrid::new_impl(particles, &densities, 0.5, h, true);
        let global = SortedCellGrid::new_impl(particles, &densities, 0.5, h, false);
        assert_eq!(with_buckets.positions, global.positions);
        assert_eq!(with_buckets.volumes, global.volumes);
        assert_eq!(with_buckets.indices, global.indices);
        assert_eq!(with_buckets.cell_keys, global.cell_keys);
        assert_eq!(with_buckets.cell_starts, global.cell_starts);
        assert_eq!(with_buckets.column_starts, global.column_starts);
    }

    #[test]
    fn test_bucket_sorting_matches_global_sorting() {
        let h = 0.1;
        // Particles in reverse order, so that the sorting actually reorders them
        let mut particles = particle_block(40, Vector3::zeros(), 0.025);
        particles.reverse();
        check_bucket_sorting(&particles, h);

        // Very few particles (a single bucket)
        check_bucket_sorting(&particles[..100], h);
        check_bucket_sorting(&[], h);

        // Most particles in a single cell and bucket (sorted and gathered in parallel), plus a few far away
        let mut particles = particle_block(45, Vector3::zeros(), 0.002);
        particles.reverse();
        assert!(particles.len() > SORT_LARGE_BUCKET_SIZE);
        particles.extend(particle_block(3, Vector3::new(30.0, -20.0, 10.0), 0.025));
        check_bucket_sorting(&particles, h);
    }

    #[test]
    fn test_interpolation_without_neighbors_is_zero() {
        let h = 0.1;
        let particles = particle_block(4, Vector3::zeros(), 0.025);
        let interpolator = SphInterpolator::new(&particles, &vec![1000.0; particles.len()], 1.0, h);
        let far_away = [Vector3::new(10.0, 10.0, 10.0)];

        assert_eq!(
            interpolator.interpolate_normals(&far_away)[0].into_inner(),
            Vector3::zeros()
        );
        let values = vec![1.0; particles.len()];
        for first_order_correction in [false, true] {
            assert_eq!(
                interpolator.interpolate_scalar_quantity(
                    &values,
                    &far_away,
                    first_order_correction
                )[0],
                0.0
            );
        }
    }

    #[test]
    fn test_interpolation_matches_brute_force() {
        let h = 0.1;
        let particles = particle_block(12, Vector3::zeros(), 0.025);
        let points: Vec<_> = particles
            .iter()
            .step_by(7)
            .map(|p| p + Vector3::new(0.011, -0.007, 0.013))
            .collect();

        let interpolator = SphInterpolator::new(&particles, &vec![1000.0; particles.len()], 1.0, h);
        assert!(
            !interpolator.grid.column_starts.is_empty(),
            "test should cover the column index of the grid"
        );
        check_against_brute_force(&particles, &points, h);
    }

    #[test]
    fn test_interpolation_matches_brute_force_sparse_grid() {
        // Two blocks of particles far apart: too many columns for the column index of the grid
        let h = 0.1;
        let mut particles = particle_block(8, Vector3::zeros(), 0.025);
        particles.extend(particle_block(8, Vector3::new(60.0, 60.0, 0.0), 0.025));
        let points: Vec<_> = particles
            .iter()
            .step_by(5)
            .map(|p| p + Vector3::new(-0.009, 0.012, 0.004))
            .collect();

        let interpolator = SphInterpolator::new(&particles, &vec![1000.0; particles.len()], 1.0, h);
        assert!(
            interpolator.grid.column_starts.is_empty(),
            "test should cover the fallback without column index"
        );
        check_against_brute_force(&particles, &points, h);
    }
}
