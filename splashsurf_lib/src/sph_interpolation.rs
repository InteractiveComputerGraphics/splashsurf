//! Functions for interpolating quantities (e.g. normals, scalar fields) by evaluating SPH sums

use crate::kernel::SymmetricKernel3d;
use crate::profile;
use crate::utils::par_filter_map_indices;
use crate::{Aabb3d, Real};
use crate::{ThreadSafe, kernel};
use nalgebra::{SVector, Unit, Vector3};
use rayon::prelude::*;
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
            .map(|x_i| {
                // Compute the gradient of the particle density field which points in the same direction as surface normals
                let mut density_grad = Vector3::zeros();

                // SPH: Iterate over all other particles within the squared support radius
                self.grid
                    .for_each_particle_within(x_i, squared_support, |x_j, vol_j, _| {
                        // Relative position `dx` and distance `r` of the neighbor particle
                        let dx = x_j - x_i;
                        let r = dx.norm();

                        // Compute the contribution of the neighbor to the gradient of the density field
                        // TODO: Replace this by a discrete gradient norm evaluation
                        let kernel_grad = dx.unscale(r) * kernel.evaluate_gradient_norm(r);
                        density_grad += kernel_grad * vol_j;
                    });

                // Normalize the gradient to get the surface normal
                Unit::new_normalize(density_grad)
            })
            .collect_into_vec(normals);
    }

    /// Interpolates surface normals (i.e. normalized SPH gradient of the indicator function) of the fluid to the given points using SPH interpolation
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

        let enable_correction = if first_order_correction {
            R::one()
        } else {
            R::zero()
        };

        interpolation_points
            .par_iter()
            .map(|x_i| {
                let mut interpolated_value = T::zero();
                let mut correction = R::zero();

                // SPH: Iterate over all other particles within the squared support radius
                self.grid
                    .for_each_particle_within(x_i, squared_support, |x_j, vol_j, index_j| {
                        // Relative position `dx` and distance `r` of the neighbor particle
                        let dx = x_j - x_i;
                        let r = dx.norm();

                        let A_j = particle_quantity[index_j].clone();
                        let W_ij = kernel.evaluate(r);

                        interpolated_value += A_j.scale(vol_j * W_ij);
                        correction += vol_j * W_ij;
                    });

                let correction_factor =
                    enable_correction * correction.recip() + (R::one() - enable_correction);
                interpolated_value.scale(correction_factor)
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

        let cell_of = |p: &Vector3<R>| -> [i64; 3] {
            let rel = (p - min) * cell_size_inv;
            // Clamp to the grid to be robust against rounding at the upper bound of the AABB
            [0, 1, 2].map(|d| {
                rel[d]
                    .floor()
                    .to_i64()
                    .unwrap_or(0)
                    .clamp(0, n_cells[d] - 1)
            })
        };
        let flat_key = |c: [i64; 3]| ((c[0] * n_cells[1] + c[1]) * n_cells[2] + c[2]) as u64;

        // Sort the particles by cell (and by index within a cell for a deterministic order)
        let keyed_particles: Vec<(u64, usize)> = {
            let num_index_bits = usize::BITS - particle_positions.len().leading_zeros();
            let num_key_bits = u64::BITS
                - n_cells
                    .iter()
                    .map(|&n| n as u64)
                    .product::<u64>()
                    .leading_zeros();
            if num_index_bits + num_key_bits <= u64::BITS {
                // Pack the key and the index into a single integer for faster sorting (same order)
                let mut packed = particle_positions
                    .par_iter()
                    .enumerate()
                    .map(|(i, p)| (flat_key(cell_of(p)) << num_index_bits) | i as u64)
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
                    .map(|(i, p)| (flat_key(cell_of(p)), i))
                    .collect::<Vec<_>>();
                keyed_particles.par_sort_unstable();
                keyed_particles
            }
        };

        let (positions, (volumes, indices)): (Vec<_>, (Vec<_>, Vec<_>)) = keyed_particles
            .par_iter()
            .map(|&(_, i)| {
                (
                    particle_positions[i],
                    (particle_rest_mass / particle_densities[i], i),
                )
            })
            .unzip();

        // Extract the non-empty cells (where the key changes) and the offsets of their particles
        let is_cell_start = |offset: usize| {
            offset == 0 || keyed_particles[offset].0 != keyed_particles[offset - 1].0
        };
        let mut cell_starts =
            par_filter_map_indices(keyed_particles.len(), is_cell_start, |offset| offset);
        let cell_keys = cell_starts
            .par_iter()
            .map(|&offset| keyed_particles[offset].0)
            .collect::<Vec<_>>();
        cell_starts.push(keyed_particles.len());

        // Index of the non-empty cells per column to avoid searching all cells, only built if the
        // number of columns is not excessive compared to the number of particles
        let n_columns = (n_cells[0] * n_cells[1]) as usize;
        let column_starts = if n_columns <= 8 * particle_positions.len() + (1 << 16)
            && cell_keys.len() < u32::MAX as usize
        {
            let column_size = n_cells[2] as u64;
            let mut column_starts = vec![0_u32; n_columns + 1];
            // Count the non-empty cells per column (shifted by one for the exclusive prefix sum)
            for &key in cell_keys.iter() {
                column_starts[(key / column_size) as usize + 1] += 1;
            }
            for c in 0..n_columns {
                column_starts[c + 1] += column_starts[c];
            }
            column_starts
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
    #[inline]
    fn for_each_particle_within(
        &self,
        point: &Vector3<R>,
        squared_radius: R,
        mut f: impl FnMut(&Vector3<R>, R, usize),
    ) {
        let n = self.n_cells;
        let rel = (point - self.min) * self.cell_size_inv;
        let mut cell = [0i64; 3];
        for d in 0..3 {
            // Points that cannot be represented (e.g. NaN) have no neighbors, points far outside
            // of the grid are clamped (their neighborhood ranges are empty in that case)
            let Some(c) = rel[d].floor().to_i64() else {
                return;
            };
            cell[d] = c.clamp(-2, n[d] + 1);
        }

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

                // Collect the particles within the radius without branching (most candidates are
                // outside), then call `f` for them in the same order
                let mut within = [0_usize; 32];
                let mut start = self.cell_starts[first_cell];
                let end = self.cell_starts[end_cell];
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
