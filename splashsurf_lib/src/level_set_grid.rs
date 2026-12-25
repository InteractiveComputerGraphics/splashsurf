//! Storage for the level-set values of a subdomain that is reused for many subdomains
//!
//! The grid of a subdomain has a fixed number of points, no matter how many particles are in the subdomain. If
//! there are only a few, most of the values are zero, and visiting all of them (to clear the grid or to search for the
//! surface) is far more expensive than evaluating the level set. The [`LevelSetGrid`] therefore keeps track of
//! the rows (grid points with the same x- and y-index) that may contain non-zero values. Only these rows are cleared
//! for the next subdomain and searched for the surface.

use crate::Real;
use std::ops::Range;

/// Number of cells per word of [`LevelSetGrid::inside_flags`], one less than the number of points
const CELLS_PER_WORD: usize = u128::BITS as usize - 1;

/// Level-set values at the grid points of a subdomain
///
/// Invariants:
///  - All values outside of the touched rows are zero. Values can only be modified after touching their rows (see `touch_rows`).
///  - There is exactly one value per grid point (unsafe code relies on this to stay inside of the grid).
#[derive(Clone, Debug, Default)]
pub struct LevelSetGrid<R: Real> {
    points_per_dim: [usize; 3],
    /// Level-set values of all grid points, the z-index varies fastest
    values: Vec<R>,
    /// Rows that may contain non-zero values
    touched_rows: TouchedRows,
    /// One bit per grid point that is set if the point is inside of the surface
    ///
    /// Every row starts with a new word. The last point of a word is repeated as the first point of the next word,
    /// so that both end points of every cell are in the same word. The flags outside of the touched rows are zero.
    inside_flags: Vec<u128>,
}

impl<R: Real> LevelSetGrid<R> {
    /// Sets all values to zero and changes the number of grid points
    ///
    /// # Panics
    /// Panics if the total number of grid points does not fit into `usize`.
    pub fn reset(&mut self, points_per_dim: [usize; 3]) {
        let [nx, ny, nz] = points_per_dim;
        let num_rows = nx.checked_mul(ny);
        let num_points = num_rows
            .and_then(|num_rows| num_rows.checked_mul(nz))
            .expect("the number of grid points has to fit into usize");

        self.clear_touched_rows();
        debug_assert!(self.values.iter().all(|value| value.is_zero()));
        debug_assert!(self.inside_flags.iter().all(|&flags| flags == 0));

        self.values.resize(num_points, R::zero());
        self.points_per_dim = points_per_dim;
        self.touched_rows.reset(nx, ny);
        // Does not overflow, there are at most as many words as points
        self.inside_flags.resize(nx * ny * self.words_per_row(), 0);
    }

    /// Sets the values and flags of the touched rows to zero (but keeps the rows marked)
    fn clear_touched_rows(&mut self) {
        let nz = self.points_per_dim[2];
        let words_per_row = self.words_per_row();
        for row in self.touched_rows.iter() {
            self.values[row * nz..][..nz].fill(R::zero());
            self.inside_flags[row * words_per_row..][..words_per_row].fill(0);
        }
    }

    /// The number of grid points per dimension
    pub fn points_per_dim(&self) -> [usize; 3] {
        self.points_per_dim
    }

    /// The level-set values of all grid points, the z-index varies fastest
    pub fn values(&self) -> &[R] {
        &self.values
    }

    /// Marks a range of rows (y-indices) of a plane (x-index) as touched and returns the values from the first of these rows on
    ///
    /// Only values of the given rows may be changed. The returned slice nevertheless extends to the end of the grid,
    /// because the SIMD loop also writes the unchanged values behind the end of a row.
    #[inline(always)]
    pub(crate) fn touch_rows(&mut self, plane: usize, rows: Range<usize>) -> &mut [R] {
        let [_, ny, nz] = self.points_per_dim;
        debug_assert!(rows.start <= rows.end && rows.end <= ny);
        let first_value = (plane * ny + rows.start) * nz;
        self.touched_rows.insert(plane, rows);
        &mut self.values[first_value..]
    }

    /// Determines which grid points are inside of the surface, i.e. have a value above the threshold
    ///
    /// # Panics
    /// Panics if the threshold is negative or NaN, because the points of untouched rows are always outside.
    pub(crate) fn update_inside_flags(&mut self, surface_threshold: R) {
        assert!(
            surface_threshold >= R::zero(),
            "the surface threshold must not be negative"
        );
        let nz = self.points_per_dim[2];
        let words_per_row = self.words_per_row();
        for row in self.touched_rows.iter() {
            let values = &self.values[row * nz..][..nz];
            let flags = &mut self.inside_flags[row * words_per_row..][..words_per_row];
            for (word, flags) in flags.iter_mut().enumerate() {
                let start = word * CELLS_PER_WORD;
                let end = (start + CELLS_PER_WORD + 1).min(nz);
                *flags = flags_above_threshold(&values[start..end], surface_threshold);
            }
        }
    }

    /// Calls the function for all cells that are intersected by the surface in the order of their flat indices
    ///
    /// The arguments are the index of the cell and the inside flags of its corners in the local order of the points
    /// of a cell (bit `c` for point `c`), as determined by the last call of [`Self::update_inside_flags`].
    #[inline(always)]
    pub(crate) fn for_each_surface_cell(&self, mut f: impl FnMut([usize; 3], usize)) {
        let [nx, ny, nz] = self.points_per_dim;
        let words_per_row = self.words_per_row();

        for i in 0..nx.saturating_sub(1) {
            // Cells with at least one touched row
            let [rows, next_rows] = [i, i + 1].map(|i| &self.touched_rows.planes[i]);
            let first = rows.start.min(next_rows.start).saturating_sub(1);
            let end = rows.end.max(next_rows.end).min(ny - 1);
            for j in first..end {
                for word in 0..words_per_row {
                    let flags = |i, j| self.inside_flags[(i * ny + j) * words_per_row + word];
                    // The four edges of the cells along z
                    let edges = [
                        flags(i, j),
                        flags(i + 1, j),
                        flags(i + 1, j + 1),
                        flags(i, j + 1),
                    ];
                    let any = edges[0] | edges[1] | edges[2] | edges[3];
                    let all = edges[0] & edges[1] & edges[2] & edges[3];

                    // The surface intersects the cells with points inside and outside
                    let first_cell = word * CELLS_PER_WORD;
                    let num_cells = (nz - 1 - first_cell).min(CELLS_PER_WORD);
                    let surface_cells =
                        (any | (any >> 1)) & !(all & (all >> 1)) & lowest_bits(num_cells);

                    for k in set_bits(surface_cells) {
                        let corners = edges.iter().enumerate().fold(0, |corners, (e, edge)| {
                            let [lower, upper] =
                                [edge >> k, edge >> (k + 1)].map(|flags| flags as usize & 1);
                            corners | lower << e | upper << (e + 4)
                        });
                        f([i, j, first_cell + k], corners);
                    }
                }
            }
        }
    }

    fn words_per_row(&self) -> usize {
        self.points_per_dim[2]
            .saturating_sub(1)
            .div_ceil(CELLS_PER_WORD)
    }
}

/// Range of rows in each plane of a [`LevelSetGrid`]
#[derive(Clone, Debug, Default)]
struct TouchedRows {
    /// Number of rows in a plane (grid points with the same x-index)
    rows_per_plane: usize,
    /// Range of the y-indices of the rows for every plane, empty ranges start at the end of the plane
    planes: Vec<Range<usize>>,
}

impl TouchedRows {
    /// Removes all rows and changes the size of the grid
    fn reset(&mut self, num_planes: usize, rows_per_plane: usize) {
        self.rows_per_plane = rows_per_plane;
        self.planes.clear();
        self.planes.resize(num_planes, rows_per_plane..0);
    }

    /// Enlarges the range of the plane with the given x-index such that it contains the given rows (y-indices)
    #[inline(always)]
    fn insert(&mut self, plane: usize, rows: Range<usize>) {
        let plane = &mut self.planes[plane];
        plane.start = plane.start.min(rows.start);
        plane.end = plane.end.max(rows.end);
    }

    /// Returns the flat indices of all rows in ascending order
    fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.planes.iter().enumerate().flat_map(|(i, rows)| {
            let first_row = i * self.rows_per_plane;
            first_row + rows.start..first_row + rows.end
        })
    }
}

/// Returns a bit for each of the (at most 128) values that is set if the value is above the threshold
#[inline]
fn flags_above_threshold<R: Real>(values: &[R], threshold: R) -> u128 {
    // Operations on `u64` are a lot cheaper than on `u128`
    values.chunks(64).rev().fold(0, |flags, values| {
        let chunk_flags = values.iter().enumerate().fold(0_u64, |flags, (k, &v)| {
            flags | u64::from(v > threshold) << k
        });
        flags << 64 | u128::from(chunk_flags)
    })
}

/// Returns a word with the given number of lowest bits set
#[inline]
fn lowest_bits(count: usize) -> u128 {
    debug_assert!(count <= u128::BITS as usize);
    if count == 0 {
        0
    } else {
        u128::MAX >> (u128::BITS as usize - count)
    }
}

/// Returns the indices of all set bits in ascending order
#[inline]
fn set_bits(mut word: u128) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        (word != 0).then(|| {
            let bit = word.trailing_zeros() as usize;
            word &= word - 1;
            bit
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::TestRng;

    /// Reference for [`LevelSetGrid::for_each_surface_cell`] that visits all cells and corners
    fn surface_cells(grid: &LevelSetGrid<f32>, threshold: f32) -> Vec<([usize; 3], usize)> {
        let [nx, ny, nz] = grid.points_per_dim;
        let corner_offsets = [[0, 0], [1, 0], [1, 1], [0, 1]];
        let mut cells = Vec::new();
        for i in 0..nx - 1 {
            for j in 0..ny - 1 {
                for k in 0..nz - 1 {
                    let mut corners = 0;
                    for c in 0..8 {
                        let [di, dj] = corner_offsets[c % 4];
                        let point = ((i + di) * ny + j + dj) * nz + k + c / 4;
                        corners |= usize::from(grid.values[point] > threshold) << c;
                    }
                    if corners != 0 && corners != 0b1111_1111 {
                        cells.push(([i, j, k], corners));
                    }
                }
            }
        }
        cells
    }

    /// Reuses one grid for full and almost empty subdomains of different sizes, with one or several words of inside flags per row
    #[test]
    fn test_level_set_grid_reuse() {
        let mut rng = TestRng::new(7);
        let mut grid = LevelSetGrid::<f32>::default();
        let threshold = 0.6;
        let mut num_cells = 0;

        for points_per_dim in [
            [9, 9, 9],
            [4, 128, 128],
            [3, 129, 129],
            [3, 300, 257],
            [9, 9, 9],
            [2, 2, 2],
        ] {
            let [nx, ny, nz] = points_per_dim;
            for num_blocks in [40, 1, 0, 2] {
                grid.reset(points_per_dim);
                assert_eq!(grid.values().len(), nx * ny * nz);
                assert!(grid.values().iter().all(|&v| v == 0.0));

                for _ in 0..num_blocks {
                    let mut range = |n: usize| {
                        let start = (rng.next_f32() * n as f32) as usize;
                        start..(start + 1 + (rng.next_f32() * 70.0) as usize).min(n)
                    };
                    let (x, y, z) = (range(nx), range(ny), range(nz));
                    for i in x {
                        let rows = grid.touch_rows(i, y.clone()).chunks_mut(nz);
                        for row in rows.take(y.len()) {
                            for value in &mut row[z.clone()] {
                                *value += rng.next_f32();
                            }
                        }
                    }
                }

                grid.update_inside_flags(threshold);
                let mut cells = Vec::new();
                grid.for_each_surface_cell(|cell, corners| cells.push((cell, corners)));
                assert_eq!(
                    cells,
                    surface_cells(&grid, threshold),
                    "{num_blocks} blocks in a grid with {points_per_dim:?} points"
                );
                assert!(num_blocks > 0 || cells.is_empty());
                num_cells += cells.len();
            }
        }
        assert!(num_cells > 10_000, "test should cover many surface cells");
    }

    #[test]
    #[should_panic(expected = "the number of grid points has to fit into usize")]
    fn test_level_set_grid_too_large() {
        LevelSetGrid::<f32>::default().reset([2, 1 << (usize::BITS / 2), 1 << (usize::BITS / 2)]);
    }

    #[test]
    #[should_panic(expected = "the surface threshold must not be negative")]
    fn test_level_set_grid_negative_threshold() {
        let mut grid = LevelSetGrid::<f32>::default();
        grid.reset([2; 3]);
        grid.update_inside_flags(-0.1);
    }

    #[test]
    fn test_touched_rows() {
        let mut rows = TouchedRows::default();
        assert_eq!(rows.iter().count(), 0);

        rows.reset(5, 200);
        assert_eq!(rows.iter().count(), 0);
        rows.insert(1, 128..130);
        rows.insert(4, 199..200);
        rows.insert(1, 126..127);
        assert_eq!(rows.iter().collect::<Vec<_>>(), [326, 327, 328, 329, 999]);

        rows.insert(0, 0..200);
        assert!(rows.iter().take(200).eq(0..200));
        rows.reset(2, 3);
        assert_eq!(rows.iter().count(), 0);
    }
}
