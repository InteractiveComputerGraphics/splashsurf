//! Size limits of the data structures that use 32-bit indices
//!
//! Most indices in this crate are `usize` or of the generic index type `I`, so they do not limit
//! realistic inputs. Some data structures whose performance is bound by memory bandwidth store their
//! indices as `u32` (or compute with 32-bit SIMD lanes) instead, which limits the size of the inputs
//! they can handle. This module collects these limits in one place:
//! - The constants define the limits; the data structures refer to them and panic if one is exceeded.
//! - The `check_*` functions report an exceeded limit as a [`SizeLimitError`], so that callers can
//!   fail with a clear error before starting a step that would panic (the CLI checks the limits of
//!   all enabled post-processing steps directly after the reconstruction).
//!
//! The level-set evaluation with SIMD is checked by the reconstruction itself, it returns an error if
//! the global marching cubes grid exceeds [`MAX_GRID_POINTS_PER_DIM_NEON`] or
//! [`MAX_GRID_POINTS_PER_DIM_AVX`].
//!
//! Limits that are not covered here:
//! - The background grid of the reconstruction: the number of cells and points per dimension and the
//!   total number of points have to fit into the index type `I`. This is checked when the grid is
//!   constructed (see [`GridConstructionError`](crate::uniform_grid::GridConstructionError)).
//! - 32-bit indices with a fallback for larger inputs (no limit): the vertex-triangle adjacency of the
//!   parallel vertex normals, the column index of the SPH interpolator, the counters of the dense
//!   subdomain decomposition and the coordinates of the spatial blocks of the parallel mesh cleanup.
//! - Indices within a subdomain of the reconstruction (bounded by the subdomain size).

use crate::uniform_grid::UniformCartesianCubeGrid3d;
use crate::{Index, Real};
use thiserror::Error as ThisError;

/// Maximum number of vertices, of triangles and of half-edges of a [`HalfEdgeTriMesh`](crate::halfedge_mesh::HalfEdgeTriMesh)
///
/// The half-edge mesh stores its vertex, triangle and half-edge indices as `u32` and marks missing
/// indices with `u32::MAX`. A closed mesh has three half-edges per triangle (an open mesh one more per
/// boundary edge), so it can have at most about 1.43 billion triangles.
///
/// The half-edge mesh is used by the mesh cleanup ([`marching_cubes_cleanup`](crate::postprocessing::marching_cubes_cleanup))
/// and the barnacle [`decimation`](crate::postprocessing::decimation), see [`check_half_edge_mesh`].
pub const MAX_HALF_EDGE_MESH_ELEMENTS: usize = u32::MAX as usize - 1;

/// Maximum number of vertices of a mesh for a [`VertexVertexConnectivity`](crate::mesh::VertexVertexConnectivity)
///
/// The connectivity stores its neighbor indices as `u32`. It is used by the mesh smoothing and the
/// normal smoothing, see [`check_vertex_connectivity`].
pub const MAX_CONNECTIVITY_VERTICES: usize = u32::MAX as usize;

/// Maximum number of points per dimension of the global marching cubes grid for the level-set evaluation with NEON
///
/// The NEON implementation (used for `f32` reconstructions on aarch64 with SIMD enabled) computes the
/// global grid coordinates as `u32`, up to three (one vector of four lanes minus one) past the end of a row.
pub const MAX_GRID_POINTS_PER_DIM_NEON: u64 = u32::MAX as u64 - 4;

/// Maximum number of points per dimension of the global marching cubes grid for the level-set evaluation with AVX2
///
/// The AVX2 implementation (used for `f32` reconstructions on x86 with SIMD enabled and AVX2 and FMA
/// supported by the CPU) computes the global grid coordinates as `i32`, up to seven (one vector of eight
/// lanes minus one) past the end of a row.
pub const MAX_GRID_POINTS_PER_DIM_AVX: u64 = i32::MAX as u64 - 8;

/// Error that is returned if an input exceeds one of the size limits of this module
#[derive(Clone, Debug, PartialEq, Eq, ThisError)]
#[non_exhaustive]
pub enum SizeLimitError {
    /// The mesh is too large for a [`HalfEdgeTriMesh`](crate::halfedge_mesh::HalfEdgeTriMesh) (see [`MAX_HALF_EDGE_MESH_ELEMENTS`])
    #[error(
        "the mesh is too large for a half-edge mesh: it has {num_vertices} vertices and {num_triangles} triangles (at least {} half-edges), but at most {MAX_HALF_EDGE_MESH_ELEMENTS} of each are supported (32-bit indices)",
        num_triangles.saturating_mul(3)
    )]
    HalfEdgeMesh {
        num_vertices: usize,
        num_triangles: usize,
    },
    /// The mesh has too many vertices for a [`VertexVertexConnectivity`](crate::mesh::VertexVertexConnectivity) (see [`MAX_CONNECTIVITY_VERTICES`])
    #[error(
        "the mesh has too many vertices ({num_vertices}) for a vertex-vertex connectivity, at most {MAX_CONNECTIVITY_VERTICES} are supported (32-bit neighbor indices)"
    )]
    VertexConnectivity { num_vertices: usize },
    /// The marching cubes grid has too many points per dimension for an operation
    #[error(
        "the marching cubes grid has too many points per dimension ({points_per_dim:?}) for the {operation}, at most {max} are supported ({index_type} grid coordinates)"
    )]
    GridPointsPerDim {
        /// Number of grid points per dimension
        points_per_dim: [u64; 3],
        /// Maximum number of grid points per dimension
        max: u64,
        /// Operation that has the limit
        operation: &'static str,
        /// Type of the grid coordinates of the operation
        index_type: &'static str,
    },
}

/// Checks that a triangle mesh can be converted into a [`HalfEdgeTriMesh`](crate::halfedge_mesh::HalfEdgeTriMesh) (see [`MAX_HALF_EDGE_MESH_ELEMENTS`])
///
/// Required by the mesh cleanup and the barnacle decimation. Only the half-edges of the triangles
/// are counted: an open mesh with almost the maximum number of half-edges can still exceed the limit
/// with its boundary half-edges (the construction of the half-edge mesh panics in this case).
pub fn check_half_edge_mesh(
    num_vertices: usize,
    num_triangles: usize,
) -> Result<(), SizeLimitError> {
    if num_vertices > MAX_HALF_EDGE_MESH_ELEMENTS
        || num_triangles.saturating_mul(3) > MAX_HALF_EDGE_MESH_ELEMENTS
    {
        return Err(SizeLimitError::HalfEdgeMesh {
            num_vertices,
            num_triangles,
        });
    }
    Ok(())
}

/// Checks that a [`VertexVertexConnectivity`](crate::mesh::VertexVertexConnectivity) can be built for a mesh with the given number of vertices (see [`MAX_CONNECTIVITY_VERTICES`])
///
/// Required by the mesh smoothing and the normal smoothing.
pub fn check_vertex_connectivity(num_vertices: usize) -> Result<(), SizeLimitError> {
    if num_vertices > MAX_CONNECTIVITY_VERTICES {
        return Err(SizeLimitError::VertexConnectivity { num_vertices });
    }
    Ok(())
}

/// Checks that the level-set evaluation with SIMD (if it is used) can be performed on the given global marching cubes grid (see [`MAX_GRID_POINTS_PER_DIM_NEON`] and [`MAX_GRID_POINTS_PER_DIM_AVX`])
///
/// The SIMD implementations are only used for `f32` reconstructions with SIMD enabled, the CPU
/// support is detected at runtime.
pub(crate) fn check_simd_level_set_grid<I: Index, R: Real>(
    global_mc_grid: &UniformCartesianCubeGrid3d<I, R>,
    enable_simd: bool,
) -> Result<(), SizeLimitError> {
    use crate::utils::{SimdFeatures, detect_simd_support, try_cast_ref};

    // Same condition as the dispatch to the SIMD implementations of the level-set evaluation
    if !enable_simd || try_cast_ref::<R, f32>(&R::zero()).is_none() {
        return Ok(());
    }
    match detect_simd_support() {
        Some(SimdFeatures::Neon) => check_grid_points_per_dim(
            global_mc_grid.points_per_dim(),
            MAX_GRID_POINTS_PER_DIM_NEON,
            "level-set evaluation with NEON",
            "u32",
        ),
        Some(SimdFeatures::Avx2Fma) => check_grid_points_per_dim(
            global_mc_grid.points_per_dim(),
            MAX_GRID_POINTS_PER_DIM_AVX,
            "level-set evaluation with AVX2",
            "i32",
        ),
        None => Ok(()),
    }
}

/// Checks that all numbers of grid points per dimension are at most `max`
fn check_grid_points_per_dim<I: Index>(
    points_per_dim: &[I; 3],
    max: u64,
    operation: &'static str,
    index_type: &'static str,
) -> Result<(), SizeLimitError> {
    // The number of points is never negative, a number that does not fit into `u64` exceeds any limit
    let points_per_dim = points_per_dim.map(|n| n.to_u64().unwrap_or(u64::MAX));
    if points_per_dim.iter().any(|&n| n > max) {
        return Err(SizeLimitError::GridPointsPerDim {
            points_per_dim,
            max,
            operation,
            index_type,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_check_half_edge_mesh() {
        assert!(
            check_half_edge_mesh(MAX_HALF_EDGE_MESH_ELEMENTS, MAX_HALF_EDGE_MESH_ELEMENTS / 3)
                .is_ok()
        );
        assert!(check_half_edge_mesh(MAX_HALF_EDGE_MESH_ELEMENTS + 1, 1).is_err());
        let err = check_half_edge_mesh(10, MAX_HALF_EDGE_MESH_ELEMENTS / 3 + 1).unwrap_err();
        assert!(
            err.to_string()
                .starts_with("the mesh is too large for a half-edge mesh")
        );
    }

    #[test]
    fn test_check_vertex_connectivity() {
        assert!(check_vertex_connectivity(MAX_CONNECTIVITY_VERTICES).is_ok());
        assert_eq!(
            check_vertex_connectivity(MAX_CONNECTIVITY_VERTICES + 1),
            Err(SizeLimitError::VertexConnectivity {
                num_vertices: MAX_CONNECTIVITY_VERTICES + 1
            })
        );
    }

    /// A particle far away from the others leads to a grid that is too large for the level-set evaluation with SIMD
    #[test]
    fn test_simd_level_set_grid_limit() {
        use crate::{Parameters, reconstruct_surface};
        use nalgebra::Vector3;

        // About 10^10 grid points along the x-axis (more than both SIMD limits)
        let r = 1e-5;
        let particles = [Vector3::new(0.0, 0.0, 0.0), Vector3::new(5e4, 0.0, 0.0)];
        let params = Parameters::<f64>::new(r, 4.0 * r, 0.5 * r);

        // `f64` reconstructions do not use the SIMD level-set evaluation
        assert!(reconstruct_surface::<i64, f64>(&particles, &params).is_ok());

        let particles = particles.map(|p| p.cast::<f32>());
        let params = params.try_convert::<f32>().unwrap();
        let result = reconstruct_surface::<i64, f32>(&particles, &params);
        if crate::utils::detect_simd_support().is_some() {
            let err = format!("{:#}", anyhow::Error::from(result.unwrap_err()));
            assert!(err.contains("for the level-set evaluation with"), "{err}");
        } else {
            assert!(result.is_ok());
        }
        // Without SIMD, the same reconstruction works
        let params = Parameters {
            enable_simd: false,
            ..params
        };
        assert!(reconstruct_surface::<i64, f32>(&particles, &params).is_ok());
    }
}
