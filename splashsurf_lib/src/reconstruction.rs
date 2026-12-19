use crate::dense_subdomains::{
    GlobalDensitiesAndNeighbors, compute_global_densities_and_neighbors, decomposition,
    initialize_parameters, reconstruct_subdomains, stitching,
    subdomain_classification::GhostMarginClassifier,
};
use crate::density_map::compute_weighted_neighbor_counts;
use crate::mesh::TriMesh3d;
use crate::uniform_grid::UniformGrid;
use crate::workspace::LocalReconstructionWorkspace;
use crate::{
    Index, Parameters, Real, ReconstructionError, SurfaceReconstruction, density_map, kernel,
    marching_cubes, neighborhood_search, profile,
};
use anyhow::Context;
use log::{info, trace};
use nalgebra::Vector3;

/// Performs a surface reconstruction with a regular grid for domain decomposition
pub(crate) fn reconstruct_surface_subdomain_grid<I: Index, R: Real>(
    particle_positions: &[Vector3<R>],
    parameters: &Parameters<R>,
    output_surface: &mut SurfaceReconstruction<I, R>,
) -> Result<(), anyhow::Error> {
    profile!("surface reconstruction subdomain-grid");

    let internal_parameters =
        initialize_parameters(parameters, particle_positions, output_surface)?;
    output_surface.subdomain_grid = Some(internal_parameters.subdomain_grid.clone());
    output_surface.grid = internal_parameters
        .global_marching_cubes_grid()
        .context("failed to convert global marching cubes grid")?;

    let subdomains =
        decomposition::<I, R, GhostMarginClassifier<I>>(&internal_parameters, particle_positions)?;

    let GlobalDensitiesAndNeighbors {
        densities: particle_densities,
        weighted_neighbor_counts: particle_weighted_neighbor_counts,
        neighbors: particle_neighbors,
    } = compute_global_densities_and_neighbors(
        &internal_parameters,
        particle_positions,
        &subdomains,
        parameters.enable_simd,
    );

    let surface_patches = reconstruct_subdomains(
        &internal_parameters,
        particle_positions,
        &particle_densities,
        &subdomains,
        parameters.enable_simd,
    );

    // The particle lists of the subdomains are not needed anymore, free them before the stitching (which
    // allocates the global mesh while the patches are still alive and determines the peak memory)
    drop(subdomains);
    let global_mesh = stitching(surface_patches);
    info!(
        "Global mesh has {} vertices and {} triangles.",
        global_mesh.vertices.len(),
        global_mesh.triangles.len()
    );

    output_surface.mesh = global_mesh;
    output_surface.particle_densities = Some(particle_densities);
    output_surface.particle_weighted_neighbor_counts = particle_weighted_neighbor_counts;
    // The global neighborhood lists are only computed if requested (requires merging). Reset them otherwise,
    // so that a reused output does not keep the lists of a previous reconstruction.
    output_surface.particle_neighbors = particle_neighbors;
    Ok(())
}

/// Performs a global surface reconstruction without domain decomposition
pub(crate) fn reconstruct_surface_global<I: Index, R: Real>(
    particle_positions: &[Vector3<R>],
    parameters: &Parameters<R>,
    output_surface: &mut SurfaceReconstruction<I, R>,
) -> Result<(), ReconstructionError<I, R>> {
    profile!("reconstruct_surface_global");

    // Multiple local workspaces are only needed for processing different subdomains in parallel.
    // However, in this global surface reconstruction without domain decomposition, each step in the
    // reconstruction pipeline manages its memory on its own.
    let mut workspace = output_surface
        .workspace
        .get_local_with_capacity(particle_positions.len())
        .borrow_mut();

    // Reuse allocated memory: swap particle densities from output object into the workspace if the former has a larger capacity
    fn swap_output_vec<T>(output_vec: &mut Option<Vec<T>>, workspace_vec: &mut Vec<T>) {
        if output_vec.as_ref().map(Vec::capacity).unwrap_or(0) > workspace_vec.capacity() {
            std::mem::swap(output_vec.as_mut().unwrap(), workspace_vec);
        }
    }

    swap_output_vec(
        &mut output_surface.particle_densities,
        &mut workspace.particle_densities,
    );
    swap_output_vec(
        &mut output_surface.particle_neighbors,
        &mut workspace.particle_neighbor_lists,
    );

    // Clear the current mesh, as reconstruction will be appended to output
    output_surface.mesh.clear();
    // The global reconstruction does not use a subdomain grid (clear it if the output is reused)
    output_surface.subdomain_grid = None;
    // Perform global reconstruction without domain decomposition
    reconstruct_single_surface_append(
        &mut *workspace,
        &output_surface.grid,
        particle_positions,
        parameters,
        &mut output_surface.mesh,
    )?;

    output_surface.particle_densities = Some(std::mem::take(&mut workspace.particle_densities));
    output_surface.particle_neighbors =
        Some(std::mem::take(&mut workspace.particle_neighbor_lists));

    // Weighted neighbor counts from the (global) neighborhood lists
    output_surface.particle_weighted_neighbor_counts = if parameters.weighted_neighbor_counts {
        let mut weighted_neighbor_counts = output_surface
            .particle_weighted_neighbor_counts
            .take()
            .unwrap_or_default();
        compute_weighted_neighbor_counts(
            particle_positions,
            output_surface
                .particle_neighbors
                .as_deref()
                .unwrap_or_default(),
            parameters.compact_support_radius,
            parameters.enable_multi_threading,
            &mut weighted_neighbor_counts,
        );
        Some(weighted_neighbor_counts)
    } else {
        None
    };

    Ok(())
}

/// Performs global neighborhood search and computes per particle densities
pub(crate) fn compute_particle_densities_and_neighbors<I: Index, R: Real>(
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
    parameters: &Parameters<R>,
    particle_neighbor_lists: &mut Vec<Vec<usize>>,
    densities: &mut Vec<R>,
) {
    profile!("compute_particle_densities_and_neighbors");

    let particle_rest_density = parameters.rest_density;
    let particle_rest_volume = kernel::Volume::cube_particle(parameters.particle_radius);
    let particle_rest_mass = particle_rest_volume * particle_rest_density;

    trace!("Starting neighborhood search...");
    neighborhood_search::search_inplace::<I, R>(
        grid.aabb(),
        particle_positions,
        parameters.compact_support_radius,
        parameters.enable_multi_threading,
        particle_neighbor_lists,
    );

    trace!("Computing particle densities...");
    density_map::compute_particle_densities_inplace::<I, R>(
        particle_positions,
        particle_neighbor_lists.as_slice(),
        parameters.compact_support_radius,
        particle_rest_mass,
        parameters.enable_multi_threading,
        densities,
    );
}

/// Reconstruct a surface, appends triangulation to the given mesh
pub(crate) fn reconstruct_single_surface_append<I: Index, R: Real>(
    workspace: &mut LocalReconstructionWorkspace<R>,
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
    parameters: &Parameters<R>,
    output_mesh: &mut TriMesh3d<R>,
) -> Result<(), ReconstructionError<I, R>> {
    let particle_rest_density = parameters.rest_density;
    let particle_rest_volume = kernel::Volume::cube_particle(parameters.particle_radius);
    let particle_rest_mass = particle_rest_volume * particle_rest_density;

    let particle_densities = {
        compute_particle_densities_and_neighbors(
            grid,
            particle_positions,
            parameters,
            &mut workspace.particle_neighbor_lists,
            &mut workspace.particle_densities,
        );
        workspace.particle_densities.as_slice()
    };

    // Create a new density map, reusing memory with the workspace is bad for cache efficiency
    // Alternatively one could reuse memory with a custom caching allocator
    let mut density_map = Default::default();
    density_map::generate_sparse_density_map(
        grid,
        particle_positions,
        particle_densities,
        None,
        particle_rest_mass,
        parameters.compact_support_radius,
        parameters.cube_size,
        parameters.enable_multi_threading,
        &mut density_map,
    )?;

    marching_cubes::triangulate_density_map_append(
        grid,
        &density_map,
        parameters.iso_surface_threshold,
        output_mesh,
    )?;

    Ok(())
}
