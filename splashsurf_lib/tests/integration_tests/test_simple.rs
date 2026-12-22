use nalgebra::Vector3;
use splashsurf_lib::marching_cubes::check_mesh_consistency;
use splashsurf_lib::{
    Aabb3d, GridDecompositionParameters, Parameters, Real, SpatialDecomposition,
    reconstruct_surface,
};

enum Strategy {
    Global,
    SubdomainGrid,
}

fn params_with_aabb<R: Real>(
    particle_radius: R,
    compact_support_radius: R,
    cube_size: R,
    iso_surface_threshold: R,
    domain_aabb: Option<Aabb3d<R>>,
    strategy: Strategy,
) -> Parameters<R> {
    let compact_support_radius = particle_radius * compact_support_radius;
    let cube_size = particle_radius * cube_size;

    let mut parameters = Parameters::new(particle_radius, compact_support_radius, cube_size);
    parameters.iso_surface_threshold = iso_surface_threshold;
    parameters.particle_aabb = domain_aabb;
    parameters.enable_multi_threading = false;
    parameters.enable_simd = false;
    parameters.spatial_decomposition = SpatialDecomposition::None;

    match strategy {
        Strategy::Global => {}
        Strategy::SubdomainGrid => {
            parameters.spatial_decomposition =
                SpatialDecomposition::UniformGrid(GridDecompositionParameters {
                    subdomain_num_cubes_per_dim: 64,
                    auto_disable: false,
                })
        }
    }

    parameters
}

fn params<R: Real>(
    particle_radius: R,
    compact_support_radius: R,
    cube_size: R,
    iso_surface_threshold: R,
    strategy: Strategy,
) -> Parameters<R> {
    params_with_aabb(
        particle_radius,
        compact_support_radius,
        cube_size,
        iso_surface_threshold,
        None,
        strategy,
    )
}

/// This tests ensures that a surface is reconstructed properly if a single edge is above the threshold
/// on one side but outside the compact support on the other side.
#[test]
fn test_edge_above_threshold_to_outside_of_compact_support_global() {
    let particle_positions: Vec<Vector3<f32>> = vec![Vector3::new(0.01, 0.0, 0.0)];
    let parameters = params(1.0, 1.0, 1.0, 0.1, Strategy::Global);
    let reconstruction =
        reconstruct_surface::<i64, _>(particle_positions.as_slice(), &parameters).unwrap();

    println!(
        "Reconstructed mesh from {} particles has {} triangles.",
        particle_positions.len(),
        reconstruction.mesh.triangles.len()
    );

    assert_eq!(reconstruction.mesh.vertices.len(), 6, "Number of vertices");
    assert_eq!(
        reconstruction.mesh.triangles.len(),
        8,
        "Number of triangles"
    );

    // Ensure that the mesh does not have a boundary
    if let Err(e) =
        check_mesh_consistency(&reconstruction.grid, &reconstruction.mesh, true, true, true)
    {
        eprintln!("{}", e);
        panic!("Mesh contains topological/manifold errors");
    }
}

#[test]
fn test_edge_above_threshold_to_outside_of_compact_support_subdomains() {
    let particle_positions: Vec<Vector3<f32>> = vec![Vector3::new(0.01, 0.0, 0.0)];
    let parameters = params(1.0, 1.0, 1.0, 0.1, Strategy::SubdomainGrid);
    let reconstruction =
        reconstruct_surface::<i64, _>(particle_positions.as_slice(), &parameters).unwrap();

    println!(
        "Reconstructed mesh from {} particles has {} triangles.",
        particle_positions.len(),
        reconstruction.mesh.triangles.len()
    );

    assert_eq!(reconstruction.mesh.vertices.len(), 6, "Number of vertices");
    assert_eq!(
        reconstruction.mesh.triangles.len(),
        8,
        "Number of triangles"
    );

    // Ensure that the mesh does not have a boundary
    if let Err(e) =
        check_mesh_consistency(&reconstruction.grid, &reconstruction.mesh, true, true, true)
    {
        eprintln!("{}", e);
        panic!("Mesh contains topological/manifold errors");
    }
}

/// Tests that the weighted neighbor counts are only returned if requested and match a brute-force reference for both strategies
#[test]
fn test_weighted_neighbor_counts() {
    // Jittered lattice of particles spanning multiple subdomains (deterministic jitter)
    let mut rng = super::TestRng::new(12345);
    let mut jitter = || (rng.next_f64() - 0.5) * 0.02;
    let n = 10;
    let mut particle_positions: Vec<Vector3<f64>> = Vec::with_capacity(n * n * n);
    for i in 0..n {
        for j in 0..n {
            for k in 0..n {
                let p = Vector3::new(i as f64, j as f64, k as f64) * 0.05;
                particle_positions.push(p + Vector3::new(jitter(), jitter(), jitter()));
            }
        }
    }

    let particle_radius = 0.025;
    let compact_support_radius = 4.0 * particle_radius;
    let squared_support = compact_support_radius * compact_support_radius;
    let reference: Vec<f64> = particle_positions
        .iter()
        .enumerate()
        .map(|(i, x_i)| {
            particle_positions
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, x_j)| (x_i - x_j).norm_squared())
                .filter(|&d2| d2 < squared_support)
                .map(|d2| 1.0 - d2 / squared_support)
                .sum()
        })
        .collect();

    for strategy in [Strategy::Global, Strategy::SubdomainGrid] {
        let mut parameters = params(particle_radius, 4.0, 1.0, 0.6, strategy);
        if let SpatialDecomposition::UniformGrid(decomposition) =
            &mut parameters.spatial_decomposition
        {
            decomposition.subdomain_num_cubes_per_dim = 8;
        }
        let reconstruction =
            reconstruct_surface::<i64, _>(particle_positions.as_slice(), &parameters).unwrap();
        assert!(reconstruction.particle_weighted_neighbor_counts.is_none());

        parameters.weighted_neighbor_counts = true;
        let reconstruction =
            reconstruct_surface::<i64, _>(particle_positions.as_slice(), &parameters).unwrap();
        if matches!(
            parameters.spatial_decomposition,
            SpatialDecomposition::UniformGrid(_)
        ) {
            assert!(
                reconstruction
                    .subdomain_grid
                    .as_ref()
                    .unwrap()
                    .cells_per_dim()[0]
                    > 1,
                "test should cover multiple subdomains"
            );
        }
        let counts = reconstruction
            .particle_weighted_neighbor_counts
            .expect("weighted neighbor counts were requested");
        assert_eq!(counts.len(), particle_positions.len());
        for (count, expected) in counts.iter().zip(reference.iter()) {
            assert!(
                (count - expected).abs() <= 1e-10 * expected.max(1.0),
                "weighted neighbor count {count} differs from reference {expected}"
            );
        }
    }
}

/// Tests that requesting the global neighborhood lists does not change the densities and the mesh
#[test]
fn test_neighborhood_lists_do_not_change_result() {
    let mut rng = super::TestRng::new(54321);
    let particle_positions: Vec<Vector3<f32>> = (0..4000)
        .map(|_| Vector3::from_fn(|_, _| rng.next_f64() as f32))
        .collect();

    let mut parameters = params(0.025_f32, 4.0, 1.0, 0.6, Strategy::SubdomainGrid);
    parameters.enable_simd = true;
    if let SpatialDecomposition::UniformGrid(decomposition) = &mut parameters.spatial_decomposition
    {
        decomposition.subdomain_num_cubes_per_dim = 16;
    }
    let without_lists =
        reconstruct_surface::<i64, _>(particle_positions.as_slice(), &parameters).unwrap();
    parameters.global_neighborhood_list = true;
    let with_lists =
        reconstruct_surface::<i64, _>(particle_positions.as_slice(), &parameters).unwrap();

    assert!(without_lists.particle_neighbors.is_none());
    let neighbors = with_lists.particle_neighbors.as_ref().unwrap();
    assert_eq!(neighbors.len(), particle_positions.len());
    assert!(neighbors.iter().map(|n| n.len()).sum::<usize>() > 10 * particle_positions.len());
    assert_eq!(
        without_lists.particle_densities,
        with_lists.particle_densities
    );
    assert!(!without_lists.mesh.vertices.is_empty());
    assert_eq!(without_lists.mesh.vertices, with_lists.mesh.vertices);
    assert_eq!(without_lists.mesh.triangles, with_lists.mesh.triangles);
}
