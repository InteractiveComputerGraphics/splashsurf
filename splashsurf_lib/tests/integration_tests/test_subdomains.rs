use all_asserts::assert_range;
use nalgebra::Vector3;
use splashsurf_lib::GridDecompositionParameters;
#[cfg(feature = "io")]
use splashsurf_lib::io::vtk_format::write_vtk;
use splashsurf_lib::marching_cubes::check_mesh_consistency;
use std::path::Path;

macro_rules! generate_single_particle_test {
    ($test_name:ident, $output_file:literal, cube_size = $cube_size_rel:literal, tris = $range_tri:expr, verts = $range_vert:expr, subdomains = $range_subdomains:expr) => {
        #[test]
        fn $test_name() -> Result<(), Box<dyn std::error::Error>> {
            let output_file = Path::new("../out/").join($output_file);

            let particle_positions = vec![Vector3::new(0.0, 0.0, 0.0)];

            let particle_radius = 0.025;
            let mut parameters = splashsurf_lib::Parameters::new(
                particle_radius,
                4.0 * particle_radius,
                $cube_size_rel * particle_radius,
            );
            parameters.spatial_decomposition =
                splashsurf_lib::SpatialDecomposition::UniformGrid(GridDecompositionParameters {
                    subdomain_num_cubes_per_dim: 64,
                    auto_disable: false,
                });

            let reconstruction =
                splashsurf_lib::reconstruct_surface::<i64, f32>(&particle_positions, &parameters)?;
            #[cfg(feature = "io")]
            {
                write_vtk(&reconstruction.mesh, &output_file, "mesh")?;
            }
            #[cfg(not(feature = "io"))]
            {
                let _ = &output_file;
            }

            assert_range!(
                $range_tri,
                reconstruction.mesh.triangles.len(),
                "number of triangles should be in range"
            );
            assert_range!(
                $range_vert,
                reconstruction.mesh.vertices.len(),
                "number of vertices should be in range"
            );

            if let Err(e) =
                check_mesh_consistency(&reconstruction.grid, &reconstruction.mesh, true, true, true)
            {
                eprintln!("{}", e);
                panic!("mesh contains topological/manifold errors");
            }

            let subdomain_grid = reconstruction
                .subdomain_grid
                .as_ref()
                .expect("subdomain grid should be present");
            assert_range!(
                $range_subdomains,
                subdomain_grid.cells_per_dim().iter().product::<i64>(),
                "number of subdomains should be in range"
            );

            Ok(())
        }
    };
}

generate_single_particle_test!(
    test_single_particle_c0_5,
    "single_particle_c0_5.vtk",
    cube_size = 0.5,
    tris = (240..260),
    verts = (120..135),
    subdomains = (1..=1)
);

generate_single_particle_test!(
    test_single_particle_c0_1,
    "single_particle_c0_1.vtk",
    cube_size = 0.1,
    tris = (5700..6000),
    verts = (2800..3000),
    subdomains = (7..=9)
);

generate_single_particle_test!(
    test_single_particle_c0_025,
    "single_particle_c0_025.vtk",
    cube_size = 0.025,
    tris = (90000..100000),
    verts = (45000..48000),
    subdomains = (330..350)
);

/// Reconstructs a block of fluid together with isolated particles
///
/// The buffers for the level set are reused for all subdomains processed by a thread and only cleared where
/// necessary. Almost empty subdomains must not be affected by the values of a full subdomain and the other way
/// around, so the mesh has to be consistent and independent of the number of threads.
#[test]
fn test_block_and_isolated_particles() {
    fn check<R: splashsurf_lib::Real>(enable_simd: bool) {
        let real = |x: f64| R::from_f64(x).unwrap();
        let block = (0..1000).map(|i| [i / 100, i / 10 % 10, i % 10].map(|x| 0.05 * x as f64));
        let isolated = (0..8).map(|i| [1.5 + 0.61 * i as f64, 0.37 * i as f64, 0.13 * i as f64]);
        let particles = block
            .chain(isolated)
            .map(|x| Vector3::from(x.map(real)))
            .collect::<Vec<_>>();

        // The last numbers of cubes need several words per row for the inside flags (one word covers 127 cells)
        for subdomain_num_cubes_per_dim in [5, 16, 64, 127, 128, 130] {
            let mut parameters =
                splashsurf_lib::Parameters::new_relative(real(0.025), real(4.0), real(0.75));
            parameters.enable_simd = enable_simd;
            parameters.spatial_decomposition =
                splashsurf_lib::SpatialDecomposition::UniformGrid(GridDecompositionParameters {
                    subdomain_num_cubes_per_dim,
                    auto_disable: false,
                });

            let [sequential, parallel] = [1, 4].map(|num_threads| {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(num_threads)
                    .build()
                    .unwrap()
                    .install(|| {
                        splashsurf_lib::reconstruct_surface::<i64, R>(&particles, &parameters)
                    })
                    .unwrap()
            });

            let config = format!("{subdomain_num_cubes_per_dim} cubes, SIMD: {enable_simd}");
            if let Err(e) =
                check_mesh_consistency(&sequential.grid, &sequential.mesh, true, true, true)
            {
                panic!("mesh contains topological/manifold errors ({config}): {e}");
            }
            assert!(sequential.mesh.triangles.len() > 1000, "{config}");
            assert_eq!(sequential.mesh.vertices, parallel.mesh.vertices, "{config}");
            assert_eq!(
                sequential.mesh.triangles, parallel.mesh.triangles,
                "{config}"
            );
        }
    }

    check::<f32>(true);
    check::<f32>(false);
    check::<f64>(false);
}

/// Negative or undefined thresholds are rejected instead of returning an invalid mesh
#[test]
fn test_invalid_iso_surface_threshold() {
    let particles = [Vector3::new(0.0, 0.0, 0.0)];
    for spatial_decomposition in [
        splashsurf_lib::SpatialDecomposition::None,
        splashsurf_lib::SpatialDecomposition::UniformGrid(GridDecompositionParameters {
            subdomain_num_cubes_per_dim: 64,
            auto_disable: false,
        }),
    ] {
        let mut parameters = splashsurf_lib::Parameters::<f32>::new_relative(0.025, 4.0, 0.75);
        parameters.spatial_decomposition = spatial_decomposition;
        for threshold in [-0.1, f32::NAN, f32::INFINITY] {
            parameters.iso_surface_threshold = threshold;
            let error = splashsurf_lib::reconstruct_surface::<i64, f32>(&particles, &parameters)
                .expect_err("the threshold is invalid");
            assert!(error.to_string().contains("iso surface threshold"));
        }
        parameters.iso_surface_threshold = 0.0;
        assert!(splashsurf_lib::reconstruct_surface::<i64, f32>(&particles, &parameters).is_ok());
    }
}
