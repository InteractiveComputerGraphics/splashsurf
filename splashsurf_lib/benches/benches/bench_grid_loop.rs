use criterion::{Criterion, criterion_group};
use nalgebra::{Scalar, Vector3};
use serde_derive::{Deserialize, Serialize};
use splashsurf_lib::dense_subdomains;
use splashsurf_lib::kernel::CubicSplineKernel;
use splashsurf_lib::uniform_grid::UniformCartesianCubeGrid3d;
use std::time::Duration;

// Code to generate the input data for the benchmark from dense_subdomains.rs
/*
if subdomain_particles.len() > 6800 {
    println!("{}", subdomain_particles.len());
    let arguments = GridLoopInput {
        subdomain_particles: subdomain_particles.clone(),
        subdomain_particle_densities: subdomain_particle_densities.clone(),
        subdomain_mc_grid: mc_grid.clone(),
        subdomain_ijk: *subdomain_idx.index(),
        global_mc_grid: parameters.global_marching_cubes_grid.clone(),
        cube_radius,
        squared_support_with_margin,
        particle_rest_mass: parameters.particle_rest_mass,
        compact_support_radius: parameters.compact_support_radius,
    };
    serde_json::to_writer(
        std::fs::File::create(format!(
            "density_grid_loop_subdomain_{}.json",
            flat_subdomain_idx
        ))
        .unwrap(),
        &arguments,
    )
    .unwrap();
}
 */

/// Input data of the level-set evaluation of a subdomain, serialized from a reconstruction (see above)
#[derive(Clone, Serialize, Deserialize)]
pub struct GridLoopInput<I: Scalar, R: Scalar> {
    pub subdomain_particles: Vec<Vector3<R>>,
    pub subdomain_particle_densities: Vec<R>,
    pub subdomain_mc_grid: UniformCartesianCubeGrid3d<I, R>,
    pub subdomain_ijk: [I; 3],
    pub global_mc_grid: UniformCartesianCubeGrid3d<i64, R>,
    pub cube_radius: I,
    pub squared_support_with_margin: R,
    pub particle_rest_mass: R,
    pub compact_support_radius: R,
}

impl GridLoopInput<i64, f32> {
    /// Sets all values of the level-set grid to zero
    fn reset(&self, levelset_grid: &mut dense_subdomains::LevelSetGrid<f32>) {
        levelset_grid.reset(self.subdomain_mc_grid.points_per_dim().map(|n| n as usize));
    }

    /// Returns the parameters of the level-set evaluation referencing this input
    fn parameters(&self) -> dense_subdomains::DensityGridLoopParameters<'_, i64, f32> {
        dense_subdomains::DensityGridLoopParameters {
            subdomain_mc_grid: &self.subdomain_mc_grid,
            subdomain_ijk: self.subdomain_ijk,
            global_mc_grid: &self.global_mc_grid,
            cube_radius: self.cube_radius,
            squared_support_with_margin: self.squared_support_with_margin,
            particle_rest_mass: self.particle_rest_mass,
        }
    }
}

pub fn grid_loop_no_simd(c: &mut Criterion) {
    let input: GridLoopInput<i64, f32> = serde_json::from_reader(
        std::fs::File::open("../data/density_grid_loop_subdomain_33.json").unwrap(),
    )
    .unwrap();

    let mut group = c.benchmark_group("grid_loop");
    group.sample_size(400);
    group.warm_up_time(Duration::from_secs(3));
    group.measurement_time(Duration::from_secs(20));

    group.bench_function("grid_loop_no_simd", |b| {
        let mut levelset_grid = dense_subdomains::LevelSetGrid::default();
        b.iter(|| {
            let kernel = CubicSplineKernel::new(input.compact_support_radius);
            input.reset(&mut levelset_grid);
            dense_subdomains::density_grid_loop_scalar(
                &mut levelset_grid,
                &input.subdomain_particles,
                &input.subdomain_particle_densities,
                &input.parameters(),
                &kernel,
            );
        })
    });

    group.finish();
}

pub fn grid_loop_simd(c: &mut Criterion) {
    // The dispatch falls back to the scalar evaluation without support for one of the instruction sets
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    if !(std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"))
    {
        println!("Skipping SIMD benchmark because the CPU does not support AVX2 and FMA.");
        return;
    }

    let input: GridLoopInput<i64, f32> = serde_json::from_reader(
        std::fs::File::open("../data/density_grid_loop_subdomain_33.json").unwrap(),
    )
    .unwrap();
    let kernel = CubicSplineKernel::new(input.compact_support_radius);

    let mut reference = dense_subdomains::LevelSetGrid::default();
    input.reset(&mut reference);
    dense_subdomains::density_grid_loop_scalar(
        &mut reference,
        &input.subdomain_particles,
        &input.subdomain_particle_densities,
        &input.parameters(),
        &kernel,
    );
    let mut result = dense_subdomains::LevelSetGrid::default();
    input.reset(&mut result);
    dense_subdomains::density_grid_loop_auto(
        &mut result,
        &input.subdomain_particles,
        &input.subdomain_particle_densities,
        &input.parameters(),
        &kernel,
    );
    for (i, (a, b)) in result.values().iter().zip(reference.values()).enumerate() {
        assert!(
            (a - b).abs() < f32::EPSILON * 100.0,
            "mismatch at grid point {i}: {a} (SIMD), {b} (scalar)"
        );
    }

    let mut group = c.benchmark_group("grid_loop");
    group.sample_size(600);
    group.warm_up_time(Duration::from_secs(3));
    group.measurement_time(Duration::from_secs(20));

    group.bench_function("grid_loop_simd", |b| {
        let mut levelset_grid = dense_subdomains::LevelSetGrid::default();
        b.iter(|| {
            let kernel = CubicSplineKernel::new(input.compact_support_radius);
            input.reset(&mut levelset_grid);
            dense_subdomains::density_grid_loop_auto(
                &mut levelset_grid,
                &input.subdomain_particles,
                &input.subdomain_particle_densities,
                &input.parameters(),
                &kernel,
            );
        })
    });

    group.finish();
}

criterion_group!(bench_grid_loop, grid_loop_no_simd, grid_loop_simd);
