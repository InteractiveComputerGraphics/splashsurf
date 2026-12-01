//! Helper functions for the binary `.xyz` float coordinate format

use crate::{Real, RealConvert};
use anyhow::Context;
use nalgebra::Vector3;
use rayon::prelude::*;
use std::path::Path;

pub fn particles_from_xyz<R: Real, P: AsRef<Path>>(
    xyz_file: P,
) -> Result<Vec<Vector3<R>>, anyhow::Error> {
    // Reading the whole file at once and converting the particles in parallel is considerably faster
    // than reading the particles one by one
    let buffer = std::fs::read(xyz_file).context("Unable to read XYZ file")?;

    // Each particle consists of three `f32` values in native byte order (incomplete trailing data is ignored)
    let to_f32 = |bytes: &[u8]| f32::from_ne_bytes(bytes.try_into().unwrap());
    let particles = buffer
        .par_chunks_exact(3 * 4)
        .map(|p| {
            Vector3::new(to_f32(&p[0..4]), to_f32(&p[4..8]), to_f32(&p[8..12]))
                .try_convert()
                .unwrap()
        })
        .collect();

    Ok(particles)
}
