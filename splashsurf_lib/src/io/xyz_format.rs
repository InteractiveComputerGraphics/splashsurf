//! Helper functions for the binary `.xyz` float coordinate format

use crate::{Real, RealConvert};
use anyhow::Context;
use nalgebra::Vector3;
use rayon::prelude::*;
use std::any::Any;
use std::fs::File;
use std::path::Path;

/// Number of bytes per particle: three `f32` values in native byte order
const PARTICLE_BYTES: usize = 3 * size_of::<f32>();

pub fn particles_from_xyz<R: Real, P: AsRef<Path>>(
    xyz_file: P,
) -> Result<Vec<Vector3<R>>, anyhow::Error> {
    let file = File::open(xyz_file).context("Unable to open XYZ file for reading")?;
    let file_len = file
        .metadata()
        .context("Unable to read size of XYZ file")?
        .len();
    // Incomplete trailing data is ignored
    let num_particles = usize::try_from(file_len).context("XYZ file too large")? / PARTICLE_BYTES;

    // The file is read directly into the memory of the returned vector. A zeroed `f32` buffer is used so that
    // the memory is initialized without touching it (zeroed allocations are usually served by fresh pages).
    let mut coords = vec![0.0f32; 3 * num_particles];
    {
        let bytes: &mut [u8] = f32_as_bytes_mut(&mut coords);
        read_exact_at_parallel(&file, bytes).context("Unable to read XYZ file")?;
    }
    let particles = f32_coords_into_vectors(coords);

    // Avoid a conversion pass if the requested type is `f32`
    let particles: Box<dyn Any> = Box::new(particles);
    match particles.downcast::<Vec<Vector3<R>>>() {
        Ok(particles) => Ok(*particles),
        Err(particles) => {
            let particles = particles
                .downcast::<Vec<Vector3<f32>>>()
                .expect("vector of f32 particles");
            Ok(particles
                .par_iter()
                .map(|p| p.try_convert().unwrap())
                .collect())
        }
    }
}

/// Views a slice of `f32` values as bytes
fn f32_as_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: `f32` has no padding and every byte pattern is a valid `f32`, the length and lifetime are the same
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), size_of_val(values)) }
}

/// Reinterprets a vector of consecutive x, y, z coordinates as a vector of points without copying
fn f32_coords_into_vectors(coords: Vec<f32>) -> Vec<Vector3<f32>> {
    assert_eq!(coords.len() % 3, 0);
    assert_eq!(coords.capacity() % 3, 0);
    const {
        assert!(size_of::<Vector3<f32>>() == 3 * size_of::<f32>());
        assert!(align_of::<Vector3<f32>>() == align_of::<f32>());
    }
    let mut coords = std::mem::ManuallyDrop::new(coords);
    let (ptr, len, cap) = (coords.as_mut_ptr(), coords.len(), coords.capacity());
    // SAFETY: `Vector3<f32>` is a `repr(C)` array of three `f32` values with the same alignment as `f32`, so the
    // allocation has the same size and alignment for both element types and all values are initialized
    unsafe { Vec::from_raw_parts(ptr.cast::<Vector3<f32>>(), len / 3, cap / 3) }
}

/// Fills the buffer with the beginning of the file, reading chunks of it in parallel where supported
fn read_exact_at_parallel(file: &File, buffer: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        const CHUNK_BYTES: usize = 1 << 22;
        buffer
            .par_chunks_mut(CHUNK_BYTES)
            .enumerate()
            .try_for_each(|(i, chunk)| file.read_exact_at(chunk, (i * CHUNK_BYTES) as u64))
    }
    #[cfg(not(unix))]
    {
        use std::io::Read;
        let mut file = file;
        file.read_exact(buffer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_temp_file(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "splashsurf_test_{}_{}.xyz",
            name,
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn test_particles_from_xyz() {
        // More than one read chunk, plus incomplete trailing data that has to be ignored
        let n = (1 << 22) / PARTICLE_BYTES + 1000;
        let expected = (0..n)
            .map(|i| Vector3::new(i as f32, -(i as f32) * 0.5, (i as f32).sqrt()))
            .collect::<Vec<_>>();
        let mut bytes = expected
            .iter()
            .flat_map(|p| p.iter().flat_map(|c| c.to_ne_bytes()))
            .collect::<Vec<u8>>();
        bytes.extend_from_slice(&[1, 2, 3, 4, 5]);
        let path = write_temp_file("chunks", &bytes);

        let particles_f32 = particles_from_xyz::<f32, _>(&path).unwrap();
        let particles_f64 = particles_from_xyz::<f64, _>(&path).unwrap();
        std::fs::remove_file(&path).unwrap();

        assert_eq!(particles_f32, expected);
        assert_eq!(particles_f64.len(), n);
        for (p64, p32) in particles_f64.iter().zip(expected.iter()) {
            assert_eq!(*p64, p32.map(|c| c as f64));
        }
    }

    #[test]
    fn test_particles_from_empty_xyz() {
        let path = write_temp_file("empty", &[0, 0, 0]);
        let particles = particles_from_xyz::<f32, _>(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert!(particles.is_empty());
    }
}
