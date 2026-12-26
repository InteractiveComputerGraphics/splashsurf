//! Runs computations with the SIMD instructions supported by the CPU (`f32` with NEON or AVX2)
//!
//! Algorithms are written once for the vector types of the [`fearless_simd`] crate and wrapped in a
//! [`SimdOperation`], which [`run_simd`] executes with the best instruction set in [`SimdFeatures`]. The operation gets
//! a token of a type that implements [`SimdLevel`], which proves that the CPU supports the instructions and is
//! required to create vectors. No `unsafe` code is therefore needed to use them.
//!
//! To support another instruction set, add it to [`SimdFeatures`] and [`run_simd`] and implement [`SimdLevel`] for its
//! token. The default implementations of its functions only have to be replaced where this is measurably faster.
//!
//! The results of the vector operations have to be bit-identical on all architectures. The operations should
//! therefore use the functions with the suffix `_precise` (e.g. `mul_add_precise`, which always rounds once) unless
//! the difference does not matter. Results may only depend on the number of lanes of the native vector type
//! [`Simd::f32s`] if the algorithm accounts for that, [`f32x8`] has the same number of lanes everywhere.

// There are no SIMD implementations for other architectures
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86")),
    allow(dead_code, unused_imports, unused_variables)
)]

#[cfg(target_arch = "aarch64")]
use fearless_simd::aarch64::Neon;
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
use fearless_simd::x86::Avx2;
use fearless_simd::{Level, f32x4, f32x8, prelude::*};
use nalgebra::Vector3;

/// Number of lanes of [`f32x8`]
pub(crate) const LANES: usize = 8;

/// A computation that can be executed with any [`SimdLevel`]
pub(crate) trait SimdOperation {
    /// Performs the computation
    ///
    /// Implementations and all functions with vectors that they call have to be `#[inline(always)]`, so that they are
    /// compiled for the instruction set. This also applies to closures, vector operations should therefore not
    /// be used in closures that are passed to other functions (e.g. `map`).
    fn run<S: SimdLevel>(self, simd: S);
}

/// Runs the operation with the SIMD instructions supported by the CPU
///
/// Returns `false` without running the operation if there are none.
pub(crate) fn run_simd(operation: impl SimdOperation) -> bool {
    match SimdFeatures::detect() {
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        Some(SimdFeatures::Avx2(simd)) => {
            simd.vectorize(
                #[inline(always)]
                || operation.run(simd),
            );
            true
        }
        #[cfg(target_arch = "aarch64")]
        Some(SimdFeatures::Neon(simd)) => {
            simd.vectorize(
                #[inline(always)]
                || operation.run(simd),
            );
            true
        }
        None => false,
    }
}

/// The SIMD instruction sets used by this crate, with the token that proves that the CPU supports them
#[derive(Copy, Clone, Debug)]
pub(crate) enum SimdFeatures {
    /// All extensions of the x86-64-v3 level, including AVX2 and FMA
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    Avx2(Avx2),
    #[cfg(target_arch = "aarch64")]
    Neon(Neon),
}

impl SimdFeatures {
    /// Returns the instruction set to use on this CPU, if it supports any of them
    pub(crate) fn detect() -> Option<Self> {
        // Also returns the token for CPUs with AVX-512
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        let features = Level::new().as_avx2().map(Self::Avx2);
        #[cfg(target_arch = "aarch64")]
        let features = Level::new().as_neon().map(Self::Neon);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "x86", target_arch = "aarch64")))]
        let features = None;
        features
    }

    /// Returns the name of the instruction set for log messages
    pub(crate) fn name(self) -> &'static str {
        match self {
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            Self::Avx2(_) => "AVX2 and FMA",
            #[cfg(target_arch = "aarch64")]
            Self::Neon(_) => "NEON",
        }
    }
}

/// Operations that are missing in [`fearless_simd`] or slower there
///
/// The default implementations work with all instruction sets. They are only replaced where specific instructions
/// reduce the total time of the sums noticeably.
pub(crate) trait SimdLevel: Simd {
    /// Returns the maximum of the values and zero, NaN gives zero
    #[inline(always)]
    fn max_zero<V: SimdFloat<Self, Element = f32>>(self, values: V) -> V {
        values.max_precise(0.0)
    }

    /// Returns the x, y and z coordinates of the vector, each broadcast to all lanes
    ///
    /// Not written with `array::map`, which copies the coordinates to the stack first.
    #[inline(always)]
    fn splat_vector(self, vector: &Vector3<f32>) -> [f32x8<Self>; 3] {
        [
            f32x8::splat(self, vector.x),
            f32x8::splat(self, vector.y),
            f32x8::splat(self, vector.z),
        ]
    }

    /// Loads 8 vectors, returns their x, y and z coordinates
    #[inline(always)]
    fn load_vectors(self, vectors: &[Vector3<f32>; LANES]) -> [f32x8<Self>; 3] {
        let [lo, hi]: &[[[f32; 4]; 3]; 2] = bytemuck::cast_ref(vectors);
        let [x0, y0, z0] = self.load_4_vectors(lo);
        let [x1, y1, z1] = self.load_4_vectors(hi);
        [x0.combine(x1), y0.combine(y1), z0.combine(z1)]
    }

    /// Loads 4 vectors, returns their x, y and z coordinates
    #[inline(always)]
    fn load_4_vectors(self, vectors: &[[f32; 4]; 3]) -> [f32x4<Self>; 3] {
        // [x0 y0 z0 x1], [y1 z1 x2 y2], [z2 x3 y3 z3]
        let a = f32x4::load_array_ref(self, &vectors[0]);
        let b = f32x4::load_array_ref(self, &vectors[1]);
        let c = f32x4::load_array_ref(self, &vectors[2]);
        // One vector per register (the last lane is unused)
        let v0 = a;
        let v1 = a.slide::<3>(b);
        let v2 = b.slide::<2>(c);
        let v3 = c.slide::<1>(c);
        // Transpose
        let (xy02, xy13) = (v0.zip_low(v2), v1.zip_low(v3)); // [x0 x2 y0 y2], [x1 x3 y1 y3]
        let (z02, z13) = (v0.zip_high(v2), v1.zip_high(v3)); // [z0 z2 _ _], [z1 z3 _ _]
        [xy02.zip_low(xy13), xy02.zip_high(xy13), z02.zip_low(z13)]
    }

    /// Stores the lanes selected by the bit mask consecutively (the values after the selected ones are unspecified)
    ///
    /// The `compress` functions of the crate also set the other lanes to zero and are slow for [`f32x8`] with NEON.
    #[inline(always)]
    fn store_selected(self, values: f32x8<Self>, mask: u8, out: &mut [f32; LANES]) {
        let (lo, hi) = values.split();
        let (mask_lo, mask_hi) = ((mask & 15) as usize, (mask >> 4) as usize);
        let num_lo = mask_lo.count_ones() as usize;
        lo.swizzle_dyn_within_blocks(SELECT_4_LANES[mask_lo])
            .store_slice(&mut out[..4]);
        hi.swizzle_dyn_within_blocks(SELECT_4_LANES[mask_hi])
            .store_slice(&mut out[num_lo..][..4]);
    }
}

/// For every 4 bit lane mask: byte indices that move the selected `f32` lanes to the front (in ascending order)
static SELECT_4_LANES: [[u8; 16]; 16] = {
    let mut lut = [[0u8; 16]; 16];
    let mut mask = 0;
    while mask < 16 {
        let mut out = 0;
        let mut lane = 0;
        while lane < 4 {
            if mask & (1 << lane) != 0 {
                let mut b = 0;
                while b < 4 {
                    lut[mask][4 * out + b] = (4 * lane + b) as u8;
                    b += 1;
                }
                out += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    lut
};

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Neon, SimdLevel};
    use core::arch::aarch64::*;
    use fearless_simd::{f32x4, kernel, prelude::*};

    impl SimdLevel for Neon {
        // There is an instruction that separates the coordinates while loading
        #[inline(always)]
        fn load_4_vectors(self, vectors: &[[f32; 4]; 3]) -> [f32x4<Self>; 3] {
            kernel!(
                #[inline(always)]
                fn kernel(simd: Neon, vectors: &[[f32; 4]; 3]) -> [f32x4<Neon>; 3] {
                    // SAFETY: The array has the 12 values that are loaded
                    let float32x4x3_t(x, y, z) =
                        unsafe { vld3q_f32(vectors.as_flattened().as_ptr()) };
                    [x.simd_into(simd), y.simd_into(simd), z.simd_into(simd)]
                }
            );
            kernel(self, vectors)
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
mod avx2 {
    use super::{Avx2, LANES, SimdLevel};
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    use fearless_simd::{f32x8, kernel, prelude::*};

    /// For every 8 bit lane mask: lane indices (one per byte) that move the selected `f32` lanes to the front
    /// (in ascending order)
    static SELECT_8_LANES: [i64; 256] = {
        let mut lut = [0; 256];
        let mut mask = 0;
        while mask < 256 {
            let mut out = 0;
            let mut lane = 0;
            while lane < 8 {
                if mask & (1 << lane) != 0 {
                    lut[mask] |= lane << (8 * out);
                    out += 1;
                }
                lane += 1;
            }
            mask += 1;
        }
        lut
    };

    kernel!(
        #[inline(always)]
        fn select_8_lanes(simd: Avx2, values: f32x8<Avx2>, mask: u8) -> f32x8<Avx2> {
            let lanes = _mm256_cvtepu8_epi32(_mm_set_epi64x(0, SELECT_8_LANES[mask as usize]));
            _mm256_permutevar8x32_ps(values.into(), lanes).simd_into(simd)
        }
    );

    impl SimdLevel for Avx2 {
        // `max` is a single instruction, `max_precise` needs three. The instruction returns the second operand (zero)
        // for NaN. The documentation of `max` does not guarantee this, it is checked by `test_simd_operations`.
        #[inline(always)]
        fn max_zero<V: SimdFloat<Self, Element = f32>>(self, values: V) -> V {
            values.max(0.0)
        }

        // All 8 lanes can be selected at once
        #[inline(always)]
        fn store_selected(self, values: f32x8<Self>, mask: u8, out: &mut [f32; LANES]) {
            select_8_lanes(self, values, mask).store_array(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Checks the operations of [`SimdLevel`] and the properties of `fearless_simd` that the results rely on
    struct CheckOperations;

    impl SimdOperation for CheckOperations {
        #[inline(always)]
        fn run<S: SimdLevel>(self, simd: S) {
            let a: [f32; LANES] = [0.1, 7.3, -2.5, 1.0 / 3.0, 1e-3, 123.4, 0.0, 5.5];
            let b: [f32; LANES] = [0.3, -1.1, 2.5, 9.7, 1e3, 0.7, -0.0, 5.5];
            let c: [f32; LANES] = [-0.03, 8.0, 6.2, -3.2, -1.0, 1e-2, 1.0, 2.0];
            let [va, vb, vc]: [f32x8<S>; 3] = [a, b, c].map(|v| v.simd_into(simd));

            assert_eq!(
                va.mul_add_precise(vb, vc).to_array(),
                std::array::from_fn(|l| a[l].mul_add(b[l], c[l]))
            );
            assert_eq!(
                simd.max_zero(vb).to_array(),
                b.map(|b| if b > 0.0 { b } else { 0.0 })
            );
            let nan = S::f32s::splat(simd, f32::NAN);
            assert!(
                simd.max_zero(nan)
                    .as_slice()
                    .iter()
                    .all(|x| x.to_bits() == 0)
            );
            assert_eq!(
                va.reduce_sum(),
                ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
            );
            assert_eq!(
                f32x8::splat(simd, f32::NAN).simd_lt(vb).to_bitmask(),
                0,
                "NaN is not less than any value"
            );

            let vectors: [Vector3<f32>; LANES] =
                std::array::from_fn(|i| Vector3::new(i as f32, 100.0 + i as f32, 200.0 + i as f32));
            let broadcast = simd.splat_vector(&vectors[1]);
            for d in 0..3 {
                assert_eq!(broadcast[d].to_array(), [vectors[1][d]; LANES]);
            }
            let loaded = simd.load_vectors(&vectors);
            for d in 0..3 {
                assert_eq!(loaded[d].to_array(), vectors.map(|p| p[d]));
            }

            for mask in 0..=255_u8 {
                let mut out = [f32::NAN; LANES];
                simd.store_selected(va, mask, &mut out);
                let expected: Vec<f32> = (0..LANES)
                    .filter(|l| mask & (1 << l) != 0)
                    .map(|l| a[l])
                    .collect();
                assert_eq!(out[..expected.len()], expected);
            }
        }
    }

    #[test]
    fn test_simd_operations() {
        let simd = crate::utils::simd_support_for_tests("test_simd_operations");
        assert_eq!(run_simd(CheckOperations), simd.is_some());
    }

    /// Uses all default implementations, which are partly replaced for the other instruction sets
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    impl SimdLevel for fearless_simd::x86::Sse4_2 {}

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    #[test]
    fn test_default_simd_operations() {
        if let Some(simd) = Level::new().as_sse4_2() {
            simd.vectorize(
                #[inline(always)]
                || CheckOperations.run(simd),
            );
        }
    }
}
