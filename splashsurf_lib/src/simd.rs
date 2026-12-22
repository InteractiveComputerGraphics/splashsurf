//! Vector types for computations with SIMD instructions (`f32` with NEON or AVX2)
//!
//! Algorithms are written once for the vector types [`SimdF32`] (any number of lanes) or [`SimdF32x8`] (eight lanes) and
//! wrapped in a [`SimdOperation`], which [`run_simd`] executes with the instruction set extensions detected at
//! runtime. All implementations of a function perform the same operations with the same rounding. Results that
//! do not depend on the number of lanes are therefore bit-identical on all architectures.

// There is no implementation of the vector type for other architectures
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86")),
    allow(dead_code)
)]

use crate::utils::detect_simd_support;
use nalgebra::Vector3;

/// Number of lanes of [`SimdF32x8`]
pub(crate) const LANES: usize = 8;

/// A vector of `f32` lanes
///
/// The functions are always inlined, so that they are compiled with the target features of the calling function,
/// which should be a [`SimdOperation`] (closures should not be used for vector operations, because they do not
/// inherit the target features and might not be inlined).
///
/// # Safety
/// The functions that create a vector require that the CPU supports the instruction set extensions of the
/// implementation. The functions with pointers additionally require that the pointer is valid for reads or writes
/// of the documented number of values (without alignment requirements).
///
/// Implementations have to ensure that vectors can only be created by these unsafe functions. The existence of a
/// vector is therefore a proof that the CPU supports the extensions, and all other functions are safe. In addition, they
/// have to access exactly the documented number of values, because the callers rely on it for their bounds checks.
pub(crate) unsafe trait SimdF32: Copy {
    /// Number of lanes
    const LANES: usize;
    /// Sets all lanes to the given value
    unsafe fn splat(value: f32) -> Self;
    /// Loads one value per lane
    unsafe fn load(ptr: *const f32) -> Self;
    /// Stores one value per lane
    unsafe fn store(self, ptr: *mut f32);
    /// `self + other`
    fn add(self, other: Self) -> Self;
    /// `self - other`
    fn sub(self, other: Self) -> Self;
    /// `self * other`
    fn mul(self, other: Self) -> Self;
    /// `self * a + b` with a single rounding
    fn mul_add(self, a: Self, b: Self) -> Self;
    /// `b - self * a` with a single rounding
    fn neg_mul_add(self, a: Self, b: Self) -> Self;
    /// Maximum of the value and zero, NaN gives zero
    fn max_zero(self) -> Self;
    /// Correctly rounded square root
    fn sqrt(self) -> Self;
}

/// A vector of eight `f32` lanes
///
/// # Safety
/// See [`SimdF32`], implementations additionally need to have exactly [`LANES`] lanes.
pub(crate) unsafe trait SimdF32x8: SimdF32 {
    /// The vector type with the native width of the registers
    type Native: SimdF32;

    /// Loads 8 pairs of values (16 values), returns the first and the second values of the pairs
    unsafe fn load_pairs(ptr: *const [f32; 2]) -> [Self; 2];
    /// Loads 8 vectors (24 values, `Vector3<f32>` consists of three contiguous values), returns their x, y and z coordinates
    unsafe fn load_vectors(ptr: *const Vector3<f32>) -> [Self; 3];
    /// Maximum of both values (unspecified if one of them is NaN)
    fn max(self, other: Self) -> Self;
    /// Bit mask of the lanes with `self < other`
    fn less_than(self, other: Self) -> u8;
    /// Stores the lanes selected by the bit mask consecutively, writes up to 8 values (unspecified after the selected ones)
    unsafe fn store_selected(self, mask: u8, ptr: *mut f32);
    /// Sum of all lanes `l`, computed as `((l0 + l4) + (l1 + l5)) + ((l2 + l6) + (l3 + l7))`
    fn sum(self) -> f32;
}

/// A computation that can be executed with any implementation of [`SimdF32x8`]
pub(crate) trait SimdOperation {
    /// Performs the computation, implementations have to be `#[inline(always)]` (see [`SimdF32x8`])
    ///
    /// # Safety
    /// The CPU has to support the instruction set extensions of the vector type.
    unsafe fn run<V: SimdF32x8>(self);
}

/// Runs the operation with the SIMD instructions supported by the CPU, returns `false` without running it if there are none
pub(crate) fn run_simd(operation: impl SimdOperation) -> bool {
    match detect_simd_support() {
        #[cfg(target_arch = "aarch64")]
        Some(crate::utils::SimdFeatures::Neon) => {
            // SAFETY: NEON is supported
            unsafe { neon::run(operation) };
            true
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        Some(crate::utils::SimdFeatures::Avx2Fma) => {
            // SAFETY: AVX2, FMA and POPCNT are supported
            unsafe { avx2::run(operation) };
            true
        }
        _ => {
            let _ = operation;
            false
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{LANES, SimdF32, SimdF32x8, SimdOperation};
    use core::arch::aarch64::*;
    use nalgebra::Vector3;

    /// Runs the operation with NEON instructions
    ///
    /// # Safety
    /// The CPU has to support NEON.
    #[target_feature(enable = "neon")]
    pub(super) fn run(operation: impl SimdOperation) {
        // SAFETY: NEON is supported in this function
        unsafe { operation.run::<F32x8>() }
    }

    /// Vector of four lanes
    #[derive(Copy, Clone)]
    pub(super) struct F32x4(float32x4_t);

    /// Lanes 0 to 3 and 4 to 7
    #[derive(Copy, Clone)]
    pub(super) struct F32x8(F32x4, F32x4);

    /// For every 4 bit lane mask: byte shuffle that moves the selected `f32` lanes to the front (in ascending order)
    static SELECT_LANES: [[u8; 16]; 16] = {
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

    // SAFETY: The functions access exactly the documented number of values. All unsafe blocks: NEON is supported
    // (guaranteed by the callers or by the existence of `self`) and the pointers are valid (guaranteed by the callers).
    unsafe impl SimdF32 for F32x4 {
        const LANES: usize = 4;

        #[inline(always)]
        unsafe fn splat(value: f32) -> Self {
            unsafe { Self(vdupq_n_f32(value)) }
        }

        #[inline(always)]
        unsafe fn load(ptr: *const f32) -> Self {
            unsafe { Self(vld1q_f32(ptr)) }
        }

        #[inline(always)]
        unsafe fn store(self, ptr: *mut f32) {
            unsafe { vst1q_f32(ptr, self.0) }
        }

        #[inline(always)]
        fn add(self, other: Self) -> Self {
            unsafe { Self(vaddq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        fn sub(self, other: Self) -> Self {
            unsafe { Self(vsubq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            unsafe { Self(vmulq_f32(self.0, other.0)) }
        }

        #[inline(always)]
        fn mul_add(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmaq_f32(b.0, self.0, a.0)) }
        }

        #[inline(always)]
        fn neg_mul_add(self, a: Self, b: Self) -> Self {
            unsafe { Self(vfmsq_f32(b.0, self.0, a.0)) }
        }

        #[inline(always)]
        fn max_zero(self) -> Self {
            unsafe {
                // This variant of the maximum returns the other value for NaN
                Self(vmaxnmq_f32(self.0, vdupq_n_f32(0.0)))
            }
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            unsafe { Self(vsqrtq_f32(self.0)) }
        }
    }

    impl F32x8 {
        #[inline(always)]
        fn new(lo: float32x4_t, hi: float32x4_t) -> Self {
            Self(F32x4(lo), F32x4(hi))
        }
    }

    // SAFETY: The functions access exactly the documented number of values. All unsafe blocks: NEON is supported
    // (guaranteed by the callers or by the existence of `self`) and the pointers are valid (guaranteed by the callers).
    unsafe impl SimdF32 for F32x8 {
        const LANES: usize = LANES;

        #[inline(always)]
        unsafe fn splat(value: f32) -> Self {
            unsafe { Self(F32x4::splat(value), F32x4::splat(value)) }
        }

        #[inline(always)]
        unsafe fn load(ptr: *const f32) -> Self {
            unsafe { Self(F32x4::load(ptr), F32x4::load(ptr.add(4))) }
        }

        #[inline(always)]
        unsafe fn store(self, ptr: *mut f32) {
            unsafe {
                self.0.store(ptr);
                self.1.store(ptr.add(4));
            }
        }

        #[inline(always)]
        fn add(self, other: Self) -> Self {
            Self(self.0.add(other.0), self.1.add(other.1))
        }

        #[inline(always)]
        fn sub(self, other: Self) -> Self {
            Self(self.0.sub(other.0), self.1.sub(other.1))
        }

        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            Self(self.0.mul(other.0), self.1.mul(other.1))
        }

        #[inline(always)]
        fn mul_add(self, a: Self, b: Self) -> Self {
            Self(self.0.mul_add(a.0, b.0), self.1.mul_add(a.1, b.1))
        }

        #[inline(always)]
        fn neg_mul_add(self, a: Self, b: Self) -> Self {
            Self(self.0.neg_mul_add(a.0, b.0), self.1.neg_mul_add(a.1, b.1))
        }

        #[inline(always)]
        fn max_zero(self) -> Self {
            Self(self.0.max_zero(), self.1.max_zero())
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            Self(self.0.sqrt(), self.1.sqrt())
        }
    }

    // SAFETY: The functions access exactly the documented number of values. All unsafe blocks: NEON is supported
    // (guaranteed by the callers or by the existence of `self`) and the pointers are valid (guaranteed by the callers).
    unsafe impl SimdF32x8 for F32x8 {
        type Native = F32x4;

        #[inline(always)]
        unsafe fn load_pairs(ptr: *const [f32; 2]) -> [Self; 2] {
            unsafe {
                let lo = vld2q_f32(ptr.cast());
                let hi = vld2q_f32(ptr.add(4).cast());
                [Self::new(lo.0, hi.0), Self::new(lo.1, hi.1)]
            }
        }

        #[inline(always)]
        unsafe fn load_vectors(ptr: *const Vector3<f32>) -> [Self; 3] {
            unsafe {
                let lo = vld3q_f32(ptr.cast());
                let hi = vld3q_f32(ptr.add(4).cast());
                [
                    Self::new(lo.0, hi.0),
                    Self::new(lo.1, hi.1),
                    Self::new(lo.2, hi.2),
                ]
            }
        }

        #[inline(always)]
        fn max(self, other: Self) -> Self {
            unsafe {
                Self::new(
                    vmaxq_f32(self.0.0, other.0.0),
                    vmaxq_f32(self.1.0, other.1.0),
                )
            }
        }

        #[inline(always)]
        fn less_than(self, other: Self) -> u8 {
            unsafe {
                // Narrow the lane masks to 16 bits and select a different bit per lane
                let mask = vcombine_u16(
                    vmovn_u32(vcltq_f32(self.0.0, other.0.0)),
                    vmovn_u32(vcltq_f32(self.1.0, other.1.0)),
                );
                let bits = vld1q_u16([1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
                vaddvq_u16(vandq_u16(mask, bits)) as u8
            }
        }

        #[inline(always)]
        unsafe fn store_selected(self, mask: u8, ptr: *mut f32) {
            unsafe {
                let (lo, hi) = ((mask & 15) as usize, (mask >> 4) as usize);
                let shuffle_lo = vld1q_u8(SELECT_LANES[lo].as_ptr());
                let shuffle_hi = vld1q_u8(SELECT_LANES[hi].as_ptr());
                let selected_lo = vqtbl1q_u8(vreinterpretq_u8_f32(self.0.0), shuffle_lo);
                let selected_hi = vqtbl1q_u8(vreinterpretq_u8_f32(self.1.0), shuffle_hi);
                vst1q_f32(ptr, vreinterpretq_f32_u8(selected_lo));
                vst1q_f32(
                    ptr.add(lo.count_ones() as usize),
                    vreinterpretq_f32_u8(selected_hi),
                );
            }
        }

        #[inline(always)]
        fn sum(self) -> f32 {
            // Adds adjacent lanes twice
            unsafe { vaddvq_f32(vaddq_f32(self.0.0, self.1.0)) }
        }
    }
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
mod avx2 {
    use super::{LANES, SimdF32, SimdF32x8, SimdOperation};
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    use nalgebra::Vector3;

    /// Runs the operation with AVX2 and FMA instructions
    ///
    /// # Safety
    /// The CPU has to support AVX2, FMA and POPCNT.
    #[target_feature(enable = "avx2,fma,popcnt")]
    pub(super) fn run(operation: impl SimdOperation) {
        // SAFETY: The instruction set extensions are supported in this function
        unsafe { operation.run::<F32x8>() }
    }

    #[derive(Copy, Clone)]
    pub(super) struct F32x8(__m256);

    /// For every 8 bit lane mask: lane indices that move the selected `f32` lanes to the front (in ascending order)
    static SELECT_LANES: [[u8; 8]; 256] = {
        let mut lut = [[0u8; 8]; 256];
        let mut mask = 0;
        while mask < 256 {
            let mut out = 0;
            let mut lane = 0;
            while lane < 8 {
                if mask & (1 << lane) != 0 {
                    lut[mask][out] = lane as u8;
                    out += 1;
                }
                lane += 1;
            }
            mask += 1;
        }
        lut
    };

    // SAFETY: The functions access exactly the documented number of values. All unsafe blocks: AVX2 and FMA are supported
    // (guaranteed by the callers or by the existence of `self`) and the pointers are valid (guaranteed by the callers).
    unsafe impl SimdF32 for F32x8 {
        const LANES: usize = LANES;

        #[inline(always)]
        unsafe fn splat(value: f32) -> Self {
            unsafe { Self(_mm256_set1_ps(value)) }
        }

        #[inline(always)]
        unsafe fn load(ptr: *const f32) -> Self {
            unsafe { Self(_mm256_loadu_ps(ptr)) }
        }

        #[inline(always)]
        unsafe fn store(self, ptr: *mut f32) {
            unsafe { _mm256_storeu_ps(ptr, self.0) }
        }

        #[inline(always)]
        fn add(self, other: Self) -> Self {
            unsafe { Self(_mm256_add_ps(self.0, other.0)) }
        }

        #[inline(always)]
        fn sub(self, other: Self) -> Self {
            unsafe { Self(_mm256_sub_ps(self.0, other.0)) }
        }

        #[inline(always)]
        fn mul(self, other: Self) -> Self {
            unsafe { Self(_mm256_mul_ps(self.0, other.0)) }
        }

        #[inline(always)]
        fn mul_add(self, a: Self, b: Self) -> Self {
            unsafe { Self(_mm256_fmadd_ps(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn neg_mul_add(self, a: Self, b: Self) -> Self {
            unsafe { Self(_mm256_fnmadd_ps(self.0, a.0, b.0)) }
        }

        #[inline(always)]
        fn max_zero(self) -> Self {
            // Returns the second operand (zero) if the first one is NaN
            unsafe { Self(_mm256_max_ps(self.0, _mm256_setzero_ps())) }
        }

        #[inline(always)]
        fn sqrt(self) -> Self {
            unsafe { Self(_mm256_sqrt_ps(self.0)) }
        }
    }

    // SAFETY: The functions access exactly the documented number of values. All unsafe blocks: AVX2 and FMA are supported
    // (guaranteed by the callers or by the existence of `self`) and the pointers are valid (guaranteed by the callers).
    unsafe impl SimdF32x8 for F32x8 {
        type Native = Self;

        #[inline(always)]
        unsafe fn load_pairs(ptr: *const [f32; 2]) -> [Self; 2] {
            unsafe {
                let lo = _mm256_loadu_ps(ptr.cast()); // [a0 b0 a1 b1 | a2 b2 a3 b3]
                let hi = _mm256_loadu_ps(ptr.add(4).cast()); // [a4 b4 a5 b5 | a6 b6 a7 b7]
                let a = _mm256_shuffle_ps::<0b10_00_10_00>(lo, hi); // [a0 a1 a4 a5 | a2 a3 a6 a7]
                let b = _mm256_shuffle_ps::<0b11_01_11_01>(lo, hi);
                // Swap the pairs in the middle
                let a = _mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(a));
                let b = _mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(b));
                [Self(_mm256_castpd_ps(a)), Self(_mm256_castpd_ps(b))]
            }
        }

        #[inline(always)]
        unsafe fn load_vectors(ptr: *const Vector3<f32>) -> [Self; 3] {
            unsafe {
                let ptr = ptr.cast::<f32>();
                // Vectors 0-3 in the lower and 4-7 in the upper 128 bit lane:
                // m03 = [x0 y0 z0 x1], m14 = [y1 z1 x2 y2], m25 = [z2 x3 y3 z3] (per lane)
                let m03 = _mm256_loadu2_m128(ptr.add(12), ptr);
                let m14 = _mm256_loadu2_m128(ptr.add(16), ptr.add(4));
                let m25 = _mm256_loadu2_m128(ptr.add(20), ptr.add(8));
                let xy = _mm256_shuffle_ps::<0b10_01_11_10>(m14, m25); // [x2 y2 x3 y3]
                let yz = _mm256_shuffle_ps::<0b01_00_10_01>(m03, m14); // [y0 z0 y1 z1]
                let x = _mm256_shuffle_ps::<0b10_00_11_00>(m03, xy); // [x0 x1 x2 x3]
                let y = _mm256_shuffle_ps::<0b11_01_10_00>(yz, xy); // [y0 y1 y2 y3]
                let z = _mm256_shuffle_ps::<0b11_00_11_01>(yz, m25); // [z0 z1 z2 z3]
                [Self(x), Self(y), Self(z)]
            }
        }

        #[inline(always)]
        fn max(self, other: Self) -> Self {
            unsafe { Self(_mm256_max_ps(self.0, other.0)) }
        }

        #[inline(always)]
        fn less_than(self, other: Self) -> u8 {
            unsafe { _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(self.0, other.0)) as u8 }
        }

        #[inline(always)]
        unsafe fn store_selected(self, mask: u8, ptr: *mut f32) {
            unsafe {
                let lanes = _mm_loadl_epi64(SELECT_LANES[mask as usize].as_ptr().cast());
                let selected = _mm256_permutevar8x32_ps(self.0, _mm256_cvtepu8_epi32(lanes));
                _mm256_storeu_ps(ptr, selected);
            }
        }

        #[inline(always)]
        fn sum(self) -> f32 {
            unsafe {
                let sum = _mm_add_ps(
                    _mm256_castps256_ps128(self.0),
                    _mm256_extractf128_ps::<1>(self.0),
                );
                // Adds adjacent lanes twice
                let sum = _mm_hadd_ps(sum, sum);
                _mm_cvtss_f32(_mm_hadd_ps(sum, sum))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compares all functions of the vector type with scalar evaluations
    struct CheckVectorType;

    impl SimdOperation for CheckVectorType {
        #[inline(always)]
        unsafe fn run<V: SimdF32x8>(self) {
            // SAFETY: The instruction set extensions are supported (guaranteed by the caller), all pointers
            // refer to arrays with the documented number of values
            unsafe {
                let a: [f32; LANES] = [0.1, 7.3, -2.5, 1.0 / 3.0, 1e-3, 123.4, 0.0, 5.5];
                let b: [f32; LANES] = [0.3, -1.1, 2.5, 9.7, 1e3, 0.7, -0.0, 5.5];
                let c: [f32; LANES] = [-0.03, 8.0, 6.2, -3.2, -1.0, 1e-2, 1.0, 2.0];
                let (va, vb, vc) = (
                    V::load(a.as_ptr()),
                    V::load(b.as_ptr()),
                    V::load(c.as_ptr()),
                );
                assert_eq!(to_array(va), a);
                assert_eq!(to_array(V::splat(2.5)), [2.5; LANES]);
                let mut stored = [0.0; LANES];
                va.store(stored.as_mut_ptr());
                assert_eq!(stored, a);

                let expect = |f: fn(f32, f32, f32) -> f32| -> [f32; LANES] {
                    std::array::from_fn(|l| f(a[l], b[l], c[l]))
                };
                assert_eq!(to_array(va.add(vb)), expect(|a, b, _| a + b));
                assert_eq!(to_array(va.sub(vb)), expect(|a, b, _| a - b));
                assert_eq!(to_array(va.mul(vb)), expect(|a, b, _| a * b));
                assert_eq!(
                    to_array(va.mul_add(vb, vc)),
                    expect(|a, b, c| a.mul_add(b, c))
                );
                assert_eq!(
                    to_array(va.neg_mul_add(vb, vc)),
                    expect(|a, b, c| (-a).mul_add(b, c))
                );
                assert_eq!(to_array(va.max(vb)), expect(|a, b, _| a.max(b)));
                assert_eq!(to_array(vb.max_zero()), expect(|_, b, _| b.max(0.0)));
                assert_eq!(
                    to_array(V::splat(f32::NAN).max_zero()).map(f32::to_bits),
                    [0; LANES]
                );
                assert_eq!(
                    to_array(vb.max_zero().sqrt()),
                    expect(|_, b, _| b.max(0.0).sqrt())
                );
                let less = (0..LANES).fold(0, |m, l| m | ((a[l] < b[l]) as u8) << l);
                assert_eq!(va.less_than(vb), less);
                assert_eq!(V::splat(f32::NAN).less_than(vb), 0);
                assert_eq!(
                    va.sum(),
                    ((a[0] + a[4]) + (a[1] + a[5])) + ((a[2] + a[6]) + (a[3] + a[7]))
                );

                let pairs: [[f32; 2]; LANES] =
                    std::array::from_fn(|i| [i as f32, 100.0 + i as f32]);
                let loaded = V::load_pairs(pairs.as_ptr());
                for d in 0..2 {
                    assert_eq!(to_array(loaded[d]), pairs.map(|p| p[d]));
                }
                let vectors: [Vector3<f32>; LANES] = std::array::from_fn(|i| {
                    Vector3::new(i as f32, 100.0 + i as f32, 200.0 + i as f32)
                });
                let loaded = V::load_vectors(vectors.as_ptr());
                for d in 0..3 {
                    assert_eq!(to_array(loaded[d]), vectors.map(|p| p[d]));
                }

                for mask in 0..=255_u8 {
                    // The value after the vector must not be overwritten
                    let mut out = [f32::NAN; LANES + 1];
                    out[LANES] = 42.0;
                    va.store_selected(mask, out.as_mut_ptr());
                    let expected: Vec<f32> = (0..LANES)
                        .filter(|l| mask & (1 << l) != 0)
                        .map(|l| a[l])
                        .collect();
                    assert_eq!(out[..expected.len()], expected);
                    assert_eq!(out[LANES], 42.0);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn to_array<V: SimdF32x8>(v: V) -> [f32; LANES] {
        let mut out = [0.0; LANES];
        // SAFETY: Guaranteed by the caller, the array has space for one vector
        unsafe { v.store_selected(255, out.as_mut_ptr()) };
        out
    }

    #[test]
    fn test_simd_vector_type() {
        let simd = crate::utils::simd_support_for_tests("test_simd_vector_type");
        assert_eq!(run_simd(CheckVectorType), simd.is_some());
    }
}
