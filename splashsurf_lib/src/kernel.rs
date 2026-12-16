//! SPH kernel function implementations
//!
//! Currently, the following SIMD implementations are provided:
//!  - `CubicSplineKernelAvxF32`: Only available on `x86` and `x86_64` targets, requires AVX2 and FMA support
//!  - `CubicSplineKernelNeonF32`: Only available on `aarch64` targets, requires NEON support
//!
//! Note that documentation of the SIMD kernels is only available on the respective target architectures.

use crate::{Real, RealConvert};
use nalgebra::Vector3;
use numeric_literals::replace_float_literals;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::float32x4_t;

#[cfg(target_arch = "x86")]
use core::arch::x86::__m256;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::__m256;

// TODO: Add reference for the kernel function, document formula

/// Utility functions for computing the volume of fluid particles
pub struct Volume;

impl Volume {
    /// Returns the volume of a particle representing a cube of fluid
    pub fn cube_particle<R: Real>(particle_radius: R) -> R {
        (particle_radius + particle_radius).powi(3)
    }

    /// Returns the volume of a particle representing a sphere of fluid
    pub fn sphere_particle<R: Real>(particle_radius: R) -> R {
        R::from_float(4.0) * R::frac_pi_3() * particle_radius.powi(3)
    }
}

/// Trait for symmetric kernel functions in three dimensions
pub trait SymmetricKernel3d<R: Real> {
    /// Returns the compact support radius of the kernel
    fn compact_support_radius(&self) -> R;
    /// Evaluates the kernel at the radial distance `r` relative to the origin
    fn evaluate(&self, r: R) -> R;
    /// Evaluates the kernel gradient at the position `x` relative to the origin
    fn evaluate_gradient(&self, x: Vector3<R>) -> Vector3<R>;
    /// Evaluates the norm of the kernel gradient at the radial distance `r` relative to the origin, this may be faster than computing the full gradient
    fn evaluate_gradient_norm(&self, r: R) -> R;
}

/// The commonly used cubic spline kernel
pub struct CubicSplineKernel<R: Real> {
    /// Compact support radius of the kernel
    compact_support_radius: R,
    /// Kernel normalization factor (sigma)
    normalization: R,
}

impl<R: Real> CubicSplineKernel<R> {
    /// Initializes a cubic spline kernel with the given compact support radius
    #[replace_float_literals(R::from_float(literal))]
    pub fn new(compact_support_radius: R) -> Self {
        let h = compact_support_radius;
        let sigma = 8.0 / (h * h * h);

        Self {
            compact_support_radius,
            normalization: sigma,
        }
    }

    /// The cubic spline function used by the cubic spline kernel
    ///
    /// Both pieces of the spline are evaluated and the result is selected afterwards, which avoids
    /// unpredictable branches when evaluating the kernel for many neighbors at random distances.
    #[inline(always)]
    #[replace_float_literals(R::from_float(literal))]
    fn cubic_function(q: R) -> R {
        let inner = (3.0 / (2.0 * R::pi())) * ((2.0 / 3.0) - q * q + 0.5 * q * q * q);
        let x = 2.0 - q;
        let outer = (R::one() / (4.0 * R::pi())) * x * x * x;
        let outer = if q < 2.0 { outer } else { 0.0 };
        if q < R::one() { inner } else { outer }
    }

    /// The derivative of the cubic spline function used by the cubic spline kernel w.r.t to the parameter `q`
    ///
    /// Branch-free evaluation, see [`Self::cubic_function`].
    #[inline(always)]
    #[replace_float_literals(R::from_float(literal))]
    fn cubic_function_dq(q: R) -> R {
        let inner = (3.0 / (4.0 * R::pi())) * (-4.0 * q + 3.0 * q * q);
        let x = 2.0 - q;
        let outer = -(3.0 / (4.0 * R::pi())) * x * x;
        let outer = if q < 2.0 { outer } else { 0.0 };
        if q < 1.0 { inner } else { outer }
    }
}

impl<R: Real> SymmetricKernel3d<R> for CubicSplineKernel<R> {
    fn compact_support_radius(&self) -> R {
        self.compact_support_radius
    }

    /// Evaluates the cubic spline kernel at the radial distance `r`
    #[inline(always)]
    fn evaluate(&self, r: R) -> R {
        let q = (r + r) / self.compact_support_radius;
        self.normalization * Self::cubic_function(q)
    }

    /// Evaluates the gradient of the cubic spline kernel at the position `x`
    #[inline(always)]
    fn evaluate_gradient(&self, x: Vector3<R>) -> Vector3<R> {
        // Kernel gradient is given by
        //   df/dq * dq/dr * dr/dx
        // where:
        //   f is the cubic spline
        //   q is the spline parameter
        //   r is the radial distance
        //   x is the position where the kernel gradient is evaluated

        // Radial distance is norm of position
        let r = x.norm();
        // Normalize the position vector: points into direction of gradient due to symmetry
        let drdx = x.unscale(r);

        let q = (r + r) / self.compact_support_radius;

        let dfdq = Self::cubic_function_dq(q);
        let dqdr = (R::one() + R::one()) / self.compact_support_radius;

        drdx.scale(self.normalization * dfdq * dqdr)
    }

    /// Evaluates the norm of the gradient of the cubic spline kernel at the radial distance `r`
    #[inline(always)]
    fn evaluate_gradient_norm(&self, r: R) -> R {
        let q = (r + r) / self.compact_support_radius;

        let dfdq = Self::cubic_function_dq(q);
        let dqdr = (R::one() + R::one()) / self.compact_support_radius;

        self.normalization * dfdq * dqdr
    }
}

#[test]
fn test_cubic_kernel_r_compact_support() {
    let hs = [0.025, 0.1, 2.0];
    for &h in hs.iter() {
        let kernel = CubicSplineKernel::new(h);
        assert_eq!(kernel.evaluate(h), 0.0);
        assert_eq!(kernel.evaluate(2.0 * h), 0.0);
        assert_eq!(kernel.evaluate(10.0 * h), 0.0);
    }
}

#[test]
fn test_cubic_kernel_r_integral() {
    let hs = [0.025, 0.1, 2.0];
    let n = 10;

    for &h in hs.iter() {
        let kernel = CubicSplineKernel::new(h);

        let dr = h / (n as f64);
        let dvol = dr * dr * dr;

        let mut integral = 0.0;
        for i in -n..n {
            for j in -n..n {
                for k in -n..n {
                    let r_in = Vector3::new(i as f64, j as f64, k as f64) * dr;
                    let r_out = Vector3::new((i + 1) as f64, (j + 1) as f64, (k + 1) as f64) * dr;
                    let r = ((r_in + r_out) * 0.5).norm();

                    integral += dvol * kernel.evaluate(r);
                }
            }
        }

        assert!((integral - 1.0).abs() <= 1e-5);
    }
}

/// Constants of the SIMD cubic spline kernels for `f32` and checks of their exactness properties
///
/// Both [`CubicSplineKernelNeonF32`] and [`CubicSplineKernelAvxF32`] compute `q = r * (1 / h)` and
/// `v = max(1 - q, 0)` and select the inner polynomial for `q <= 1/2`, otherwise the outer polynomial.
/// The checks use the same rounded operations, so they hold exactly for the values computed by the kernels.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CubicSplineKernelSimdParams {
    /// Inverse of the compact support radius `h`
    compact_support_inv: f32,
    /// Normalization factor of the kernel
    sigma: f32,
    /// See [`Self::outer_branch_min_squared_distance`]
    outer_branch_min_squared_distance: f32,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
impl CubicSplineKernelSimdParams {
    /// Computes the constants of the kernel with the given compact support radius
    pub(crate) fn new(compact_support_radius: f32) -> Self {
        let r = compact_support_radius;
        let compact_support_inv = 1.0 / r;
        let rrr = r * r * r;
        let sigma = 8.0 / (std::f32::consts::PI * rrr);
        let mut params = Self {
            compact_support_inv,
            sigma,
            outer_branch_min_squared_distance: f32::NAN,
        };
        params.outer_branch_min_squared_distance = params.find_outer_branch_min_squared_distance();
        params
    }

    /// Returns whether the radial distance `r_min` and all larger distances are in the outer branch of the kernel (`q > 1/2`)
    ///
    /// Then evaluating only the outer polynomial (`evaluate_outer_generic` of the kernels) returns exactly the
    /// same values as the full kernel for all distances `r >= r_min`, e.g. for the correctly rounded square
    /// roots of all squared distances that are at least as large as the one `r_min` was computed from. This
    /// holds because the rounded multiplication for `q` is monotonic.
    pub(crate) fn is_outer_branch(&self, r_min: f32) -> bool {
        r_min * self.compact_support_inv > 0.5
    }

    /// Returns the smallest squared distance `d` with `is_outer_branch(d.sqrt())`
    ///
    /// For non-negative squared distances `d`, `d >= outer_branch_min_squared_distance()` is equivalent to
    /// `is_outer_branch(d.sqrt())`, without a square root per check.
    // Only used by the AVX level-set loop (and the tests)
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    pub(crate) fn outer_branch_min_squared_distance(&self) -> f32 {
        self.outer_branch_min_squared_distance
    }

    /// Finds the threshold of [`Self::outer_branch_min_squared_distance`]
    ///
    /// The correctly rounded square root and the check are monotonic, so the threshold is found by a binary
    /// search over the bits of the non-negative floats (which are ordered like the integers).
    fn find_outer_branch_min_squared_distance(&self) -> f32 {
        let is_outer = |d: u32| self.is_outer_branch(f32::from_bits(d).sqrt());
        // Invariant: the check is false for `lo` and true for `hi`
        let (mut lo, mut hi) = (0.0_f32.to_bits(), f32::INFINITY.to_bits());
        assert!(!is_outer(lo));
        assert!(is_outer(hi));
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if is_outer(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        f32::from_bits(hi)
    }

    /// Returns whether clamping `v = 1 - q` to zero has no effect for all radial distances `r = d.sqrt()` of squared distances `0 <= d < squared_distance_bound`
    ///
    /// Then `evaluate_generic` and `evaluate_outer_generic` of the kernels return exactly the same values
    /// without the clamp for these distances (with one instruction less per vector). The correctly rounded
    /// square root and multiplication are monotonic, so it is enough to check the largest squared distance
    /// below the bound.
    // Only used by the AVX level-set loop (and the tests)
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    pub(crate) fn is_clamp_redundant_below(&self, squared_distance_bound: f32) -> bool {
        if !(squared_distance_bound > 0.0 && squared_distance_bound.is_finite()) {
            return false;
        }
        let d_max = f32::from_bits(squared_distance_bound.to_bits() - 1);
        d_max.sqrt() * self.compact_support_inv <= 1.0
    }
}

/// Compact support radii for the tests of the SIMD kernels
#[cfg(test)]
const SIMD_KERNEL_TEST_SUPPORT_RADII: [f32; 5] = [0.025, 0.044, 0.1, 1.0, 3.7];

/// Branch-free form of the cubic spline kernel for `f32` with fused multiply-adds, used by the NEON level-set evaluation
///
/// The kernel is written as `W(r) = 2 sigma max(1 - q, 0)^3 - 8 sigma max(1/2 - q, 0)^3` with `q = r / h`,
/// which is the cubic spline kernel of [`CubicSplineKernel`] (up to rounding). Its contribution to a sum
/// `value` with the weight `V` (the volume of a particle) is computed as
/// ```text
/// v = max(fms(1, r, inv_h), 0),  u = max(v - 1/2, 0)
/// value = fms(fma(value, v^3, 2 sigma V), u^3, 8 sigma V)
/// ```
/// without any mask or branch. The constants are chosen such that the results are exact in two cases:
///  - For all squared distances `d >= h^2`, `v` and `u` are exactly zero, so the contribution leaves `value`
///    unchanged (see [`Self::new`]). Grid points outside the support (including padding with infinite
///    distances) can be visited without masking them.
///  - For all squared distances `d >= outer_min_squared_distance()`, `u` is exactly zero, so the inner term can
///    be omitted for rows of grid points that are at least this far from a particle.
///
/// [`Self::accumulate`] is the scalar version with exactly the same operations and rounding as the vectorized
/// evaluation, so that sparse and dense subdomains compute bit-identical level-set values on their common
/// boundary.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CubicSplineKernelFusedF32 {
    /// Inverse of the compact support radius `h`, rounded up such that `v` is zero beyond the support
    inv_h: f32,
    /// Normalization factor of the kernel
    sigma: f32,
    /// See [`Self::outer_min_squared_distance`]
    outer_min_squared_distance: f32,
}

#[cfg(target_arch = "aarch64")]
impl CubicSplineKernelFusedF32 {
    /// Computes the constants of the kernel with the given compact support radius
    ///
    /// `inv_h` is the smallest float not below `1 / h` such that `sqrt(h^2) * inv_h >= 1` holds exactly
    /// (the product of two `f32` is exact in `f64`). For squared distances `d >= h^2` (with `h^2` rounded as
    /// computed here), the correctly rounded square root is at least `sqrt(h^2)`, so the fused
    /// `1 - r * inv_h` is not positive and `v` is clamped to zero.
    pub(crate) fn new(compact_support_radius: f32) -> Self {
        let h = compact_support_radius;
        let r_support = (h * h).sqrt();
        let mut inv_h = 1.0 / h;
        while (r_support as f64) * (inv_h as f64) < 1.0 {
            inv_h = f32::from_bits(inv_h.to_bits() + 1);
        }
        let sigma = 8.0 / (std::f32::consts::PI * h * h * h);
        let mut kernel = Self {
            inv_h,
            sigma,
            outer_min_squared_distance: f32::NAN,
        };
        kernel.outer_min_squared_distance = kernel.find_outer_min_squared_distance();
        kernel
    }

    /// Returns the (rounded up) inverse of the compact support radius
    #[inline(always)]
    pub(crate) fn inv_h(&self) -> f32 {
        self.inv_h
    }

    /// Returns the factors of the outer and inner term of a particle with the given volume
    #[inline(always)]
    pub(crate) fn coefficients(&self, volume: f32) -> (f32, f32) {
        (2.0 * self.sigma * volume, 8.0 * self.sigma * volume)
    }

    /// Returns the smallest squared distance from which on the inner term `u` is exactly zero
    ///
    /// For non-negative squared distances `d >= outer_min_squared_distance()`, the correctly rounded square
    /// root, the fused `1 - r * inv_h` and the clamps are monotonic, so `u` is zero for `d` and all larger
    /// squared distances.
    #[inline(always)]
    pub(crate) fn outer_min_squared_distance(&self) -> f32 {
        self.outer_min_squared_distance
    }

    /// Returns `v = max(1 - r * inv_h, 0)` (with a fused multiply-add)
    #[inline(always)]
    fn v(&self, r: f32) -> f32 {
        (-r).mul_add(self.inv_h, 1.0).max(0.0)
    }

    /// Finds the threshold of [`Self::outer_min_squared_distance`] by a binary search over the bits of the non-negative floats
    fn find_outer_min_squared_distance(&self) -> f32 {
        let is_outer = |d: u32| (self.v(f32::from_bits(d).sqrt()) - 0.5).max(0.0) == 0.0;
        // Invariant: the check is false for `lo` and true for `hi`
        let (mut lo, mut hi) = (0.0_f32.to_bits(), f32::INFINITY.to_bits());
        assert!(!is_outer(lo));
        assert!(is_outer(hi));
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if is_outer(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        f32::from_bits(hi)
    }

    /// Adds the contribution of a particle with the given term factors (see [`Self::coefficients`]) at the squared distance `d` to `value`
    ///
    /// Same operations and rounding as the vectorized evaluation of the NEON level-set loop.
    #[inline(always)]
    pub(crate) fn accumulate(&self, value: f32, d: f32, c_outer: f32, c_inner: f32) -> f32 {
        let v = self.v(d.sqrt());
        let v3 = v * v * v;
        let u = (v - 0.5).max(0.0);
        let u3 = u * u * u;
        (-u3).mul_add(c_inner, v3.mul_add(c_outer, value))
    }
}

/// Tests the exactness properties of the fused kernel and compares it to the scalar kernel
#[test]
#[cfg(target_arch = "aarch64")]
fn test_cubic_spline_kernel_fused() {
    for h in SIMD_KERNEL_TEST_SUPPORT_RADII {
        let fused = CubicSplineKernelFusedF32::new(h);
        let reference = CubicSplineKernel::new(h as f64);
        let volume = 0.37 * h * h * h;
        let (c_outer, c_inner) = fused.coefficients(volume);

        // Zero contribution at and beyond the squared support radius (adjacent floats, larger distances and infinity)
        let support_sq = h * h;
        let ds = (0..64)
            .map(|i| f32::from_bits(support_sq.to_bits() + i))
            .chain((0..=100).map(|i| support_sq * (1.0 + i as f32 / 10.0)))
            .chain([f32::MAX, f32::INFINITY]);
        for d in ds {
            for value in [0.0, 0.3, 17.0] {
                assert_eq!(
                    fused.accumulate(value, d, c_outer, c_inner).to_bits(),
                    (value as f32).to_bits(),
                    "non-zero contribution at d={d} (h={h})"
                );
            }
        }

        // Only the outer term contributes from the threshold on (equivalent to `u == 0`)
        let d_min = fused.outer_min_squared_distance();
        for d in (0..64)
            .map(|i| f32::from_bits(d_min.to_bits() - 32 + i))
            .chain((0..=1000).map(|i| 1.2 * h * h * i as f32 / 1000.0))
        {
            let u = (fused.v(d.sqrt()) - 0.5).max(0.0);
            assert_eq!(d >= d_min, u == 0.0, "threshold differs at d={d} (h={h})");
        }

        // Close to the reference kernel inside the support
        for i in 0..=1000 {
            let r = h * i as f32 / 1000.0;
            let d = r * r;
            let w = fused.accumulate(0.0, d, c_outer, c_inner) / volume;
            let w_ref = reference.evaluate((d as f64).sqrt()) as f32;
            let w_max = reference.evaluate(0.0) as f32;
            assert!(
                (w - w_ref).abs() <= 1e-5 * w_max,
                "fused kernel differs at r={r} (h={h}): {w} vs. {w_ref}"
            );
        }
    }
}

/// Tests the threshold of the outer branch and the clamp check of the SIMD kernels
#[test]
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
fn test_cubic_spline_kernel_simd_params() {
    for h in SIMD_KERNEL_TEST_SUPPORT_RADII {
        let params = CubicSplineKernelSimdParams::new(h);

        // The threshold for squared distances is equivalent to the check of their square root
        let d_min = params.outer_branch_min_squared_distance();
        for d in (0..64)
            .map(|i| f32::from_bits(d_min.to_bits() - 32 + i))
            .chain((0..=1000).map(|i| 1.2 * h * h * i as f32 / 1000.0))
        {
            assert_eq!(
                d >= d_min,
                params.is_outer_branch(d.sqrt()),
                "threshold differs at d={d} (h={h})"
            );
        }

        // The clamp has no effect inside the support
        assert!(
            params.is_clamp_redundant_below(h * h),
            "clamp is not redundant inside the support (h={h})"
        );
    }

    // Beyond the support radius, the clamp is required
    assert!(!CubicSplineKernelSimdParams::new(1.0).is_clamp_redundant_below(1.1));
}

/// Checks that the variants of a SIMD kernel return bit-identical values where they are documented to be exact
///
/// `evaluate(h, r, outer, clamp)` evaluates the kernel with the compact support radius `h` at the radial
/// distance `r` (in all lanes) with `evaluate_generic::<clamp>` or `evaluate_outer_generic::<clamp>` (if
/// `outer`) and returns the first lane.
#[cfg(all(test, any(target_arch = "x86_64", target_arch = "x86")))]
fn check_simd_kernel_variants(evaluate: impl Fn(f32, f32, bool, bool) -> f32) {
    for h in SIMD_KERNEL_TEST_SUPPORT_RADII {
        let params = CubicSplineKernelSimdParams::new(h);

        // The outer branch is identical to the full kernel from the smallest radial distance in the outer branch on,
        // also beyond the support radius: adjacent floats above it and an even sampling up to 1.1 h
        let mut r_min = params.outer_branch_min_squared_distance().sqrt();
        assert!(params.is_outer_branch(r_min));
        while params.is_outer_branch(f32::from_bits(r_min.to_bits() - 1)) {
            r_min = f32::from_bits(r_min.to_bits() - 1);
        }
        let rs = (0..64)
            .map(|i| f32::from_bits(r_min.to_bits() + i))
            .chain((0..=1100).map(|i| r_min + (1.1 * h - r_min) * i as f32 / 1100.0));
        for r in rs {
            let (full, outer) = (evaluate(h, r, false, true), evaluate(h, r, true, true));
            assert_eq!(
                full.to_bits(),
                outer.to_bits(),
                "outer branch differs at r={r} (h={h}): full {full}, outer {outer}"
            );
        }

        // Without the clamp, both variants are identical inside the support: adjacent floats below the
        // squared support radius and an even sampling of the support
        let support_sq = h * h;
        let ds = (1..=64)
            .map(|i| f32::from_bits(support_sq.to_bits() - i))
            .chain((0..1000).map(|i| support_sq * i as f32 / 1000.0));
        for d in ds {
            let r = d.sqrt();
            for outer in [false, true] {
                let (clamped, unclamped) =
                    (evaluate(h, r, outer, true), evaluate(h, r, outer, false));
                assert_eq!(
                    clamped.to_bits(),
                    unclamped.to_bits(),
                    "kernel without clamp differs at r={r} (h={h}, outer branch: {outer})"
                );
            }
        }
    }
}

/// Vectorized implementation of the cubic spline kernel using NEON instructions. Only available on `aarch64` targets.
#[cfg(target_arch = "aarch64")]
pub struct CubicSplineKernelNeonF32 {
    params: CubicSplineKernelSimdParams,
}

#[cfg(target_arch = "aarch64")]
impl CubicSplineKernelNeonF32 {
    /// Initializes a cubic spline kernel with the given compact support radius
    pub fn new(compact_support_radius: f32) -> Self {
        Self {
            params: CubicSplineKernelSimdParams::new(compact_support_radius),
        }
    }

    /// Returns `q = r / h` and the powers `v`, `v^2` and `v^3` of `v = max(1 - q, 0)` used by both branches of the kernel
    ///
    /// Without `CLAMP`, `v = 1 - q` is not clamped to zero (see [`CubicSplineKernelSimdParams::is_clamp_redundant_below`]).
    #[target_feature(enable = "neon")]
    fn normalized_distance_powers<const CLAMP: bool>(
        &self,
        r: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t, float32x4_t) {
        use core::arch::aarch64::*;

        // q = r / h, v = 1 - q
        let q = vmulq_n_f32(r, self.params.compact_support_inv);
        let v = vsubq_f32(vdupq_n_f32(1.0), q);
        // Clamp v to [0, 1] to implicitly zero-out contributions with q > 1
        let v = if CLAMP {
            vmaxq_f32(v, vdupq_n_f32(0.0))
        } else {
            v
        };

        // Reuse v^2 and v^3 for both branches
        let v2 = vmulq_f32(v, v);
        let v3 = vmulq_f32(v2, v);
        (q, v, v2, v3)
    }

    /// Outer polynomial of the kernel (`0.5 < q <= 1`): `2*sigma*(1 - q)^3 = 2*sigma*v^3`
    #[target_feature(enable = "neon")]
    fn outer_polynomial(&self, v3: float32x4_t) -> float32x4_t {
        use core::arch::aarch64::*;
        vmulq_n_f32(v3, 2.0 * self.params.sigma)
    }

    /// Evaluates the cubic spline kernel at the specified radial distances
    ///
    /// # Safety
    /// The CPU has to support NEON (calling this function from code without these target features is `unsafe`).
    #[target_feature(enable = "neon")]
    pub fn evaluate(&self, r: float32x4_t) -> float32x4_t {
        self.evaluate_generic::<true>(r)
    }

    /// Evaluates the cubic spline kernel at the specified radial distances, without `CLAMP` only exact where the clamp has no effect
    ///
    /// With `CLAMP`, this is [`Self::evaluate`]. Without it, the results are exactly the same for distances
    /// where the clamp has no effect (see [`CubicSplineKernelSimdParams::is_clamp_redundant_below`]).
    #[target_feature(enable = "neon")]
    pub(crate) fn evaluate_generic<const CLAMP: bool>(&self, r: float32x4_t) -> float32x4_t {
        use core::arch::aarch64::*;

        let half = vdupq_n_f32(0.5);
        let (q, v, v2, v3) = self.normalized_distance_powers::<CLAMP>(r);
        let sigma = self.params.sigma;

        let res_outer = self.outer_polynomial(v3);

        // Inner branch (q <= 0.5) rewritten in terms of v to avoid computing q^2:
        // sigma * (1 - 6q^2 + 6q^3) == sigma * (1 - 6v + 12v^2 - 6v^3)
        let mut res_inner = vdupq_n_f32(sigma);
        res_inner = vmlsq_n_f32(res_inner, v, 6.0 * sigma); // -6*sigma*v
        res_inner = vmlaq_n_f32(res_inner, v2, 12.0 * sigma); // +12*sigma*v^2
        res_inner = vmlsq_n_f32(res_inner, v3, 6.0 * sigma); // -6*sigma*v^3

        // Select inner for q <= 0.5, else outer; with the clamp, q > 1 yields 0 automatically
        let leq_than_half = vcleq_f32(q, half);
        vbslq_f32(leq_than_half, res_inner, res_outer)
    }
}

#[test]
#[cfg_attr(
    not(all(target_arch = "aarch64", target_feature = "neon")),
    ignore = "Skipped on non-aarch64 targets"
)]
fn test_cubic_spline_kernel_neon() {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;

        // Test a few representative compact support radii
        let hs: [f32; 3] = [0.025, 0.1, 2.0];
        for &h in hs.iter() {
            let scalar = CubicSplineKernel::new(h);
            let neon = CubicSplineKernelNeonF32::new(h);

            // Sample radii from 0 to 2h (beyond support should be 0)
            let n: usize = 1024;
            let mut r0: f32 = 0.0;
            let dr: f32 = (2.0 * h) / (n as f32);

            for _chunk in 0..(n / 4) {
                // Prepare 4 lanes of radii
                let rs = [r0, r0 + dr, r0 + 2.0 * dr, r0 + 3.0 * dr];
                let r_vec = unsafe { vld1q_f32(rs.as_ptr()) };

                // Evaluate NEON and store back to array
                let w_vec = unsafe { neon.evaluate(r_vec) };
                let mut w_neon = [0.0f32; 4];
                unsafe { vst1q_f32(w_neon.as_mut_ptr(), w_vec) };

                // Compare against scalar lane-wise
                for lane in 0..4 {
                    let r_lane = rs[lane];
                    let w_scalar = scalar.evaluate(r_lane);
                    let diff = (w_neon[lane] - w_scalar).abs();

                    // Absolute tolerance with mild relative component to be robust across scales
                    let tol = 5e-6_f32.max(2e-5_f32 * w_scalar.abs());
                    assert!(
                        diff <= tol,
                        "NEON kernel mismatch (h={}, r={}, lane={}): neon={}, scalar={}, diff={}, tol={}",
                        h,
                        r_lane,
                        lane,
                        w_neon[lane],
                        w_scalar,
                        diff,
                        tol
                    );
                }

                r0 += 4.0 * dr;
            }

            // Also check a couple of out-of-support points explicitly
            for &r in &[h * 1.01, h * 1.5, h * 2.0, h * 2.5] {
                let w_scalar = scalar.evaluate(r);
                let w_neon = {
                    let v = unsafe { vld1q_f32([r, r, r, r].as_ptr()) };
                    let w = unsafe { neon.evaluate(v) };
                    let mut tmp = [0.0f32; 4];
                    unsafe { vst1q_f32(tmp.as_mut_ptr(), w) };
                    tmp[0]
                };
                let diff = (w_neon - w_scalar).abs();
                let tol = 5e-6_f32.max(1e-5_f32 * w_scalar.abs());
                assert!(
                    diff <= tol,
                    "NEON kernel mismatch outside support (h={}, r={}): neon={}, scalar={}, diff={}, tol={}",
                    h,
                    r,
                    w_neon,
                    w_scalar,
                    diff,
                    tol
                );
            }
        }
    }
}

/// Vectorized implementation of the cubic spline kernel using AVX2 and FMA instructions. Only available on `x86` and `x86_64` targets.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
pub struct CubicSplineKernelAvxF32 {
    params: CubicSplineKernelSimdParams,
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
impl CubicSplineKernelAvxF32 {
    /// Initializes a cubic spline kernel with the given compact support radius
    pub fn new(compact_support_radius: f32) -> Self {
        Self {
            params: CubicSplineKernelSimdParams::new(compact_support_radius),
        }
    }

    /// Returns the constants of the kernel and the checks of its exactness properties
    pub(crate) fn params(&self) -> &CubicSplineKernelSimdParams {
        &self.params
    }

    /// Evaluates the cubic spline kernel at a single radial distance with exactly the same operations (and rounding) as [`Self::evaluate`]
    ///
    /// # Safety
    /// The CPU has to support AVX2 and FMA (calling this function from code without these target features is `unsafe`).
    #[target_feature(enable = "avx2,fma")]
    pub(crate) fn evaluate_single(&self, r: f32) -> f32 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        _mm256_cvtss_f32(self.evaluate(_mm256_set1_ps(r)))
    }

    /// Returns `q = r / h` and the powers `v`, `v^2` and `v^3` of `v = max(1 - q, 0)` used by both branches of the kernel
    ///
    /// Without `CLAMP`, `v = 1 - q` is not clamped to zero (see [`CubicSplineKernelSimdParams::is_clamp_redundant_below`]).
    #[target_feature(enable = "avx2,fma")]
    fn normalized_distance_powers<const CLAMP: bool>(
        &self,
        r: __m256,
    ) -> (__m256, __m256, __m256, __m256) {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;

        // q = r / h, v = 1 - q
        let q = _mm256_mul_ps(r, _mm256_set1_ps(self.params.compact_support_inv));
        let v = _mm256_sub_ps(_mm256_set1_ps(1.0), q);
        // Clamp v to [0, 1] to implicitly zero-out contributions with q > 1
        let v = if CLAMP {
            _mm256_max_ps(v, _mm256_set1_ps(0.0))
        } else {
            v
        };

        // Reuse v^2 and v^3 for both branches
        let v2 = _mm256_mul_ps(v, v);
        let v3 = _mm256_mul_ps(v2, v);
        (q, v, v2, v3)
    }

    /// Outer polynomial of the kernel (`0.5 < q <= 1`): `2*sigma*(1 - q)^3 = 2*sigma*v^3`
    #[target_feature(enable = "avx2,fma")]
    fn outer_polynomial(&self, v3: __m256) -> __m256 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;
        _mm256_mul_ps(v3, _mm256_set1_ps(2.0 * self.params.sigma))
    }

    /// Evaluates the cubic spline kernel at the specified radial distances
    ///
    /// # Safety
    /// The CPU has to support AVX2 and FMA (calling this function from code without these target features is `unsafe`).
    #[target_feature(enable = "avx2,fma")]
    pub fn evaluate(&self, r: __m256) -> __m256 {
        self.evaluate_generic::<true>(r)
    }

    /// Evaluates the cubic spline kernel at the specified radial distances, without `CLAMP` only exact where the clamp has no effect
    ///
    /// With `CLAMP`, this is [`Self::evaluate`]. Without it, the results are exactly the same for distances
    /// where the clamp has no effect (see [`CubicSplineKernelSimdParams::is_clamp_redundant_below`]).
    #[target_feature(enable = "avx2,fma")]
    pub(crate) fn evaluate_generic<const CLAMP: bool>(&self, r: __m256) -> __m256 {
        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;

        let half = _mm256_set1_ps(0.5);
        let (q, v, v2, v3) = self.normalized_distance_powers::<CLAMP>(r);
        let sigma = self.params.sigma;

        let res_outer = self.outer_polynomial(v3);

        // Inner: sigma * (1 - 6v + 12v^2 - 6v^3)
        let mut res_inner = _mm256_set1_ps(sigma);
        // res_inner = res_inner - 6*sigma*v
        res_inner = _mm256_fnmadd_ps(v, _mm256_set1_ps(6.0 * sigma), res_inner);
        // res_inner = res_inner + 12*sigma*v^2
        res_inner = _mm256_fmadd_ps(v2, _mm256_set1_ps(12.0 * sigma), res_inner);
        // res_inner = res_inner - 6*sigma*v^3
        res_inner = _mm256_fnmadd_ps(v3, _mm256_set1_ps(6.0 * sigma), res_inner);

        // Select inner for q <= 0.5, else outer
        let leq_than_half = _mm256_cmp_ps::<_CMP_LE_OQ>(q, half);
        _mm256_blendv_ps(res_outer, res_inner, leq_than_half)
    }

    /// Evaluates only the outer branch of the cubic spline kernel (`q > 1/2`) at the specified radial distances
    ///
    /// Returns exactly the same values as [`Self::evaluate_generic`] if all distances are in the outer branch
    /// (see [`CubicSplineKernelSimdParams::is_outer_branch`]), but with fewer instructions.
    #[target_feature(enable = "avx2,fma")]
    pub(crate) fn evaluate_outer_generic<const CLAMP: bool>(&self, r: __m256) -> __m256 {
        let (_, _, _, v3) = self.normalized_distance_powers::<CLAMP>(r);
        self.outer_polynomial(v3)
    }
}

#[test]
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "x86")),
    ignore = "Skipped on non-x86 targets"
)]
fn test_cubic_spline_kernel_avx() {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        // Detect at runtime so that the test also runs for builds without `-C target-cpu=native`
        if crate::utils::simd_support_for_tests("test_cubic_spline_kernel_avx")
            != Some(crate::utils::SimdFeatures::Avx2Fma)
        {
            return;
        }

        #[cfg(target_arch = "x86")]
        use core::arch::x86::*;
        #[cfg(target_arch = "x86_64")]
        use core::arch::x86_64::*;

        // Test a few representative compact support radii
        let hs: [f32; 3] = [0.025, 0.1, 2.0];
        for &h in hs.iter() {
            let scalar = CubicSplineKernel::new(h);
            let avx = CubicSplineKernelAvxF32::new(h);

            // Sample radii from 0 to 2h (beyond support should be 0)
            let n: usize = 1024;
            let mut r0: f32 = 0.0;
            let dr: f32 = (2.0 * h) / (n as f32);

            for _chunk in 0..(n / 8) {
                // Prepare 8 lanes of radii
                let rs = [
                    r0,
                    r0 + dr,
                    r0 + 2.0 * dr,
                    r0 + 3.0 * dr,
                    r0 + 4.0 * dr,
                    r0 + 5.0 * dr,
                    r0 + 6.0 * dr,
                    r0 + 7.0 * dr,
                ];

                // Evaluate AVX and store back to array
                let r_vec = unsafe { _mm256_loadu_ps(rs.as_ptr()) };
                let w_vec = unsafe { avx.evaluate(r_vec) };
                let mut w_avx = [0.0f32; 8];
                unsafe { _mm256_storeu_ps(w_avx.as_mut_ptr(), w_vec) };

                // Compare against scalar lane-wise
                for lane in 0..8 {
                    let r_lane = rs[lane];
                    let w_scalar = scalar.evaluate(r_lane);
                    let diff = (w_avx[lane] - w_scalar).abs();

                    // Absolute tolerance with mild relative component to be robust across scales
                    let tol = 1e-6_f32.max(1e-5_f32 * w_scalar.abs());
                    assert!(
                        diff <= tol,
                        "AVX kernel mismatch (h={}, r={}, lane={}): avx={}, scalar={}, diff={}, tol={}",
                        h,
                        r_lane,
                        lane,
                        w_avx[lane],
                        w_scalar,
                        diff,
                        tol
                    );
                }

                r0 += 8.0 * dr;
            }

            // Also check a couple of out-of-support points explicitly
            for &r in &[h * 1.01, h * 1.5, h * 2.0, h * 2.5] {
                let w_scalar = scalar.evaluate(r);
                let w_avx = {
                    let v = unsafe { _mm256_set1_ps(r) };
                    let w = unsafe { avx.evaluate(v) };
                    let mut tmp = [0.0f32; 8];
                    unsafe { _mm256_storeu_ps(tmp.as_mut_ptr(), w) };
                    tmp[0]
                };
                let diff = (w_avx - w_scalar).abs();
                let tol = 1e-6_f32.max(1e-5_f32 * w_scalar.abs());
                assert!(
                    diff <= tol,
                    "AVX kernel mismatch outside support (h={}, r={}): avx={}, scalar={}, diff={}, tol={}",
                    h,
                    r,
                    w_avx,
                    w_scalar,
                    diff,
                    tol
                );
            }
        }
    }
}

/// Tests that the variants of the AVX kernel are bit-identical where they are documented to be exact
#[test]
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
fn test_cubic_spline_kernel_avx_variants() {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    // Detect at runtime so that the test also runs for builds without `-C target-cpu=native`
    if crate::utils::simd_support_for_tests("test_cubic_spline_kernel_avx_variants")
        != Some(crate::utils::SimdFeatures::Avx2Fma)
    {
        return;
    }

    check_simd_kernel_variants(|h, r, outer, clamp| {
        let avx = CubicSplineKernelAvxF32::new(h);
        // SAFETY: AVX2 and FMA support was checked above
        unsafe {
            let v = _mm256_set1_ps(r);
            let w = match (outer, clamp) {
                (false, true) => avx.evaluate_generic::<true>(v),
                (false, false) => avx.evaluate_generic::<false>(v),
                (true, true) => avx.evaluate_outer_generic::<true>(v),
                (true, false) => avx.evaluate_outer_generic::<false>(v),
            };
            _mm256_cvtss_f32(w)
        }
    });
}

/// Accelerator for efficient evaluation of a precomputed cubic kernel
///
/// This structure is used to pre-compute a discrete representation of the cubic kernel function.
/// In some computations that require many evaluations of the kernel, it is more efficient to evaluate
/// the kernel using a squared distance to avoid taking the square root.
/// To produce an appropriate quantization of the kernel for this use case, the compact support
/// radius of the kernel is divided into `n` segments with quadratically increasing width.
/// To be more precise, on a quadratic scale, the compact support `[0, h*h]` is divided into `n` equally sized
/// segments of width `dr`. For the actual pre-computation, the exact kernel `k(r)` is evaluated at the
/// midpoint `m_i` of every segment given by `m_i = sqrt(i * dr)` for `i ∈ [0, n]`.
/// This results in an array of kernel values `K` that can be evaluated at runtime using a squared radius
/// `s` by just mapping this radius back to the corresponding segment index `i` followed by a lookup
/// in the value array, i.e. `k(sqrt(s)) ≈ K[s/dr]` (while taking care of rounding and clamping to the
/// allowed index range).
pub struct DiscreteSquaredDistanceCubicKernel<R: Real> {
    /// Precomputed values of the kernel function
    values: Vec<R>,
    /// The radial resolution of the discretization on a quadratic scale
    dr: R,
}

impl<R: Real> DiscreteSquaredDistanceCubicKernel<R> {
    /// Precomputes the discrete cubic kernel with compact support radius `h`, the squared radius `h * h` is divided into `n` segments for the quantization
    pub fn new<PR: Real>(n: usize, h: R) -> Self {
        let mut values = Vec::with_capacity(n);

        let compact_support: PR = h
            .try_convert()
            .expect("Compact support radius `h` has to fit into kernel pre-computation type `PR`");
        let compact_support_squared = compact_support * compact_support;

        let kernel = CubicSplineKernel::new(compact_support);

        // Radial width of one discrete kernel value
        let dr = compact_support_squared
            / PR::from_usize(n)
                .expect("Number of discrete kernel steps `n` has to fit into kernel pre-computation type `PR`");
        // Evaluate the kernel per discrete segment
        for i in 0..n {
            let i_and_half = PR::from_usize(i).unwrap() + PR::from_float(0.5);
            let r_squared = dr * i_and_half;
            let r = r_squared.sqrt();

            let kernel_value = kernel.evaluate(r);
            values.push(
                kernel_value
                    .try_convert()
                    .expect("Kernel value has to fit into target type `R`"),
            );
        }

        let dr = dr.try_convert().unwrap();
        Self { values, dr }
    }

    /// Evaluates the precomputed kernel function at the specified squared radius, i.e. returns an approximate cubic kernel value at the radius `sqrt(r_squared)`
    #[inline(always)]
    pub fn evaluate(&self, r_squared: R) -> R {
        let normalized = (r_squared / self.dr).round();
        let bin = normalized.to_usize().unwrap().min(self.values.len() - 1);
        self.values[bin]
    }
}

#[test]
fn test_discrete_kernel() {
    let n = 10000;
    let h = 0.025;

    let discrete_kernel = DiscreteSquaredDistanceCubicKernel::new::<f64>(n, h);
    let kernel = CubicSplineKernel::new(h);

    // Test the pre-computed values using a linear stepping
    let dr = h / (n as f64);
    for i in 0..n {
        let r = (i as f64) * dr;
        let rr = r * r;

        let discrete = discrete_kernel.evaluate(rr);
        let continuous = kernel.evaluate(r);

        let diff = (discrete - continuous).abs();
        let rel_diff = diff / continuous;
        if rel_diff > 5e-2 && diff > 1e-1 {
            panic!(
                "at r={}, r/h={}, discrete: {}, continuous: {}, diff: {}, rel_diff: {}",
                r,
                r / h,
                discrete,
                continuous,
                diff,
                rel_diff
            );
        }
    }
}
