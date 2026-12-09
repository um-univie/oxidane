//! Elementary functions that give the same bits on every machine.
//!
//! Rust's `f64::cos`, `exp`, `powf` and their kin call the platform's maths
//! library. glibc picks among several implementations of each at run time by
//! CPU feature, and its fused-multiply-add variants round differently in the
//! last place from the others: on the same binary, an embedding came out with
//! other coordinates on a Xeon without FMA than on one with it, and with
//! `GLIBC_TUNABLES=glibc.cpu.hwcaps=-FMA,-AVX2` the FMA machine reproduced the
//! other's result. macOS and Windows ship different libraries again. A
//! rounding difference early in an optimisation grows into a different
//! conformer.
//!
//! These methods route through the [`libm`] crate, a pure-Rust port of
//! musl's maths library, compiled into the binary and so the same everywhere
//! (`sqrt` is left alone: IEEE 754 rounds it exactly). `powi` is replaced too:
//! Rust documents its precision as varying by platform, and on Windows a
//! pinned conformer came out with other bits until it was. Use these in any
//! code whose numbers feed a result: geometry, force fields, embedding,
//! layout, densities.
//! Cost: within a few per cent of the platform functions.

/// Elementary functions through [`libm`]; see the module documentation.
pub trait PortableMath: Sized {
    fn cos_portable(self) -> Self;
    fn sin_portable(self) -> Self;
    fn tan_portable(self) -> Self;
    fn acos_portable(self) -> Self;
    fn asin_portable(self) -> Self;
    fn atan_portable(self) -> Self;
    fn atan2_portable(self, other: Self) -> Self;
    fn exp_portable(self) -> Self;
    fn exp_m1_portable(self) -> Self;
    fn ln_portable(self) -> Self;
    fn ln_1p_portable(self) -> Self;
    fn log10_portable(self) -> Self;
    fn log2_portable(self) -> Self;
    fn powf_portable(self, exponent: Self) -> Self;
    fn cbrt_portable(self) -> Self;
    fn hypot_portable(self, other: Self) -> Self;
    fn tanh_portable(self) -> Self;
    fn cosh_portable(self) -> Self;
    fn sinh_portable(self) -> Self;
    fn sin_cos_portable(self) -> (Self, Self);
    /// `self` to an integer power by repeated squaring, as a fixed sequence
    /// of IEEE multiplications (and one division for a negative exponent).
    fn powi_portable(self, exponent: i32) -> Self;
}

macro_rules! portable_impl {
    ($t:ty, $cos:ident, $sin:ident, $tan:ident, $acos:ident, $asin:ident, $atan:ident,
     $atan2:ident, $exp:ident, $expm1:ident, $log:ident, $log1p:ident, $log10:ident,
     $log2:ident, $pow:ident, $cbrt:ident, $hypot:ident, $tanh:ident, $cosh:ident,
     $sinh:ident, $sincos:ident) => {
        impl PortableMath for $t {
            #[inline]
            fn cos_portable(self) -> Self {
                libm::$cos(self)
            }
            #[inline]
            fn sin_portable(self) -> Self {
                libm::$sin(self)
            }
            #[inline]
            fn tan_portable(self) -> Self {
                libm::$tan(self)
            }
            #[inline]
            fn acos_portable(self) -> Self {
                libm::$acos(self)
            }
            #[inline]
            fn asin_portable(self) -> Self {
                libm::$asin(self)
            }
            #[inline]
            fn atan_portable(self) -> Self {
                libm::$atan(self)
            }
            #[inline]
            fn atan2_portable(self, other: Self) -> Self {
                libm::$atan2(self, other)
            }
            #[inline]
            fn exp_portable(self) -> Self {
                libm::$exp(self)
            }
            #[inline]
            fn exp_m1_portable(self) -> Self {
                libm::$expm1(self)
            }
            #[inline]
            fn ln_portable(self) -> Self {
                libm::$log(self)
            }
            #[inline]
            fn ln_1p_portable(self) -> Self {
                libm::$log1p(self)
            }
            #[inline]
            fn log10_portable(self) -> Self {
                libm::$log10(self)
            }
            #[inline]
            fn log2_portable(self) -> Self {
                libm::$log2(self)
            }
            #[inline]
            fn powf_portable(self, exponent: Self) -> Self {
                libm::$pow(self, exponent)
            }
            #[inline]
            fn cbrt_portable(self) -> Self {
                libm::$cbrt(self)
            }
            #[inline]
            fn hypot_portable(self, other: Self) -> Self {
                libm::$hypot(self, other)
            }
            #[inline]
            fn tanh_portable(self) -> Self {
                libm::$tanh(self)
            }
            #[inline]
            fn cosh_portable(self) -> Self {
                libm::$cosh(self)
            }
            #[inline]
            fn sinh_portable(self) -> Self {
                libm::$sinh(self)
            }
            #[inline]
            fn sin_cos_portable(self) -> (Self, Self) {
                libm::$sincos(self)
            }
            #[inline]
            fn powi_portable(self, exponent: i32) -> Self {
                let mut base = self;
                let mut remaining = exponent.unsigned_abs();
                let mut result: Self = 1.0;
                while remaining > 0 {
                    if remaining & 1 == 1 {
                        result *= base;
                    }
                    remaining >>= 1;
                    if remaining > 0 {
                        base *= base;
                    }
                }
                if exponent < 0 { 1.0 / result } else { result }
            }
        }
    };
}

portable_impl!(
    f64, cos, sin, tan, acos, asin, atan, atan2, exp, expm1, log, log1p, log10, log2, pow, cbrt,
    hypot, tanh, cosh, sinh, sincos
);
portable_impl!(
    f32, cosf, sinf, tanf, acosf, asinf, atanf, atan2f, expf, expm1f, logf, log1pf, log10f, log2f,
    powf, cbrtf, hypotf, tanhf, coshf, sinhf, sincosf
);
