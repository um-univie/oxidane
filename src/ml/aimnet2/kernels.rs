//! The hand-written pieces of the AIMNet2 evaluation: the pair environment,
//! the neighbour convolution, GELU, the Coulomb and D3 terms, each with its
//! backward pass, and the [`Real`] trait that lets the network run in single
//! or double precision.

use super::D3Params;
use super::gemm;
use crate::portable_math::PortableMath;
use chemistry_consts::{BOHR_RADIUS_ANGSTROM, HARTREE_EV};

/// The steepness of the D3 coordination-number counting function, 1/Bohr.
const D3_K1: f64 = 16.0;
/// The width of the D3 Gaussian that interpolates between C6 references.
const D3_K3: f64 = -4.0;
/// Where the D3 pair energy starts being switched off, in Ångström; it is
/// zero from [`D3_CUTOFF_OFF`] on. The reference uses a 15 Å cutoff with the
/// last fifth as the switching window.
const D3_CUTOFF_ON: f64 = 12.0;
const D3_CUTOFF_OFF: f64 = 15.0;

/// A floating-point type the network runs in: `f32`, as the model was
/// trained, or `f64`. Each method is a kernel the network needs, so the
/// single-precision path can use vector units where the double-precision
/// path keeps exact scalar arithmetic.
pub(super) trait Real:
    Scalar
    + Send
    + Sync
    + std::fmt::Debug
    + std::ops::Add<Output = Self>
    + std::ops::Sub<Output = Self>
    + std::ops::Div<Output = Self>
    + 'static
{
    fn from_f64(value: f64) -> Self;
    fn to_f64(self) -> f64;
    /// `out = a · b` for row-major `a` `(m, k)` and `b` `(k, p)`.
    fn matmul(a: &[Self], b: &[Self], m: usize, k: usize, p: usize, out: &mut [Self]);
    /// The exact GELU, `½ x (1 + erf(x/√2))`, element by element.
    fn gelu(x: &[Self], out: &mut [Self]);
    /// `grad · GELU'(x)`, element by element.
    fn gelu_backward(x: &[Self], grad: &[Self], out: &mut [Self]);
    /// [`Convolution`] with `features` laid out `(n, s, a)`.
    fn convolve(
        op: &Convolution,
        features: &[Self],
        env: &[Self],
        n: usize,
        a: usize,
        s: usize,
    ) -> Vec<Self>;
    /// Its backward pass: the gradients for `features`, `(n, s, a)`, and for
    /// `env`.
    #[allow(clippy::too_many_arguments)]
    fn convolve_backward(
        op: &Convolution,
        features: &[Self],
        env: &[Self],
        grad: &[Self],
        n: usize,
        a: usize,
        s: usize,
    ) -> (Vec<Self>, Vec<Self>);
}

impl Real for f32 {
    fn from_f64(value: f64) -> Self {
        value as f32
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, p: usize, out: &mut [f32]) {
        gemm::matmul_f32(a, b, m, k, p, out);
    }
    fn gelu(x: &[f32], out: &mut [f32]) {
        pulp::Arch::new().dispatch(GeluKernel { x, grad: None, out });
    }
    fn gelu_backward(x: &[f32], grad: &[f32], out: &mut [f32]) {
        pulp::Arch::new().dispatch(GeluKernel {
            x,
            grad: Some(grad),
            out,
        });
    }
    fn convolve(
        op: &Convolution,
        features: &[f32],
        env: &[f32],
        n: usize,
        a: usize,
        s: usize,
    ) -> Vec<f32> {
        op.forward_f32(features, env, n, a, s)
    }
    fn convolve_backward(
        op: &Convolution,
        features: &[f32],
        env: &[f32],
        grad: &[f32],
        n: usize,
        a: usize,
        s: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        op.backward_f32(features, env, grad, n, a, s)
    }
}

impl Real for f64 {
    fn from_f64(value: f64) -> Self {
        value
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, p: usize, out: &mut [f64]) {
        gemm::matmul_f64(a, b, m, k, p, out);
    }
    fn gelu(x: &[f64], out: &mut [f64]) {
        for (o, &x) in out.iter_mut().zip(x) {
            *o = 0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2));
        }
    }
    fn gelu_backward(x: &[f64], grad: &[f64], out: &mut [f64]) {
        let inverse_sqrt_two_pi =
            0.5 * std::f64::consts::FRAC_2_SQRT_PI * std::f64::consts::FRAC_1_SQRT_2;
        for ((o, &x), &g) in out.iter_mut().zip(x).zip(grad) {
            let phi = 0.5 * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2));
            *o = g * (phi + x * inverse_sqrt_two_pi * (-0.5 * x * x).exp_portable());
        }
    }
    fn convolve(
        op: &Convolution,
        features: &[f64],
        env: &[f64],
        n: usize,
        a: usize,
        s: usize,
    ) -> Vec<f64> {
        op.forward_scalar(features, env, n, a, s)
    }
    fn convolve_backward(
        op: &Convolution,
        features: &[f64],
        env: &[f64],
        grad: &[f64],
        n: usize,
        a: usize,
        s: usize,
    ) -> (Vec<f64>, Vec<f64>) {
        op.backward_scalar(features, env, grad, n, a, s)
    }
}

/// Below this `|x|`, [`erf`] sums its power series; above, it evaluates the
/// continued fraction of `erfc`. Both converge to double precision on their
/// side of it within [`ERF_MAX_TERMS`] terms.
const ERF_SERIES_LIMIT: f64 = 2.5;
/// Above this `|x|`, `erf(x)` is ±1 in double precision: `erfc(6) ≈ 2e-17`.
const ERF_SATURATION: f64 = 6.0;
/// More terms than either expansion needs on its interval.
const ERF_MAX_TERMS: usize = 200;

/// The error function in double precision, to a few units in the last place.
///
/// For `|x| < 2.5` the series `erf(x) = 2/√π · e^{-x²} Σ 2ⁿ x^{2n+1} / (1·3·…·(2n+1))`
/// (Abramowitz and Stegun 7.1.6), whose terms are all positive, so nothing
/// cancels. Above, `erfc` from its continued fraction (A&S 7.1.14),
/// evaluated with the modified Lentz algorithm (Press et al., *Numerical
/// Recipes*, 3rd ed., §5.2).
pub(super) fn erf(x: f64) -> f64 {
    let a = x.abs();
    let value = if a >= ERF_SATURATION {
        1.0
    } else if a < ERF_SERIES_LIMIT {
        let x2 = a * a;
        let mut term = a;
        let mut sum = a;
        for n in 1..ERF_MAX_TERMS {
            term *= 2.0 * x2 / (2 * n + 1) as f64;
            sum += term;
            if term < sum * f64::EPSILON {
                break;
            }
        }
        std::f64::consts::FRAC_2_SQRT_PI * (-x2).exp_portable() * sum
    } else {
        1.0 - erfc_continued_fraction(a)
    };
    value.copysign(x)
}

/// `erfc(x)` for `x ≥ 2.5`: `e^{-x²}/√π · 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + …))))`.
fn erfc_continued_fraction(x: f64) -> f64 {
    let tiny = f64::MIN_POSITIVE / f64::EPSILON;
    let mut f = x;
    let mut c = x;
    let mut d = 0.0;
    for n in 1..ERF_MAX_TERMS {
        let a = n as f64 / 2.0;
        d = x + a * d;
        d = if d.abs() < tiny { tiny } else { d };
        c = x + a / c;
        c = if c.abs() < tiny { tiny } else { c };
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < f64::EPSILON {
            break;
        }
    }
    (-x * x).exp_portable() / (f * std::f64::consts::PI.sqrt())
}

/// Which atoms lie within the cutoff of each atom: one row per atom, padded
/// with [`NO_NEIGHBOUR`] to the longest row. Everything pairwise in the
/// network runs over these rows, so the work grows with the molecule rather
/// than with its square: a 5 Å sphere holds some forty atoms however big
/// the molecule is.
pub(super) struct Neighbours {
    pub(super) list: Vec<u32>,
    pub(super) width: usize,
}

pub(super) const NO_NEIGHBOUR: u32 = u32::MAX;

impl Neighbours {
    pub(super) fn within(positions: &[[f64; 3]], cutoff: f64) -> Self {
        let n = positions.len();
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in i + 1..n {
                let d2 = (0..3)
                    .map(|k| (positions[i][k] - positions[j][k]).powi_portable(2))
                    .sum::<f64>();
                if d2 < cutoff * cutoff {
                    rows[i].push(j as u32);
                    rows[j].push(i as u32);
                }
            }
        }
        let width = rows.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let mut list = vec![NO_NEIGHBOUR; n * width];
        for (i, row) in rows.iter().enumerate() {
            list[i * width..i * width + row.len()].copy_from_slice(row);
        }
        Self { list, width }
    }
}

/// The pair environment: for every atom and each of its neighbours, the
/// distance expanded in Gaussians under the cosine cutoff, and the same times
/// the unit vector of the pair, `(n, width, radial, 4)`. The arithmetic is
/// in double precision whatever the network runs in; the caller rounds the
/// answer.
pub(super) struct Environment<'a> {
    pub(super) cutoff: f64,
    pub(super) eta: f64,
    pub(super) shifts: &'a [f64],
    pub(super) neighbours: &'a [u32],
    pub(super) width: usize,
}

impl Environment<'_> {
    /// Distance, unit vector and cutoff value of a pair, or `None` when the
    /// pair contributes nothing: padding, or beyond the cutoff.
    fn pair(&self, x: &[f64], i: usize, j: u32) -> Option<(f64, [f64; 3], f64)> {
        if j == NO_NEIGHBOUR {
            return None;
        }
        let j = j as usize;
        let r = [
            x[3 * j] - x[3 * i],
            x[3 * j + 1] - x[3 * i + 1],
            x[3 * j + 2] - x[3 * i + 2],
        ];
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        if d >= self.cutoff {
            return None;
        }
        let u = [r[0] / d, r[1] / d, r[2] / d];
        let fc = 0.5 * ((std::f64::consts::PI * d.max(1e-6) / self.cutoff).cos_portable() + 1.0);
        Some((d, u, fc))
    }

    pub(super) fn forward(&self, x: &[f64], n: usize) -> Vec<f64> {
        let (s, w) = (self.shifts.len(), self.width);
        let mut out = vec![0.0; n * w * s * 4];
        for i in 0..n {
            for m in 0..w {
                let Some((d, u, fc)) = self.pair(x, i, self.neighbours[i * w + m]) else {
                    continue;
                };
                for (k, shift) in self.shifts.iter().enumerate() {
                    let g = (-self.eta * (d - shift) * (d - shift)).exp_portable() * fc;
                    let base = ((i * w + m) * s + k) * 4;
                    out[base] = g;
                    out[base + 1] = g * u[0];
                    out[base + 2] = g * u[1];
                    out[base + 3] = g * u[2];
                }
            }
        }
        out
    }

    /// The gradient of `Σ grad · forward(x)` with respect to `x`.
    pub(super) fn backward(&self, x: &[f64], n: usize, grad: &[f64]) -> Vec<f64> {
        let (s, w) = (self.shifts.len(), self.width);
        let mut gx = vec![0.0; 3 * n];
        for i in 0..n {
            for m in 0..w {
                let j = self.neighbours[i * w + m];
                let Some((d, u, fc)) = self.pair(x, i, j) else {
                    continue;
                };
                let j = j as usize;
                let dfc = -0.5
                    * (std::f64::consts::PI / self.cutoff)
                    * (std::f64::consts::PI * d / self.cutoff).sin_portable();
                let mut dl_dd = 0.0;
                let mut dl_du = [0.0; 3];
                for (k, shift) in self.shifts.iter().enumerate() {
                    let e = (-self.eta * (d - shift) * (d - shift)).exp_portable();
                    let g = e * fc;
                    let base = ((i * w + m) * s + k) * 4;
                    let v = &grad[base + 1..base + 4];
                    let a = grad[base] + v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
                    let dg_dd = -2.0 * self.eta * (d - shift) * g + e * dfc;
                    dl_dd += a * dg_dd;
                    for axis in 0..3 {
                        dl_du[axis] += g * v[axis];
                    }
                }
                // u = r / d, so ∂u/∂r = (I − u uᵀ) / d.
                let along = u[0] * dl_du[0] + u[1] * dl_du[1] + u[2] * dl_du[2];
                for axis in 0..3 {
                    let dr = dl_dd * u[axis] + (dl_du[axis] - along * u[axis]) / d;
                    gx[3 * j + axis] += dr;
                    gx[3 * i + axis] -= dr;
                }
            }
        }
        gx
    }
}

/// The sum over neighbours at the heart of each pass:
/// `out[i, g, d, a] = Σ_m features[nb[i, m], a, g] · env[i, m, g, d]`,
/// with `features` `(n, a, radial)` and `env` from [`Environment`].
///
/// The neighbour list makes this a gather that no matrix product expresses
/// well: the
/// contraction runs over forty neighbours, separately for each atom and
/// each radial channel. Inside, the feature channels are the fast index,
/// so each `(atom, neighbour, radial)` is four fused multiply-adds over a
/// sixteen-wide row; `pulp` runs them on whatever vector unit the CPU
/// has. The output keeps that layout, `(n, radial, 4, a)`.
pub(super) struct Convolution<'a> {
    pub(super) neighbours: &'a [u32],
    pub(super) width: usize,
}

/// What the scalar loops need of a number.
pub(super) trait Scalar:
    Copy + Default + std::ops::Mul<Output = Self> + std::ops::AddAssign
{
}
impl Scalar for f32 {}
impl Scalar for f64 {}

/// `(n, a, s)` to `(n, s, a)`, and back with the roles swapped.
pub(super) fn swap_last_two<T: Copy + Default>(x: &[T], n: usize, a: usize, s: usize) -> Vec<T> {
    let mut out = vec![T::default(); n * a * s];
    for i in 0..n {
        for channel in 0..a {
            for g in 0..s {
                out[(i * s + g) * a + channel] = x[(i * a + channel) * s + g];
            }
        }
    }
    out
}

impl Convolution<'_> {
    /// The scalar loops, for double precision: `features` as `(n, s, a)`.
    pub(super) fn forward_scalar<T: Scalar>(
        &self,
        features: &[T],
        env: &[T],
        n: usize,
        a: usize,
        s: usize,
    ) -> Vec<T> {
        let w = self.width;
        let mut out = vec![T::default(); n * s * 4 * a];
        for i in 0..n {
            for m in 0..w {
                let j = self.neighbours[i * w + m];
                if j == NO_NEIGHBOUR {
                    break;
                }
                let j = j as usize;
                for g in 0..s {
                    let e = &env[((i * w + m) * s + g) * 4..][..4];
                    let f = &features[(j * s + g) * a..][..a];
                    for (d, &e) in e.iter().enumerate() {
                        let o = &mut out[((i * s + g) * 4 + d) * a..][..a];
                        for (o, &f) in o.iter_mut().zip(f) {
                            *o += e * f;
                        }
                    }
                }
            }
        }
        out
    }

    pub(super) fn backward_scalar<T: Scalar>(
        &self,
        features: &[T],
        env: &[T],
        grad: &[T],
        n: usize,
        a: usize,
        s: usize,
    ) -> (Vec<T>, Vec<T>) {
        let w = self.width;
        let mut d_features = vec![T::default(); n * s * a];
        let mut d_env = vec![T::default(); n * w * s * 4];
        for i in 0..n {
            for m in 0..w {
                let j = self.neighbours[i * w + m];
                if j == NO_NEIGHBOUR {
                    break;
                }
                let j = j as usize;
                for g in 0..s {
                    let e = &env[((i * w + m) * s + g) * 4..][..4];
                    let f = &features[(j * s + g) * a..][..a];
                    let df = &mut d_features[(j * s + g) * a..][..a];
                    for (d, &e) in e.iter().enumerate() {
                        let o = &grad[((i * s + g) * 4 + d) * a..][..a];
                        let mut dot = T::default();
                        for ((df, &o), &f) in df.iter_mut().zip(o).zip(f) {
                            *df += e * o;
                            dot += f * o;
                        }
                        d_env[((i * w + m) * s + g) * 4 + d] += dot;
                    }
                }
            }
        }
        (d_features, d_env)
    }
}

/// The most registers one row of channels can take: sixteen channels on
/// pulp's one-lane scalar backend.
const MAX_REGISTERS: usize = 16;

/// The single-precision forward pass on pulp. The loops run atom, radial
/// channel, neighbour, so the four output rows of an `(atom, radial)` stay
/// in registers across all its neighbours; each neighbour then costs one
/// row of features loaded and four fused multiply-adds on it. The channel
/// count is a constant of the type so the register loops unroll; a count
/// that does not fill whole registers runs the same code one lane wide.
struct ConvolutionForward<'a, const A: usize> {
    op: &'a Convolution<'a>,
    features: &'a [f32],
    env: &'a [f32],
    n: usize,
    s: usize,
    out: &'a mut [f32],
}

impl<const A: usize> pulp::WithSimd for ConvolutionForward<'_, A> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) {
        if !A.is_multiple_of(S::F32_LANES) || A / S::F32_LANES > MAX_REGISTERS {
            return self.with_simd(pulp::Scalar::new());
        }
        let regs = A / S::F32_LANES;
        let Self {
            op,
            features,
            env,
            n,
            s,
            out,
        } = self;
        let w = op.width;
        let (f_regs, _) = S::as_simd_f32s(features);
        let (o_regs, _) = S::as_mut_simd_f32s(out);
        for i in 0..n {
            for g in 0..s {
                let mut acc = [[simd.splat_f32s(0.0); MAX_REGISTERS]; 4];
                for m in 0..w {
                    let j = op.neighbours[i * w + m];
                    if j == NO_NEIGHBOUR {
                        break;
                    }
                    let e = &env[((i * w + m) * s + g) * 4..][..4];
                    let f = &f_regs[(j as usize * s + g) * regs..][..regs];
                    for d in 0..4 {
                        let e_d = simd.splat_f32s(e[d]);
                        for r in 0..regs {
                            acc[d][r] = simd.mul_add_f32s(e_d, f[r], acc[d][r]);
                        }
                    }
                }
                for (d, acc) in acc.iter().enumerate() {
                    o_regs[((i * s + g) * 4 + d) * regs..][..regs].copy_from_slice(&acc[..regs]);
                }
            }
        }
    }
}

/// The single-precision backward pass on pulp, in the same order: the four
/// gradient rows of an `(atom, radial)` stay in registers, each neighbour
/// adds into its own feature gradient and gets one dot product per
/// direction for the environment's.
struct ConvolutionBackward<'a, const A: usize> {
    op: &'a Convolution<'a>,
    features: &'a [f32],
    env: &'a [f32],
    grad: &'a [f32],
    n: usize,
    s: usize,
    d_features: &'a mut [f32],
    d_env: &'a mut [f32],
}

impl<const A: usize> pulp::WithSimd for ConvolutionBackward<'_, A> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) {
        if !A.is_multiple_of(S::F32_LANES) || A / S::F32_LANES > MAX_REGISTERS {
            return self.with_simd(pulp::Scalar::new());
        }
        let regs = A / S::F32_LANES;
        let Self {
            op,
            features,
            env,
            grad,
            n,
            s,
            d_features,
            d_env,
        } = self;
        let w = op.width;
        let (f_regs, _) = S::as_simd_f32s(features);
        let (g_regs, _) = S::as_simd_f32s(grad);
        let (df_regs, _) = S::as_mut_simd_f32s(d_features);
        for i in 0..n {
            for g in 0..s {
                let mut rows = [[simd.splat_f32s(0.0); MAX_REGISTERS]; 4];
                for (d, row) in rows.iter_mut().enumerate() {
                    row[..regs].copy_from_slice(&g_regs[((i * s + g) * 4 + d) * regs..][..regs]);
                }
                for m in 0..w {
                    let j = op.neighbours[i * w + m];
                    if j == NO_NEIGHBOUR {
                        break;
                    }
                    let pair = (i * w + m) * s + g;
                    let e = &env[pair * 4..][..4];
                    let row_j = (j as usize * s + g) * regs;
                    let f = &f_regs[row_j..][..regs];
                    let df = &mut df_regs[row_j..][..regs];
                    for d in 0..4 {
                        let e_d = simd.splat_f32s(e[d]);
                        let mut dot = simd.splat_f32s(0.0);
                        for r in 0..regs {
                            df[r] = simd.mul_add_f32s(e_d, rows[d][r], df[r]);
                            dot = simd.mul_add_f32s(f[r], rows[d][r], dot);
                        }
                        d_env[pair * 4 + d] = simd.reduce_sum_f32s(dot);
                    }
                }
            }
        }
    }
}

impl Convolution<'_> {
    pub(super) fn forward_f32(
        &self,
        features: &[f32],
        env: &[f32],
        n: usize,
        a: usize,
        s: usize,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n * s * 4 * a];
        match a {
            16 => pulp::Arch::new().dispatch(ConvolutionForward::<16> {
                op: self,
                features,
                env,
                n,
                s,
                out: &mut out,
            }),
            2 => pulp::Arch::new().dispatch(ConvolutionForward::<2> {
                op: self,
                features,
                env,
                n,
                s,
                out: &mut out,
            }),
            1 => pulp::Arch::new().dispatch(ConvolutionForward::<1> {
                op: self,
                features,
                env,
                n,
                s,
                out: &mut out,
            }),
            _ => out = self.forward_scalar(features, env, n, a, s),
        }
        out
    }

    pub(super) fn backward_f32(
        &self,
        features: &[f32],
        env: &[f32],
        grad: &[f32],
        n: usize,
        a: usize,
        s: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut d_features = vec![0.0f32; n * s * a];
        let mut d_env = vec![0.0f32; env.len()];
        match a {
            16 => pulp::Arch::new().dispatch(ConvolutionBackward::<16> {
                op: self,
                features,
                env,
                grad,
                n,
                s,
                d_features: &mut d_features,
                d_env: &mut d_env,
            }),
            2 => pulp::Arch::new().dispatch(ConvolutionBackward::<2> {
                op: self,
                features,
                env,
                grad,
                n,
                s,
                d_features: &mut d_features,
                d_env: &mut d_env,
            }),
            1 => pulp::Arch::new().dispatch(ConvolutionBackward::<1> {
                op: self,
                features,
                env,
                grad,
                n,
                s,
                d_features: &mut d_features,
                d_env: &mut d_env,
            }),
            _ => return self.backward_scalar(features, env, grad, n, a, s),
        }
        (d_features, d_env)
    }
}

/// The Coulomb energy of the predicted charges beyond the short-range part
/// the network has already learnt, in eV: every pair, weighted by one minus
/// the model's envelope, over all pairs, with gradients for the
/// charges, which the network predicts from the geometry, and for the
/// positions.
pub(super) struct Coulomb {
    pub(super) cutoff: f64,
    pub(super) exp_envelope: bool,
}

impl Coulomb {
    /// The envelope and its derivative in the distance.
    fn envelope(&self, d: f64) -> (f64, f64) {
        if d >= self.cutoff {
            (0.0, 0.0)
        } else if self.exp_envelope {
            // exp(-1 / (1 - x²)) / e, flat at zero and gone at the cutoff.
            let x = (d / self.cutoff).min(1.0 - 1e-6);
            let one_minus = 1.0 - x * x;
            let fc = (-1.0 / one_minus).exp_portable() / 0.36787944117144233;
            let dfc = if d / self.cutoff < 1.0 - 1e-6 {
                fc * (-2.0 * x / (one_minus * one_minus)) / self.cutoff
            } else {
                0.0
            };
            (fc, dfc)
        } else if d < self.cutoff {
            let arg = std::f64::consts::PI * d.max(1e-6) / self.cutoff;
            (
                0.5 * (arg.cos_portable() + 1.0),
                -0.5 * (std::f64::consts::PI / self.cutoff) * arg.sin_portable(),
            )
        } else {
            (0.0, 0.0)
        }
    }

    /// Energy in eV; the gradients in eV per charge and eV/Å are added into
    /// `gradients` when given.
    pub(super) fn compute(
        &self,
        q: &[f64],
        x: &[f64],
        mut gradients: Option<(&mut [f64], &mut [f64])>,
    ) -> f64 {
        let n = q.len();
        let factor = HARTREE_EV * BOHR_RADIUS_ANGSTROM;
        let mut energy = 0.0;
        for i in 0..n {
            for j in i + 1..n {
                let r = [
                    x[3 * j] - x[3 * i],
                    x[3 * j + 1] - x[3 * i + 1],
                    x[3 * j + 2] - x[3 * i + 2],
                ];
                let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
                let (fc, dfc) = self.envelope(d);
                let weight = (1.0 - fc) / d;
                energy += factor * q[i] * q[j] * weight;
                if let Some((dq, dx)) = gradients.as_mut() {
                    dq[i] += factor * q[j] * weight;
                    dq[j] += factor * q[i] * weight;
                    let g = factor * q[i] * q[j] * (-(1.0 - fc) / (d * d) - dfc / d) / d;
                    for axis in 0..3 {
                        dx[3 * j + axis] += g * r[axis];
                        dx[3 * i + axis] -= g * r[axis];
                    }
                }
            }
        }
        energy
    }
}

/// `e^x` on one register: Cephes' range reduction and degree-six
/// polynomial, about 1e-7 relative. The integer part of `x·log2 e` is
/// rounded by adding `1.5·2²³`, which leaves it in the mantissa bits, and
/// goes into the exponent field from there; no conversion instruction is
/// needed, so every pulp backend has it.
#[inline(always)]
fn exp_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    let x = simd.min_f32s(
        simd.max_f32s(x, simd.splat_f32s(-87.0)),
        simd.splat_f32s(88.0),
    );
    let magic = simd.splat_f32s(12_582_912.0);
    let shifted = simd.mul_add_f32s(x, simd.splat_f32s(std::f32::consts::LOG2_E), magic);
    let n = simd.sub_f32s(shifted, magic);
    let r = simd.mul_add_f32s(n, simd.splat_f32s(-0.693_359_4), x);
    let r = simd.mul_add_f32s(n, simd.splat_f32s(2.121_944_4e-4), r);
    let mut p = simd.splat_f32s(1.987_569_1e-4);
    for c in [1.398_2e-3, 8.333_452e-3, 4.166_58e-2, 1.666_666_5e-1, 0.5] {
        p = simd.mul_add_f32s(p, r, simd.splat_f32s(c));
    }
    let r2 = simd.mul_f32s(r, r);
    let p = simd.mul_add_f32s(p, r2, simd.add_f32s(r, simd.splat_f32s(1.0)));
    let bits = simd.sub_u32s(
        simd.transmute_u32s_f32s(shifted),
        simd.transmute_u32s_f32s(magic),
    );
    let one = simd.transmute_u32s_f32s(simd.splat_f32s(1.0));
    let scale = simd.transmute_f32s_u32s(
        simd.add_u32s(simd.wrapping_dyn_shl_u32s(bits, simd.splat_u32s(23)), one),
    );
    simd.mul_f32s(p, scale)
}

/// `erf(x)` on one register: Abramowitz and Stegun 7.1.26, within 1.5e-7
/// everywhere, which is single precision's own resolution near one.
#[inline(always)]
fn erf_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    let sign = simd.and_f32s(x, simd.splat_f32s(-0.0));
    let x = simd.abs_f32s(x);
    let t = simd.div_f32s(
        simd.splat_f32s(1.0),
        simd.mul_add_f32s(x, simd.splat_f32s(0.327_591_1), simd.splat_f32s(1.0)),
    );
    let mut p = simd.splat_f32s(1.061_405_4);
    for c in [-1.453_152, 1.421_413_7, -0.284_496_74, 0.254_829_6] {
        p = simd.mul_add_f32s(p, t, simd.splat_f32s(c));
    }
    let p = simd.mul_f32s(p, t);
    let gauss = exp_f32s(simd, simd.neg_f32s(simd.mul_f32s(x, x)));
    let y = simd.sub_f32s(simd.splat_f32s(1.0), simd.mul_f32s(p, gauss));
    simd.or_f32s(y, sign)
}

/// `½ x (1 + erf(x/√2))`.
#[inline(always)]
fn gelu_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    let phi = simd.mul_add_f32s(
        erf_f32s(
            simd,
            simd.mul_f32s(x, simd.splat_f32s(std::f32::consts::FRAC_1_SQRT_2)),
        ),
        simd.splat_f32s(0.5),
        simd.splat_f32s(0.5),
    );
    simd.mul_f32s(x, phi)
}

/// Its derivative, `½ (1 + erf(x/√2)) + x φ(x)`.
#[inline(always)]
fn gelu_derivative_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    let phi = simd.mul_add_f32s(
        erf_f32s(
            simd,
            simd.mul_f32s(x, simd.splat_f32s(std::f32::consts::FRAC_1_SQRT_2)),
        ),
        simd.splat_f32s(0.5),
        simd.splat_f32s(0.5),
    );
    let density = exp_f32s(
        simd,
        simd.mul_f32s(simd.mul_f32s(x, x), simd.splat_f32s(-0.5)),
    );
    simd.mul_add_f32s(simd.mul_f32s(x, density), simd.splat_f32s(0.398_942_3), phi)
}

/// GELU over a slice, or its derivative times `grad`, on whatever vector
/// unit the CPU has; the leftover lanes run the same code on pulp's scalar
/// backend.
pub(super) struct GeluKernel<'a> {
    pub(super) x: &'a [f32],
    pub(super) grad: Option<&'a [f32]>,
    pub(super) out: &'a mut [f32],
}

impl pulp::WithSimd for GeluKernel<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: pulp::Simd>(self, simd: S) {
        let scalar = pulp::Scalar::new();
        let (xs, x_tail) = S::as_simd_f32s(self.x);
        let (outs, out_tail) = S::as_mut_simd_f32s(self.out);
        match self.grad {
            None => {
                for (o, &x) in outs.iter_mut().zip(xs) {
                    *o = gelu_f32s(simd, x);
                }
                for (o, &x) in out_tail.iter_mut().zip(x_tail) {
                    *o = gelu_f32s(scalar, x);
                }
            }
            Some(grad) => {
                let (gs, g_tail) = S::as_simd_f32s(grad);
                for ((o, &x), &g) in outs.iter_mut().zip(xs).zip(gs) {
                    *o = simd.mul_f32s(g, gelu_derivative_f32s(simd, x));
                }
                for ((o, &x), &g) in out_tail.iter_mut().zip(x_tail).zip(g_tail) {
                    *o = g * gelu_derivative_f32s(scalar, x);
                }
            }
        }
    }
}

/// The DFT-D3 reference tables, flattened: `rcov` and `r4r2` by atomic
/// number, the C6 references and their coordination numbers by element pair
/// then reference pair.
pub(super) struct D3Tables {
    pub(super) elements: usize,
    pub(super) refs: usize,
    pub(super) rcov: Vec<f64>,
    pub(super) r4r2: Vec<f64>,
    pub(super) c6: Vec<f64>,
    pub(super) cn_ref: Vec<f64>,
}

/// The two-body D3(BJ) energy of one molecule, with its gradient
/// written out: the direct term through the damping and the switch, and the
/// term through the coordination numbers, which every C6 depends on. In the
/// reference's form: Gaussian interpolation between the tabulated C6
/// references, and the pair energy switched off smoothly between 12 and
/// 15 Å. Positions in Bohr and energies in Hartree inside;
/// [`Dispersion::energy_ev`] converts at the edges.
pub(super) struct Dispersion<'a> {
    pub(super) tables: &'a D3Tables,
    pub(super) params: D3Params,
    pub(super) numbers: &'a [u8],
}

impl Dispersion<'_> {
    /// Distance and unit vector of a pair within the cutoff.
    fn pair(x: &[f64], i: usize, j: usize, cutoff: f64) -> Option<(f64, [f64; 3])> {
        let r = [
            x[3 * j] - x[3 * i],
            x[3 * j + 1] - x[3 * i + 1],
            x[3 * j + 2] - x[3 * i + 2],
        ];
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        if d >= cutoff || d < 1e-12 {
            return None;
        }
        Some((d, [r[0] / d, r[1] / d, r[2] / d]))
    }

    /// The counting function of a pair and its derivative in the distance.
    fn counting(d: f64, rcov: f64) -> (f64, f64) {
        let f = 1.0 / (1.0 + (-D3_K1 * (rcov / d - 1.0)).exp_portable());
        (f, -f * (1.0 - f) * D3_K1 * rcov / (d * d))
    }

    /// The switch and its derivative in the distance.
    fn switch(d: f64, on: f64, off: f64) -> (f64, f64) {
        if d <= on {
            (1.0, 0.0)
        } else if d >= off {
            (0.0, 0.0)
        } else {
            let t = (d - on) / (off - on);
            let (t2, t3) = (t * t, t * t * t);
            (
                1.0 - (10.0 * t3 - 15.0 * t3 * t + 6.0 * t3 * t2),
                -(30.0 * t2 - 60.0 * t3 + 30.0 * t3 * t) / (off - on),
            )
        }
    }

    /// Energy in Hartree for positions in Bohr; the gradient in
    /// Hartree/Bohr is added into `gradient` when given.
    fn compute(&self, x: &[f64], mut gradient: Option<&mut [f64]>) -> f64 {
        let n = self.numbers.len();
        let t = &self.tables;
        let (e, refs) = (t.elements, t.refs);
        let on = D3_CUTOFF_ON / BOHR_RADIUS_ANGSTROM;
        let off = D3_CUTOFF_OFF / BOHR_RADIUS_ANGSTROM;
        let D3Params { s6, s8, a1, a2 } = self.params;

        // The pairs within the cutoff, found once; each pass below walks them.
        let mut pairs = Vec::new();
        for i in 0..n {
            for j in i + 1..n {
                if let Some((d, unit)) = Self::pair(x, i, j, off) {
                    pairs.push((i, j, d, unit));
                }
            }
        }

        let mut cn = vec![0.0; n];
        for &(i, j, d, _) in &pairs {
            let rcov = t.rcov[self.numbers[i] as usize] + t.rcov[self.numbers[j] as usize];
            let (f, _) = Self::counting(d, rcov);
            cn[i] += f;
            cn[j] += f;
        }

        let mut energy = 0.0;
        let mut de_dcn = vec![0.0; n];
        for &(i, j, d, unit) in &pairs {
            {
                let (zi, zj) = (self.numbers[i] as usize, self.numbers[j] as usize);
                let row_ij = (zi * e + zj) * refs * refs;
                let row_ji = (zj * e + zi) * refs * refs;

                // The exponent of the best-matching reference is taken out
                // before exponentiating, as the reference does: the ratio is
                // the same and the values stay in range. A reference more
                // than e⁻²⁰ below the best is left out, which the reference
                // kernel does at e⁻¹²; most of the twenty-five are.
                let mut exponents = [f64::NEG_INFINITY; 64];
                let mut peak = f64::NEG_INFINITY;
                for p in 0..refs {
                    for q in 0..refs {
                        if t.c6[row_ij + p * refs + q] != 0.0 {
                            let di = cn[i] - t.cn_ref[row_ij + p * refs + q];
                            let dj = cn[j] - t.cn_ref[row_ji + q * refs + p];
                            let exponent = D3_K3 * (di * di + dj * dj);
                            exponents[p * refs + q] = exponent;
                            peak = peak.max(exponent);
                        }
                    }
                }
                if peak == f64::NEG_INFINITY {
                    continue;
                }
                let (mut w, mut z, mut w_i, mut w_j, mut z_i, mut z_j) =
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for p in 0..refs {
                    for q in 0..refs {
                        let exponent = exponents[p * refs + q] - peak;
                        if exponent < -20.0 {
                            continue;
                        }
                        let c6 = t.c6[row_ij + p * refs + q];
                        let di = cn[i] - t.cn_ref[row_ij + p * refs + q];
                        let dj = cn[j] - t.cn_ref[row_ji + q * refs + p];
                        let l = exponent.exp_portable();
                        w += l;
                        z += c6 * l;
                        w_i += l * di;
                        w_j += l * dj;
                        z_i += c6 * l * di;
                        z_j += c6 * l * dj;
                    }
                }
                let c6 = z / w;
                let dc6_dcn_i = 2.0 * D3_K3 / w * (z_i - c6 * w_i);
                let dc6_dcn_j = 2.0 * D3_K3 / w * (z_j - c6 * w_j);

                let r4r2 = 3.0 * t.r4r2[zi] * t.r4r2[zj];
                let r0 = a1 * r4r2.sqrt() + a2;
                let (d2, r0_2) = (d * d, r0 * r0);
                let (d6, r0_6) = (d2 * d2 * d2, r0_2 * r0_2 * r0_2);
                let (d8, r0_8) = (d6 * d2, r0_6 * r0_2);
                let (den6, den8) = (d6 + r0_6, d8 + r0_8);
                let damping = s6 / den6 + s8 * r4r2 / den8;
                let (sw, dsw) = Self::switch(d, on, off);
                energy -= c6 * damping * sw;

                if let Some(gradient) = gradient.as_deref_mut() {
                    let ddamping = -6.0 * s6 * d2 * d2 * d / (den6 * den6)
                        - 8.0 * s8 * r4r2 * d6 * d / (den8 * den8);
                    let g = -c6 * (ddamping * sw + damping * dsw);
                    for axis in 0..3 {
                        gradient[3 * j + axis] += g * unit[axis];
                        gradient[3 * i + axis] -= g * unit[axis];
                    }
                    de_dcn[i] -= dc6_dcn_i * damping * sw;
                    de_dcn[j] -= dc6_dcn_j * damping * sw;
                }
            }
        }

        if let Some(gradient) = gradient {
            for &(i, j, d, unit) in &pairs {
                {
                    let rcov = t.rcov[self.numbers[i] as usize] + t.rcov[self.numbers[j] as usize];
                    let (_, df) = Self::counting(d, rcov);
                    let g = (de_dcn[i] + de_dcn[j]) * df;
                    for axis in 0..3 {
                        gradient[3 * j + axis] += g * unit[axis];
                        gradient[3 * i + axis] -= g * unit[axis];
                    }
                }
            }
        }
        energy
    }

    /// Energy in eV for positions in Å; the gradient in eV/Å is added into
    /// `gradient` when given.
    pub(super) fn energy_ev(&self, positions: &[f64], gradient: Option<&mut [f64]>) -> f64 {
        let bohr: Vec<f64> = positions.iter().map(|v| v / BOHR_RADIUS_ANGSTROM).collect();
        match gradient {
            None => self.compute(&bohr, None) * HARTREE_EV,
            Some(gradient) => {
                let mut local = vec![0.0; gradient.len()];
                let energy = self.compute(&bohr, Some(&mut local)) * HARTREE_EV;
                for (g, l) in gradient.iter_mut().zip(local) {
                    *g += l * HARTREE_EV / BOHR_RADIUS_ANGSTROM;
                }
                energy
            }
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// Values from the C library's `erf` (glibc, correctly rounded to within
    /// one unit in the last place), checked against Abramowitz and Stegun,
    /// Table 7.1.
    #[test]
    fn erf_matches_tabulated_values() {
        let table = [
            (0.0, 0.0),
            (0.1, 0.112_462_916_018_284_9),
            (0.5, 0.520_499_877_813_046_5),
            (1.0, 0.842_700_792_949_714_9),
            (2.0, 0.995_322_265_018_952_7),
            (2.4999, 0.999_592_830_099_666_6),
            (2.5, 0.999_593_047_982_555),
            (3.0, 0.999_977_909_503_001_4),
            (4.0, 0.999_999_984_582_742_1),
            (6.5, 1.0),
        ];
        for (x, want) in table {
            let got = erf(x);
            assert!(
                (got - want).abs() <= 4.0 * f64::EPSILON,
                "erf({x}) = {got}, expected {want}"
            );
            assert_eq!(erf(-x), -got, "erf is odd");
        }
    }

    #[test]
    fn erf_is_continuous_where_the_expansions_meet() {
        let below = erf(ERF_SERIES_LIMIT - 1e-12);
        let above = erf(ERF_SERIES_LIMIT);
        assert!((above - below).abs() < 1e-14, "{below} vs {above}");
    }

    #[test]
    fn gelu_backward_is_the_derivative_of_gelu() {
        let xs: Vec<f64> = (-40..=40).map(|i| i as f64 * 0.15).collect();
        let step = 1e-6;
        let plus: Vec<f64> = xs.iter().map(|x| x + step).collect();
        let minus: Vec<f64> = xs.iter().map(|x| x - step).collect();
        let (mut up, mut down, mut slope) = (
            vec![0.0; xs.len()],
            vec![0.0; xs.len()],
            vec![0.0; xs.len()],
        );
        f64::gelu(&plus, &mut up);
        f64::gelu(&minus, &mut down);
        f64::gelu_backward(&xs, &vec![1.0; xs.len()], &mut slope);
        for i in 0..xs.len() {
            let numeric = (up[i] - down[i]) / (2.0 * step);
            assert!(
                (numeric - slope[i]).abs() < 1e-8,
                "at {}: {numeric} vs {}",
                xs[i],
                slope[i]
            );
        }
        let mut single = vec![0.0f32; xs.len()];
        let xs32: Vec<f32> = xs.iter().map(|&x| x as f32).collect();
        f32::gelu(&xs32, &mut single);
        let mut double = vec![0.0; xs.len()];
        f64::gelu(&xs, &mut double);
        for i in 0..xs.len() {
            assert!(
                (single[i] as f64 - double[i]).abs() < 1e-6,
                "single and double GELU differ at {}",
                xs[i]
            );
        }
    }
}
