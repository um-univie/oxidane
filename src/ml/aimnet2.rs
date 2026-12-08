//! AIMNet2, the neural-network potential, run in this crate.
//!
//! AIMNet2 (Anstine, Zubatyuk and Isayev, *Chem. Sci.* 2025) predicts the
//! energy, forces and atomic charges of a molecule from its geometry, for
//! fourteen elements (H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I), at
//! roughly ωB97M-D3 quality. The NSE variant also takes a spin multiplicity,
//! so radicals and radical cations, the species a mass spectrometer makes,
//! get a sensible answer rather than a closed-shell one.
//!
//! This is the published model, not a retraining: the weights are the ones
//! the authors ship, converted once to `safetensors` by
//! `scripts/export_aimnet2.py`. What is here is the forward pass, in
//! `candle`, together with the two classical terms the Python calculator adds
//! around the network: the full Coulomb energy of the predicted charges
//! (minus the short-range part the network already learnt) and the DFT-D3(BJ)
//! dispersion correction. Forces come from backpropagation through all three,
//! so they are exact derivatives of the energy, charges included.
//!
//! The network runs in single precision, as it was trained and as the
//! reference runs; the Coulomb and dispersion terms, which involve sums of
//! many small numbers, run in double precision, as the reference does.
//!
//! ```no_run
//! # use oxidane::ml::aimnet2::Aimnet2;
//! let model = Aimnet2::load_named("aimnet2-nse", &candle_core::Device::Cpu).unwrap();
//! let water = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]];
//! let out = model.evaluate(&[8, 1, 1], &water, 0.0, 1.0).unwrap();
//! println!("{:.4} eV, O charge {:.3}", out.energy, out.charges[0]);
//! ```

use candle_core::{CpuStorage, CustomOp1, CustomOp2, DType, Device, Layout, Result, Shape, Storage, Tensor, Var};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::molecule::minimize::Energy;
use crate::vector::Vector3D;
// The reference implementation carries its own Hartree and Bohr, which
// differ from CODATA 2018 in the eighth significant digit. The parity test
// against it is looser than that by two orders of magnitude.
use chemistry_consts::{BOHR_RADIUS_ANGSTROM, ELECTRON_VOLT_KCAL_PER_MOL, HARTREE_EV};

/// The steepness of the D3 coordination-number counting function, 1/Bohr.
const D3_K1: f64 = 16.0;
/// The width of the D3 Gaussian that interpolates between C6 references.
const D3_K3: f64 = -4.0;
/// Where the D3 pair energy starts being switched off, in Ångström; it is
/// zero from [`D3_CUTOFF_OFF`] on. The reference uses a 15 Å cutoff with the
/// last fifth as the switching window.
const D3_CUTOFF_ON: f64 = 12.0;
const D3_CUTOFF_OFF: f64 = 15.0;

/// Becke–Johnson damping parameters of the D3 correction, as shipped with
/// each model for the functional it was trained against.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct D3Params {
    pub s6: f64,
    pub s8: f64,
    pub a1: f64,
    /// In Bohr, as Grimme's parameter sets state it.
    pub a2: f64,
}

/// What one evaluation returns.
#[derive(Clone, Debug)]
pub struct Evaluation {
    /// Total energy in eV: network plus Coulomb plus dispersion.
    pub energy: f64,
    /// Forces in eV/Å, one per atom.
    pub forces: Vec<[f64; 3]>,
    /// Partial charges, one per atom; they sum to the total charge.
    pub charges: Vec<f64>,
    /// Spin densities, one per atom, from the NSE model only; they sum to
    /// the number of unpaired electrons.
    pub spin_charges: Option<Vec<f64>>,
    /// The network's own energy in eV, before the classical terms.
    pub network_energy: f64,
    /// The Coulomb energy in eV beyond what the network holds.
    pub coulomb_energy: f64,
    /// The D3(BJ) dispersion energy in eV.
    pub dispersion_energy: f64,
}

/// A linear layer whose weights are constants.
///
/// `candle`'s own matmul differentiates with respect to both operands, so
/// with the stock `Linear` every backward pass computed and accumulated a
/// weight-sized gradient nobody read: for a small molecule that was most of
/// the work. This op's backward returns the input gradient alone. It also
/// keeps the weight in both layouts, since `gemm` packs a transposed operand
/// at a cost that dominates for a handful of atoms and pays off for many.
struct Linear {
    /// `(out, in)`, as stored.
    weight: Tensor,
    /// `(in, out)`, contiguous.
    weight_t: Tensor,
    bias: Option<Tensor>,
}

/// Below this many rows, the contiguous `(in, out)` layout is the faster
/// right-hand side; above, the transposed view is.
const SMALL_BATCH: usize = 64;

impl Linear {
    fn new(weight: Tensor, bias: Option<Tensor>) -> Result<Self> {
        Ok(Self {
            weight_t: weight.t()?.contiguous()?,
            weight,
            bias,
        })
    }

    fn to_dtype(&self, dtype: DType) -> Result<Self> {
        Self::new(
            self.weight.to_dtype(dtype)?,
            self.bias.as_ref().map(|b| b.to_dtype(dtype)).transpose()?,
        )
    }

    /// `x · Wᵀ`, choosing the layout by the number of rows.
    fn times_weight_t(&self, x: &Tensor) -> Result<Tensor> {
        if x.dim(0)? < SMALL_BATCH {
            x.matmul(&self.weight_t)
        } else {
            x.matmul(&self.weight.t()?)
        }
    }

    /// `g · W`, the input gradient, choosing the layout the same way.
    fn times_weight(&self, g: &Tensor) -> Result<Tensor> {
        if g.dim(0)? < SMALL_BATCH {
            g.matmul(&self.weight)
        } else {
            g.matmul(&self.weight_t.t()?)
        }
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        x.contiguous()?.apply_op1(FixedLinear(self.clone_shallow()))
    }

    /// The tensors are reference counted, so this is a handful of pointers.
    fn clone_shallow(&self) -> Self {
        Self {
            weight: self.weight.clone(),
            weight_t: self.weight_t.clone(),
            bias: self.bias.clone(),
        }
    }
}

struct FixedLinear(Linear);

impl CustomOp1 for FixedLinear {
    fn name(&self) -> &'static str {
        "aimnet2-linear"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("the linear layer's input must be contiguous");
        };
        let (rows, _) = layout.shape().dims2()?;
        let input = match storage {
            CpuStorage::F32(data) => Tensor::from_slice(&data[start..end], layout.shape(), &Device::Cpu)?,
            CpuStorage::F64(data) => Tensor::from_slice(&data[start..end], layout.shape(), &Device::Cpu)?,
            _ => candle_core::bail!("the linear layer takes F32 or F64"),
        };
        let mut out = self.0.times_weight_t(&input)?;
        if let Some(bias) = &self.0.bias {
            out = out.broadcast_add(bias)?;
        }
        let out = out.contiguous()?;
        let (result, out_layout) = out.storage_and_layout();
        let Storage::Cpu(result) = &*result else {
            candle_core::bail!("the linear layer runs on the CPU");
        };
        debug_assert_eq!(out_layout.start_offset(), 0);
        Ok((result.clone(), Shape::from_dims(&[rows, self.0.weight.dim(0)?])))
    }

    fn bwd(&self, _arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        Ok(Some(self.0.times_weight(grad)?))
    }
}

/// Which atoms lie within the cutoff of each atom: one row per atom, padded
/// with [`NO_NEIGHBOUR`] to the longest row. Everything pairwise in the
/// network runs over these rows, so the work grows with the molecule rather
/// than with its square: a 5 Å sphere holds some forty atoms however big
/// the molecule is.
struct Neighbours {
    list: Arc<Vec<u32>>,
    width: usize,
}

const NO_NEIGHBOUR: u32 = u32::MAX;

impl Neighbours {
    fn within(positions: &[[f64; 3]], cutoff: f64) -> Self {
        let n = positions.len();
        let mut rows: Vec<Vec<u32>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in i + 1..n {
                let d2 = (0..3).map(|k| (positions[i][k] - positions[j][k]).powi(2)).sum::<f64>();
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
        Self {
            list: Arc::new(list),
            width,
        }
    }
}

/// The pair environment as one op: for every atom and each of its
/// neighbours, the distance expanded in Gaussians under the cosine cutoff,
/// and the same times the unit vector of the pair, `(n, width, radial, 4)`.
///
/// Written out by hand rather than from tensor ops, because `candle` keeps
/// a gradient accumulator for every node of its graph and this is where the
/// largest nodes were: a dozen of them, each `n² × 64` wide, zero-filled
/// and added into on every backward pass. One op has one. The arithmetic
/// is in double precision whatever the network runs in; the answer is
/// rounded on the way out.
struct Environment {
    cutoff: f64,
    eta: f64,
    shifts: Vec<f64>,
    neighbours: Arc<Vec<u32>>,
    width: usize,
}

impl Environment {
    /// Distance, unit vector and cutoff value of a pair, or `None` when the
    /// pair contributes nothing: padding, or beyond the cutoff.
    fn pair(&self, x: &[f64], i: usize, j: u32) -> Option<(f64, [f64; 3], f64)> {
        if j == NO_NEIGHBOUR {
            return None;
        }
        let j = j as usize;
        let r = [x[3 * j] - x[3 * i], x[3 * j + 1] - x[3 * i + 1], x[3 * j + 2] - x[3 * i + 2]];
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        if d >= self.cutoff {
            return None;
        }
        let u = [r[0] / d, r[1] / d, r[2] / d];
        let fc = 0.5 * ((std::f64::consts::PI * d.max(1e-6) / self.cutoff).cos() + 1.0);
        Some((d, u, fc))
    }

    fn forward(&self, x: &[f64], n: usize) -> Vec<f64> {
        let (s, w) = (self.shifts.len(), self.width);
        let mut out = vec![0.0; n * w * s * 4];
        for i in 0..n {
            for m in 0..w {
                let Some((d, u, fc)) = self.pair(x, i, self.neighbours[i * w + m]) else { continue };
                for (k, shift) in self.shifts.iter().enumerate() {
                    let g = (-self.eta * (d - shift) * (d - shift)).exp() * fc;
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
    fn backward(&self, x: &[f64], n: usize, grad: &[f64]) -> Vec<f64> {
        let (s, w) = (self.shifts.len(), self.width);
        let mut gx = vec![0.0; 3 * n];
        for i in 0..n {
            for m in 0..w {
                let j = self.neighbours[i * w + m];
                let Some((d, u, fc)) = self.pair(x, i, j) else { continue };
                let j = j as usize;
                let dfc = -0.5 * (std::f64::consts::PI / self.cutoff)
                    * (std::f64::consts::PI * d / self.cutoff).sin();
                let mut dl_dd = 0.0;
                let mut dl_du = [0.0; 3];
                for (k, shift) in self.shifts.iter().enumerate() {
                    let e = (-self.eta * (d - shift) * (d - shift)).exp();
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

impl CustomOp1 for Environment {
    fn name(&self) -> &'static str {
        "aimnet2-environment"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("the coordinates must be contiguous");
        };
        let (n, _) = layout.shape().dims2()?;
        let shape = Shape::from_dims(&[n, self.width, self.shifts.len(), 4]);
        match storage {
            CpuStorage::F32(data) => {
                let x: Vec<f64> = data[start..end].iter().map(|v| *v as f64).collect();
                let out = self.forward(&x, n).into_iter().map(|v| v as f32).collect();
                Ok((CpuStorage::F32(out), shape))
            }
            CpuStorage::F64(data) => Ok((CpuStorage::F64(self.forward(&data[start..end], n)), shape)),
            _ => candle_core::bail!("the coordinates must be F32 or F64"),
        }
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let n = arg.dim(0)?;
        let x = arg.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
        let g = grad.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
        let gx = self.backward(&x, n, &g);
        Ok(Some(Tensor::from_slice(&gx, (n, 3), arg.device())?.to_dtype(arg.dtype())?))
    }
}

/// The sum over neighbours at the heart of each pass:
/// `out[i, g, d, a] = Σ_m features[nb[i, m], a, g] · env[i, m, g, d]`,
/// with `features` `(n, a, radial)` and `env` from [`Environment`].
///
/// One op again, for the same reason as the environment, and because the
/// neighbour list makes it a gather that no matmul expresses well: the
/// contraction runs over forty neighbours, separately for each atom and
/// each radial channel. Inside, the feature channels are the fast index,
/// so each `(atom, neighbour, radial)` is four fused multiply-adds over a
/// sixteen-wide row; `pulp` runs them on whatever vector unit the CPU
/// has. The output keeps that layout, `(n, radial, 4, a)`.
struct Convolution {
    neighbours: Arc<Vec<u32>>,
    width: usize,
}

/// What the scalar loops need of a number.
trait Scalar: Copy + Default + std::ops::Mul<Output = Self> + std::ops::AddAssign {}
impl Scalar for f32 {}
impl Scalar for f64 {}

/// `(n, a, s)` to `(n, s, a)`, and back with the roles swapped.
fn swap_last_two<T: Copy + Default>(x: &[T], n: usize, a: usize, s: usize) -> Vec<T> {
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

impl Convolution {
    /// The scalar loops, for double precision: `features` as `(n, s, a)`.
    fn forward_scalar<T: Scalar>(&self, features: &[T], env: &[T], n: usize, a: usize, s: usize) -> Vec<T> {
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

    fn backward_scalar<T: Scalar>(&self, features: &[T], env: &[T], grad: &[T], n: usize, a: usize, s: usize) -> (Vec<T>, Vec<T>) {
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
    op: &'a Convolution,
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
        let Self { op, features, env, n, s, out } = self;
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
    op: &'a Convolution,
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
        let Self { op, features, env, grad, n, s, d_features, d_env } = self;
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

impl Convolution {
    fn forward_f32(&self, features: &[f32], env: &[f32], n: usize, a: usize, s: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; n * s * 4 * a];
        match a {
            16 => pulp::Arch::new().dispatch(ConvolutionForward::<16> { op: self, features, env, n, s, out: &mut out }),
            2 => pulp::Arch::new().dispatch(ConvolutionForward::<2> { op: self, features, env, n, s, out: &mut out }),
            1 => pulp::Arch::new().dispatch(ConvolutionForward::<1> { op: self, features, env, n, s, out: &mut out }),
            _ => out = self.forward_scalar(features, env, n, a, s),
        }
        out
    }

    fn backward_f32(&self, features: &[f32], env: &[f32], grad: &[f32], n: usize, a: usize, s: usize) -> (Vec<f32>, Vec<f32>) {
        let mut d_features = vec![0.0f32; n * s * a];
        let mut d_env = vec![0.0f32; env.len()];
        match a {
            16 => pulp::Arch::new().dispatch(ConvolutionBackward::<16> { op: self, features, env, grad, n, s, d_features: &mut d_features, d_env: &mut d_env }),
            2 => pulp::Arch::new().dispatch(ConvolutionBackward::<2> { op: self, features, env, grad, n, s, d_features: &mut d_features, d_env: &mut d_env }),
            1 => pulp::Arch::new().dispatch(ConvolutionBackward::<1> { op: self, features, env, grad, n, s, d_features: &mut d_features, d_env: &mut d_env }),
            _ => return self.backward_scalar(features, env, grad, n, a, s),
        }
        (d_features, d_env)
    }
}

impl CustomOp2 for Convolution {
    fn name(&self) -> &'static str {
        "aimnet2-convolution"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (Some((f0, f1)), Some((e0, e1))) = (l1.contiguous_offsets(), l2.contiguous_offsets()) else {
            candle_core::bail!("the convolution's inputs must be contiguous");
        };
        let (n, a, s) = l1.shape().dims3()?;
        let shape = Shape::from_dims(&[n, s, 4, a]);
        match (s1, s2) {
            (CpuStorage::F32(f), CpuStorage::F32(e)) => {
                let features = swap_last_two(&f[f0..f1], n, a, s);
                Ok((CpuStorage::F32(self.forward_f32(&features, &e[e0..e1], n, a, s)), shape))
            }
            (CpuStorage::F64(f), CpuStorage::F64(e)) => {
                let features = swap_last_two(&f[f0..f1], n, a, s);
                Ok((CpuStorage::F64(self.forward_scalar(&features, &e[e0..e1], n, a, s)), shape))
            }
            _ => candle_core::bail!("the convolution takes F32 or F64, the same for both inputs"),
        }
    }

    fn bwd(&self, features: &Tensor, env: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let (n, a, s) = features.dims3()?;
        let dev = features.device();
        let (df, de) = match features.dtype() {
            DType::F32 => {
                let f = swap_last_two(&features.flatten_all()?.to_vec1::<f32>()?, n, a, s);
                let e = env.flatten_all()?.to_vec1::<f32>()?;
                let g = grad.flatten_all()?.to_vec1::<f32>()?;
                let (df, de) = self.backward_f32(&f, &e, &g, n, a, s);
                (Tensor::from_vec(swap_last_two(&df, n, s, a), features.shape(), dev)?, Tensor::from_vec(de, env.shape(), dev)?)
            }
            _ => {
                let f = swap_last_two(&features.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?, n, a, s);
                let e = env.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
                let g = grad.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
                let (df, de) = self.backward_scalar(&f, &e, &g, n, a, s);
                (Tensor::from_vec(swap_last_two(&df, n, s, a), features.shape(), dev)?, Tensor::from_vec(de, env.shape(), dev)?)
            }
        };
        Ok((Some(df), Some(de)))
    }
}

/// The Coulomb energy of the predicted charges beyond the short-range part
/// the network has already learnt, in eV: every pair, weighted by one minus
/// the model's envelope. One op over all pairs, with gradients for the
/// charges, which the network predicts from the geometry, and for the
/// positions.
struct Coulomb {
    cutoff: f64,
    exp_envelope: bool,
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
            let fc = (-1.0 / one_minus).exp() / 0.36787944117144233;
            let dfc = if d / self.cutoff < 1.0 - 1e-6 { fc * (-2.0 * x / (one_minus * one_minus)) / self.cutoff } else { 0.0 };
            (fc, dfc)
        } else if d < self.cutoff {
            let arg = std::f64::consts::PI * d.max(1e-6) / self.cutoff;
            (0.5 * (arg.cos() + 1.0), -0.5 * (std::f64::consts::PI / self.cutoff) * arg.sin())
        } else {
            (0.0, 0.0)
        }
    }

    /// Energy in eV; the gradients in eV per charge and eV/Å are added into
    /// `gradients` when given.
    fn compute(&self, q: &[f64], x: &[f64], mut gradients: Option<(&mut [f64], &mut [f64])>) -> f64 {
        let n = q.len();
        let factor = HARTREE_EV * BOHR_RADIUS_ANGSTROM;
        let mut energy = 0.0;
        for i in 0..n {
            for j in i + 1..n {
                let r = [x[3 * j] - x[3 * i], x[3 * j + 1] - x[3 * i + 1], x[3 * j + 2] - x[3 * i + 2]];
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

impl CustomOp2 for Coulomb {
    fn name(&self) -> &'static str {
        "aimnet2-coulomb"
    }

    fn cpu_fwd(&self, s1: &CpuStorage, l1: &Layout, s2: &CpuStorage, l2: &Layout) -> Result<(CpuStorage, Shape)> {
        let (Some((q0, q1)), Some((x0, x1))) = (l1.contiguous_offsets(), l2.contiguous_offsets()) else {
            candle_core::bail!("the Coulomb op's inputs must be contiguous");
        };
        let (CpuStorage::F64(q), CpuStorage::F64(x)) = (s1, s2) else {
            candle_core::bail!("the Coulomb op takes F64 charges and coordinates");
        };
        let energy = self.compute(&q[q0..q1], &x[x0..x1], None);
        Ok((CpuStorage::F64(vec![energy]), Shape::from_dims(&[])))
    }

    fn bwd(&self, charges: &Tensor, coord: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let n = charges.dim(0)?;
        let q = charges.flatten_all()?.to_vec1::<f64>()?;
        let x = coord.flatten_all()?.to_vec1::<f64>()?;
        let scale = grad.to_dtype(DType::F64)?.to_scalar::<f64>()?;
        let mut dq = vec![0.0; n];
        let mut dx = vec![0.0; 3 * n];
        self.compute(&q, &x, Some((&mut dq, &mut dx)));
        dq.iter_mut().chain(dx.iter_mut()).for_each(|g| *g *= scale);
        Ok((
            Some(Tensor::from_vec(dq, n, coord.device())?),
            Some(Tensor::from_vec(dx, (n, 3), coord.device())?),
        ))
    }
}

/// `e^x` on one register: Cephes' range reduction and degree-six
/// polynomial, about 1e-7 relative. The integer part of `x·log2 e` is
/// rounded by adding `1.5·2²³`, which leaves it in the mantissa bits, and
/// goes into the exponent field from there; no conversion instruction is
/// needed, so every pulp backend has it.
#[inline(always)]
fn exp_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    let x = simd.min_f32s(simd.max_f32s(x, simd.splat_f32s(-87.0)), simd.splat_f32s(88.0));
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
    let bits = simd.sub_u32s(simd.transmute_u32s_f32s(shifted), simd.transmute_u32s_f32s(magic));
    let one = simd.transmute_u32s_f32s(simd.splat_f32s(1.0));
    let scale = simd.transmute_f32s_u32s(simd.add_u32s(simd.wrapping_dyn_shl_u32s(bits, simd.splat_u32s(23)), one));
    simd.mul_f32s(p, scale)
}

/// `erf(x)` on one register: Abramowitz and Stegun 7.1.26, within 1.5e-7
/// everywhere, which is single precision's own resolution near one.
#[inline(always)]
fn erf_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    let sign = simd.and_f32s(x, simd.splat_f32s(-0.0));
    let x = simd.abs_f32s(x);
    let t = simd.div_f32s(simd.splat_f32s(1.0), simd.mul_add_f32s(x, simd.splat_f32s(0.327_591_1), simd.splat_f32s(1.0)));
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
    let phi = simd.mul_add_f32s(erf_f32s(simd, simd.mul_f32s(x, simd.splat_f32s(std::f32::consts::FRAC_1_SQRT_2))), simd.splat_f32s(0.5), simd.splat_f32s(0.5));
    simd.mul_f32s(x, phi)
}

/// Its derivative, `½ (1 + erf(x/√2)) + x φ(x)`.
#[inline(always)]
fn gelu_derivative_f32s<S: pulp::Simd>(simd: S, x: S::f32s) -> S::f32s {
    let phi = simd.mul_add_f32s(erf_f32s(simd, simd.mul_f32s(x, simd.splat_f32s(std::f32::consts::FRAC_1_SQRT_2))), simd.splat_f32s(0.5), simd.splat_f32s(0.5));
    let density = exp_f32s(simd, simd.mul_f32s(simd.mul_f32s(x, x), simd.splat_f32s(-0.5)));
    simd.mul_add_f32s(simd.mul_f32s(x, density), simd.splat_f32s(0.398_942_3), phi)
}

/// GELU over a slice, or its derivative times `grad`, on whatever vector
/// unit the CPU has; the leftover lanes run the same code on pulp's scalar
/// backend.
struct GeluKernel<'a> {
    x: &'a [f32],
    grad: Option<&'a [f32]>,
    out: &'a mut [f32],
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

/// The exact GELU as one op with vectorised `erf` and `exp`. `candle`'s own
/// goes through `libm` one element at a time, forward and again backward,
/// and was a tenth of an evaluation.
struct Gelu;

impl CustomOp1 for Gelu {
    fn name(&self) -> &'static str {
        "aimnet2-gelu"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("GELU's input must be contiguous");
        };
        let CpuStorage::F32(data) = storage else {
            candle_core::bail!("the vectorised GELU takes F32");
        };
        let x = &data[start..end];
        let mut out = vec![0.0f32; x.len()];
        pulp::Arch::new().dispatch(GeluKernel { x, grad: None, out: &mut out });
        Ok((CpuStorage::F32(out), layout.shape().clone()))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let x = arg.flatten_all()?.to_vec1::<f32>()?;
        let g = grad.flatten_all()?.to_vec1::<f32>()?;
        let mut out = vec![0.0f32; x.len()];
        pulp::Arch::new().dispatch(GeluKernel { x: &x, grad: Some(&g), out: &mut out });
        Ok(Some(Tensor::from_vec(out, arg.shape(), arg.device())?))
    }
}

/// A multilayer perceptron with GELU between the layers, and after the last
/// one unless the model says otherwise.
struct Mlp {
    layers: Vec<Linear>,
    last_linear: bool,
}

impl Mlp {
    /// Reads `prefix.0`, `prefix.2`, ... until a layer is missing: the
    /// reference stores the activations at the odd indices of a `Sequential`.
    fn load(weights: &HashMap<String, Tensor>, prefix: &str, last_linear: bool) -> Result<Self> {
        let mut layers = Vec::new();
        let mut index = 0;
        while let Some(weight) = weights.get(&format!("{prefix}.{index}.weight")) {
            let bias = weights.get(&format!("{prefix}.{index}.bias")).cloned();
            layers.push(Linear::new(weight.clone(), bias)?);
            index += 2;
        }
        if layers.is_empty() {
            candle_core::bail!("no layers found under {prefix:?} in the AIMNet2 weights");
        }
        Ok(Self {
            layers,
            last_linear,
        })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        let mut x = input.clone();
        let count = self.layers.len();
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(&x)?;
            if !(self.last_linear && i + 1 == count) {
                // Double precision is the slow, exact mode: it keeps the
                // exact erf.
                x = if x.dtype() == DType::F32 { x.apply_op1(Gelu)? } else { x.gelu_erf()? };
            }
        }
        Ok(x)
    }
}

/// The DFT-D3 reference tables, flattened: `rcov` and `r4r2` by atomic
/// number, the C6 references and their coordination numbers by element pair
/// then reference pair.
struct D3Tables {
    elements: usize,
    refs: usize,
    rcov: Vec<f64>,
    r4r2: Vec<f64>,
    c6: Vec<f64>,
    cn_ref: Vec<f64>,
}

/// The two-body D3(BJ) energy of one molecule as one op, with its gradient
/// written out: the direct term through the damping and the switch, and the
/// term through the coordination numbers, which every C6 depends on. In the
/// reference's form: Gaussian interpolation between the tabulated C6
/// references, and the pair energy switched off smoothly between 12 and
/// 15 Å. Positions in Bohr and energies in Hartree inside; the op converts
/// at its edges.
struct Dispersion {
    tables: Arc<D3Tables>,
    params: D3Params,
    numbers: Vec<u8>,
}

impl Dispersion {
    /// Distance and unit vector of a pair within the cutoff.
    fn pair(x: &[f64], i: usize, j: usize, cutoff: f64) -> Option<(f64, [f64; 3])> {
        let r = [x[3 * j] - x[3 * i], x[3 * j + 1] - x[3 * i + 1], x[3 * j + 2] - x[3 * i + 2]];
        let d = (r[0] * r[0] + r[1] * r[1] + r[2] * r[2]).sqrt();
        if d >= cutoff || d < 1e-12 {
            return None;
        }
        Some((d, [r[0] / d, r[1] / d, r[2] / d]))
    }

    /// The counting function of a pair and its derivative in the distance.
    fn counting(d: f64, rcov: f64) -> (f64, f64) {
        let f = 1.0 / (1.0 + (-D3_K1 * (rcov / d - 1.0)).exp());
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
                let (mut w, mut z, mut w_i, mut w_j, mut z_i, mut z_j) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
                for p in 0..refs {
                    for q in 0..refs {
                        let exponent = exponents[p * refs + q] - peak;
                        if exponent < -20.0 {
                            continue;
                        }
                        let c6 = t.c6[row_ij + p * refs + q];
                        let di = cn[i] - t.cn_ref[row_ij + p * refs + q];
                        let dj = cn[j] - t.cn_ref[row_ji + q * refs + p];
                        let l = exponent.exp();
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
                    let ddamping = -6.0 * s6 * d2 * d2 * d / (den6 * den6) - 8.0 * s8 * r4r2 * d6 * d / (den8 * den8);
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

    fn bohr(arg: &[f64]) -> Vec<f64> {
        arg.iter().map(|v| v / BOHR_RADIUS_ANGSTROM).collect()
    }
}

impl CustomOp1 for Dispersion {
    fn name(&self) -> &'static str {
        "aimnet2-dispersion"
    }

    fn cpu_fwd(&self, storage: &CpuStorage, layout: &Layout) -> Result<(CpuStorage, Shape)> {
        let Some((start, end)) = layout.contiguous_offsets() else {
            candle_core::bail!("the coordinates must be contiguous");
        };
        let CpuStorage::F64(data) = storage else {
            candle_core::bail!("the dispersion op takes F64 coordinates");
        };
        let energy = self.compute(&Self::bohr(&data[start..end]), None) * HARTREE_EV;
        Ok((CpuStorage::F64(vec![energy]), Shape::from_dims(&[])))
    }

    fn bwd(&self, arg: &Tensor, _res: &Tensor, grad: &Tensor) -> Result<Option<Tensor>> {
        let n = arg.dim(0)?;
        let x = Self::bohr(&arg.flatten_all()?.to_vec1::<f64>()?);
        let scale = grad.to_dtype(DType::F64)?.to_scalar::<f64>()? * HARTREE_EV / BOHR_RADIUS_ANGSTROM;
        let mut gradient = vec![0.0; 3 * n];
        self.compute(&x, Some(&mut gradient));
        for g in &mut gradient {
            *g *= scale;
        }
        Ok(Some(Tensor::from_vec(gradient, (n, 3), arg.device())?))
    }
}

/// A loaded AIMNet2 model: the network weights and the D3 reference tables.
pub struct Aimnet2 {
    device: Device,
    /// The precision the network runs in: `F32`, as trained, unless
    /// [`Self::precision`] asked for `F64`.
    dtype: DType,
    /// Radial cutoff in Å, and the Gaussian basis the distances expand in.
    cutoff: f64,
    eta: f64,
    shifts: Vec<f64>,
    /// One feature vector per element, indexed by atomic number.
    element_features: Tensor,
    /// The learned mixing of the vector part of the environment, for the
    /// feature channels and for the charge channels.
    mixing_a: Tensor,
    mixing_q: Tensor,
    passes: Vec<Mlp>,
    energy_mlp: Mlp,
    /// One energy offset per element, indexed by atomic number.
    atomic_shift: Tensor,
    /// The short-range Coulomb cutoff in Å, and whether its envelope is the
    /// mollifier (`true`) or the cosine.
    coulomb_cutoff: f64,
    coulomb_exp_envelope: bool,
    /// One channel for a closed-shell model, two (alpha and beta) for NSE.
    channels: usize,
    features: usize,
    radial: usize,
    combinations: usize,
    species: Vec<u8>,
    /// False for the rxn model, which was trained on neutral molecules only.
    supports_charged_systems: bool,
    d3: D3Params,
    d3_tables: Arc<D3Tables>,
}

fn scalar(weights: &HashMap<String, Tensor>, key: &str) -> Result<f64> {
    weights
        .get(key)
        .ok_or_else(|| candle_core::Error::Msg(format!("{key:?} missing from the AIMNet2 weights")))?
        .to_dtype(DType::F64)?
        .flatten_all()?
        .to_vec1::<f64>()?
        .first()
        .copied()
        .ok_or_else(|| candle_core::Error::Msg(format!("{key:?} is empty")))
}

fn tensor(weights: &HashMap<String, Tensor>, key: &str) -> Result<Tensor> {
    weights
        .get(key)
        .cloned()
        .ok_or_else(|| candle_core::Error::Msg(format!("{key:?} missing from the AIMNet2 weights")))
}

impl Aimnet2 {
    /// The directory the weights are looked for: `$OXIDANE_AIMNET2_DIR`, or
    /// `~/.cache/oxidane/aimnet2`.
    pub fn default_dir() -> Option<PathBuf> {
        if let Some(dir) = std::env::var_os("OXIDANE_AIMNET2_DIR") {
            return Some(PathBuf::from(dir));
        }
        let home = std::env::var_os("HOME")?;
        Some(PathBuf::from(home).join(".cache").join("oxidane").join("aimnet2"))
    }

    /// Loads a model by the name the Python package uses, `aimnet2`,
    /// `aimnet2-nse` or `aimnet2-rxn`, from [`Self::default_dir`].
    ///
    /// `aimnet2-rxn` is the reactive-chemistry model for transition states
    /// and reaction paths: H, C, N and O only, and neutral molecules only.
    /// Its energies are on a different scale from the other two models, so
    /// energies from different models must not be compared.
    pub fn load_named(name: &str, device: &Device) -> Result<Self> {
        let file = match name {
            "aimnet2" | "aimnet2-wb97m" | "aimnet2-wb97m-d3" => "aimnet2_wb97m_d3_0",
            "aimnet2-nse" => "aimnet2nse_wb97m_0",
            "aimnet2-rxn" => "aimnet2_rxn_0",
            other => {
                candle_core::bail!("unknown AIMNet2 model {other:?}; use aimnet2, aimnet2-nse or aimnet2-rxn")
            }
        };
        let dir = Self::default_dir().ok_or_else(|| {
            candle_core::Error::Msg("set OXIDANE_AIMNET2_DIR or HOME to find the AIMNet2 weights".into())
        })?;
        Self::load(
            dir.join(format!("{file}.safetensors")),
            dir.join("dftd3.safetensors"),
            device,
        )
    }

    /// Loads a model from the files `scripts/export_aimnet2.py` writes.
    pub fn load<P: AsRef<Path>, Q: AsRef<Path>>(weights: P, dftd3: Q, device: &Device) -> Result<Self> {
        let w = candle_core::safetensors::load(weights, device)?;
        let d3 = candle_core::safetensors::load(dftd3, device)?;

        let mixing_a = tensor(&w, "conv_a.agh")?;
        let mixing_q = tensor(&w, "conv_q.agh")?;
        let (features, radial, combinations) = mixing_a.dims3()?;
        let channels = mixing_q.dim(0)?;
        if channels != 1 && channels != 2 {
            candle_core::bail!("AIMNet2 weights have {channels} charge channels; expected 1 or 2");
        }

        let mut passes = Vec::new();
        while w.contains_key(&format!("mlps.{}.0.weight", passes.len())) {
            // The first pass ends in a linear layer; the others in GELU.
            let last_linear = passes.is_empty();
            passes.push(Mlp::load(&w, &format!("mlps.{}", passes.len()), last_linear)?);
        }
        if passes.len() < 2 {
            candle_core::bail!("AIMNet2 weights hold {} passes; expected at least 2", passes.len());
        }

        let d3_values = tensor(&w, "meta.d3")?.to_dtype(DType::F64)?.to_vec1::<f64>()?;
        let [s6, s8, a1, a2] = d3_values[..] else {
            candle_core::bail!("meta.d3 should hold s6, s8, a1, a2");
        };
        let species = tensor(&w, "meta.implemented_species")?
            .to_dtype(DType::F64)?
            .to_vec1::<f64>()?
            .into_iter()
            .map(|z| z as u8)
            .collect();

        // Files exported before the rxn model existed lack the flag; every
        // model they can hold handles charged systems.
        let charged_key = "meta.supports_charged_systems";
        let supports_charged_systems = !w.contains_key(charged_key) || scalar(&w, charged_key)? != 0.0;

        let c6 = tensor(&d3, "c6ab")?.to_dtype(DType::F64)?;
        let (elements, _, refs, _) = c6.dims4()?;
        let column = |key: &str| -> Result<Vec<f64>> {
            tensor(&d3, key)?.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()
        };
        let d3_tables = Arc::new(D3Tables {
            elements,
            refs,
            rcov: column("rcov")?,
            r4r2: column("r4r2")?,
            c6: c6.flatten_all()?.to_vec1::<f64>()?,
            cn_ref: column("cn_ref")?,
        });

        Ok(Self {
            device: device.clone(),
            dtype: DType::F32,
            cutoff: scalar(&w, "aev.rc_s")?,
            eta: scalar(&w, "aev.eta_s")?,
            shifts: tensor(&w, "aev.shifts_s")?.to_dtype(DType::F64)?.to_vec1::<f64>()?,
            element_features: tensor(&w, "afv.weight")?,
            mixing_a,
            mixing_q,
            passes,
            energy_mlp: Mlp::load(&w, "outputs.energy_mlp.mlp", true)?,
            atomic_shift: tensor(&w, "outputs.atomic_shift.shifts.weight")?.flatten_all()?,
            coulomb_cutoff: scalar(&w, "outputs.srcoulomb.rc")?,
            coulomb_exp_envelope: scalar(&w, "meta.coulomb_sr_envelope_exp")? != 0.0,
            channels,
            features,
            radial,
            combinations,
            species,
            supports_charged_systems,
            d3: D3Params { s6, s8, a1, a2 },
            d3_tables,
        })
    }

    /// Runs the network in another precision. `F64` costs about twice the
    /// time and gives an energy smooth to machine precision, which a finite
    /// difference or a tight minimisation wants; `F32` is what the model was
    /// trained in and what the Python reference computes.
    pub fn precision(mut self, dtype: DType) -> Result<Self> {
        if dtype != DType::F32 && dtype != DType::F64 {
            candle_core::bail!("AIMNet2 runs in F32 or F64, not {dtype:?}");
        }
        let convert = |mlp: &mut Mlp| -> Result<()> {
            for layer in &mut mlp.layers {
                *layer = layer.to_dtype(dtype)?;
            }
            Ok(())
        };
        for pass in &mut self.passes {
            convert(pass)?;
        }
        convert(&mut self.energy_mlp)?;
        self.element_features = self.element_features.to_dtype(dtype)?;
        self.mixing_a = self.mixing_a.to_dtype(dtype)?;
        self.mixing_q = self.mixing_q.to_dtype(dtype)?;
        self.atomic_shift = self.atomic_shift.to_dtype(dtype)?;
        self.dtype = dtype;
        Ok(self)
    }

    /// The elements the model was trained on, as atomic numbers.
    pub fn species(&self) -> &[u8] {
        &self.species
    }

    /// Whether the model can handle an element.
    pub fn supports(&self, atomic_number: u8) -> bool {
        self.species.contains(&atomic_number)
    }

    /// Whether the model accepts a nonzero total charge. The rxn model does
    /// not.
    pub fn supports_charged_systems(&self) -> bool {
        self.supports_charged_systems
    }

    /// Whether this is the NSE model, which takes a spin multiplicity.
    pub fn has_spin(&self) -> bool {
        self.channels == 2
    }

    /// The D3 damping parameters this model ships with.
    pub fn d3_params(&self) -> D3Params {
        self.d3
    }

    /// Energy, forces and charges of one molecule. Positions in Å, `charge`
    /// the total charge and `multiplicity` 2S+1, which a closed-shell model
    /// ignores.
    pub fn evaluate(
        &self,
        numbers: &[u8],
        positions: &[[f64; 3]],
        charge: f64,
        multiplicity: f64,
    ) -> Result<Evaluation> {
        let n = numbers.len();
        if n != positions.len() {
            candle_core::bail!("{n} atomic numbers but {} positions", positions.len());
        }
        if n == 0 {
            candle_core::bail!("AIMNet2 needs at least one atom");
        }
        if let Some(z) = numbers.iter().find(|z| !self.supports(**z)) {
            candle_core::bail!("element {z} is not among the model's species {:?}", self.species);
        }
        if charge != 0.0 && !self.supports_charged_systems {
            candle_core::bail!("this model handles neutral molecules only, not a total charge of {charge}");
        }

        let dev = &self.device;
        let index = Tensor::new(numbers.iter().map(|&z| z as u32).collect::<Vec<_>>().as_slice(), dev)?;
        let flat: Vec<f64> = positions.iter().flat_map(|p| p.iter().copied()).collect();
        let coord = Var::from_slice(&flat, (n, 3), dev)?;
        let coord64 = coord.as_tensor();
        let coord32 = coord64.to_dtype(self.dtype)?;
        let neighbours = Neighbours::within(positions, self.cutoff);
        let environment = coord32.contiguous()?.apply_op1(Environment {
            cutoff: self.cutoff,
            eta: self.eta,
            shifts: self.shifts.clone(),
            neighbours: neighbours.list.clone(),
            width: neighbours.width,
        })?;

        let (aim, charges) = self.message_passing(&index, &environment, &neighbours, charge, multiplicity)?;

        let per_atom = self.energy_mlp.forward(&aim)?.squeeze(1)?;
        let shift = self.atomic_shift.index_select(&index, 0)?;
        // Summed in double precision: a dozen numbers near -500 eV lose
        // 1e-4 eV in single, which a path method would see as noise.
        let network = (per_atom + shift)?.to_dtype(DType::F64)?.sum_all()?;

        let total_charge = charges.sum(1)?.to_dtype(DType::F64)?.contiguous()?;
        let coulomb = total_charge.apply_op2(
            &coord64.contiguous()?,
            Coulomb {
                cutoff: self.coulomb_cutoff,
                exp_envelope: self.coulomb_exp_envelope,
            },
        )?;
        let dispersion = coord64.contiguous()?.apply_op1(Dispersion {
            tables: self.d3_tables.clone(),
            params: self.d3,
            numbers: numbers.to_vec(),
        })?;

        let energy = ((&network + &coulomb)? + &dispersion)?;
        let gradients = energy.backward()?;
        let gradient = gradients
            .get(coord64)
            .ok_or_else(|| candle_core::Error::Msg("no gradient reached the coordinates".into()))?
            .to_vec2::<f64>()?;

        let spin_charges = if self.channels == 2 {
            let spin = (charges.narrow(1, 0, 1)? - charges.narrow(1, 1, 1)?)?;
            Some(spin.flatten_all()?.to_dtype(DType::F64)?.to_vec1::<f64>()?)
        } else {
            None
        };

        Ok(Evaluation {
            energy: energy.to_scalar::<f64>()?,
            forces: gradient.iter().map(|g| [-g[0], -g[1], -g[2]]).collect(),
            charges: total_charge.to_vec1::<f64>()?,
            spin_charges,
            network_energy: network.to_scalar::<f64>()?,
            coulomb_energy: coulomb.to_scalar::<f64>()?,
            dispersion_energy: dispersion.to_scalar::<f64>()?,
        })
    }

    /// Binds species, charge and multiplicity so the model can serve as an
    /// [`Energy`] for the minimiser.
    pub fn system(&self, numbers: Vec<u8>, charge: f64, multiplicity: f64) -> Aimnet2System<'_> {
        Aimnet2System {
            model: self,
            numbers,
            charge,
            multiplicity,
        }
    }

    /// The three passes of the network: each one reads every atom's features
    /// together with a convolution over its neighbours, and the first two
    /// also predict charges, which are rescaled so they add up to the total.
    fn message_passing(
        &self,
        index: &Tensor,
        environment: &Tensor,
        neighbours: &Neighbours,
        charge: f64,
        multiplicity: f64,
    ) -> Result<(Tensor, Tensor)> {
        let n = index.dim(0)?;
        let convolution = || Convolution {
            neighbours: neighbours.list.clone(),
            width: neighbours.width,
        };
        let mut features = self
            .element_features
            .index_select(index, 0)?
            .reshape((n, self.features, self.radial))?;

        // The NSE model splits the charge into alpha and beta electrons, and
        // the multiplicity sets their difference.
        let totals: Vec<f64> = if self.channels == 2 {
            let unpaired = 0.5 * (multiplicity - 1.0);
            vec![0.5 * charge + unpaired, 0.5 * charge - unpaired]
        } else {
            vec![charge]
        };
        let totals = Tensor::new(totals.as_slice(), &self.device)?.to_dtype(self.dtype)?;

        let mut charges: Option<Tensor> = None;
        let count = self.passes.len();
        for (pass, mlp) in self.passes.iter().enumerate() {
            let mut parts = vec![
                features.reshape((n, self.features * self.radial))?,
                self.finish_convolution(&features.contiguous()?.apply_op2(environment, convolution())?, &self.mixing_a)?,
            ];
            if let Some(q) = &charges {
                parts.push(q.clone());
                // The charges carry no radial channel; they are repeated
                // across it so the same op serves.
                let spread = q.unsqueeze(2)?.broadcast_as((n, self.channels, self.radial))?.contiguous()?;
                parts.push(self.finish_convolution(&spread.apply_op2(environment, convolution())?, &self.mixing_q)?);
            }
            let output = mlp.forward(&Tensor::cat(&parts, 1)?)?;
            if pass + 1 == count {
                return Ok((output, charges.expect("at least two passes")));
            }
            let c = self.channels;
            let width = output.dim(1)?;
            let predicted = output.narrow(1, 0, c)?;
            let weights = output.narrow(1, c, c)?.sqr()?;
            let update = output.narrow(1, 2 * c, width - 2 * c)?;
            let unscaled = match &charges {
                None => predicted,
                Some(q) => (q + predicted)?,
            };
            charges = Some(equilibrate(&unscaled, &weights, &totals)?);
            features = (features + update.reshape((n, self.features, self.radial))?)?;
        }
        unreachable!("the loop returns on the last pass")
    }

    /// Flattens the scalar part of a convolution and squares the vector part
    /// after mixing its radial channels, so the result is rotation-invariant:
    /// `(n, a·s + a·h)` from the op's `(n, s, 4, a)`.
    fn finish_convolution(&self, product: &Tensor, mixing: &Tensor) -> Result<Tensor> {
        let (n, s, _, a) = product.dims4()?;
        let h = self.combinations;
        let scalar = product.narrow(2, 0, 1)?.squeeze(2)?.permute((0, 2, 1))?.contiguous()?.reshape((n, a * s))?;
        let vector = product.narrow(2, 1, 3)?; // (n, s, 3, a)
        let lhs = mixing.permute((0, 2, 1))?.contiguous()?; // (a, h, s)
        let rhs = vector.permute((3, 1, 0, 2))?.contiguous()?.reshape((a, s, n * 3))?;
        let mixed = lhs
            .matmul(&rhs)?
            .reshape((a, h, n, 3))?
            .permute((2, 0, 1, 3))?
            .sqr()?
            .sum(3)?
            .reshape((n, a * h))?;
        Tensor::cat(&[&scalar, &mixed], 1)
    }

}

/// Rescales predicted charges so each channel sums to its total: the
/// deficit is spread in proportion to the per-atom weights the network
/// predicts alongside.
fn equilibrate(charges: &Tensor, weights: &Tensor, totals: &Tensor) -> Result<Tensor> {
    let weight_sum = (weights.sum(0)? + 1e-6)?;
    let deficit = totals.sub(&charges.sum(0)?)?;
    charges.add(&weights.broadcast_div(&weight_sum)?.broadcast_mul(&deficit)?)
}

/// An AIMNet2 model bound to one molecule's species, charge and multiplicity,
/// which is what the minimiser and a path method want: a function of the
/// positions alone.
///
/// Energies are in kcal/mol and gradients in kcal/mol/Å, as the crate's force
/// fields report them. An evaluation that fails, say for an element the
/// model does not know, gives NaN, which stops a line search.
pub struct Aimnet2System<'a> {
    model: &'a Aimnet2,
    numbers: Vec<u8>,
    charge: f64,
    multiplicity: f64,
}

impl Aimnet2System<'_> {
    /// The full result at a geometry, in eV.
    pub fn evaluate(&self, positions: &[Vector3D]) -> Result<Evaluation> {
        let positions: Vec<[f64; 3]> = positions.iter().map(|p| [p.x, p.y, p.z]).collect();
        self.model
            .evaluate(&self.numbers, &positions, self.charge, self.multiplicity)
    }
}

impl Energy for Aimnet2System<'_> {
    fn energy(&self, positions: &[Vector3D]) -> f64 {
        match self.evaluate(positions) {
            Ok(out) => out.energy * ELECTRON_VOLT_KCAL_PER_MOL,
            Err(_) => f64::NAN,
        }
    }

    fn energy_and_gradient(&self, positions: &[Vector3D], gradient: &mut [Vector3D]) -> f64 {
        match self.evaluate(positions) {
            Ok(out) => {
                for (g, f) in gradient.iter_mut().zip(&out.forces) {
                    *g = Vector3D::new(-f[0], -f[1], -f[2]) * ELECTRON_VOLT_KCAL_PER_MOL;
                }
                out.energy * ELECTRON_VOLT_KCAL_PER_MOL
            }
            Err(_) => {
                for g in gradient.iter_mut() {
                    *g = Vector3D::new(f64::NAN, f64::NAN, f64::NAN);
                }
                f64::NAN
            }
        }
    }
}
