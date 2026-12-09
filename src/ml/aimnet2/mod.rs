//! AIMNet2, the neural-network potential, run in this crate.
//!
//! AIMNet2 (Anstine, Zubatyuk and Isayev, *Chem. Sci.* 2025) predicts the
//! energy, forces and atomic charges of a molecule from its geometry, for
//! fourteen elements (H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I), at
//! roughly ωB97M-D3 quality. The NSE variant also takes a spin multiplicity,
//! so radicals and radical cations, the species a mass spectrometer makes,
//! get a sensible answer rather than a closed-shell one. The rxn variant is
//! trained for transition states and reaction paths of neutral H, C, N, O
//! molecules.
//!
//! This is the published model, not a retraining: the weights are the ones
//! the authors ship, converted once to `safetensors` by
//! `scripts/export_aimnet2.py`. What is here is the network, together with
//! the two classical terms the Python calculator adds around it: the full
//! Coulomb energy of the predicted charges (minus the short-range part the
//! network already learnt) and the DFT-D3(BJ) dispersion correction. Forces
//! come from one reverse pass through all three, written out by hand for
//! this fixed architecture, so they are exact derivatives of the energy,
//! charges included. No tensor library is involved.
//!
//! The network runs in single precision, as it was trained and as the
//! reference runs; the Coulomb and dispersion terms, which involve sums of
//! many small numbers, run in double precision, as the reference does.
//! [`Aimnet2::precision`] switches the network to double precision.
//!
//! ```no_run
//! # use oxidane::ml::aimnet2::Aimnet2;
//! let model = Aimnet2::load_named("aimnet2-nse").unwrap();
//! let water = [[0.0, 0.0, 0.1173], [0.0, 0.7572, -0.4692], [0.0, -0.7572, -0.4692]];
//! let out = model.evaluate(&[8, 1, 1], &water, 0.0, 1.0).unwrap();
//! println!("{:.4} eV, O charge {:.3}", out.energy, out.charges[0]);
//! ```

mod gemm;
mod kernels;
mod safetensors;
mod sha256;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use chemistry_consts::ELECTRON_VOLT_KCAL_PER_MOL;
use kernels::{
    Convolution, Coulomb, D3Tables, Dispersion, Environment, Neighbours, Real, swap_last_two,
};
use safetensors::TensorData;

use crate::molecule::minimize::Energy;
use crate::vector::Vector3D;

/// Added to each channel's sum of charge weights before dividing by it, as
/// the reference does, so a molecule whose weights all vanish stays finite.
const WEIGHT_SUM_GUARD: f64 = 1e-6;

/// The largest reference count per element the D3 tables may hold; the
/// published tables have five, and the interpolation keeps its exponents
/// for all reference pairs on the stack.
const MAX_D3_REFERENCES: usize = 8;

/// Where [`Aimnet2::fetch`] downloads the weights from: release assets of
/// the public oxidane repository, written by `scripts/export_aimnet2.py`
/// from the checkpoints the AIMNet2 authors publish (MIT licence). The
/// environment variable `OXIDANE_AIMNET2_URL` names a mirror instead.
pub const WEIGHTS_URL: &str =
    "https://github.com/um-univie/oxidane/releases/download/aimnet2-weights-1";

/// One published weights file: its name, SHA-256 digest and size.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightFile {
    pub file: &'static str,
    /// Lowercase hexadecimal.
    pub sha256: &'static str,
    pub bytes: u64,
}

/// The models [`Aimnet2::load_named`] knows, by the names the Python
/// package uses.
pub const MODEL_NAMES: [&str; 3] = ["aimnet2", "aimnet2-nse", "aimnet2-rxn"];

/// The D3 reference tables every model needs beside its own weights.
pub const DFTD3_WEIGHTS: WeightFile = WeightFile {
    file: "dftd3.safetensors",
    sha256: "9d57f78afb8211326b6119298247ade95185ca0b4db6c37d56d369a9d7337423",
    bytes: 1_806_074,
};

const AIMNET2_WEIGHTS: WeightFile = WeightFile {
    file: "aimnet2_wb97m_d3_0.safetensors",
    sha256: "d52c4ad0fcba1f855e3af3c4435d28bc938fc84fc0aa5355db689ded7f7a1a98",
    bytes: 8_826_164,
};

const AIMNET2_NSE_WEIGHTS: WeightFile = WeightFile {
    file: "aimnet2nse_wb97m_0.safetensors",
    sha256: "13afe104e28235c62e29366f1ae772d3f8a69c6adef8f6fde39368bff6a63f79",
    bytes: 8_951_812,
};

const AIMNET2_RXN_WEIGHTS: WeightFile = WeightFile {
    file: "aimnet2_rxn_0.safetensors",
    sha256: "b6e4b490d8b377b8deb67970f8c4cdb2215a75c16bffa9491e25d036aab5bc58",
    bytes: 8_826_123,
};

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

/// Why a model could not be loaded or a molecule not evaluated.
#[derive(Debug)]
pub enum Aimnet2Error {
    /// A weights file could not be read.
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    /// A weights file was read but does not hold a model this code can run.
    Format(String),
    /// [`Aimnet2::load_named`] was given a name it does not know.
    UnknownModel(String),
    /// Neither `OXIDANE_AIMNET2_DIR` nor `HOME` is set, so there is nowhere
    /// to look for the weights.
    NoWeightsDirectory,
    /// A weights file [`Aimnet2::load_named`] looked for is not there.
    MissingWeights { path: PathBuf },
    /// [`Aimnet2::fetch`] could not download a file, or what it downloaded
    /// is not the published file.
    Download(String),
    /// The molecule handed to [`Aimnet2::evaluate`] is one the model cannot
    /// take.
    Input(String),
}

impl std::fmt::Display for Aimnet2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, source } => write!(f, "could not read {}: {source}", path.display()),
            Self::Format(message) => write!(f, "malformed AIMNet2 weights: {message}"),
            Self::UnknownModel(name) => {
                write!(
                    f,
                    "unknown AIMNet2 model {name:?}; use aimnet2, aimnet2-nse or aimnet2-rxn"
                )
            }
            Self::NoWeightsDirectory => write!(
                f,
                "set OXIDANE_AIMNET2_DIR or HOME to find the AIMNet2 weights"
            ),
            Self::MissingWeights { path } => write!(
                f,
                "{} is missing; Aimnet2::load_or_fetch downloads it from {WEIGHTS_URL}, \
                 and scripts/export_aimnet2.py writes it from the published checkpoints",
                path.display()
            ),
            Self::Download(message) => f.write_str(message),
            Self::Input(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for Aimnet2Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            _ => None,
        }
    }
}

type Result<T> = std::result::Result<T, Aimnet2Error>;

fn format_error(message: impl Into<String>) -> Aimnet2Error {
    Aimnet2Error::Format(message.into())
}

fn input_error(message: impl Into<String>) -> Aimnet2Error {
    Aimnet2Error::Input(message.into())
}

/// The precision the network runs in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// `f32`, as the model was trained and as the reference runs.
    #[default]
    Single,
    /// `f64`: about twice the time, and an energy smooth to machine
    /// precision, which a finite difference or a tight minimisation wants.
    Double,
}

/// A linear layer, `y = x Wᵀ + b`, with the weight kept in both layouts:
/// `(in, out)` for the forward product and `(out, in)` for the backward one.
struct Linear<T> {
    weight: Vec<T>,
    weight_t: Vec<T>,
    bias: Vec<T>,
    inputs: usize,
    outputs: usize,
}

impl<T: Real> Linear<T> {
    fn from_weights(weight: &TensorData, bias: Option<&TensorData>, name: &str) -> Result<Self> {
        let [outputs, inputs] = weight.shape[..] else {
            return Err(format_error(format!("{name}.weight is not a matrix")));
        };
        let bias = match bias {
            Some(b) if b.shape == [outputs] => b.data.iter().map(|&v| T::from_f64(v)).collect(),
            Some(_) => {
                return Err(format_error(format!(
                    "{name}.bias does not match {outputs} outputs"
                )));
            }
            None => vec![T::default(); outputs],
        };
        let weight: Vec<T> = weight.data.iter().map(|&v| T::from_f64(v)).collect();
        Ok(Self {
            weight_t: transpose(&weight, outputs, inputs),
            weight,
            bias,
            inputs,
            outputs,
        })
    }

    fn cast<U: Real>(&self) -> Linear<U> {
        let cast = |v: &[T]| v.iter().map(|x| U::from_f64(x.to_f64())).collect();
        Linear {
            weight: cast(&self.weight),
            weight_t: cast(&self.weight_t),
            bias: cast(&self.bias),
            inputs: self.inputs,
            outputs: self.outputs,
        }
    }

    /// `x Wᵀ + b` for `rows` rows of `x`.
    fn forward(&self, x: &[T], rows: usize) -> Vec<T> {
        let mut out = vec![T::default(); rows * self.outputs];
        T::matmul(x, &self.weight_t, rows, self.inputs, self.outputs, &mut out);
        for row in out.chunks_exact_mut(self.outputs) {
            for (o, &b) in row.iter_mut().zip(&self.bias) {
                *o += b;
            }
        }
        out
    }

    /// `g W`, the gradient for the input.
    fn backward(&self, grad: &[T], rows: usize) -> Vec<T> {
        let mut out = vec![T::default(); rows * self.inputs];
        T::matmul(
            grad,
            &self.weight,
            rows,
            self.outputs,
            self.inputs,
            &mut out,
        );
        out
    }
}

/// `(b, r, c)` to `(b, c, r)`.
fn transpose_last_two<T: Copy + Default>(
    x: &[T],
    batches: usize,
    rows: usize,
    columns: usize,
) -> Vec<T> {
    x.chunks_exact(rows * columns)
        .take(batches)
        .flat_map(|block| transpose(block, rows, columns))
        .collect()
}

fn transpose<T: Copy + Default>(x: &[T], rows: usize, columns: usize) -> Vec<T> {
    let mut out = vec![T::default(); x.len()];
    for r in 0..rows {
        for c in 0..columns {
            out[c * rows + r] = x[r * columns + c];
        }
    }
    out
}

/// A multilayer perceptron with GELU between the layers, and after the last
/// one unless the model says otherwise.
struct Mlp<T> {
    layers: Vec<Linear<T>>,
    last_linear: bool,
}

/// The pre-activations an [`Mlp`] keeps for its backward pass: one per
/// layer that a GELU follows.
type MlpCache<T> = Vec<Option<Vec<T>>>;

impl<T: Real> Mlp<T> {
    /// Reads `prefix.0`, `prefix.2`, ... until a layer is missing: the
    /// reference stores the activations at the odd indices of a `Sequential`.
    fn load(
        weights: &HashMap<String, TensorData>,
        prefix: &str,
        last_linear: bool,
    ) -> Result<Self> {
        let mut layers: Vec<Linear<T>> = Vec::new();
        let mut index = 0;
        while let Some(weight) = weights.get(&format!("{prefix}.{index}.weight")) {
            let name = format!("{prefix}.{index}");
            let layer = Linear::from_weights(weight, weights.get(&format!("{name}.bias")), &name)?;
            if let Some(previous) = layers.last()
                && previous.outputs != layer.inputs
            {
                return Err(format_error(format!(
                    "{name} takes {} inputs but the layer before gives {}",
                    layer.inputs, previous.outputs
                )));
            }
            layers.push(layer);
            index += 2;
        }
        if layers.is_empty() {
            return Err(format_error(format!("no layers found under {prefix:?}")));
        }
        Ok(Self {
            layers,
            last_linear,
        })
    }

    fn cast<U: Real>(&self) -> Mlp<U> {
        Mlp {
            layers: self.layers.iter().map(Linear::cast).collect(),
            last_linear: self.last_linear,
        }
    }

    fn inputs(&self) -> usize {
        self.layers[0].inputs
    }

    fn outputs(&self) -> usize {
        self.layers[self.layers.len() - 1].outputs
    }

    fn forward(&self, input: &[T], rows: usize) -> (Vec<T>, MlpCache<T>) {
        let count = self.layers.len();
        let mut cache = Vec::with_capacity(count);
        let mut x: Option<Vec<T>> = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let mut y = layer.forward(x.as_deref().unwrap_or(input), rows);
            if self.last_linear && i + 1 == count {
                cache.push(None);
            } else {
                let mut activated = vec![T::default(); y.len()];
                T::gelu(&y, &mut activated);
                cache.push(Some(std::mem::replace(&mut y, activated)));
            }
            x = Some(y);
        }
        (x.expect("at least one layer"), cache)
    }

    fn backward(&self, cache: &MlpCache<T>, grad: Vec<T>, rows: usize) -> Vec<T> {
        let mut grad = grad;
        for (layer, pre) in self.layers.iter().zip(cache).rev() {
            if let Some(pre) = pre {
                let mut through = vec![T::default(); grad.len()];
                T::gelu_backward(pre, &grad, &mut through);
                grad = through;
            }
            grad = layer.backward(&grad, rows);
        }
        grad
    }
}

/// The learned part of a model in one precision.
struct Network<T> {
    /// One feature vector per element, `(elements, a·s)`.
    element_features: Vec<T>,
    /// The learned mixing of the vector part of the environment, `(a, s, h)`
    /// for the feature channels and `(c, s, h)` for the charge channels.
    mixing_a: Vec<T>,
    mixing_q: Vec<T>,
    /// The same, transposed to `(a, h, s)` and `(c, h, s)` for the backward
    /// pass.
    mixing_a_t: Vec<T>,
    mixing_q_t: Vec<T>,
    passes: Vec<Mlp<T>>,
    energy_mlp: Mlp<T>,
    /// One energy offset per element.
    atomic_shift: Vec<T>,
}

impl<T: Real> Network<T> {
    fn cast<U: Real>(&self) -> Network<U> {
        let cast = |v: &[T]| v.iter().map(|x| U::from_f64(x.to_f64())).collect();
        Network {
            element_features: cast(&self.element_features),
            mixing_a: cast(&self.mixing_a),
            mixing_q: cast(&self.mixing_q),
            mixing_a_t: cast(&self.mixing_a_t),
            mixing_q_t: cast(&self.mixing_q_t),
            passes: self.passes.iter().map(Mlp::cast).collect(),
            energy_mlp: self.energy_mlp.cast(),
            atomic_shift: cast(&self.atomic_shift),
        }
    }
}

enum Weights {
    Single(Network<f32>),
    Double(Network<f64>),
}

/// A loaded AIMNet2 model: the network weights and the D3 reference tables.
pub struct Aimnet2 {
    weights: Weights,
    /// Radial cutoff in Å, and the Gaussian basis the distances expand in.
    cutoff: f64,
    eta: f64,
    shifts: Vec<f64>,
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
    d3_tables: D3Tables,
}

fn get<'a>(weights: &'a HashMap<String, TensorData>, key: &str) -> Result<&'a TensorData> {
    weights
        .get(key)
        .ok_or_else(|| format_error(format!("{key:?} missing")))
}

fn scalar(weights: &HashMap<String, TensorData>, key: &str) -> Result<f64> {
    get(weights, key)?
        .data
        .first()
        .copied()
        .ok_or_else(|| format_error(format!("{key:?} is empty")))
}

fn dims<const N: usize>(tensor: &TensorData, key: &str) -> Result<[usize; N]> {
    tensor.shape.as_slice().try_into().map_err(|_| {
        format_error(format!(
            "{key:?} has shape {:?}, expected {N} dimensions",
            tensor.shape
        ))
    })
}

fn widen<T: Real>(data: &[f64]) -> Vec<T> {
    data.iter().map(|&v| T::from_f64(v)).collect()
}

/// Per-pass values the backward pass needs.
struct PassCache<T> {
    /// The pass's features, `(n, s, a)`.
    features: Vec<T>,
    /// The radially mixed vector parts, `(n, a, 3, h)`, before squaring.
    mixed_features: Vec<T>,
    /// The charges spread over the radial channels, `(n, s, c)`, and their
    /// mixed vector parts, `(n, c, 3, h)`; absent in the first pass.
    charges: Option<(Vec<T>, Vec<T>)>,
    mlp: MlpCache<T>,
    /// Absent in the last pass, which predicts no charges.
    equilibration: Option<EquilibrationCache<T>>,
}

struct EquilibrationCache<T> {
    /// The network's raw weight outputs, `(n, c)`, whose squares are the
    /// weights.
    raw_weights: Vec<T>,
    weights: Vec<T>,
    /// Per channel: the weight sum including the guard, and the charge
    /// deficit.
    weight_sum: Vec<T>,
    deficit: Vec<T>,
}

/// What the network computes from one geometry, before the reverse pass.
struct NetworkResult {
    network: f64,
    charges: Vec<f64>,
    spin_charges: Option<Vec<f64>>,
    /// The gradient of the network energy and of the Coulomb energy, which
    /// reaches the coordinates through the charges, in eV/Å.
    gradient: Vec<f64>,
    coulomb: f64,
}

impl Aimnet2 {
    /// The directory the weights are looked for: `$OXIDANE_AIMNET2_DIR`, or
    /// `.cache/oxidane/aimnet2` in the home directory (`$HOME`, or
    /// `%USERPROFILE%` on Windows).
    pub fn default_dir() -> Option<PathBuf> {
        if let Some(dir) = std::env::var_os("OXIDANE_AIMNET2_DIR") {
            return Some(PathBuf::from(dir));
        }
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
        Some(
            PathBuf::from(home)
                .join(".cache")
                .join("oxidane")
                .join("aimnet2"),
        )
    }

    /// The published weights file of a model in [`MODEL_NAMES`]; every model
    /// also needs [`DFTD3_WEIGHTS`].
    ///
    /// # Errors
    /// [`Aimnet2Error::UnknownModel`] for another name.
    pub fn weight_file(name: &str) -> Result<WeightFile> {
        match name {
            "aimnet2" | "aimnet2-wb97m" | "aimnet2-wb97m-d3" => Ok(AIMNET2_WEIGHTS),
            "aimnet2-nse" => Ok(AIMNET2_NSE_WEIGHTS),
            "aimnet2-rxn" => Ok(AIMNET2_RXN_WEIGHTS),
            other => Err(Aimnet2Error::UnknownModel(other.to_string())),
        }
    }

    /// Downloads whichever of a model's two files `dir` lacks, from
    /// [`WEIGHTS_URL`], and checks each against its published size and
    /// SHA-256 digest before moving it into place. Files already present
    /// are left alone, so weights exported locally keep working.
    ///
    /// The download runs `curl`, which ships with Linux distributions,
    /// macOS and Windows 10 and later, so this crate needs no HTTP or TLS
    /// library. Each file is a few megabytes.
    ///
    /// # Errors
    /// [`Aimnet2Error::UnknownModel`] for a name outside [`MODEL_NAMES`],
    /// [`Aimnet2Error::Io`] when `dir` cannot be created or written, and
    /// [`Aimnet2Error::Download`] when `curl` is missing or fails, or the
    /// file it fetched is not the published one.
    pub fn fetch(name: &str, dir: &Path) -> Result<()> {
        let base = std::env::var("OXIDANE_AIMNET2_URL").unwrap_or_else(|_| WEIGHTS_URL.to_string());
        Self::fetch_from(name, dir, &base)
    }

    /// [`Self::fetch`] from another location: any URL `curl` understands,
    /// `file://` included, under which the files sit by their published
    /// names.
    ///
    /// # Errors
    /// Those of [`Self::fetch`].
    pub fn fetch_from(name: &str, dir: &Path, base_url: &str) -> Result<()> {
        let model = Self::weight_file(name)?;
        for file in [model, DFTD3_WEIGHTS] {
            if !dir.join(file.file).is_file() {
                download(&file, dir, base_url)?;
            }
        }
        Ok(())
    }

    /// [`Self::fetch`] into [`Self::default_dir`], then [`Self::load_named`].
    ///
    /// # Errors
    /// Those of the two.
    pub fn load_or_fetch(name: &str) -> Result<Self> {
        let dir = Self::default_dir().ok_or(Aimnet2Error::NoWeightsDirectory)?;
        Self::fetch(name, &dir)?;
        Self::load_named(name)
    }

    /// Loads a model by the name the Python package uses, `aimnet2`,
    /// `aimnet2-nse` or `aimnet2-rxn`, from [`Self::default_dir`].
    ///
    /// `aimnet2-rxn` is the reactive-chemistry model for transition states
    /// and reaction paths: H, C, N and O only, and neutral molecules only.
    /// Its energies are on a different scale from the other two models, so
    /// energies from different models must not be compared.
    ///
    /// Nothing is downloaded; [`Self::load_or_fetch`] does that.
    ///
    /// # Errors
    /// [`Aimnet2Error::UnknownModel`] for another name,
    /// [`Aimnet2Error::NoWeightsDirectory`] when there is nowhere to look,
    /// [`Aimnet2Error::MissingWeights`] when a file is not there, and the
    /// errors of [`Self::load`].
    pub fn load_named(name: &str) -> Result<Self> {
        let model = Self::weight_file(name)?;
        let dir = Self::default_dir().ok_or(Aimnet2Error::NoWeightsDirectory)?;
        let [weights, dftd3] = [model, DFTD3_WEIGHTS].map(|file| dir.join(file.file));
        for path in [&weights, &dftd3] {
            if !path.is_file() {
                return Err(Aimnet2Error::MissingWeights { path: path.clone() });
            }
        }
        Self::load(weights, dftd3)
    }

    /// Loads a model from the files `scripts/export_aimnet2.py` writes: the
    /// network weights and the D3 reference tables.
    ///
    /// # Errors
    /// [`Aimnet2Error::Io`] when a file cannot be read, and
    /// [`Aimnet2Error::Format`] when it is not a safetensors file or its
    /// tensors do not fit together as an AIMNet2 model.
    pub fn load<P: AsRef<Path>, Q: AsRef<Path>>(weights: P, dftd3: Q) -> Result<Self> {
        let w = safetensors::read(weights.as_ref())?;
        let d3 = safetensors::read(dftd3.as_ref())?;

        let mixing_a = get(&w, "conv_a.agh")?;
        let mixing_q = get(&w, "conv_q.agh")?;
        let [features, radial, combinations] = dims(mixing_a, "conv_a.agh")?;
        let [channels, radial_q, combinations_q] = dims(mixing_q, "conv_q.agh")?;
        if channels != 1 && channels != 2 {
            return Err(format_error(format!(
                "{channels} charge channels; expected 1 or 2"
            )));
        }
        if (radial_q, combinations_q) != (radial, combinations) {
            return Err(format_error(
                "conv_q.agh and conv_a.agh disagree in their radial or mixed channels",
            ));
        }
        let shifts = get(&w, "aev.shifts_s")?.data.clone();
        if shifts.len() != radial {
            return Err(format_error(format!(
                "{} radial shifts for {radial} radial channels",
                shifts.len()
            )));
        }

        let afv = get(&w, "afv.weight")?;
        let [elements, width] = dims(afv, "afv.weight")?;
        if width != features * radial {
            return Err(format_error(format!(
                "afv.weight rows hold {width} values, not {}",
                features * radial
            )));
        }
        let shift = get(&w, "outputs.atomic_shift.shifts.weight")?;
        if shift.data.len() != elements {
            return Err(format_error(
                "outputs.atomic_shift has a different element count from afv.weight",
            ));
        }

        let mut passes: Vec<Mlp<f32>> = Vec::new();
        while w.contains_key(&format!("mlps.{}.0.weight", passes.len())) {
            // The first pass ends in a linear layer; the others in GELU.
            let last_linear = passes.is_empty();
            passes.push(Mlp::load(
                &w,
                &format!("mlps.{}", passes.len()),
                last_linear,
            )?);
        }
        if passes.len() < 2 {
            return Err(format_error(format!(
                "{} passes; expected at least 2",
                passes.len()
            )));
        }
        let energy_mlp: Mlp<f32> = Mlp::load(&w, "outputs.energy_mlp.mlp", true)?;

        let first_inputs = 2 * features * radial + features * combinations;
        let later_inputs = first_inputs + channels + channels * radial + channels * combinations;
        let update_width = 2 * channels + features * radial;
        for (index, pass) in passes.iter().enumerate() {
            let expected = if index == 0 {
                first_inputs
            } else {
                later_inputs
            };
            if pass.inputs() != expected {
                return Err(format_error(format!(
                    "pass {index} takes {} inputs, expected {expected}",
                    pass.inputs()
                )));
            }
            let expected = if index + 1 == passes.len() {
                energy_mlp.inputs()
            } else {
                update_width
            };
            if pass.outputs() != expected {
                return Err(format_error(format!(
                    "pass {index} gives {} outputs, expected {expected}",
                    pass.outputs()
                )));
            }
        }
        if energy_mlp.outputs() != 1 {
            return Err(format_error(
                "the energy head does not give one value per atom",
            ));
        }

        let d3_values = &get(&w, "meta.d3")?.data;
        let [s6, s8, a1, a2] = d3_values[..] else {
            return Err(format_error("meta.d3 should hold s6, s8, a1, a2"));
        };

        let c6 = get(&d3, "c6ab")?;
        let [d3_elements, d3_elements_b, refs, refs_b] = dims(c6, "c6ab")?;
        if d3_elements != d3_elements_b || refs != refs_b || refs > MAX_D3_REFERENCES {
            return Err(format_error(format!("c6ab has shape {:?}", c6.shape)));
        }
        let cn_ref = get(&d3, "cn_ref")?;
        let rcov = get(&d3, "rcov")?;
        let r4r2 = get(&d3, "r4r2")?;
        if cn_ref.shape != c6.shape
            || rcov.data.len() != d3_elements
            || r4r2.data.len() != d3_elements
        {
            return Err(format_error("the D3 tables disagree in shape"));
        }

        let mut species = Vec::new();
        for &z in &get(&w, "meta.implemented_species")?.data {
            if z.fract() != 0.0 || z < 1.0 || z as usize >= elements.min(d3_elements) {
                return Err(format_error(format!(
                    "species {z} outside the element tables"
                )));
            }
            species.push(z as u8);
        }

        // Files exported before the rxn model existed lack the flag; every
        // model they can hold handles charged systems.
        let charged_key = "meta.supports_charged_systems";
        let supports_charged_systems =
            !w.contains_key(charged_key) || scalar(&w, charged_key)? != 0.0;

        Ok(Self {
            weights: Weights::Single(Network {
                element_features: widen(&afv.data),
                mixing_a: widen(&mixing_a.data),
                mixing_q: widen(&mixing_q.data),
                mixing_a_t: widen(&transpose_last_two(
                    &mixing_a.data,
                    features,
                    radial,
                    combinations,
                )),
                mixing_q_t: widen(&transpose_last_two(
                    &mixing_q.data,
                    channels,
                    radial,
                    combinations,
                )),
                passes,
                energy_mlp,
                atomic_shift: widen(&shift.data),
            }),
            cutoff: scalar(&w, "aev.rc_s")?,
            eta: scalar(&w, "aev.eta_s")?,
            shifts,
            coulomb_cutoff: scalar(&w, "outputs.srcoulomb.rc")?,
            coulomb_exp_envelope: scalar(&w, "meta.coulomb_sr_envelope_exp")? != 0.0,
            channels,
            features,
            radial,
            combinations,
            species,
            supports_charged_systems,
            d3: D3Params { s6, s8, a1, a2 },
            d3_tables: D3Tables {
                elements: d3_elements,
                refs,
                rcov: rcov.data.clone(),
                r4r2: r4r2.data.clone(),
                c6: c6.data.clone(),
                cn_ref: cn_ref.data.clone(),
            },
        })
    }

    /// Runs the network in another precision. The weights are stored in
    /// single precision, so a round trip loses nothing.
    pub fn precision(mut self, precision: Precision) -> Self {
        self.weights = match (self.weights, precision) {
            (Weights::Single(net), Precision::Double) => Weights::Double(net.cast()),
            (Weights::Double(net), Precision::Single) => Weights::Single(net.cast()),
            (weights, _) => weights,
        };
        self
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
    ///
    /// The cost grows linearly with the number of atoms for the network
    /// (every atom sees the neighbours within 5 Å) and quadratically for the
    /// Coulomb and dispersion sums and the neighbour search.
    ///
    /// # Errors
    /// [`Aimnet2Error::Input`] when the lengths disagree, the molecule is
    /// empty, a position or the charge is not finite, an element is not
    /// among [`Self::species`], the multiplicity is below one for the NSE
    /// model, or the charge is nonzero for a model that takes neutral
    /// molecules only.
    pub fn evaluate(
        &self,
        numbers: &[u8],
        positions: &[[f64; 3]],
        charge: f64,
        multiplicity: f64,
    ) -> Result<Evaluation> {
        let n = numbers.len();
        if n != positions.len() {
            return Err(input_error(format!(
                "{n} atomic numbers but {} positions",
                positions.len()
            )));
        }
        if n == 0 {
            return Err(input_error("AIMNet2 needs at least one atom"));
        }
        if let Some(z) = numbers.iter().find(|z| !self.supports(**z)) {
            return Err(input_error(format!(
                "element {z} is not among the model's species {:?}",
                self.species
            )));
        }
        if positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(input_error("positions must be finite"));
        }
        if !charge.is_finite() {
            return Err(input_error("the total charge must be finite"));
        }
        if self.has_spin() && !(multiplicity >= 1.0 && multiplicity.is_finite()) {
            return Err(input_error(format!(
                "multiplicity {multiplicity} is below one"
            )));
        }
        if charge != 0.0 && !self.supports_charged_systems {
            return Err(input_error(format!(
                "this model handles neutral molecules only, not a total charge of {charge}"
            )));
        }

        let flat: Vec<f64> = positions.iter().flat_map(|p| p.iter().copied()).collect();
        let neighbours = Neighbours::within(positions, self.cutoff);
        let result = match &self.weights {
            Weights::Single(net) => {
                self.run(net, numbers, &flat, &neighbours, charge, multiplicity)
            }
            Weights::Double(net) => {
                self.run(net, numbers, &flat, &neighbours, charge, multiplicity)
            }
        };

        let mut gradient = result.gradient;
        let dispersion = Dispersion {
            tables: &self.d3_tables,
            params: self.d3,
            numbers,
        }
        .energy_ev(&flat, Some(&mut gradient));

        Ok(Evaluation {
            energy: result.network + result.coulomb + dispersion,
            forces: gradient
                .as_chunks::<3>()
                .0
                .iter()
                .map(|g| [-g[0], -g[1], -g[2]])
                .collect(),
            charges: result.charges,
            spin_charges: result.spin_charges,
            network_energy: result.network,
            coulomb_energy: result.coulomb,
            dispersion_energy: dispersion,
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

    /// The network and the Coulomb term, forward and back.
    ///
    /// Each pass reads every atom's features together with a convolution
    /// over its neighbours; the passes before the last also predict charges,
    /// which are rescaled so they add up to the total, and a feature update.
    /// The last pass's output goes through the energy head. The reverse pass
    /// walks the same steps backwards and collects the gradient that reaches
    /// the pair environment, which [`Environment::backward`] turns into one
    /// for the coordinates.
    fn run<T: Real>(
        &self,
        net: &Network<T>,
        numbers: &[u8],
        x: &[f64],
        neighbours: &Neighbours,
        charge: f64,
        multiplicity: f64,
    ) -> NetworkResult {
        let n = numbers.len();
        let (a, s, h, c) = (self.features, self.radial, self.combinations, self.channels);
        let environment = Environment {
            cutoff: self.cutoff,
            eta: self.eta,
            shifts: &self.shifts,
            neighbours: &neighbours.list,
            width: neighbours.width,
        };
        let env: Vec<T> = widen(&environment.forward(x, n));
        let convolution = Convolution {
            neighbours: &neighbours.list,
            width: neighbours.width,
        };

        // The NSE model splits the charge into alpha and beta electrons, and
        // the multiplicity sets their difference.
        let totals: Vec<T> = if c == 2 {
            let unpaired = 0.5 * (multiplicity - 1.0);
            widen(&[0.5 * charge + unpaired, 0.5 * charge - unpaired])
        } else {
            widen(&[charge])
        };

        let mut features: Vec<T> = Vec::with_capacity(n * a * s);
        for &z in numbers {
            features.extend_from_slice(&net.element_features[z as usize * a * s..][..a * s]);
        }

        let last = net.passes.len() - 1;
        let mut charges: Option<Vec<T>> = None;
        let mut caches: Vec<PassCache<T>> = Vec::with_capacity(net.passes.len());
        let mut aim = Vec::new();
        for (pass, mlp) in net.passes.iter().enumerate() {
            let swapped = swap_last_two(&features, n, a, s);
            let product = T::convolve(&convolution, &swapped, &env, n, a, s);
            let (finished, mixed_features) =
                finish_convolution(&product, &net.mixing_a, n, s, a, h);
            let charge_parts = charges.as_ref().map(|q| {
                // The charges carry no radial channel; they are repeated
                // across it so the same convolution serves.
                let spread = spread_over_radial(q, n, c, s);
                let product = T::convolve(&convolution, &spread, &env, n, c, s);
                let (finished, mixed) = finish_convolution(&product, &net.mixing_q, n, s, c, h);
                (spread, finished, mixed)
            });

            let mut input = Vec::with_capacity(n * mlp.inputs());
            for i in 0..n {
                input.extend_from_slice(&features[i * a * s..][..a * s]);
                input.extend_from_slice(&finished[i * a * (s + h)..][..a * (s + h)]);
                if let (Some(q), Some((_, finished_q, _))) = (&charges, &charge_parts) {
                    input.extend_from_slice(&q[i * c..][..c]);
                    input.extend_from_slice(&finished_q[i * c * (s + h)..][..c * (s + h)]);
                }
            }
            let (output, mlp_cache) = mlp.forward(&input, n);
            let charge_cache = charge_parts.map(|(spread, _, mixed)| (spread, mixed));

            if pass == last {
                aim = output;
                caches.push(PassCache {
                    features: swapped,
                    mixed_features,
                    charges: charge_cache,
                    mlp: mlp_cache,
                    equilibration: None,
                });
                break;
            }

            let width = output.len() / n;
            let mut unscaled = vec![T::default(); n * c];
            let mut raw_weights = vec![T::default(); n * c];
            let mut weights = vec![T::default(); n * c];
            for i in 0..n {
                let row = &output[i * width..][..width];
                for ch in 0..c {
                    let previous = charges.as_ref().map_or(T::default(), |q| q[i * c + ch]);
                    unscaled[i * c + ch] = previous + row[ch];
                    raw_weights[i * c + ch] = row[c + ch];
                    weights[i * c + ch] = row[c + ch] * row[c + ch];
                }
                for (f, &u) in features[i * a * s..][..a * s].iter_mut().zip(&row[2 * c..]) {
                    *f += u;
                }
            }
            let (next, weight_sum, deficit) = equilibrate(&unscaled, &weights, &totals, n, c);
            charges = Some(next);
            caches.push(PassCache {
                features: swapped,
                mixed_features,
                charges: charge_cache,
                mlp: mlp_cache,
                equilibration: Some(EquilibrationCache {
                    raw_weights,
                    weights,
                    weight_sum,
                    deficit,
                }),
            });
        }
        let charges = charges.expect("at least two passes");

        let (per_atom, energy_cache) = net.energy_mlp.forward(&aim, n);
        // Summed in double precision: a dozen numbers near -500 eV lose
        // 1e-4 eV in single, which a path method would see as noise.
        let network: f64 = numbers
            .iter()
            .zip(&per_atom)
            .map(|(&z, &e)| (e + net.atomic_shift[z as usize]).to_f64())
            .sum();

        let mut total_charge = vec![0.0; n];
        for (i, total) in total_charge.iter_mut().enumerate() {
            let mut sum = T::default();
            for &q in &charges[i * c..][..c] {
                sum += q;
            }
            *total = sum.to_f64();
        }
        let spin_charges = (c == 2).then(|| {
            (0..n)
                .map(|i| (charges[2 * i] - charges[2 * i + 1]).to_f64())
                .collect()
        });

        let mut gradient = vec![0.0; 3 * n];
        let mut d_total_charge = vec![0.0; n];
        let coulomb = Coulomb {
            cutoff: self.coulomb_cutoff,
            exp_envelope: self.coulomb_exp_envelope,
        }
        .compute(&total_charge, x, Some((&mut d_total_charge, &mut gradient)));

        // The reverse pass. `d_charges` and `d_features` hold the gradient
        // for the charges and features the current pass produced.
        let mut d_aim = Some(
            net.energy_mlp
                .backward(&energy_cache, vec![T::from_f64(1.0); n], n),
        );
        let two = T::from_f64(2.0);
        let mut d_charges: Vec<T> = (0..n * c)
            .map(|k| T::from_f64(d_total_charge[k / c]))
            .collect();
        let mut d_features: Vec<T> = Vec::new();
        let mut d_env = vec![T::default(); env.len()];
        for (pass, (mlp, cache)) in net.passes.iter().zip(&caches).enumerate().rev() {
            // The gradient for this pass's output, and the part of the
            // gradient for its input charges that skips the network.
            let (d_output, d_charges_through) = match &cache.equilibration {
                None => (d_aim.take().expect("the last pass comes first"), None),
                Some(eq) => {
                    let width = 2 * c + a * s;
                    let mut d_output = vec![T::default(); n * width];
                    let mut d_unscaled = vec![T::default(); n * c];
                    for ch in 0..c {
                        let mut weighted = T::default();
                        for i in 0..n {
                            weighted += d_charges[i * c + ch] * eq.weights[i * c + ch];
                        }
                        let weighted = weighted / eq.weight_sum[ch];
                        let scale = eq.deficit[ch] / eq.weight_sum[ch];
                        for i in 0..n {
                            let du = d_charges[i * c + ch] - weighted;
                            d_unscaled[i * c + ch] = du;
                            let row = &mut d_output[i * width..][..width];
                            row[ch] = du;
                            row[c + ch] = two * eq.raw_weights[i * c + ch] * (scale * du);
                        }
                    }
                    for i in 0..n {
                        d_output[i * width + 2 * c..][..a * s]
                            .copy_from_slice(&d_features[i * a * s..][..a * s]);
                    }
                    (d_output, Some(d_unscaled))
                }
            };

            let d_input = mlp.backward(&cache.mlp, d_output, n);
            let inputs = mlp.inputs();
            let mut d_finished = vec![T::default(); n * a * (s + h)];
            let mut d_pass_features = vec![T::default(); n * a * s];
            let mut d_finished_q = vec![T::default(); n * c * (s + h)];
            let mut d_pass_charges = vec![T::default(); n * c];
            for i in 0..n {
                let row = &d_input[i * inputs..][..inputs];
                let (head, rest) = row.split_at(a * s);
                d_pass_features[i * a * s..][..a * s].copy_from_slice(head);
                let (fin, rest) = rest.split_at(a * (s + h));
                d_finished[i * a * (s + h)..][..a * (s + h)].copy_from_slice(fin);
                if cache.charges.is_some() {
                    let (q, fin_q) = rest.split_at(c);
                    d_pass_charges[i * c..][..c].copy_from_slice(q);
                    d_finished_q[i * c * (s + h)..][..c * (s + h)].copy_from_slice(fin_q);
                }
            }

            let d_product = finish_convolution_backward(
                &d_finished,
                &cache.mixed_features,
                &net.mixing_a_t,
                n,
                s,
                a,
                h,
            );
            let (d_swapped, d_env_part) =
                T::convolve_backward(&convolution, &cache.features, &env, &d_product, n, a, s);
            accumulate(&mut d_env, &d_env_part);
            accumulate(&mut d_pass_features, &swap_last_two(&d_swapped, n, s, a));
            if pass < last {
                // The update is residual: these features flow on unchanged.
                accumulate(&mut d_pass_features, &d_features);
            }

            if let Some((spread, mixed)) = &cache.charges {
                let d_product =
                    finish_convolution_backward(&d_finished_q, mixed, &net.mixing_q_t, n, s, c, h);
                let (d_spread, d_env_part) =
                    T::convolve_backward(&convolution, spread, &env, &d_product, n, c, s);
                accumulate(&mut d_env, &d_env_part);
                for i in 0..n {
                    for g in 0..s {
                        for ch in 0..c {
                            d_pass_charges[i * c + ch] += d_spread[(i * s + g) * c + ch];
                        }
                    }
                }
                match &d_charges_through {
                    Some(through) => accumulate(&mut d_pass_charges, through),
                    // The last pass's input charges are the ones the
                    // Coulomb term reads.
                    None => accumulate(&mut d_pass_charges, &d_charges),
                }
            }
            d_features = d_pass_features;
            d_charges = d_pass_charges;
        }

        let d_env: Vec<f64> = d_env.iter().map(|v| v.to_f64()).collect();
        accumulate(&mut gradient, &environment.backward(x, n, &d_env));

        NetworkResult {
            network,
            charges: total_charge,
            spin_charges,
            gradient,
            coulomb,
        }
    }
}

/// Fetches one file with `curl` into a temporary name beside its target,
/// checks it, and renames it into place, so a reader never sees a partial
/// file and two processes fetching at once do not collide.
fn download(file: &WeightFile, dir: &Path, base_url: &str) -> Result<()> {
    let url = format!("{}/{}", base_url.trim_end_matches('/'), file.file);
    std::fs::create_dir_all(dir).map_err(|source| Aimnet2Error::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    let partial = dir.join(format!("{}.partial-{}", file.file, std::process::id()));
    let output = std::process::Command::new("curl")
        .args([
            "--fail",
            "--location",
            "--silent",
            "--show-error",
            "--output",
        ])
        .arg(&partial)
        .arg(&url)
        .output();
    let failure = match output {
        Ok(output) if output.status.success() => None,
        Ok(output) => Some(format!(
            "curl could not fetch {url}: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Some(format!(
            "curl was not found; download {url} into {} by hand",
            dir.display()
        )),
        Err(error) => Some(format!("could not run curl for {url}: {error}")),
    };
    let checked = match failure {
        Some(message) => Err(Aimnet2Error::Download(message)),
        None => std::fs::read(&partial)
            .map_err(|source| Aimnet2Error::Io {
                path: partial.clone(),
                source,
            })
            .and_then(|bytes| {
                verify(file, &bytes)
                    .map_err(|message| Aimnet2Error::Download(format!("{url}: {message}")))
            }),
    };
    if let Err(error) = checked {
        // The partial file may not exist if curl failed before writing.
        let _ = std::fs::remove_file(&partial);
        return Err(error);
    }
    std::fs::rename(&partial, dir.join(file.file)).map_err(|source| Aimnet2Error::Io {
        path: dir.join(file.file),
        source,
    })
}

/// Whether `bytes` are the published file: its size, then its digest.
fn verify(file: &WeightFile, bytes: &[u8]) -> std::result::Result<(), String> {
    if bytes.len() as u64 != file.bytes {
        return Err(format!(
            "{} bytes, but the published file has {}",
            bytes.len(),
            file.bytes
        ));
    }
    let digest = sha256::hex_digest(bytes);
    if digest != file.sha256 {
        return Err(format!(
            "SHA-256 {digest}, but the published file has {}",
            file.sha256
        ));
    }
    Ok(())
}

fn accumulate<T: Copy + std::ops::AddAssign>(into: &mut [T], from: &[T]) {
    for (a, &b) in into.iter_mut().zip(from) {
        *a += b;
    }
}

/// `(n, c)` charges repeated over the radial channels, laid out `(n, s, c)`
/// for the convolution.
fn spread_over_radial<T: Real>(q: &[T], n: usize, c: usize, s: usize) -> Vec<T> {
    let mut out = Vec::with_capacity(n * s * c);
    for i in 0..n {
        for _ in 0..s {
            out.extend_from_slice(&q[i * c..][..c]);
        }
    }
    out
}

/// Flattens the scalar part of a convolution and squares the vector part
/// after mixing its radial channels, so the result is rotation-invariant:
/// `(n, a·s + a·h)` from the convolution's `(n, s, 4, a)`, with the mixing
/// `(a, s, h)`. Also returns the mixed vector parts, `(n, a, 3, h)`, for the
/// backward pass. The innermost loops run over the mixed channels, which
/// are contiguous in the mixing, so they vectorise.
fn finish_convolution<T: Real>(
    product: &[T],
    mixing: &[T],
    n: usize,
    s: usize,
    a: usize,
    h: usize,
) -> (Vec<T>, Vec<T>) {
    let row = a * (s + h);
    let mut out = vec![T::default(); n * row];
    let mut mixed = vec![T::default(); n * a * 3 * h];
    for i in 0..n {
        let out = &mut out[i * row..][..row];
        for ch in 0..a {
            for g in 0..s {
                out[ch * s + g] = product[((i * s + g) * 4) * a + ch];
            }
            let sums = &mut mixed[(i * a + ch) * 3 * h..][..3 * h];
            for g in 0..s {
                let weights = &mixing[(ch * s + g) * h..][..h];
                for k in 0..3 {
                    let v = product[((i * s + g) * 4 + 1 + k) * a + ch];
                    for (sum, &w) in sums[k * h..][..h].iter_mut().zip(weights) {
                        *sum += w * v;
                    }
                }
            }
            for hh in 0..h {
                let mut squares = T::default();
                for k in 0..3 {
                    squares += sums[k * h + hh] * sums[k * h + hh];
                }
                out[a * s + ch * h + hh] = squares;
            }
        }
    }
    (out, mixed)
}

/// The backward pass of [`finish_convolution`]: the gradient for the
/// convolution's `(n, s, 4, a)` output, given the mixing transposed to
/// `(a, h, s)`. The innermost loop runs over the radial channels with one
/// accumulator each, so it vectorises without reassociating a sum.
fn finish_convolution_backward<T: Real>(
    grad: &[T],
    mixed: &[T],
    mixing_t: &[T],
    n: usize,
    s: usize,
    a: usize,
    h: usize,
) -> Vec<T> {
    let row = a * (s + h);
    let two = T::from_f64(2.0);
    let mut out = vec![T::default(); n * s * 4 * a];
    let mut d_vector = vec![T::default(); 3 * s];
    for i in 0..n {
        let grad = &grad[i * row..][..row];
        for ch in 0..a {
            for g in 0..s {
                out[((i * s + g) * 4) * a + ch] = grad[ch * s + g];
            }
            let sums = &mixed[(i * a + ch) * 3 * h..][..3 * h];
            d_vector.fill(T::default());
            for hh in 0..h {
                let upstream = two * grad[a * s + ch * h + hh];
                let weights = &mixing_t[(ch * h + hh) * s..][..s];
                for k in 0..3 {
                    let d_sum = sums[k * h + hh] * upstream;
                    for (d, &w) in d_vector[k * s..][..s].iter_mut().zip(weights) {
                        *d += w * d_sum;
                    }
                }
            }
            for g in 0..s {
                for k in 0..3 {
                    out[((i * s + g) * 4 + 1 + k) * a + ch] = d_vector[k * s + g];
                }
            }
        }
    }
    out
}

/// Rescales predicted charges so each channel sums to its total: the
/// deficit is spread in proportion to the per-atom weights the network
/// predicts alongside. Returns the charges and, per channel, the guarded
/// weight sum and the deficit.
fn equilibrate<T: Real>(
    unscaled: &[T],
    weights: &[T],
    totals: &[T],
    n: usize,
    c: usize,
) -> (Vec<T>, Vec<T>, Vec<T>) {
    let mut weight_sum = vec![T::default(); c];
    let mut charge_sum = vec![T::default(); c];
    for i in 0..n {
        for ch in 0..c {
            weight_sum[ch] += weights[i * c + ch];
            charge_sum[ch] += unscaled[i * c + ch];
        }
    }
    let guard = T::from_f64(WEIGHT_SUM_GUARD);
    for w in &mut weight_sum {
        *w += guard;
    }
    let deficit: Vec<T> = totals
        .iter()
        .zip(&charge_sum)
        .map(|(&t, &q)| t - q)
        .collect();
    let mut charges = unscaled.to_vec();
    for i in 0..n {
        for ch in 0..c {
            charges[i * c + ch] += weights[i * c + ch] / weight_sum[ch] * deficit[ch];
        }
    }
    (charges, weight_sum, deficit)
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
    ///
    /// # Errors
    /// Those of [`Aimnet2::evaluate`].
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
