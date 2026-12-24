//! AIMNet2 from Python: the published neural-network potential, with its
//! weights fetched on first use by `oxidane._aimnet2`.

use std::path::PathBuf;

use oxidane::ml::aimnet2::{
    Aimnet2, Aimnet2Error, DFTD3_WEIGHTS, Evaluation, MODEL_NAMES, Precision, WEIGHTS_URL,
};
use oxidane::molecule::base::MoleculeCore;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::PyMolecularGeometry;

fn to_py(error: Aimnet2Error) -> PyErr {
    match error {
        Aimnet2Error::Io { .. }
        | Aimnet2Error::MissingWeights { .. }
        | Aimnet2Error::NoWeightsDirectory
        | Aimnet2Error::Download(_) => PyOSError::new_err(error.to_string()),
        Aimnet2Error::Format(_) | Aimnet2Error::UnknownModel(_) | Aimnet2Error::Input(_) => {
            PyValueError::new_err(error.to_string())
        }
    }
}

fn precision(double: bool) -> Precision {
    if double {
        Precision::Double
    } else {
        Precision::Single
    }
}

fn result(py: Python<'_>, out: Evaluation) -> PyResult<Py<PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("energy", out.energy)?;
    dict.set_item(
        "forces",
        out.forces
            .iter()
            .map(|f| (f[0], f[1], f[2]))
            .collect::<Vec<_>>(),
    )?;
    dict.set_item("charges", out.charges)?;
    dict.set_item("spin_charges", out.spin_charges)?;
    dict.set_item("network_energy", out.network_energy)?;
    dict.set_item("coulomb_energy", out.coulomb_energy)?;
    dict.set_item("dispersion_energy", out.dispersion_energy)?;
    Ok(dict.unbind())
}

/// The AIMNet2 neural-network potential: energies, forces and partial charges
/// at roughly ωB97M-D3 quality, run in Rust with no PyTorch.
///
/// ``name`` is ``"aimnet2"`` (closed shells and ions of H, B, C, N, O, F, Si,
/// P, S, Cl, As, Se, Br, I), ``"aimnet2-nse"`` (the same elements, and radicals
/// through a spin multiplicity) or ``"aimnet2-rxn"`` (transition states and
/// reaction paths of neutral H, C, N, O molecules). Energies of different
/// models are on different scales and must not be compared.
///
/// The weights, about 10 MB per model, are looked for in
/// ``$OXIDANE_AIMNET2_DIR`` or ``~/.cache/oxidane/aimnet2``. With
/// ``download=True`` missing files are fetched from the oxidane release and
/// checked against their published SHA-256 digests; ``$OXIDANE_AIMNET2_URL``
/// names a mirror. ``double_precision=True`` runs the network in double
/// precision, for tight minimisations and finite differences. A missing file
/// or failed download raises ``OSError``, an unknown name ``ValueError``.
///
/// >>> import oxidane as ox
/// >>> model = ox.Aimnet2("aimnet2-nse")  # doctest: +SKIP
/// >>> water = [(0.0, 0.0, 0.117), (0.0, 0.757, -0.469), (0.0, -0.757, -0.469)]
/// >>> [round(q, 2) for q in model.evaluate([8, 1, 1], water)["charges"]]  # doctest: +SKIP
/// [-0.33, 0.16, 0.16]
#[pyclass(module = "oxidane", name = "Aimnet2", frozen)]
pub(crate) struct PyAimnet2 {
    inner: Aimnet2,
}

#[pymethods]
impl PyAimnet2 {
    #[new]
    #[pyo3(signature = (name = "aimnet2", *, download = true, double_precision = false))]
    fn new(py: Python<'_>, name: &str, download: bool, double_precision: bool) -> PyResult<Self> {
        let paths = py
            .import("oxidane._aimnet2")?
            .call_method1("weight_paths", (name, download))?;
        let (weights, dftd3): (PathBuf, PathBuf) = paths.extract()?;
        Self::from_files(py, weights, dftd3, double_precision)
    }

    /// Loads a model from the files ``scripts/export_aimnet2.py`` writes:
    /// its weights and the shared D3 tables. Nothing is downloaded.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Aimnet2.from_files("missing.safetensors", "dftd3.safetensors")
    /// Traceback (most recent call last):
    /// ...
    /// OSError: could not read missing.safetensors: ...
    #[staticmethod]
    #[pyo3(signature = (weights, dftd3, *, double_precision = false))]
    fn from_files(
        py: Python<'_>,
        weights: PathBuf,
        dftd3: PathBuf,
        double_precision: bool,
    ) -> PyResult<Self> {
        let model = py
            .detach(|| Aimnet2::load(&weights, &dftd3))
            .map_err(to_py)?;
        Ok(Self {
            inner: model.precision(precision(double_precision)),
        })
    }

    /// The model names the constructor takes.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Aimnet2.models()
    /// ['aimnet2', 'aimnet2-nse', 'aimnet2-rxn']
    #[staticmethod]
    fn models() -> Vec<&'static str> {
        MODEL_NAMES.to_vec()
    }

    /// The published files a model needs, as ``(file, sha256, bytes)``: its
    /// weights, then the D3 tables every model shares.
    ///
    /// >>> import oxidane as ox
    /// >>> [file for file, _, _ in ox.Aimnet2.weight_files("aimnet2-rxn")]
    /// ['aimnet2_rxn_0.safetensors', 'dftd3.safetensors']
    #[staticmethod]
    fn weight_files(name: &str) -> PyResult<Vec<(&'static str, &'static str, u64)>> {
        let model = Aimnet2::weight_file(name).map_err(to_py)?;
        Ok([model, DFTD3_WEIGHTS]
            .iter()
            .map(|f| (f.file, f.sha256, f.bytes))
            .collect())
    }

    /// Where missing weights are downloaded from, unless
    /// ``$OXIDANE_AIMNET2_URL`` names a mirror.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Aimnet2.weights_url().startswith("https://")
    /// True
    #[staticmethod]
    fn weights_url() -> &'static str {
        WEIGHTS_URL
    }

    /// The elements the model was trained on, as atomic numbers.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Aimnet2("aimnet2-rxn").species  # doctest: +SKIP
    /// [1, 6, 7, 8]
    #[getter]
    fn species(&self) -> Vec<u32> {
        self.inner.species().iter().map(|&z| u32::from(z)).collect()
    }

    /// Whether the model takes a spin multiplicity (``aimnet2-nse``).
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Aimnet2("aimnet2-nse").has_spin  # doctest: +SKIP
    /// True
    #[getter]
    fn has_spin(&self) -> bool {
        self.inner.has_spin()
    }

    /// Whether the model accepts a nonzero total charge; ``aimnet2-rxn``
    /// does not.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Aimnet2("aimnet2-rxn").supports_charged_systems  # doctest: +SKIP
    /// False
    #[getter]
    fn supports_charged_systems(&self) -> bool {
        self.inner.supports_charged_systems()
    }

    /// Energy, forces and charges at one geometry.
    ///
    /// ``numbers`` are atomic numbers and ``positions`` one ``(x, y, z)`` per
    /// atom in Å; ``multiplicity`` (2S+1) matters for ``aimnet2-nse`` only.
    /// Returns a dict: ``energy`` (eV), ``forces`` (eV/Å, one tuple per atom),
    /// ``charges``, ``spin_charges`` (``None`` unless the model has spin) and
    /// the ``network_energy``, ``coulomb_energy`` and ``dispersion_energy``
    /// parts. An element outside :attr:`species`, a charge the model does
    /// not take or mismatched lengths raise ``ValueError``.
    ///
    /// >>> import oxidane as ox
    /// >>> model = ox.Aimnet2("aimnet2-nse")  # doctest: +SKIP
    /// >>> methyl = [(0, 0, 0), (1.08, 0, 0), (-0.54, 0.935, 0), (-0.54, -0.935, 0)]
    /// >>> round(sum(model.evaluate([6, 1, 1, 1], methyl, multiplicity=2)["spin_charges"]), 3)  # doctest: +SKIP
    /// 1.0
    #[pyo3(signature = (numbers, positions, charge = 0.0, multiplicity = 1.0))]
    fn evaluate(
        &self,
        py: Python<'_>,
        numbers: Vec<u8>,
        positions: Vec<[f64; 3]>,
        charge: f64,
        multiplicity: f64,
    ) -> PyResult<Py<PyDict>> {
        let out = py
            .detach(|| {
                self.inner
                    .evaluate(&numbers, &positions, charge, multiplicity)
            })
            .map_err(to_py)?;
        result(py, out)
    }

    /// :meth:`evaluate` for the atoms and coordinates of a ``MolecularGeometry``.
    ///
    /// >>> import oxidane as ox
    /// >>> conformer = ox.Molecule("CCO").embed(seed=1)
    /// >>> ox.Aimnet2("aimnet2").evaluate_molecule(conformer)["energy"] < 0  # doctest: +SKIP
    /// True
    #[pyo3(signature = (molecule, charge = 0.0, multiplicity = 1.0))]
    fn evaluate_molecule(
        &self,
        py: Python<'_>,
        molecule: PyRef<'_, PyMolecularGeometry>,
        charge: f64,
        multiplicity: f64,
    ) -> PyResult<Py<PyDict>> {
        let numbers = molecule.inner.atomic_numbers().to_vec();
        let positions: Vec<[f64; 3]> = molecule
            .inner
            .positions
            .iter()
            .map(|p| [p.x, p.y, p.z])
            .collect();
        drop(molecule);
        self.evaluate(py, numbers, positions, charge, multiplicity)
    }
}
