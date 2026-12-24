//! Conformers, force fields, shape, scaffolds and the further fingerprints:
//! the helpers behind the methods of `Molecule` and `MolecularGeometry`.

use oxidane::molecule::embed::{Embed3D, EmbedConfig};
use oxidane::molecule::fingerprint::{BitFingerprint, Fingerprint, MinHash};
use oxidane::molecule::methods::MoleculeFingerprints;
use oxidane::molecule::{MolecularGraph, MolecularGeometry};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::fingerprints::{check_bits, packed};

pub(crate) fn embed(graph: &MolecularGraph, seed: Option<u64>, fast: bool) -> PyResult<MolecularGeometry> {
    let mut config = if fast {
        EmbedConfig::fast()
    } else {
        EmbedConfig::default()
    };
    if let Some(seed) = seed {
        config.seed = seed;
    }
    graph
        .embed_3d_with_config(&config)
        .map_err(|error| PyValueError::new_err(format!("could not embed the molecule: {error}")))
}

pub(crate) fn conformers(
    graph: &MolecularGraph,
    count: usize,
    seed: Option<u64>,
    fast: bool,
) -> PyResult<Vec<MolecularGeometry>> {
    let mut config = if fast {
        EmbedConfig::fast()
    } else {
        EmbedConfig::default()
    };
    if let Some(seed) = seed {
        config.seed = seed;
    }
    graph
        .embed_conformers(count, &config)
        .map_err(|error| PyValueError::new_err(format!("could not embed the molecule: {error}")))
}

fn untyped(error: oxidane::molecule::forcefield::UntypedAtom) -> PyErr {
    PyValueError::new_err(format!(
        "neither MMFF94 nor UFF types this molecule: {error:?}"
    ))
}

pub(crate) fn force_field_name(molecule: &MolecularGeometry) -> PyResult<&'static str> {
    Ok(molecule.force_field().map_err(untyped)?.name())
}

pub(crate) fn energy(molecule: &MolecularGeometry) -> PyResult<f64> {
    molecule.energy().map_err(untyped)
}

pub(crate) fn minimize(molecule: &mut MolecularGeometry, max_iterations: usize) -> PyResult<f64> {
    molecule.minimize(max_iterations).map_err(untyped)
}

pub(crate) fn coordinates(molecule: &MolecularGeometry) -> Vec<(f64, f64, f64)> {
    molecule.positions.iter().map(|p| (p.x, p.y, p.z)).collect()
}

pub(crate) fn to_molblock(molecule: &MolecularGeometry, name: &str) -> PyResult<String> {
    molecule
        .to_molfile(name)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn to_sdf(
    molecule: &MolecularGeometry,
    name: &str,
    data: Option<&Bound<'_, PyDict>>,
) -> PyResult<String> {
    let mut fields: Vec<(String, String)> = Vec::new();
    if let Some(data) = data {
        for (key, value) in data.iter() {
            fields.push((key.str()?.to_string(), value.str()?.to_string()));
        }
    }
    let borrowed: Vec<(&str, &str)> = fields
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    molecule
        .to_sdf(name, &borrowed)
        .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn read_xyz(path: &str) -> PyResult<Vec<(String, MolecularGeometry)>> {
    MolecularGeometry::from_xyz_frames(path)
        .map_err(|error| PyOSError::new_err(format!("could not read {path}: {error:?}")))
}

pub(crate) fn shape(py: Python<'_>, molecule: &MolecularGeometry) -> PyResult<Py<PyDict>> {
    let shape = molecule.shape_descriptors();
    let dict = PyDict::new(py);
    dict.set_item("first_moment", shape.first_moment)?;
    dict.set_item("second_moment", shape.second_moment)?;
    dict.set_item("third_moment", shape.third_moment)?;
    dict.set_item("first_ratio", shape.first_ratio)?;
    dict.set_item("second_ratio", shape.second_ratio)?;
    dict.set_item("radius_of_gyration", shape.radius_of_gyration)?;
    dict.set_item("asphericity", shape.asphericity)?;
    dict.set_item("eccentricity", shape.eccentricity)?;
    Ok(dict.unbind())
}

fn folded(fingerprint: &Fingerprint, n_bits: usize) -> PyResult<Vec<u8>> {
    check_bits(n_bits)?;
    let bits: BitFingerprint = fingerprint.fold(n_bits);
    Ok(packed(&bits))
}

pub(crate) fn atom_pairs(
    graph: &MolecularGraph,
    max_distance: usize,
    n_bits: usize,
) -> PyResult<Vec<u8>> {
    folded(&graph.atom_pair_fingerprint(max_distance), n_bits)
}

pub(crate) fn torsions(graph: &MolecularGraph, n_bits: usize) -> PyResult<Vec<u8>> {
    folded(&graph.topological_torsion_fingerprint(), n_bits)
}

fn check_permutations(permutations: usize) -> PyResult<()> {
    if permutations == 0 {
        return Err(PyValueError::new_err(
            "permutations must be positive, for example 2048",
        ));
    }
    Ok(())
}

pub(crate) fn mhfp(
    graph: &MolecularGraph,
    radius: usize,
    permutations: usize,
) -> PyResult<Vec<u32>> {
    check_permutations(permutations)?;
    let hash: MinHash = graph.mhfp_fingerprint(radius, permutations);
    Ok(hash.values().to_vec())
}

pub(crate) fn map4(
    graph: &MolecularGraph,
    radius: usize,
    max_distance: usize,
    permutations: usize,
) -> PyResult<Vec<u32>> {
    check_permutations(permutations)?;
    Ok(graph
        .map4_fingerprint(radius, max_distance, permutations)
        .values()
        .to_vec())
}
