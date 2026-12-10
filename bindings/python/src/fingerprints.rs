//! Fingerprints, similarity and descriptors over SMILES, batched like the
//! normalization functions: one SMILES or a sequence, the GIL released and
//! every core used.

use oxidane::io::SMILESParseError;
use oxidane::molecule::fingerprint::{BitFingerprint, circular_fingerprint, maccs_keys};
use oxidane::prelude::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use rayon::prelude::*;

use super::map_smiles_to;

/// Every component of a SMILES as one graph, as `Molecule(smiles)` reads it.
pub(crate) fn parse(smiles: &str) -> Result<MolecularGraph, SMILESParseError> {
    let molecules = MolecularGraph::from_smiles(smiles)?;
    let references = molecules.iter().collect::<Vec<_>>();
    Ok(MolecularGraph::combine(&references))
}

/// Bit `i` is bit `i % 8` of byte `i / 8`, as `numpy.unpackbits(...,
/// bitorder="little")` reads it.
pub(crate) fn packed(bits: &BitFingerprint) -> Vec<u8> {
    let mut bytes = vec![0u8; bits.len().div_ceil(8)];
    for bit in bits.set_bits() {
        bytes[bit / 8] |= 1 << (bit % 8);
    }
    bytes
}

pub(crate) fn morgan(graph: &MolecularGraph, radius: usize, n_bits: usize) -> Vec<u8> {
    packed(&circular_fingerprint(graph, radius).fingerprint.fold(n_bits))
}

pub(crate) fn maccs(graph: &MolecularGraph) -> Vec<u8> {
    packed(&maccs_keys(graph))
}

pub(crate) fn check_bits(n_bits: usize) -> PyResult<()> {
    if n_bits == 0 {
        return Err(PyValueError::new_err(
            "n_bits must be positive, for example 2048",
        ));
    }
    Ok(())
}

fn bytes(py: Python<'_>, value: Vec<u8>) -> PyResult<Py<PyAny>> {
    Ok(PyBytes::new(py, &value).into_any().unbind())
}

/// The properties [`descriptors`] reports, computed off the GIL.
pub(crate) struct Descriptors {
    molecular_weight: f64,
    crippen_log_p: f64,
    tpsa: f64,
    num_h_donors: usize,
    num_h_acceptors: usize,
    rotatable_bond_count: usize,
    ring_count: usize,
    num_heavy_atoms: usize,
    fraction_csp3: f64,
    formal_charge: i32,
}

impl Descriptors {
    pub(crate) fn of(graph: &MolecularGraph) -> Self {
        Self {
            molecular_weight: graph.molecular_weight(),
            crippen_log_p: graph.crippen_log_p(),
            tpsa: graph.topological_polar_surface_area(),
            num_h_donors: graph.number_of_hydrogen_bond_donors(),
            num_h_acceptors: graph.number_of_hydrogen_bond_acceptors(),
            rotatable_bond_count: graph.rotatable_bond_count(),
            ring_count: graph.ring_count(),
            num_heavy_atoms: graph.atomic_numbers().iter().filter(|&&z| z != 1).count(),
            fraction_csp3: graph.fraction_saturated_carbons(),
            formal_charge: (0..graph.number_of_atoms())
                .map(|atom| i32::from(graph.get_atom_charge(atom)))
                .sum(),
        }
    }

    pub(crate) fn to_python(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dict = PyDict::new(py);
        dict.set_item("molecular_weight", self.molecular_weight)?;
        dict.set_item("crippen_log_p", self.crippen_log_p)?;
        dict.set_item("tpsa", self.tpsa)?;
        dict.set_item("num_h_donors", self.num_h_donors)?;
        dict.set_item("num_h_acceptors", self.num_h_acceptors)?;
        dict.set_item("rotatable_bond_count", self.rotatable_bond_count)?;
        dict.set_item("ring_count", self.ring_count)?;
        dict.set_item("num_heavy_atoms", self.num_heavy_atoms)?;
        dict.set_item("fraction_csp3", self.fraction_csp3)?;
        dict.set_item("formal_charge", self.formal_charge)?;
        Ok(dict.into_any().unbind())
    }
}

/// Morgan (ECFP-style) fingerprints for one SMILES or a sequence, as packed
/// bytes.
///
/// ``radius=2`` corresponds to ECFP4 and ``radius=3`` to ECFP6; the
/// identifiers are folded onto ``n_bits`` bits. Each fingerprint is a
/// ``bytes`` of ``ceil(n_bits / 8)`` bytes, bit *i* in bit ``i % 8`` of byte
/// ``i // 8``, so ``numpy.unpackbits(numpy.frombuffer(fp, numpy.uint8),
/// bitorder="little")`` gives the bit vector. The bits are oxidane's own:
/// compare fingerprints only with fingerprints from oxidane, the same radius
/// and length, and the same version, not with RDKit's.
///
/// A sequence is processed on every core with the GIL released; ``threads``
/// caps the number of cores. An unreadable SMILES gives ``None`` with
/// ``errors="none"`` (the default) or raises ``ValueError`` with
/// ``errors="raise"``; missing entries give ``None``.
///
/// >>> import oxidane as ox
/// >>> fp = ox.morgan_fingerprint("CC(=O)Nc1ccc(O)cc1")
/// >>> len(fp)
/// 256
/// >>> a, b = ox.morgan_fingerprint(["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1"])
/// >>> round(ox.tanimoto(a, b), 3)
/// 0.516
#[pyfunction]
#[pyo3(signature = (smiles, *, radius=2, n_bits=2048, threads=None, errors="none", check_valence=false))]
pub(crate) fn morgan_fingerprint(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    radius: usize,
    n_bits: usize,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
) -> PyResult<Py<PyAny>> {
    check_bits(n_bits)?;
    map_smiles_to(
        py,
        smiles,
        threads,
        errors,
        check_valence,
        |smiles| parse(smiles).map(|graph| morgan(&graph, radius, n_bits)),
        None,
        bytes,
    )
}

/// MACCS structural keys for one SMILES or a sequence, as packed bytes.
///
/// 167 bits with bit 0 unused, as RDKit numbers them, packed like
/// :func:`morgan_fingerprint` into 21 bytes. Sequences, ``threads``,
/// ``errors`` and ``check_valence`` work as in :func:`morgan_fingerprint`.
///
/// >>> import oxidane as ox
/// >>> keys = ox.maccs_keys("c1ccccc1O")
/// >>> len(keys)
/// 21
/// >>> ox.tanimoto(keys, ox.maccs_keys("Oc1ccccc1"))
/// 1.0
#[pyfunction(name = "maccs_keys")]
#[pyo3(signature = (smiles, *, threads=None, errors="none", check_valence=false))]
pub(crate) fn maccs_keys_fn(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
) -> PyResult<Py<PyAny>> {
    map_smiles_to(
        py,
        smiles,
        threads,
        errors,
        check_valence,
        |smiles| parse(smiles).map(|graph| maccs(&graph)),
        None,
        bytes,
    )
}

/// Drug-likeness descriptors for one SMILES or a sequence, as a dict per
/// molecule.
///
/// Keys: ``molecular_weight`` (g/mol), ``crippen_log_p`` (Wildman-Crippen),
/// ``tpsa`` (topological polar surface area, Å²), ``num_h_donors`` and
/// ``num_h_acceptors`` (RDKit's NumHDonors and NumHAcceptors rules),
/// ``rotatable_bond_count``, ``ring_count``, ``num_heavy_atoms``,
/// ``fraction_csp3`` and ``formal_charge``. An unreadable SMILES gives
/// ``None`` in place of its dict. For pandas, write
/// ``pandas.DataFrame([row or {} for row in rows])`` so it becomes a row of NaN.
/// Sequences, ``threads``, ``errors`` and
/// ``check_valence`` work as in :func:`morgan_fingerprint`.
///
/// >>> import oxidane as ox
/// >>> d = ox.descriptors("CC(=O)Nc1ccc(O)cc1")
/// >>> round(d["molecular_weight"], 2), d["num_h_donors"], d["num_h_acceptors"]
/// (151.16, 2, 2)
/// >>> [row["ring_count"] if row else None for row in ox.descriptors(["c1ccccc1", "not a smiles"])]
/// [1, None]
#[pyfunction]
#[pyo3(signature = (smiles, *, threads=None, errors="none", check_valence=false))]
pub(crate) fn descriptors(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
) -> PyResult<Py<PyAny>> {
    map_smiles_to(
        py,
        smiles,
        threads,
        errors,
        check_valence,
        |smiles| parse(smiles).map(|graph| Descriptors::of(&graph)),
        None,
        |py, row| row.to_python(py),
    )
}

fn tanimoto_of(a: &[u8], b: &[u8]) -> f64 {
    let (mut shared, mut either) = (0u32, 0u32);
    for (x, y) in a.iter().zip(b) {
        shared += (x & y).count_ones();
        either += (x | y).count_ones();
    }
    if either == 0 {
        1.0
    } else {
        f64::from(shared) / f64::from(either)
    }
}

fn same_length(a: &[u8], b: &[u8]) -> PyResult<()> {
    if a.len() != b.len() {
        return Err(PyValueError::new_err(format!(
            "fingerprints differ in length ({} and {} bytes); compare fingerprints made with the same n_bits",
            a.len(),
            b.len()
        )));
    }
    Ok(())
}

/// The Tanimoto similarity of two fingerprints from :func:`morgan_fingerprint`
/// or :func:`maccs_keys`: shared bits over bits set in either. Two empty
/// fingerprints count as identical (1.0). Fingerprints of different lengths
/// raise ``ValueError``.
///
/// >>> import oxidane as ox
/// >>> ox.tanimoto(ox.morgan_fingerprint("CCO"), ox.morgan_fingerprint("OCC"))
/// 1.0
#[pyfunction]
pub(crate) fn tanimoto(a: &[u8], b: &[u8]) -> PyResult<f64> {
    same_length(a, b)?;
    Ok(tanimoto_of(a, b))
}

/// The Tanimoto similarity of ``query`` to every fingerprint in
/// ``fingerprints``, in order, computed on every core with the GIL released.
/// ``None`` entries (unreadable SMILES) give ``None``.
///
/// >>> import oxidane as ox
/// >>> library = ox.morgan_fingerprint(["CCO", "CCN", "c1ccccc1", "bad smiles"])
/// >>> [round(s, 2) if s is not None else None for s in ox.bulk_tanimoto(ox.morgan_fingerprint("CCO"), library)]
/// [1.0, 0.33, 0.0, None]
#[pyfunction]
#[pyo3(signature = (query, fingerprints, *, threads=None))]
pub(crate) fn bulk_tanimoto(
    py: Python<'_>,
    query: Vec<u8>,
    fingerprints: Vec<Option<Vec<u8>>>,
    threads: Option<usize>,
) -> PyResult<Vec<Option<f64>>> {
    for fingerprint in fingerprints.iter().flatten() {
        same_length(&query, fingerprint)?;
    }
    let score = |fingerprint: &Option<Vec<u8>>| {
        fingerprint
            .as_deref()
            .map(|fingerprint| tanimoto_of(&query, fingerprint))
    };
    Ok(py.detach(|| match threads {
        Some(1) => fingerprints.iter().map(score).collect(),
        Some(count) if count > 1 => rayon::ThreadPoolBuilder::new()
            .num_threads(count)
            .build()
            .map(|pool| pool.install(|| fingerprints.par_iter().map(score).collect()))
            .unwrap_or_else(|_| fingerprints.iter().map(score).collect()),
        _ => fingerprints.par_iter().map(score).collect(),
    }))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(morgan_fingerprint, module)?)?;
    module.add_function(wrap_pyfunction!(maccs_keys_fn, module)?)?;
    module.add_function(wrap_pyfunction!(descriptors, module)?)?;
    module.add_function(wrap_pyfunction!(tanimoto, module)?)?;
    module.add_function(wrap_pyfunction!(bulk_tanimoto, module)?)?;
    Ok(())
}
