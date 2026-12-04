//! Explicitly named McSplit objectives; no implicit substitution for RDKit MCS.
use oxidane::graph_algorithms::mcsplit;
use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use std::time::Duration;

use super::PyMolecule;

type Edge = (usize, usize);

fn timeout_duration(timeout: Option<f64>) -> PyResult<Option<Duration>> {
    timeout
        .map(|seconds| {
            Duration::try_from_secs_f64(seconds).map_err(|_| {
                PyValueError::new_err("timeout must be a finite nonnegative number of seconds")
            })
        })
        .transpose()
}

fn timed_out(error: mcsplit::SearchTimeout) -> PyErr {
    PyTimeoutError::new_err(error.to_string())
}

/// Pairwise atom and bond correspondences in the two input molecules' indices.
#[pyclass(module = "oxidane", frozen, get_all)]
pub(super) struct CommonSubgraphMatch {
    num_atoms: usize,
    num_bonds: usize,
    atom_mapping: Vec<(usize, usize)>,
    bond_mapping: Vec<(Edge, Edge)>,
}

impl From<mcsplit::MaximumCommonEdgeSubgraph> for CommonSubgraphMatch {
    fn from(result: mcsplit::MaximumCommonEdgeSubgraph) -> Self {
        let mut atoms: Vec<_> = result
            .atom_mapping
            .iter()
            .map(|m| (m.atom_a, m.atom_b))
            .collect();
        atoms.sort_unstable();
        let mut bonds: Vec<_> = result
            .bond_mapping
            .iter()
            .map(|m| (m.bond_a, m.bond_b))
            .collect();
        bonds.sort_unstable();
        Self {
            num_atoms: atoms.len(),
            num_bonds: bonds.len(),
            atom_mapping: atoms,
            bond_mapping: bonds,
        }
    }
}

/// A heuristic common edge subgraph in the first input molecule's indices.
#[pyclass(module = "oxidane", frozen, get_all)]
pub(super) struct CommonSubgraph {
    num_atoms: usize,
    num_bonds: usize,
    reference_atoms: Vec<usize>,
    reference_bonds: Vec<Edge>,
    /// The multi-molecule reduction is order-dependent, not a global maximum search.
    heuristic: bool,
}

/// Exact pairwise maximum common EDGE subgraph using McSplit (heavy atoms only).
/// Returns None when no bond is shared. Timeout is in seconds; expiry raises TimeoutError.
#[pyfunction]
#[pyo3(signature = (a, b, *, timeout=None))]
fn find_maximum_common_edge_subgraph(
    py: Python<'_>,
    a: &PyMolecule,
    b: &PyMolecule,
    timeout: Option<f64>,
) -> PyResult<Option<CommonSubgraphMatch>> {
    let timeout = timeout_duration(timeout)?;
    py.detach(|| {
        mcsplit::find_maximum_common_edge_subgraph_with_timeout(&a.inner, &b.inner, timeout)
    })
    .map(|result| result.map(Into::into))
    .map_err(timed_out)
}

/// Pairwise maximum common INDUCED subgraph using McSplit (heavy atoms only).
/// The Rust implementation reports only the bonded part of the optimum.
/// Returns None when no bond is shared. Timeout is in seconds; expiry raises TimeoutError.
#[pyfunction]
#[pyo3(signature = (a, b, *, timeout=None))]
fn find_maximum_common_induced_subgraph(
    py: Python<'_>,
    a: &PyMolecule,
    b: &PyMolecule,
    timeout: Option<f64>,
) -> PyResult<Option<CommonSubgraphMatch>> {
    let timeout = timeout_duration(timeout)?;
    py.detach(|| {
        mcsplit::find_maximum_common_induced_subgraph_with_timeout(&a.inner, &b.inner, timeout)
    })
    .map(|result| result.map(Into::into))
    .map_err(timed_out)
}

/// Order-dependent pairwise reduction over two or more molecules; not exact n-ary MCS.
/// Timeout is one shared budget in seconds, not a fresh budget per pair.
#[pyfunction]
#[pyo3(signature = (molecules, *, timeout=None))]
fn find_common_edge_subgraph_multi(
    py: Python<'_>,
    molecules: Vec<PyRef<'_, PyMolecule>>,
    timeout: Option<f64>,
) -> PyResult<Option<CommonSubgraph>> {
    let timeout = timeout_duration(timeout)?;
    if molecules.len() < 2 {
        return Err(PyValueError::new_err("at least two molecules are required"));
    }
    // Owned Rust values make the long-running search independent of Python objects.
    let graphs: Vec<_> = molecules.iter().map(|mol| mol.inner.clone()).collect();
    Ok(py
        .detach(|| mcsplit::find_common_edge_subgraph_multi_with_timeout(&graphs, timeout))
        .map_err(timed_out)?
        .map(|mut result| {
            result.reference_atoms.sort_unstable();
            result.reference_bonds.sort_unstable();
            CommonSubgraph {
                num_atoms: result.num_atoms,
                num_bonds: result.num_bonds,
                reference_atoms: result.reference_atoms,
                reference_bonds: result.reference_bonds,
                heuristic: true,
            }
        }))
}

/// A substructure common to every molecule searched, as
/// :func:`find_common_core` returns it.
#[pyclass(module = "oxidane", get_all, frozen)]
pub(super) struct CommonCore {
    /// Atoms of the first molecule, ascending.
    reference_atoms: Vec<usize>,
    /// Bonds of the first molecule, ``(a, b)`` with ``a < b``, ascending.
    reference_bonds: Vec<Edge>,
    /// The core as SMARTS over the first molecule, written depth-first.
    smarts: String,
    /// The first molecule's atom behind each SMARTS atom, in SMARTS order.
    smarts_atoms: Vec<usize>,
    /// The time budget ran out: common to all molecules, maybe not largest.
    timed_out: bool,
}

#[pymethods]
impl CommonCore {
    #[getter]
    fn num_atoms(&self) -> usize {
        self.reference_atoms.len()
    }
    #[getter]
    fn num_bonds(&self) -> usize {
        self.reference_bonds.len()
    }
    fn __repr__(&self) -> String {
        format!(
            "CommonCore({:?}, atoms={}, bonds={}, timed_out={})",
            self.smarts,
            self.reference_atoms.len(),
            self.reference_bonds.len(),
            if self.timed_out { "True" } else { "False" }
        )
    }
}

/// The largest substructure common to all ``molecules``, in the first
/// molecule's atom indices. The search is exact: unless ``timed_out`` is set,
/// no larger core exists, and the core's size does not depend on the order
/// of ``molecules`` (which of several equally large cores comes back may).
///
/// ``atoms`` is ``"elements"`` (element only) or ``"exact"`` (charge,
/// aromaticity, isotope and stereo too); ``bonds`` is ``"order"``,
/// ``"aromatic_as_single"`` (aromatic and single bonds match each other) or
/// ``"any"``. ``ring_matches_ring_only`` keeps ring atoms and bonds apart from
/// chain ones, ``complete_rings_only`` drops rings that are only partly
/// shared, and ``connected`` keeps one piece. With these three set and
/// ``atoms="elements"``, ``bonds="aromatic_as_single"`` this asks what
/// RDKit's FMCS asks with ``CompareElements``, ``CompareOrder``,
/// ``ringMatchesRingOnly`` and ``completeRingsOnly``.
///
/// Always answers: when ``timeout`` (seconds, one budget for the whole
/// search) runs out, the best core found so far is returned with
/// ``timed_out`` set, and it may then be smaller than the maximum, or have
/// no bonds at all. ``None`` when the search finished and no bond is common
/// to all molecules.
#[pyfunction]
#[pyo3(signature = (molecules, *, atoms="elements", bonds="order", ring_matches_ring_only=false,
                    complete_rings_only=false, connected=true, timeout=None))]
#[allow(clippy::too_many_arguments)]
fn find_common_core(
    py: Python<'_>,
    molecules: Vec<PyRef<'_, PyMolecule>>,
    atoms: &str,
    bonds: &str,
    ring_matches_ring_only: bool,
    complete_rings_only: bool,
    connected: bool,
    timeout: Option<f64>,
) -> PyResult<Option<CommonCore>> {
    let timeout = timeout_duration(timeout)?;
    if molecules.is_empty() {
        return Err(PyValueError::new_err("at least one molecule is required"));
    }
    let options = mcsplit::McsOptions {
        atoms: match atoms {
            "elements" => mcsplit::AtomComparison::Elements,
            "exact" => mcsplit::AtomComparison::Exact,
            _ => return Err(PyValueError::new_err("atoms must be 'elements' or 'exact'")),
        },
        bonds: match bonds {
            "order" => mcsplit::BondComparison::Order,
            "aromatic_as_single" => mcsplit::BondComparison::AromaticAsSingle,
            "any" => mcsplit::BondComparison::Any,
            _ => {
                return Err(PyValueError::new_err(
                    "bonds must be 'order', 'aromatic_as_single' or 'any'",
                ));
            }
        },
        ring_matches_ring_only,
        complete_rings_only,
        connected,
    };
    let graphs: Vec<_> = molecules.iter().map(|mol| mol.inner.clone()).collect();
    Ok(py.detach(|| {
        mcsplit::find_common_core(&graphs, &options, timeout).map(|core| {
            let (smarts, smarts_atoms) = core.smarts(&graphs[0], &options);
            CommonCore {
                reference_atoms: core.reference_atoms,
                reference_bonds: core.reference_bonds,
                smarts,
                smarts_atoms,
                timed_out: core.timed_out,
            }
        })
    }))
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<CommonCore>()?;
    module.add_function(wrap_pyfunction!(find_common_core, module)?)?;
    module.add_class::<CommonSubgraphMatch>()?;
    module.add_class::<CommonSubgraph>()?;
    module.add_function(wrap_pyfunction!(find_maximum_common_edge_subgraph, module)?)?;
    module.add_function(wrap_pyfunction!(
        find_maximum_common_induced_subgraph,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(find_common_edge_subgraph_multi, module)?)?;
    Ok(())
}
