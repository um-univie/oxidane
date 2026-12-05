//! Explicitly named McSplit objectives; no implicit substitution for RDKit MCS.
use oxidane::graph_algorithms::mcsplit;
use pyo3::exceptions::{PyTimeoutError, PyValueError};
use pyo3::prelude::*;
use std::time::Duration;

use super::{molecule_arg, molecules_arg};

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

/// Atom and bond correspondences between two molecules, as the pairwise
/// searches return them, each side in its own molecule's indices.
///
/// >>> import oxidane as ox
/// >>> match = ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN"))
/// >>> match.num_atoms, match.num_bonds
/// (2, 1)
#[pyclass(module = "oxidane", frozen, get_all)]
pub(super) struct CommonSubgraphMatch {
    /// The number of matched atoms.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN")).num_atoms
    /// 2
    num_atoms: usize,
    /// The number of matched bonds.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN")).num_bonds
    /// 1
    num_bonds: usize,
    /// Matched atoms as ``(atom in a, atom in b)`` pairs, ascending.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN")).atom_mapping
    /// [(0, 0), (1, 1)]
    atom_mapping: Vec<(usize, usize)>,
    /// Matched bonds as ``((a1, a2), (b1, b2))`` pairs, ascending.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN")).bond_mapping
    /// [((0, 1), (0, 1))]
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

/// A common edge subgraph of several molecules, as
/// :func:`find_common_edge_subgraph_multi` returns it, in the first molecule's
/// indices.
///
/// >>> import oxidane as ox
/// >>> common = ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")])
/// >>> common.num_atoms, common.num_bonds
/// (3, 2)
#[pyclass(module = "oxidane", frozen, get_all)]
pub(super) struct CommonSubgraph {
    /// The number of atoms in the common subgraph.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")]).num_atoms
    /// 3
    num_atoms: usize,
    /// The number of bonds in the common subgraph.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")]).num_bonds
    /// 2
    num_bonds: usize,
    /// Atoms of the first molecule in the common subgraph, ascending.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")]).reference_atoms
    /// [0, 1, 2]
    reference_atoms: Vec<usize>,
    /// Bonds of the first molecule in the common subgraph, as ``(a, b)`` with
    /// ``a < b``, ascending.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")]).reference_bonds
    /// [(0, 1), (1, 2)]
    reference_bonds: Vec<Edge>,
    /// Always ``True``: the pairwise reduction depends on the input order and is
    /// not a search for the global maximum.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCO"), ox.Molecule("CCN")]).heuristic
    /// True
    heuristic: bool,
}

/// The maximum common edge subgraph of two molecules: the most bonds that map
/// onto each other with matching elements and bond orders.
///
/// Heavy atoms only. Returns a :class:`CommonSubgraphMatch` with atom and bond
/// correspondences in each molecule's own indices, or ``None`` when no bond is
/// shared. ``timeout`` is in seconds; when it expires ``TimeoutError`` is
/// raised. For a core over many molecules, or with ring rules, use
/// :func:`find_common_core`.
///
/// >>> import oxidane as ox
/// >>> match = ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN"))
/// >>> match.num_bonds, match.atom_mapping
/// (1, [(0, 0), (1, 1)])
#[pyfunction]
#[pyo3(signature = (a, b, *, timeout=None))]
fn find_maximum_common_edge_subgraph(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    timeout: Option<f64>,
) -> PyResult<Option<CommonSubgraphMatch>> {
    let (a, b) = (molecule_arg(a, "a")?, molecule_arg(b, "b")?);
    let timeout = timeout_duration(timeout)?;
    py.detach(|| {
        mcsplit::find_maximum_common_edge_subgraph_with_timeout(&a, &b, timeout)
    })
    .map(|result| result.map(Into::into))
    .map_err(timed_out)
}

/// The maximum common induced subgraph of two molecules: the most atoms whose
/// bonds among themselves agree exactly in both molecules.
///
/// Heavy atoms only, and only atoms that keep at least one matched bond are
/// reported. Returns a :class:`CommonSubgraphMatch` or ``None`` when no bond is
/// shared. ``timeout`` is in seconds; when it expires ``TimeoutError`` is
/// raised.
///
/// >>> import oxidane as ox
/// >>> match = ox.find_maximum_common_induced_subgraph(ox.Molecule("C1CC1"), ox.Molecule("CC(C)C"))
/// >>> match.num_atoms, match.num_bonds
/// (2, 1)
#[pyfunction]
#[pyo3(signature = (a, b, *, timeout=None))]
fn find_maximum_common_induced_subgraph(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    timeout: Option<f64>,
) -> PyResult<Option<CommonSubgraphMatch>> {
    let (a, b) = (molecule_arg(a, "a")?, molecule_arg(b, "b")?);
    let timeout = timeout_duration(timeout)?;
    py.detach(|| {
        mcsplit::find_maximum_common_induced_subgraph_with_timeout(&a, &b, timeout)
    })
    .map(|result| result.map(Into::into))
    .map_err(timed_out)
}

/// A common edge subgraph of two or more molecules, found by reducing them
/// pairwise against the first.
///
/// Fast but heuristic: the result depends on the order of ``molecules`` and
/// need not be the largest. For an exact answer use :func:`find_common_core`.
/// Returns a :class:`CommonSubgraph` in the first molecule's indices, or
/// ``None``. ``timeout`` is one budget in seconds for all pairs; expiry raises
/// ``TimeoutError``.
///
/// >>> import oxidane as ox
/// >>> common = ox.find_common_edge_subgraph_multi([ox.Molecule(s) for s in ["CCCO", "CCCN", "CCCS"]])
/// >>> common.reference_bonds
/// [(0, 1), (1, 2)]
#[pyfunction]
#[pyo3(signature = (molecules, *, timeout=None))]
fn find_common_edge_subgraph_multi(
    py: Python<'_>,
    molecules: &Bound<'_, PyAny>,
    timeout: Option<f64>,
) -> PyResult<Option<CommonSubgraph>> {
    let timeout = timeout_duration(timeout)?;
    let graphs = molecules_arg(molecules, "molecules")?;
    if graphs.len() < 2 {
        return Err(PyValueError::new_err("at least two molecules are required"));
    }
    // Owned Rust values make the long-running search independent of Python objects.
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

/// A substructure common to every molecule of a search, as
/// :func:`find_common_core` returns it, in the first molecule's atom indices.
///
/// >>> import oxidane as ox
/// >>> core = ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")])
/// >>> core
/// CommonCore("[#6]-[#6]", atoms=2, bonds=1, timed_out=False)
#[pyclass(module = "oxidane", get_all, frozen)]
pub(super) struct CommonCore {
    /// Atoms of the first molecule that belong to the core, ascending.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).reference_atoms
    /// [0, 1]
    reference_atoms: Vec<usize>,
    /// Bonds of the first molecule that belong to the core, as ``(a, b)`` with
    /// ``a < b``, ascending.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).reference_bonds
    /// [(0, 1)]
    reference_bonds: Vec<Edge>,
    /// The core as a SMARTS query that every input molecule matches, written
    /// depth-first over the first molecule.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).smarts
    /// '[#6]-[#6]'
    smarts: String,
    /// For each atom of :attr:`smarts`, in SMARTS order, the first molecule's atom
    /// it stands for.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_core([ox.Molecule("OCC"), ox.Molecule("NCC")]).smarts_atoms
    /// [1, 2]
    smarts_atoms: Vec<usize>,
    /// Whether the time budget ran out. A timed-out core is common to all
    /// molecules, but a larger one may exist.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).timed_out
    /// False
    timed_out: bool,
}

#[pymethods]
impl CommonCore {
    /// The number of atoms in the core.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).num_atoms
    /// 2
    #[getter]
    fn num_atoms(&self) -> usize {
        self.reference_atoms.len()
    }
    /// The number of bonds in the core.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).num_bonds
    /// 1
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

/// The largest substructure shared by every molecule, in the first molecule's
/// atom indices, or ``None`` when no bond is shared.
///
/// ``molecules`` is a sequence of :class:`Molecule` (parse SMILES with
/// ``ox.Molecule(smiles)`` first). The search is exact: unless
/// ``core.timed_out`` is set, no larger core exists, and its size does not
/// depend on the order of the molecules.
///
/// ``atoms`` is ``"elements"`` (element only) or ``"exact"`` (also charge,
/// aromaticity, isotope and stereo). ``bonds`` is ``"order"``,
/// ``"aromatic_as_single"`` (aromatic and single bonds match) or ``"any"``.
/// ``ring_matches_ring_only`` keeps ring atoms and bonds apart from chain ones,
/// ``complete_rings_only`` drops rings that are only partly shared, and
/// ``connected`` (default ``True``) asks for one piece. With the two ring
/// options and ``bonds="aromatic_as_single"`` this is what RDKit's FMCS
/// computes with ``ringMatchesRingOnly`` and ``completeRingsOnly``.
///
/// ``timeout`` is one budget in seconds for the whole search. When it runs out,
/// the best core found so far comes back with ``timed_out`` set; it is common
/// to all molecules but may be smaller than the maximum.
///
/// >>> import oxidane as ox
/// >>> series = [ox.Molecule(s) for s in ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1"]]
/// >>> core = ox.find_common_core(series, bonds="aromatic_as_single", timeout=10)
/// >>> core.num_atoms, core.num_bonds, core.timed_out
/// (11, 11, False)
/// >>> all(m.contains(core.smarts) for m in series)
/// True
#[pyfunction]
#[pyo3(signature = (molecules, *, atoms="elements", bonds="order", ring_matches_ring_only=false,
                    complete_rings_only=false, connected=true, timeout=None))]
#[allow(clippy::too_many_arguments)]
fn find_common_core(
    py: Python<'_>,
    molecules: &Bound<'_, PyAny>,
    atoms: &str,
    bonds: &str,
    ring_matches_ring_only: bool,
    complete_rings_only: bool,
    connected: bool,
    timeout: Option<f64>,
) -> PyResult<Option<CommonCore>> {
    let timeout = timeout_duration(timeout)?;
    let graphs = molecules_arg(molecules, "molecules")?;
    if graphs.is_empty() {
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
