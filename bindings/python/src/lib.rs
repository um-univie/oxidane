//! Migrated from um-univie/molecules-py, commit 0f1eaed5e592d00b131da387600146d733628262.
mod common_subgraph;
mod fingerprints;
use oxidane::molecule::descriptors::MolecularDescriptors;
mod aimnet2;
mod graph_edit;
mod inspection;
mod three_d;

use oxidane::atom::Atom;
use oxidane::graph_algorithms::mol_canonization::{
    canonicalize_and_sort_smiles, canonize_mol, canonize_mol_inplace, canonize_mol_perceived,
    canonize_mol_with_atom_classes,
};
use oxidane::io::{
    CompiledSmarts, CxSMARTSPattern, MOLParseError, MoleculeMatchContext, SDFParseError,
    SMARTSMatcher, SMILESParseError, SMILESParser, SmilesParseOptions, ToSMILES, parse_cxsmarts,
};
use oxidane::io::{ReactionRecord, ReactionRecordError};
use oxidane::molecule::base::MoleculeCore;
use oxidane::molecule::draw::{
    Draw, DrawOptions, Highlights, ReactionDrawMode, ReactionDrawOptions, Rgb, reaction_to_svg,
};
use oxidane::molecule::mass_spec::{
    ParentOptions, largest_component, parent_components, parent_smiles,
};
use oxidane::molecule::reaction::ReactionSmarts as RustReaction;
use oxidane::molecule::tautomer::{TautomerRules, normalized_smiles, tautomer_key_from_smiles};
use oxidane::molecule::{MolecularGraph, MolecularGeometry};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyString};
use rayon::prelude::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

fn value_error(error: impl std::fmt::Debug) -> PyErr {
    PyValueError::new_err(format!("{error:?}"))
}

/// A SMILES that does not parse, with the input and the reason.
fn smiles_error(smiles: &str) -> impl Fn(SMILESParseError) -> PyErr + '_ {
    move |error| PyValueError::new_err(format!("cannot parse SMILES {smiles:?}: {error}"))
}

/// Refuses a SMILES with an atom bonded past every valence its element has;
/// see `oxidane::io::check_valences`.
fn check_valence(smiles: &str) -> Result<(), SMILESParseError> {
    check_valence_with(smiles, false)
}

fn check_valence_with(
    smiles: &str,
    ring_closure_after_branch: bool,
) -> Result<(), SMILESParseError> {
    let options = SmilesParseOptions {
        check_valence: true,
        ring_closure_after_branch,
        ..Default::default()
    };
    SMILESParser::parse_smiles_with(smiles, options).map(|_| ())
}

fn svg(py: Python<'_>, raw: String, width: u32, height: u32) -> PyResult<String> {
    if width == 0 || height == 0 {
        return Err(PyValueError::new_err("width and height must be positive"));
    }
    py.import("oxidane._display")?
        .getattr("resize_svg")?
        .call1((raw, width, height))?
        .extract()
}

fn colour(value: &Bound<'_, PyAny>) -> PyResult<Rgb> {
    let invalid = || {
        PyValueError::new_err(format!(
            "invalid colour {value}: use '#rrggbb' or an RGB tuple in [0, 1]"
        ))
    };
    if let Ok(text) = value.extract::<String>() {
        let hex = text.strip_prefix('#').ok_or_else(invalid)?;
        let digits: Vec<u8> = hex
            .chars()
            .map(|c| c.to_digit(16).map(|d| d as u8))
            .collect::<Option<_>>()
            .ok_or_else(invalid)?;
        return match digits[..] {
            [r, g, b] => Ok(Rgb(r * 17, g * 17, b * 17)),
            [r1, r2, g1, g2, b1, b2] => Ok(Rgb(r1 * 16 + r2, g1 * 16 + g2, b1 * 16 + b2)),
            _ => Err(invalid()),
        };
    }
    let (r, g, b) = value.extract::<(f64, f64, f64)>().map_err(|_| invalid())?;
    let channel = |x: f64| {
        if (0.0..=1.0).contains(&x) {
            Ok((x * 255.0).round() as u8)
        } else {
            Err(invalid())
        }
    };
    Ok(Rgb(channel(r)?, channel(g)?, channel(b)?))
}

/// A list of keys (default colour) or a dict from key to colour.
fn coloured<K>(
    value: &Bound<'_, PyAny>,
    key: impl Fn(&Bound<'_, PyAny>) -> PyResult<K>,
) -> PyResult<Vec<(K, Rgb)>> {
    if let Ok(mapping) = value.cast::<pyo3::types::PyDict>() {
        return mapping
            .iter()
            .map(|(k, v)| Ok((key(&k)?, colour(&v)?)))
            .collect();
    }
    value
        .try_iter()?
        .map(|item| Ok((key(&item?)?, Rgb::DEFAULT_HIGHLIGHT)))
        .collect()
}

fn plot(py: Python<'_>, svg: String) -> PyResult<()> {
    py.import("oxidane._display")?
        .getattr("plot_svg")?
        .call1((svg,))?;
    Ok(())
}

/// A molecule argument: an `oxidane.Molecule`, or a SMILES string parsed as
/// `Molecule(smiles)` would parse it.
pub(crate) fn molecule_arg(value: &Bound<'_, PyAny>, name: &str) -> PyResult<MolecularGraph> {
    if let Ok(molecule) = value.extract::<PyRef<'_, PyMolecule>>() {
        return Ok(molecule.inner.clone());
    }
    if let Ok(smiles) = value.extract::<String>() {
        return Ok(PyMolecule::new(&smiles, false, false)?.inner);
    }
    Err(PyTypeError::new_err(format!(
        "{name} must be an oxidane.Molecule or a SMILES string, not {}; \
         parse it with oxidane.Molecule(\"CCO\")",
        type_name(value)
    )))
}

/// A sequence argument of molecules or SMILES strings; see [`molecule_arg`].
pub(crate) fn molecules_arg(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<MolecularGraph>> {
    if value.is_instance_of::<pyo3::types::PyString>() {
        return Err(PyTypeError::new_err(format!(
            "{name} must be a sequence of molecules or SMILES strings, such as \
             [\"CCO\", \"CCN\"], not a single string"
        )));
    }
    let items = value.try_iter().map_err(|_| {
        PyTypeError::new_err(format!(
            "{name} must be a sequence of molecules or SMILES strings, not {}",
            type_name(value)
        ))
    })?;
    items
        .enumerate()
        .map(|(index, item)| molecule_arg(&item?, &format!("{name}[{index}]")))
        .collect()
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .map_or_else(|_| "an unknown type".to_string(), |name| name.to_string())
}

/// Whether `graph` contains `query`, reusing `context` when the caller keeps
/// one for this molecule.
fn contains(
    graph: &MolecularGraph,
    context: Option<&MoleculeMatchContext>,
    query: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let search = |pattern: &CxSMARTSPattern| match context {
        Some(context) if !pattern.is_reaction => {
            SMARTSMatcher::with_context(pattern, graph, context).has_match()
        }
        _ => graph.contains(pattern),
    };
    if let Ok(query) = query.extract::<PyRef<'_, Smarts>>() {
        if query.pattern().is_reaction {
            return Ok(search(query.pattern()));
        }
        // A compiled query brings its symmetry and atom tests along.
        Ok(match context {
            Some(context) => query.compiled.matches(graph, context),
            None => query
                .compiled
                .matches(graph, &MoleculeMatchContext::new(graph)),
        })
    } else if let Ok(source) = query.extract::<String>() {
        Ok(search(&parse_cxsmarts(&source).map_err(value_error)?))
    } else {
        Err(PyTypeError::new_err(
            "query must be a SMARTS string or an oxidane.Smarts; to search for a molecule, pass molecule.to_smarts() or molecule.to_query_smarts()[0]",
        ))
    }
}

fn find_matches(
    graph: &MolecularGraph,
    context: Option<&MoleculeMatchContext>,
    query: &Bound<'_, PyAny>,
    uniquify: bool,
    max_matches: usize,
    use_chirality: bool,
) -> PyResult<Vec<Vec<usize>>> {
    let search = |pattern: &CxSMARTSPattern| {
        if pattern.is_reaction {
            return Err(PyValueError::new_err(
                "expected a molecular SMARTS, not a reaction",
            ));
        }
        let matcher = match context {
            Some(context) => SMARTSMatcher::with_context(pattern, graph, context),
            None => SMARTSMatcher::new(pattern, graph),
        };
        let matcher = if use_chirality {
            matcher
        } else {
            matcher.ignoring_stereo()
        };
        Ok(matcher.find_mappings(uniquify, max_matches))
    };
    if let Ok(query) = query.extract::<PyRef<'_, Smarts>>() {
        if query.pattern().is_reaction {
            return search(query.pattern());
        }
        let owned;
        let context = match context {
            Some(context) => context,
            None => {
                owned = MoleculeMatchContext::new(graph);
                &owned
            }
        };
        let matcher = query.compiled.matcher(graph, context);
        let matcher = if use_chirality {
            matcher
        } else {
            matcher.ignoring_stereo()
        };
        Ok(matcher.find_mappings(uniquify, max_matches))
    } else if let Ok(source) = query.extract::<String>() {
        search(&parse_cxsmarts(&source).map_err(value_error)?)
    } else {
        Err(PyTypeError::new_err(
            "query must be a SMARTS string or an oxidane.Smarts; to search for a molecule, pass molecule.to_smarts() or molecule.to_query_smarts()[0]",
        ))
    }
}

/// A compiled SMARTS (or CxSMARTS) query. Compile once and pass it to
/// :meth:`Molecule.contains` or :meth:`Molecule.find_matches` for every
/// molecule. Invalid SMARTS raises ``ValueError``.
///
/// >>> import oxidane as ox
/// >>> phenol = ox.Smarts("c[OH]")
/// >>> [ox.Molecule(s).contains(phenol) for s in ["c1ccccc1O", "CCO"]]
/// [True, False]
#[pyclass(module = "oxidane")]
struct Smarts {
    compiled: CompiledSmarts,
    source: String,
}

#[pymethods]
impl Smarts {
    #[new]
    fn new(smarts: &str) -> PyResult<Self> {
        Ok(Self {
            compiled: CompiledSmarts::new(parse_cxsmarts(smarts).map_err(value_error)?),
            source: smarts.to_owned(),
        })
    }
    fn __repr__(&self) -> String {
        format!("Smarts({:?})", self.source)
    }
    fn __str__(&self) -> String {
        self.source.clone()
    }
    /// The pattern as it was written.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Smarts("c[OH]").smarts
    /// 'c[OH]'
    #[getter]
    fn smarts(&self) -> String {
        self.source.clone()
    }
    /// The number of query atoms.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Smarts("c1ccccc1").num_atoms()
    /// 6
    fn num_atoms(&self) -> usize {
        self.pattern().atoms.len()
    }
    /// What the query fixes for each atom, as display hints:
    /// ``(atomic number, aromatic, charge, hydrogen count, isotope)`` with
    /// ``None`` where the query leaves it open. OR, NOT and recursive expressions
    /// fix nothing.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Smarts("[#6]=[O-]").atom_properties()
    /// [(6, False, None, None, None), (8, False, -1, None, None)]
    fn atom_properties(&self) -> Vec<inspection::AtomProperties> {
        self.pattern()
            .atoms
            .iter()
            .map(inspection::atom_properties)
            .collect()
    }
    /// The query's bonds as ``(begin, end, symbol)``.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Smarts("[#6]=[#8]").bonds()
    /// [(0, 1, '=')]
    fn bonds(&self) -> Vec<(usize, usize, String)> {
        self.pattern()
            .bonds
            .iter()
            .map(|(a, b, e)| (*a, *b, inspection::bond_symbol(e).to_owned()))
            .collect()
    }
    /// The query's atoms and bonds as a literal :class:`Molecule`, for drawing and
    /// layout.
    ///
    /// Atom *i* is query atom *i*: its element where the query fixes one,
    /// otherwise ``*``, with any charge or isotope the query fixes. A bond the
    /// query leaves open is aromatic between two aromatic atoms and single
    /// otherwise. No hydrogens are added. This is a picture of the query, not a
    /// substitute for it.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Smarts("[#6]=[#8]").as_graph().to_smiles()
    /// '[C]=O'
    fn as_graph(&self) -> PyResult<PyMolecule> {
        Ok(PyMolecule {
            context: OnceLock::new(),
            inner: self.display_graph()?,
        })
    }
    /// A drawing of the query as :meth:`as_graph` lays it out; takes the keyword
    /// arguments of :meth:`Molecule.to_svg`.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Smarts("c1ccccc1[OH]").to_svg().startswith("<svg")
    /// True
    #[pyo3(signature = (**kwargs))]
    fn to_svg(
        &self,
        py: Python<'_>,
        kwargs: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<String> {
        let graph = Py::new(
            py,
            PyMolecule {
                context: OnceLock::new(),
                inner: self.display_graph()?,
            },
        )?;
        graph.bind(py).call_method("to_svg", (), kwargs)?.extract()
    }
    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        self.to_svg(py, None)
    }
}

impl Smarts {
    fn pattern(&self) -> &CxSMARTSPattern {
        self.compiled.pattern()
    }

    fn display_graph(&self) -> PyResult<MolecularGraph> {
        let properties: Vec<_> = self
            .pattern()
            .atoms
            .iter()
            .map(inspection::atom_properties)
            .collect();
        if properties.is_empty() {
            return Err(PyValueError::new_err("query has no atoms"));
        }
        let atomic_numbers: Vec<u8> = properties
            .iter()
            .map(|p| {
                p.0.and_then(|z| u8::try_from(z).ok())
                    .filter(|&z| z <= 118)
                    .unwrap_or(0)
            })
            .collect();
        let charges = properties.iter().map(|p| p.2.unwrap_or(0)).collect();
        let isotopes = properties
            .iter()
            .zip(&atomic_numbers)
            .map(|(p, &z)| p.4.filter(|&i| z != 0 && i > 0))
            .collect();
        let aromatic = |i: usize| properties[i].1;
        let bonds = self
            .pattern()
            .bonds
            .iter()
            .map(|(a, b, e)| {
                let symbol = match inspection::bond_symbol(e) {
                    "~" | "-,:" if aromatic(*a) && aromatic(*b) => ":",
                    "~" | "-,:" => "-",
                    other => other,
                };
                (*a, *b, symbol.to_owned())
            })
            .collect();
        graph_edit::from_graph(
            atomic_numbers,
            bonds,
            Some(charges),
            Some(isotopes),
            None,
            false,
        )
    }
}

/// A molecule parsed from SMILES, with explicit hydrogens after the heavy atoms.
///
/// ``Molecule(smiles)`` parses one SMILES; a dotted SMILES gives one molecule
/// with several components. Parsing fails with ``ValueError`` on invalid
/// SMILES. ``check_valence=True`` also rejects atoms bonded past their
/// element's valences, and ``ring_closure_after_branch=True`` accepts ring
/// closure digits written after a branch, as some toolkits emit.
///
/// Indices are stable: atom *i* is the *i*-th atom of the SMILES, then the
/// hydrogens. Methods that edit the graph return a new molecule. For many
/// SMILES at once, the module-level batch functions (:func:`canonical_smiles`
/// and friends) are much faster than a loop over ``Molecule``.
/// ``PyMolecule`` is the same class under its original name.
///
/// >>> import oxidane as ox
/// >>> mol = ox.Molecule("CCO")
/// >>> mol.num_atoms(), mol.num_heavy_atoms(), mol.molecular_formula()
/// (9, 3, 'C2H6O')
#[pyclass(module = "oxidane")]
struct PyMolecule {
    inner: MolecularGraph,
    /// Ring and aromaticity analysis for substructure search, computed on the
    /// first search and reused by every later one. A molecule is immutable
    /// from Python except through `canonize`, which resets it.
    context: OnceLock<MoleculeMatchContext>,
}

impl PyMolecule {
    fn match_context(&self) -> &MoleculeMatchContext {
        self.context
            .get_or_init(|| MoleculeMatchContext::new(&self.inner))
    }
}

#[pymethods]
impl PyMolecule {
    /// Parse a standard InChI. Fixed-hydrogen and reconnected layers are refused
    /// with ``ValueError``.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule.from_inchi("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3").to_canonical_smiles()
    /// 'OCC'
    #[staticmethod]
    fn from_inchi(inchi: &str) -> PyResult<Self> {
        if inchi
            .split('/')
            .any(|s| s.starts_with('f') || s.starts_with('r'))
        {
            return Err(PyValueError::new_err(
                "fixed-H and reconnected InChI layers are not supported",
            ));
        }
        let parts = MolecularGraph::from_inchi(inchi).map_err(value_error)?;
        if parts.is_empty() {
            return Err(PyValueError::new_err("InChI must contain a molecule"));
        }
        Ok(Self {
            context: OnceLock::new(),
            inner: MolecularGraph::combine(&parts.iter().collect::<Vec<_>>()),
        })
    }
    /// Read a V2000 MOL block, as a string. Hydrogens the block leaves
    /// implicit are added, stereochemistry is read from the wedges and the
    /// coordinates, and aromaticity is perceived. The atom-atom mapping column
    /// becomes the atom classes; see :meth:`atom_classes`.
    ///
    /// >>> import oxidane as ox
    /// >>> block = (
    /// ...     "ethanol\n\n\n"
    /// ...     "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
    /// ...     "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  1  0  0\n"
    /// ...     "    1.2990    0.7500    0.0000 C   0  0  0  0  0  0  0  0  0  2  0  0\n"
    /// ...     "    2.5981    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  3  0  0\n"
    /// ...     "  1  2  1  0\n"
    /// ...     "  2  3  1  0\n"
    /// ...     "M  END\n"
    /// ... )
    /// >>> mol = ox.Molecule.from_molblock(block)
    /// >>> mol.to_canonical_smiles(), mol.atom_classes()[:3]
    /// ('OCC', [1, 2, 3])
    #[staticmethod]
    fn from_molblock(molblock: &str) -> PyResult<Self> {
        let entries = oxidane::io::parse_sdf_file(std::io::Cursor::new(molblock.as_bytes()))
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        if entries.len() != 1 {
            return Err(PyValueError::new_err(format!(
                "expected one MOL block, found {}",
                entries.len()
            )));
        }
        let mut molecules = MolecularGeometry::from_sdf_entries(entries)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(Self {
            context: OnceLock::new(),
            inner: molecules.remove(0).to_graph(),
        })
    }
    /// Whether each atom is an ordinary terminal hydrogen that the SMILES writer
    /// folds into its parent's label.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CO").foldable_hydrogens()
    /// [False, False, True, True, True, True]
    fn foldable_hydrogens(&self) -> Vec<bool> {
        (0..self.inner.len())
            .map(|i| self.inner.hydrogen_folds_into_neighbour(i))
            .collect()
    }
    /// Element symbols in atom order; ``*`` for a wildcard.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C*O").atomic_symbols()[:3]
    /// ['C', '*', 'O']
    fn atomic_symbols(&self) -> Vec<String> {
        (0..self.inner.len())
            .map(|i| self.inner.get_atomic_symbol(i).unwrap_or("*").to_string())
            .collect()
    }
    /// Whether each atom is aromatic, in atom order.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("c1ccccc1O").aromatic_atoms()[:7]
    /// [True, True, True, True, True, True, False]
    fn aromatic_atoms(&self) -> Vec<bool> {
        (0..self.inner.len())
            .map(|i| self.inner.is_atom_aromatic(i))
            .collect()
    }
    /// The 2D layout used for drawing, one ``(x, y)`` per atom in bond-length
    /// units.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("CCO").coordinates_2d())
    /// 9
    fn coordinates_2d(&self) -> Vec<(f64, f64)> {
        self.inner.get_2d_coordinates()
    }
    /// The symmetrized smallest set of smallest rings, as lists of atom indices;
    /// the ring set SMARTS ring predicates use.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("C1CC2CCC1C2").smallest_rings())
    /// 2
    fn smallest_rings(&self) -> Vec<Vec<usize>> {
        oxidane::molecule::topology::smallest_rings(&self.inner)
    }
    /// The number of rotatable bonds: single, not in a ring, between two
    /// non-terminal heavy atoms, excluding amide C-N bonds.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CCCCO").rotatable_bond_count()
    /// 2
    fn rotatable_bond_count(&self) -> usize {
        oxidane::molecule::descriptors::MolecularDescriptors::rotatable_bond_count(&self.inner)
    }
    /// A copy with aromatic bonds written as alternating single and double bonds.
    /// Raises ``ValueError`` when no Kekulé structure exists.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("c1ccccc1O").kekulized().to_smiles()
    /// 'C1=CC=CC=C1O'
    fn kekulized(&self) -> PyResult<Self> {
        use oxidane::molecule::experimental::MoleculeExperimental;
        let mut inner = self.inner.clone();
        inner.kekulize().map_err(PyValueError::new_err)?;
        Ok(Self {
            context: OnceLock::new(),
            inner,
        })
    }
    /// A copy with every tetrahedral and double-bond configuration removed, for
    /// comparing constitutions.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C[C@@H](O)N").without_stereochemistry().to_smiles()
    /// 'CC(O)N'
    fn without_stereochemistry(&self) -> Self {
        let mut inner = self.inner.clone();
        inner.remove_stereochemistry();
        Self {
            context: OnceLock::new(),
            inner,
        }
    }
    /// Tetrahedral stereocentres as ``(atom, label)``.
    ///
    /// Labels are ``R``, ``S``, ``r`` or ``s`` where the CIP rules settle the
    /// configuration and ``?`` otherwise. Centres without a stored configuration
    /// are listed, as ``?``, only with ``include_unassigned=True``, which flags
    /// records whose stereochemistry is incomplete.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C[C@@H](C(=O)O)N").stereocentres()
    /// [(1, 'S')]
    /// >>> ox.Molecule("CC(C)Cc1ccc(cc1)C(C)C(=O)O").stereocentres(include_unassigned=True)
    /// [(10, '?')]
    #[pyo3(signature = (*, include_unassigned=false))]
    fn stereocentres(&self, include_unassigned: bool) -> Vec<(usize, &'static str)> {
        use oxidane::molecule::cip::CipConfig;
        self.inner
            .tetrahedral_stereocentres(include_unassigned)
            .into_iter()
            .map(|c| {
                let label = match c.cip {
                    Some(CipConfig::R) => "R",
                    Some(CipConfig::S) => "S",
                    Some(CipConfig::PseudoR) => "r",
                    Some(CipConfig::PseudoS) => "s",
                    _ => "?",
                };
                (c.atom, label)
            })
            .collect()
    }
    /// The stored tetrahedral tag of every atom: 1 or 2 for the two
    /// configurations, relative to the atom's neighbours in index order, and 0 for
    /// none. Use :meth:`stereocentres` for CIP labels.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C[C@@H](O)N").tetrahedral_tags()[:3]
    /// [0, 2, 0]
    fn tetrahedral_tags(&self) -> Vec<u16> {
        use oxidane::molecule::chirality::ChiralClass;
        (0..self.inner.len())
            .map(|i| match self.inner.get_chiral_class(i) {
                ChiralClass::TH(n) => n as u16,
                _ => 0,
            })
            .collect()
    }
    /// A copy with atom ``atom`` given tetrahedral tag ``tag``: 1 or 2 for the
    /// two configurations, relative to the neighbours in index order, or 0 to
    /// clear it. See :meth:`tetrahedral_tags`.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CC(C(=O)O)N").with_tetrahedral_tag(1, 1).stereocentres()
    /// [(1, 'R')]
    fn with_tetrahedral_tag(&self, atom: usize, tag: u8) -> PyResult<Self> {
        use oxidane::molecule::chirality::ChiralClass;
        if atom >= self.inner.len() || tag > 2 {
            return Err(PyValueError::new_err(
                "invalid atom index or tetrahedral tag",
            ));
        }
        let mut inner = self.inner.clone();
        inner.initialize_chiral_classes();
        inner.chiral_classes_mut().unwrap()[atom] = if tag == 0 {
            ChiralClass::None
        } else {
            ChiralClass::TH(tag)
        };
        Ok(Self {
            context: OnceLock::new(),
            inner,
        })
    }
    /// Build a molecule from element numbers and bonds exactly as given, without
    /// perceiving aromaticity or adding hydrogens.
    ///
    /// ``bonds`` holds ``(begin, end, symbol)`` with the symbols of
    /// :meth:`bonds`. ``hydrogens`` gives each atom's hydrogen count; ``None``
    /// entries take the valence model's count, and the hydrogens are appended
    /// after all given atoms. ``check_valence`` rejects impossible valences.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule.from_graph([6, 8], [(0, 1, "=")], hydrogens=[None, None]).to_canonical_smiles()
    /// 'O=C'
    #[staticmethod]
    #[pyo3(signature = (atomic_numbers, bonds, *, charges=None, isotopes=None, hydrogens=None, check_valence=true))]
    fn from_graph(
        atomic_numbers: Vec<u8>,
        bonds: Vec<(usize, usize, String)>,
        charges: Option<Vec<i8>>,
        isotopes: Option<Vec<Option<u16>>>,
        hydrogens: Option<Vec<Option<u8>>>,
        check_valence: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            context: OnceLock::new(),
            inner: graph_edit::from_graph(
                atomic_numbers,
                bonds,
                charges,
                isotopes,
                hydrogens,
                check_valence,
            )?,
        })
    }

    /// A copy with the ordinary hydrogens moved after every other atom.
    ///
    /// The other atoms keep their relative order, so their indices become what a
    /// hydrogen-suppressed toolkit would assign. Stereo is kept unless
    /// ``drop_stereo=True``.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("[H]C([H])([H])O").with_hydrogens_last().atomic_symbols()
    /// ['C', 'O', 'H', 'H', 'H', 'H']
    #[pyo3(signature = (*, drop_stereo=false))]
    fn with_hydrogens_last(&self, drop_stereo: bool) -> PyResult<Self> {
        Ok(Self {
            context: OnceLock::new(),
            inner: graph_edit::hydrogens_last(&self.inner, drop_stereo)?,
        })
    }

    /// Whether each atom is an ordinary hydrogen: no isotope or charge, one bond,
    /// to a non-hydrogen.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("[2H]OC").plain_hydrogens()
    /// [False, False, False, True, True, True]
    fn plain_hydrogens(&self) -> Vec<bool> {
        (0..self.inner.len())
            .map(|i| graph_edit::plain_hydrogen(&self.inner, i))
            .collect()
    }

    /// A new molecule made of the given atoms, in the given order.
    ///
    /// ``bonds`` restricts which bonds are kept (in this molecule's indices).
    /// Hydrogens are not filled in, so cut atoms become radicals;
    /// ``include_hydrogens=True`` also takes the ordinary hydrogens bonded to the
    /// chosen atoms. ``drop_stereo=True`` discards stereo tags.
    ///
    /// >>> import oxidane as ox
    /// >>> ethanol = ox.Molecule("CCO")
    /// >>> ethanol.subgraph([0, 1, 2], include_hydrogens=True).to_canonical_smiles()
    /// 'OCC'
    #[pyo3(signature = (atoms, *, bonds=None, drop_stereo=false, include_hydrogens=false))]
    fn subgraph(
        &self,
        atoms: Vec<usize>,
        bonds: Option<Vec<(usize, usize)>>,
        drop_stereo: bool,
        include_hydrogens: bool,
    ) -> PyResult<Self> {
        let atoms = if include_hydrogens {
            for &atom in &atoms {
                if atom >= self.inner.len() {
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!(
                        "atom index {atom} out of range"
                    )));
                }
            }
            graph_edit::with_attached_hydrogens(&self.inner, &atoms)
        } else {
            atoms
        };
        let bonds = match (bonds, include_hydrogens) {
            (Some(mut bonds), true) => {
                for &h in &atoms {
                    if graph_edit::plain_hydrogen(&self.inner, h) {
                        let parent = self.inner.atom_bonds()[h][0].target();
                        if atoms.contains(&parent) {
                            bonds.push((parent, h));
                        }
                    }
                }
                bonds.sort_unstable();
                bonds.dedup();
                Some(bonds)
            }
            (bonds, _) => bonds,
        };
        Ok(Self {
            context: OnceLock::new(),
            inner: graph_edit::subgraph(&self.inner, &atoms, bonds, drop_stereo)?,
        })
    }

    /// The disjoint union of two molecules. The other molecule's atom indices are
    /// shifted by ``self.num_atoms()``.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C").combine(ox.Molecule("O")).to_canonical_smiles()
    /// 'C.O'
    fn combine(&self, other: &PyMolecule) -> Self {
        Self {
            context: OnceLock::new(),
            inner: MolecularGraph::combine(&[&self.inner, &other.inner]),
        }
    }

    /// A copy with a bond added, or its order changed; atom indices are kept.
    ///
    /// ``order`` is a bond symbol from :meth:`bonds`. ``adjust_hydrogens=True``
    /// takes or returns the hydrogens the change in valence needs, as a
    /// hydrogen-suppressed toolkit would; a hydrogen that leaves a stereocentre
    /// hands its place to the new partner. ``check_valence`` rejects impossible
    /// valences, and ``drop_stereo=True`` discards stereo tags.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CCCC").with_bond(0, 3, adjust_hydrogens=True).to_canonical_smiles()
    /// 'C1CCC1'
    #[pyo3(signature = (begin, end, order="-", *, check_valence=true, drop_stereo=false, adjust_hydrogens=false))]
    fn with_bond(
        &self,
        begin: usize,
        end: usize,
        order: &str,
        check_valence: bool,
        drop_stereo: bool,
        adjust_hydrogens: bool,
    ) -> PyResult<Self> {
        if adjust_hydrogens {
            let order = graph_edit::parse_bond_order(order)?;
            return Ok(Self {
                context: OnceLock::new(),
                inner: graph_edit::rebond_adjusting_hydrogens(
                    &self.inner,
                    begin,
                    end,
                    Some(order),
                    check_valence,
                    drop_stereo,
                )?,
            });
        }
        Ok(Self {
            context: OnceLock::new(),
            inner: graph_edit::with_bond(
                &self.inner,
                begin,
                end,
                order,
                check_valence,
                drop_stereo,
            )?,
        })
    }

    /// A copy with an existing bond removed; no atom is removed or renumbered.
    /// ``adjust_hydrogens=True`` gives each end the hydrogen it needs.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CCCC").without_bond(1, 2, adjust_hydrogens=True).to_canonical_smiles()
    /// 'CC.CC'
    #[pyo3(signature = (begin, end, *, drop_stereo=false, adjust_hydrogens=false))]
    fn without_bond(
        &self,
        begin: usize,
        end: usize,
        drop_stereo: bool,
        adjust_hydrogens: bool,
    ) -> PyResult<Self> {
        if adjust_hydrogens {
            if !self
                .inner
                .atom_bonds()
                .get(begin)
                .is_some_and(|b| b.iter().any(|b| b.target() == end))
            {
                return Err(PyValueError::new_err("bond does not exist"));
            }
            return Ok(Self {
                context: OnceLock::new(),
                inner: graph_edit::rebond_adjusting_hydrogens(
                    &self.inner,
                    begin,
                    end,
                    None,
                    false,
                    drop_stereo,
                )?,
            });
        }
        Ok(Self {
            context: OnceLock::new(),
            inner: graph_edit::without_bond(&self.inner, begin, end, drop_stereo)?,
        })
    }

    /// A copy with hydrogens appended wherever the valence model expects more;
    /// existing atom indices are kept.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule.from_graph([6], []).with_hydrogens().molecular_formula()
    /// 'CH4'
    #[pyo3(signature = (*, drop_stereo=false))]
    fn with_hydrogens(&self, drop_stereo: bool) -> PyResult<Self> {
        Ok(Self {
            context: OnceLock::new(),
            inner: graph_edit::with_hydrogens(&self.inner, drop_stereo)?,
        })
    }

    /// ``ring_closure_after_branch=True`` also reads a ring-closure label
    /// written after a branch (``c(O)2``), as RDKit does; it closes on the
    /// atom the branch hangs from. Off by default, as OpenSMILES requires.
    #[new]
    #[pyo3(signature = (smiles, *, check_valence=false, ring_closure_after_branch=false))]
    fn new(smiles: &str, check_valence: bool, ring_closure_after_branch: bool) -> PyResult<Self> {
        if check_valence {
            check_valence_with(smiles.trim(), ring_closure_after_branch)
                .map_err(smiles_error(smiles))?;
        }
        // Keep every dot-separated component, including counterions.
        let options = SmilesParseOptions {
            ring_closure_after_branch,
            ..Default::default()
        };
        let molecules = MolecularGraph::from_smiles_with(smiles.trim(), options)
            .map_err(smiles_error(smiles))?;
        if molecules.is_empty() {
            return Err(PyValueError::new_err("SMILES must contain a molecule"));
        }
        let references = molecules.iter().collect::<Vec<_>>();
        Ok(Self {
            context: OnceLock::new(),
            inner: MolecularGraph::combine(&references),
        })
    }
    /// SMILES in this molecule's atom order, not canonical; use
    /// :meth:`to_canonical_smiles` to compare molecules. ``atom_classes=True``
    /// writes each atom's class, the atom map of a reaction, as in ``[CH3:1]``.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C(O)C").to_smiles()
    /// 'C(O)C'
    /// >>> ox.Molecule("[CH3:1][OH:2]").to_smiles(atom_classes=True)
    /// '[CH3:1][OH:2]'
    #[pyo3(signature = (*, atom_classes=false))]
    fn to_smiles(&self, atom_classes: bool) -> String {
        if atom_classes {
            self.inner.to_smiles_with_atom_classes()
        } else {
            self.inner.to_smiles()
        }
    }
    /// Each atom's class, the number after the colon in ``[CH3:1]`` that
    /// reaction databases use as the atom map; ``None`` for an atom without
    /// one. Classes are no part of the molecule: :meth:`to_canonical_smiles`
    /// and every comparison ignore them unless asked.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("[CH3:1]O").atom_classes()[:2]
    /// [1, None]
    fn atom_classes(&self) -> Vec<Option<usize>> {
        let classes = self.inner.atom_classes().as_ref();
        (0..self.inner.number_of_atoms())
            .map(|atom| {
                classes
                    .and_then(|classes| classes.get(atom).copied())
                    .filter(|&class| class > 0)
            })
            .collect()
    }
    /// A copy with the given atom classes, in atom order. A shorter list sets
    /// the first atoms and clears the rest; ``None`` or ``0`` clears an atom's
    /// class.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CO").with_atom_classes([3, 4]).to_smiles(atom_classes=True)
    /// '[CH3:3][OH:4]'
    fn with_atom_classes(&self, classes: Vec<Option<usize>>) -> PyResult<Self> {
        let count = self.inner.number_of_atoms();
        if classes.len() > count {
            return Err(PyValueError::new_err(format!(
                "{} atom classes for a molecule of {count} atoms",
                classes.len()
            )));
        }
        let mut inner = self.inner.clone();
        let mut all = vec![0usize; count];
        for (slot, class) in all.iter_mut().zip(classes) {
            *slot = class.unwrap_or(0);
        }
        *inner.atom_classes_mut() = all.iter().any(|&class| class > 0).then_some(all);
        Ok(Self {
            context: OnceLock::new(),
            inner,
        })
    }
    /// This molecule's parent compound, as :func:`parent_compound` describes
    /// it, as a molecule. Atom classes stay on the atoms they were on, so a
    /// caller can follow each atom into the parent: give every atom its index
    /// plus one with :meth:`with_atom_classes` and read :meth:`atom_classes`
    /// back. Hydrogens added or moved carry no class, nor does an atom whose
    /// component was dropped as a counterion. ``inorganic=True`` standardizes
    /// a record without carbon too, as a structure database does.
    /// ``natural_isotopes=True`` removes isotope labels that name the
    /// element's most abundant isotope (see :meth:`without_natural_isotopes`);
    /// pass ``False`` to keep every label as read.
    ///
    /// >>> import oxidane as ox
    /// >>> salt = ox.Molecule("CC(=O)[O-].[Na+]")
    /// >>> parent = salt.with_atom_classes([1, 2, 3, 4, 5]).parent(tautomer=False)
    /// >>> parent.to_smiles(atom_classes=True)
    /// '[OH:4][C:2](=[O:3])[CH3:1]'
    #[pyo3(signature = (*, disconnect_metals=true, neutralize=true, strip_salts=true, tautomer=true, inorganic=false, natural_isotopes=true))]
    fn parent(
        &self,
        disconnect_metals: bool,
        neutralize: bool,
        strip_salts: bool,
        tautomer: bool,
        inorganic: bool,
        natural_isotopes: bool,
    ) -> PyResult<Self> {
        let mut options = ParentOptions::default();
        options.disconnect_metals = disconnect_metals;
        options.neutralize = neutralize;
        options.strip_salts = strip_salts;
        options.tautomer = tautomer;
        options.inorganic = inorganic;
        options.natural_isotopes = natural_isotopes;
        let components = self.inner.split_components().map_err(value_error)?;
        let parents = parent_components(components, &options);
        Ok(Self {
            context: OnceLock::new(),
            inner: MolecularGraph::combine(&parents.iter().collect::<Vec<_>>()),
        })
    }
    /// The largest component, as RDKit's ``LargestFragmentChooser`` picks it:
    /// the most atoms, hydrogens counted, then the greatest molecular weight,
    /// then the first canonical SMILES. Atom classes are kept.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CC(=O)[O-].[Na+].O").largest_fragment().to_canonical_smiles()
    /// 'O=C([O-])C'
    fn largest_fragment(&self) -> PyResult<Self> {
        let components = self.inner.split_components().map_err(value_error)?;
        Ok(Self {
            context: OnceLock::new(),
            inner: largest_component(components).unwrap_or_else(|| self.inner.clone()),
        })
    }
    /// A copy without the isotope labels that name the element's most
    /// abundant isotope. ``[39K+]`` and ``[12CH4]`` say what an unlabelled atom
    /// is taken to be already; ``[13C]``, ``[2H]`` and ``[18F]`` are kept,
    /// since tracers, internal standards and radiotracers are compounds of
    /// their own. :meth:`without_isotopes` removes every label.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("[39K+].[13CH3][12CH2]O").without_natural_isotopes().to_canonical_smiles()
    /// 'OC[13CH3].[K+]'
    fn without_natural_isotopes(&self) -> Self {
        let mut inner = self.inner.clone();
        inner.remove_natural_isotope_labels();
        Self {
            context: OnceLock::new(),
            inner,
        }
    }
    /// A copy with every isotope label removed.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("[13CH3][2H]").without_isotopes().to_canonical_smiles()
    /// 'C'
    fn without_isotopes(&self) -> Self {
        let mut inner = self.inner.clone();
        *inner.isotopes_mut() = None;
        Self {
            context: OnceLock::new(),
            inner,
        }
    }
    /// A readable SMARTS query over the heavy atoms, written as
    /// :func:`find_common_core` writes a core, and the molecule atom behind each
    /// query atom.
    ///
    /// ``atoms="elements"`` leaves hydrogens and charge open (``[#6]``);
    /// ``"exact"`` fixes them. ``bonds`` is ``"order"``,
    /// ``"aromatic_as_single"`` or ``"any"``.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C[C@@H](C(=O)O)N").to_query_smarts()
    /// ('[#6]-[#6](-[#6](=[#8])-[#8])-[#7]', [0, 1, 2, 3, 4, 5])
    #[pyo3(signature = (*, atoms="elements", bonds="order"))]
    fn to_query_smarts(&self, atoms: &str, bonds: &str) -> PyResult<(String, Vec<usize>)> {
        use oxidane::graph_algorithms::mcsplit::{
            AtomComparison, BondComparison, CommonCore, McsOptions,
        };
        let options = McsOptions {
            atoms: match atoms {
                "elements" => AtomComparison::Elements,
                "exact" => AtomComparison::Exact,
                _ => return Err(PyValueError::new_err("atoms must be 'elements' or 'exact'")),
            },
            bonds: match bonds {
                "order" => BondComparison::Order,
                "aromatic_as_single" => BondComparison::AromaticAsSingle,
                "any" => BondComparison::Any,
                _ => {
                    return Err(PyValueError::new_err(
                        "bonds must be 'order', 'aromatic_as_single' or 'any'",
                    ));
                }
            },
            ..Default::default()
        };
        let heavy: Vec<usize> = (0..self.inner.len())
            .filter(|&i| {
                self.inner.atomic_numbers()[i] != 1 || !graph_edit::plain_hydrogen(&self.inner, i)
            })
            .collect();
        if heavy.is_empty() {
            return Err(PyValueError::new_err("no atoms to query"));
        }
        let keep: std::collections::HashSet<usize> = heavy.iter().copied().collect();
        let mut reference_bonds = Vec::new();
        let mut observed_orders = Vec::new();
        for (a, neighbours) in self.inner.atom_bonds().iter().enumerate() {
            for bond in neighbours {
                let b = bond.target();
                if a < b && keep.contains(&a) && keep.contains(&b) {
                    reference_bonds.push((a, b));
                    observed_orders.push(vec![bond.bond_order()]);
                }
            }
        }
        let core = CommonCore {
            reference_atoms: heavy,
            reference_bonds,
            timed_out: false,
            observed_orders,
        };
        Ok(core.smarts(&self.inner, &options))
    }
    /// A SMARTS query whose atom *i* is this molecule's atom *i*, explicit
    /// hydrogens and stereo included, so match mappings refer to known positions.
    /// ``drop_stereo=True`` leaves stereo out. The text is deterministic for a
    /// given atom order but not canonical.
    ///
    /// >>> import oxidane as ox
    /// >>> alanine = ox.Molecule("C[C@@H](C(=O)O)N")
    /// >>> alanine.contains(alanine.to_smarts()), ox.Molecule("C[C@H](C(=O)O)N").contains(alanine.to_smarts())
    /// (True, False)
    #[pyo3(signature = (*, drop_stereo=false))]
    fn to_smarts(&self, drop_stereo: bool) -> PyResult<String> {
        self.inner
            .to_smarts(drop_stereo)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
    /// A copy with the atoms in canonical order; this molecule is unchanged.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C(O)C").canonize_mol().to_smiles()
    /// 'OCC'
    fn canonize_mol(&self) -> Self {
        Self {
            context: OnceLock::new(),
            inner: canonize_mol(&self.inner),
        }
    }
    /// Renumber this molecule's atoms into canonical order, in place. Returns
    /// ``None``; use :meth:`canonize_mol` for a renumbered copy.
    ///
    /// >>> import oxidane as ox
    /// >>> mol = ox.Molecule("C(O)C")
    /// >>> mol.canonize()
    /// >>> mol.to_smiles()
    /// 'OCC'
    fn canonize(&mut self) {
        canonize_mol_inplace(&mut self.inner);
        self.context = OnceLock::new();
    }
    /// This molecule's canonical SMILES; the same string :func:`canonical_smiles`
    /// gives for its SMILES.
    ///
    /// ``atom_classes=True`` writes the atom classes too, the atom map of a
    /// reaction participant. The string is then canonical for the mapped
    /// molecule: atoms the graph cannot tell apart, such as the two methyls of
    /// ``[CH3:1]C([CH3:2])O``, are placed by their classes, so every writing
    /// of one mapped molecule gives one string. Without classes it is the
    /// plain canonical SMILES.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C(O)C").to_canonical_smiles()
    /// 'OCC'
    /// >>> ox.Molecule("[CH3:2]C([CH3:1])O").to_canonical_smiles(atom_classes=True)
    /// 'OC([CH3:1])[CH3:2]'
    #[pyo3(signature = (*, atom_classes=false))]
    fn to_canonical_smiles(&self, atom_classes: bool) -> PyResult<String> {
        if !atom_classes {
            return canonicalize_and_sort_smiles(&self.inner.to_smiles(), true)
                .map_err(value_error);
        }
        let parts = MolecularGraph::from_smiles(&self.inner.to_smiles_with_atom_classes())
            .map_err(value_error)?;
        let mut written: Vec<String> = parts
            .iter()
            .map(|part| canonize_mol_with_atom_classes(part).to_smiles_with_atom_classes())
            .collect();
        written.sort();
        Ok(written.join("."))
    }
    /// The atoms in the order :meth:`to_canonical_smiles` writes them, as this
    /// molecule's atom indices. Hydrogens folded into an ``H`` count are not
    /// written and not listed.
    ///
    /// Position *i* of the list is the *i*-th atom of the canonical SMILES, so
    /// data held per atom, such as an atom map or a spectrum assignment, can be
    /// carried into the canonical order.
    ///
    /// >>> import oxidane as ox
    /// >>> mol = ox.Molecule("C(O)C")
    /// >>> mol.to_canonical_smiles(), mol.canonical_smiles_atom_order()
    /// ('OCC', [1, 0, 2])
    fn canonical_smiles_atom_order(&self) -> PyResult<Vec<usize>> {
        let count = self.inner.number_of_atoms();
        let mut tagged = self.inner.clone();
        *tagged.atom_classes_mut() = Some((1..=count).collect());
        // The same route as `to_canonical_smiles`: written, read back, each
        // component canonized, the components sorted by their plain SMILES.
        // The classes ride along with their atoms and only label the result.
        let parts = MolecularGraph::from_smiles(&tagged.to_smiles_with_atom_classes())
            .map_err(value_error)?;
        let mut components: Vec<(String, MolecularGraph)> = parts
            .into_iter()
            .map(|part| {
                let canonical = canonize_mol_perceived(&part);
                (canonical.to_smiles(), canonical)
            })
            .collect();
        components.sort_by(|left, right| left.0.cmp(&right.0));
        let mut order = Vec::new();
        for (_, component) in &components {
            let tags = component.atom_classes().clone().unwrap_or_default();
            order.extend(
                component
                    .smiles_atom_order()
                    .into_iter()
                    .filter_map(|atom| tags.get(atom).copied())
                    .filter(|&tag| tag > 0)
                    .map(|tag| tag - 1),
            );
        }
        Ok(order)
    }
    /// This molecule's tautomer key; the same string :func:`tautomer_key` gives
    /// for its SMILES, with the same options.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("Oc1ccccn1").tautomer_key() == ox.tautomer_key("O=c1[nH]cccc1")
    /// True
    #[pyo3(signature = (*, carbon_endpoints=false, ionizable_endpoints=true, charge_reduced=false))]
    fn tautomer_key(
        &self,
        carbon_endpoints: bool,
        ionizable_endpoints: bool,
        charge_reduced: bool,
    ) -> PyResult<String> {
        let rules = key_rules(carbon_endpoints, ionizable_endpoints, charge_reduced);
        tautomer_key_from_smiles(&self.inner.to_smiles(), &rules).map_err(value_error)
    }
    /// This molecule's canonical tautomer as SMILES; the same string
    /// :func:`canonical_tautomer` gives for its SMILES.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("Oc1ccccn1").canonical_tautomer()
    /// 'O=c1[nH]cccc1'
    #[pyo3(signature = (*, carbon_endpoints=false, ionizable_endpoints=false))]
    fn canonical_tautomer(
        &self,
        carbon_endpoints: bool,
        ionizable_endpoints: bool,
    ) -> PyResult<String> {
        let rules = tautomer_rules(carbon_endpoints, ionizable_endpoints);
        normalized_smiles(&self.inner.to_smiles(), &rules).map_err(value_error)
    }

    /// Whether the molecule contains a SMARTS pattern given as a string. Invalid
    /// SMARTS raises ``ValueError``. Same as :meth:`contains` with a string.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("c1ccccc1O").contains_smarts("c[OH]")
    /// True
    fn contains_smarts(&self, smarts: &str) -> PyResult<bool> {
        let pattern = parse_cxsmarts(smarts).map_err(value_error)?;
        Ok(if pattern.is_reaction {
            self.inner.contains(&pattern)
        } else {
            SMARTSMatcher::with_context(&pattern, &self.inner, self.match_context()).has_match()
        })
    }
    /// Whether the molecule contains a SMARTS pattern.
    ///
    /// ``query`` is a SMARTS string or a compiled :class:`Smarts`; compile a query
    /// you run on many molecules once. Invalid SMARTS raises ``ValueError``.
    ///
    /// >>> import oxidane as ox
    /// >>> acid = ox.Smarts("[CX3](=O)[OX2H1]")
    /// >>> ox.Molecule("CC(=O)O").contains(acid), ox.Molecule("CCO").contains(acid)
    /// (True, False)
    fn contains(&self, query: &Bound<'_, PyAny>) -> PyResult<bool> {
        contains(&self.inner, Some(self.match_context()), query)
    }

    /// Every match of a SMARTS pattern, as lists of molecule atoms in query order.
    ///
    /// ``query`` is a SMARTS string or a compiled :class:`Smarts`. The first entry
    /// of each match is the atom the query's first atom matched. By default
    /// mappings onto the same set of atoms are reported once; ``uniquify=False``
    /// keeps symmetric mappings. ``max_matches`` caps the number of results (it is
    /// not a time limit), and ``use_chirality=False`` ignores stereo in the query.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CC(=O)Nc1ccc(O)cc1").find_matches("[CX3](=O)[NX3]")
    /// [[1, 2, 3]]
    /// >>> len(ox.Molecule("c1ccccc1").find_matches("c1ccccc1", uniquify=False))
    /// 12
    #[pyo3(signature = (query, *, uniquify=true, max_matches=1000, use_chirality=true))]
    fn find_matches(
        &self,
        query: &Bound<'_, PyAny>,
        uniquify: bool,
        max_matches: usize,
        use_chirality: bool,
    ) -> PyResult<Vec<Vec<usize>>> {
        find_matches(
            &self.inner,
            Some(self.match_context()),
            query,
            uniquify,
            max_matches,
            use_chirality,
        )
    }

    /// The Hill formula, with explicit isotope labels. ``charge=True`` appends the
    /// net charge as RDKit writes it (``C2H3O2-``, ``H4N+``, ``C6H5+2``).
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CC(=O)[O-]").molecular_formula(charge=True)
    /// 'C2H3O2-'
    #[pyo3(signature = (*, charge=false))]
    fn molecular_formula(&self, charge: bool) -> String {
        let mut formula = self.inner.molecular_formula().to_string();
        let net: i64 = self.inner.charges().iter().map(|&q| q as i64).sum();
        if charge && net != 0 {
            formula.push(if net > 0 { '+' } else { '-' });
            if net.abs() > 1 {
                formula.push_str(&net.abs().to_string());
            }
        }
        formula
    }

    /// The sum of the neutral atoms' monoisotopic masses, with exact masses for
    /// labelled isotopes. NaN if a written isotope has no tabulated mass;
    /// wildcards count zero. For a charged species use :meth:`ion_mass`.
    ///
    /// >>> import oxidane as ox
    /// >>> round(ox.Molecule("CCO").monoisotopic_mass(), 6)
    /// 46.041865
    fn monoisotopic_mass(&self) -> f64 {
        self.inner.monoisotopic_mass()
    }

    /// The monoisotopic mass of the species as charged: :meth:`monoisotopic_mass`
    /// less one electron mass per positive charge, plus one per negative. Equal
    /// to :meth:`monoisotopic_mass` for a neutral molecule. Use it for m/z.
    ///
    /// >>> import oxidane as ox
    /// >>> round(ox.Molecule("C[NH3+]").ion_mass(), 6)
    /// 32.049476
    fn ion_mass(&self) -> f64 {
        oxidane::molecule::mass_spec::ion_mass(&self.inner)
    }

    /// The average molecular weight in g/mol from standard atomic weights, with
    /// exact masses for labelled isotopes. Americium and heavier count at the
    /// mass of their longest-lived nuclide. NaN if a written isotope has no
    /// tabulated mass.
    ///
    /// >>> import oxidane as ox
    /// >>> round(ox.Molecule("CCO").molecular_weight(), 3)
    /// 46.068
    fn molecular_weight(&self) -> f64 {
        oxidane::molecule::descriptors::MolecularDescriptors::molecular_weight(&self.inner)
    }

    /// The net formal charge of the molecule.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CC(=O)[O-]").formal_charge()
    /// -1
    fn formal_charge(&self) -> i32 {
        // Widen before summing: a disconnected input may have many charged atoms.
        self.inner
            .charges()
            .iter()
            .map(|&charge| i32::from(charge))
            .sum()
    }

    /// The number of atoms, including the hydrogens added during parsing.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CCO").num_atoms()
    /// 9
    fn num_atoms(&self) -> usize {
        self.inner.number_of_atoms()
    }

    /// The number of atoms other than hydrogen.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CCO").num_heavy_atoms()
    /// 3
    fn num_heavy_atoms(&self) -> usize {
        self.inner
            .atomic_numbers()
            .iter()
            .filter(|&&z| z > 1)
            .count()
    }

    /// Atomic numbers in atom order, hydrogens included; 0 for a wildcard.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CO").atomic_numbers()
    /// [6, 8, 1, 1, 1, 1]
    fn atomic_numbers(&self) -> Vec<u16> {
        self.inner
            .atomic_numbers()
            .iter()
            .map(|&z| u16::from(z))
            .collect()
    }

    /// Formal charges in atom order.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C[NH3+]").charges()[:2]
    /// [0, 1]
    fn charges(&self) -> Vec<i8> {
        self.inner.charges().to_vec()
    }

    /// Explicit isotope labels in atom order; ``None`` for an unlabelled atom.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("[13CH4]").isotopes()[:2]
    /// [13, None]
    fn isotopes(&self) -> Vec<Option<u16>> {
        (0..self.inner.number_of_atoms())
            .map(|i| self.inner.get_isotope(i))
            .collect()
    }

    /// Every bond once, as ``(begin, end, symbol)`` with ``begin < end``.
    ///
    /// Symbols are ``-``, ``=``, ``#``, ``:``, ``$``, the directional ``/`` and
    /// ``\\``, and ``->`` or ``<-`` for a dative bond, read from ``begin``:
    /// ``->`` when ``begin`` gives the electron pair.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("C=O").bonds()[0]
    /// (0, 1, '=')
    fn bonds(&self) -> Vec<(usize, usize, String)> {
        let mut bonds = Vec::new();
        for (begin, neighbours) in self.inner.atom_bonds().iter().enumerate() {
            for bond in neighbours {
                if begin < bond.target() {
                    bonds.push((begin, bond.target(), bond.bond_order().to_string()));
                }
            }
        }
        bonds.sort_unstable();
        bonds
    }

    /// A 2D drawing as SVG text, without importing IPython.
    ///
    /// ``highlight_atoms`` is a list of atom indices (default colour) or a dict
    /// from index to colour. ``highlight_bonds`` is ``None`` (bonds whose atoms
    /// share a highlight colour), a list of ``(i, j)`` pairs or a dict from pair
    /// to colour. Colours are ``"#rgb"``, ``"#rrggbb"`` or an RGB tuple of floats
    /// in [0, 1]. ``atom_notes`` maps indices to short text beside the atom,
    /// ``atom_labels`` to text drawn in place of the symbol, and
    /// ``atom_indices=True`` numbers the heavy atoms. ``coordinates`` draws given
    /// ``(x, y)`` positions instead of the generated layout. ``font_size``,
    /// ``stroke_width``, ``bond_length`` and ``padding`` are in pixels.
    /// ``atom_colors=False`` draws all labels in the bond colour,
    /// ``background=False`` leaves the background transparent, ``note_scale``
    /// sets the note size relative to labels, and ``fold_stereo_hydrogens=True``
    /// hides a stereocentre's hydrogen when another substituent can carry the
    /// wedge.
    ///
    /// >>> import oxidane as ox
    /// >>> aspirin = ox.Molecule("CC(=O)Oc1ccccc1C(=O)O")
    /// >>> svg = aspirin.to_svg(highlight_atoms=[1, 2, 3], atom_notes={1: "ester"})
    /// >>> svg.startswith("<svg"), "ester" in svg
    /// (True, True)
    #[pyo3(signature = (*, width=400, height=300, highlight_atoms=None, highlight_bonds=None,
                        atom_notes=None, atom_indices=false, highlight_radius=0.3,
                        atom_labels=None, coordinates=None, font_size=None, stroke_width=None,
                        bond_length=None, padding=None, atom_colors=true, background=true,
                        note_scale=0.6, fold_stereo_hydrogens=false))]
    #[allow(clippy::too_many_arguments)]
    fn to_svg(
        &self,
        py: Python<'_>,
        width: u32,
        height: u32,
        highlight_atoms: Option<&Bound<'_, PyAny>>,
        highlight_bonds: Option<&Bound<'_, PyAny>>,
        atom_notes: Option<HashMap<usize, String>>,
        atom_indices: bool,
        highlight_radius: f64,
        atom_labels: Option<HashMap<usize, String>>,
        coordinates: Option<Vec<(f64, f64)>>,
        font_size: Option<f64>,
        stroke_width: Option<f64>,
        bond_length: Option<f64>,
        padding: Option<f64>,
        atom_colors: bool,
        background: bool,
        note_scale: f64,
        fold_stereo_hydrogens: bool,
    ) -> PyResult<String> {
        Ok(self
            .draw(
                py,
                width,
                height,
                highlight_atoms,
                highlight_bonds,
                atom_notes,
                atom_indices,
                highlight_radius,
                atom_labels,
                coordinates,
                font_size,
                stroke_width,
                bond_length,
                padding,
                atom_colors,
                background,
                note_scale,
                fold_stereo_hydrogens,
            )?
            .0)
    }

    /// The SVG of :meth:`to_svg` together with the ``(x, y)`` pixel position of
    /// every atom, for placing click targets over the drawing.
    ///
    /// Takes the same keyword arguments as :meth:`to_svg`. A hydrogen folded into
    /// its parent's label reports its parent's position.
    ///
    /// >>> import oxidane as ox
    /// >>> svg, positions = ox.Molecule("CO").depict()
    /// >>> svg.startswith("<svg"), len(positions)
    /// (True, 6)
    #[pyo3(signature = (*, width=400, height=300, highlight_atoms=None, highlight_bonds=None,
                        atom_notes=None, atom_indices=false, highlight_radius=0.3,
                        atom_labels=None, coordinates=None, font_size=None, stroke_width=None,
                        bond_length=None, padding=None, atom_colors=true, background=true,
                        note_scale=0.6, fold_stereo_hydrogens=false))]
    #[allow(clippy::too_many_arguments)]
    fn depict(
        &self,
        py: Python<'_>,
        width: u32,
        height: u32,
        highlight_atoms: Option<&Bound<'_, PyAny>>,
        highlight_bonds: Option<&Bound<'_, PyAny>>,
        atom_notes: Option<HashMap<usize, String>>,
        atom_indices: bool,
        highlight_radius: f64,
        atom_labels: Option<HashMap<usize, String>>,
        coordinates: Option<Vec<(f64, f64)>>,
        font_size: Option<f64>,
        stroke_width: Option<f64>,
        bond_length: Option<f64>,
        padding: Option<f64>,
        atom_colors: bool,
        background: bool,
        note_scale: f64,
        fold_stereo_hydrogens: bool,
    ) -> PyResult<(String, Vec<(f64, f64)>)> {
        self.draw(
            py,
            width,
            height,
            highlight_atoms,
            highlight_bonds,
            atom_notes,
            atom_indices,
            highlight_radius,
            atom_labels,
            coordinates,
            font_size,
            stroke_width,
            bond_length,
            padding,
            atom_colors,
            background,
            note_scale,
            fold_stereo_hydrogens,
        )
    }
    /// Show the molecule in a Jupyter notebook right away, also inside a loop.
    /// Returns ``None``. Takes ``width`` and ``height`` in pixels; for highlights
    /// build the SVG with :meth:`to_svg`.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CCO").plot() is None  # doctest: +SKIP
    /// True
    #[pyo3(signature = (*, width=400, height=300))]
    fn plot(&self, py: Python<'_>, width: u32, height: u32) -> PyResult<()> {
        plot(
            py,
            self.draw(
                py, width, height, None, None, None, false, 0.3, None, None, None, None, None,
                None, true, true, 0.6, false,
            )?
            .0,
        )
    }
    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self
            .draw(
                py, 400, 300, None, None, None, false, 0.3, None, None, None, None, None, None,
                true, true, 0.6, false,
            )?
            .0)
    }
    /// This molecule's Morgan (ECFP-style) fingerprint as packed bytes; the
    /// same bytes :func:`morgan_fingerprint` gives for its SMILES. ``radius=2``
    /// corresponds to ECFP4.
    ///
    /// >>> import oxidane as ox
    /// >>> fp = ox.Molecule("CCO").morgan_fingerprint(n_bits=1024)
    /// >>> len(fp), fp == ox.morgan_fingerprint("CCO", n_bits=1024)
    /// (128, True)
    #[pyo3(signature = (*, radius=2, n_bits=2048))]
    fn morgan_fingerprint(
        &self,
        py: Python<'_>,
        radius: usize,
        n_bits: usize,
    ) -> PyResult<Py<PyAny>> {
        fingerprints::check_bits(n_bits)?;
        let bytes = fingerprints::morgan(&self.inner, radius, n_bits);
        Ok(pyo3::types::PyBytes::new(py, &bytes).into_any().unbind())
    }
    /// This molecule's 167 MACCS keys as 21 packed bytes; see
    /// :func:`maccs_keys`.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("c1ccccc1O").maccs_keys())
    /// 21
    fn maccs_keys(&self, py: Python<'_>) -> Py<PyAny> {
        let bytes = fingerprints::maccs(&self.inner);
        pyo3::types::PyBytes::new(py, &bytes).into_any().unbind()
    }
    /// Atom-pair fingerprint, pairs of heavy atoms up to ``max_distance`` bonds
    /// apart, folded onto ``n_bits`` bits and packed as in
    /// :meth:`morgan_fingerprint`.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("CCO").atom_pair_fingerprint(n_bits=1024))
    /// 128
    #[pyo3(signature = (*, max_distance=30, n_bits=2048))]
    fn atom_pair_fingerprint(
        &self,
        py: Python<'_>,
        max_distance: usize,
        n_bits: usize,
    ) -> PyResult<Py<PyAny>> {
        let bytes = three_d::atom_pairs(&self.inner, max_distance, n_bits)?;
        Ok(pyo3::types::PyBytes::new(py, &bytes).into_any().unbind())
    }
    /// Topological-torsion fingerprint, paths of four heavy atoms, folded and
    /// packed as in :meth:`morgan_fingerprint`.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("CCCCO").topological_torsion_fingerprint(n_bits=512))
    /// 64
    #[pyo3(signature = (*, n_bits=2048))]
    fn topological_torsion_fingerprint(
        &self,
        py: Python<'_>,
        n_bits: usize,
    ) -> PyResult<Py<PyAny>> {
        let bytes = three_d::torsions(&self.inner, n_bits)?;
        Ok(pyo3::types::PyBytes::new(py, &bytes).into_any().unbind())
    }
    /// MHFP, the minhashed circular substructures of ``radius`` bonds, as
    /// ``permutations`` integers. The fraction of positions two such lists
    /// share estimates the Jaccard similarity of the molecules' shingles.
    ///
    /// >>> import oxidane as ox
    /// >>> a = ox.Molecule("CCO").mhfp_fingerprint(permutations=128)
    /// >>> len(a), a == ox.Molecule("OCC").mhfp_fingerprint(permutations=128)
    /// (128, True)
    #[pyo3(signature = (*, radius=3, permutations=2048))]
    fn mhfp_fingerprint(&self, radius: usize, permutations: usize) -> PyResult<Vec<u32>> {
        three_d::mhfp(&self.inner, radius, permutations)
    }
    /// MAP4, the minhashed atom-pair shingles, as ``permutations`` integers;
    /// compared as :meth:`mhfp_fingerprint`.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("c1ccccc1O").map4_fingerprint(permutations=256))
    /// 256
    #[pyo3(signature = (*, radius=2, max_distance=30, permutations=1024))]
    fn map4_fingerprint(
        &self,
        radius: usize,
        max_distance: usize,
        permutations: usize,
    ) -> PyResult<Vec<u32>> {
        three_d::map4(&self.inner, radius, max_distance, permutations)
    }
    /// The Bemis-Murcko scaffold: the rings and the linkers between them,
    /// exocyclic double bonds kept. Empty for a molecule without rings.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CC(=O)Nc1ccc(O)cc1").murcko_scaffold().to_canonical_smiles()
    /// 'c1ccccc1'
    fn murcko_scaffold(&self) -> PyMolecule {
        PyMolecule {
            context: OnceLock::new(),
            inner: self.inner.murcko_scaffold(),
        }
    }
    /// The generic framework: the scaffold with every atom carbon and every
    /// bond single.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("c1ccncc1CC1CCOC1").murcko_framework().to_canonical_smiles()
    /// 'C(C1CCCCC1)C2CCCC2'
    fn murcko_framework(&self) -> PyMolecule {
        PyMolecule {
            context: OnceLock::new(),
            inner: self.inner.murcko_framework(),
        }
    }
    /// The canonical SMILES of the scaffold, ``""`` without rings; molecules
    /// with one key share a scaffold.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("Cc1ccccc1").scaffold_key() == ox.Molecule("c1ccccc1O").scaffold_key()
    /// True
    fn scaffold_key(&self) -> String {
        self.inner.scaffold_key()
    }
    /// One conformer by distance-geometry embedding, minimized with MMFF94
    /// (UFF where MMFF94 cannot type an atom), with explicit hydrogens.
    /// ``seed`` fixes the random start; ``fast=True`` trades quality for speed.
    ///
    /// >>> import oxidane as ox
    /// >>> conformer = ox.Molecule("CCO").embed(seed=7)
    /// >>> conformer.num_atoms(), len(conformer.coordinates())
    /// (9, 9)
    #[pyo3(signature = (*, seed=None, fast=false))]
    fn embed(&self, py: Python<'_>, seed: Option<u64>, fast: bool) -> PyResult<PyMolecularGeometry> {
        let graph = self.inner.clone();
        let inner = py.detach(move || three_d::embed(&graph, seed, fast))?;
        Ok(PyMolecularGeometry { inner })
    }
    /// ``n`` conformers, each an independent embedding with its own seed,
    /// derived from ``seed``; embedded in parallel outside the GIL and
    /// returned in a fixed order, so the same ``seed`` gives the same list.
    ///
    /// ``fast=True`` (the default) runs one relaxed trial per conformer
    /// without torsion search, which is what covers the conformational
    /// space. ``fast=False`` makes each conformer the best of several trials
    /// with every rotatable bond turned to its lowest position, and the
    /// conformers then converge on one minimum. Embeddings that fail are left
    /// out; there is no pruning by RMSD.
    ///
    /// >>> import oxidane as ox
    /// >>> conformers = ox.Molecule("CCCCCCO").conformers(5, seed=1)
    /// >>> len(conformers), conformers[0].num_atoms()
    /// (5, 21)
    #[pyo3(signature = (n=10, *, seed=None, fast=true))]
    fn conformers(
        &self,
        py: Python<'_>,
        n: usize,
        seed: Option<u64>,
        fast: bool,
    ) -> PyResult<Vec<PyMolecularGeometry>> {
        let graph = self.inner.clone();
        let found = py.detach(move || three_d::conformers(&graph, n, seed, fast))?;
        Ok(found
            .into_iter()
            .map(|inner| PyMolecularGeometry { inner })
            .collect())
    }
    /// The drug-likeness descriptors of :func:`descriptors` as one dict.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("c1ccccc1O").descriptors()["ring_count"]
    /// 1
    fn descriptors(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        fingerprints::Descriptors::of(&self.inner).to_python(py)
    }
    /// The Wildman-Crippen logP estimate.
    ///
    /// >>> import oxidane as ox
    /// >>> round(ox.Molecule("CC(=O)Nc1ccc(O)cc1").crippen_log_p(), 2)
    /// 1.35
    fn crippen_log_p(&self) -> f64 {
        self.inner.crippen_log_p()
    }
    /// The topological polar surface area in Å², from N, O, S and P
    /// contributions (Ertl's method).
    ///
    /// >>> import oxidane as ox
    /// >>> round(ox.Molecule("CC(=O)Nc1ccc(O)cc1").tpsa(), 2)
    /// 49.33
    fn tpsa(&self) -> f64 {
        self.inner.topological_polar_surface_area()
    }
    /// Hydrogen-bond donors by RDKit's NumHDonors rules.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CC(=O)Nc1ccc(O)cc1").num_h_donors()
    /// 2
    fn num_h_donors(&self) -> usize {
        self.inner.number_of_hydrogen_bond_donors()
    }
    /// Hydrogen-bond acceptors by RDKit's NumHAcceptors rules: the amide
    /// nitrogen of paracetamol does not count.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CC(=O)Nc1ccc(O)cc1").num_h_acceptors()
    /// 2
    fn num_h_acceptors(&self) -> usize {
        self.inner.number_of_hydrogen_bond_acceptors()
    }
    /// The number of rings in the smallest set of smallest rings.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("c1ccc2ccccc2c1").ring_count()
    /// 2
    fn ring_count(&self) -> usize {
        self.inner.ring_count()
    }
    /// The fraction of carbons that are sp3.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CCc1ccccc1").fraction_csp3()
    /// 0.25
    fn fraction_csp3(&self) -> f64 {
        self.inner.fraction_saturated_carbons()
    }
    fn __repr__(&self) -> String {
        format!("Molecule({:?})", self.inner.to_smiles())
    }
    /// Called only for names the class lacks: an AttributeError that names
    /// the oxidane spelling of an RDKit method, or the closest method.
    fn __getattr__(slf: &Bound<'_, Self>, name: &str) -> PyResult<Py<PyAny>> {
        if name.starts_with("__") {
            return Err(pyo3::exceptions::PyAttributeError::new_err(
                name.to_string(),
            ));
        }
        // The type's names: dir() on the instance would look up __dict__,
        // which comes back here.
        let names = slf.get_type().dir()?;
        let message: String = slf
            .py()
            .import("oxidane._hints")?
            .getattr("message")?
            .call1(("'Molecule' object", name, names))?
            .extract()?;
        Err(pyo3::exceptions::PyAttributeError::new_err(message))
    }
}

impl PyMolecule {
    /// Shared body of `to_svg` and `depict`.
    #[allow(clippy::too_many_arguments)]
    fn draw(
        &self,
        py: Python<'_>,
        width: u32,
        height: u32,
        highlight_atoms: Option<&Bound<'_, PyAny>>,
        highlight_bonds: Option<&Bound<'_, PyAny>>,
        atom_notes: Option<HashMap<usize, String>>,
        atom_indices: bool,
        highlight_radius: f64,
        atom_labels: Option<HashMap<usize, String>>,
        coordinates: Option<Vec<(f64, f64)>>,
        font_size: Option<f64>,
        stroke_width: Option<f64>,
        bond_length: Option<f64>,
        padding: Option<f64>,
        atom_colors: bool,
        background: bool,
        note_scale: f64,
        fold_stereo_hydrogens: bool,
    ) -> PyResult<(String, Vec<(f64, f64)>)> {
        if width == 0 || height == 0 {
            return Err(PyValueError::new_err("width and height must be positive"));
        }
        let mut highlights = Highlights {
            radius: highlight_radius,
            note_scale,
            ..Default::default()
        };
        if let Some(atoms) = highlight_atoms {
            highlights.atoms = coloured(atoms, |item| item.extract::<usize>())?;
        }
        if let Some(bonds) = highlight_bonds {
            highlights.bonds = Some(coloured(bonds, |item| item.extract::<(usize, usize)>())?);
        }
        if atom_indices {
            highlights = highlights.with_atom_indices(&self.inner);
        }
        if let Some(notes) = atom_notes {
            let mut notes: Vec<_> = notes.into_iter().collect();
            notes.sort_unstable();
            highlights
                .atom_notes
                .retain(|(i, _)| notes.binary_search_by_key(i, |(j, _)| *j).is_err());
            highlights.atom_notes.extend(notes);
        }
        if let Some(labels) = atom_labels {
            let mut labels: Vec<_> = labels.into_iter().collect();
            labels.sort_unstable();
            highlights.atom_labels = labels;
        }
        if let Some(points) = &coordinates {
            if points.len() != self.inner.len() {
                return Err(PyValueError::new_err(format!(
                    "coordinates has {} points for {} atoms",
                    points.len(),
                    self.inner.len()
                )));
            }
            if !points.iter().all(|(x, y)| x.is_finite() && y.is_finite()) {
                return Err(PyValueError::new_err("coordinates must be finite"));
            }
        }
        let defaults = DrawOptions::default();
        let options = DrawOptions {
            width,
            height,
            font_size: font_size.unwrap_or(defaults.font_size),
            stroke_width: stroke_width.unwrap_or(defaults.stroke_width),
            bond_length: bond_length.unwrap_or(defaults.bond_length),
            padding: padding.unwrap_or(defaults.padding),
            atom_colors,
            coordinates,
            fold_stereo_hydrogens,
            avoid_wedge_targets: self
                .inner
                .tetrahedral_stereocentres(true)
                .into_iter()
                .filter(|c| !c.assigned)
                .map(|c| c.atom)
                .collect(),
            ..defaults
        };
        let (raw, points) = self.inner.to_svg_with_positions(&options, &highlights);
        let text: String = py
            .import("oxidane._display")?
            .getattr("resize_svg")?
            .call1((raw, width, height, background))?
            .extract()?;
        Ok((text, points))
    }
}

/// A molecule with 3D coordinates, as :meth:`MolParser.parse_file` returns
/// them. Convert with :meth:`to_graph` to use the full :class:`Molecule` API.
/// ``PyMolecularGeometry`` is the same class. ``Molecule3D`` and
/// ``PyMolecule3D`` are its former names, kept as deprecated aliases.
///
/// >>> import oxidane as ox, os, tempfile
/// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
/// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
/// >>> ox.MolParser().parse_file(path)[0]
/// MolecularGeometry("O")
#[pyclass(module = "oxidane")]
struct PyMolecularGeometry {
    inner: MolecularGeometry,
}

#[pymethods]
impl PyMolecularGeometry {
    /// A copy with the atoms in canonical order; this molecule is unchanged.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.canonize_mol().to_smiles()
    /// 'O'
    fn canonize_mol(&self) -> Self {
        Self {
            inner: canonize_mol(&self.inner),
        }
    }
    /// Renumber the atoms into canonical order, in place. Returns ``None``.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.canonize()
    /// >>> water.to_smiles()
    /// 'O'
    fn canonize(&mut self) {
        canonize_mol_inplace(&mut self.inner);
    }
    /// SMILES of the stored topology in atom order, not canonical.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.to_smiles()
    /// 'O'
    fn to_smiles(&self) -> String {
        self.inner.to_smiles()
    }
    /// Canonical SMILES of the stored topology; the same string
    /// :func:`canonical_smiles` gives.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.to_canonical_smiles()
    /// 'O'
    fn to_canonical_smiles(&self) -> PyResult<String> {
        canonicalize_and_sort_smiles(&self.inner.to_smiles(), true).map_err(value_error)
    }
    /// The topology as a :class:`Molecule`, without coordinates.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.to_graph().molecular_formula()
    /// 'H2O'
    fn to_graph(&self) -> PyMolecule {
        PyMolecule {
            context: OnceLock::new(),
            inner: self.inner.to_graph(),
        }
    }
    /// Whether the molecule contains a SMARTS pattern given as a string.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.contains_smarts("[OX2H2]")
    /// True
    fn contains_smarts(&self, smarts: &str) -> PyResult<bool> {
        self.inner.contains_smarts(smarts).map_err(value_error)
    }
    /// Whether the molecule contains a SMARTS pattern (a string or a compiled
    /// :class:`Smarts`), using the stored topology. For many queries, convert once
    /// with :meth:`to_graph`.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.contains(ox.Smarts("[OX2H2]"))
    /// True
    fn contains(&self, query: &Bound<'_, PyAny>) -> PyResult<bool> {
        contains(&self.inner.to_graph(), None, query)
    }
    /// A 2D drawing of the stored bonds as SVG text; the coordinates are not
    /// changed.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.to_svg().startswith("<svg")
    /// True
    #[pyo3(signature = (*, width=400, height=300))]
    fn to_svg(&self, py: Python<'_>, width: u32, height: u32) -> PyResult<String> {
        svg(py, self.inner.to_svg(), width, height)
    }
    /// Show a 2D drawing in a Jupyter notebook right away. Returns ``None``.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.plot()  # doctest: +SKIP
    #[pyo3(signature = (*, width=400, height=300))]
    fn plot(&self, py: Python<'_>, width: u32, height: u32) -> PyResult<()> {
        plot(py, self.to_svg(py, width, height)?)
    }
    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        self.to_svg(py, 400, 300)
    }
    /// Read every frame of an XYZ file, bonds from the distances. Bond
    /// orders, charges and unpaired electrons are then assigned with
    /// :meth:`perceive_bond_orders`; ``charge`` is the total charge of each
    /// frame. Returns a list of ``(comment, MolecularGeometry)``.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "co2.xyz")
    /// >>> _ = open(path, "w").write("3\ncarbon dioxide\nC 0 0 0\nO 1.16 0 0\nO -1.16 0 0\n")
    /// >>> [(comment, m.to_canonical_smiles()) for comment, m in ox.MolecularGeometry.read_xyz(path)]
    /// [('carbon dioxide', 'O=C=O')]
    #[staticmethod]
    fn read_xyz(path: &str) -> PyResult<Vec<(String, PyMolecularGeometry)>> {
        Ok(three_d::read_xyz(path)?
            .into_iter()
            .map(|(comment, mut inner)| {
                inner.identify_bond_types();
                (comment, PyMolecularGeometry { inner })
            })
            .collect())
    }
    /// Assign bond orders, formal charges and unpaired electrons to the bonds
    /// the atoms have by an exact search over Lewis structures, for a total
    /// ``charge`` (default: the sum of the atoms' formal charges, zero after
    /// reading an XYZ file). Where no structure fits, the fewest long contacts
    /// that make one fit are removed first; if still none fits, nothing
    /// changes. Returns ``None``.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "co2.xyz")
    /// >>> _ = open(path, "w").write("3\n\nC 0 0 0\nO 1.16 0 0\nO -1.16 0 0\n")
    /// >>> co2 = ox.MolParser().parse_file(path)[0]
    /// >>> co2.perceive_bond_orders()
    /// >>> co2.to_canonical_smiles()
    /// 'O=C=O'
    /// >>> _ = open(path, "w").write("4\n\nN 0 0 0.37\nH 0 0.94 0\nH 0.81 -0.47 0\nH -0.81 -0.47 0\n")
    /// >>> ion = ox.MolParser().parse_file(path)[0]
    /// >>> ion.perceive_bond_orders(charge=1)
    /// >>> ion.to_canonical_smiles()
    /// '[NH3+]'
    #[pyo3(signature = (charge=None))]
    fn perceive_bond_orders(&mut self, charge: Option<i32>) {
        match charge {
            Some(total) => self.inner.identify_bond_types_with_charge(total),
            None => self.inner.identify_bond_types(),
        }
    }
    /// The number of atoms, hydrogens included.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("O").embed(seed=1).num_atoms()
    /// 3
    fn num_atoms(&self) -> usize {
        self.inner.atomic_numbers.len()
    }
    /// The coordinates in Ångström, one ``(x, y, z)`` per atom.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("O").embed(seed=1).coordinates())
    /// 3
    fn coordinates(&self) -> Vec<(f64, f64, f64)> {
        three_d::coordinates(&self.inner)
    }
    /// The force field :meth:`energy` and :meth:`minimize` use: ``"MMFF94"``,
    /// or ``"UFF"`` where MMFF94 cannot type an atom.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("CCO").embed(seed=1).force_field()
    /// 'MMFF94'
    fn force_field(&self) -> PyResult<&'static str> {
        three_d::force_field_name(&self.inner)
    }
    /// The force-field energy at the current coordinates, in kcal/mol.
    ///
    /// >>> import oxidane as ox
    /// >>> conformer = ox.Molecule("CCO").embed(seed=1)
    /// >>> conformer.energy() < 10
    /// True
    fn energy(&self) -> PyResult<f64> {
        three_d::energy(&self.inner)
    }
    /// Minimize the coordinates in place with the :meth:`force_field` for at
    /// most ``max_iterations`` L-BFGS steps; returns the final energy in
    /// kcal/mol.
    ///
    /// >>> import oxidane as ox
    /// >>> conformer = ox.Molecule("CCO").embed(seed=1, fast=True)
    /// >>> before = conformer.energy()
    /// >>> conformer.minimize() <= before + 1e-6
    /// True
    #[pyo3(signature = (max_iterations=1000))]
    fn minimize(&mut self, py: Python<'_>, max_iterations: usize) -> PyResult<f64> {
        let mut inner = self.inner.clone();
        let energy = py.detach(|| three_d::minimize(&mut inner, max_iterations))?;
        self.inner = inner;
        Ok(energy)
    }
    /// The molecule as one XYZ frame, the first line of ``comment`` on the
    /// second line.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.Molecule("O").embed(seed=1).to_xyz("water").splitlines()[:2]
    /// ['3', 'water']
    #[pyo3(signature = (comment=""))]
    fn to_xyz(&self, comment: &str) -> String {
        self.inner.to_xyz(comment)
    }
    /// The molecule as an MDL V2000 MOL block, ``name`` on its first line.
    ///
    /// >>> import oxidane as ox
    /// >>> block = ox.Molecule("CCO").embed(seed=1).to_molblock("ethanol")
    /// >>> block.splitlines()[0], ox.Molecule.from_molblock(block).to_canonical_smiles()
    /// ('ethanol', 'OCC')
    #[pyo3(signature = (name=""))]
    fn to_molblock(&self, name: &str) -> PyResult<String> {
        three_d::to_molblock(&self.inner, name)
    }
    /// One SDF record: the MOL block, the ``data`` items as data fields, and
    /// the ``$$$$`` terminator.
    ///
    /// >>> import oxidane as ox
    /// >>> record = ox.Molecule("CCO").embed(seed=1).to_sdf("ethanol", {"source": "oxidane"})
    /// >>> "<source>" in record, record.endswith("$$$$\n")
    /// (True, True)
    #[pyo3(signature = (name="", data=None))]
    fn to_sdf(
        &self,
        name: &str,
        data: Option<&Bound<'_, pyo3::types::PyDict>>,
    ) -> PyResult<String> {
        three_d::to_sdf(&self.inner, name, data)
    }
    /// Ultrafast shape recognition: 12 moments of the atoms' distances to four
    /// reference points.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("CCO").embed(seed=1).usr())
    /// 12
    fn usr(&self) -> Vec<f64> {
        self.inner.usr()
    }
    /// USRCAT: :meth:`usr` repeated for all atoms and four pharmacophore
    /// subsets, 60 numbers.
    ///
    /// >>> import oxidane as ox
    /// >>> len(ox.Molecule("CCO").embed(seed=1).usrcat())
    /// 60
    fn usrcat(&self) -> Vec<f64> {
        self.inner.usrcat()
    }
    /// Principal moments of the mass distribution and the descriptors derived
    /// from them, as a dict.
    ///
    /// >>> import oxidane as ox
    /// >>> sorted(ox.Molecule("CCO").embed(seed=1).shape_descriptors())[:3]
    /// ['asphericity', 'eccentricity', 'first_moment']
    fn shape_descriptors(&self, py: Python<'_>) -> PyResult<Py<pyo3::types::PyDict>> {
        three_d::shape(py, &self.inner)
    }
    fn __repr__(&self) -> String {
        format!("MolecularGeometry({:?})", self.to_smiles())
    }
}

fn reaction_error(error: ReactionRecordError) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// A recorded reaction: reactants, agents and products, each a
/// :class:`Molecule` whose atom classes hold the atom map, as reaction
/// databases store it. Read from a reaction SMILES with
/// :meth:`from_smiles` or from an MDL RXN file with :meth:`from_rxn`. A record
/// is not a transformation; to apply one, see :class:`ReactionSmarts`. To
/// draw it, ``ox.Reaction(record.reactants, record.products)``.
///
/// >>> import oxidane as ox
/// >>> r = ox.ReactionRecord.from_smiles("[CH3:1][OH:2].[Na+:3]>>[CH3:1][O-:2].[Na+:3]")
/// >>> len(r.reactants), len(r.agents), len(r.products)
/// (2, 0, 2)
/// >>> r.atom_map()
/// [((0, 0), (0, 0)), ((0, 1), (0, 1)), ((1, 0), (1, 0))]
#[pyclass(module = "oxidane", name = "ReactionRecord")]
struct PyReactionRecord {
    inner: ReactionRecord,
}

fn molecules(graphs: &[MolecularGraph]) -> Vec<PyMolecule> {
    graphs
        .iter()
        .map(|inner| PyMolecule {
            context: OnceLock::new(),
            inner: inner.clone(),
        })
        .collect()
}

#[pymethods]
impl PyReactionRecord {
    /// Read a reaction SMILES, ``reactants>agents>products``; each component
    /// of a side is one participant. Text after the first space, such as a
    /// CXSMILES extension, is ignored.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.ReactionRecord.from_smiles("CCO>[Cu]>CC=O").to_smiles()
    /// 'CCO>[Cu]>CC=O'
    #[staticmethod]
    fn from_smiles(smiles: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ReactionRecord::from_reaction_smiles(smiles).map_err(reaction_error)?,
        })
    }
    /// Read an MDL RXN file (V2000) given as a string: one MOL block for each
    /// reactant, product and agent. Implicit hydrogens are added, and the
    /// atom-atom mapping column becomes the atom classes, as in
    /// :meth:`Molecule.from_molblock`.
    ///
    /// >>> import oxidane as ox
    /// >>> mol = "\n\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  1  0  0\nM  END\n"
    /// >>> r = ox.ReactionRecord.from_rxn("$RXN\n\n\n\n  1  1\n$MOL\n" + mol + "$MOL\n" + mol)
    /// >>> r.to_smiles(atom_classes=True)
    /// '[OH2:1]>>[OH2:1]'
    #[staticmethod]
    fn from_rxn(rxn: &str) -> PyResult<Self> {
        Ok(Self {
            inner: ReactionRecord::from_rxn(rxn).map_err(reaction_error)?,
        })
    }
    /// The reactants, in the order written.
    ///
    /// >>> import oxidane as ox
    /// >>> [m.to_smiles() for m in ox.ReactionRecord.from_smiles("C.O>>CO").reactants]
    /// ['C', 'O']
    #[getter]
    fn reactants(&self) -> Vec<PyMolecule> {
        molecules(&self.inner.reactants)
    }
    /// The agents written between the two ``>``: solvents, catalysts, reagents.
    ///
    /// >>> import oxidane as ox
    /// >>> [m.to_smiles() for m in ox.ReactionRecord.from_smiles("CCO>[Cu]>CC=O").agents]
    /// ['[Cu]']
    #[getter]
    fn agents(&self) -> Vec<PyMolecule> {
        molecules(&self.inner.agents)
    }
    /// The products, in the order written.
    ///
    /// >>> import oxidane as ox
    /// >>> [m.to_smiles() for m in ox.ReactionRecord.from_smiles("C.O>>CO").products]
    /// ['CO']
    #[getter]
    fn products(&self) -> Vec<PyMolecule> {
        molecules(&self.inner.products)
    }
    /// The reaction SMILES in the order held; ``atom_classes=True`` writes the
    /// atom map.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.ReactionRecord.from_smiles("[CH3:1][OH:2]>>[CH2:1]=[O:2]").to_smiles()
    /// 'CO>>C=O'
    #[pyo3(signature = (*, atom_classes=false))]
    fn to_smiles(&self, atom_classes: bool) -> String {
        self.inner.to_reaction_smiles(atom_classes)
    }
    /// The canonical reaction SMILES: each participant canonical and each side
    /// sorted. With ``atom_classes=True`` the map is written, and atoms the
    /// graph cannot tell apart are placed by it, so every writing of one mapped
    /// reaction gives one string. Map numbers are kept as written.
    ///
    /// >>> import oxidane as ox
    /// >>> a = ox.ReactionRecord.from_smiles("O.C>>CO").to_canonical_smiles()
    /// >>> a == ox.ReactionRecord.from_smiles("C.O>>OC").to_canonical_smiles()
    /// True
    #[pyo3(signature = (*, atom_classes=false))]
    fn to_canonical_smiles(&self, atom_classes: bool) -> String {
        self.inner.to_canonical_reaction_smiles(atom_classes)
    }
    /// The atom map as ``((reactant, atom), (product, atom))`` pairs, one for
    /// each class found once on each side, in order of the class.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.ReactionRecord.from_smiles("[CH3:1][OH:2]>>[OH:2][CH3:1]").atom_map()
    /// [((0, 0), (0, 1)), ((0, 1), (0, 0))]
    fn atom_map(&self) -> Vec<((usize, usize), (usize, usize))> {
        self.inner.atom_map()
    }
    fn __repr__(&self) -> String {
        format!("ReactionRecord({:?})", self.inner.to_reaction_smiles(true))
    }
}

/// A reader for 3D structure files: SDF and multi-frame XYZ.
///
/// >>> import oxidane as ox, os, tempfile
/// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
/// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
/// >>> [m.to_smiles() for m in ox.MolParser().parse_file(path)]
/// ['O']
#[pyclass(module = "oxidane")]
struct MolParser;

#[pymethods]
impl MolParser {
    #[new]
    fn new() -> Self {
        Self
    }

    /// Read every structure of an SDF or XYZ file as a list of
    /// :class:`MolecularGeometry`.
    ///
    /// XYZ files may hold several counted frames; bonds are inferred from the
    /// coordinates. I/O errors raise ``OSError`` and malformed input
    /// ``ValueError``. Other Python threads keep running while the file is read.
    ///
    /// >>> import oxidane as ox, os, tempfile
    /// >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    /// >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    /// >>> water = ox.MolParser().parse_file(path)[0]
    /// >>> water.to_graph().molecular_formula()
    /// 'H2O'
    fn parse_file(&self, py: Python<'_>, file_path: PathBuf) -> PyResult<Vec<PyMolecularGeometry>> {
        let extension = file_path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let molecules = match extension.as_str() {
            "xyz" => parse_xyz(&std::fs::read_to_string(file_path)?)?,
            "sdf" => {
                py.detach(|| MolecularGeometry::from_sdf(file_path))
                    .map_err(|error| match error {
                        SDFParseError::IoError(error)
                        | SDFParseError::MOLParseError(MOLParseError::IoError(error)) => {
                            PyErr::from(error)
                        }
                        other => PyValueError::new_err(other.to_string()),
                    })?
            }
            _ => {
                return Err(PyValueError::new_err(
                    "supported file extensions are .xyz and .sdf",
                ));
            }
        };
        Ok(molecules
            .into_iter()
            .map(|inner| PyMolecularGeometry { inner })
            .collect())
    }
}

// The historical Rust XYZ convenience reader panics on file-open failures and
// skips malformed rows. Parse counted frames here so Python always gets errors
// and multi-frame files cannot be silently merged into a single structure.
fn parse_xyz(input: &str) -> PyResult<Vec<MolecularGeometry>> {
    let mut lines = input.lines().peekable();
    let mut result = Vec::new();
    let mut separator = false;
    while let Some(count_line) = lines.next() {
        if count_line.trim().is_empty() {
            separator = true;
            continue;
        }
        // The upstream fixture uses blank-separated atom blocks after the
        // first counted frame. Preserve that documented legacy input too.
        if !result.is_empty() && separator && count_line.trim().parse::<usize>().is_err() {
            let mut atoms = vec![xyz_atom(count_line)?];
            while lines.peek().is_some_and(|line| !line.trim().is_empty()) {
                atoms.push(xyz_atom(lines.next().expect("peeked line"))?);
            }
            result.push(MolecularGeometry::from_atoms(&atoms));
            separator = false;
            continue;
        }
        separator = false;
        let count = count_line.trim().parse::<usize>().map_err(value_error)?;
        if count == 0 {
            return Err(PyValueError::new_err("XYZ atom count must be positive"));
        }
        lines
            .next()
            .ok_or_else(|| PyValueError::new_err("XYZ comment line is missing"))?;
        let mut atoms = Vec::new();
        for _ in 0..count {
            let line = lines
                .next()
                .ok_or_else(|| PyValueError::new_err("truncated XYZ frame"))?;
            atoms.push(xyz_atom(line)?);
        }
        result.push(MolecularGeometry::from_atoms(&atoms));
    }
    Ok(result)
}

fn xyz_atom(line: &str) -> PyResult<Atom> {
    let atom = Atom::from_xyz_line(line).map_err(value_error)?;
    if line.split_whitespace().skip(1).any(|coordinate| {
        coordinate
            .parse::<f64>()
            .is_ok_and(|value| !value.is_finite())
    }) {
        return Err(PyValueError::new_err("XYZ coordinates must be finite"));
    }
    Ok(atom)
}

/// A reaction template written as reaction SMARTS (``reactants>>products``).
///
/// Mapped atoms carry their bonds, charges and elements from one side to the
/// other, and hydrogens are recomputed where the template changes something.
/// Every template atom needs its own map number. Invalid templates raise
/// ``ValueError``.
///
/// >>> import oxidane as ox
/// >>> deprotonate = ox.ReactionSmarts("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]")
/// >>> [p.to_canonical_smiles() for p in deprotonate.apply(ox.Molecule("CC(=O)O"))]
/// ['O=C([O-])C']
#[pyclass(module = "oxidane", name = "ReactionSmarts")]
struct PyReactionSmarts {
    inner: RustReaction,
    /// The template as it was written.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]").smarts
    /// '[C:1][OH:2]>>[C:1][O-:2]'
    #[pyo3(get)]
    smarts: String,
}

#[pymethods]
impl PyReactionSmarts {
    /// Reaction atoms must carry explicit map indices, as in the Rust API.
    #[new]
    fn new(smarts: &str) -> PyResult<Self> {
        Ok(Self {
            inner: RustReaction::parse(smarts).map_err(value_error)?,
            smarts: smarts.to_owned(),
        })
    }
    /// Apply a one-reactant template to a molecule; one product molecule per
    /// match.
    ///
    /// >>> import oxidane as ox
    /// >>> rxn = ox.ReactionSmarts("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]")
    /// >>> [p.to_canonical_smiles() for p in rxn.apply(ox.Molecule("CC(=O)O"))]
    /// ['O=C([O-])C']
    fn apply(&self, molecule: &Bound<'_, PyAny>) -> PyResult<Vec<PyMolecule>> {
        let molecule = molecule_arg(molecule, "molecule")?;
        Ok(self
            .inner
            .apply(&molecule)
            .into_iter()
            .map(|inner| PyMolecule {
                context: OnceLock::new(),
                inner,
            })
            .collect())
    }
    /// Apply the template to one molecule per reactant template, in order.
    ///
    /// Each result holds the whole rewritten graph, so disconnected products come
    /// back as components of one molecule.
    ///
    /// >>> import oxidane as ox
    /// >>> coupling = ox.ReactionSmarts("[C:1](=[O:2])[O;H1:3].[N;H2:4]>>[C:1](=[O:2])[N:4].[O:3]")
    /// >>> [p.to_canonical_smiles() for p in coupling.apply_to([ox.Molecule("c1ccccc1C(=O)O"), ox.Molecule("CN")])]
    /// ['O.O=C(NC)c1ccccc1']
    fn apply_to(&self, reactants: &Bound<'_, PyAny>) -> PyResult<Vec<PyMolecule>> {
        let reactants = molecules_arg(reactants, "reactants")?;
        let references = reactants.iter().collect::<Vec<_>>();
        Ok(self
            .inner
            .apply_to(&references)
            .into_iter()
            .map(|inner| PyMolecule {
                context: OnceLock::new(),
                inner,
            })
            .collect())
    }
    /// The reaction template (or every concrete outcome when ``reactants`` are
    /// given) as SVG text.
    ///
    /// ``style`` selects the depiction:
    /// - ``"scheme"`` (default): structural ``L → R`` reaction scheme with
    ///   reaction-center highlights;
    /// - ``"its"``: unified Imaginary Transition State (condensed reaction)
    ///   graph showing formed, broken, and order-changed bonds;
    /// - ``"smarts"``: raw reactant/product SMARTS text.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]").to_svg().startswith("<svg")
    /// True
    /// >>> ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]").to_svg(style="its").startswith("<svg")
    /// True
    #[pyo3(signature = (*, reactants=None, style="scheme", width=None, height=None, atom_maps=None, highlight=true, bond_labels=false, legend=None, cleanup=false, title=None))]
    #[allow(clippy::too_many_arguments)]
    fn to_svg(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        reactants: Option<Vec<PyRef<'_, PyMolecule>>>,
        style: &str,
        width: Option<u32>,
        height: Option<u32>,
        atom_maps: Option<bool>,
        highlight: bool,
        bond_labels: bool,
        legend: Option<bool>,
        cleanup: bool,
        title: Option<String>,
    ) -> PyResult<String> {
        if style == "smarts" {
            let w = width.unwrap_or(800);
            let h = height.unwrap_or(260);
            return py
                .import("oxidane._display")?
                .getattr("rule_svg")?
                .call1((slf, reactants, w, h))?
                .extract();
        }
        let opts = build_reaction_draw_options(
            style,
            width,
            height,
            atom_maps,
            highlight,
            bond_labels,
            legend,
            cleanup,
            title,
        )?;
        let raw = if let Some(reactants) = reactants {
            let refs: Vec<&MolecularGraph> = reactants.iter().map(|m| &m.inner).collect();
            slf.inner.apply_to_svg(&refs, &opts)
        } else {
            slf.inner.to_svg_with_options(&opts)
        };
        Ok(add_white_background(raw))
    }
    /// Show the template (or concrete outcomes when ``reactants`` are given) in
    /// a Jupyter notebook. Returns ``None``.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]").plot()  # doctest: +SKIP
    #[pyo3(signature = (*, reactants=None, style="scheme", width=None, height=None, atom_maps=None, highlight=true, bond_labels=false, legend=None, cleanup=false, title=None))]
    #[allow(clippy::too_many_arguments)]
    fn plot(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        reactants: Option<Vec<PyRef<'_, PyMolecule>>>,
        style: &str,
        width: Option<u32>,
        height: Option<u32>,
        atom_maps: Option<bool>,
        highlight: bool,
        bond_labels: bool,
        legend: Option<bool>,
        cleanup: bool,
        title: Option<String>,
    ) -> PyResult<()> {
        plot(
            py,
            Self::to_svg(
                slf,
                py,
                reactants,
                style,
                width,
                height,
                atom_maps,
                highlight,
                bond_labels,
                legend,
                cleanup,
                title,
            )?,
        )
    }
    fn _repr_svg_(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<String> {
        Self::to_svg(slf, py, None, "scheme", None, None, None, true, false, None, false, None)
    }
}

#[allow(clippy::too_many_arguments)]
fn build_reaction_draw_options(
    style: &str,
    width: Option<u32>,
    height: Option<u32>,
    atom_maps: Option<bool>,
    highlight: bool,
    bond_labels: bool,
    legend: Option<bool>,
    cleanup: bool,
    title: Option<String>,
) -> PyResult<ReactionDrawOptions> {
    let mut opts = match style {
        "scheme" => ReactionDrawOptions::scheme(),
        "its" => ReactionDrawOptions::its(),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown reaction drawing style {other:?}; expected 'scheme', 'its', or 'smarts'"
            )));
        }
    };
    if let Some(w) = width {
        if w == 0 {
            return Err(PyValueError::new_err("width and height must be positive"));
        }
        opts.draw.width = w;
    }
    if let Some(h) = height {
        if h == 0 {
            return Err(PyValueError::new_err("width and height must be positive"));
        }
        opts.draw.height = h;
    }
    opts.draw.cleanup = cleanup;
    opts.show_atom_maps = atom_maps;
    opts.highlight_reaction_center = highlight;
    opts.show_bond_labels = bond_labels;
    opts.show_legend = legend;
    opts.title = title;
    opts.mode = if style == "its" {
        ReactionDrawMode::Its
    } else {
        ReactionDrawMode::Scheme
    };
    Ok(opts)
}

fn add_white_background(raw: String) -> String {
    raw.replacen(
        "</title>",
        "</title><rect width=\"100%\" height=\"100%\" fill=\"white\"/>",
        1,
    )
}

#[pyfunction]
#[pyo3(signature = (reactants, products, *, style="scheme", width=None, height=None, title=None, atom_maps=None, highlight=true, bond_labels=false, legend=None, cleanup=false))]
#[allow(clippy::too_many_arguments)]
fn _reaction_to_svg(
    reactants: Vec<PyRef<'_, PyMolecule>>,
    products: Vec<PyRef<'_, PyMolecule>>,
    style: &str,
    width: Option<u32>,
    height: Option<u32>,
    title: Option<String>,
    atom_maps: Option<bool>,
    highlight: bool,
    bond_labels: bool,
    legend: Option<bool>,
    cleanup: bool,
) -> PyResult<String> {
    if style != "scheme" && style != "its" {
        return Err(PyValueError::new_err(format!(
            "unknown reaction drawing style {style:?}; expected 'scheme' or 'its'"
        )));
    }
    let opts = build_reaction_draw_options(
        style,
        width,
        height,
        atom_maps,
        highlight,
        bond_labels,
        legend,
        cleanup,
        title,
    )?;
    let r_refs: Vec<&MolecularGraph> = reactants.iter().map(|m| &m.inner).collect();
    let p_refs: Vec<&MolecularGraph> = products.iter().map(|m| &m.inner).collect();
    Ok(add_white_background(reaction_to_svg(
        &r_refs, &p_refs, &opts,
    )))
}

/// The rules a key is made under. The default pools the whole record and
/// moves protons between every ionizable site; without ionizable endpoints
/// only heteroatom tautomers count, each component on its own.
fn key_rules(
    carbon_endpoints: bool,
    ionizable_endpoints: bool,
    charge_reduced: bool,
) -> TautomerRules {
    let base = if ionizable_endpoints || charge_reduced {
        TautomerRules::new()
    } else {
        TautomerRules::heteroatom_only()
    };
    TautomerRules {
        carbon_endpoints,
        charge_reduced,
        ..base
    }
}

/// The rules a canonical tautomer is made under.
fn tautomer_rules(carbon_endpoints: bool, ionizable_endpoints: bool) -> TautomerRules {
    TautomerRules {
        carbon_endpoints,
        ionizable_endpoints,
        ..TautomerRules::new()
    }
}

/// What to do with a SMILES that does not parse.
#[derive(Clone, Copy, PartialEq)]
enum OnError {
    /// Give the input back unchanged and say so on stderr.
    Keep,
    /// Give None in its place, silently.
    Null,
    Raise,
}

impl OnError {
    fn parse(errors: &str) -> PyResult<Self> {
        match errors {
            "keep" => Ok(Self::Keep),
            "none" => Ok(Self::Null),
            "raise" => Ok(Self::Raise),
            _ => Err(PyValueError::new_err(
                "errors must be \"keep\", \"none\" or \"raise\"",
            )),
        }
    }
}

/// Whether `value` is a missing entry rather than a SMILES: `None`, a float
/// NaN, or pandas' `NA`, which is what a column with gaps holds.
fn is_missing(value: &Bound<'_, PyAny>) -> bool {
    value.is_none()
        || value
            .cast::<PyFloat>()
            .is_ok_and(|number| number.value().is_nan())
        || value.get_type().name().is_ok_and(|name| name == "NAType")
}

/// One rayon pool per thread count asked for, built on first use; building one
/// per call cost more than canonizing a small batch.
fn pool(threads: usize) -> PyResult<Arc<rayon::ThreadPool>> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let mut pools = POOLS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(pool) = pools.get(&threads) {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(value_error)?,
    );
    pools.insert(threads, Arc::clone(&pool));
    Ok(pool)
}

/// How many unreadable SMILES one call names on stderr before only counting
/// the rest; a wrong column would otherwise print a line for every row.
const REPORTED: usize = 10;

/// Applies `compute` to one SMILES or to every SMILES of an iterable.
///
/// A single string gives back a string. Anything else is read as an iterable
/// of strings, copied out while the GIL is held, and computed on rayon's pool
/// without it, so other Python threads keep running; the answers come back as
/// a list in input order. Surrounding whitespace is ignored. A missing entry
/// (`None`, NaN, `pandas.NA`) gives `None`. A SMILES that does not parse is
/// handled as `errors` says: kept as it was with a line on stderr (the first
/// [`REPORTED`] of a call, then a count), replaced by None, or raised.
/// `check_valence` makes an atom bonded past its element's valences count as
/// not parsing.
fn map_smiles(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
    compute: impl Fn(&str) -> Result<String, SMILESParseError> + Sync,
) -> PyResult<Py<PyAny>> {
    map_smiles_to(
        py,
        smiles,
        threads,
        errors,
        check_valence,
        compute,
        Some(|input| input),
        |py, answer| Ok(answer.into_pyobject(py)?.into_any().unbind()),
    )
}

/// [`map_smiles`] for any result type. `keep` turns an unreadable input into
/// a result for `errors="keep"`; without it only "none" and "raise" are
/// accepted. `to_python` converts each result once the GIL is held again.
#[allow(clippy::too_many_arguments)]
pub(crate) fn map_smiles_to<T: Send>(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
    compute: impl Fn(&str) -> Result<T, SMILESParseError> + Sync,
    keep: Option<fn(String) -> T>,
    to_python: impl Fn(Python<'_>, T) -> PyResult<Py<PyAny>>,
) -> PyResult<Py<PyAny>> {
    let on_error = OnError::parse(errors)?;
    if on_error == OnError::Keep && keep.is_none() {
        return Err(PyValueError::new_err(
            "errors must be \"none\" or \"raise\" here: an unreadable SMILES has no fingerprint to keep",
        ));
    }
    if threads == Some(0) {
        return Err(PyValueError::new_err("threads must be positive"));
    }
    let single = smiles.cast::<PyString>().is_ok();
    if !single && is_missing(smiles) {
        return Ok(py.None());
    }
    let inputs: Vec<Option<String>> = if single {
        vec![Some(smiles.extract::<String>()?)]
    } else {
        smiles
            .try_iter()
            .map_err(|_| PyTypeError::new_err("smiles must be a string or an iterable of strings"))?
            .enumerate()
            .map(|(index, item)| {
                let item = item?;
                if is_missing(&item) {
                    return Ok(None);
                }
                item.extract::<String>().map(Some).map_err(|_| {
                    PyTypeError::new_err(format!(
                        "item {index} is not a string (got {})",
                        item.get_type()
                            .name()
                            .map_or_else(|_| "?".to_owned(), |name| name.to_string())
                    ))
                })
            })
            .collect::<PyResult<Vec<Option<String>>>>()?
    };
    let pool = match threads {
        Some(count) if count > 1 => Some(pool(count)?),
        _ => None,
    };
    let answer = |smiles: &Option<String>| {
        smiles.as_deref().map(|smiles| {
            let smiles = smiles.trim();
            if check_valence {
                self::check_valence(smiles)?;
            }
            compute(smiles)
        })
    };
    let answers: Vec<Option<Result<T, SMILESParseError>>> = py.detach(|| match (threads, pool) {
        (Some(1), _) => inputs.iter().map(answer).collect(),
        (_, Some(pool)) => pool.install(|| inputs.par_iter().map(answer).collect()),
        _ => inputs.par_iter().map(answer).collect(),
    });
    let mut list = Vec::with_capacity(answers.len());
    let mut report = String::new();
    let mut kept = 0;
    for (index, (answer, input)) in answers.into_iter().zip(inputs).enumerate() {
        match answer {
            None => list.push(None),
            Some(Ok(answer)) => list.push(Some(answer)),
            Some(Err(error)) => {
                let input = input.unwrap_or_default();
                let place = if single {
                    String::new()
                } else {
                    format!(" at index {index}")
                };
                let message = format!("cannot read SMILES {input:?}{place}: {error}");
                match on_error {
                    OnError::Raise => return Err(PyValueError::new_err(message)),
                    OnError::Null => list.push(None),
                    OnError::Keep => {
                        if kept < REPORTED {
                            report.push_str("oxidane: ");
                            report.push_str(&message);
                            report.push_str(", kept as it was\n");
                        }
                        kept += 1;
                        list.push(Some(keep.expect("checked above")(input)));
                    }
                }
            }
        }
    }
    if kept > REPORTED {
        report.push_str(&format!(
            "oxidane: {} more SMILES could not be read and were kept as they were\n",
            kept - REPORTED
        ));
    }
    if !report.is_empty() {
        py.import("sys")?
            .getattr("stderr")?
            .call_method1("write", (report,))?;
    }
    let mut converted = Vec::with_capacity(list.len());
    for answer in list {
        converted.push(match answer {
            Some(answer) => to_python(py, answer)?,
            None => py.None(),
        });
    }
    if single {
        Ok(converted.pop().unwrap_or_else(|| py.None()))
    } else {
        Ok(converted.into_pyobject(py)?.into_any().unbind())
    }
}

/// Canonical SMILES for one SMILES or a whole sequence of them.
///
/// Atom order and Kekulé structure no longer matter: every way of writing a
/// molecule gives the same string. Components of a dotted SMILES are
/// canonicalized separately and sorted. A sequence (list, tuple, pandas Series)
/// is processed on every core with the GIL released and comes back as a list in
/// input order; ``threads`` caps the number of cores.
///
/// A SMILES that does not parse is handled as ``errors`` says: ``"keep"``
/// returns it unchanged and warns on stderr, ``"none"`` returns ``None``,
/// ``"raise"`` raises ``ValueError``. A missing entry (``None``, ``NaN``,
/// ``pandas.NA``) always gives ``None``. ``check_valence=True`` treats an atom
/// bonded past its element's valences as unreadable.
///
/// >>> import oxidane as ox
/// >>> ox.canonical_smiles("C(O)C")
/// 'OCC'
/// >>> ox.canonical_smiles(["OCC", "C(O)C", None])
/// ['OCC', 'OCC', None]
#[pyfunction]
#[pyo3(signature = (smiles, *, threads=None, errors="keep", check_valence=false))]
fn canonical_smiles(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
) -> PyResult<Py<PyAny>> {
    map_smiles(py, smiles, threads, errors, check_valence, |smiles| {
        canonicalize_and_sort_smiles(smiles, true)
    })
}

/// A key every tautomer of a molecule shares, for one SMILES or a sequence.
///
/// The key erases where mobile protons and the bond orders between them sit,
/// so 2-pyridone and 2-hydroxypyridine get the same key. It is an opaque,
/// versioned string for grouping and joining, not a SMILES. Compare keys only
/// when both came from the same options and oxidane version.
///
/// For densely charged structures with a double bond between two positively
/// charged atoms, such as ``[S-][P+]=1[SeH+][P+]=1[O-]``, the key can depend on
/// the atom order. No record of PubChem is known to be affected.
///
/// ``carbon_endpoints=True`` also moves protons on and off carbon (keto-enol).
/// ``ionizable_endpoints`` (default ``True``) lets charged endpoints exchange
/// protons; ``charge_reduced=True`` additionally merges forms that differ only
/// by a proton gained or lost. Sequences, ``threads``, ``errors`` and
/// ``check_valence`` work as in :func:`canonical_smiles`.
///
/// >>> import oxidane as ox
/// >>> a, b = ox.tautomer_key(["O=c1[nH]cccc1", "Oc1ncccc1"])
/// >>> a == b
/// True
#[pyfunction]
#[pyo3(signature = (smiles, *, carbon_endpoints=false, ionizable_endpoints=true, charge_reduced=false, threads=None, errors="keep", check_valence=false))]
#[allow(clippy::too_many_arguments)]
fn tautomer_key(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    carbon_endpoints: bool,
    ionizable_endpoints: bool,
    charge_reduced: bool,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
) -> PyResult<Py<PyAny>> {
    let rules = key_rules(carbon_endpoints, ionizable_endpoints, charge_reduced);
    map_smiles(py, smiles, threads, errors, check_valence, |smiles| {
        tautomer_key_from_smiles(smiles, &rules)
    })
}

/// The canonical SMILES of the one tautomer that every tautomer of the input
/// normalizes to, for one SMILES or a sequence.
///
/// Unlike :func:`tautomer_key` the result is a valid SMILES, so it can be
/// parsed, drawn and stored as the record's structure. It is a fixed
/// representative, not a prediction of the dominant tautomer in solution.
/// Options, sequences, ``threads``, ``errors`` and ``check_valence`` work as in
/// :func:`tautomer_key` and :func:`canonical_smiles`.
///
/// >>> import oxidane as ox
/// >>> ox.canonical_tautomer("Oc1ccccn1")
/// 'O=c1[nH]cccc1'
/// >>> ox.canonical_tautomer(["Oc1ccccn1", "O=c1[nH]cccc1"])
/// ['O=c1[nH]cccc1', 'O=c1[nH]cccc1']
#[pyfunction]
#[pyo3(signature = (smiles, *, carbon_endpoints=false, ionizable_endpoints=false, threads=None, errors="keep", check_valence=false))]
fn canonical_tautomer(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    carbon_endpoints: bool,
    ionizable_endpoints: bool,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
) -> PyResult<Py<PyAny>> {
    let rules = tautomer_rules(carbon_endpoints, ionizable_endpoints);
    map_smiles(py, smiles, threads, errors, check_valence, |smiles| {
        normalized_smiles(smiles, &rules)
    })
}

/// The parent compound M that a spectral library records, as canonical SMILES.
///
/// Bonds from alkali and alkaline-earth metals to heteroatoms are broken
/// (``disconnect_metals``), each component becomes its canonical tautomer,
/// protons move until the net charge is as close to zero as the fixed charges
/// allow (``neutralize``), and known counterions are dropped
/// (``strip_salts``). Two unrelated organic components are both kept.
/// ``tautomer=False`` keeps each component in the tautomer it was drawn as,
/// for a database that standardizes charges and tautomers as separate steps.
/// Sequences, ``threads``, ``errors`` and ``check_valence`` work as in
/// :func:`canonical_smiles`.
///
/// >>> import oxidane as ox
/// >>> ox.parent_compound("CC(C)NCC(O)COc1cccc2ccccc12.Cl")
/// 'OC(COc1cccc2ccccc12)CNC(C)C'
/// >>> ox.parent_compound(["CC(=O)O[Na]", "CC[NH3+].[Cl-]"])
/// ['OC(=O)C', 'NCC']
/// >>> ox.parent_compound("Oc1ccccn1.Cl", tautomer=False)
/// 'Oc1ncccc1'
#[pyfunction]
#[pyo3(signature = (smiles, *, disconnect_metals=true, neutralize=true, strip_salts=true, tautomer=true, threads=None, errors="keep", check_valence=false))]
#[allow(clippy::too_many_arguments)]
fn parent_compound(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    disconnect_metals: bool,
    neutralize: bool,
    strip_salts: bool,
    tautomer: bool,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
) -> PyResult<Py<PyAny>> {
    let mut options = ParentOptions::default();
    options.disconnect_metals = disconnect_metals;
    options.neutralize = neutralize;
    options.strip_salts = strip_salts;
    options.tautomer = tautomer;
    map_smiles(py, smiles, threads, errors, check_valence, |smiles| {
        parent_smiles(smiles, &options)
    })
}

#[cfg(feature = "surge")]
mod isomers {
    use super::*;
    use oxidane::surge::{
        AromaticDedup, CountRange, ElementDefinition, IsomerGenerator, IsomerOptions,
    };
    use std::ops::ControlFlow;

    /// An int (exact count) or a `(low, high)` pair, `high` None for no limit.
    fn count_range(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<CountRange>> {
        let Some(value) = value else { return Ok(None) };
        if let Ok(n) = value.extract::<usize>() {
            return Ok(Some((n, Some(n))));
        }
        let (low, high): (usize, Option<usize>) = value
            .extract()
            .map_err(|_| PyTypeError::new_err("expected an int or a (low, high) pair"))?;
        Ok(Some((low, high)))
    }

    /// None/False: off; True or "carbon": surge's -R; "perceived": oxidane's
    /// aromaticity perception.
    fn aromatic(value: Option<&Bound<'_, PyAny>>) -> PyResult<AromaticDedup> {
        let Some(value) = value else {
            return Ok(AromaticDedup::Off);
        };
        if let Ok(flag) = value.extract::<bool>() {
            return Ok(if flag {
                AromaticDedup::CarbonRings
            } else {
                AromaticDedup::Off
            });
        }
        match value.extract::<String>().as_deref() {
            Ok("carbon") => Ok(AromaticDedup::CarbonRings),
            Ok("perceived") => Ok(AromaticDedup::Perceived),
            _ => Err(PyValueError::new_err(
                "aromatic_dedup must be a bool, \"carbon\" or \"perceived\"",
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn options(
        edges: Option<&Bound<'_, PyAny>>,
        three_cycles: Option<&Bound<'_, PyAny>>,
        four_cycles: Option<&Bound<'_, PyAny>>,
        five_cycles: Option<&Bound<'_, PyAny>>,
        six_cycles: Option<&Bound<'_, PyAny>>,
        carbon_six_rings: Option<&Bound<'_, PyAny>>,
        max_degree: usize,
        max_coordination: usize,
        no_triple_bonds: bool,
        even_cycles_only: bool,
        planar: bool,
        forbidden: Vec<u8>,
        aromatic_dedup: Option<&Bound<'_, PyAny>>,
        elements: Vec<String>,
    ) -> PyResult<IsomerOptions> {
        let extra_elements = elements
            .iter()
            .map(|e| match ElementDefinition::parse_prefix(e) {
                Ok((def, "")) => Ok(def),
                Ok(_) => Err(PyValueError::new_err(format!(
                    "trailing text in element {e:?}"
                ))),
                Err(error) => Err(PyValueError::new_err(error.to_string())),
            })
            .collect::<PyResult<_>>()?;
        Ok(IsomerOptions {
            edges: count_range(edges)?,
            max_degree,
            max_coordination,
            no_triple_bonds,
            three_cycles: count_range(three_cycles)?,
            four_cycles: count_range(four_cycles)?,
            five_cycles: count_range(five_cycles)?,
            six_cycles: count_range(six_cycles)?,
            carbon_six_rings: count_range(carbon_six_rings)?,
            even_cycles_only,
            planar,
            forbidden,
            aromatic_dedup: aromatic(aromatic_dedup)?,
            extra_elements,
            threads: 1,
        })
    }

    /// Every constitutional isomer of a molecular formula, written as the surge
    /// 2.0 structure generator writes it.
    ///
    /// ``formula`` uses surge's syntax: ``C6H6``, with ``Nx``, ``Px``, ``Sx``,
    /// ``Sy`` for higher valences and ``elements`` for surge ``-E`` definitions.
    /// ``format`` is ``"smiles"``, ``"sdf"`` or ``"alphabetic"``; ``limit`` stops
    /// after that many isomers. Ring counts (``three_cycles`` to ``six_cycles``,
    /// ``carbon_six_rings``) and ``edges`` take an exact count or a
    /// ``(low, high)`` pair with ``high=None`` for no limit. ``forbidden`` lists
    /// surge's ``-B`` substructure sets; ``aromatic_dedup`` is ``True`` or
    /// ``"carbon"`` for surge's ``-R``, or ``"perceived"`` for oxidane's own
    /// aromaticity. ``threads=0`` uses every core; the output is the same on any
    /// number of threads. Counts grow steeply with size, so call
    /// :func:`count_isomers` first. Invalid formulas raise ``ValueError``.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.generate_isomers("C4H6", limit=3)
    /// ['C=C=CC', 'C=CC=C', 'C#CCC']
    #[pyfunction]
    #[pyo3(signature = (formula, *, format="smiles", limit=None, edges=None, three_cycles=None,
        four_cycles=None, five_cycles=None, six_cycles=None, carbon_six_rings=None, max_degree=4,
        max_coordination=4, no_triple_bonds=false, even_cycles_only=false, planar=false, forbidden=Vec::new(),
        aromatic_dedup=None, elements=Vec::new(), threads=1))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn generate_isomers(
        py: Python<'_>,
        formula: &str,
        format: &str,
        limit: Option<usize>,
        edges: Option<&Bound<'_, PyAny>>,
        three_cycles: Option<&Bound<'_, PyAny>>,
        four_cycles: Option<&Bound<'_, PyAny>>,
        five_cycles: Option<&Bound<'_, PyAny>>,
        six_cycles: Option<&Bound<'_, PyAny>>,
        carbon_six_rings: Option<&Bound<'_, PyAny>>,
        max_degree: usize,
        max_coordination: usize,
        no_triple_bonds: bool,
        even_cycles_only: bool,
        planar: bool,
        forbidden: Vec<u8>,
        aromatic_dedup: Option<&Bound<'_, PyAny>>,
        elements: Vec<String>,
        threads: usize,
    ) -> PyResult<Vec<String>> {
        let options = options(
            edges,
            three_cycles,
            four_cycles,
            five_cycles,
            six_cycles,
            carbon_six_rings,
            max_degree,
            max_coordination,
            no_triple_bonds,
            even_cycles_only,
            planar,
            forbidden,
            aromatic_dedup,
            elements,
        )?;
        let kind = match format {
            "smiles" => 0,
            "sdf" => 1,
            "alphabetic" => 2,
            _ => {
                return Err(PyValueError::new_err(
                    "format must be \"smiles\", \"sdf\" or \"alphabetic\"",
                ));
            }
        };
        let mut surge = IsomerGenerator::from_surge_formula(formula, &options)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let write = |m: &oxidane::surge::Isomer<'_>, out: &mut Vec<String>| {
            let mut s = Vec::new();
            match kind {
                0 => m.write_smiles(&mut s),
                1 => m.write_sdf(&mut s),
                _ => m.write_alphabetic(&mut s),
            }
            out.push(String::from_utf8(s).expect("surge output is ASCII"));
        };
        py.detach(|| {
            let mut out = Vec::new();
            let full = |out: &Vec<String>| limit.is_some_and(|l| out.len() >= l);
            let result = if threads == 1 {
                surge.generate(|m| {
                    if full(&out) {
                        return ControlFlow::Break(());
                    }
                    write(m, &mut out);
                    ControlFlow::Continue(())
                })
            } else {
                surge.generate_parallel(threads, write, |batch| {
                    out.extend(batch);
                    if full(&out) {
                        ControlFlow::Break(())
                    } else {
                        ControlFlow::Continue(())
                    }
                })
            };
            if let Some(l) = limit {
                out.truncate(l);
            }
            result.map(|_| out)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// The number of constitutional isomers :func:`generate_isomers` would return,
    /// without building them.
    ///
    /// Takes the same formula and restriction arguments as
    /// :func:`generate_isomers`.
    ///
    /// >>> import oxidane as ox
    /// >>> ox.count_isomers("C6H6")
    /// 217
    /// >>> ox.count_isomers("C6H6", three_cycles=0, no_triple_bonds=True)
    /// 40
    #[pyfunction]
    #[pyo3(signature = (formula, *, edges=None, three_cycles=None, four_cycles=None,
        five_cycles=None, six_cycles=None, carbon_six_rings=None, max_degree=4,
        max_coordination=4, no_triple_bonds=false, even_cycles_only=false, planar=false, forbidden=Vec::new(),
        aromatic_dedup=None, elements=Vec::new(), threads=1))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn count_isomers(
        py: Python<'_>,
        formula: &str,
        edges: Option<&Bound<'_, PyAny>>,
        three_cycles: Option<&Bound<'_, PyAny>>,
        four_cycles: Option<&Bound<'_, PyAny>>,
        five_cycles: Option<&Bound<'_, PyAny>>,
        six_cycles: Option<&Bound<'_, PyAny>>,
        carbon_six_rings: Option<&Bound<'_, PyAny>>,
        max_degree: usize,
        max_coordination: usize,
        no_triple_bonds: bool,
        even_cycles_only: bool,
        planar: bool,
        forbidden: Vec<u8>,
        aromatic_dedup: Option<&Bound<'_, PyAny>>,
        elements: Vec<String>,
        threads: usize,
    ) -> PyResult<u64> {
        let options = options(
            edges,
            three_cycles,
            four_cycles,
            five_cycles,
            six_cycles,
            carbon_six_rings,
            max_degree,
            max_coordination,
            no_triple_bonds,
            even_cycles_only,
            planar,
            forbidden,
            aromatic_dedup,
            elements,
        )?;
        let mut surge = IsomerGenerator::from_surge_formula(formula, &options)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.detach(|| {
            if threads == 1 {
                surge.count()
            } else {
                surge.count_parallel(threads)
            }
        })
        .map(|stats| stats.molecules)
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

/// Draw a reaction network as one SVG from a JSON spec.
///
/// The spec holds ``species`` (``smiles``, optional ``label``, ``start``,
/// ``side`` and ``abundance``), ``reactions`` (``reactants`` and
/// ``products`` as species indices, optional ``label``, colour ``group``
/// and ``weight``), ``groups`` (names of the colour groups), ``title``,
/// ``subtitle``, ``structures`` (draw skeletal structures, otherwise SMILES)
/// and ``theme`` (``"light"`` or ``"dark"``). Species sit in columns by
/// generation. Raises ``ValueError`` on an invalid spec or a species index
/// out of range.
///
/// >>> import json, oxidane as ox
/// >>> spec = {"species": [{"smiles": "C=O", "start": True}, {"smiles": "OCC=O"}],
/// ...         "reactions": [{"reactants": [0, 0], "products": [1]}]}
/// >>> ox.render_network_svg(json.dumps(spec)).startswith("<svg")
/// True
#[pyfunction]
fn render_network_svg(py: Python<'_>, spec: &str) -> PyResult<String> {
    use oxidane::network::plot::{NetworkSpec, render_network};
    py.detach(|| NetworkSpec::from_json(spec).and_then(|s| render_network(&s)))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pymodule]
fn _oxidane(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "surge")]
    {
        module.add_function(wrap_pyfunction!(isomers::generate_isomers, module)?)?;
        module.add_function(wrap_pyfunction!(isomers::count_isomers, module)?)?;
    }
    common_subgraph::register(module)?;
    fingerprints::register(module)?;
    module.add_function(wrap_pyfunction!(canonical_smiles, module)?)?;
    module.add_function(wrap_pyfunction!(render_network_svg, module)?)?;
    module.add_function(wrap_pyfunction!(tautomer_key, module)?)?;
    module.add_function(wrap_pyfunction!(canonical_tautomer, module)?)?;
    module.add_function(wrap_pyfunction!(parent_compound, module)?)?;
    module.add_class::<PyMolecule>()?;
    module.add_class::<PyMolecularGeometry>()?;
    module.add_class::<MolParser>()?;
    module.add_class::<PyReactionRecord>()?;
    module.add_class::<Smarts>()?;
    module.add_class::<PyReactionSmarts>()?;
    module.add_function(wrap_pyfunction!(_reaction_to_svg, module)?)?;
    module.add_class::<aimnet2::PyAimnet2>()?;
    Ok(())
}
