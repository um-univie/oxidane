//! Migrated from um-univie/molecules-py, commit 0f1eaed5e592d00b131da387600146d733628262.
mod common_subgraph;
mod graph_edit;
mod inspection;

use oxidane::atom::Atom;
use oxidane::graph_algorithms::mol_canonization::{
    canonicalize_and_sort_smiles, canonize_mol, canonize_mol_inplace,
};
use oxidane::io::{
    CxSMARTSPattern, MOLParseError, SDFParseError, SMILESParseError, SMILESParser,
    SMARTSMatcher, SmilesParseOptions, ToSMILES, parse_cxsmarts,
};
use oxidane::molecule::base::MoleculeCore;
use oxidane::molecule::draw::{Draw, DrawOptions, Highlights, Rgb};
use oxidane::molecule::mass_spec::{ParentOptions, parent_smiles};
use oxidane::molecule::reaction::ReactionSmarts as RustReaction;
use oxidane::molecule::tautomer::{TautomerRules, normalized_smiles, tautomer_key_from_smiles};
use oxidane::molecule::{MolecularGraph, Molecule3D};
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

/// Refuses a SMILES with an atom bonded past every valence its element has;
/// see `oxidane::io::check_valences`.
fn check_valence(smiles: &str) -> Result<(), SMILESParseError> {
    check_valence_with(smiles, false)
}

fn check_valence_with(smiles: &str, ring_closure_after_branch: bool) -> Result<(), SMILESParseError> {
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
    let invalid = || PyValueError::new_err(format!("invalid colour {value}: use '#rrggbb' or an RGB tuple in [0, 1]"));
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

fn contains(graph: &MolecularGraph, query: &Bound<'_, PyAny>) -> PyResult<bool> {
    if let Ok(pattern) = query.extract::<PyRef<'_, Smarts>>() {
        Ok(graph.contains(&pattern.inner))
    } else if let Ok(source) = query.extract::<String>() {
        graph.contains_smarts(&source).map_err(value_error)
    } else {
        Err(PyTypeError::new_err(
            "query must be a SMARTS string or Smarts object",
        ))
    }
}

fn find_matches(
    graph: &MolecularGraph,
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
        let matcher = SMARTSMatcher::new(pattern, graph);
        let matcher = if use_chirality { matcher } else { matcher.ignoring_stereo() };
        Ok(matcher.find_mappings(uniquify, max_matches))
    };
    if let Ok(pattern) = query.extract::<PyRef<'_, Smarts>>() {
        search(&pattern.inner)
    } else if let Ok(source) = query.extract::<String>() {
        search(&parse_cxsmarts(&source).map_err(value_error)?)
    } else {
        Err(PyTypeError::new_err(
            "query must be a SMARTS string or Smarts object",
        ))
    }
}

#[pyclass(module = "oxidane")]
struct Smarts {
    inner: CxSMARTSPattern,
    source: String,
}

#[pymethods]
impl Smarts {
    #[new]
    fn new(smarts: &str) -> PyResult<Self> {
        Ok(Self {
            inner: parse_cxsmarts(smarts).map_err(value_error)?,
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
    #[getter]
    fn smarts(&self) -> String {
        self.source.clone()
    }
    fn num_atoms(&self) -> usize { self.inner.atoms.len() }
    fn atom_properties(&self) -> Vec<inspection::AtomProperties> {
        self.inner.atoms.iter().map(inspection::atom_properties).collect()
    }
    fn bonds(&self) -> Vec<(usize, usize, String)> {
        self.inner.bonds.iter().map(|(a,b,e)| (*a,*b,inspection::bond_symbol(e).to_owned())).collect()
    }
    /// The query's atoms and bonds as a literal graph, for drawing and layout.
    ///
    /// Atom *i* is query atom *i*: its element where the query fixes one,
    /// otherwise ``*``, with any charge or isotope the query fixes. Bonds keep
    /// their order; a bond the query leaves open (``~``, ``-,:``) is aromatic
    /// between two aromatic atoms and single otherwise. No hydrogens are
    /// added. This is a picture of the query, never a substitute for it.
    fn as_graph(&self) -> PyResult<PyMolecule> {
        Ok(PyMolecule { inner: self.display_graph()? })
    }
    /// Draw the query as :meth:`as_graph` lays it out; takes the same
    /// keyword arguments as ``Molecule.to_svg``.
    #[pyo3(signature = (**kwargs))]
    fn to_svg(&self, py: Python<'_>, kwargs: Option<&Bound<'_, pyo3::types::PyDict>>) -> PyResult<String> {
        let graph = Py::new(py, PyMolecule { inner: self.display_graph()? })?;
        graph.bind(py).call_method("to_svg", (), kwargs)?.extract()
    }
    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        self.to_svg(py, None)
    }
}

impl Smarts {
    fn display_graph(&self) -> PyResult<MolecularGraph> {
        let properties: Vec<_> = self.inner.atoms.iter().map(inspection::atom_properties).collect();
        if properties.is_empty() {
            return Err(PyValueError::new_err("query has no atoms"));
        }
        let atomic_numbers: Vec<u8> = properties
            .iter()
            .map(|p| p.0.and_then(|z| u8::try_from(z).ok()).filter(|&z| z <= 118).unwrap_or(0))
            .collect();
        let charges = properties.iter().map(|p| p.2.unwrap_or(0)).collect();
        let isotopes = properties
            .iter()
            .zip(&atomic_numbers)
            .map(|(p, &z)| p.4.filter(|&i| z != 0 && i > 0))
            .collect();
        let aromatic = |i: usize| properties[i].1;
        let bonds = self
            .inner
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
        graph_edit::from_graph(atomic_numbers, bonds, Some(charges), Some(isotopes), None, false)
    }
}

/// The original PyMolecule API, also exported as oxidane.Molecule.
#[pyclass(module = "oxidane")]
struct PyMolecule {
    inner: MolecularGraph,
}

#[pymethods]
impl PyMolecule {
    /// Standard InChI import. Unsupported fixed-H/reconnected layers are refused.
    #[staticmethod]
    fn from_inchi(inchi: &str) -> PyResult<Self> {
        if inchi.split('/').any(|s| s.starts_with('f') || s.starts_with('r')) {
            return Err(PyValueError::new_err("fixed-H and reconnected InChI layers are not supported"));
        }
        let parts = MolecularGraph::from_inchi(inchi).map_err(value_error)?;
        if parts.is_empty() { return Err(PyValueError::new_err("InChI must contain a molecule")); }
        Ok(Self { inner: MolecularGraph::combine(&parts.iter().collect::<Vec<_>>()) })
    }
    /// Ordinary terminal H atoms that the SMILES writer folds into their parent.
    fn foldable_hydrogens(&self) -> Vec<bool> {
        (0..self.inner.len()).map(|i| self.inner.hydrogen_folds_into_neighbour(i)).collect()
    }
    /// Element symbols in atom order; ``*`` for a wildcard.
    fn atomic_symbols(&self) -> Vec<String> {
        (0..self.inner.len())
            .map(|i| self.inner.get_atomic_symbol(i).unwrap_or("*").to_string())
            .collect()
    }
    fn aromatic_atoms(&self) -> Vec<bool> {
        (0..self.inner.len()).map(|i| self.inner.is_atom_aromatic(i)).collect()
    }
    fn coordinates_2d(&self) -> Vec<(f64, f64)> { self.inner.get_2d_coordinates() }
    /// Symmetrized smallest-ring set used by native SMARTS ring predicates.
    fn smallest_rings(&self) -> Vec<Vec<usize>> {
        oxidane::molecule::topology::smallest_rings(&self.inner)
    }
    fn rotatable_bond_count(&self) -> usize {
        oxidane::molecule::descriptors::MolecularDescriptors::rotatable_bond_count(&self.inner)
    }
    fn kekulized(&self) -> PyResult<Self> {
        use oxidane::molecule::experimental::MoleculeExperimental;
        let mut inner = self.inner.clone();
        inner.kekulize().map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }
    fn without_stereochemistry(&self) -> Self {
        let mut inner = self.inner.clone();
        inner.remove_stereochemistry();
        Self { inner }
    }
    /// Tetrahedral stereocentres as ``(atom, label)``: ``R``, ``S``, ``r``,
    /// ``s`` for assigned centres the CIP rules settle, ``?`` otherwise.
    /// Unassigned centres are listed only with ``include_unassigned=True``.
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
    /// Stored tetrahedral tags are relative to native index-sorted neighbours.
    fn tetrahedral_tags(&self) -> Vec<u16> {
        use oxidane::molecule::chirality::ChiralClass;
        (0..self.inner.len()).map(|i| match self.inner.get_chiral_class(i) {
            ChiralClass::TH(n) => n as u16, _ => 0
        }).collect()
    }
    /// Assign a tetrahedral tag relative to native index-sorted neighbours.
    fn with_tetrahedral_tag(&self, atom: usize, tag: u8) -> PyResult<Self> {
        use oxidane::molecule::chirality::ChiralClass;
        if atom >= self.inner.len() || tag > 2 {
            return Err(PyValueError::new_err("invalid atom index or tetrahedral tag"));
        }
        let mut inner = self.inner.clone();
        inner.initialize_chiral_classes();
        inner.chiral_classes_mut().unwrap()[atom] = if tag == 0 { ChiralClass::None } else { ChiralClass::TH(tag) };
        Ok(Self { inner })
    }
    /// Construct a literal graph: no implicit hydrogens or aromaticity perception.
    #[staticmethod]
    ///
    /// ``hydrogens`` gives each atom's hydrogen count, ``None`` entries taking
    /// the valence model's; the hydrogens are appended after all given atoms.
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
            inner: graph_edit::from_graph(atomic_numbers, bonds, charges, isotopes, hydrogens, check_valence)?,
        })
    }

    /// The same molecule with ordinary hydrogens moved after every other atom.
    ///
    /// Other atoms keep their relative order, so their indices become what a
    /// hydrogen-suppressed toolkit would assign. Stereo is kept.
    #[pyo3(signature = (*, drop_stereo=false))]
    fn with_hydrogens_last(&self, drop_stereo: bool) -> PyResult<Self> {
        Ok(Self { inner: graph_edit::hydrogens_last(&self.inner, drop_stereo)? })
    }

    /// Whether each atom is an ordinary hydrogen (no isotope or charge,
    /// one bond, to a non-hydrogen).
    fn plain_hydrogens(&self) -> Vec<bool> {
        (0..self.inner.len()).map(|i| graph_edit::plain_hydrogen(&self.inner, i)).collect()
    }

    /// Extract atoms in the given order, optionally retaining only selected bonds.
    /// Bond endpoints use the source molecule's indices. Hydrogens are not filled.
    /// ``include_hydrogens=True`` appends the ordinary hydrogens bonded to the
    /// chosen atoms, so the fragment keeps their hydrogen counts.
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
                    return Err(pyo3::exceptions::PyIndexError::new_err(format!("atom index {atom} out of range")));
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
            inner: graph_edit::subgraph(&self.inner, &atoms, bonds, drop_stereo)?,
        })
    }

    /// Disjoint union. The other molecule's indices are offset by self.num_atoms().
    fn combine(&self, other: &PyMolecule) -> Self {
        Self {
            inner: MolecularGraph::combine(&[&self.inner, &other.inner]),
        }
    }

    /// Add a bond or replace its order in a copy, preserving atom indices.
    ///
    /// ``adjust_hydrogens=True`` trades hydrogens on both ends for the change
    /// in bond order, as a hydrogen-suppressed toolkit would; a hydrogen that
    /// leaves a stereocentre hands its place to the new partner.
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
                inner: graph_edit::rebond_adjusting_hydrogens(
                    &self.inner, begin, end, Some(order), check_valence, drop_stereo,
                )?,
            });
        }
        Ok(Self {
            inner: graph_edit::with_bond(
                &self.inner, begin, end, order, check_valence, drop_stereo,
            )?,
        })
    }

    /// Remove an existing bond in a copy; no atoms are removed or renumbered.
    #[pyo3(signature = (begin, end, *, drop_stereo=false, adjust_hydrogens=false))]
    fn without_bond(&self, begin: usize, end: usize, drop_stereo: bool, adjust_hydrogens: bool) -> PyResult<Self> {
        if adjust_hydrogens {
            if !self.inner.atom_bonds().get(begin).is_some_and(|b| b.iter().any(|b| b.target() == end)) {
                return Err(PyValueError::new_err("bond does not exist"));
            }
            return Ok(Self {
                inner: graph_edit::rebond_adjusting_hydrogens(&self.inner, begin, end, None, false, drop_stereo)?,
            });
        }
        Ok(Self {
            inner: graph_edit::without_bond(&self.inner, begin, end, drop_stereo)?,
        })
    }

    /// Append hydrogens according to Oxidane's valence model, keeping existing indices.
    #[pyo3(signature = (*, drop_stereo=false))]
    fn with_hydrogens(&self, drop_stereo: bool) -> PyResult<Self> {
        Ok(Self {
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
            check_valence_with(smiles.trim(), ring_closure_after_branch).map_err(value_error)?;
        }
        // Keep every dot-separated component, including counterions.
        let options = SmilesParseOptions { ring_closure_after_branch, ..Default::default() };
        let molecules = MolecularGraph::from_smiles_with(smiles.trim(), options).map_err(value_error)?;
        if molecules.is_empty() {
            return Err(PyValueError::new_err("SMILES must contain a molecule"));
        }
        let references = molecules.iter().collect::<Vec<_>>();
        Ok(Self {
            inner: MolecularGraph::combine(&references),
        })
    }
    fn to_smiles(&self) -> String {
        self.inner.to_smiles()
    }
    /// A readable query for this molecule's non-hydrogen atoms, written
    /// depth-first as :func:`find_common_core` writes a core: ``atoms`` is
    /// ``"elements"`` (``[#6]``, hydrogens and charge left open) or
    /// ``"exact"``; ``bonds`` is ``"order"``, ``"aromatic_as_single"`` or
    /// ``"any"``. Returns ``(smarts, atoms)``, ``atoms`` giving the molecule
    /// atom behind each query atom.
    #[pyo3(signature = (*, atoms="elements", bonds="order"))]
    fn to_query_smarts(&self, atoms: &str, bonds: &str) -> PyResult<(String, Vec<usize>)> {
        use oxidane::graph_algorithms::mcsplit::{AtomComparison, BondComparison, CommonCore, McsOptions};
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
                _ => return Err(PyValueError::new_err("bonds must be 'order', 'aromatic_as_single' or 'any'")),
            },
            ..Default::default()
        };
        let heavy: Vec<usize> = (0..self.inner.len())
            .filter(|&i| self.inner.atomic_numbers()[i] != 1 || !graph_edit::plain_hydrogen(&self.inner, i))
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
        let core = CommonCore { reference_atoms: heavy, reference_bonds, timed_out: false, observed_orders };
        Ok(core.smarts(&self.inner, &options))
    }
    /// Export a query whose atom order equals this graph's atom order.
    /// Includes explicit H and stereo; drop_stereo=True omits stereo predicates.
    #[pyo3(signature = (*, drop_stereo=false))]
    fn to_smarts(&self, drop_stereo: bool) -> PyResult<String> {
        self.inner.to_smarts(drop_stereo)
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }
    fn canonize_mol(&self) -> Self {
        Self {
            inner: canonize_mol(&self.inner),
        }
    }
    fn canonize(&mut self) {
        canonize_mol_inplace(&mut self.inner);
    }
    /// The same string `oxidane.canonical_smiles` gives for this molecule's SMILES.
    fn to_canonical_smiles(&self) -> PyResult<String> {
        canonicalize_and_sort_smiles(&self.inner.to_smiles(), true).map_err(value_error)
    }
    /// The same string `oxidane.tautomer_key` gives for this molecule's SMILES.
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
    /// The same string `oxidane.canonical_tautomer` gives for this molecule's SMILES.
    #[pyo3(signature = (*, carbon_endpoints=false, ionizable_endpoints=false))]
    fn canonical_tautomer(
        &self,
        carbon_endpoints: bool,
        ionizable_endpoints: bool,
    ) -> PyResult<String> {
        let rules = tautomer_rules(carbon_endpoints, ionizable_endpoints);
        normalized_smiles(&self.inner.to_smiles(), &rules).map_err(value_error)
    }

    /// Invalid queries raise ValueError; an absent pattern returns False.
    fn contains_smarts(&self, smarts: &str) -> PyResult<bool> {
        self.inner.contains_smarts(smarts).map_err(value_error)
    }
    /// Accept a SMARTS string or reuse an already parsed Smarts object.
    fn contains(&self, query: &Bound<'_, PyAny>) -> PyResult<bool> {
        contains(&self.inner, query)
    }

    /// Query-ordered atom mappings, including symmetry when uniquify=False.
    /// The result limit stops enumeration, but is not a time limit.
    #[pyo3(signature = (query, *, uniquify=true, max_matches=1000, use_chirality=true))]
    fn find_matches(
        &self,
        query: &Bound<'_, PyAny>,
        uniquify: bool,
        max_matches: usize,
        use_chirality: bool,
    ) -> PyResult<Vec<Vec<usize>>> {
        find_matches(&self.inner, query, uniquify, max_matches, use_chirality)
    }

    /// Hill formula with explicit isotope labels, without a charge suffix.
    /// Hill formula. ``charge=True`` appends the net charge as RDKit writes
    /// it: ``C2H3O2-``, ``H4N+``, ``C6H5+2``.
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

    /// Sum of neutral atomic isotope masses, without electron/ion correction.
    /// Unavailable isotope masses give NaN, and wildcard atoms contribute zero.
    /// For a charged species use :meth:`ion_mass`.
    fn monoisotopic_mass(&self) -> f64 {
        self.inner.monoisotopic_mass()
    }

    /// Monoisotopic mass of the species as charged: :meth:`monoisotopic_mass`
    /// less one electron mass per unit of net positive charge (plus one per
    /// negative). Equal to :meth:`monoisotopic_mass` for a neutral molecule.
    fn ion_mass(&self) -> f64 {
        oxidane::molecule::mass_spec::ion_mass(&self.inner)
    }

    /// Standard atomic weights, using exact masses for explicitly labelled isotopes.
    fn molecular_weight(&self) -> f64 {
        oxidane::molecule::descriptors::MolecularDescriptors::molecular_weight(&self.inner)
    }

    fn formal_charge(&self) -> i32 {
        // Widen before summing: a disconnected input may have many charged atoms.
        self.inner
            .charges()
            .iter()
            .map(|&charge| i32::from(charge))
            .sum()
    }

    /// Number of stored atoms, including hydrogens added during parsing.
    fn num_atoms(&self) -> usize {
        self.inner.number_of_atoms()
    }

    fn num_heavy_atoms(&self) -> usize {
        self.inner
            .atomic_numbers()
            .iter()
            .filter(|&&z| z > 1)
            .count()
    }

    /// Atomic numbers in molecule-index order, including stored hydrogens.
    fn atomic_numbers(&self) -> Vec<u16> {
        self.inner
            .atomic_numbers()
            .iter()
            .map(|&z| u16::from(z))
            .collect()
    }

    fn charges(&self) -> Vec<i8> {
        self.inner.charges().to_vec()
    }

    /// Explicit isotope labels in molecule-index order; None means unlabelled.
    fn isotopes(&self) -> Vec<Option<u16>> {
        (0..self.inner.number_of_atoms())
            .map(|i| self.inner.get_isotope(i))
            .collect()
    }

    /// Each stored bond once, as (begin, end, symbol), with begin < end.
    /// Symbols are -, =, #, :, $, ->, / and \\, preserving directional bonds.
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

    /// Export a 2D SVG without importing IPython or displaying anything.
    ///
    /// ``highlight_atoms`` is a list of atom indices (default colour) or a
    /// dict from index to colour; ``highlight_bonds`` is ``None`` (bonds whose
    /// atoms share a highlight colour), a list of ``(i, j)`` pairs, or a dict
    /// from pair to colour. Colours are ``"#rgb"``, ``"#rrggbb"`` or an RGB
    /// tuple of floats in [0, 1]. ``atom_notes`` maps indices to short text;
    /// ``atom_indices=True`` numbers every heavy atom. ``atom_labels`` maps
    /// indices to text drawn in place of the element symbol (``{0: "R"}``).
    ///
    /// ``coordinates`` gives one ``(x, y)`` per atom, in atom order, to draw
    /// instead of the generated layout (for example a rotated
    /// :meth:`coordinates_2d`); wedges follow the given geometry.
    /// ``font_size``, ``stroke_width``, ``bond_length`` and ``padding`` are in
    /// pixels; ``atom_colors=False`` draws every label in the bond colour, and
    /// ``background=False`` leaves the background transparent; ``note_scale``
    /// sets the note font size relative to the label font.
    /// ``fold_stereo_hydrogens=True`` hides the hydrogen of a stereocentre that
    /// has an exocyclic heavy substituent to carry the wedge.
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
            .draw(py, width, height, highlight_atoms, highlight_bonds, atom_notes, atom_indices,
                  highlight_radius, atom_labels, coordinates, font_size, stroke_width, bond_length,
                  padding, atom_colors, background, note_scale, fold_stereo_hydrogens)?
            .0)
    }

    /// :meth:`to_svg` and the ``(x, y)`` at which each atom was drawn, in SVG
    /// pixels and atom order, for placing click targets over the drawing. A
    /// folded hydrogen reports its parent's position. Takes the same keyword
    /// arguments as :meth:`to_svg`.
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
        self.draw(py, width, height, highlight_atoms, highlight_bonds, atom_notes, atom_indices,
                  highlight_radius, atom_labels, coordinates, font_size, stroke_width, bond_length,
                  padding, atom_colors, background, note_scale, fold_stereo_hydrogens)
    }
    /// Display immediately, including inside loops. Returns None.
    #[pyo3(signature = (*, width=400, height=300))]
    fn plot(&self, py: Python<'_>, width: u32, height: u32) -> PyResult<()> {
        plot(py, self.draw(py, width, height, None, None, None, false, 0.3, None, None, None, None,
                           None, None, true, true, 0.6, false)?.0)
    }
    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        Ok(self.draw(py, 400, 300, None, None, None, false, 0.3, None, None, None, None, None, None,
                     true, true, 0.6, false)?.0)
    }
    fn __repr__(&self) -> String {
        format!("Molecule({:?})", self.to_smiles())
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
            highlights.atom_notes.retain(|(i, _)| notes.binary_search_by_key(i, |(j, _)| *j).is_err());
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
                    "coordinates has {} points for {} atoms", points.len(), self.inner.len())));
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

#[pyclass(module = "oxidane")]
struct PyMolecule3D {
    inner: Molecule3D,
}

#[pymethods]
impl PyMolecule3D {
    fn canonize_mol(&self) -> Self {
        Self {
            inner: canonize_mol(&self.inner),
        }
    }
    fn canonize(&mut self) {
        canonize_mol_inplace(&mut self.inner);
    }
    fn to_smiles(&self) -> String {
        self.inner.to_smiles()
    }
    /// The same string `oxidane.canonical_smiles` gives for this molecule's SMILES.
    fn to_canonical_smiles(&self) -> PyResult<String> {
        canonicalize_and_sort_smiles(&self.inner.to_smiles(), true).map_err(value_error)
    }
    fn to_graph(&self) -> PyMolecule {
        PyMolecule {
            inner: self.inner.to_graph(),
        }
    }
    fn contains_smarts(&self, smarts: &str) -> PyResult<bool> {
        self.inner.contains_smarts(smarts).map_err(value_error)
    }
    fn contains(&self, query: &Bound<'_, PyAny>) -> PyResult<bool> {
        contains(&self.inner.to_graph(), query)
    }
    /// Draw the stored bonds as a 2D depiction; coordinates are not modified.
    #[pyo3(signature = (*, width=400, height=300))]
    fn to_svg(&self, py: Python<'_>, width: u32, height: u32) -> PyResult<String> {
        svg(py, self.inner.to_svg(), width, height)
    }
    #[pyo3(signature = (*, width=400, height=300))]
    fn plot(&self, py: Python<'_>, width: u32, height: u32) -> PyResult<()> {
        plot(py, self.to_svg(py, width, height)?)
    }
    fn _repr_svg_(&self, py: Python<'_>) -> PyResult<String> {
        self.to_svg(py, 400, 300)
    }
    fn __repr__(&self) -> String {
        format!("Molecule3D({:?})", self.to_smiles())
    }
}

#[pyclass(module = "oxidane")]
struct MolParser;

#[pymethods]
impl MolParser {
    #[new]
    fn new() -> Self {
        Self
    }

    /// Read SDF or counted XYZ frames. I/O errors raise OSError, malformed input ValueError.
    /// Other Python threads run while the file is read.
    fn parse_file(&self, py: Python<'_>, file_path: PathBuf) -> PyResult<Vec<PyMolecule3D>> {
        let extension = file_path
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let molecules = match extension.as_str() {
            "xyz" => parse_xyz(&std::fs::read_to_string(file_path)?)?,
            "sdf" => {
                py.detach(|| Molecule3D::from_sdf(file_path))
                    .map_err(|error| match error {
                        SDFParseError::IoError(error)
                        | SDFParseError::MOLParseError(MOLParseError::IoError(error)) => {
                            PyErr::from(error)
                        }
                        other => value_error(other),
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
            .map(|inner| PyMolecule3D { inner })
            .collect())
    }
}

// The historical Rust XYZ convenience reader panics on file-open failures and
// skips malformed rows. Parse counted frames here so Python always gets errors
// and multi-frame files cannot be silently merged into a single structure.
fn parse_xyz(input: &str) -> PyResult<Vec<Molecule3D>> {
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
            result.push(Molecule3D::from_atoms(&atoms));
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
        result.push(Molecule3D::from_atoms(&atoms));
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

#[pyclass(module = "oxidane", name = "ReactionSmarts")]
struct PyReactionSmarts {
    inner: RustReaction,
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
    fn apply(&self, molecule: &PyMolecule) -> Vec<PyMolecule> {
        self.inner
            .apply(&molecule.inner)
            .into_iter()
            .map(|inner| PyMolecule { inner })
            .collect()
    }
    fn apply_to(&self, reactants: Vec<PyRef<'_, PyMolecule>>) -> Vec<PyMolecule> {
        let references = reactants
            .iter()
            .map(|molecule| &molecule.inner)
            .collect::<Vec<_>>();
        self.inner
            .apply_to(&references)
            .into_iter()
            .map(|inner| PyMolecule { inner })
            .collect()
    }
    /// Show exact SMARTS, or draw all concrete outcomes with reactants supplied.
    #[pyo3(signature = (*, reactants=None, width=800, height=260))]
    fn to_svg(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        reactants: Option<Vec<PyRef<'_, PyMolecule>>>,
        width: u32,
        height: u32,
    ) -> PyResult<String> {
        py.import("oxidane._display")?
            .getattr("rule_svg")?
            .call1((slf, reactants, width, height))?
            .extract()
    }
    #[pyo3(signature = (*, reactants=None, width=800, height=260))]
    fn plot(
        slf: PyRef<'_, Self>,
        py: Python<'_>,
        reactants: Option<Vec<PyRef<'_, PyMolecule>>>,
        width: u32,
        height: u32,
    ) -> PyResult<()> {
        plot(py, Self::to_svg(slf, py, reactants, width, height)?)
    }
    fn _repr_svg_(slf: PyRef<'_, Self>, py: Python<'_>) -> PyResult<String> {
        Self::to_svg(slf, py, None, 800, 260)
    }
}

/// The rules a key is made under. The default pools the whole record and
/// moves protons between every ionizable site; without ionizable endpoints
/// only heteroatom tautomers count, each component on its own.
fn key_rules(carbon_endpoints: bool, ionizable_endpoints: bool, charge_reduced: bool) -> TautomerRules {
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
    let on_error = OnError::parse(errors)?;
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
    let answers: Vec<Option<Result<String, SMILESParseError>>> =
        py.detach(|| match (threads, pool) {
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
                let message = format!("cannot read SMILES {input:?}{place}: {error:?}");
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
                        list.push(Some(input));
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
    if single {
        Ok(list.pop().flatten().into_pyobject(py)?.into_any().unbind())
    } else {
        Ok(list.into_pyobject(py)?.into_any().unbind())
    }
}

/// Canonical SMILES; components are canonized separately and sorted.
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

/// A string every tautomer of the input shares.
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

/// The canonical SMILES of the one tautomer every tautomer of the input
/// normalizes to.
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

/// The parent compound M a spectral library records: metals drawn as bonds
/// broken, each component's canonical tautomer, protons moved until the net
/// charge is as close to zero as the fixed charges allow, and counterions
/// dropped.
#[pyfunction]
#[pyo3(signature = (smiles, *, disconnect_metals=true, neutralize=true, strip_salts=true, threads=None, errors="keep", check_valence=false))]
#[allow(clippy::too_many_arguments)]
fn parent_compound(
    py: Python<'_>,
    smiles: &Bound<'_, PyAny>,
    disconnect_metals: bool,
    neutralize: bool,
    strip_salts: bool,
    threads: Option<usize>,
    errors: &str,
    check_valence: bool,
) -> PyResult<Py<PyAny>> {
    let mut options = ParentOptions::default();
    options.disconnect_metals = disconnect_metals;
    options.neutralize = neutralize;
    options.strip_salts = strip_salts;
    map_smiles(py, smiles, threads, errors, check_valence, |smiles| {
        parent_smiles(smiles, &options)
    })
}

#[cfg(feature = "surge")]
mod isomers {
    use super::*;
    use oxidane::surge::{AromaticDedup, CountRange, ElementDefinition, IsomerGenerator, IsomerOptions};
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
        let Some(value) = value else { return Ok(AromaticDedup::Off) };
        if let Ok(flag) = value.extract::<bool>() {
            return Ok(if flag { AromaticDedup::CarbonRings } else { AromaticDedup::Off });
        }
        match value.extract::<String>().as_deref() {
            Ok("carbon") => Ok(AromaticDedup::CarbonRings),
            Ok("perceived") => Ok(AromaticDedup::Perceived),
            _ => Err(PyValueError::new_err("aromatic_dedup must be a bool, \"carbon\" or \"perceived\"")),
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
                Ok(_) => Err(PyValueError::new_err(format!("trailing text in element {e:?}"))),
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

    /// Every constitutional isomer of `formula`, as surge would write it.
    /// `format` is "smiles", "sdf" or "alphabetic"; `limit` stops early.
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
            edges, three_cycles, four_cycles, five_cycles, six_cycles, carbon_six_rings, max_degree,
            max_coordination, no_triple_bonds, even_cycles_only, planar, forbidden, aromatic_dedup, elements,
        )?;
        let kind = match format {
            "smiles" => 0,
            "sdf" => 1,
            "alphabetic" => 2,
            _ => return Err(PyValueError::new_err("format must be \"smiles\", \"sdf\" or \"alphabetic\"")),
        };
        let mut surge = IsomerGenerator::from_surge_formula(formula, &options).map_err(|e| PyValueError::new_err(e.to_string()))?;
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
                    if full(&out) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
                })
            };
            if let Some(l) = limit {
                out.truncate(l);
            }
            result.map(|_| out)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// The number of constitutional isomers `generate_isomers` would return.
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
            edges, three_cycles, four_cycles, five_cycles, six_cycles, carbon_six_rings, max_degree,
            max_coordination, no_triple_bonds, even_cycles_only, planar, forbidden, aromatic_dedup, elements,
        )?;
        let mut surge = IsomerGenerator::from_surge_formula(formula, &options).map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.detach(|| if threads == 1 { surge.count() } else { surge.count_parallel(threads) })
            .map(|stats| stats.molecules)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }
}

#[pymodule]
fn _oxidane(module: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "surge")]
    {
        module.add_function(wrap_pyfunction!(isomers::generate_isomers, module)?)?;
        module.add_function(wrap_pyfunction!(isomers::count_isomers, module)?)?;
    }
    common_subgraph::register(module)?;
    module.add_function(wrap_pyfunction!(canonical_smiles, module)?)?;
    module.add_function(wrap_pyfunction!(tautomer_key, module)?)?;
    module.add_function(wrap_pyfunction!(canonical_tautomer, module)?)?;
    module.add_function(wrap_pyfunction!(parent_compound, module)?)?;
    module.add_class::<PyMolecule>()?;
    module.add_class::<PyMolecule3D>()?;
    module.add_class::<MolParser>()?;
    module.add_class::<Smarts>()?;
    module.add_class::<PyReactionSmarts>()?;
    Ok(())
}
