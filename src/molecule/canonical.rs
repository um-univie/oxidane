use crate::graph_algorithms::mol_canonization::canonize_mol;
use crate::io::{MoleculeMatchContext, SMILESParseError};
use crate::molecular_formula::MolecularFormula;
use crate::molecule::crippen::crippen_descriptors;
use crate::molecule::descriptors::MolecularDescriptors;
use crate::molecule::molecular_graph::MolecularGraph;
use crate::prelude::*;
use chemistry_consts::ELECTRON_MASS_AMU;
use std::collections::hash_map::DefaultHasher;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::ops::Deref;
use std::sync::{Arc, OnceLock};

/// Parses a SMILES string that must describe exactly one molecule.
///
/// `MolecularGraph::from_smiles_single` keeps the first `.`-separated fragment
/// and drops the rest, so `CC.O` would quietly become ethane. A species is one
/// connected molecule, so a second fragment is an error here, and so is a
/// string with no atoms at all.
pub fn parse_one_molecule(smiles: &str) -> Result<MolecularGraph, SMILESParseError> {
    let mut fragments = MolecularGraph::from_smiles(smiles)?;
    match fragments.len() {
        1 if fragments[0].atomic_numbers().is_empty() => Err(SMILESParseError::NoMolecules),
        1 => Ok(fragments.swap_remove(0)),
        0 => Err(SMILESParseError::NoMolecules),
        _ => Err(SMILESParseError::UnexpectedCharacter(
            '.',
            smiles.to_string(),
        )),
    }
}

#[derive(Debug)]
struct CanonicalMoleculeData {
    smiles: String,
    smiles_hash: u64,
    graph: MolecularGraph,
    carbon_count: usize,
    heavy_atom_count: usize,
    heavy_atom_indices: Vec<usize>,
    /// Computed on first use: most molecules a rule makes are never asked.
    descriptors: OnceLock<Descriptors>,
    /// The ring and aromaticity analysis SMARTS matching needs, computed on
    /// first use and then shared by every rule matched against the molecule.
    match_context: OnceLock<MoleculeMatchContext>,
}

#[derive(Debug)]
struct Descriptors {
    log_p: f64,
    molar_refractivity: f64,
    monoisotopic_mass: f64,
    molecular_weight: f64,
}

impl Descriptors {
    fn of(graph: &MolecularGraph) -> Self {
        let (log_p, molar_refractivity) = crippen_descriptors(graph);
        Self {
            log_p,
            molar_refractivity,
            monoisotopic_mass: graph.monoisotopic_mass(),
            molecular_weight: graph.molecular_weight(),
        }
    }
}

/// A molecule whose atoms, bonds, and SMILES representation are in canonical form.
///
/// Equality and hashing are based on the unique canonical SMILES string.
/// Ordering uses the same immutable string. The graph's internal ring cache
/// does not participate in any of these operations, so this type is a stable
/// map/set key even when graph queries populate that cache (see `clippy.toml`).
/// Backed by an `Arc` for zero-cost copying and cloning across simulation steps.
#[derive(Clone, Debug)]
pub struct CanonicalMolecule {
    inner: Arc<CanonicalMoleculeData>,
}

impl CanonicalMolecule {
    /// Creates a canonical molecule from a SMILES string.
    pub fn from_smiles(smiles: &str) -> Result<Self, SMILESParseError> {
        Ok(Self::from_graph(&parse_one_molecule(smiles)?))
    }

    /// Creates a canonical molecule from a `MolecularGraph`.
    pub fn from_graph(mol: &MolecularGraph) -> Self {
        Self::from_canonical_graph(canonize_mol(mol))
    }

    /// Wraps a graph `canonize_mol` (or a variant of it) has just returned,
    /// without canonizing it again.
    pub(crate) fn from_canonical_graph(canon: MolecularGraph) -> Self {
        let smiles = canon.to_smiles();
        let carbon_count = canon.atomic_numbers.iter().filter(|&&z| z == 6).count();
        let heavy_atom_count = canon.atomic_numbers.iter().filter(|&&z| z > 1).count();
        let heavy_atom_indices: Vec<usize> = canon
            .atomic_numbers
            .iter()
            .enumerate()
            .filter(|&(_, &z)| z > 1)
            .map(|(i, _)| i)
            .collect();

        // Pre-compute hash for O(1) HashMap/HashSet operations
        let smiles_hash = {
            let mut hasher = DefaultHasher::new();
            smiles.hash(&mut hasher);
            hasher.finish()
        };

        Self {
            inner: Arc::new(CanonicalMoleculeData {
                smiles,
                smiles_hash,
                graph: canon,
                carbon_count,
                heavy_atom_count,
                heavy_atom_indices,
                descriptors: OnceLock::new(),
                match_context: OnceLock::new(),
            }),
        }
    }

    /// The molecule's rings and aromaticity as SMARTS matching sees them,
    /// worked out once rather than for every pattern matched against it.
    #[inline]
    pub fn match_context(&self) -> &MoleculeMatchContext {
        self.inner
            .match_context
            .get_or_init(|| MoleculeMatchContext::new(&self.inner.graph))
    }

    fn descriptors(&self) -> &Descriptors {
        self.inner
            .descriptors
            .get_or_init(|| Descriptors::of(&self.inner.graph))
    }

    /// Returns the canonical SMILES representation.
    #[inline]
    pub fn smiles(&self) -> &str {
        &self.inner.smiles
    }

    /// Returns a reference to the underlying canonical `MolecularGraph`.
    #[inline]
    pub fn graph(&self) -> &MolecularGraph {
        &self.inner.graph
    }

    /// Number of carbon atoms in the molecule.
    #[inline]
    pub fn carbon_count(&self) -> usize {
        self.inner.carbon_count
    }

    /// Number of heavy (non-hydrogen) atoms in the molecule.
    #[inline]
    pub fn heavy_atom_count(&self) -> usize {
        self.inner.heavy_atom_count
    }

    /// Wildman-Crippen octanol-water partition coefficient (logP).
    #[inline]
    pub fn log_p(&self) -> f64 {
        self.descriptors().log_p
    }

    /// Wildman-Crippen molar refractivity (MR).
    #[inline]
    pub fn molar_refractivity(&self) -> f64 {
        self.descriptors().molar_refractivity
    }

    /// Monoisotopic exact mass of the molecule in Daltons.
    #[inline]
    pub fn monoisotopic_mass(&self) -> f64 {
        self.descriptors().monoisotopic_mass
    }

    /// Monoisotopic exact mass (alias for `monoisotopic_mass`).
    #[inline]
    pub fn exact_mass(&self) -> f64 {
        self.descriptors().monoisotopic_mass
    }

    /// Average molecular weight of the molecule in g/mol.
    #[inline]
    pub fn molecular_weight(&self) -> f64 {
        self.descriptors().molecular_weight
    }

    /// Nominal integer mass of the molecule (rounded monoisotopic mass).
    #[inline]
    pub fn nominal_mass(&self) -> u32 {
        self.descriptors().monoisotopic_mass.round() as u32
    }

    /// Total formal charge of the molecule.
    #[inline]
    pub fn formal_charge(&self) -> i32 {
        self.inner.graph.charges().iter().map(|&c| c as i32).sum()
    }

    /// Mass-to-charge ratio (m/z) of the ion in Da per elementary charge: its
    /// monoisotopic mass divided by |z|.
    ///
    /// The mass of an ion is that of its atoms without the electrons it has
    /// lost, or with those it has gained. A neutral molecule is taken as the
    /// cation left when it loses `default_charge` electrons (at least one),
    /// the M⁺• of electron ionisation.
    ///
    /// ```
    /// use oxidane::molecule::CanonicalMolecule;
    ///
    /// let ammonium = CanonicalMolecule::from_smiles("[NH4+]").unwrap();
    /// assert!((ammonium.mz(1) - 18.03383).abs() < 1e-5);
    /// ```
    #[inline]
    pub fn mz(&self, default_charge: usize) -> f64 {
        let charge = match self.formal_charge() {
            0 => default_charge.max(1) as f64,
            charge => f64::from(charge),
        };
        (self.monoisotopic_mass() - charge * ELECTRON_MASS_AMU) / charge.abs()
    }

    /// Nominal integer mass-to-charge ratio (m/z): rounded integer value of monoisotopic mass / |z|.
    #[inline]
    pub fn nominal_mz(&self, default_charge: usize) -> u32 {
        self.mz(default_charge).round() as u32
    }

    /// Chemical formula in Hill system format: C, then H, then the other
    /// elements alphabetically; without carbon, all alphabetically.
    ///
    /// The counts are oxidane's `MolecularFormula`; only the order is
    /// Hill's, where `MolecularFormula`'s `Display` is alphabetical.
    pub fn formula(&self) -> String {
        let formula = MolecularFormula::from_molecule(&self.inner.graph);
        let mut elements: Vec<(String, usize)> = formula
            .elements()
            .iter()
            .map(|(&z, &n)| (crate::molecule::rule::element_symbol(z), n))
            .collect();
        let carbon = elements.iter().any(|(s, _)| s == "C");
        elements.sort_by_key(|(s, _)| (!(carbon && s == "C"), !(carbon && s == "H"), s.clone()));
        elements
            .into_iter()
            .map(|(s, n)| if n == 1 { s } else { format!("{s}{n}") })
            .collect()
    }

    /// Full ionic formula formatted with brackets and charge sign (e.g. `[C2H3O]+` or `[C6H12O]+*`).
    pub fn ion_formula(&self, default_charge_sign: Option<&str>) -> String {
        let base = self.formula();
        let fc = self.formal_charge();
        if fc > 0 {
            let chg = if fc == 1 {
                "+".to_string()
            } else {
                format!("{}+", fc)
            };
            format!("[{}]{}", base, chg)
        } else if fc < 0 {
            let chg = if fc == -1 {
                "-".to_string()
            } else {
                format!("{}-", fc.abs())
            };
            format!("[{}]{}", base, chg)
        } else if let Some(sign) = default_charge_sign {
            format!("[{}]{}", base, sign)
        } else {
            base
        }
    }

    /// Number of oxygen atoms in the molecule.
    #[inline]
    pub fn oxygen_count(&self) -> usize {
        self.inner
            .graph
            .atomic_numbers
            .iter()
            .filter(|&&z| z == 8)
            .count()
    }

    /// Number of hydrogen atoms in the molecule.
    #[inline]
    pub fn hydrogen_count(&self) -> usize {
        self.inner
            .graph
            .atomic_numbers
            .iter()
            .filter(|&&z| z == 1)
            .count()
    }

    /// Number of nitrogen atoms in the molecule.
    #[inline]
    pub fn nitrogen_count(&self) -> usize {
        self.inner
            .graph
            .atomic_numbers
            .iter()
            .filter(|&&z| z == 7)
            .count()
    }

    /// Number of chlorine atoms in the molecule.
    #[inline]
    pub fn chlorine_count(&self) -> usize {
        self.inner
            .graph
            .atomic_numbers
            .iter()
            .filter(|&&z| z == 17)
            .count()
    }

    /// Counts occurrences of a specific mass number isotope (e.g. 13 for 13C, 2 for 2H/D).
    #[inline]
    pub fn isotope_count(&self, mass_number: u16) -> usize {
        self.inner
            .graph
            .isotopes()
            .map(|isos| isos.iter().filter(|&&m| m == mass_number).count())
            .unwrap_or(0)
    }

    /// Number of 13C carbon atoms in the molecule.
    #[inline]
    pub fn c13_count(&self) -> usize {
        self.isotope_count(13)
    }

    /// Returns true if the molecule has any non-zero isotopic labels.
    #[inline]
    pub fn is_isotopically_labeled(&self) -> bool {
        self.inner
            .graph
            .isotopes()
            .map(|isos| isos.iter().any(|&m| m > 0))
            .unwrap_or(false)
    }

    /// Indices of all heavy (non-hydrogen) atoms in the underlying canonical graph.
    #[inline]
    pub fn heavy_atom_indices(&self) -> &[usize] {
        &self.inner.heavy_atom_indices
    }

    /// Renders this canonical molecule to an SVG string using oxidane's 2D depiction engine.
    #[inline]
    pub fn to_svg(&self) -> String {
        self.inner.graph.to_svg()
    }

    /// Renders this canonical molecule to an SVG string with custom presentation options.
    #[inline]
    pub fn to_svg_with_options(&self, options: &DrawOptions) -> String {
        self.inner.graph.to_svg_with_options(options)
    }

    /// Renders an arbitrary SMILES string to SVG using oxidane.
    ///
    /// # Errors
    /// If the SMILES does not parse or has no atoms.
    pub fn render_smiles_to_svg(
        smiles: &str,
        options: Option<&DrawOptions>,
    ) -> Result<String, SMILESParseError> {
        let fragments = MolecularGraph::from_smiles(smiles)?;
        if fragments.is_empty() {
            return Err(SMILESParseError::NoMolecules);
        }
        let molecule = if fragments.len() == 1 {
            fragments.into_iter().next().unwrap()
        } else {
            MolecularGraph::combine(&fragments.iter().collect::<Vec<_>>())
        };
        if let Some(opts) = options {
            Ok(molecule.to_svg_with_options(opts))
        } else {
            Ok(molecule.to_svg())
        }
    }
}

impl Deref for CanonicalMolecule {
    type Target = MolecularGraph;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.inner.graph
    }
}

impl PartialEq for CanonicalMolecule {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner) || self.inner.smiles == other.inner.smiles
    }
}

impl Eq for CanonicalMolecule {}

impl Hash for CanonicalMolecule {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.inner.smiles_hash.hash(state);
    }
}

impl PartialOrd for CanonicalMolecule {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for CanonicalMolecule {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.inner.smiles.cmp(&other.inner.smiles)
    }
}

impl fmt::Display for CanonicalMolecule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.inner.smiles)
    }
}
