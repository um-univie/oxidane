/*!
# Subgraph Isomorphism for SMARTS Pattern Matching

This module implements SMARTS pattern matching as subgraph monomorphism, with
the search in [`crate::graph_algorithms::monomorphism`]. It handles the special
requirements of SMARTS including:

- Logical atom expressions (AND, OR, NOT)
- Wildcard atoms and bonds
- Aromatic/aliphatic constraints
- Ring membership and size constraints
- Degree, valence, and connectivity constraints
- Recursive SMARTS patterns
- Atom classes and mappings

## Algorithm Overview

1. Precompute the molecule's ring and aromaticity information
2. Define node matching for SMARTS atom expressions
3. Define edge matching for SMARTS bond expressions
4. Search for every injective, edge-preserving mapping of pattern onto molecule
5. Return all valid mappings

## SMARTS-Specific Features

- **Robust ring detection** without SSSR dependency
- **Aromaticity detection** using molecule's aromatize() method
- **Logical expression evaluation** for complex atom/bond constraints
- **Performance optimizations** with IntMap and FxHashSet
*/

use crate::bitset::BitSet;
use crate::graph_algorithms::monomorphism::{Monomorphism, symmetry_breaking_constraints};
use crate::int_map::IntMap;
use crate::io::cxsmarts::{AtomExpression, BondExpression, CxSMARTSPattern, LogicalOperator};
use crate::molecule::bond::BondOrder;
use crate::molecule::bond::BondSet;
use crate::molecule::molecular_graph::MolecularGraph;
use crate::molecule::traits::*;
use rustc_hash::FxHashSet;
use std::collections::{HashMap, HashSet};

/// Represents a mapping state during subgraph isomorphism
#[derive(Debug, Clone)]
pub struct MappingState {
    /// Core mapping: pattern_atom_index -> molecule_atom_index
    pub core_pattern_to_molecule: HashMap<usize, usize>,
    /// Reverse core mapping: molecule_atom_index -> pattern_atom_index
    pub core_molecule_to_pattern: HashMap<usize, usize>,
    /// Terminal set for pattern (atoms connected to core)
    pub terminal_pattern: HashSet<usize>,
    /// Terminal set for molecule (atoms connected to core)
    pub terminal_molecule: HashSet<usize>,
}

impl Default for MappingState {
    fn default() -> Self {
        Self::new()
    }
}

impl MappingState {
    /// Create a new empty mapping state
    pub fn new() -> Self {
        Self {
            core_pattern_to_molecule: HashMap::new(),
            core_molecule_to_pattern: HashMap::new(),
            terminal_pattern: HashSet::new(),
            terminal_molecule: HashSet::new(),
        }
    }

    /// Add a new mapping between pattern and molecule atoms
    pub fn add_mapping(
        &mut self,
        pattern_atom: usize,
        molecule_atom: usize,
        pattern: &CxSMARTSPattern,
        molecule: &MolecularGraph,
    ) {
        self.core_pattern_to_molecule
            .insert(pattern_atom, molecule_atom);
        self.core_molecule_to_pattern
            .insert(molecule_atom, pattern_atom);

        self.update_terminal_sets(pattern_atom, molecule_atom, pattern, molecule);
    }

    /// Remove a mapping (for backtracking)
    pub fn remove_mapping(
        &mut self,
        pattern_atom: usize,
        molecule_atom: usize,
        pattern: &CxSMARTSPattern,
        molecule: &MolecularGraph,
    ) {
        self.core_pattern_to_molecule.remove(&pattern_atom);
        self.core_molecule_to_pattern.remove(&molecule_atom);

        // Recompute terminal sets
        self.recompute_terminal_sets(pattern, molecule);
    }

    /// Update terminal sets when adding a mapping
    fn update_terminal_sets(
        &mut self,
        pattern_atom: usize,
        molecule_atom: usize,
        pattern: &CxSMARTSPattern,
        molecule: &MolecularGraph,
    ) {
        self.terminal_pattern.remove(&pattern_atom);
        self.terminal_molecule.remove(&molecule_atom);

        for &(atom1, atom2, _) in &pattern.bonds {
            let neighbor = if atom1 == pattern_atom {
                Some(atom2)
            } else if atom2 == pattern_atom {
                Some(atom1)
            } else {
                None
            };

            if let Some(neighbor_atom) = neighbor
                && !self.core_pattern_to_molecule.contains_key(&neighbor_atom)
            {
                self.terminal_pattern.insert(neighbor_atom);
            }
        }

        if let Some(bonds) = molecule.atom_bonds().get(molecule_atom) {
            for bond in bonds {
                let neighbor_atom = bond.target();
                if !self.core_molecule_to_pattern.contains_key(&neighbor_atom) {
                    self.terminal_molecule.insert(neighbor_atom);
                }
            }
        }
    }

    /// Recompute terminal sets from scratch
    fn recompute_terminal_sets(&mut self, pattern: &CxSMARTSPattern, molecule: &MolecularGraph) {
        self.terminal_pattern.clear();
        self.terminal_molecule.clear();

        for &pattern_atom in self.core_pattern_to_molecule.keys() {
            for &(atom1, atom2, _) in &pattern.bonds {
                let neighbor = if atom1 == pattern_atom {
                    Some(atom2)
                } else if atom2 == pattern_atom {
                    Some(atom1)
                } else {
                    None
                };

                if let Some(neighbor_atom) = neighbor
                    && !self.core_pattern_to_molecule.contains_key(&neighbor_atom)
                {
                    self.terminal_pattern.insert(neighbor_atom);
                }
            }
        }

        for &molecule_atom in self.core_molecule_to_pattern.keys() {
            if let Some(bonds) = molecule.atom_bonds().get(molecule_atom) {
                for bond in bonds {
                    let neighbor_atom = bond.target();
                    if !self.core_molecule_to_pattern.contains_key(&neighbor_atom) {
                        self.terminal_molecule.insert(neighbor_atom);
                    }
                }
            }
        }
    }

    /// Check if the mapping is complete
    pub fn is_complete(&self, pattern: &CxSMARTSPattern) -> bool {
        self.core_pattern_to_molecule.len() == pattern.atoms.len()
    }
}

/// What a molecule looks like to the matcher: its rings and its aromaticity.
///
/// Neither depends on the pattern, and both are expensive -- the ring analysis
/// enumerates every simple cycle up to `MAX_RING_SIZE`. Matching a molecule
/// against one pattern computes them; matching it against ten patterns used to
/// compute them ten times. Build one of these and hand it to each match
/// instead:
///
/// ```
/// use oxidane::prelude::*;
/// use oxidane::io::MoleculeMatchContext;
///
/// let molecule = MolecularGraph::from_smiles_single("CC(=O)Oc1ccccc1C(=O)O").unwrap();
/// let context = MoleculeMatchContext::new(&molecule);
///
/// for pattern in ["c1ccccc1", "[CX3](=O)[OX2H1]"] {
///     let pattern = parse_cxsmarts(pattern).unwrap();
///     assert!(pattern.matches_with(&molecule, &context));
/// }
/// ```
///
/// It describes one molecule and is only valid while that molecule is
/// unchanged. The ring analysis is computed on the first pattern that asks
/// about rings; most patterns never do.
#[derive(Debug, Clone, PartialEq)]
pub struct MoleculeMatchContext {
    /// Per atom: whether it is aromatic.
    pub(crate) aromatic: Vec<bool>,
    /// How many atoms of each atomic number the molecule has.
    pub(crate) element_counts: Vec<u32>,
    /// How many atoms have each number of bonds.
    degree_counts: Vec<u32>,
    pub(crate) ring_info: std::sync::OnceLock<RingInfo>,
    /// Which atoms lie on a ring, worked out on the first pattern with a
    /// ring.
    cyclic_atoms: std::sync::OnceLock<BitSet>,
    atom_count: usize,
}

impl MoleculeMatchContext {
    pub fn new(molecule: &MolecularGraph) -> Self {
        Self {
            aromatic: aromatic_atoms(molecule),
            element_counts: element_counts(molecule.atomic_numbers()),
            degree_counts: degree_counts(molecule),
            ring_info: std::sync::OnceLock::new(),
            cyclic_atoms: std::sync::OnceLock::new(),
            atom_count: molecule.number_of_atoms(),
        }
    }

    /// Which atoms of `molecule`, which this context must describe, lie on a
    /// ring.
    fn cyclic_atoms(&self, molecule: &MolecularGraph) -> &BitSet {
        self.cyclic_atoms
            .get_or_init(|| match self.ring_info.get() {
                Some(rings) => rings.cyclic_atoms.clone(),
                None => molecule.cyclic_atoms(),
            })
    }

    /// The ring analysis of `molecule`, which this context must describe.
    pub(crate) fn ring_info(&self, molecule: &MolecularGraph) -> &RingInfo {
        self.ring_info.get_or_init(|| compute_ring_info(molecule))
    }

    /// The context of [`MolecularGraph::combine`] of the molecules these
    /// contexts describe, in the same order, without analysing it again.
    ///
    /// A ring never leaves its connected component, and an atom is aromatic
    /// exactly when one of its bonds is, so each molecule's analysis holds in
    /// the combined graph with its atoms renumbered. Matching a reaction
    /// against pairs of molecules this way analyses each molecule once
    /// rather than once per pair -- see
    /// [`ReactionSmarts::apply_to_with`](crate::molecule::reaction::ReactionSmarts::apply_to_with).
    /// Ring analyses are carried over when every context has one; otherwise
    /// the combined context computes its own when a pattern first asks.
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::io::MoleculeMatchContext;
    ///
    /// let phenol = MolecularGraph::from_smiles_single("Oc1ccccc1").unwrap();
    /// let ethanol = MolecularGraph::from_smiles_single("CCO").unwrap();
    /// let combined = MoleculeMatchContext::combine(&[
    ///     &MoleculeMatchContext::new(&ethanol),
    ///     &MoleculeMatchContext::new(&phenol),
    /// ]);
    /// let both = MolecularGraph::combine(&[&ethanol, &phenol]);
    /// assert_eq!(combined, MoleculeMatchContext::new(&both));
    /// ```
    pub fn combine(contexts: &[&MoleculeMatchContext]) -> Self {
        let aromatic = contexts
            .iter()
            .flat_map(|c| c.aromatic.iter().copied())
            .collect();
        let mut element_counts: Vec<u32> = Vec::new();
        for context in contexts {
            if element_counts.len() < context.element_counts.len() {
                element_counts.resize(context.element_counts.len(), 0);
            }
            for (total, &count) in element_counts.iter_mut().zip(&context.element_counts) {
                *total += count;
            }
        }
        let mut degree_counts: Vec<u32> = Vec::new();
        for context in contexts {
            if degree_counts.len() < context.degree_counts.len() {
                degree_counts.resize(context.degree_counts.len(), 0);
            }
            for (total, &count) in degree_counts.iter_mut().zip(&context.degree_counts) {
                *total += count;
            }
        }
        let atom_count = contexts.iter().map(|c| c.atom_count).sum();
        let ring_info = std::sync::OnceLock::new();
        if contexts.iter().all(|c| c.ring_info.get().is_some()) {
            let mut combined = RingInfo {
                atom_ring_count: IntMap::default(),
                atom_smallest_ring: IntMap::default(),
                atom_ring_sizes: IntMap::default(),
                cyclic_bonds: BondSet::new(),
                cyclic_atoms: BitSet::new(),
            };
            let mut offset = 0;
            for context in contexts {
                let rings = context.ring_info.get().expect("checked above");
                let shift = |&(a, b): &(usize, usize)| (a + offset, b + offset);
                combined.atom_ring_count.extend(
                    rings
                        .atom_ring_count
                        .iter()
                        .map(|(&atom, &n)| (atom + offset, n)),
                );
                combined.atom_smallest_ring.extend(
                    rings
                        .atom_smallest_ring
                        .iter()
                        .map(|(&atom, &n)| (atom + offset, n)),
                );
                combined.atom_ring_sizes.extend(
                    rings
                        .atom_ring_sizes
                        .iter()
                        .map(|(&atom, sizes)| (atom + offset, sizes.clone())),
                );
                combined
                    .cyclic_bonds
                    .extend(rings.cyclic_bonds.iter().map(shift));
                combined
                    .cyclic_atoms
                    .extend(rings.cyclic_atoms.iter().map(|atom| atom + offset));
                offset += context.atom_count;
            }
            let _ = ring_info.set(combined);
        }
        Self {
            aromatic,
            element_counts,
            degree_counts,
            ring_info,
            cyclic_atoms: std::sync::OnceLock::new(),
            atom_count,
        }
    }
}

/// Cached ring information for efficient R/r property evaluation
#[derive(Debug, Clone, PartialEq)]
pub struct RingInfo {
    /// Number of simple rings (up to MAX_RING_SIZE) each atom belongs to
    pub atom_ring_count: IntMap<usize, usize>,
    /// Smallest ring size for each atom
    pub atom_smallest_ring: IntMap<usize, usize>,
    /// All ring sizes for each atom
    pub atom_ring_sizes: IntMap<usize, FxHashSet<usize>>,
    /// Bonds that are part of a ring, stored as ordered (min, max) atom pairs
    pub cyclic_bonds: BondSet,
    /// Atoms that lie on a ring. Exact for any ring size, unlike
    /// [`RingInfo::atom_ring_count`], which is derived from enumerating simple
    /// cycles and so stops at `MAX_RING_SIZE`.
    pub cyclic_atoms: BitSet,
}

/// Cached aromaticity information
#[derive(Debug, Clone, PartialEq)]
pub struct AromaticityInfo {
    /// Whether each atom is aromatic
    pub is_aromatic: IntMap<usize, bool>,
    /// Whether each bond is aromatic
    pub aromatic_bonds: BondSet,
}

/// What the matcher needs to know about a molecule before it looks at a
/// pattern: which bonds and atoms are in rings, and which are aromatic.
///
/// These were associated functions of a second, unreachable matcher that has
/// been removed. Keeping two matchers in one file, each with its own copy of
/// the atom and bond evaluators, is how a stale reading of SMARTS `h` survived
/// in the copy nothing called.
/// Compute ring information for the molecule by enumerating simple cycles.
///
/// All simple cycles of size up to `MAX_RING_SIZE` are enumerated within the
/// cyclic subgraph reported by `find_cyclic_bonds_and_atoms()`. This is not
/// SSSR: an atom's ring count is the number of small simple cycles through
/// it, which agrees with SSSR membership for common fused and isolated ring
/// systems (benzene R1, naphthalene bridgeheads R2, ...) but can overcount
/// in densely bridged cages.
fn compute_ring_info(molecule: &MolecularGraph) -> RingInfo {
    let (cyclic_atoms, cyclic_bonds) = molecule.find_cyclic_bonds_and_atoms();

    let mut atom_ring_count = IntMap::default();
    let mut atom_smallest_ring = IntMap::default();
    let mut atom_ring_sizes = IntMap::default();

    for atom_index in 0..molecule.number_of_atoms() {
        atom_ring_count.insert(atom_index, 0);
        atom_smallest_ring.insert(atom_index, 0);
        atom_ring_sizes.insert(atom_index, FxHashSet::default());
    }

    // The smallest ring through each bond, which is the symmetrized ring
    // set every toolkit's `r` and `R` primitives are written against.
    //
    // This used to enumerate every simple cycle of up to eight atoms and
    // reduce them. Eight atoms: so `[C;r9]` matched nothing, ever, and
    // neither did anything else asking about a larger ring -- including the
    // whole of RDKit's macrocycle torsion rule set, whose patterns all
    // carry `r{9-}`. A thirteen-membered ring reported its atoms as being
    // in a ring, with no ring size attached to say which. The
    // smallest-ring-per-bond search has no size limit and is polynomial,
    // where enumerating simple cycles is why there was a limit at all.
    let rings = crate::molecule::topology::smallest_rings(molecule);

    for ring in &rings {
        let size = ring.len();
        for &atom in ring {
            *atom_ring_count.entry(atom).or_insert(0) += 1;
            atom_ring_sizes.entry(atom).or_default().insert(size);
            let smallest = atom_smallest_ring.entry(atom).or_insert(0);
            if *smallest == 0 || size < *smallest {
                *smallest = size;
            }
        }
    }

    RingInfo {
        atom_ring_count,
        atom_smallest_ring,
        atom_ring_sizes,
        cyclic_bonds,
        cyclic_atoms,
    }
}

/// Compute aromaticity information for the molecule using the robust aromatize() method
///
/// This implementation creates a temporary copy of the molecule and runs the full
/// aromatization algorithm on it, then extracts the aromatic information. This approach:
/// 1. Uses the robust aromatize() method which handles all complex aromaticity logic
/// 2. Avoids manual aromaticity detection and potential edge cases
/// 3. Provides reliable results that match the molecule's expected aromaticity
///
/// This is the most reliable approach as it uses the same logic that would be
/// used when the molecule is processed normally.
/// What an atom's labels say, with `None` where the query leaves it open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AtomLabel {
    pub(crate) element: Option<u8>,
    pub(crate) aromatic: Option<bool>,
}

impl AtomLabel {
    pub(crate) const OPEN: AtomLabel = AtomLabel {
        element: None,
        aromatic: None,
    };

    /// Both constraints hold at once.
    fn and(self, other: AtomLabel) -> AtomLabel {
        AtomLabel {
            element: self.element.or(other.element),
            aromatic: self.aromatic.or(other.aromatic),
        }
    }

    /// One of the two holds: only what they share is implied.
    fn or(self, other: AtomLabel) -> AtomLabel {
        AtomLabel {
            element: self.element.filter(|_| self.element == other.element),
            aromatic: self.aromatic.filter(|_| self.aromatic == other.aromatic),
        }
    }
}

/// What the search checks of a pattern atom before evaluating its
/// expression: the elements and aromaticity it allows, and whether those two
/// are the whole expression, so that passing them is matching it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AtomTest {
    /// Bit `z` is set when the atom may have atomic number `z`.
    elements: u128,
    aromatic: Option<bool>,
    exact: bool,
}

impl AtomTest {
    const OPEN: AtomTest = AtomTest {
        elements: u128::MAX,
        aromatic: None,
        exact: false,
    };

    fn passes(&self, atomic_number: u8, aromatic: bool) -> bool {
        (atomic_number < 128 && self.elements >> atomic_number & 1 == 1)
            && self.aromatic.is_none_or(|a| a == aromatic)
    }
}

/// The atomic number an element symbol names, either case: `c` is carbon.
fn symbol_atomic_number(symbol: &str) -> Option<u8> {
    let bytes = symbol.as_bytes();
    if bytes.is_empty() || bytes.len() > 3 {
        return None;
    }
    let mut normalized = [0u8; 3];
    normalized[0] = bytes[0].to_ascii_uppercase();
    for (out, &byte) in normalized[1..].iter_mut().zip(&bytes[1..]) {
        *out = byte.to_ascii_lowercase();
    }
    let normalized = std::str::from_utf8(&normalized[..bytes.len()]).ok()?;
    chemistry_consts::ElementProperties::atomic_number(&normalized)
}

/// The [`AtomTest`] of `expr`. Its elements and aromaticity are a necessary
/// condition for any atom that matches `expr`, and a sufficient one when it
/// is `exact`.
fn atom_test(expr: &AtomExpression) -> AtomTest {
    let element = |z: u8| if z < 128 { 1u128 << z } else { 0 };
    match expr {
        AtomExpression::Element(symbol) => match symbol_atomic_number(symbol) {
            Some(z) => AtomTest {
                elements: element(z),
                aromatic: Some(symbol.as_bytes()[0].is_ascii_lowercase()),
                exact: true,
            },
            None => AtomTest::OPEN,
        },
        AtomExpression::AtomicNumber(z) => AtomTest {
            elements: element(*z),
            aromatic: None,
            exact: true,
        },
        AtomExpression::Aromatic | AtomExpression::Aliphatic => AtomTest {
            elements: u128::MAX,
            aromatic: Some(matches!(expr, AtomExpression::Aromatic)),
            exact: true,
        },
        // A map number constrains nothing; see `evaluate_atom_expression`.
        AtomExpression::Wildcard | AtomExpression::AtomClass(_) => AtomTest {
            exact: true,
            ..AtomTest::OPEN
        },
        AtomExpression::Logical { operator, operands } => match operator {
            LogicalOperator::HighAnd | LogicalOperator::LowAnd => {
                let mut test = AtomTest {
                    exact: true,
                    ..AtomTest::OPEN
                };
                for operand in operands.iter().map(atom_test) {
                    test.elements &= operand.elements;
                    test.exact &= operand.exact;
                    match (test.aromatic, operand.aromatic) {
                        // Aromatic and aliphatic at once: nothing matches.
                        (Some(a), Some(b)) if a != b => test.elements = 0,
                        (None, b) => test.aromatic = b,
                        _ => {}
                    }
                }
                test
            }
            LogicalOperator::Or => {
                let mut tests = operands.iter().map(atom_test);
                let Some(first) = tests.next() else {
                    return AtomTest::OPEN;
                };
                tests.fold(first, |test, operand| AtomTest {
                    elements: test.elements | operand.elements,
                    // `[C,n]` allows aromatic and aliphatic atoms, but not an
                    // aromatic carbon: only agreeing operands stay exact.
                    aromatic: test.aromatic.filter(|_| test.aromatic == operand.aromatic),
                    exact: test.exact && operand.exact && test.aromatic == operand.aromatic,
                })
            }
            LogicalOperator::Not => match operands.as_slice() {
                [operand] => {
                    let inner = atom_test(operand);
                    match inner {
                        // `[!#1]`: every element but the ones named.
                        AtomTest {
                            aromatic: None,
                            exact: true,
                            ..
                        } => AtomTest {
                            elements: !inner.elements,
                            aromatic: None,
                            exact: true,
                        },
                        // `[!a]`: aliphatic, of any element.
                        AtomTest {
                            elements: u128::MAX,
                            aromatic: Some(aromatic),
                            exact: true,
                        } => AtomTest {
                            elements: u128::MAX,
                            aromatic: Some(!aromatic),
                            exact: true,
                        },
                        _ => AtomTest::OPEN,
                    }
                }
                // What `evaluate_logical_expression` makes of it: nothing.
                _ => AtomTest {
                    elements: 0,
                    aromatic: None,
                    exact: true,
                },
            },
        },
        _ => AtomTest::OPEN,
    }
}

/// Every bond order, one bit per [`BondOrder`].
const ALL_BOND_ORDERS: u16 = (1 << (BondOrder::Down as u16 + 1)) - 1;

/// The bond orders a bond between two candidate atoms may have for `expr` to
/// hold, bit `order as u16` per order, or `None` when that depends on more
/// than the order: ring membership, or bond directions under a logical
/// operator, which the stereo check pairs up.
fn bond_orders(expr: &BondExpression) -> Option<u16> {
    let bit = |order: BondOrder| 1u16 << order as u16;
    Some(match expr {
        BondExpression::Any => ALL_BOND_ORDERS,
        BondExpression::Single => bit(BondOrder::Single),
        BondExpression::Double => bit(BondOrder::Double),
        BondExpression::Triple => bit(BondOrder::Triple),
        BondExpression::Quadruple => bit(BondOrder::Quadruple),
        BondExpression::Aromatic => bit(BondOrder::Aromatic),
        BondExpression::Coordinate => bit(BondOrder::Coordinate),
        BondExpression::CoordinateIn => bit(BondOrder::CoordinateIn),
        BondExpression::SingleOrAromatic => bit(BondOrder::Single) | bit(BondOrder::Aromatic),
        BondExpression::Ring
        | BondExpression::DirectionalUp
        | BondExpression::DirectionalDown
        | BondExpression::DirectionalUpOrUnspec
        | BondExpression::DirectionalDownOrUnspec => return None,
        BondExpression::Not(inner) => ALL_BOND_ORDERS & !bond_orders(inner)?,
        BondExpression::Logical { operator, operands } => match operator {
            LogicalOperator::HighAnd | LogicalOperator::LowAnd => operands
                .iter()
                .try_fold(ALL_BOND_ORDERS, |orders, operand| {
                    Some(orders & bond_orders(operand)?)
                })?,
            LogicalOperator::Or => operands
                .iter()
                .try_fold(0, |orders, operand| Some(orders | bond_orders(operand)?))?,
            LogicalOperator::Not => match operands.as_slice() {
                [operand] => ALL_BOND_ORDERS & !bond_orders(operand)?,
                // What `evaluate_bond_expression` makes of it.
                _ => 0,
            },
        },
    })
}

/// [`bond_orders`] for a bond of a pattern, as the search asks it: whether
/// the bond can stand for a molecule bond in some direction. A bare
/// direction, `/` or `\`, allows a single or aromatic bond, and the stereo
/// check reads the direction once the mapping is complete.
fn pattern_bond_orders(expr: &BondExpression) -> Option<u16> {
    match expr {
        BondExpression::DirectionalUp
        | BondExpression::DirectionalDown
        | BondExpression::DirectionalUpOrUnspec
        | BondExpression::DirectionalDownOrUnspec => bond_orders(&BondExpression::SingleOrAromatic),
        _ => bond_orders(expr),
    }
}

/// The labels every atom matching `expr` must carry: a necessary condition
/// for [`SMARTSMatcher`] to accept an atom, used to reject candidates before
/// evaluating the expression and by the substructure screen.
pub(crate) fn implied(expr: &AtomExpression) -> AtomLabel {
    match expr {
        AtomExpression::Element(symbol) => {
            let mut chars = symbol.chars();
            let Some(first) = chars.next() else {
                return AtomLabel::OPEN;
            };
            let normalized: String =
                first.to_ascii_uppercase().to_string() + &chars.as_str().to_ascii_lowercase();
            AtomLabel {
                element: chemistry_consts::ElementProperties::atomic_number(&normalized.as_str()),
                aromatic: Some(first.is_ascii_lowercase()),
            }
        }
        AtomExpression::AtomicNumber(z) => AtomLabel {
            element: Some(*z),
            aromatic: None,
        },
        AtomExpression::Aromatic => AtomLabel {
            element: None,
            aromatic: Some(true),
        },
        AtomExpression::Aliphatic => AtomLabel {
            element: None,
            aromatic: Some(false),
        },
        AtomExpression::Logical { operator, operands } => match operator {
            LogicalOperator::HighAnd | LogicalOperator::LowAnd => operands
                .iter()
                .map(implied)
                .fold(AtomLabel::OPEN, AtomLabel::and),
            LogicalOperator::Or => operands
                .iter()
                .map(implied)
                .reduce(AtomLabel::or)
                .unwrap_or(AtomLabel::OPEN),
            LogicalOperator::Not => AtomLabel::OPEN,
        },
        _ => AtomLabel::OPEN,
    }
}

/// How many atoms of each atomic number there are, indexed by atomic number
/// and only as long as the heaviest element needs.
fn element_counts(atomic_numbers: &[u8]) -> Vec<u32> {
    let mut counts = vec![0u32; atomic_numbers.iter().max().map_or(0, |&z| z as usize + 1)];
    for &z in atomic_numbers {
        counts[z as usize] += 1;
    }
    counts
}

fn degree_counts(molecule: &MolecularGraph) -> Vec<u32> {
    let mut counts = Vec::new();
    for bonds in molecule.atom_bonds() {
        if counts.len() <= bonds.len() {
            counts.resize(bonds.len() + 1, 0);
        }
        counts[bonds.len()] += 1;
    }
    counts
}

/// Per atom, whether it is aromatic, read as [`compute_aromaticity_info`]
/// reads it: from the aromatic bonds the molecule has, or from perception when
/// it has none.
fn aromatic_atoms(molecule: &MolecularGraph) -> Vec<bool> {
    let bonds = molecule.atom_bonds();
    let mut aromatic: Vec<bool> = bonds
        .iter()
        .map(|bonds| {
            bonds
                .iter()
                .any(|bond| bond.bond_order() == crate::molecule::bond::BondOrder::Aromatic)
        })
        .collect();
    if !aromatic.iter().any(|&a| a) {
        for atom in molecule.get_aromatic_atoms() {
            aromatic[atom] = true;
        }
    }
    aromatic
}

pub(crate) fn compute_aromaticity_info(molecule: &MolecularGraph) -> AromaticityInfo {
    let mut is_aromatic = IntMap::default();
    let mut aromatic_bonds = BondSet::new();

    // Read the molecule as it stands rather than perceiving again.
    //
    // Aromaticity perception belongs to parsing (see
    // `crate::io::SmilesParseOptions`, on by default), and re-running it
    // here made the two halves of a SMARTS test disagree: atom
    // aromaticity came from the fresh perception while bond aromaticity
    // came from the molecule's actual bond orders, so a Kekulé ring had
    // aromatic *atoms* joined by non-aromatic *bonds* and matched neither
    // `c1ccccc1` nor `C=C`. It also cloned and re-perceived the whole
    // molecule on every match call.
    let has_existing_aromatic_bonds = molecule.atom_bonds().iter().any(|bonds| {
        bonds
            .iter()
            .any(|bond| bond.bond_order() == crate::molecule::bond::BondOrder::Aromatic)
    });
    let temp_molecule = molecule.clone();

    for atom_index in 0..molecule.number_of_atoms() {
        is_aromatic.insert(atom_index, false);
    }

    // For molecules with existing aromatic bonds, mark atoms as aromatic based on their bonds
    if has_existing_aromatic_bonds {
        for (atom_index, bonds) in temp_molecule.atom_bonds().iter().enumerate() {
            let has_aromatic_bond = bonds
                .iter()
                .any(|bond| bond.bond_order() == crate::molecule::bond::BondOrder::Aromatic);
            if has_aromatic_bond {
                is_aromatic.insert(atom_index, true);
            }
        }
    } else {
        let aromatic_atom_indices = temp_molecule.get_aromatic_atoms();

        for atom_index in aromatic_atom_indices {
            is_aromatic.insert(atom_index, true);
        }
    }

    for (atom_index, bonds) in temp_molecule.atom_bonds().iter().enumerate() {
        // Only process if this atom is aromatic
        if !is_aromatic.get(&atom_index).copied().unwrap_or(false) {
            continue;
        }

        for bond in bonds {
            let target_index = bond.target();

            if bond.bond_order() == crate::molecule::bond::BondOrder::Aromatic
                && is_aromatic.get(&target_index).copied().unwrap_or(false)
            {
                // Add aromatic bond (ensure consistent ordering to avoid duplicates)
                let bond_tuple = if atom_index < target_index {
                    (atom_index, target_index)
                } else {
                    (target_index, atom_index)
                };
                aromatic_bonds.insert(bond_tuple);
            }
        }
    }

    AromaticityInfo {
        is_aromatic,
        aromatic_bonds,
    }
}

/// How many hydrogens an atom has.
///
/// Hydrogens are atoms in this crate and the parser makes every one of them
/// explicit, so SMARTS `H` -- total hydrogens, implicit and explicit together
/// -- is a neighbour count. Inferring extra ones from a valence shortfall would
/// be wrong here: `[Si]1C=CN=[Si]1` says its silicons carry no hydrogen,
/// whatever their valence leaves over.
fn total_hydrogens(molecule: &MolecularGraph, atom: usize) -> usize {
    molecule.number_of_bonded_element(atom, 1)
}

/// What the search needs to know about a pattern, independent of the
/// molecule: worked out once by [`CompiledSmarts`], or for each
/// [`SMARTSMatcher`] made from a bare pattern.
#[derive(Debug, Clone, Default)]
struct PatternTables {
    /// Per pattern atom, whether its expression asks about chirality, which
    /// the search then leaves to [`SMARTSMatcher::stereo_matches`].
    /// Worked out once here rather than for every candidate atom, where
    /// walking the expression tree was a sixth of a MACCS fingerprint.
    atom_stereo: Vec<bool>,
    /// Whether anything in the pattern asks about stereochemistry at all.
    stereo: bool,
    /// Per pattern atom, the elements and aromaticity its expression allows
    /// ([`atom_test`]), checked before the expression and in place of it
    /// when they are the whole expression.
    tests: Vec<AtomTest>,
    /// The pattern's bonds as atom pairs, in the pattern's order.
    edges: Vec<(usize, usize)>,
    /// Per pattern atom, how many distinct pattern atoms it is bonded to: an
    /// atom standing for it needs at least that many bonds, since distinct
    /// pattern atoms stand for distinct molecule atoms.
    degrees: Vec<usize>,
    /// Per pattern bond, the bond orders it allows ([`pattern_bond_orders`]),
    /// or `None` to evaluate its expression.
    bond_orders: Vec<Option<u16>>,
    /// Per pattern atom, whether it lies on a cycle of the pattern. A cycle
    /// laid over a molecule injectively is a cycle of the molecule, so only a
    /// ring atom can stand for such an atom. Empty when the pattern has no
    /// cycle.
    cyclic: Vec<bool>,
    /// Order constraints from the pattern's automorphisms
    /// ([`pattern_symmetry`]), for searches that need one mapping per set of
    /// symmetric ones; empty when not worked out.
    symmetry: Vec<(usize, usize)>,
    /// The same for the automorphisms that fix atom 0, for rooted searches.
    rooted_symmetry: Vec<(usize, usize)>,
    /// How many automorphisms `symmetry` was derived from: the number of
    /// mappings each mapping that satisfies it stands for. 1 when `symmetry`
    /// is empty.
    automorphism_count: usize,
}

impl PatternTables {
    /// Fills the tables for `pattern`. The pattern's cycles and symmetry are
    /// worked out only when asked for, for a pattern compiled to be matched
    /// many times: a one-off match would spend longer on them than they save.
    fn fill(&mut self, pattern: &CxSMARTSPattern, thorough: bool) {
        let atom_count = pattern.atoms.len();
        self.atom_stereo.clear();
        self.atom_stereo.extend(
            pattern
                .atoms
                .iter()
                .map(super::smarts_stereo::has_atom_stereo),
        );
        self.stereo = super::smarts_stereo::has_stereo(pattern);
        self.edges.clear();
        self.edges
            .extend(pattern.bonds.iter().map(|&(a, b, _)| (a, b)));
        self.degrees.clear();
        self.degrees.resize(atom_count, 0);
        for (index, &(a, b)) in self.edges.iter().enumerate() {
            let repeated = self.edges[..index]
                .iter()
                .any(|&(c, d)| (c, d) == (a, b) || (c, d) == (b, a));
            if a != b && !repeated && a < atom_count && b < atom_count {
                self.degrees[a] += 1;
                self.degrees[b] += 1;
            }
        }
        self.bond_orders.clear();
        self.bond_orders.extend(
            pattern
                .bonds
                .iter()
                .map(|(_, _, expr)| pattern_bond_orders(expr)),
        );
        self.cyclic.clear();
        if thorough {
            self.fill_cyclic(atom_count);
        }
        self.fill_tests(pattern);
        self.symmetry.clear();
        self.rooted_symmetry.clear();
        self.automorphism_count = 1;
        if thorough {
            (self.symmetry, self.rooted_symmetry, self.automorphism_count) =
                pattern_symmetry(pattern, &self.degrees);
        }
    }

    /// Marks the atoms on a cycle of the pattern: an atom of a bond whose
    /// ends stay connected without it.
    fn fill_cyclic(&mut self, atom_count: usize) {
        self.cyclic.clear();
        // A forest has fewer bonds than atoms by its number of trees, and a
        // pattern without ring closures is one.
        let mut parent: Vec<usize> = (0..atom_count).collect();
        fn root(parent: &mut [usize], mut node: usize) -> usize {
            while parent[node] != node {
                parent[node] = parent[parent[node]];
                node = parent[node];
            }
            node
        }
        let mut has_cycle = false;
        for &(a, b) in &self.edges {
            if a >= atom_count || b >= atom_count || a == b {
                continue;
            }
            let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
            if ra == rb {
                has_cycle = true;
            } else {
                parent[ra] = rb;
            }
        }
        if !has_cycle {
            return;
        }
        self.cyclic.resize(atom_count, false);
        for (skip, &(a, b)) in self.edges.iter().enumerate() {
            if a >= atom_count || b >= atom_count || a == b {
                continue;
            }
            // Whether `b` is reachable from `a` without bond `skip`.
            let mut parent: Vec<usize> = (0..atom_count).collect();
            for (index, &(c, d)) in self.edges.iter().enumerate() {
                if index != skip && c < atom_count && d < atom_count {
                    let (rc, rd) = (root(&mut parent, c), root(&mut parent, d));
                    parent[rc] = rd;
                }
            }
            if root(&mut parent, a) == root(&mut parent, b) {
                self.cyclic[a] = true;
                self.cyclic[b] = true;
            }
        }
    }

    fn fill_tests(&mut self, pattern: &CxSMARTSPattern) {
        self.tests.clear();
        self.tests.extend(
            pattern
                .atoms
                .iter()
                .zip(&self.atom_stereo)
                .map(|(expr, &stereo)| {
                    if stereo {
                        // Accepted here and checked once the mapping is
                        // complete.
                        AtomTest {
                            exact: true,
                            ..AtomTest::OPEN
                        }
                    } else {
                        atom_test(expr)
                    }
                }),
        );
    }
}

/// Pairs of pattern atoms whose molecule atoms must come in order; see
/// [`Monomorphism::order_constraints`].
type OrderConstraints = Vec<(usize, usize)>;

/// Order constraints breaking a pattern's symmetry, for every mapping and for
/// mappings with atom 0 held fixed, and the number of automorphisms; see
/// [`symmetry_breaking_constraints`](crate::graph_algorithms::monomorphism::symmetry_breaking_constraints).
///
/// An automorphism here maps every atom to one with an equal expression and
/// every bond to one with an equal expression, so a mapping and its composite
/// with the automorphism match the same molecules. Patterns with dative or
/// directional bonds, whose expressions read the bond's direction, or with
/// repeated bonds get none, and so does a pattern with more than
/// `MAX_AUTOMORPHISMS` automorphisms.
fn pattern_symmetry(
    pattern: &CxSMARTSPattern,
    degrees: &[usize],
) -> (OrderConstraints, OrderConstraints, usize) {
    const MAX_AUTOMORPHISMS: usize = 5040;
    fn oriented(expr: &BondExpression) -> bool {
        match expr {
            BondExpression::Coordinate
            | BondExpression::CoordinateIn
            | BondExpression::DirectionalUp
            | BondExpression::DirectionalDown
            | BondExpression::DirectionalUpOrUnspec
            | BondExpression::DirectionalDownOrUnspec => true,
            BondExpression::Not(inner) => oriented(inner),
            BondExpression::Logical { operands, .. } => operands.iter().any(oriented),
            _ => false,
        }
    }
    let n = pattern.atoms.len();
    let none = (Vec::new(), Vec::new(), 1);
    if n < 2 || pattern.is_reaction || pattern.bonds.iter().any(|(_, _, expr)| oriented(expr)) {
        return none;
    }
    let mut bond_between: HashMap<(usize, usize), usize> = HashMap::new();
    let mut adjacency = vec![Vec::new(); n];
    for (index, &(a, b, _)) in pattern.bonds.iter().enumerate() {
        if a == b || a >= n || b >= n || bond_between.insert((a.min(b), a.max(b)), index).is_some()
        {
            return none;
        }
        adjacency[a].push(b);
        adjacency[b].push(a);
    }
    let edges: Vec<(usize, usize)> = pattern.bonds.iter().map(|&(a, b, _)| (a, b)).collect();
    let search = Monomorphism {
        pattern_node_count: n,
        pattern_edges: &edges,
        target_node_count: n,
        neighbours: |node: usize, out: &mut Vec<usize>| out.extend(&adjacency[node]),
        node_match: |a: usize, b: usize| {
            degrees[a] == degrees[b] && pattern.atoms[a] == pattern.atoms[b]
        },
        edge_match: |edge: usize, a: usize, b: usize| {
            bond_between
                .get(&(a.min(b), a.max(b)))
                .is_some_and(|&other| pattern.bonds[other].2 == pattern.bonds[edge].2)
        },
        node_cost: &[],
        order_constraints: &[],
    };
    // A bijection that keeps every bond, onto a pattern with as many bonds,
    // is an automorphism.
    let mut automorphisms = Vec::new();
    search.run(&mut |assignment| {
        automorphisms.push(assignment.to_vec());
        automorphisms.len() <= MAX_AUTOMORPHISMS
    });
    if automorphisms.len() > MAX_AUTOMORPHISMS {
        return none;
    }
    let rooted: Vec<Vec<usize>> = automorphisms
        .iter()
        .filter(|g| g[0] == 0)
        .cloned()
        .collect();
    (
        symmetry_breaking_constraints(&automorphisms),
        symmetry_breaking_constraints(&rooted),
        automorphisms.len(),
    )
}

/// A SMARTS pattern prepared for matching many molecules.
///
/// Everything the search works out about the pattern alone -- what each atom
/// and bond allows, and the order constraints that keep one mapping out of
/// each set the pattern's symmetry turns into each other -- is worked out once
/// here rather than once per molecule. A six-membered ring lays over a benzene
/// twelve ways; asking whether a molecule has one, or how many different
/// rings it has, then looks at one of the twelve.
///
/// ```
/// use oxidane::prelude::*;
/// use oxidane::io::{CompiledSmarts, MoleculeMatchContext, parse_cxsmarts};
///
/// let ring = CompiledSmarts::new(parse_cxsmarts("*1~*~*~*~*~*~1").unwrap());
/// let naphthalene = MolecularGraph::from_smiles_single("c1ccc2ccccc2c1").unwrap();
/// let context = MoleculeMatchContext::new(&naphthalene);
/// let matcher = ring.matcher(&naphthalene, &context);
/// assert!(matcher.has_match());
/// assert_eq!(matcher.find_mappings(true, usize::MAX).len(), 2);
/// assert_eq!(matcher.find_mappings(false, usize::MAX).len(), 24);
/// ```
#[derive(Debug, Clone)]
pub struct CompiledSmarts {
    pattern: CxSMARTSPattern,
    tables: PatternTables,
}

impl CompiledSmarts {
    /// Prepares `pattern`.
    pub fn new(pattern: CxSMARTSPattern) -> Self {
        let mut tables = PatternTables::default();
        tables.fill(&pattern, true);
        Self { pattern, tables }
    }

    /// The pattern this was prepared from.
    pub fn pattern(&self) -> &CxSMARTSPattern {
        &self.pattern
    }

    /// Binds the pattern to `molecule`, described by `context`.
    pub fn matcher<'a>(
        &'a self,
        molecule: &'a MolecularGraph,
        context: &'a MoleculeMatchContext,
    ) -> SMARTSMatcher<'a> {
        SMARTSMatcher::from_tables(
            &self.pattern,
            Some(&self.tables),
            molecule,
            std::borrow::Cow::Borrowed(context),
        )
    }

    /// Whether the pattern matches `molecule` anywhere:
    /// [`SMARTSMatcher::has_match`].
    pub fn matches(&self, molecule: &MolecularGraph, context: &MoleculeMatchContext) -> bool {
        self.matcher(molecule, context).has_match()
    }
}

impl From<CxSMARTSPattern> for CompiledSmarts {
    fn from(pattern: CxSMARTSPattern) -> Self {
        Self::new(pattern)
    }
}

/// A SMARTS pattern bound to one molecule, ready to search.
pub struct SMARTSMatcher<'a> {
    pattern: &'a CxSMARTSPattern,
    molecule: &'a MolecularGraph,
    context: std::borrow::Cow<'a, MoleculeMatchContext>,
    /// Which atoms each recursive sub-pattern can be rooted at, worked out the
    /// first time that sub-pattern is asked about.
    ///
    /// A recursive pattern is a question about one atom -- "is this atom the
    /// first atom of something that looks like *this*" -- but answering it
    /// means searching the whole molecule. Asking it afresh for every candidate
    /// atom, inside a search that is itself exponential, is what makes
    /// recursive SMARTS notoriously slow elsewhere. One search per sub-pattern
    /// per molecule answers it for every atom at once.
    ///
    /// Keyed by where the sub-pattern's source lives, which is unique within
    /// the pattern and needs no hashing of the text on every candidate atom.
    recursive_roots: std::cell::RefCell<Vec<(usize, Vec<bool>)>>,
    /// The tables of a [`CompiledSmarts`]; `None` to use `buffers.tables`.
    compiled: Option<&'a PatternTables>,
    /// Tables and costs, reused from one matcher to the next.
    buffers: MatcherBuffers,
    /// False when the molecule has fewer atoms of some element than the
    /// pattern requires, so no mapping exists.
    possible: bool,
}

/// What a [`SMARTSMatcher`] keeps that is worth reusing.
#[derive(Default)]
struct MatcherBuffers {
    /// The pattern's tables, when it was not compiled.
    tables: PatternTables,
    /// Per pattern atom, how many molecule atoms could stand for it: the
    /// search starts at the rarest.
    costs: Vec<usize>,
}

thread_local! {
    /// Buffers of matchers that have been dropped. Matching a molecule
    /// against a dozen patterns would otherwise allocate these tables a dozen
    /// times; matchers alive at once, such as a recursive pattern's inside its
    /// parent's, each take their own.
    static MATCHER_BUFFERS: std::cell::RefCell<Vec<MatcherBuffers>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl Drop for SMARTSMatcher<'_> {
    fn drop(&mut self) {
        let buffers = std::mem::take(&mut self.buffers);
        // Ignored during thread teardown, when the pool is already gone.
        let _ = MATCHER_BUFFERS.try_with(|pool| pool.borrow_mut().push(buffers));
    }
}

thread_local! {
    /// Every recursive sub-pattern this thread has met, compiled. The source
    /// of a `[$(...)]` is all the pattern keeps, and parsing it again for
    /// every molecule it was asked of cost more than matching it.
    static RECURSIVE_PATTERNS: std::cell::RefCell<HashMap<String, Option<std::rc::Rc<CompiledSmarts>>>> =
        std::cell::RefCell::new(HashMap::new());
}

/// The inside of a `[$(...)]`, compiled once per thread; `None` if it does
/// not parse.
fn parsed_recursive(source: &str) -> Option<std::rc::Rc<CompiledSmarts>> {
    RECURSIVE_PATTERNS.with(|cache| {
        if let Some(parsed) = cache.borrow().get(source) {
            return parsed.clone();
        }
        let parsed = crate::io::parse_cxsmarts(source)
            .ok()
            .map(|pattern| std::rc::Rc::new(CompiledSmarts::new(pattern)));
        cache
            .borrow_mut()
            .insert(source.to_string(), parsed.clone());
        parsed
    })
}

impl<'a> SMARTSMatcher<'a> {
    /// Binds `pattern` to `molecule`.
    pub fn new(pattern: &'a CxSMARTSPattern, molecule: &'a MolecularGraph) -> Self {
        Self::from_tables(
            pattern,
            None,
            molecule,
            std::borrow::Cow::Owned(MoleculeMatchContext::new(molecule)),
        )
    }

    /// [`SMARTSMatcher::new`] against an analysis the caller already has.
    pub fn with_context(
        pattern: &'a CxSMARTSPattern,
        molecule: &'a MolecularGraph,
        context: &'a MoleculeMatchContext,
    ) -> Self {
        Self::from_tables(pattern, None, molecule, std::borrow::Cow::Borrowed(context))
    }

    fn from_tables(
        pattern: &'a CxSMARTSPattern,
        compiled: Option<&'a PatternTables>,
        molecule: &'a MolecularGraph,
        context: std::borrow::Cow<'a, MoleculeMatchContext>,
    ) -> Self {
        let mut buffers = MATCHER_BUFFERS
            .with(|pool| pool.borrow_mut().pop())
            .unwrap_or_default();
        if compiled.is_none() {
            buffers.tables.fill(pattern, false);
        }
        Self {
            pattern,
            molecule,
            context,
            recursive_roots: std::cell::RefCell::new(Vec::new()),
            compiled,
            buffers,
            possible: true,
        }
        .with_costs()
    }

    fn tables(&self) -> &PatternTables {
        self.compiled.unwrap_or(&self.buffers.tables)
    }

    /// Fills in the costs of the pattern atoms and whether the molecule has
    /// enough atoms of each element the pattern names.
    fn with_costs(mut self) -> Self {
        let mut costs = std::mem::take(&mut self.buffers.costs);
        let tables = self.tables();
        let available = &self.context.element_counts;
        let count = |z: usize| available.get(z).copied().unwrap_or(0) as usize;
        // Pattern atoms that must be element z, per z: a molecule with fewer
        // atoms of z than that has no mapping.
        let mut required = [0u16; 128];
        let mut possible = true;
        let degree_counts = &self.context.degree_counts;
        costs.clear();
        for (test, &degree) in tables.tests.iter().zip(&tables.degrees) {
            // Atoms with enough bonds to stand for this one.
            let connected: usize = degree_counts
                .get(degree..)
                .map_or(0, |counts| counts.iter().map(|&c| c as usize).sum());
            possible &= connected > 0;
            if test.elements.count_ones() > 64 {
                // A wide set such as `[!#1]`: count what it leaves out.
                let mut excluded = !test.elements;
                let mut cost = self.context.atom_count;
                while excluded != 0 {
                    cost -= count(excluded.trailing_zeros() as usize).min(cost);
                    excluded &= excluded - 1;
                }
                possible &= cost > 0;
                costs.push(cost.min(connected));
                continue;
            }
            if test.elements.count_ones() == 1 {
                let z = test.elements.trailing_zeros() as usize;
                required[z] = required[z].saturating_add(1);
                possible &= usize::from(required[z]) <= count(z);
            }
            let mut elements = test.elements;
            let mut cost = 0;
            while elements != 0 {
                cost += count(elements.trailing_zeros() as usize);
                elements &= elements - 1;
            }
            // An atom no molecule atom can stand for: no mapping exists.
            possible &= cost > 0;
            costs.push(cost.min(connected));
        }
        self.possible = possible;
        self.buffers.costs = costs;
        self
    }

    fn rings(&self) -> &RingInfo {
        self.context.ring_info(self.molecule)
    }

    /// Match constitution only: `@`/`@@` and `/`/`\\` in the pattern are read
    /// as if absent, as RDKit's default substructure search reads them.
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::io::{parse_cxsmarts, SMARTSMatcher};
    /// let m = MolecularGraph::from_smiles_single("N[C@@H](C)C(=O)O").unwrap();
    /// let q = parse_cxsmarts("N[C@H](C)C(=O)O").unwrap();
    /// assert!(SMARTSMatcher::new(&q, &m).find_mappings(true, 1).is_empty());
    /// assert_eq!(SMARTSMatcher::new(&q, &m).ignoring_stereo().find_mappings(true, 1).len(), 1);
    /// ```
    pub fn ignoring_stereo(mut self) -> Self {
        if let Some(compiled) = self.compiled.take() {
            self.buffers.tables.clone_from(compiled);
        }
        let tables = &mut self.buffers.tables;
        tables.stereo = false;
        tables.atom_stereo.fill(false);
        tables.fill_tests(self.pattern);
        self.with_costs()
    }

    /// The order constraints a search may use: the pattern's symmetry, unless
    /// a stereo check, which can tell symmetric mappings apart, follows it.
    fn symmetry(&self, rooted: bool) -> &[(usize, usize)] {
        let tables = self.tables();
        match (tables.stereo, rooted) {
            (true, _) => &[],
            (false, false) => &tables.symmetry,
            (false, true) => &tables.rooted_symmetry,
        }
    }

    /// Which atoms `source` -- the inside of a `[$(...)]` -- can be rooted at.
    ///
    /// The recursive pattern's first atom is the one being asked about, which
    /// is what makes `[$(CC=O)]` a carbon next to a carbonyl rather than a
    /// three-atom fragment.
    fn recursive_roots(&self, source: &str) -> Vec<bool> {
        let Some(compiled) = parsed_recursive(source) else {
            // An unreadable sub-pattern matches nothing. Saying it matches
            // everything -- which is what leaving it unimplemented did -- turns
            // every key built on it into a bit that is always set.
            return vec![false; self.molecule.number_of_atoms()];
        };
        let inner = SMARTSMatcher::from_tables(
            &compiled.pattern,
            Some(&compiled.tables),
            self.molecule,
            std::borrow::Cow::Borrowed(&*self.context),
        );
        // One rooted search per atom, each stopping at its first match: the
        // question is only ever whether a root has one, and listing every
        // mapping to find out enumerated the symmetric ones many times over.
        inner
            .monomorphism(inner.symmetry(true))
            .rooted_matches(&mut |assignment| inner.stereo_matches(assignment))
    }

    /// Every way the pattern can be laid over the molecule, as
    /// `pattern atom -> molecule atom`.
    ///
    /// SMARTS matching is subgraph monomorphism, not the node-induced
    /// subgraph isomorphism a generic graph library offers; see
    /// `crate::graph_algorithms::monomorphism`.
    pub fn find_all_matches(&self) -> Vec<HashMap<usize, usize>> {
        let mut matches = Vec::new();
        self.monomorphism(&[]).run(&mut |assignment| {
            if self.stereo_matches(assignment) {
                matches.push(assignment.iter().copied().enumerate().collect());
            }
            true
        });
        matches
    }

    /// Query-ordered mappings: entry `i` is the molecule atom matched by
    /// pattern atom `i`. Unlike `CxSMARTSPattern::find_matches`, the entries
    /// are never sorted by molecule index.
    ///
    /// With `uniquify`, retain one mapping per set of matched molecule atoms;
    /// otherwise include symmetry-equivalent mappings. Stop the search after
    /// `max_matches` accepted mappings (zero returns no mappings). The limit
    /// bounds returned results, not search time. Which representative is
    /// returned for a symmetric match is unspecified.
    pub fn find_mappings(&self, uniquify: bool, max_matches: usize) -> Vec<Vec<usize>> {
        let mut matches = Vec::new();
        if max_matches == 0 {
            return matches;
        }
        let mut seen = HashSet::new();
        // Symmetric mappings cover the same atoms, so one per symmetry class
        // still reaches every set of atoms.
        let constraints = if uniquify { self.symmetry(false) } else { &[] };
        self.monomorphism(constraints).run(&mut |assignment| {
            if self.stereo_matches(assignment) {
                if uniquify {
                    let mut atoms = assignment.to_vec();
                    atoms.sort_unstable();
                    if !seen.insert(atoms) {
                        return true;
                    }
                }
                matches.push(assignment.to_vec());
            }
            matches.len() < max_matches
        });
        matches
    }

    /// How many mappings [`SMARTSMatcher::find_mappings`] lists without
    /// `uniquify`, without listing them.
    ///
    /// A compiled pattern's automorphisms turn each mapping into as many
    /// distinct mappings as there are automorphisms, so the count is that
    /// number times the mappings that satisfy the pattern's order
    /// constraints, which are one per such set. A six-membered ring is
    /// counted from a twelfth of its mappings.
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::io::{CompiledSmarts, MoleculeMatchContext, parse_cxsmarts};
    ///
    /// let ring = CompiledSmarts::new(parse_cxsmarts("*1~*~*~*~*~*~1").unwrap());
    /// let naphthalene = MolecularGraph::from_smiles_single("c1ccc2ccccc2c1").unwrap();
    /// let context = MoleculeMatchContext::new(&naphthalene);
    /// assert_eq!(ring.matcher(&naphthalene, &context).count_mappings(), 24);
    /// ```
    pub fn count_mappings(&self) -> usize {
        let tables = self.tables();
        // A stereo check can tell symmetric mappings apart; see `symmetry`.
        let (constraints, factor) = if tables.stereo {
            (&[][..], 1)
        } else {
            (&tables.symmetry[..], tables.automorphism_count)
        };
        let mut count = 0;
        self.monomorphism(constraints).run(&mut |assignment| {
            if self.stereo_matches(assignment) {
                count += 1;
            }
            true
        });
        count * factor
    }

    /// Whether the pattern matches anywhere, stopping at the first complete
    /// mapping that satisfies both constitution and stereochemistry.
    pub fn has_match(&self) -> bool {
        if !self.tables().stereo {
            return self.monomorphism(self.symmetry(false)).any();
        }
        let mut found = false;
        self.monomorphism(&[]).run(&mut |assignment| {
            found = self.stereo_matches(assignment);
            !found
        });
        found
    }

    fn stereo_matches(&self, assignment: &[usize]) -> bool {
        if !self.tables().stereo {
            return true;
        }
        self.pattern
            .atoms
            .iter()
            .enumerate()
            .all(|(atom, expression)| {
                super::smarts_stereo::atom_matches(
                    expression,
                    self.pattern,
                    self.molecule,
                    atom,
                    assignment,
                    &|expr| self.evaluate_atom_expression(expr, assignment[atom]),
                )
            })
            && super::smarts_stereo::bonds_match(
                self.pattern,
                self.molecule,
                assignment,
                &|expr, a, b| self.evaluate_bond_expression(expr, a, b),
            )
    }

    /// The pattern and the three questions the search asks about it.
    #[expect(
        clippy::type_complexity,
        reason = "closure types cannot be named in a type alias on stable Rust"
    )]
    fn monomorphism<'s>(
        &'s self,
        order_constraints: &'s [(usize, usize)],
    ) -> Monomorphism<
        's,
        impl Fn(usize, &mut Vec<usize>) + 's,
        impl Fn(usize, usize) -> bool + 's,
        impl Fn(usize, usize, usize) -> bool + 's,
    > {
        let tables = self.tables();
        let cyclic_atoms =
            (!tables.cyclic.is_empty()).then(|| self.context.cyclic_atoms(self.molecule));
        Monomorphism {
            pattern_node_count: self.pattern.atoms.len(),
            pattern_edges: &tables.edges,
            // No mapping exists when an element runs short, and a search over
            // no target atoms finds none without looking.
            target_node_count: if self.possible {
                self.molecule.number_of_atoms()
            } else {
                0
            },
            neighbours: |atom: usize, out: &mut Vec<usize>| {
                out.extend(
                    self.molecule.atom_bonds()[atom]
                        .iter()
                        .map(|bond| bond.target()),
                )
            },
            node_match: move |pattern_atom: usize, molecule_atom: usize| {
                let test = &tables.tests[pattern_atom];
                if !test.passes(
                    self.molecule.atomic_numbers()[molecule_atom],
                    self.context.aromatic[molecule_atom],
                ) || self.molecule.atom_bonds()[molecule_atom].len()
                    < tables.degrees[pattern_atom]
                    || cyclic_atoms.is_some_and(|cyclic| {
                        tables.cyclic[pattern_atom] && !cyclic.contains(molecule_atom)
                    })
                {
                    return false;
                }
                test.exact
                    || self
                        .evaluate_atom_expression(&self.pattern.atoms[pattern_atom], molecule_atom)
            },
            edge_match: move |edge_index: usize, first: usize, second: usize| {
                let Some(order) = self.get_bond_order(first, second) else {
                    return false;
                };
                if let Some(orders) = tables.bond_orders[edge_index] {
                    return orders >> order as u16 & 1 == 1;
                }
                let expr = &self.pattern.bonds[edge_index].2;
                super::smarts_stereo::bond_candidate(expr, &|expr| {
                    self.evaluate_bond_expression(expr, first, second)
                })
            },
            node_cost: &self.buffers.costs,
            order_constraints,
        }
    }

    /// Evaluate an atom expression against a molecule atom
    fn evaluate_atom_expression(&self, expr: &AtomExpression, molecule_atom: usize) -> bool {
        match expr {
            AtomExpression::Wildcard => true,

            AtomExpression::Element(element) => {
                let atomic_symbol = self
                    .molecule
                    .get_atomic_symbol(molecule_atom)
                    .unwrap_or("None");

                // Handle aromatic element symbols (lowercase)
                if element.chars().next().unwrap_or(' ').is_ascii_lowercase() {
                    // For aromatic elements like "c", "n", "o", check both element type and aromaticity
                    // `eq_ignore_ascii_case` rather than uppercasing the
                    // pattern into a fresh String on every candidate atom.
                    atomic_symbol.eq_ignore_ascii_case(element)
                        && self.context.aromatic[molecule_atom]
                } else {
                    // For aliphatic elements like "C", "N", "O", check element type and non-aromatic
                    atomic_symbol == element && !self.context.aromatic[molecule_atom]
                }
            }

            AtomExpression::AtomicNumber(atomic_number) => {
                self.molecule.atomic_numbers()[molecule_atom] == *atomic_number
            }

            AtomExpression::Aromatic => self.context.aromatic[molecule_atom],

            AtomExpression::Aliphatic => !self.context.aromatic[molecule_atom],

            AtomExpression::Degree(degree) => {
                self.molecule.atom_bonds()[molecule_atom].len() == (*degree as usize)
            }

            // SMARTS `h` and `H` ask different questions of a toolkit that
            // keeps some hydrogens implicit. This one does not -- the parser
            // makes every hydrogen an atom -- so both are the same neighbour
            // count and are answered the same way.
            AtomExpression::ImplicitHydrogens(h_count)
            | AtomExpression::TotalHydrogens(h_count) => {
                total_hydrogens(self.molecule, molecule_atom) == (*h_count as usize)
            }

            // SMARTS `X`: how many connections the atom has, hydrogens
            // included, since they are atoms here.
            AtomExpression::Connectivity(connectivity) => {
                self.molecule
                    .get_atom_bonds(molecule_atom)
                    .unwrap_or(&[])
                    .len()
                    == *connectivity as usize
            }

            // SMARTS `v`: the sum of the atom's bond orders.
            AtomExpression::Valence(valence) => {
                self.molecule.actual_valency(molecule_atom) as usize == *valence as usize
            }

            // SMARTS `^<n>`, numbered as RDKit numbers it.
            AtomExpression::Hybridization(state) => {
                use crate::molecule::featurize::Hybridization;
                match crate::molecule::featurize::hybridization(self.molecule, molecule_atom) {
                    Hybridization::S => *state == 0,
                    Hybridization::Sp => *state == 1,
                    Hybridization::Sp2 => *state == 2,
                    Hybridization::Sp3 => *state == 3,
                    Hybridization::Sp3d => *state == 4,
                    Hybridization::Sp3d2 => *state == 5,
                    Hybridization::Unspecified => false,
                }
            }

            AtomExpression::Isotope(isotope) => {
                self.molecule.get_atom_isotope(molecule_atom) == Some(*isotope)
            }

            // An atom map number in a SMARTS is a label for whatever matches,
            // not a question about it -- `[C:2]` matches any aliphatic carbon,
            // including one the molecule maps to something else. It is how a
            // reaction says which atom goes where, and constraining on it would
            // make every reaction template match nothing.
            AtomExpression::AtomClass(_) => true,

            AtomExpression::Recursive(source) => {
                let key = source.as_ptr() as usize;
                if let Some((_, roots)) = self
                    .recursive_roots
                    .borrow()
                    .iter()
                    .find(|(known, _)| *known == key)
                {
                    return roots.get(molecule_atom).copied().unwrap_or(false);
                }
                let roots = self.recursive_roots(source);
                let answer = roots.get(molecule_atom).copied().unwrap_or(false);
                self.recursive_roots.borrow_mut().push((key, roots));
                answer
            }

            // Bare `R`: on a ring, however many. Exact for every ring
            // size, where the simple-cycle enumeration behind
            // `atom_ring_count` stops at `MAX_RING_SIZE`.
            AtomExpression::InRing => self.rings().cyclic_atoms.contains(molecule_atom),

            AtomExpression::RingMembership(ring_count) => {
                let actual_ring_count = self
                    .rings()
                    .atom_ring_count
                    .get(&molecule_atom)
                    .copied()
                    .unwrap_or(0);
                actual_ring_count == (*ring_count as usize)
            }

            // SMARTS `r<n>`: the *smallest* ring the atom is in has that size.
            // Not "is in a ring of that size" -- an indane bridgehead is in a
            // five- and a six-membered ring and is `r5` alone.
            AtomExpression::RingSize(ring_size) => {
                self.rings()
                    .atom_smallest_ring
                    .get(&molecule_atom)
                    .copied()
                    .unwrap_or(0)
                    == *ring_size as usize
            }

            // SMARTS `r{m-n}`: *any* ring the atom belongs to has a size in
            // range, unlike `r<n>`, which asks about the smallest one. An
            // atom shared between a six-ring and a macrocycle is both
            // `r{5-8}` and `r{9-}`.
            AtomExpression::RingSizeRange(minimum, maximum) => self
                .rings()
                .atom_ring_sizes
                .get(&molecule_atom)
                .is_some_and(|sizes| {
                    sizes.iter().any(|&size| {
                        minimum.is_none_or(|m| size >= m as usize)
                            && maximum.is_none_or(|m| size <= m as usize)
                    })
                }),

            AtomExpression::Charge(charge) => {
                self.molecule.get_atom_charge(molecule_atom) == *charge
            }

            AtomExpression::Logical { operator, operands } => {
                self.evaluate_logical_expression(operator, operands, molecule_atom)
            }

            // Stereo needs a complete atom mapping; checked in stereo_matches.
            AtomExpression::Chirality(_) => true,
        }
    }

    /// Evaluate logical expressions (AND, OR, NOT)
    fn evaluate_logical_expression(
        &self,
        operator: &LogicalOperator,
        operands: &[AtomExpression],
        molecule_atom: usize,
    ) -> bool {
        match operator {
            LogicalOperator::Not => {
                if operands.len() != 1 {
                    return false;
                }
                !self.evaluate_atom_expression(&operands[0], molecule_atom)
            }

            LogicalOperator::HighAnd | LogicalOperator::LowAnd => operands
                .iter()
                .all(|operand| self.evaluate_atom_expression(operand, molecule_atom)),

            LogicalOperator::Or => operands
                .iter()
                .any(|operand| self.evaluate_atom_expression(operand, molecule_atom)),
        }
    }

    /// Evaluate bond expressions
    fn evaluate_bond_expression(&self, expr: &BondExpression, atom1: usize, atom2: usize) -> bool {
        match expr {
            BondExpression::Any => true,
            BondExpression::Quadruple => {
                self.get_bond_order(atom1, atom2) == Some(BondOrder::Quadruple)
            }
            // `atom1` stands for the query bond's first atom, and the bond
            // order is read from it.
            BondExpression::Coordinate => {
                self.get_bond_order(atom1, atom2) == Some(BondOrder::Coordinate)
            }
            BondExpression::CoordinateIn => {
                self.get_bond_order(atom1, atom2) == Some(BondOrder::CoordinateIn)
            }

            BondExpression::Single => {
                self.get_bond_order(atom1, atom2)
                    .unwrap_or(BondOrder::Single)
                    == BondOrder::Single
            }

            // What SMARTS means by an unwritten bond.
            BondExpression::SingleOrAromatic => matches!(
                self.get_bond_order(atom1, atom2),
                Some(BondOrder::Single) | Some(BondOrder::Aromatic)
            ),

            BondExpression::Double => {
                self.get_bond_order(atom1, atom2)
                    .unwrap_or(BondOrder::Single)
                    == BondOrder::Double
            }

            BondExpression::Triple => {
                self.get_bond_order(atom1, atom2)
                    .unwrap_or(BondOrder::Single)
                    == BondOrder::Triple
            }

            BondExpression::Aromatic => {
                self.get_bond_order(atom1, atom2)
                    .unwrap_or(BondOrder::Single)
                    == BondOrder::Aromatic
            }

            BondExpression::Ring => self.is_bond_in_ring(atom1, atom2),

            BondExpression::Not(inner_expr) => {
                !self.evaluate_bond_expression(inner_expr, atom1, atom2)
            }

            BondExpression::Logical { operator, operands } => match operator {
                LogicalOperator::Not => {
                    if operands.len() != 1 {
                        return false;
                    }
                    !self.evaluate_bond_expression(&operands[0], atom1, atom2)
                }
                LogicalOperator::HighAnd | LogicalOperator::LowAnd => operands
                    .iter()
                    .all(|operand| self.evaluate_bond_expression(operand, atom1, atom2)),
                LogicalOperator::Or => operands
                    .iter()
                    .any(|operand| self.evaluate_bond_expression(operand, atom1, atom2)),
            },

            BondExpression::DirectionalUp
            | BondExpression::DirectionalDown
            | BondExpression::DirectionalUpOrUnspec
            | BondExpression::DirectionalDownOrUnspec => {
                matches!(
                    self.get_bond_order(atom1, atom2),
                    Some(BondOrder::Single | BondOrder::Aromatic)
                )
            }
        }
    }

    /// Get bond order between two atoms
    fn get_bond_order(&self, atom1: usize, atom2: usize) -> Option<BondOrder> {
        for bond in &self.molecule.atom_bonds()[atom1] {
            if bond.target() == atom2 {
                return Some(bond.bond_order());
            }
        }
        None
    }

    /// Check if bond is in a ring
    /// Whether the bond between two atoms lies on a ring.
    ///
    /// The bond itself has to, which is not the same as both its atoms doing:
    /// the bond joining biphenyl's two rings is in neither of them, and reading
    /// "both ends are ring atoms" as "the bond is a ring bond" made `!@` --
    /// SMARTS for a bond that closes nothing -- false for every bond in every
    /// molecule whose rings touch.
    fn is_bond_in_ring(&self, atom1: usize, atom2: usize) -> bool {
        let pair = (atom1.min(atom2), atom1.max(atom2));
        self.rings().cyclic_bonds.contains(&pair)
    }
}

/// Public API functions for SMARTS matching
pub fn find_smarts_matches(
    pattern: &CxSMARTSPattern,
    molecule: &MolecularGraph,
) -> Vec<HashMap<usize, usize>> {
    let matcher = SMARTSMatcher::new(pattern, molecule);
    matcher.find_all_matches()
}

pub fn smarts_matches(pattern: &CxSMARTSPattern, molecule: &MolecularGraph) -> bool {
    let matcher = SMARTSMatcher::new(pattern, molecule);
    matcher.has_match()
}

/// [`find_smarts_matches`] against an analysis of the molecule the caller
/// already has -- see [`MoleculeMatchContext`].
pub fn find_smarts_matches_with(
    pattern: &CxSMARTSPattern,
    molecule: &MolecularGraph,
    context: &MoleculeMatchContext,
) -> Vec<HashMap<usize, usize>> {
    SMARTSMatcher::with_context(pattern, molecule, context).find_all_matches()
}

/// [`smarts_matches`] against an analysis the caller already has.
pub fn smarts_matches_with(
    pattern: &CxSMARTSPattern,
    molecule: &MolecularGraph,
    context: &MoleculeMatchContext,
) -> bool {
    SMARTSMatcher::with_context(pattern, molecule, context).has_match()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::{SMILESParser, parse_cxsmarts};

    #[test]
    fn test_simple_match() {
        let molecules = SMILESParser::parse_smiles("CCO").unwrap();
        let molecule = &molecules[0];

        let pattern = parse_cxsmarts("C").unwrap();
        assert!(smarts_matches(&pattern, molecule));

        let matches = find_smarts_matches(&pattern, molecule);
        assert!(!matches.is_empty());
    }

    #[test]
    fn test_logical_operators() {
        let molecules = SMILESParser::parse_smiles("CCO").unwrap();
        let molecule = &molecules[0];

        // Test OR operator
        let pattern = parse_cxsmarts("[C,O]").unwrap();
        assert!(smarts_matches(&pattern, molecule));

        // Test NOT operator
        let pattern = parse_cxsmarts("[!N]").unwrap();
        assert!(smarts_matches(&pattern, molecule));
    }

    #[test]
    fn test_no_match() {
        let molecules = SMILESParser::parse_smiles("CCO").unwrap();
        let molecule = &molecules[0];

        let pattern = parse_cxsmarts("N").unwrap();
        assert!(!smarts_matches(&pattern, molecule));
    }
    #[test]
    fn test_ring_detection() {
        let molecules = SMILESParser::parse_smiles("C1CCCCC1").unwrap();
        let molecule = &molecules[0];

        let pattern = parse_cxsmarts("[*]1[*][*][*][*][*]1").unwrap();
        assert!(smarts_matches(&pattern, molecule));
    }
}
