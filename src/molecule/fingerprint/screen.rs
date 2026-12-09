//! Substructure screening: a folded path fingerprint whose bits for a SMARTS
//! query are a subset of the bits of every molecule the query matches.
//!
//! A molecule sets one bit for every simple path of at most
//! [`SCREEN_MAX_PATH_ATOMS`] heavy atoms, twice: once labelled by element
//! alone and once by element and aromaticity. A query sets the same bits for
//! the paths through atoms whose expression fixes the element (and, for the
//! second family, the aromaticity).
//!
//! # Why the screen never rejects a match
//!
//! The SMARTS matcher looks for a monomorphism: query atoms map to distinct
//! molecule atoms and every query bond maps to a molecule bond. A simple path
//! of query atoms therefore maps to a simple path of molecule atoms of the
//! same length. Each query atom on it carries labels implied by its
//! expression, which the matched molecule atom must share, so both paths hash
//! to the same bit. Hence `query_bits ⊆ molecule_bits` for every match, and a
//! failed subset test proves there is none. Folding only merges bits, which
//! keeps the implication. A molecule with more paths than
//! [`SCREEN_MAX_PATHS`] gets every bit set, which passes every query.
//!
//! The opposite direction does not hold: a passed screen says nothing, and
//! the full matcher still decides. Path fingerprints for substructure
//! screening follow the Daylight fingerprint design (Daylight Theory Manual,
//! ch. 6) and RDKit's pattern fingerprint.

use super::{BitFingerprint, StableHasher};
use crate::io::smarts_stereo::has_atom_stereo;
use crate::io::subgraph_matching::compute_aromaticity_info;
use crate::io::{AtomExpression, CxSMARTSPattern, LogicalOperator};
use crate::prelude::*;
use chemistry_consts::ElementProperties;

/// Longest path, in atoms, that sets a bit. Seven atoms (six bonds) follows
/// the default maximum path length of the Daylight fingerprint. Longer paths
/// would discriminate more and cost more; correctness does not depend on it.
pub const SCREEN_MAX_PATH_ATOMS: usize = 7;

/// Paths a molecule may enumerate before its fingerprint is saturated. Dense
/// cages and metal clusters would otherwise take exponential time.
pub const SCREEN_MAX_PATHS: usize = 1 << 18;

/// Default fingerprint length in bits.
pub const SCREEN_DEFAULT_BITS: usize = 1024;

const SEED_ELEMENT: u64 = 0x5c_7e_e1;
const SEED_AROMATIC: u64 = 0x5c_7e_a2;
const HYDROGEN: u8 = 1;

/// What an atom's labels say, with `None` where the query leaves it open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Label {
    element: Option<u8>,
    aromatic: Option<bool>,
}

impl Label {
    const OPEN: Label = Label {
        element: None,
        aromatic: None,
    };

    /// Both constraints hold at once.
    fn and(self, other: Label) -> Label {
        Label {
            element: self.element.or(other.element),
            aromatic: self.aromatic.or(other.aromatic),
        }
    }

    /// One of the two holds: only what they share is implied.
    fn or(self, other: Label) -> Label {
        Label {
            element: self.element.filter(|_| self.element == other.element),
            aromatic: self.aromatic.filter(|_| self.aromatic == other.aromatic),
        }
    }
}

/// The labels every atom matching `expr` must carry.
fn implied(expr: &AtomExpression) -> Label {
    match expr {
        AtomExpression::Element(symbol) => {
            let mut chars = symbol.chars();
            let Some(first) = chars.next() else {
                return Label::OPEN;
            };
            let normalized: String =
                first.to_ascii_uppercase().to_string() + &chars.as_str().to_ascii_lowercase();
            Label {
                element: normalized.as_str().atomic_number(),
                aromatic: Some(first.is_ascii_lowercase()),
            }
        }
        AtomExpression::AtomicNumber(z) => Label {
            element: Some(*z),
            aromatic: None,
        },
        AtomExpression::Aromatic => Label {
            element: None,
            aromatic: Some(true),
        },
        AtomExpression::Aliphatic => Label {
            element: None,
            aromatic: Some(false),
        },
        AtomExpression::Logical { operator, operands } => match operator {
            LogicalOperator::HighAnd | LogicalOperator::LowAnd => {
                operands.iter().map(implied).fold(Label::OPEN, Label::and)
            }
            LogicalOperator::Or => operands
                .iter()
                .map(implied)
                .reduce(Label::or)
                .unwrap_or(Label::OPEN),
            LogicalOperator::Not => Label::OPEN,
        },
        _ => Label::OPEN,
    }
}

/// Simple-path enumeration over the atoms with a known element.
struct Paths<'a> {
    neighbours: &'a [Vec<usize>],
    labels: &'a [Label],
    fingerprint: BitFingerprint,
    path: Vec<usize>,
    on_path: Vec<bool>,
    visited: usize,
    budget: usize,
}

impl Paths<'_> {
    fn usable(&self, atom: usize) -> bool {
        self.labels[atom].element.is_some_and(|z| z != HYDROGEN)
    }

    fn run(mut self) -> BitFingerprint {
        for start in 0..self.labels.len() {
            if self.usable(start) && !self.extend(start) {
                let bits = self.fingerprint.len();
                let mut full = BitFingerprint::new(bits);
                (0..bits).for_each(|bit| full.set(bit));
                return full;
            }
        }
        self.fingerprint
    }

    /// Adds `atom` to the path, emits it, and recurses. False once the
    /// budget is spent.
    fn extend(&mut self, atom: usize) -> bool {
        self.visited += 1;
        if self.visited > self.budget {
            return false;
        }
        self.path.push(atom);
        self.on_path[atom] = true;
        self.emit();
        let mut ok = true;
        if self.path.len() < SCREEN_MAX_PATH_ATOMS {
            for &next in &self.neighbours[atom] {
                if !self.on_path[next] && self.usable(next) && !self.extend(next) {
                    ok = false;
                    break;
                }
            }
        }
        self.on_path[atom] = false;
        self.path.pop();
        ok
    }

    /// Sets the bits of the current path. Each path is walked from both
    /// ends; only the walk whose first atom index is not larger emits.
    fn emit(&mut self) {
        let (first, last) = (self.path[0], self.path[self.path.len() - 1]);
        if first > last {
            return;
        }
        let element = |a: usize| self.labels[a].element.unwrap_or(0) as u64;
        let bit = hash_path(&self.path, SEED_ELEMENT, element, self.fingerprint.len());
        self.fingerprint.set(bit);
        if self.path.iter().all(|&a| self.labels[a].aromatic.is_some()) {
            let both =
                |a: usize| element(a) | ((self.labels[a].aromatic == Some(true)) as u64) << 8;
            let bit = hash_path(&self.path, SEED_AROMATIC, both, self.fingerprint.len());
            self.fingerprint.set(bit);
        }
    }
}

/// Bit of a path, independent of the direction it was walked in: the label
/// sequence is hashed in whichever direction reads smaller.
fn hash_path(path: &[usize], seed: u64, label: impl Fn(usize) -> u64, bits: usize) -> usize {
    let forward = path.iter().map(|&a| label(a));
    let backward = path.iter().rev().map(|&a| label(a));
    let reverse = backward.clone().lt(forward.clone());
    let mut hasher = StableHasher::new(seed);
    hasher.write_u64(path.len() as u64);
    if reverse {
        backward.for_each(|l| hasher.write_u64(l));
    } else {
        forward.for_each(|l| hasher.write_u64(l));
    }
    (hasher.finish_u64() % bits.max(1) as u64) as usize
}

fn enumerate(neighbours: &[Vec<usize>], labels: &[Label], bits: usize) -> BitFingerprint {
    Paths {
        neighbours,
        labels,
        fingerprint: BitFingerprint::new(bits),
        path: Vec::with_capacity(SCREEN_MAX_PATH_ATOMS),
        on_path: vec![false; labels.len()],
        visited: 0,
        budget: SCREEN_MAX_PATHS,
    }
    .run()
}

/// The screening fingerprint of a molecule, `bits` long.
///
/// Aromaticity is read the way the SMARTS matcher reads it, so the screen
/// agrees with [`CxSMARTSPattern::matches`] on the same graph. Cost is the
/// number of simple paths of up to [`SCREEN_MAX_PATH_ATOMS`] heavy atoms,
/// capped at [`SCREEN_MAX_PATHS`].
///
/// ```
/// use oxidane::prelude::*;
/// use oxidane::molecule::fingerprint::{substructure_screen, substructure_screen_query};
///
/// let phenol = MolecularGraph::from_smiles_single("Oc1ccccc1").unwrap();
/// let hexanol = MolecularGraph::from_smiles_single("OCCCCCC").unwrap();
/// let query = parse_cxsmarts("c1ccccc1[OH]").unwrap();
/// let q = substructure_screen_query(&query, 1024);
/// assert!(q.is_subset_of(&substructure_screen(&phenol, 1024)));
/// assert!(!q.is_subset_of(&substructure_screen(&hexanol, 1024)));
/// ```
pub fn substructure_screen(molecule: &MolecularGraph, bits: usize) -> BitFingerprint {
    let aromaticity = compute_aromaticity_info(molecule);
    let n = molecule.number_of_atoms();
    let labels: Vec<Label> = (0..n)
        .map(|a| Label {
            element: Some(molecule.atomic_numbers()[a]),
            aromatic: Some(aromaticity.is_aromatic.get(&a).copied().unwrap_or(false)),
        })
        .collect();
    let neighbours: Vec<Vec<usize>> = molecule
        .atom_bonds()
        .iter()
        .map(|bonds| bonds.iter().map(|b| b.target()).collect())
        .collect();
    enumerate(&neighbours, &labels, bits)
}

/// The screening fingerprint of a SMARTS query, `bits` long. Every molecule
/// the query matches has these bits set in its [`substructure_screen`] of the
/// same length. Reaction queries give an empty fingerprint, which screens
/// nothing out.
pub fn substructure_screen_query(pattern: &CxSMARTSPattern, bits: usize) -> BitFingerprint {
    if pattern.is_reaction {
        return BitFingerprint::new(bits);
    }
    let labels: Vec<Label> = pattern
        .atoms
        .iter()
        .map(|expr| {
            // The search defers stereo atoms to a later check; leaving them
            // open keeps the screen independent of how that check works.
            if has_atom_stereo(expr) {
                Label::OPEN
            } else {
                implied(expr)
            }
        })
        .collect();
    let mut neighbours = vec![Vec::new(); labels.len()];
    for &(a, b, _) in &pattern.bonds {
        if a != b && !neighbours[a].contains(&b) {
            neighbours[a].push(b);
            neighbours[b].push(a);
        }
    }
    enumerate(&neighbours, &labels, bits)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::parse_cxsmarts;

    const BITS: usize = SCREEN_DEFAULT_BITS;

    const MOLECULES: &[&str] = &[
        "CC(=O)Oc1ccccc1C(=O)O",
        "c1ccc2ccccc2c1",
        "C1CCCCC1",
        "OCCN",
        "c1ccncc1",
        "[Na+].[O-]C(=O)c1ccccc1",
        "C[C@H](N)C(=O)O",
        "FC(F)(F)c1ccc(Cl)cc1Br",
        "c1ccsc1",
        "[H]C([H])([H])O",
        "C=CC#N",
        "c1cc[se]c1",
        "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    ];

    const QUERIES: &[&str] = &[
        "c1ccccc1",
        "C(=O)O",
        "[#6]~[#8]",
        "[c,n]",
        "[C,c]Cl",
        "[!#6]",
        "*~*~*",
        "[OX2H]",
        "C1CCCCC1",
        "[nH0]",
        "[C@H](N)C",
        "N~C~C~O",
        "[#7;a]",
        "[$(C=O)]O",
        "c1ccc(Cl)cc1",
        "[se]",
        "[Se]",
        "C#N",
        "O.N",
        "[#1]",
        "C!@C",
        "[Cl,Br]c",
        "c:c:c:c:c:c:c:c:c:c",
    ];

    /// The defining property: whenever a query matches, its bits are a
    /// subset of the molecule's.
    #[test]
    fn match_implies_subset() {
        for smiles in MOLECULES {
            let fragments = MolecularGraph::from_smiles(smiles).unwrap();
            let molecule = MolecularGraph::combine(&fragments.iter().collect::<Vec<_>>());
            let screen = substructure_screen(&molecule, BITS);
            for smarts in QUERIES {
                let query = parse_cxsmarts(smarts).unwrap();
                if query.matches(&molecule) {
                    assert!(
                        substructure_screen_query(&query, BITS).is_subset_of(&screen),
                        "{smarts} matches {smiles} but fails the screen"
                    );
                }
            }
        }
    }

    /// The screen of a molecule against its own SMILES read as SMARTS: it
    /// always matches itself, so it must always pass.
    #[test]
    fn self_query_passes() {
        for smiles in MOLECULES {
            let molecule = MolecularGraph::combine(
                &MolecularGraph::from_smiles(smiles)
                    .unwrap()
                    .iter()
                    .collect::<Vec<_>>(),
            );
            let Ok(query) = parse_cxsmarts(smiles) else {
                continue;
            };
            if query.matches(&molecule) {
                assert!(
                    substructure_screen_query(&query, BITS)
                        .is_subset_of(&substructure_screen(&molecule, BITS))
                );
            }
        }
    }

    #[test]
    fn screens_out_obvious_misses() {
        let hexane = MolecularGraph::from_smiles_single("CCCCCC").unwrap();
        let screen = substructure_screen(&hexane, BITS);
        for smarts in ["c1ccccc1", "CO", "CN", "Cl"] {
            let query = substructure_screen_query(&parse_cxsmarts(smarts).unwrap(), BITS);
            assert!(!query.is_subset_of(&screen), "{smarts}");
        }
    }

    #[test]
    fn open_queries_screen_nothing() {
        let water = MolecularGraph::from_smiles_single("O").unwrap();
        let screen = substructure_screen(&water, BITS);
        for smarts in ["*", "*~*", "[!#6]", "[R]", "[#6,#7]"] {
            let query = substructure_screen_query(&parse_cxsmarts(smarts).unwrap(), BITS);
            assert_eq!(query.count_ones(), 0, "{smarts}");
            assert!(query.is_subset_of(&screen));
        }
    }

    #[test]
    fn independent_of_atom_order() {
        let a = MolecularGraph::from_smiles_single("OC(=O)c1ccccc1N").unwrap();
        let b = MolecularGraph::from_smiles_single("Nc1ccccc1C(O)=O").unwrap();
        assert_eq!(substructure_screen(&a, BITS), substructure_screen(&b, BITS));
    }

    #[test]
    fn path_budget_saturates() {
        // A fullerene has far more seven-atom paths per atom than any
        // ordinary molecule but stays under the budget; check the saturated
        // branch directly with a tiny budget instead.
        let benzene = MolecularGraph::from_smiles_single("c1ccccc1").unwrap();
        let labels: Vec<Label> = (0..6)
            .map(|_| Label {
                element: Some(6),
                aromatic: Some(true),
            })
            .collect();
        let neighbours: Vec<Vec<usize>> = (0..6).map(|i| vec![(i + 1) % 6, (i + 5) % 6]).collect();
        let full = Paths {
            neighbours: &neighbours,
            labels: &labels,
            fingerprint: BitFingerprint::new(64),
            path: Vec::new(),
            on_path: vec![false; 6],
            visited: 0,
            budget: 3,
        }
        .run();
        assert_eq!(full.count_ones(), 64);
        assert!(substructure_screen(&benzene, 64).count_ones() < 64);
    }
}
