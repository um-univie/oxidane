use std::fmt::{Display, Formatter};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondAngle {
    angle: f64,
    atoms: (usize, usize, usize),
}

impl BondAngle {
    pub fn new(angle: f64, atoms: (usize, usize, usize)) -> Self {
        Self { angle, atoms }
    }
    pub fn atoms(&self) -> (usize, usize, usize) {
        self.atoms
    }
    pub fn angle(&self) -> f64 {
        self.angle
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum BondState {
    Formed,
    #[default]
    Broken,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct BondChange {
    atom1_index: usize,
    atom2_index: usize,
    bond_state: BondState,
}

impl Display for BondChange {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self.bond_state {
            BondState::Formed => write!(
                f,
                "Bond formed: {} and {}",
                self.atom1_index, self.atom2_index
            ),
            BondState::Broken => write!(
                f,
                "Bond broken: {} and {}",
                self.atom1_index, self.atom2_index
            ),
        }
    }
}

impl BondChange {
    pub fn broken(atom1_index: usize, atom2_index: usize) -> Self {
        BondChange {
            atom1_index,
            atom2_index,
            bond_state: BondState::Broken,
        }
    }
    pub fn formed(atom1_index: usize, atom2_index: usize) -> Self {
        BondChange {
            atom1_index,
            atom2_index,
            bond_state: BondState::Formed,
        }
    }
    pub fn is_broken(&self) -> bool {
        matches!(self.bond_state, BondState::Broken)
    }
    pub fn is_formed(&self) -> bool {
        matches!(self.bond_state, BondState::Formed)
    }
    pub fn atom1_index(&self) -> usize {
        self.atom1_index
    }
    pub fn atom2_index(&self) -> usize {
        self.atom2_index
    }
    pub fn bond_state(&self) -> &BondState {
        &self.bond_state
    }
}

/// An atom's bonds: at most [`crate::atom::BOND_CAPACITY`], kept inline.
pub type Bonds = crate::inline_vec::InlineVec<BondTarget, { crate::atom::BOND_CAPACITY }>;

#[derive(Debug, Default, Clone, Copy, Eq, PartialEq, PartialOrd, Ord, Hash)]
pub struct BondTarget {
    pub target: usize,
    pub bond_order: BondOrder,
}

impl BondTarget {
    pub fn new(target: usize, bond_type: BondOrder) -> BondTarget {
        BondTarget {
            target,
            bond_order: bond_type,
        }
    }
    pub fn single(target: usize) -> BondTarget {
        BondTarget {
            target,
            bond_order: BondOrder::Single,
        }
    }
    pub fn double(target: usize) -> BondTarget {
        BondTarget {
            target,
            bond_order: BondOrder::Double,
        }
    }
    pub fn triple(target: usize) -> BondTarget {
        BondTarget {
            target,
            bond_order: BondOrder::Triple,
        }
    }
    pub fn aromatic(target: usize) -> BondTarget {
        BondTarget {
            target,
            bond_order: BondOrder::Aromatic,
        }
    }
    pub fn bond_order(&self) -> BondOrder {
        self.bond_order
    }
    pub fn target(&self) -> usize {
        self.target
    }
    pub fn set_target(&mut self, target: usize) {
        self.target = target;
    }
    pub fn order(&self) -> u8 {
        self.bond_order.order()
    }
}

#[derive(Debug, Default, Clone, Copy, Eq, PartialEq, PartialOrd, Ord, Hash)]
pub enum BondOrder {
    #[default]
    Single,
    Double,
    Triple,
    Aromatic,
    Quadruple,
    /// A dative bond whose electron pair this atom gives to the target:
    /// `->` read from this atom. A bond's two atoms each list it, so the
    /// target lists it as [`BondOrder::CoordinateIn`].
    Coordinate,
    /// A dative bond whose electron pair the target gives to this atom: `<-`
    /// read from this atom. The other side of [`BondOrder::Coordinate`].
    CoordinateIn,
    Up,
    Down,
}

impl BondOrder {
    /// Whether this is a dative bond, in either direction.
    pub fn is_dative(self) -> bool {
        matches!(self, BondOrder::Coordinate | BondOrder::CoordinateIn)
    }

    /// The order as the bond's other atom lists it: a dative bond turns
    /// round, every other order is the same from both ends.
    pub fn reversed(self) -> BondOrder {
        match self {
            BondOrder::Coordinate => BondOrder::CoordinateIn,
            BondOrder::CoordinateIn => BondOrder::Coordinate,
            other => other,
        }
    }

    pub fn from_sdf_str(slice: &str) -> Result<BondOrder, String> {
        match slice.trim().to_lowercase().as_str() {
            "1" => Ok(BondOrder::Single),
            "2" => Ok(BondOrder::Double),
            "3" => Ok(BondOrder::Triple),
            // V2000 type 4 is aromatic; a molfile has no quadruple bond.
            "4" => Ok(BondOrder::Aromatic),
            // Not in the V2000 specification, but what RDKit writes for a
            // dative bond, from the first atom to the second; V3000 has it.
            "9" => Ok(BondOrder::Coordinate),
            _ => Err(format!("Invalid bond order: {}", slice)),
        }
    }
    // This is probably not the best way to do this, but it's a quick fix for the problem
    // It is probably missleading, as people will expect the order to be 1, 2, 3, 4, etc.
    pub fn to_u8(&self) -> u8 {
        match self {
            BondOrder::Single => 119,
            BondOrder::Double => 120,
            BondOrder::Triple => 121,
            BondOrder::Aromatic => 122,
            BondOrder::Quadruple => 123,
            // One code for both directions: whichever atom a caller reads the
            // bond from, it must get the same code. The direction is the
            // atoms' to carry.
            BondOrder::Coordinate | BondOrder::CoordinateIn => 124,
            BondOrder::Up => 125,
            BondOrder::Down => 126,
        }
    }
    pub fn order(&self) -> u8 {
        match self {
            BondOrder::Single => 1,
            BondOrder::Double => 2,
            BondOrder::Triple => 3,
            BondOrder::Quadruple => 4,
            // TODO: Implement aromatic bond order
            BondOrder::Aromatic => 1,
            BondOrder::Coordinate | BondOrder::CoordinateIn => 1,
            BondOrder::Up => 1,
            BondOrder::Down => 1,
        }
    }
}

impl Display for BondOrder {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            BondOrder::Single => write!(f, "-"),
            BondOrder::Double => write!(f, "="),
            BondOrder::Triple => write!(f, "#"),
            BondOrder::Aromatic => write!(f, ":"),
            BondOrder::Quadruple => write!(f, "$"),
            BondOrder::Coordinate => write!(f, "->"),
            BondOrder::CoordinateIn => write!(f, "<-"),
            BondOrder::Up => write!(f, "/"),
            BondOrder::Down => write!(f, "\\"),
        }
    }
}

#[derive(Debug)]
pub struct Bond {
    pub atom1: usize,
    pub atom2: usize,
    pub bond_order: BondOrder,
}

impl Bond {
    pub fn new(atom1: usize, atom2: usize, bond_order: BondOrder) -> Self {
        Bond {
            atom1,
            atom2,
            bond_order,
        }
    }
}

/// A set of atom pairs: the ring bonds, the conjugated or aromatic bonds of
/// a molecule.
///
/// Each pair is kept as it was inserted, `(a, b)` distinct from `(b, a)`;
/// the sets this crate builds hold both directions of every bond, so either
/// lookup works.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct BondSet {
    pairs: rustc_hash::FxHashSet<(usize, usize)>,
}

impl BondSet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty set with room for `capacity` pairs.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            pairs: rustc_hash::FxHashSet::with_capacity_and_hasher(capacity, Default::default()),
        }
    }

    /// Adds a pair; `true` if it was not there already.
    pub fn insert(&mut self, pair: (usize, usize)) -> bool {
        self.pairs.insert(pair)
    }

    /// Whether the pair is in the set.
    pub fn contains(&self, pair: &(usize, usize)) -> bool {
        self.pairs.contains(pair)
    }

    /// Removes a pair; `true` if it was there.
    pub fn remove(&mut self, pair: &(usize, usize)) -> bool {
        self.pairs.remove(pair)
    }

    /// The number of pairs.
    pub fn len(&self) -> usize {
        self.pairs.len()
    }

    /// Whether it holds no pair.
    pub fn is_empty(&self) -> bool {
        self.pairs.is_empty()
    }

    /// Removes every pair, keeping the room.
    pub fn clear(&mut self) {
        self.pairs.clear();
    }

    /// Keeps the pairs `keep` says yes to.
    pub fn retain(&mut self, keep: impl FnMut(&(usize, usize)) -> bool) {
        self.pairs.retain(keep);
    }

    /// The pairs in both sets, in no particular order.
    pub fn intersection<'a>(
        &'a self,
        other: &'a BondSet,
    ) -> impl Iterator<Item = &'a (usize, usize)> + 'a {
        self.pairs.intersection(&other.pairs)
    }

    /// The pairs, in no particular order.
    pub fn iter(&self) -> std::collections::hash_set::Iter<'_, (usize, usize)> {
        self.pairs.iter()
    }
}

impl Extend<(usize, usize)> for BondSet {
    fn extend<I: IntoIterator<Item = (usize, usize)>>(&mut self, pairs: I) {
        self.pairs.extend(pairs);
    }
}

impl<'a> Extend<&'a (usize, usize)> for BondSet {
    fn extend<I: IntoIterator<Item = &'a (usize, usize)>>(&mut self, pairs: I) {
        self.pairs.extend(pairs.into_iter().copied());
    }
}

impl FromIterator<(usize, usize)> for BondSet {
    fn from_iter<I: IntoIterator<Item = (usize, usize)>>(pairs: I) -> Self {
        Self {
            pairs: pairs.into_iter().collect(),
        }
    }
}

impl<'a> IntoIterator for &'a BondSet {
    type Item = &'a (usize, usize);
    type IntoIter = std::collections::hash_set::Iter<'a, (usize, usize)>;
    fn into_iter(self) -> Self::IntoIter {
        self.pairs.iter()
    }
}

impl IntoIterator for BondSet {
    type Item = (usize, usize);
    type IntoIter = std::collections::hash_set::IntoIter<(usize, usize)>;
    fn into_iter(self) -> Self::IntoIter {
        self.pairs.into_iter()
    }
}
