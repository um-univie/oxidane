use crate::molecule::forcefield::lanes::{self, LANES, Lanes, LanesOp};
use crate::molecule::traits::*;
use chemistry_consts::ElementProperties;
use core::{
    fmt::{Display, Formatter},
    str::FromStr,
};
use std::collections::BTreeMap;

// TODO: make this a parameter
const PRECISION: f64 = 1000.0;

/// One nuclide: an element, and the mass number of one of its isotopes if a
/// particular one is meant. `None` is the element as it occurs in nature,
/// its isotopes in their natural proportions.
///
/// Ordered by element, the natural element before any of its isotopes, and
/// those by mass number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Nuclide {
    pub atomic_number: u8,
    pub mass_number: Option<u16>,
}

/// How many atoms of each element a molecule has, and of those, how many are
/// a named isotope.
///
/// Labelled atoms count towards their element like any other -- `elements()`
/// of `[2H]C([2H])([2H])O` has four hydrogens -- and are also counted by
/// nuclide, so a labelled formula is not equal to the unlabelled one, its
/// masses use the labels' exact masses, and its isotope pattern holds each
/// label at its one mass.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MolecularFormula {
    elements: BTreeMap<u8, usize>,
    /// Atoms that are a named isotope, by (element, mass number). Each
    /// element's labels add up to no more than its count in `elements`.
    labels: BTreeMap<(u8, u16), usize>,
}

impl Default for MolecularFormula {
    fn default() -> Self {
        Self::new(BTreeMap::new())
    }
}

/// Hill notation: carbon first and hydrogen second when there is carbon,
/// every other element in alphabetical order of its symbol, a count only
/// where it is more than one -- `C2H6O`, `CH3Br`, `ClH`. A wildcard atom is
/// `*`.
///
/// An element's labelled atoms follow its unlabelled ones, lightest label
/// first, each as a bracketed nuclide as in SMILES: `CH[2H]3O` for
/// methanol-d3, `C[13C]H6O` for ethanol with one carbon-13.
impl Display for MolecularFormula {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        let symbol = |atom: u8| -> String {
            if atom == crate::atom::WILDCARD_ATOMIC_NUMBER {
                crate::atom::WILDCARD_SYMBOL.to_string()
            } else {
                atom.atomic_symbol().unwrap_or("?").to_string()
            }
        };
        let mut elements: Vec<(String, u8)> = self
            .elements
            .iter()
            .filter(|&(_, &count)| count > 0)
            .map(|(&atom, _)| (symbol(atom), atom))
            .collect();
        let has_carbon = self.elements.get(&6).is_some_and(|&count| count > 0);
        let rank = |symbol: &str| match symbol {
            "C" if has_carbon => 0,
            "H" if has_carbon => 1,
            _ => 2,
        };
        elements.sort_by(|a, b| rank(&a.0).cmp(&rank(&b.0)).then(a.0.cmp(&b.0)));
        let write_count = |f: &mut Formatter<'_>, count: usize| {
            if count == 1 {
                Ok(())
            } else {
                write!(f, "{count}")
            }
        };
        for (symbol, atom) in elements {
            let unlabelled = self.unlabelled_count(atom);
            if unlabelled > 0 {
                f.write_str(&symbol)?;
                write_count(f, unlabelled)?;
            }
            for (&(_, mass_number), &count) in self.labels_of(atom) {
                write!(f, "[{mass_number}{symbol}]")?;
                write_count(f, count)?;
            }
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct ParseFormulaError;

impl std::fmt::Display for ParseFormulaError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(
            f,
            "could not parse the provided string as a molecular formula"
        )
    }
}

impl std::error::Error for ParseFormulaError {}

impl FromStr for MolecularFormula {
    type Err = ParseFormulaError;

    /// Parses a flat molecular formula such as `C6H12O6` or `CH3COOH`.
    /// Element symbols are case-sensitive; repeated elements are summed. A
    /// named isotope is written in brackets, as in SMILES and in what
    /// [`Display`] writes: `CH[2H]3O`, `[13C]H4`.
    ///
    /// # Errors
    /// Returns [`ParseFormulaError`] for empty input, unknown elements, zero or
    /// overflowing counts or mass numbers, or unsupported syntax (including
    /// parentheses, charges, whitespace, and hydrate separators).
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::MolecularFormula;
    /// let water = "H2O".parse::<MolecularFormula>().unwrap();
    /// let methane = "CH4".parse::<MolecularFormula>().unwrap();
    /// assert_eq!(water.monoisotopic_mass(), 18.01056468403);
    /// assert_eq!(methane.monoisotopic_mass(), 16.03130012892);
    ///
    /// let heavy_water = "[2H]2O".parse::<MolecularFormula>().unwrap();
    /// assert_eq!(heavy_water.to_string(), "[2H]2O");
    /// assert!((heavy_water.monoisotopic_mass() - 20.023118).abs() < 1e-6);
    /// ```
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        // Flat formulas only: [mass number] Element [positive count], repeated
        // as needed. Reject unsupported syntax rather than silently changing
        // its meaning.
        let bytes = s.as_bytes();
        let mut cursor = 0;
        let mut formula = MolecularFormula::default();
        if bytes.is_empty() {
            return Err(ParseFormulaError);
        }
        // A run of decimal digits as a number, `None` if there is none.
        let number = |cursor: &mut usize| -> Result<Option<usize>, ParseFormulaError> {
            let start = *cursor;
            let mut value = 0usize;
            while *cursor < bytes.len() && bytes[*cursor].is_ascii_digit() {
                value = value
                    .checked_mul(10)
                    .and_then(|n| n.checked_add((bytes[*cursor] - b'0') as usize))
                    .ok_or(ParseFormulaError)?;
                *cursor += 1;
            }
            Ok((*cursor > start).then_some(value))
        };
        while cursor < bytes.len() {
            let bracketed = bytes[cursor] == b'[';
            let mut mass_number = None;
            if bracketed {
                cursor += 1;
                let value = number(&mut cursor)?.ok_or(ParseFormulaError)?;
                mass_number = Some(
                    u16::try_from(value)
                        .ok()
                        .filter(|&value| value > 0)
                        .ok_or(ParseFormulaError)?,
                );
            }
            let start = cursor;
            if cursor >= bytes.len() || !bytes[cursor].is_ascii_uppercase() {
                return Err(ParseFormulaError);
            }
            cursor += 1;
            if cursor < bytes.len() && bytes[cursor].is_ascii_lowercase() {
                cursor += 1;
            }
            // Only ASCII bytes have been consumed, so these are UTF-8 boundaries.
            let atomic_number = (&s[start..cursor])
                .atomic_number()
                .ok_or(ParseFormulaError)?;
            if bracketed {
                if bytes.get(cursor) != Some(&b']') {
                    return Err(ParseFormulaError);
                }
                cursor += 1;
            }
            let count = match number(&mut cursor)? {
                None => 1,
                Some(0) => return Err(ParseFormulaError),
                Some(count) => count,
            };
            formula
                .try_add(
                    Nuclide {
                        atomic_number,
                        mass_number,
                    },
                    count,
                )
                .ok_or(ParseFormulaError)?;
        }
        Ok(formula)
    }
}

#[derive(Debug, Clone, Default)]
pub struct IsotopicPattern {
    pub buckets: BTreeMap<usize, (f64, f64)>,
}

impl IsotopicPattern {
    pub fn new(abundances: &[f64], masses: &[f64]) -> Self {
        let mut buckets = BTreeMap::new();
        for (&intensity, &mass) in abundances.iter().zip(masses.iter()) {
            let mass_index = (PRECISION * mass).round() as usize;
            match buckets.entry(mass_index) {
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    let bucket: &mut (f64, f64) = entry.get_mut();
                    let mass_sum = mass * intensity + bucket.0 * bucket.1;
                    let intensity_sum = intensity + bucket.1;
                    bucket.0 = mass_sum / intensity_sum;
                    bucket.1 += intensity;
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert((mass, intensity));
                }
            }
        }
        IsotopicPattern { buckets }
    }

    pub fn to_vec(&self) -> Vec<(f64, f64)> {
        let mut vec = self.buckets.values().cloned().collect::<Vec<_>>();
        vec.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        vec
    }

    /// Merge two isotopic patterns into one.
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::IsotopicPattern;
    /// let mut pattern = IsotopicPattern::new(&vec![0.5, 0.5], &vec![1.0, 2.0]);
    /// let other = IsotopicPattern::new(&vec![0.5, 0.5], &vec![3.0, 4.0]);
    /// pattern.add(&other);
    /// // The two patterns share no mass bucket, so merging keeps all four.
    /// assert_eq!(pattern.buckets.len(), 4);
    ///
    /// // A shared bucket keeps one entry, and its abundances add.
    /// let mut pattern = IsotopicPattern::new(&vec![0.5], &vec![1.0]);
    /// pattern.add(&IsotopicPattern::new(&vec![0.25], &vec![1.0]));
    /// assert_eq!(pattern.buckets.len(), 1);
    /// assert!((pattern.buckets.values().next().unwrap().1 - 0.75).abs() < 1e-12);
    /// ```
    pub fn add(&mut self, other: &IsotopicPattern) {
        for (mass_index, &(mass, abundance)) in other.buckets.iter() {
            let bucket = self.buckets.entry(*mass_index).or_insert((mass, 0.0));
            let new_abundance = bucket.1 + abundance;
            bucket.0 = (bucket.0 * bucket.1 + mass * abundance) / new_abundance;
            bucket.1 = new_abundance;
        }
    }

    /// Add a single entry to the isotopic pattern, this will merge two buckets if they have the
    /// same mass
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::IsotopicPattern; let mut pattern = IsotopicPattern::new(&vec![0.5, 0.5], &vec![1.0, 2.0]);
    /// pattern.add_entry(1.0, 0.5);
    /// assert_eq!(pattern.buckets.len(), 2);
    /// ```
    ///
    ///
    pub fn add_entry(&mut self, mass: f64, abundance: f64) {
        let mass_index = (mass * PRECISION).round() as usize;
        let bucket = self.buckets.entry(mass_index).or_insert((mass, 0.0));
        let new_abundance = bucket.1 + abundance;
        bucket.0 = (bucket.0 * bucket.1 + mass * abundance) / new_abundance;
        bucket.1 = new_abundance;
    }

    pub fn normalize(&mut self) {
        let total_abundance: f64 = self.buckets.values().map(|&(_, a)| a).sum();
        for bucket in self.buckets.values_mut() {
            bucket.1 /= total_abundance;
        }
    }

    pub fn normalize_to_highest(&mut self) {
        let max_abundance: f64 = self
            .buckets
            .values()
            .map(|&(_, a)| a)
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        for bucket in self.buckets.values_mut() {
            bucket.1 /= max_abundance;
        }
    }

    pub fn len(&self) -> usize {
        self.buckets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buckets.is_empty()
    }

    pub fn shift(&mut self, shift: f64) {
        let mut new_buckets = BTreeMap::new();
        for bucket in self.buckets.values_mut() {
            let mass = bucket.0 + shift;
            let mass_index = (PRECISION * mass).round() as usize;
            new_buckets.entry(mass_index).or_insert((mass, 0.0)).1 += bucket.1;
        }
        self.buckets = new_buckets;
    }
}

#[derive(Debug, Clone)]
pub struct Isotope {
    pub mass: f64,
    pub abundance: f64,
}

impl Isotope {
    pub const fn new(mass: f64, abundance: f64) -> Isotope {
        Isotope { mass, abundance }
    }
}

impl From<[f64; 2]> for Isotope {
    fn from(isotope: [f64; 2]) -> Self {
        Isotope {
            mass: isotope[0],
            abundance: isotope[1],
        }
    }
}

impl MolecularFormula {
    /// A formula of unlabelled atoms, counted by atomic number.
    pub fn new(elements: BTreeMap<u8, usize>) -> Self {
        Self {
            elements,
            labels: BTreeMap::new(),
        }
    }

    /// The atoms of `molecule`, a written isotope counted as that nuclide.
    ///
    /// A wildcard's isotope field is a fragment label rather than a mass
    /// number, and is left out.
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::MolecularFormula;
    /// use oxidane::prelude::*;
    /// let methanol_d4 = MolecularGraph::from_smiles_single("[2H]C([2H])([2H])O[2H]").unwrap();
    /// let formula = MolecularFormula::from_molecule(&methanol_d4);
    /// assert_eq!(formula.to_string(), "C[2H]4O");
    /// assert_eq!(formula.elements()[&1], 4);
    /// assert_ne!(formula, "CH4O".parse().unwrap());
    /// assert_eq!(formula.unlabelled(), "CH4O".parse().unwrap());
    /// ```
    pub fn from_molecule<T: Molecule>(molecule: &T) -> MolecularFormula {
        // Counted in a flat array first: a map insert per atom was most of
        // the cost of a formula.
        let mut counts = [0usize; 256];
        for &atomic_number in molecule.atomic_numbers() {
            counts[atomic_number as usize] += 1;
        }
        let elements = counts
            .iter()
            .enumerate()
            .filter(|&(_, &count)| count > 0)
            .map(|(atomic_number, &count)| (atomic_number as u8, count))
            .collect();
        let mut formula = MolecularFormula::new(elements);
        if let Some(isotopes) = molecule.isotopes() {
            for (&atomic_number, &mass_number) in molecule.atomic_numbers().iter().zip(isotopes) {
                if mass_number != 0 && atomic_number != crate::atom::WILDCARD_ATOMIC_NUMBER {
                    *formula
                        .labels
                        .entry((atomic_number, mass_number))
                        .or_insert(0) += 1;
                }
            }
        }
        formula
    }

    /// How many atoms of each element, by atomic number, labelled or not.
    pub fn elements(&self) -> &BTreeMap<u8, usize> {
        &self.elements
    }

    /// How many atoms of each nuclide, in [`Nuclide`] order. An element's
    /// unlabelled atoms come as the nuclide with no mass number, and only
    /// when there are some.
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::{MolecularFormula, Nuclide};
    /// let formula: MolecularFormula = "C[13C]H6O".parse().unwrap();
    /// let carbon = |mass_number| Nuclide { atomic_number: 6, mass_number };
    /// let carbons: Vec<_> = formula
    ///     .nuclides()
    ///     .filter(|(nuclide, _)| nuclide.atomic_number == 6)
    ///     .collect();
    /// assert_eq!(carbons, [(carbon(None), 1), (carbon(Some(13)), 1)]);
    /// ```
    pub fn nuclides(&self) -> impl Iterator<Item = (Nuclide, usize)> + '_ {
        self.elements.keys().flat_map(move |&atomic_number| {
            let unlabelled = self.unlabelled_count(atomic_number);
            (unlabelled > 0)
                .then_some((
                    Nuclide {
                        atomic_number,
                        mass_number: None,
                    },
                    unlabelled,
                ))
                .into_iter()
                .chain(
                    self.labels_of(atomic_number)
                        .map(move |(&(_, mass_number), &count)| {
                            (
                                Nuclide {
                                    atomic_number,
                                    mass_number: Some(mass_number),
                                },
                                count,
                            )
                        }),
                )
        })
    }

    /// Whether any atom is a named isotope.
    pub fn is_labelled(&self) -> bool {
        !self.labels.is_empty()
    }

    /// The same atoms with every label dropped: the formula of the
    /// unlabelled compound.
    pub fn unlabelled(&self) -> MolecularFormula {
        MolecularFormula::new(self.elements.clone())
    }

    /// Adds `count` atoms of `nuclide`.
    ///
    /// # Panics
    ///
    /// If a count overflows `usize`.
    pub fn add(&mut self, nuclide: Nuclide, count: usize) {
        self.try_add(nuclide, count)
            .expect("atom count overflows usize");
    }

    fn try_add(&mut self, nuclide: Nuclide, count: usize) -> Option<()> {
        if count == 0 {
            return Some(());
        }
        let total = self.elements.entry(nuclide.atomic_number).or_insert(0);
        *total = total.checked_add(count)?;
        if let Some(mass_number) = nuclide.mass_number {
            let total = self
                .labels
                .entry((nuclide.atomic_number, mass_number))
                .or_insert(0);
            *total = total.checked_add(count)?;
        }
        Some(())
    }

    /// The labels on atoms of one element, lightest first.
    fn labels_of(
        &self,
        atomic_number: u8,
    ) -> std::collections::btree_map::Range<'_, (u8, u16), usize> {
        self.labels
            .range((atomic_number, 0)..=(atomic_number, u16::MAX))
    }

    /// How many atoms of an element are not a named isotope.
    fn unlabelled_count(&self, atomic_number: u8) -> usize {
        let total = self.elements.get(&atomic_number).copied().unwrap_or(0);
        if self.labels.is_empty() {
            return total;
        }
        let labelled: usize = self.labels_of(atomic_number).map(|(_, &count)| count).sum();
        total - labelled
    }

    /// Merges two molecular formulas.
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::MolecularFormula;
    /// let water = "H2O".parse::<MolecularFormula>().unwrap();
    /// let methane = "CH4".parse::<MolecularFormula>().unwrap();
    /// let mut water_methane = water.clone();
    /// water_methane.merge(&methane);
    /// assert_eq!(water_methane, "CH4H2O".parse::<MolecularFormula>().unwrap());
    /// assert_eq!(water, "H2O".parse::<MolecularFormula>().unwrap());
    /// assert_eq!(methane, "CH4".parse::<MolecularFormula>().unwrap());
    /// assert_eq!(water_methane, "CH4H2O".parse::<MolecularFormula>().unwrap());
    ///
    /// ```
    pub fn merge(&mut self, other: &MolecularFormula) {
        for (atom, count) in &other.elements {
            *self.elements.entry(*atom).or_insert(0) += count;
        }
        for (label, count) in &other.labels {
            *self.labels.entry(*label).or_insert(0) += count;
        }
    }

    /// Combines two molecular formulas.
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::MolecularFormula;
    /// let water = "H2O".parse::<MolecularFormula>().unwrap();
    /// let methane = "CH4".parse::<MolecularFormula>().unwrap();
    /// let water_methane = water.combine(&methane);
    /// assert_eq!(water_methane, "CH4H2O".parse::<MolecularFormula>().unwrap());
    /// ```
    pub fn combine(&self, other: &MolecularFormula) -> Self {
        let mut combined = self.clone();
        combined.merge(other);
        combined
    }

    /// The total mass: an element's unlabelled atoms at `natural` of it, its
    /// labelled ones at their exact masses. A wildcard weighs nothing; an
    /// element or label with no tabulated mass makes it NaN.
    fn masses(&self, natural: fn(u8) -> Option<f64>) -> f64 {
        let mass_of = |atomic_number: u8, mass_number: Option<u16>| {
            if atomic_number == crate::atom::WILDCARD_ATOMIC_NUMBER {
                return 0.0;
            }
            match mass_number {
                None => natural(atomic_number),
                Some(mass_number) => crate::atom::isotope_mass(atomic_number, mass_number),
            }
            .unwrap_or(f64::NAN)
        };
        if self.labels.is_empty() {
            return self
                .elements
                .iter()
                .map(|(&atomic_number, &count)| mass_of(atomic_number, None) * count as f64)
                .sum();
        }
        self.nuclides()
            .map(|(nuclide, count)| {
                mass_of(nuclide.atomic_number, nuclide.mass_number) * count as f64
            })
            .sum()
    }

    /// Calculates the monoisotopic mass of the molecular formula: each
    /// unlabelled atom at its element's most abundant isotope, each labelled
    /// one at its own.
    ///
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::MolecularFormula;
    /// let water = "H2O".parse::<MolecularFormula>().unwrap();
    /// let methane = "CH4".parse::<MolecularFormula>().unwrap();
    /// println!("{:?}", water);
    /// assert_eq!(water.monoisotopic_mass(), 18.01056468403);
    /// assert_eq!(methane.monoisotopic_mass(), 16.03130012892);
    ///
    /// ```
    pub fn monoisotopic_mass(&self) -> f64 {
        self.masses(|atom| atom.monoisotopic_mass())
    }

    /// Calculates the molecular mass of the molecular formula: each
    /// unlabelled atom at its element's standard atomic weight (for americium
    /// and heavier, the mass of the longest-lived nuclide), each labelled one
    /// at its exact mass.
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::MolecularFormula;
    /// let water = "H2O".parse::<MolecularFormula>().unwrap();
    /// let methane = "CH4".parse::<MolecularFormula>().unwrap();
    /// assert_eq!(water.molecular_mass().round(), 18.0);
    /// assert_eq!(methane.molecular_mass().round(), 16.0);
    /// ```
    pub fn molecular_mass(&self) -> f64 {
        self.masses(crate::atom::atomic_weight)
    }

    /// Calculates the isotopic pattern of the molecular formula.
    ///
    /// Returns `max_mass_difference * resolution` `(mass, abundance)` pairs,
    /// one per bin of `1 / resolution` daltons, starting at the mass of the
    /// lightest isotope of every atom rounded to whole daltons, with the
    /// abundances normalized to sum to one over that window. For most
    /// organic formulas that is the monoisotopic mass; for an element whose
    /// most abundant isotope is not its lightest -- selenium, iron, tin --
    /// it starts below, where the lighter isotopes are.
    ///
    /// # Arguments
    /// * `max_mass_difference` - The maximum mass difference between the monoisotopic peak and the
    ///   last peak in the isotopic pattern to be calculated.
    /// * `resolution` - Bins per dalton.
    /// # Examples
    /// ```
    /// use oxidane::molecular_formula::MolecularFormula;
    /// let water = "H2O".parse::<MolecularFormula>().unwrap();
    /// let isotopic_pattern_h2o = water.isotopic_pattern(3,1);
    ///
    /// println!("{:?}", isotopic_pattern_h2o);
    /// println!("{:?}", water);
    /// assert!(isotopic_pattern_h2o.len() == 3);
    ///
    /// let methane = "CH4".parse::<MolecularFormula>().unwrap();
    /// let isotopic_pattern_methane = methane.isotopic_pattern(3,1);
    /// println!("{:?}", isotopic_pattern_methane);
    /// assert!(isotopic_pattern_methane.len() == 3);
    /// ```
    pub fn isotopic_pattern(
        &self,
        max_mass_difference: usize,
        resolution: usize,
    ) -> Vec<(f64, f64)> {
        let resolution_f64 = resolution as f64;
        let bin = |mass: f64| (mass * resolution_f64).round() as usize;
        // Each element's isotopes as offsets from its lightest one, so every
        // offset is non-negative: a combination already past the window's
        // end stays past it whatever is added, and can be dropped. That keeps
        // every distribution below no longer than the window.
        //
        // Only the offsets are rounded to bins. The base -- every atom its
        // lightest isotope -- is binned from its exact mass: rounding each
        // atom's mass first would let the mass defects of thousands of atoms
        // add up to whole daltons and shift the pattern out of the window.
        let mut lightest_mass = 0.0;
        let mut elements = Vec::new();
        for (nuclide, count) in self.nuclides() {
            let atomic_number = nuclide.atomic_number;
            // A label is one mass, not a distribution.
            if let Some(mass_number) = nuclide.mass_number {
                let Some(mass) = crate::atom::isotope_mass(atomic_number, mass_number)
                    .filter(|&mass| mass > 0.0)
                else {
                    continue;
                };
                lightest_mass += mass * count as f64;
                elements.push((vec![(0, 1.0)], count));
                continue;
            }
            let mut isotopes: Vec<(f64, f64)> = atomic_number
                .isotopes()
                .map(|isotopes| {
                    isotopes
                        .map(|isotope| (isotope.mass, isotope.abundance))
                        .collect()
                })
                .unwrap_or_default();
            // An element with no natural isotopes -- technetium, the
            // actinides past uranium -- is its conventional nuclide.
            if isotopes.is_empty() {
                let Some(mass) = atomic_number.monoisotopic_mass().filter(|&mass| mass > 0.0)
                else {
                    continue;
                };
                isotopes.push((mass, 1.0));
            }
            let Some(lightest) = isotopes
                .iter()
                .map(|&(mass, _)| mass)
                .min_by(f64::total_cmp)
            else {
                continue;
            };
            lightest_mass += lightest * count as f64;
            let offsets: Vec<(usize, f64)> = isotopes
                .iter()
                .map(|&(mass, abundance)| (bin(mass - lightest), abundance))
                .collect();
            elements.push((offsets, count));
        }
        let lightest_total = bin(lightest_mass);
        // The window to report, in mass bins. Starting at the monoisotopic
        // mass, which for selenium is its most abundant isotope, cut off the
        // 74 to 78 that make up two fifths of it.
        let window_start = (lightest_mass.round() as usize) * resolution;
        let window_end = window_start + max_mass_difference * resolution;
        let length = window_end.saturating_sub(lightest_total);

        let mut total = vec![0.0; length.min(1)];
        if let Some(first) = total.first_mut() {
            *first = 1.0;
        }
        for (offsets, count) in elements {
            let mut single = Vec::new();
            for (offset, abundance) in offsets {
                if offset < length {
                    if single.len() <= offset {
                        single.resize(offset + 1, 0.0);
                    }
                    single[offset] += abundance;
                }
            }
            total = convolve(&total, &power(single, count, length), length);
        }

        let mut result = Vec::with_capacity(window_end - window_start);
        let mut sum = 0.0;
        for index in window_start..window_end {
            let abundance = index
                .checked_sub(lightest_total)
                .and_then(|offset| total.get(offset))
                .copied()
                .unwrap_or(0.0);
            result.push((index as f64 / resolution_f64, abundance));
            sum += abundance;
        }
        // Normalize so the window sums to 1.
        if sum > 0.0 {
            for (_, abundance) in result.iter_mut() {
                *abundance /= sum;
            }
        }
        result
    }
}

/// `left * right` as polynomials, keeping the first `length` coefficients.
///
/// Each nonzero coefficient of the shorter factor adds a scaled copy of the
/// other one, an `axpy` the force fields' lanes vectorize (see
/// [`lanes::dispatch`]); isotope distributions are short and mostly dense
/// once raised to a power, so this beats an FFT at every size the window
/// allows, and has no FFT round-off floor under the small peaks.
fn convolve(left: &[f64], right: &[f64], length: usize) -> Vec<f64> {
    let length = length.min((left.len() + right.len()).saturating_sub(1));
    let (short, long) = if left.len() <= right.len() {
        (left, right)
    } else {
        (right, left)
    };
    let mut out = vec![0.0; length];
    for (shift, &scale) in short.iter().enumerate().take(length) {
        if scale != 0.0 {
            let span = (length - shift).min(long.len());
            lanes::dispatch(Axpy {
                scale,
                x: &long[..span],
                y: &mut out[shift..shift + span],
            });
        }
    }
    out
}

/// `base` raised to `exponent` by repeated squaring, truncated to `length`.
fn power(base: Vec<f64>, mut exponent: usize, length: usize) -> Vec<f64> {
    let mut result = vec![1.0];
    let mut square = base;
    while exponent > 0 {
        if exponent & 1 == 1 {
            result = convolve(&result, &square, length);
        }
        exponent >>= 1;
        if exponent > 0 {
            square = convolve(&square, &square, length);
        }
    }
    result
}

/// `y += scale * x`.
struct Axpy<'a> {
    scale: f64,
    x: &'a [f64],
    y: &'a mut [f64],
}

impl LanesOp for Axpy<'_> {
    type Output = ();

    #[inline(always)]
    fn run<L: Lanes>(self, lanes: L) {
        let Axpy { scale, x, y } = self;
        let factor = lanes.splat(scale);
        let (x_chunks, x_tail) = x.as_chunks::<LANES>();
        let (y_chunks, y_tail) = y.as_chunks_mut::<LANES>();
        for (x, y) in x_chunks.iter().zip(y_chunks) {
            *y = lanes.to_array(lanes.load_array(*y) + factor * lanes.load_array(*x));
        }
        for (x, y) in x_tail.iter().zip(y_tail) {
            *y += scale * x;
        }
    }
}

#[cfg(test)]
mod isotope_tests {
    use super::*;

    fn assert_pattern(formula: &str, window: usize, first_mass: f64, expected: &[f64]) {
        let pattern = formula
            .parse::<MolecularFormula>()
            .unwrap()
            .isotopic_pattern(window, 1);
        assert_eq!(pattern.len(), expected.len());
        for (index, (&(mass, abundance), &reference)) in pattern.iter().zip(expected).enumerate() {
            assert_eq!(mass, first_mass + index as f64);
            assert!(
                (abundance - reference).abs() < 1e-12,
                "{formula} +{index}: {abundance} vs {reference}"
            );
        }
    }

    /// References from a separate model: the distribution over extra
    /// neutrons, from the same isotope table, with integer offsets.
    #[test]
    fn dichloromethane_has_the_chlorine_triplet() {
        assert_pattern(
            "CH2Cl2",
            5,
            84.0,
            &[
                0.5680505538965057,
                0.006274547101542067,
                0.3635057878877905,
                0.004015180169481112,
                0.05815393094468063,
            ],
        );
    }

    /// Insulin's mass defect is three daltons: binning each atom's mass
    /// before adding them up would label every peak three daltons light.
    #[test]
    fn insulin_peaks_three_daltons_above_the_monoisotopic_mass() {
        assert_pattern(
            "C254H377N65O75S6",
            6,
            5730.0,
            &[
                0.03826547851774699,
                0.11877459790773397,
                0.19991337185087416,
                0.23899653385760822,
                0.22575488321030582,
                0.17829513465573082,
            ],
        );
    }

    #[test]
    fn a_window_past_the_heaviest_mass_is_padded_with_zeros() {
        let pattern = "H2"
            .parse::<MolecularFormula>()
            .unwrap()
            .isotopic_pattern(10, 1);
        assert_eq!(pattern.len(), 10);
        assert!(pattern[5..].iter().all(|&(_, abundance)| abundance == 0.0));
        assert!((pattern.iter().map(|p| p.1).sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn convolve_truncates_and_power_matches_repeated_products() {
        assert_eq!(
            convolve(&[1.0, 2.0], &[3.0, 4.0, 5.0], 3),
            vec![3.0, 10.0, 13.0]
        );
        assert_eq!(
            convolve(&[1.0, 2.0], &[3.0, 4.0, 5.0], 10),
            vec![3.0, 10.0, 13.0, 10.0]
        );
        let base = vec![
            0.5, 0.25, 0.25, 0.0, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125,
        ];
        let mut product = vec![1.0];
        for _ in 0..7 {
            product = convolve(&product, &base, 20);
        }
        let powered = power(base, 7, 20);
        assert_eq!(product.len(), powered.len());
        for (a, b) in product.iter().zip(&powered) {
            assert!((a - b).abs() < 1e-15);
        }
    }
}

#[cfg(test)]
mod nuclide_tests {
    use super::*;
    use crate::molecule::base::MoleculeCore;
    use crate::prelude::*;

    fn formula(text: &str) -> MolecularFormula {
        text.parse().unwrap()
    }

    #[test]
    fn labels_are_written_after_their_element_and_read_back() {
        for (written, expected) in [
            ("CH[2H]3O", "CH[2H]3O"),
            ("[2H]3COH", "CH[2H]3O"),
            ("C[13C]H6O", "C[13C]H6O"),
            ("[13C]2H6O", "[13C]2H6O"),
            ("[18O]H2", "H2[18O]"),
            ("H[3H]O", "H[3H]O"),
            ("[37Cl]Cl[35Cl]", "Cl[35Cl][37Cl]"),
        ] {
            let parsed = formula(written);
            assert_eq!(parsed.to_string(), expected, "{written}");
            assert_eq!(formula(expected), parsed, "{written}");
        }
        // Carbon leads in Hill order even when every carbon is labelled.
        assert_eq!(formula("Br[13C]H3").to_string(), "[13C]H3Br");
    }

    #[test]
    fn malformed_labels_are_refused() {
        for text in [
            "[0C]", "[C]", "[13C", "[13]C", "[70000C]", "[13Xx]", "[13C]0", "[2H",
        ] {
            assert!(text.parse::<MolecularFormula>().is_err(), "{text}");
        }
    }

    #[test]
    fn labels_count_towards_their_element() {
        let labelled = formula("C[13C]H5[2H]O");
        assert_eq!(labelled.elements()[&6], 2);
        assert_eq!(labelled.elements()[&1], 6);
        assert!(labelled.is_labelled());
        assert_eq!(labelled.unlabelled(), formula("C2H6O"));
        assert_ne!(labelled, formula("C2H6O"));
        let hydrogens: Vec<_> = labelled
            .nuclides()
            .filter(|(nuclide, _)| nuclide.atomic_number == 1)
            .collect();
        let hydrogen = |mass_number| Nuclide {
            atomic_number: 1,
            mass_number,
        };
        assert_eq!(hydrogens, [(hydrogen(None), 5), (hydrogen(Some(2)), 1)]);
        let mut merged = formula("[2H]2O");
        merged.merge(&formula("H2O"));
        assert_eq!(merged, formula("H2[2H]2O2"));
    }

    /// The formula's masses are the molecule's, label by label.
    #[test]
    fn masses_match_the_molecule() {
        for smiles in [
            "[2H]C([2H])([2H])O",
            "[13CH3]CO",
            "[3H]O",
            "[18F]CCO",
            "[14CH4]",
            "[2H]O[2H]",
            "*CC",
            "[1*]CC",
        ] {
            let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
            let formula = MolecularFormula::from_molecule(&molecule);
            let expected = molecule.monoisotopic_mass();
            assert!(
                (formula.monoisotopic_mass() - expected).abs() < 1e-9,
                "{smiles}: {} vs {expected}",
                formula.monoisotopic_mass(),
            );
        }
        // A wildcard's isotope field is a label, not a nuclide.
        let fragment = MolecularGraph::from_smiles_single("[1*]C").unwrap();
        assert!(!MolecularFormula::from_molecule(&fragment).is_labelled());
        // A label with no tabulated mass has no mass.
        assert!(formula("[250C]H4").monoisotopic_mass().is_nan());
        // The average mass uses a label's exact mass.
        let heavy_water = formula("[2H]2O");
        let oxygen = formula("O").molecular_mass();
        assert!((heavy_water.molecular_mass() - oxygen - 2.0 * 2.01410177812).abs() < 1e-9);
    }

    /// A label is one mass: the pattern of ethanol with one carbon-13 is that
    /// of the rest of it, thirteen daltons up.
    #[test]
    fn a_label_shifts_the_pattern_without_spreading_it() {
        let rest = formula("CH6O").isotopic_pattern(4, 1);
        let labelled = formula("C[13C]H6O").isotopic_pattern(4, 1);
        assert_eq!(rest.len(), labelled.len());
        for (&(mass, abundance), &(labelled_mass, labelled_abundance)) in rest.iter().zip(&labelled)
        {
            assert_eq!(labelled_mass, mass + 13.0);
            assert!((abundance - labelled_abundance).abs() < 1e-12);
        }
        let pattern = formula("[13C]").isotopic_pattern(3, 1);
        assert_eq!(pattern, [(13.0, 1.0), (14.0, 0.0), (15.0, 0.0)]);
    }
}
