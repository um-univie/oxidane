//! Reading a tautomer key back into a structure.
//!
//! A key ([`crate::molecule::tautomer::tautomer_key`]) is the canonical SMILES of
//! the erased skeleton, one field per tautomeric group naming its endpoints by the
//! orbit of their canonical position, and the totals the component conserves.
//! The positions of the mobile hydrogens, the charges and the bond orders inside
//! the groups are not in the key, because they are exactly what differs between
//! tautomers. Reading a key therefore means finding any structure that puts the
//! totals back on the endpoints and satisfies every valence, and then normalizing
//! it ([`crate::molecule::tautomer::normalize`]).
//!
//! The reader returns a structure only after checking that its key is the key it
//! was given, so it either answers correctly or reports that it found no
//! structure. Placing the totals is a search over hydrogen, charge and radical
//! placements on the candidate endpoints; for each placement the bond orders
//! inside the groups are an f-factor problem, solved exactly by
//! [`crate::molecule::matching::degree_constrained_subgraph`].

use crate::graph_algorithms::mol_canonization::Canonizer;
use crate::io::SmilesParseOptions;
use crate::molecule::base::charge_valency_shift;
use crate::molecule::bond::BondOrder;
use crate::molecule::experimental::MoleculeExperimental;
use crate::molecule::matching::degree_constrained_subgraph;
use crate::molecule::tautomer::{TautomerRules, normalize, tautomer_key, tautomer_key_from_smiles};
use crate::prelude::*;
use chemistry_consts::ElementProperties;

/// Work [`structure_from_tautomer_key`] spends on one key before it gives up, in
/// the unit of [`structure_from_tautomer_key_within`].
///
/// It reads the keys of 99.3 % of 100,000 random PubChem compounds, 99 % of those
/// with less than a hundredth of the work.
pub const DEFAULT_KEY_WORK: usize = 32_000_000;

/// Cost of computing the key of a candidate structure relative to that of
/// looking at one charge placement.
const KEY_WORK: usize = 100;

/// The work left for one key.
struct Budget(usize);

impl Budget {
    /// Takes `work` from the budget; `false` once it is used up.
    fn spend(&mut self, work: usize) -> bool {
        let enough = self.0 >= work;
        self.0 = self.0.saturating_sub(work);
        enough
    }

    fn is_spent(&self) -> bool {
        self.0 == 0
    }
}

/// Why a tautomer key could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum KeyReadError {
    /// No reading of the string gave a structure with this key.
    NoStructure,
    /// The work allowed was used up before the search was finished, so the key
    /// may still have a structure.
    WorkLimit,
}

impl std::fmt::Display for KeyReadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::NoStructure => "no structure with this tautomer key was found",
            Self::WorkLimit => "the work allowed for reading this tautomer key was used up",
        })
    }
}

impl std::error::Error for KeyReadError {}

/// A structure whose tautomer key is `key`: the normalized tautomer where
/// normalization gives one, otherwise another member of the class.
///
/// The rules are read from the key's prefix. A key of several components
/// written under rules that key them separately is read component by component;
/// [`tautomer_key_from_smiles`] of the structure's SMILES gives that key back,
/// while [`tautomer_key`] of the combined graph treats it as one component.
///
/// ```
/// use oxidane::prelude::*;
/// use oxidane::molecule::tautomer::{tautomer_key, TautomerRules};
/// use oxidane::molecule::tautomer_key_reader::structure_from_tautomer_key;
///
/// let rules = TautomerRules::new();
/// let pyridone = MolecularGraph::from_smiles_single("O=c1cccc[nH]1").unwrap();
/// let key = tautomer_key(&pyridone, &rules);
/// let read = structure_from_tautomer_key(&key).unwrap();
/// assert_eq!(tautomer_key(&read, &rules), key);
/// ```
///
/// # Errors
///
/// [`KeyReadError::NoStructure`] when no structure with this key was found, and
/// [`KeyReadError::WorkLimit`] when [`DEFAULT_KEY_WORK`] was used up first. Most
/// keys are read within milliseconds, but one that uses up the default can take
/// from several seconds to a few minutes.
pub fn structure_from_tautomer_key(key: &str) -> Result<MolecularGraph, KeyReadError> {
    structure_from_tautomer_key_within(key, DEFAULT_KEY_WORK)
}

/// [`structure_from_tautomer_key`] with a bound on the work spent, for keys from
/// untrusted input or where a quick answer matters more than a complete search.
///
/// Work is counted in atoms handled: a charge placement and a bond assignment
/// each cost the number of atoms of the structure, and computing the key of a
/// candidate costs a hundred times that. The count does not depend on the
/// machine, so neither does the answer.
///
/// ```
/// use oxidane::molecule::tautomer_key_reader::{
///     KeyReadError, structure_from_tautomer_key_within,
/// };
///
/// let key = "[O][C]1[CH][CH][CH][CH][N]1/0,6/1:0";
/// assert_eq!(
///     structure_from_tautomer_key_within(key, 10).unwrap_err(),
///     KeyReadError::WorkLimit,
/// );
/// ```
///
/// # Errors
///
/// As for [`structure_from_tautomer_key`].
pub fn structure_from_tautomer_key_within(
    key: &str,
    max_work: usize,
) -> Result<MolecularGraph, KeyReadError> {
    let mut budget = Budget(max_work);
    read_key(key, &mut budget).ok_or(if budget.is_spent() {
        KeyReadError::WorkLimit
    } else {
        KeyReadError::NoStructure
    })
}

fn read_key(key: &str, budget: &mut Budget) -> Option<MolecularGraph> {
    for (rules, body) in readings_of_prefix(key) {
        // Under rules that key each component on its own, the components are
        // read one at a time: the search space of a mixture is the product of
        // theirs, and the parts are independent.
        if !rules.whole_record && body.contains('.') {
            let mut parts = Vec::new();
            for part in key.split('.') {
                match read_key(part, budget) {
                    Some(molecule) => parts.push(molecule),
                    None => {
                        parts.clear();
                        break;
                    }
                }
            }
            if !parts.is_empty() {
                let smiles: Vec<String> = parts.iter().map(|part| part.to_smiles()).collect();
                if tautomer_key_from_smiles(&smiles.join("."), &rules).is_ok_and(|read| read == key)
                {
                    let references: Vec<&MolecularGraph> = parts.iter().collect();
                    return Some(MolecularGraph::combine(&references));
                }
            }
        }
        if let Some(molecule) = read_body(&rules, body, key, budget) {
            return Some(molecule);
        }
    }
    None
}

/// The rules a key can have been written under, with the rest of the key. A
/// SMILES may itself begin like a prefix (`c/C=C`), so the unprefixed reading
/// is always offered as well.
fn readings_of_prefix(key: &str) -> Vec<(TautomerRules, &str)> {
    let mut readings = Vec::new();
    if let Some(slash) = key.find('/') {
        let prefix = &key[..slash];
        let valid = !prefix.is_empty()
            && prefix.len() <= 2
            && prefix.chars().enumerate().all(|(index, c)| match c {
                'c' => index == 0,
                'p' | 'i' | 'h' => index + 1 == prefix.len(),
                _ => false,
            });
        if valid {
            let last = prefix.chars().last();
            let defaults = TautomerRules::default();
            let rules = TautomerRules {
                carbon_endpoints: prefix.starts_with('c'),
                charge_reduced: last == Some('p'),
                whole_record: !matches!(last, Some('i' | 'h')) && defaults.whole_record,
                ionizable_endpoints: match last {
                    Some('i') => true,
                    Some('h') => false,
                    _ => defaults.ionizable_endpoints,
                },
                ..defaults
            };
            readings.push((rules, &key[slash + 1..]));
        }
    }
    readings.push((TautomerRules::default(), key));
    readings
}

/// Totals as written: mobile hydrogens, charge and unpaired electrons, or for
/// charge-reduced keys hydrogens minus charge and unpaired electrons.
#[derive(Debug, Clone, Copy)]
enum WrittenTotals {
    Full {
        hydrogens: u32,
        charge: i32,
        radicals: u32,
    },
    Reduced {
        difference: i64,
        radicals: u32,
    },
}

fn parse_totals(field: &str, reduced: bool) -> Option<WrittenTotals> {
    let parts: Vec<&str> = field.split(':').collect();
    if reduced {
        let difference = parts.first()?.parse().ok()?;
        let radicals = parts.get(1).map_or(Some(0), |r| r.parse().ok())?;
        (parts.len() <= 2).then_some(WrittenTotals::Reduced {
            difference,
            radicals,
        })
    } else {
        let hydrogens = parts.first()?.parse().ok()?;
        let charge = parts.get(1)?.parse().ok()?;
        let radicals = parts.get(2).map_or(Some(0), |r| r.parse().ok())?;
        (parts.len() <= 3).then_some(WrittenTotals::Full {
            hydrogens,
            charge,
            radicals,
        })
    }
}

fn parse_group_field(field: &str) -> Option<Vec<usize>> {
    if field.is_empty() {
        return None;
    }
    field.split(',').map(|name| name.parse().ok()).collect()
}

/// Every split of `body` into skeleton SMILES, group fields and totals that the
/// field syntax allows, with no groups first.
/// A reading of a key body: skeleton SMILES, group fields, totals.
type FieldReading<'a> = (&'a str, Vec<Vec<usize>>, Option<WrittenTotals>);

fn readings_of_fields(body: &str, reduced: bool) -> Vec<FieldReading<'_>> {
    let mut readings = vec![(body, Vec::new(), None)];
    let segments: Vec<&str> = body.split('/').collect();
    let Some(&last) = segments.last() else {
        return readings;
    };
    let Some(totals) = parse_totals(last, reduced) else {
        return readings;
    };
    let mut fields = Vec::new();
    for end in (1..segments.len()).rev() {
        // `segments[end..]` without the totals are group fields.
        if end < segments.len() - 1 {
            match parse_group_field(segments[end]) {
                Some(field) => fields.insert(0, field),
                None => break,
            }
        }
        if !fields.is_empty() {
            let skeleton_end: usize =
                segments[..end].iter().map(|s| s.len() + 1).sum::<usize>() - 1;
            readings.push((&body[..skeleton_end], fields.clone(), Some(totals)));
        }
    }
    readings
}

fn read_body(
    rules: &TautomerRules,
    body: &str,
    key: &str,
    budget: &mut Budget,
) -> Option<MolecularGraph> {
    for (skeleton, fields, totals) in readings_of_fields(body, rules.charge_reduced) {
        let Some(totals) = totals else {
            if let Ok(components) = MolecularGraph::from_smiles(skeleton) {
                let references: Vec<&MolecularGraph> = components.iter().collect();
                let molecule = MolecularGraph::combine(&references);
                if tautomer_key(&molecule, rules) == key {
                    return Some(molecule);
                }
            }
            continue;
        };
        if let Some(molecule) = place_totals(rules, skeleton, &fields, totals, key, budget) {
            return Some(molecule);
        }
    }
    None
}

/// The orbit representative (smallest canonical position in the orbit) of every
/// atom of `molecule`, as the key names endpoints.
fn orbit_names(molecule: &MolecularGraph) -> Vec<usize> {
    let count = molecule.atomic_numbers().len();
    let mut tagged = molecule.clone();
    *tagged.atom_classes_mut() = Some((0..count).collect());
    let mut canonizer = Canonizer::new();
    let canonical = canonizer.canonize(&tagged);
    let origins = canonical.atom_classes().clone().unwrap_or_default();
    let mut position = vec![usize::MAX; count];
    for (canonical_position, &original) in origins.iter().enumerate() {
        if original < count {
            position[original] = canonical_position;
        }
    }
    let generators = canonizer.last_graph_automorphisms().to_vec();
    let width = generators.iter().map(|g| g.len()).max().unwrap_or(0);
    let mut parent: Vec<usize> = (0..width).collect();
    fn root(parent: &mut [usize], mut slot: usize) -> usize {
        while parent[slot] != slot {
            parent[slot] = parent[parent[slot]];
            slot = parent[slot];
        }
        slot
    }
    for generator in &generators {
        for (slot, &image) in generator.iter().enumerate() {
            if slot < width && image < width {
                let (a, b) = (root(&mut parent, slot), root(&mut parent, image));
                if a != b {
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
    }
    (0..count)
        .map(|atom| {
            let slot = position[atom];
            if slot < width {
                root(&mut parent, slot)
            } else {
                slot
            }
        })
        .collect()
}

/// Bond units an atom already uses: its bonds counted by order, hydrogens
/// included, since this crate carries hydrogens as atoms.
fn used_units(molecule: &MolecularGraph, atom: usize) -> i64 {
    molecule.atom_bonds()[atom]
        .iter()
        .map(|bond| match bond.bond_order() {
            BondOrder::Double => 2,
            BondOrder::Triple => 3,
            BondOrder::Quadruple => 4,
            BondOrder::Coordinate => 0,
            _ => 1,
        })
        .sum()
}

/// The search over placements: for each, the π units the groups need are an
/// f-factor problem over the single bonds between atoms that need them.
fn place_totals(
    rules: &TautomerRules,
    skeleton: &str,
    fields: &[Vec<usize>],
    totals: WrittenTotals,
    key: &str,
    budget: &mut Budget,
) -> Option<MolecularGraph> {
    let options = SmilesParseOptions {
        aromaticity: None,
        ..SmilesParseOptions::default()
    };
    let components = MolecularGraph::from_smiles_with(skeleton, options).ok()?;
    let references: Vec<&MolecularGraph> = components.iter().collect();
    let mut base = MolecularGraph::combine(&references);
    base.kekulize().ok()?;
    let names = orbit_names(&base);
    let wanted: std::collections::BTreeSet<usize> = fields.iter().flatten().copied().collect();
    let endpoints: Vec<usize> = (0..base.atomic_numbers().len())
        .filter(|&atom| base.atomic_numbers()[atom] != 1 && wanted.contains(&names[atom]))
        .collect();
    if endpoints.is_empty() {
        return None;
    }
    let (hydrogen_options, radicals): (Vec<(u32, i32)>, u32) = match totals {
        WrittenTotals::Full {
            hydrogens,
            charge,
            radicals,
        } => (vec![(hydrogens, charge)], radicals),
        WrittenTotals::Reduced {
            difference,
            radicals,
        } => {
            let span = endpoints.len() as i64;
            let mut options = Vec::new();
            for charge in std::iter::once(0).chain((1..=span).flat_map(|c| [c, -c])) {
                let hydrogens = difference.checked_add(charge).map(u32::try_from);
                if let (Some(Ok(hydrogens)), Ok(charge)) = (hydrogens, i32::try_from(charge)) {
                    options.push((hydrogens, charge));
                }
            }
            (options, radicals)
        }
    };
    // Totals the endpoints cannot hold belong to no structure.
    let most_hydrogens = endpoints.len() * MAX_HYDROGENS_PER_ENDPOINT;
    if radicals as usize > endpoints.len() {
        return None;
    }
    for strict in [true, false] {
        for &(hydrogens, charge) in &hydrogen_options {
            if hydrogens as usize > most_hydrogens {
                continue;
            }
            let most_charged = if strict {
                (charge.unsigned_abs() as usize + 2).min(endpoints.len())
            } else {
                endpoints.len()
            };
            // Charges of ±1 on `charged` endpoints add up to `charge` only if
            // the two have the same parity and `charged` is not the smaller.
            for charged in (charge.unsigned_abs() as usize..=most_charged).step_by(2) {
                let mut placement = Placement {
                    strict,
                    charges: vec![0; endpoints.len()],
                };
                let mut found = None;
                place_charges(
                    &base,
                    rules,
                    key,
                    &endpoints,
                    charge,
                    charged,
                    hydrogens,
                    radicals,
                    0,
                    &mut placement,
                    budget,
                    &mut found,
                );
                if found.is_some() {
                    return found;
                }
                if budget.is_spent() {
                    return None;
                }
            }
        }
    }
    None
}

struct Placement {
    /// Only the lowest normal valence the skeleton's bonds fit is allowed.
    strict: bool,
    charges: Vec<i8>,
}

#[allow(clippy::too_many_arguments)]
fn place_charges(
    base: &MolecularGraph,
    rules: &TautomerRules,
    key: &str,
    endpoints: &[usize],
    left: i32,
    charged: usize,
    hydrogens: u32,
    radicals: u32,
    index: usize,
    placement: &mut Placement,
    budget: &mut Budget,
    found: &mut Option<MolecularGraph>,
) {
    if found.is_some() || budget.is_spent() {
        return;
    }
    let remaining = endpoints.len() - index;
    if left.unsigned_abs() as usize > charged || charged > remaining {
        return;
    }
    if index == endpoints.len() {
        if left == 0 && charged == 0 {
            *found = solve(
                base, rules, key, endpoints, placement, hydrogens, radicals, budget,
            );
        }
        return;
    }
    placement.charges[index] = 0;
    place_charges(
        base,
        rules,
        key,
        endpoints,
        left,
        charged,
        hydrogens,
        radicals,
        index + 1,
        placement,
        budget,
        found,
    );
    if charged > 0 {
        for value in [-1i8, 1] {
            placement.charges[index] = value;
            place_charges(
                base,
                rules,
                key,
                endpoints,
                left - value as i32,
                charged - 1,
                hydrogens,
                radicals,
                index + 1,
                placement,
                budget,
                found,
            );
        }
    }
    placement.charges[index] = 0;
}

/// Most hydrogens put on one endpoint.
const MAX_HYDROGENS_PER_ENDPOINT: usize = 3;

/// Most valence choices tried per atom, and most combinations per placement.
const MAX_VALENCE_CHOICES: usize = 3;
const MAX_VALENCE_COMBINATIONS: usize = 81;

/// Every normal valence of the element, shifted by the charge, that is at least
/// `used`, ascending. With `strict`, only the lowest one the skeleton's own
/// bonds (`skeleton_used`) fit.
fn valences_at_least(
    atomic_number: u8,
    charge: i8,
    skeleton_used: i64,
    used: i64,
    strict: bool,
) -> Vec<i64> {
    let shift = charge_valency_shift(atomic_number, charge) as i64;
    let mut all: Vec<i64> = atomic_number
        .valencies()
        .map(|valences| valences.map(|valence| valence as i64 + shift).collect())
        .unwrap_or_default();
    all.sort_unstable();
    all.dedup();
    if strict {
        return all
            .iter()
            .copied()
            .find(|&valence| valence >= skeleton_used)
            .filter(|&valence| valence >= used)
            .into_iter()
            .collect();
    }
    all.retain(|&valence| valence >= used);
    all
}

/// Places the hydrogens, unpaired electrons and π bonds for one charge
/// placement as a single f-factor problem, and returns the normalized structure
/// when its key is `key`.
///
/// Every atom needs as many bond units as its valence exceeds the units its
/// skeleton bonds use. A unit can come from a π bond to a neighbour that also
/// needs one, or, at an endpoint, from a hydrogen drawn from a pool that holds
/// the component's mobile hydrogens or from an unpaired electron drawn from a
/// second pool. Taking a unit is choosing an edge, and an edge that may be taken
/// more than once (a second π unit, a second hydrogen) is a gadget of two
/// auxiliary vertices of degree one, Tutte's reduction of f-factors with
/// multiplicities to simple ones. The problem is solved exactly by
/// [`degree_constrained_subgraph`]; valences beyond the lowest are tried only
/// where the lowest fails, with the smallest total expansion first.
#[allow(clippy::too_many_arguments)]
fn solve(
    base: &MolecularGraph,
    rules: &TautomerRules,
    key: &str,
    endpoints: &[usize],
    placement: &Placement,
    hydrogens: u32,
    radicals: u32,
    budget: &mut Budget,
) -> Option<MolecularGraph> {
    if !budget.spend(base.len()) {
        return None;
    }
    let mut molecule = base.clone();
    for (slot, &atom) in endpoints.iter().enumerate() {
        let charge = &mut molecule.charges_mut()[atom];
        *charge = charge.checked_add(placement.charges[slot])?;
    }
    let count = molecule.atomic_numbers().len();
    let mut is_endpoint = vec![false; count];
    for &atom in endpoints {
        is_endpoint[atom] = true;
    }
    let used: Vec<i64> = (0..count).map(|atom| used_units(&molecule, atom)).collect();
    let mut options: Vec<Vec<i64>> = Vec::with_capacity(count);
    for atom in 0..count {
        let list = valences_at_least(
            molecule.atomic_numbers()[atom],
            molecule.charges()[atom],
            used[atom],
            used[atom],
            placement.strict,
        );
        if list.is_empty() {
            // An element without a valence model, such as a transition metal,
            // keeps the bonds it was written with and takes no units.
            if molecule.atomic_numbers()[atom].valencies().is_none() && !is_endpoint[atom] {
                options.push(vec![used[atom]]);
                continue;
            }
            return None;
        }
        options.push(list);
    }
    // All valence choices in one problem: an atom that may take any of the
    // valences v, v + 2, ... (its normal valences step by two) needs the units
    // of the highest, and each step down is a pair of auxiliary vertices that
    // absorbs two of them. The lexicographic solve takes the absorbing pairs
    // first, so every atom gets its lowest valence that the rest allows, in
    // one solve however many atoms have a choice.
    let mut need = vec![0usize; count];
    let mut slack = vec![0usize; count];
    let mut stepped = true;
    for atom in 0..count {
        let list = &options[atom][..options[atom].len().min(MAX_VALENCE_CHOICES)];
        if list.windows(2).any(|pair| pair[1] - pair[0] != 2) {
            stepped = false;
        }
        need[atom] = (list[list.len() - 1] - used[atom]) as usize;
        slack[atom] = list.len() - 1;
    }
    if stepped
        && let Some(found) = solve_units(
            &molecule,
            &need,
            &slack,
            &is_endpoint,
            hydrogens,
            radicals,
            rules,
            key,
            budget,
        )
    {
        return Some(found);
    }
    let no_slack = vec![0usize; count];
    let flexible: Vec<usize> = (0..count).filter(|&atom| options[atom].len() > 1).collect();
    let mut combinations: Vec<Vec<usize>> = vec![Vec::new()];
    for _ in &flexible {
        let mut next = Vec::new();
        for combination in &combinations {
            for choice in 0..MAX_VALENCE_CHOICES {
                let mut extended = combination.clone();
                extended.push(choice);
                next.push(extended);
            }
        }
        combinations = next;
        if combinations.len() > MAX_VALENCE_COMBINATIONS {
            combinations.truncate(MAX_VALENCE_COMBINATIONS);
            break;
        }
    }
    combinations.sort_by_key(|combination| combination.iter().sum::<usize>());
    'combination: for combination in combinations {
        let mut need = vec![0usize; count];
        for atom in 0..count {
            need[atom] = (options[atom][0] - used[atom]) as usize;
        }
        for (slot, &atom) in flexible.iter().enumerate() {
            let choice = combination.get(slot).copied().unwrap_or(0);
            match options[atom].get(choice) {
                Some(&valence) => need[atom] = (valence - used[atom]) as usize,
                None => continue 'combination,
            }
        }
        if let Some(found) = solve_units(
            &molecule,
            &need,
            &no_slack,
            &is_endpoint,
            hydrogens,
            radicals,
            rules,
            key,
            budget,
        ) {
            return Some(found);
        }
    }
    None
}

/// An edge of the f-factor problem and what taking it means.
#[derive(Clone, Copy)]
enum Unit {
    Bond(usize, usize),
    Hydrogen(usize),
    Radical(usize),
    Internal,
}

#[allow(clippy::too_many_arguments)]
fn solve_units(
    base: &MolecularGraph,
    need: &[usize],
    slack: &[usize],
    is_endpoint: &[bool],
    hydrogens: u32,
    radicals: u32,
    rules: &TautomerRules,
    key: &str,
    budget: &mut Budget,
) -> Option<MolecularGraph> {
    let count = need.len();
    if !budget.spend(count) {
        return None;
    }
    let hydrogen_pool = count;
    let radical_pool = count + 1;
    let mut degree = need.to_vec();
    degree.push(hydrogens as usize);
    degree.push(radicals as usize);
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut meaning: Vec<Unit> = Vec::new();
    let add_repeatable = |edges: &mut Vec<(usize, usize)>,
                          meaning: &mut Vec<Unit>,
                          degree: &mut Vec<usize>,
                          a: usize,
                          b: usize,
                          unit: Unit,
                          copies: usize| {
        for copy in 0..copies {
            if copy == 0 {
                edges.push((a, b));
                meaning.push(unit);
            } else {
                let (x, y) = (degree.len(), degree.len() + 1);
                degree.push(1);
                degree.push(1);
                edges.push((a, x));
                meaning.push(unit);
                edges.push((x, y));
                meaning.push(Unit::Internal);
                edges.push((y, b));
                meaning.push(Unit::Internal);
            }
        }
    };
    for atom in 0..count {
        if need[atom] == 0 {
            continue;
        }
        for bond in &base.atom_bonds()[atom] {
            let other = bond.target();
            if atom < other && need[other] > 0 && bond.bond_order() == BondOrder::Single {
                let copies = need[atom].min(need[other]).min(2);
                add_repeatable(
                    &mut edges,
                    &mut meaning,
                    &mut degree,
                    atom,
                    other,
                    Unit::Bond(atom, other),
                    copies,
                );
            }
        }
        if is_endpoint[atom] {
            if hydrogens > 0 {
                let copies = need[atom]
                    .min(MAX_HYDROGENS_PER_ENDPOINT)
                    .min(hydrogens as usize);
                add_repeatable(
                    &mut edges,
                    &mut meaning,
                    &mut degree,
                    atom,
                    hydrogen_pool,
                    Unit::Hydrogen(atom),
                    copies,
                );
            }
            if radicals > 0 {
                add_repeatable(
                    &mut edges,
                    &mut meaning,
                    &mut degree,
                    atom,
                    radical_pool,
                    Unit::Radical(atom),
                    1,
                );
            }
        }
    }
    // Each slack pair: two auxiliary vertices of degree one, joined to each
    // other and both to the atom. Either they are matched together, or both
    // take a unit from the atom, which then needs two fewer from bonds,
    // hydrogens and unpaired electrons.
    let mut priority: Vec<(usize, bool)> = Vec::new();
    for atom in 0..count {
        for _ in 0..slack[atom] {
            let (x, y) = (degree.len(), degree.len() + 1);
            degree.push(1);
            degree.push(1);
            priority.push((edges.len(), true));
            edges.push((atom, x));
            meaning.push(Unit::Internal);
            priority.push((edges.len(), true));
            edges.push((atom, y));
            meaning.push(Unit::Internal);
            edges.push((x, y));
            meaning.push(Unit::Internal);
        }
    }
    let taken = if priority.is_empty() {
        degree_constrained_subgraph(degree.len(), &edges, &degree)?
    } else {
        crate::molecule::matching::lexicographic_degree_constrained_subgraph(
            degree.len(),
            &edges,
            &degree,
            &priority,
        )?
    };
    let mut molecule = base.clone();
    let mut bond_units: rustc_hash::FxHashMap<(usize, usize), u8> =
        rustc_hash::FxHashMap::default();
    let mut radical = vec![0u8; count];
    let mut added_hydrogens = vec![0usize; count];
    for (index, unit) in meaning.iter().enumerate() {
        if !taken[index] {
            continue;
        }
        match *unit {
            Unit::Bond(a, b) => *bond_units.entry((a, b)).or_insert(0) += 1,
            Unit::Hydrogen(atom) => added_hydrogens[atom] += 1,
            Unit::Radical(atom) => radical[atom] += 1,
            Unit::Internal => {}
        }
    }
    for (&(a, b), &units) in &bond_units {
        let order = if units >= 2 {
            BondOrder::Triple
        } else {
            BondOrder::Double
        };
        for (from, to) in [(a, b), (b, a)] {
            for bond in molecule.atom_bonds_mut()[from].iter_mut() {
                if bond.target() == to {
                    bond.bond_order = order;
                }
            }
        }
    }
    for atom in 0..count {
        for _ in 0..added_hydrogens[atom] {
            let hydrogen = molecule.atomic_numbers().len();
            molecule.add_atom(Atom::new(1));
            molecule.add_bond(atom, hydrogen, BondOrder::Single);
        }
        if radical[atom] > 0 {
            molecule.radical_states_mut()[atom] = radical[atom];
        }
    }
    if !budget.spend(molecule.len() * KEY_WORK) {
        return None;
    }
    let written = molecule.to_smiles();
    let components = MolecularGraph::from_smiles(&written).ok()?;
    let references: Vec<&MolecularGraph> = components.iter().collect();
    let read = MolecularGraph::combine(&references);
    if tautomer_key(&read, rules) != key {
        return None;
    }
    let normalized = normalize(&read, rules).unwrap_or(read);
    (tautomer_key(&normalized, rules) == key).then_some(normalized)
}
