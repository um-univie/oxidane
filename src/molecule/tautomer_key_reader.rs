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

/// Placements of hydrogens, charges and unpaired electrons tried per reading of
/// a key before the reader gives up.
const MAX_PLACEMENTS: usize = 200_000;

/// The most hydrogens the search puts on one endpoint.
const MAX_HYDROGENS_PER_ENDPOINT: u32 = 3;

/// Why a tautomer key could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KeyReadError {
    /// No reading of the string gave a structure with this key, within
    /// [`MAX_PLACEMENTS`] placements per reading.
    NoStructure,
}

impl std::fmt::Display for KeyReadError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "no structure with this tautomer key was found")
    }
}

impl std::error::Error for KeyReadError {}

/// A structure whose tautomer key is `key`: the normalized tautomer where
/// normalization gives one, otherwise another member of the class.
///
/// The rules are read from the key's prefix. A key of several components
/// written under rules that key them separately is read component by component.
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
/// [`KeyReadError::NoStructure`] when no structure with this key was found.
pub fn structure_from_tautomer_key(key: &str) -> Result<MolecularGraph, KeyReadError> {
    for (rules, body) in readings_of_prefix(key) {
        if let Some(molecule) = read_body(&rules, body, key) {
            return Ok(molecule);
        }
        if !rules.whole_record && body.contains('.') {
            let mut parts = Vec::new();
            for part in key.split('.') {
                match structure_from_tautomer_key(part) {
                    Ok(molecule) => parts.push(molecule),
                    Err(_) => {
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
                    return Ok(MolecularGraph::combine(&references));
                }
            }
        }
    }
    Err(KeyReadError::NoStructure)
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
            let mut rules = TautomerRules::default();
            rules.carbon_endpoints = prefix.starts_with('c');
            match prefix.chars().last() {
                Some('p') => rules.charge_reduced = true,
                Some('i') => {
                    rules.whole_record = false;
                    rules.ionizable_endpoints = true;
                }
                Some('h') => {
                    rules.whole_record = false;
                    rules.ionizable_endpoints = false;
                }
                _ => {}
            }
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
fn readings_of_fields(
    body: &str,
    reduced: bool,
) -> Vec<(&str, Vec<Vec<usize>>, Option<WrittenTotals>)> {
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

fn read_body(rules: &TautomerRules, body: &str, key: &str) -> Option<MolecularGraph> {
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
        if let Some(molecule) = place_totals(rules, skeleton, &fields, totals, key) {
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
                let hydrogens = difference + charge;
                if hydrogens >= 0 {
                    options.push((hydrogens as u32, charge as i32));
                }
            }
            (options, radicals)
        }
    };
    let mut tried = 0usize;
    for strict in [true, false] {
        for &(hydrogens, charge) in &hydrogen_options {
            let most_charged = if strict {
                (charge.unsigned_abs() as usize + 2).min(endpoints.len())
            } else {
                endpoints.len()
            };
            for charged in 0..=most_charged {
                let mut placement = Placement {
                    strict,
                    hydrogens: vec![0; endpoints.len()],
                    charges: vec![0; endpoints.len()],
                    radicals: vec![0; endpoints.len()],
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
                    &mut tried,
                    &mut found,
                );
                if found.is_some() {
                    return found;
                }
                if tried >= MAX_PLACEMENTS {
                    return None;
                }
            }
        }
    }
    None
}

struct Placement {
    /// Only each atom's lowest normal valence is allowed.
    strict: bool,
    hydrogens: Vec<u32>,
    charges: Vec<i8>,
    radicals: Vec<u32>,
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
    tried: &mut usize,
    found: &mut Option<MolecularGraph>,
) {
    if found.is_some() || *tried >= MAX_PLACEMENTS {
        return;
    }
    let remaining = endpoints.len() - index;
    if left.unsigned_abs() as usize > charged || charged > remaining {
        return;
    }
    if index == endpoints.len() {
        if left == 0 && charged == 0 {
            place_hydrogens(
                base, rules, key, endpoints, hydrogens, radicals, 0, placement, tried, found,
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
        tried,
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
                tried,
                found,
            );
        }
    }
    placement.charges[index] = 0;
}

#[allow(clippy::too_many_arguments)]
fn place_hydrogens(
    base: &MolecularGraph,
    rules: &TautomerRules,
    key: &str,
    endpoints: &[usize],
    left: u32,
    radicals: u32,
    index: usize,
    placement: &mut Placement,
    tried: &mut usize,
    found: &mut Option<MolecularGraph>,
) {
    if found.is_some() || *tried >= MAX_PLACEMENTS {
        return;
    }
    if index == endpoints.len() {
        if left == 0 {
            place_radicals(
                base, rules, key, endpoints, radicals, 0, placement, tried, found,
            );
        }
        return;
    }
    for count in (0..=left.min(MAX_HYDROGENS_PER_ENDPOINT)).rev() {
        placement.hydrogens[index] = count;
        place_hydrogens(
            base,
            rules,
            key,
            endpoints,
            left - count,
            radicals,
            index + 1,
            placement,
            tried,
            found,
        );
    }
    placement.hydrogens[index] = 0;
}

#[allow(clippy::too_many_arguments)]
fn place_radicals(
    base: &MolecularGraph,
    rules: &TautomerRules,
    key: &str,
    endpoints: &[usize],
    left: u32,
    index: usize,
    placement: &mut Placement,
    tried: &mut usize,
    found: &mut Option<MolecularGraph>,
) {
    if found.is_some() || *tried >= MAX_PLACEMENTS {
        return;
    }
    if index == endpoints.len() {
        if left == 0 {
            *tried += 1;
            *found = try_placement(base, rules, key, endpoints, placement, placement.strict);
        }
        return;
    }
    for value in (0..=left.min(1)).rev() {
        placement.radicals[index] = value;
        place_radicals(
            base,
            rules,
            key,
            endpoints,
            left - value,
            index + 1,
            placement,
            tried,
            found,
        );
    }
    placement.radicals[index] = 0;
}

/// Builds the structure for one placement, if its valences can be satisfied,
/// and returns its normalized form when that has the key asked for.
fn try_placement(
    base: &MolecularGraph,
    rules: &TautomerRules,
    key: &str,
    endpoints: &[usize],
    placement: &Placement,
    strict: bool,
) -> Option<MolecularGraph> {
    let mut molecule = base.clone();
    for (slot, &atom) in endpoints.iter().enumerate() {
        molecule.charges_mut()[atom] += placement.charges[slot];
        for _ in 0..placement.hydrogens[slot] {
            let hydrogen = molecule.atomic_numbers().len();
            molecule.add_atom(Atom::new(1));
            molecule.add_bond(atom, hydrogen, BondOrder::Single);
        }
    }
    let count = molecule.atomic_numbers().len();
    let mut radical = vec![0i64; count];
    for (slot, &atom) in endpoints.iter().enumerate() {
        radical[atom] = placement.radicals[slot] as i64;
    }
    // The valences each atom could be using: its element's normal valences,
    // shifted by the charge, that its bonds have not outgrown. Combinations are
    // tried with the smallest total first, so an atom is expanded beyond its
    // lowest valence only where the structure needs it, as the sulfur of a
    // sulfonamide does.
    let mut options: Vec<Vec<i64>> = Vec::with_capacity(count);
    let mut used = vec![0i64; count];
    for atom in 0..count {
        used[atom] = used_units(&molecule, atom) + radical[atom];
        let skeleton_used = if atom < base.atomic_numbers().len() {
            used_units(base, atom)
        } else {
            1
        };
        let list = valences_at_least(
            molecule.atomic_numbers()[atom],
            molecule.charges()[atom],
            skeleton_used,
            used[atom],
            strict,
        );
        if list.is_empty() {
            return None;
        }
        options.push(list);
    }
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
    for combination in combinations {
        let mut need = vec![0usize; count];
        let mut valid = true;
        for atom in 0..count {
            need[atom] = (options[atom][0] - used[atom]) as usize;
        }
        for (slot, &atom) in flexible.iter().enumerate() {
            let choice = combination.get(slot).copied().unwrap_or(0);
            match options[atom].get(choice) {
                Some(&valence) => need[atom] = (valence - used[atom]) as usize,
                None => valid = false,
            }
        }
        if !valid {
            continue;
        }
        if let Some(found) = solve_bonds(&molecule, &need, &radical, rules, key) {
            return Some(found);
        }
    }
    None
}

/// Most valence choices tried per atom, and most combinations per placement.
const MAX_VALENCE_CHOICES: usize = 3;
const MAX_VALENCE_COMBINATIONS: usize = 81;

/// Every normal valence of the element, shifted by the charge, that is at least
/// `used`, ascending.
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
        // The lowest valence the skeleton's own bonds fit; the hydrogens and
        // electrons a placement adds must fit within it.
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

/// Assigns the π units `need` asks for over the single bonds between atoms that
/// need them, and returns the normalized structure when its key is `key`.
fn solve_bonds(
    base: &MolecularGraph,
    need: &[usize],
    radical: &[i64],
    rules: &TautomerRules,
    key: &str,
) -> Option<MolecularGraph> {
    let mut molecule = base.clone();
    let count = need.len();
    // Single bonds between atoms that both need π units can take them: one
    // unit directly, a second through a gadget of two auxiliary vertices that
    // each take exactly one edge (Tutte's reduction of f-factors with
    // multiplicities to simple ones).
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut bonds: Vec<(usize, usize)> = Vec::new();
    let mut degree = need.to_vec();
    for atom in 0..count {
        if need[atom] == 0 {
            continue;
        }
        for bond in &molecule.atom_bonds()[atom] {
            let other = bond.target();
            if atom < other && need[other] > 0 && bond.bond_order() == BondOrder::Single {
                bonds.push((atom, other));
            }
        }
    }
    for &(a, b) in &bonds {
        edges.push((a, b));
        let (x, y) = (degree.len(), degree.len() + 1);
        degree.push(1);
        degree.push(1);
        edges.push((a, x));
        edges.push((x, y));
        edges.push((y, b));
    }
    let taken = degree_constrained_subgraph(degree.len(), &edges, &degree)?;
    for (index, &(a, b)) in bonds.iter().enumerate() {
        let base_edge = index * 4;
        let units = taken[base_edge] as u8 + taken[base_edge + 1] as u8;
        let order = match units {
            0 => continue,
            1 => BondOrder::Double,
            _ => BondOrder::Triple,
        };
        for (from, to) in [(a, b), (b, a)] {
            for bond in molecule.atom_bonds_mut()[from].iter_mut() {
                if bond.target() == to {
                    bond.bond_order = order;
                }
            }
        }
    }
    for (atom, &unpaired) in radical.iter().enumerate() {
        if unpaired > 0 {
            molecule.radical_states_mut()[atom] = unpaired as u8;
        }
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
