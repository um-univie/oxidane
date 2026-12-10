//! Checked, copy-on-edit graph operations. No SMILES round trip: indices matter.
use oxidane::atom::Atom;
use oxidane::io::check_valences;
use oxidane::molecule::MolecularGraph;
use oxidane::molecule::base::MoleculeCore;
use oxidane::molecule::bond::BondOrder;
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

type Edge = (usize, usize);

fn edge(a: usize, b: usize) -> Edge {
    (a.min(b), a.max(b))
}

fn atom_index(graph: &MolecularGraph, index: usize) -> PyResult<()> {
    if index >= graph.number_of_atoms() {
        return Err(PyIndexError::new_err(format!(
            "atom index {index} out of range"
        )));
    }
    Ok(())
}

pub(super) fn parse_bond_order(symbol: &str) -> PyResult<BondOrder> {
    bond_order(symbol)
}

fn bond_order(symbol: &str) -> PyResult<BondOrder> {
    match symbol {
        "-" => Ok(BondOrder::Single),
        "=" => Ok(BondOrder::Double),
        "#" => Ok(BondOrder::Triple),
        ":" => Ok(BondOrder::Aromatic),
        "$" => Ok(BondOrder::Quadruple),
        "->" => Ok(BondOrder::Coordinate),
        "<-" => Ok(BondOrder::CoordinateIn),
        _ => Err(PyValueError::new_err(
            "bond order must be -, =, #, :, $, -> or <-",
        )),
    }
}

/// Work on a copy; optionally discard every stereo annotation up front.
fn editable(graph: &MolecularGraph, drop_stereo: bool) -> PyResult<MolecularGraph> {
    let mut result = graph.clone();
    if drop_stereo {
        result.remove_stereochemistry();
    }
    Ok(result)
}

fn finish_edit(
    source: &MolecularGraph,
    mut result: MolecularGraph,
    drop_stereo: bool,
    atoms: Option<&[usize]>,
) -> PyResult<MolecularGraph> {
    if !drop_stereo {
        let origins: Vec<_> = match atoms {
            Some(atoms) => atoms.iter().map(|&atom| Some(atom)).collect(),
            None => (0..result.number_of_atoms())
                .map(|i| (i < source.number_of_atoms()).then_some(i))
                .collect(),
        };
        result
            .restore_stereochemistry_from(source, &origins)
            .map_err(super::value_error)?;
    }
    Ok(result)
}

fn validate_valence(graph: &MolecularGraph, check: bool) -> PyResult<()> {
    if check {
        // Aromatic bonds price at 1.5; valences are judged on a Kekule form,
        // as the SMILES parser judges them.
        let aromatic = graph
            .atom_bonds()
            .iter()
            .flatten()
            .any(|bond| bond.bond_order() == BondOrder::Aromatic);
        let kekule;
        let graph = if aromatic {
            use oxidane::molecule::experimental::MoleculeExperimental;
            let mut copy = graph.clone();
            copy.kekulize().map_err(|error| {
                PyValueError::new_err(format!("aromatic system has no Kekule structure: {error}"))
            })?;
            kekule = copy;
            &kekule
        } else {
            graph
        };
        for index in 0..graph.number_of_atoms() {
            if !graph.has_plausible_valency(index) {
                return Err(PyValueError::new_err(format!(
                    "implausible valence at atom {index}"
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn from_graph(
    atomic_numbers: Vec<u8>,
    bonds: Vec<(usize, usize, String)>,
    charges: Option<Vec<i8>>,
    isotopes: Option<Vec<Option<u16>>>,
    hydrogens: Option<Vec<Option<u8>>>,
    check_valence: bool,
) -> PyResult<MolecularGraph> {
    let Some(hydrogens) = hydrogens else {
        return literal_graph(atomic_numbers, bonds, charges, isotopes, check_valence);
    };
    let n = atomic_numbers.len();
    if hydrogens.len() != n {
        return Err(PyValueError::new_err(
            "hydrogens must have one entry per atom",
        ));
    }
    // The valence model decides the atoms left as None, read off a filled copy.
    let skeleton = literal_graph(
        atomic_numbers.clone(),
        bonds.clone(),
        charges.clone(),
        isotopes.clone(),
        false,
    )?;
    let mut filled = skeleton.clone();
    filled.add_hydrogens();
    let mut model = vec![0u8; n];
    for added in n..filled.number_of_atoms() {
        if let Some(bond) = filled.atom_bonds()[added].first()
            && bond.target() < n
        {
            model[bond.target()] += 1;
        }
    }
    let mut atomic_numbers = atomic_numbers;
    let mut bonds = bonds;
    let mut charges = charges.unwrap_or_else(|| vec![0; n]);
    let mut isotopes = isotopes.unwrap_or_else(|| vec![None; n]);
    for (atom, count) in hydrogens.iter().enumerate() {
        for _ in 0..count.unwrap_or(model[atom]) {
            bonds.push((atom, atomic_numbers.len(), "-".to_string()));
            atomic_numbers.push(1);
            charges.push(0);
            isotopes.push(None);
        }
    }
    literal_graph(
        atomic_numbers,
        bonds,
        Some(charges),
        Some(isotopes),
        check_valence,
    )
}

fn literal_graph(
    atomic_numbers: Vec<u8>,
    bonds: Vec<(usize, usize, String)>,
    charges: Option<Vec<i8>>,
    isotopes: Option<Vec<Option<u16>>>,
    check_valence: bool,
) -> PyResult<MolecularGraph> {
    let n = atomic_numbers.len();
    if n == 0 || atomic_numbers.iter().any(|&z| z > 118) {
        return Err(PyValueError::new_err(
            "provide at least one atom, with atomic numbers in 0..=118",
        ));
    }
    if charges.as_ref().is_some_and(|values| values.len() != n)
        || isotopes.as_ref().is_some_and(|values| values.len() != n)
    {
        return Err(PyValueError::new_err(
            "charges and isotopes must have one entry per atom",
        ));
    }
    let mut atoms = Vec::with_capacity(n);
    for (i, z) in atomic_numbers.into_iter().enumerate() {
        let mut atom = Atom::new(z);
        if let Some(charges) = &charges {
            atom.charge = charges[i];
        }
        if let Some(isotopes) = &isotopes {
            if isotopes[i] == Some(0) || (z == 0 && isotopes[i].is_some()) {
                return Err(PyValueError::new_err(
                    "isotopes require a positive mass number and a non-wildcard element",
                ));
            }
            atom.isotope = isotopes[i];
        }
        atoms.push(atom);
    }
    let mut graph = MolecularGraph::from_atoms(&atoms);
    let mut seen = HashSet::new();
    for (a, b, symbol) in bonds {
        atom_index(&graph, a)?;
        atom_index(&graph, b)?;
        if a == b || !seen.insert(edge(a, b)) {
            return Err(PyValueError::new_err(
                "self-bonds and duplicate bonds are not allowed",
            ));
        }
        if !graph.has_room_for_bond(a) || !graph.has_room_for_bond(b) {
            return Err(PyValueError::new_err("atom bond capacity exceeded"));
        }
        graph.add_bond(a, b, bond_order(&symbol)?);
    }
    validate_valence(&graph, check_valence)?;
    Ok(graph)
}

/// An ordinary hydrogen: no isotope or charge, bonded once, to a non-hydrogen.
pub(super) fn plain_hydrogen(graph: &MolecularGraph, index: usize) -> bool {
    graph.atomic_numbers()[index] == 1
        && graph.get_isotope(index).is_none()
        && graph.charges()[index] == 0
        && graph.atom_bonds()[index].len() == 1
        && graph.atomic_numbers()[graph.atom_bonds()[index][0].target()] != 1
}

/// `atoms`, then the plain hydrogens bonded to them that `atoms` leaves out.
pub(super) fn with_attached_hydrogens(graph: &MolecularGraph, atoms: &[usize]) -> Vec<usize> {
    let chosen: HashSet<usize> = atoms.iter().copied().collect();
    let mut result = atoms.to_vec();
    for &atom in atoms {
        for bond in &graph.atom_bonds()[atom] {
            let h = bond.target();
            if plain_hydrogen(graph, h)
                && !chosen.contains(&h)
                && !result[atoms.len()..].contains(&h)
            {
                result.push(h);
            }
        }
    }
    result
}

/// Every atom except plain hydrogens in their current order, then those hydrogens.
pub(super) fn hydrogens_last(
    graph: &MolecularGraph,
    drop_stereo: bool,
) -> PyResult<MolecularGraph> {
    let n = graph.number_of_atoms();
    let order: Vec<usize> = (0..n)
        .filter(|&i| !plain_hydrogen(graph, i))
        .chain((0..n).filter(|&i| plain_hydrogen(graph, i)))
        .collect();
    if order.iter().enumerate().all(|(k, &i)| k == i) {
        return editable(graph, drop_stereo);
    }
    subgraph(graph, &order, None, drop_stereo)
}

pub(super) fn subgraph(
    graph: &MolecularGraph,
    atoms: &[usize],
    bonds: Option<Vec<Edge>>,
    drop_stereo: bool,
) -> PyResult<MolecularGraph> {
    for &atom in atoms {
        atom_index(graph, atom)?;
    }
    let mut result = editable(graph, drop_stereo)?
        .subgraph(atoms)
        .map_err(super::value_error)?;
    if let Some(bonds) = bonds {
        let positions: HashMap<_, _> = atoms.iter().enumerate().map(|(i, &a)| (a, i)).collect();
        let mut keep = HashSet::new();
        for (a, b) in bonds {
            let (Some(&new_a), Some(&new_b)) = (positions.get(&a), positions.get(&b)) else {
                return Err(PyValueError::new_err(
                    "selected bond endpoints must be in atoms",
                ));
            };
            if !graph.atom_bonds()[a].iter().any(|bond| bond.target() == b) {
                return Err(PyValueError::new_err("selected bond does not exist"));
            }
            if !keep.insert(edge(new_a, new_b)) {
                return Err(PyValueError::new_err("duplicate selected bond"));
            }
        }
        for (a, neighbours) in result.atom_bonds_mut().iter_mut().enumerate() {
            neighbours.retain(|bond| keep.contains(&edge(a, bond.target())));
        }
    }
    finish_edit(graph, result, drop_stereo, Some(atoms))
}

pub(super) fn with_bond(
    graph: &MolecularGraph,
    a: usize,
    b: usize,
    symbol: &str,
    check_valence: bool,
    drop_stereo: bool,
) -> PyResult<MolecularGraph> {
    atom_index(graph, a)?;
    atom_index(graph, b)?;
    if a == b {
        return Err(PyValueError::new_err("self-bonds are not allowed"));
    }
    let order = bond_order(symbol)?;
    let mut result = editable(graph, drop_stereo)?;
    if result.atom_bonds()[a].iter().any(|bond| bond.target() == b) {
        result.change_bond_order(a, b, order);
    } else {
        if !result.has_room_for_bond(a) || !result.has_room_for_bond(b) {
            return Err(PyValueError::new_err("atom bond capacity exceeded"));
        }
        result.add_bond(a, b, order);
    }
    validate_valence(&result, check_valence)?;
    finish_edit(graph, result, drop_stereo, None)
}

fn order_units(order: Option<BondOrder>) -> PyResult<i32> {
    match order {
        None => Ok(0),
        Some(BondOrder::Single | BondOrder::Coordinate | BondOrder::CoordinateIn) => Ok(1),
        Some(BondOrder::Double) => Ok(2),
        Some(BondOrder::Triple) => Ok(3),
        Some(BondOrder::Quadruple) => Ok(4),
        Some(_) => Err(PyValueError::new_err(
            "adjust_hydrogens needs single, double, triple or quadruple bonds; kekulize aromatic ones first",
        )),
    }
}

fn current_order(graph: &MolecularGraph, a: usize, b: usize) -> Option<BondOrder> {
    graph.atom_bonds()[a]
        .iter()
        .find(|bond| bond.target() == b)
        .map(|bond| bond.bond_order())
}

/// Change bond a-b to `order` (None removes it), trading hydrogens on both
/// ends so their valences stay where they were. A hydrogen leaving a
/// tetrahedral centre for a new bond hands its place to the new partner, so
/// the centre keeps its configuration. Removed hydrogens are the endpoint's
/// highest-indexed ones; added hydrogens are appended. Other indices shift
/// only past a removed hydrogen.
pub(super) fn rebond_adjusting_hydrogens(
    graph: &MolecularGraph,
    a: usize,
    b: usize,
    order: Option<BondOrder>,
    check_valence: bool,
    drop_stereo: bool,
) -> PyResult<MolecularGraph> {
    use oxidane::molecule::chirality::{
        ChiralClass, index_sorted_neighbors, tetrahedral_tag_for_order,
    };
    atom_index(graph, a)?;
    atom_index(graph, b)?;
    if a == b {
        return Err(PyValueError::new_err("self-bonds are not allowed"));
    }
    let delta = order_units(order)? - order_units(current_order(graph, a, b))?;
    let mut removed: Vec<usize> = Vec::new();
    // Per endpoint: the stereo frame to re-express, as (centre, tag, reference
    // neighbours with the leaving hydrogen replaced by the partner).
    let mut frames: Vec<(usize, u8, Vec<usize>)> = Vec::new();
    for (end, partner) in [(a, b), (b, a)] {
        if delta <= 0 {
            continue;
        }
        let mut hs: Vec<usize> = graph.atom_bonds()[end]
            .iter()
            .map(|bond| bond.target())
            .filter(|&h| plain_hydrogen(graph, h) && h != partner)
            .collect();
        hs.sort_unstable();
        if hs.len() < delta as usize {
            return Err(PyValueError::new_err(format!(
                "atom {end} has {} hydrogen(s), {delta} needed for the new bond order",
                hs.len()
            )));
        }
        let leaving: Vec<usize> = hs[hs.len() - delta as usize..].to_vec();
        if !drop_stereo
            && delta == 1
            && current_order(graph, a, b).is_none()
            && let ChiralClass::TH(tag @ (1 | 2)) = graph.get_chiral_class(end)
        {
            let reference = index_sorted_neighbors(graph, end)
                .into_iter()
                .map(|n| if n == leaving[0] { partner } else { n })
                .collect();
            frames.push((end, tag, reference));
        }
        removed.extend(leaving);
    }
    let mut result = editable(graph, drop_stereo)?;
    match order {
        Some(order) => {
            if current_order(&result, a, b).is_some() {
                result.change_bond_order(a, b, order);
            } else {
                result.add_bond(a, b, order);
            }
        }
        None => {
            result.atom_bonds_mut()[a].retain(|bond| bond.target() != b);
            result.atom_bonds_mut()[b].retain(|bond| bond.target() != a);
        }
    }
    for (end, _) in [(a, b), (b, a)] {
        for _ in delta..0 {
            let h = result.number_of_atoms();
            result.add_atom(Atom::new(1));
            result.add_bond(end, h, BondOrder::Single);
        }
    }
    let n = result.number_of_atoms();
    let keep: Vec<usize> = (0..n).filter(|i| !removed.contains(i)).collect();
    let mut position = vec![None; n];
    for (new, &old) in keep.iter().enumerate() {
        position[old] = Some(new);
    }
    let origins: Vec<Option<usize>> = keep
        .iter()
        .map(|&old| (old < graph.number_of_atoms()).then_some(old))
        .collect();
    let mut result = result.subgraph(&keep).map_err(super::value_error)?;
    if !drop_stereo {
        result
            .restore_stereochemistry_from(graph, &origins)
            .map_err(super::value_error)?;
        for (centre, tag, reference) in frames {
            let reference: Vec<usize> = reference.iter().map(|&i| position[i].unwrap()).collect();
            let centre = position[centre].unwrap();
            let target = index_sorted_neighbors(&result, centre);
            result.initialize_chiral_classes();
            result.chiral_classes_mut().unwrap()[centre] =
                ChiralClass::TH(tetrahedral_tag_for_order(tag, &reference, &target));
        }
    }
    validate_valence(&result, check_valence)?;
    Ok(result)
}

pub(super) fn without_bond(
    graph: &MolecularGraph,
    a: usize,
    b: usize,
    drop_stereo: bool,
) -> PyResult<MolecularGraph> {
    atom_index(graph, a)?;
    atom_index(graph, b)?;
    if !graph.atom_bonds()[a].iter().any(|bond| bond.target() == b) {
        return Err(PyValueError::new_err("bond does not exist"));
    }
    let mut result = editable(graph, drop_stereo)?;
    result.atom_bonds_mut()[a].retain(|bond| bond.target() != b);
    result.atom_bonds_mut()[b].retain(|bond| bond.target() != a);
    finish_edit(graph, result, drop_stereo, None)
}

/// The SMILES reader's valence rule ([`check_valences`]) on a Kekule form.
fn reader_valences(graph: &MolecularGraph) -> PyResult<()> {
    let aromatic = graph
        .atom_bonds()
        .iter()
        .flatten()
        .any(|bond| bond.bond_order() == BondOrder::Aromatic);
    let mut copy;
    let graph = if aromatic {
        use oxidane::molecule::experimental::MoleculeExperimental;
        copy = graph.clone();
        copy.kekulize().map_err(|error| {
            PyValueError::new_err(format!("aromatic system has no Kekule structure: {error}"))
        })?;
        &copy
    } else {
        graph
    };
    check_valences(graph, "")
        .map_err(|error| PyValueError::new_err(format!("implausible valence: {error}")))
}

pub(super) fn with_hydrogens(
    graph: &MolecularGraph,
    drop_stereo: bool,
) -> PyResult<MolecularGraph> {
    let mut result = editable(graph, drop_stereo)?;
    // Judged by the reader's valence rule, not the stricter plausibility
    // check, which refuses hypervalent centres the reader accepts, such as the
    // phosphorus of [PF6-] or the chlorine of perchlorate.
    reader_valences(&result)?;
    result.add_hydrogens();
    reader_valences(&result)?;
    finish_edit(graph, result, drop_stereo, None)
}
