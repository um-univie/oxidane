//! `find_common_core` against brute force.
//!
//! The oracle shares nothing with the search: it enumerates every connected
//! bond subset of the first molecule, largest first, and looks for an atom
//! embedding of it into every other molecule by plain backtracking, with
//! ring completeness checked on the embedded bonds. No line graphs, no
//! bidomains, no bounds. On small molecules that is cheap enough to run for
//! hundreds of groups, and any disagreement in core size is a bug in one of
//! them.
use oxidane::graph_algorithms::mcsplit::{
    AtomComparison, BondComparison, McsOptions, find_common_core,
};
use oxidane::molecule::bond::BondOrder;
use oxidane::molecule::topology::smallest_rings;
use oxidane::prelude::*;
use std::collections::{HashMap, HashSet};

/// The heavy-atom skeleton the oracle works on.
struct Skeleton {
    element: HashMap<usize, u8>,
    /// Bonds as `(a, b, order)`, `a < b`, orders already compared as the
    /// options ask.
    bonds: Vec<(usize, usize, BondOrder)>,
    order: HashMap<(usize, usize), BondOrder>,
    ring_atom: HashSet<usize>,
    ring_bond: HashSet<(usize, usize)>,
    rings: Vec<Vec<(usize, usize)>>,
}

fn key(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn skeleton(m: &MolecularGraph, options: &McsOptions) -> Skeleton {
    let numbers = m.atomic_numbers();
    let element: HashMap<usize, u8> = numbers
        .iter()
        .enumerate()
        .filter(|&(_, &z)| z != 1)
        .map(|(i, &z)| (i, z))
        .collect();
    let mut bonds = Vec::new();
    let mut order = HashMap::new();
    for (a, list) in m.atom_bonds().iter().enumerate() {
        for bond in list {
            let b = bond.target();
            if a < b && element.contains_key(&a) && element.contains_key(&b) {
                let o = match (options.bonds, bond.bond_order()) {
                    (BondComparison::Any, _) => BondOrder::Single,
                    (BondComparison::AromaticAsSingle, BondOrder::Aromatic) => BondOrder::Single,
                    (_, o) => o,
                };
                bonds.push((a, b, o));
                order.insert((a, b), o);
            }
        }
    }
    let rings: Vec<Vec<(usize, usize)>> = smallest_rings(m)
        .iter()
        .map(|ring| {
            (0..ring.len())
                .map(|k| key(ring[k], ring[(k + 1) % ring.len()]))
                .collect()
        })
        .collect();
    let ring_atom = rings.iter().flatten().flat_map(|&(a, b)| [a, b]).collect();
    let ring_bond = rings.iter().flatten().copied().collect();
    Skeleton {
        element,
        bonds,
        order,
        ring_atom,
        ring_bond,
        rings,
    }
}

/// Every ring bond in `bonds` lies on a ring of `s` wholly inside `bonds`.
fn rings_whole(s: &Skeleton, bonds: &HashSet<(usize, usize)>) -> bool {
    bonds.iter().all(|bond| {
        !s.ring_bond.contains(bond)
            || s.rings
                .iter()
                .any(|ring| ring.contains(bond) && ring.iter().all(|e| bonds.contains(e)))
    })
}

/// Whether the bonds `subset` of `from` embed into `to` under `options`.
fn embeds(
    from: &Skeleton,
    subset: &[(usize, usize, BondOrder)],
    to: &Skeleton,
    options: &McsOptions,
) -> bool {
    // Atoms in an order where each after the first touches an earlier one.
    let mut atoms: Vec<usize> = vec![subset[0].0];
    while atoms.len()
        < subset
            .iter()
            .flat_map(|&(a, b, _)| [a, b])
            .collect::<HashSet<_>>()
            .len()
    {
        let next = subset
            .iter()
            .find_map(
                |&(a, b, _)| match (atoms.contains(&a), atoms.contains(&b)) {
                    (true, false) => Some(b),
                    (false, true) => Some(a),
                    _ => None,
                },
            )
            .expect("subset is connected");
        atoms.push(next);
    }
    let targets: Vec<usize> = to.element.keys().copied().collect();
    let mut image: HashMap<usize, usize> = HashMap::new();
    #[allow(clippy::too_many_arguments)]
    fn go(
        k: usize,
        atoms: &[usize],
        subset: &[(usize, usize, BondOrder)],
        from: &Skeleton,
        to: &Skeleton,
        targets: &[usize],
        image: &mut HashMap<usize, usize>,
        options: &McsOptions,
    ) -> bool {
        if k == atoms.len() {
            let mapped: HashSet<(usize, usize)> = subset
                .iter()
                .map(|&(a, b, _)| key(image[&a], image[&b]))
                .collect();
            return !options.complete_rings_only || rings_whole(to, &mapped);
        }
        let a = atoms[k];
        for &t in targets {
            if image.values().any(|&u| u == t) || to.element[&t] != from.element[&a] {
                continue;
            }
            if options.ring_matches_ring_only
                && from.ring_atom.contains(&a) != to.ring_atom.contains(&t)
            {
                continue;
            }
            let fits = subset.iter().all(|&(x, y, o)| {
                let other = if x == a {
                    y
                } else if y == a {
                    x
                } else {
                    return true;
                };
                let Some(&u) = image.get(&other) else {
                    return true;
                };
                match to.order.get(&key(t, u)) {
                    Some(&p) => {
                        p == o
                            && (!options.ring_matches_ring_only
                                || from.ring_bond.contains(&key(x, y))
                                    == to.ring_bond.contains(&key(t, u)))
                    }
                    None => false,
                }
            });
            if !fits {
                continue;
            }
            image.insert(a, t);
            if go(k + 1, atoms, subset, from, to, targets, image, options) {
                return true;
            }
            image.remove(&a);
        }
        false
    }
    go(0, &atoms, subset, from, to, &targets, &mut image, options)
}

fn connected(subset: &[(usize, usize, BondOrder)]) -> bool {
    let mut reached: HashSet<usize> = HashSet::from([subset[0].0, subset[0].1]);
    let mut used = vec![false; subset.len()];
    used[0] = true;
    loop {
        let mut grew = false;
        for (i, &(a, b, _)) in subset.iter().enumerate() {
            if !used[i] && (reached.contains(&a) || reached.contains(&b)) {
                used[i] = true;
                reached.insert(a);
                reached.insert(b);
                grew = true;
            }
        }
        if !grew {
            return used.iter().all(|&u| u);
        }
    }
}

/// The size of the largest connected core of `molecules`: most bonds, then
/// most atoms.
fn oracle(molecules: &[MolecularGraph], options: &McsOptions) -> (usize, usize) {
    let skeletons: Vec<Skeleton> = molecules.iter().map(|m| skeleton(m, options)).collect();
    let first = &skeletons[0];
    let n = first.bonds.len();
    assert!(n <= 20, "too many bonds for brute force");
    let mut masks: Vec<u32> = (1..(1u32 << n)).collect();
    masks.sort_by_key(|m| std::cmp::Reverse(m.count_ones()));
    let mut best = (0, 0);
    for mask in masks {
        if (mask.count_ones() as usize) < best.0 {
            break;
        }
        let subset: Vec<_> = (0..n)
            .filter(|i| mask >> i & 1 == 1)
            .map(|i| first.bonds[i])
            .collect();
        let atoms = subset
            .iter()
            .flat_map(|&(a, b, _)| [a, b])
            .collect::<HashSet<_>>()
            .len();
        if (subset.len(), atoms) <= best || !connected(&subset) {
            continue;
        }
        let own: HashSet<(usize, usize)> = subset.iter().map(|&(a, b, _)| (a, b)).collect();
        if options.complete_rings_only && !rings_whole(first, &own) {
            continue;
        }
        if skeletons[1..]
            .iter()
            .all(|other| embeds(first, &subset, other, options))
        {
            best = (subset.len(), atoms);
        }
    }
    best
}

const POOL: &[&str] = &[
    "C1CC1",
    "CC(C)C",
    "CC1CO1",
    "OCC(O)C",
    "c1ccccc1",
    "Cc1ccccc1",
    "Oc1ccccc1C",
    "c1ccncc1",
    "c1ccoc1",
    "C1CCCCC1",
    "C1CCCC1C",
    "OC(=O)CC",
    "OC(=O)c1ccccc1",
    "NC(=O)C=C",
    "C=CC=CC",
    "CC#N",
    "C1CC2CCC1C2",
    "c1ccc2ccccc2c1",
    "C1CCC2CCCCC2C1",
    "OC1CCOC1",
    "CCOCC",
    "CC(=O)OC",
    "N1CCNCC1",
    "CN(C)C=O",
    "C1=CCC=CC1",
    "OCC1OC(O)C(O)C1",
    "CSC",
    "CC(C)(C)C",
    "C1CC1C1CC1",
    "OC(=O)C1CC1",
    "c1cc[nH]c1",
    "O=C1CCCC1",
    "CCCCCC",
    "CC=CC=O",
    "CCNCc1ccccc1",
    "CCNCCc1ccccc1",
    "OCCC1CCCC1",
    "CCCCC1CCCC1O",
];

fn options_to_test() -> Vec<McsOptions> {
    let mut all = Vec::new();
    for bonds in [
        BondComparison::Order,
        BondComparison::AromaticAsSingle,
        BondComparison::Any,
    ] {
        for ring_matches_ring_only in [false, true] {
            for complete_rings_only in [false, true] {
                all.push(McsOptions {
                    atoms: AtomComparison::Elements,
                    bonds,
                    ring_matches_ring_only,
                    complete_rings_only,
                    connected: true,
                });
            }
        }
    }
    all
}

#[test]
fn core_sizes_match_brute_force() {
    let molecules: Vec<MolecularGraph> = POOL
        .iter()
        .map(|s| MolecularGraph::from_smiles_single(s).unwrap())
        .collect();
    // A fixed linear congruential sequence: the same groups every run.
    let mut state: u64 = 20261125;
    let mut next = |bound: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % bound
    };
    let options = options_to_test();
    let mut checked = 0;
    for round in 0..3000 {
        let k = 2 + next(3);
        let group: Vec<MolecularGraph> = (0..k)
            .map(|_| molecules[next(molecules.len())].clone())
            .collect();
        let options = &options[round % options.len()];
        let expected = oracle(&group, options);
        let found = find_common_core(&group, options, None);
        let size = found.as_ref().map_or((0, 0), |c| {
            (c.reference_bonds.len(), c.reference_atoms.len())
        });
        let names: Vec<String> = group.iter().map(|m| m.to_smiles()).collect();
        assert!(found.as_ref().is_none_or(|c| !c.timed_out));
        assert_eq!(size, expected, "{names:?} under {options:?}");
        checked += 1;
    }
    assert_eq!(checked, 3000);
}

/// Groups from a mass spectral library whose largest cores tie on bonds: a
/// ring with substituents and a chain. The chain has an atom more.
#[test]
fn equal_cores_keep_the_one_with_more_atoms() {
    let groups: &[&[&str]] = &[
        &[
            "C#CCCCC(=O)NCc1ccc(OC)c(OC)c1",
            "C#CCCCC(=O)NCCc1ccc(O)c(OC)c1",
            "C#CCCCC(=O)NCc1ccc(OC)cc1OC",
        ],
        &[
            "CCC(C)CNC(=O)c1cccc(C)c1C",
            "CCC(C)CNC(=O)Cc1cccc(C)c1",
            "CCc1ccc(C(=O)NCC(C)CC)cc1",
        ],
    ];
    let options = McsOptions {
        atoms: AtomComparison::Elements,
        bonds: BondComparison::AromaticAsSingle,
        ring_matches_ring_only: true,
        complete_rings_only: true,
        connected: true,
    };
    for group in groups {
        let molecules: Vec<MolecularGraph> = group
            .iter()
            .map(|s| MolecularGraph::from_smiles_single(s).unwrap())
            .collect();
        let found = find_common_core(&molecules, &options, None).unwrap();
        let size = (found.reference_bonds.len(), found.reference_atoms.len());
        assert_eq!(size, oracle(&molecules, &options), "{group:?}");
    }
}
