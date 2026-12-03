//! The pairwise and multi-molecule searches against brute force.
//!
//! The oracle shares nothing with the searches: it enumerates bond or atom
//! subsets of the first molecule, largest first, and looks for an atom
//! embedding into the others by plain backtracking. Atoms compare by
//! element and aromaticity, bonds by order, which is the whole label for
//! these molecules (no charges, isotopes or stereo). Most pairs below are
//! ones the searches used to get wrong.
use oxidane::graph_algorithms::mcsplit::{
    find_common_edge_subgraph_multi, find_maximum_common_edge_subgraph,
    find_maximum_common_induced_subgraph,
};
use oxidane::molecule::bond::BondOrder;
use oxidane::prelude::*;

const PAIRS: &[[&str; 2]] = &[
    ["C12C3C1C23", "C1CC1C"],
    ["CC1CC1", "C1CC1C"],
    ["C1C2CC21", "CC(C)CC"],
    ["Cc1ccccc1", "c1ccccc1C"],
    ["C1CC1", "CC(C)C"],
    ["CC(C)C", "C1CC1"],
    ["CC1=CC(=C(C=C1)C(I)I)C", "CC1=C2CC(CC2=CC=C1)S"],
    ["CC1=NN(C(=C1F)F)F", "C1=CC=C(C(=C1)CC[Si])[Si]"],
    ["CCC(=N)C1=C(C=NC=C1)N", "C1C2=C3C=CC(=C2C=N1)N3"],
    ["CC(=C(CNC1CC1)Br)C", "C1C=CC=C1C2C=C2"],
    ["C1=CSC(=C1)C(CC#N)N", "CC1=NC=C2CNC(=O)C2=N1"],
    ["C1C(=O)C=CC2=C1N=CS2", "C1=CC(=C(C(=C1CBr)I)I)Br"],
    ["CC1=CC(=CC(=C1O)Br)O", "C1=CSC2=C1NC=C2C(=O)N"],
    ["CC1=NN(C=C1Cl)CC=C", "C1=CSC(=C1)C(CC#N)N"],
    ["CC=NC1=C(C=NN1C)C#N", "CCC1CC(=O)NNC1Cl"],
    ["CC1COCC(N1C)C", "CCC(CC(S)S)N"],
    ["CC(C)C12CC1C(C=C2)C=O", "CC(C)[Al](C(C)C)C(C)C"],
    ["CCC(=O)C1=NSC(=C1O)C", "C1CCC23C(C1)OCCC2O3"],
    ["CC(C)(C1=CCC=C1)N(C)C", "C1CC1COC2COCC2I"],
    ["C1=CC(=C(C=C1O)N=CCl)N", "CN(C)C(=N)C1CC2C1C2"],
    ["C(CC(=O)O)C(CC(F)F)Cl", "CC#CC1C=NC(=O)NC1=O"],
    ["CC(CN1CNC(=S)N=C1)O", "CC(=C)NOCC(=O)C"],
    ["CCCCOC(=O)OCCCl", "CC(C)C1(C2C1(C2)C=C)C"],
    ["CC1=CCC2(C1C(CC2)O)C", "CC1C(OC(O1)CC(C)C)C"],
    ["C1CCC23C(C1)OCCC2O3", "CC1=C(C(=NO1)Cl)C(=O)O"],
    ["CC1COCC(N1C)C", "CC1=NC=C2CNC(=O)C2=N1"],
    ["CC(C)C(C)(C1=CCCO1)O", "CC(=C)NOCC(=O)C"],
    ["C1C=CC=C1C2C=C2", "CC12CC(CC(C1)I)CC2I"],
    ["CCSC1CCCCCC1O", "CCC1=C(C1(CC)CC)C"],
    ["CN1C=C(N=C1)C(CO)(F)F", "CN1C=CC(=C1)S(=O)(=O)C"],
    ["C1=CS(C(=N1)C=O)(O)O", "CCNCCSS"],
    ["CNCC(=O)NCCO", "C1=CC(=CN=C1)C(CC=O)O"],
    ["CCC1=NN=C(S1)C(C)C", "C1C2=C3C=CC(=C2C=N1)N3"],
    ["B1(CC(C2=CC=CC=C21)C)Cl", "CC1=C(C(=NO1)Cl)C(=O)O"],
    ["C#CCCC1=CC(=CN=C1)N", "CC1=C=C=CC(=O)N1"],
    ["CC1=CCC(S1(=O)=O)C(C)C", "CC1COCC(N1C)C"],
    ["CC(CC(C)OC(C)(C)C)O", "CC(C)C(C1C=CC(=O)N1)O"],
    ["CN(C)C(=N)C1CC2C1C2", "C=CC1C(OC(=S)O1)C=C"],
];

/// Pairs whose largest connected cores tie on bonds, one with more atoms:
/// a chain rather than a ring.
const TIES: &[[&str; 2]] = &[
    ["CCCCNCc1ccccc1", "CCCCNCCc1ccccc1"],
    ["OC1CCCCC1CCCC", "CCCCCC1CCCCC1O"],
];

const TRIPLES: &[[&str; 3]] = &[
    ["C1CC1", "CC(C)C", "C1CC1C"],
    ["CC1CC1", "CC(C)C", "C1CC1"],
    ["C1C2CC21", "CC(C)CC", "C1CC1C"],
    ["Cc1ccccc1", "c1ccccc1C", "CCc1ccccc1"],
    ["C1CCCCC1", "CCCCCC", "C1CCCC1C"],
    [
        "C1=CC(=C(C=C1Br)S(=O)O)F",
        "C#CCCC1=CC(=CN=C1)N",
        "C1C2C(C2CO)CN1I",
    ],
    [
        "CC#CC1C=NC(=O)NC1=O",
        "C([SiH2]O[SiH2]C(Cl)(Cl)Cl)(Cl)(Cl)Cl",
        "CCCN[Si](C)(C)O[Si](C)C",
    ],
    [
        "CCCCOC(=O)OCCCl",
        "C1=CC(=C(C=C1Br)S(=O)O)F",
        "CC(C1CC1)C(C(=C)C)N",
    ],
    ["CNN1C=C(N=C1)CC#N", "CC1CCN=CCN=C1", "C(CCO)CC(N)O"],
    [
        "C1CSCC(=O)N1C(=O)O",
        "CCN(CN(C)O)O",
        "C1=CC(=O)N2C(=C1)NC=C2O",
    ],
    [
        "CCC1=C(C1(CC)CC)C",
        "CS(=NI)(=O)C1=CC=CC=C1",
        "CC1=CC(=CC(=C1F)CBr)Cl",
    ],
    [
        "C1=C2C(=CO1)N=C(N2)C=N",
        "C1CSCC(=O)N1C(=O)O",
        "CC1=CC(=C(O1)C)N",
    ],
    [
        "CN1C=CC(=C1)S(=O)(=O)C",
        "CCCCN1N=C(N=N1)Cl",
        "C1=CC(=C(C=C1S(=O)O)O)S",
    ],
    [
        "CC(C)(C1=CCC=C1)N(C)C",
        "C1N=CC(C(=N1)Cl)(C=O)Cl",
        "C1C(=O)CN(CC1=O)CCF",
    ],
    [
        "C(C(O)[SiH2]O[SiH2]O[SiH3])O",
        "CCC1=CNC(C=C1)C",
        "C1CCCC(=O)NC(CC1)O",
    ],
    [
        "CC(=O)C1C(=O)C=C(C1=O)Cl",
        "CC1(COS(=O)O1)Cl",
        "CCC(CC(S)S)N",
    ],
    [
        "C1=CC(=C(C=C1Br)S(=O)O)F",
        "CC1=NN(C=C1Cl)CC=C",
        "C1C=C2C=CC(=CC2=N1)O",
    ],
    [
        "CC1=CC(=CC(=C1F)CBr)Cl",
        "CCCCOCC(Br)Br",
        "CC1(NC(CS1)(C)C(=O)O)C",
    ],
    [
        "C1C=C(CC(=O)C1=O)CCN",
        "CCOC(=O)C(=O)C(C)(C)C",
        "CN1C=C(C(=CC1=O)Br)C#C",
    ],
    ["CC(C)C12CC(C1)CN2", "COCN1CCCC1=O", "C1=C(ON=C1N)CO"],
    [
        "CC(C)C12CC1C(C=C2)C=O",
        "C(CCO)CC(N)O",
        "C1=COC=C1C2=NON=C2",
    ],
];

/// Heavy atoms as `(element, aromatic)`, `order[a][b]` for bonds between
/// them, and the bonds as `(a, b)` with `a < b`.
struct Skeleton {
    atoms: Vec<(u8, bool)>,
    order: Vec<Vec<Option<BondOrder>>>,
    bonds: Vec<(usize, usize)>,
}

fn skeleton(smiles: &str) -> (MolecularGraph, Skeleton) {
    let m = MolecularGraph::from_smiles_single(smiles).unwrap();
    let z = m.atomic_numbers();
    let heavy: Vec<usize> = (0..z.len()).filter(|&i| z[i] != 1).collect();
    let index = |i: usize| heavy.iter().position(|&h| h == i);
    let n = heavy.len();
    let mut atoms: Vec<(u8, bool)> = heavy.iter().map(|&i| (z[i], false)).collect();
    let mut order = vec![vec![None; n]; n];
    let mut bonds = Vec::new();
    for (a, list) in m.atom_bonds().iter().enumerate() {
        for bond in list {
            let (Some(x), Some(y)) = (index(a), index(bond.target())) else {
                continue;
            };
            if bond.bond_order() == BondOrder::Aromatic {
                atoms[x].1 = true;
            }
            order[x][y] = Some(bond.bond_order());
            if x < y {
                bonds.push((x, y));
            }
        }
    }
    (
        m,
        Skeleton {
            atoms,
            order,
            bonds,
        },
    )
}

/// Whether the atoms touched by bonds `chosen` of `a` embed into `b` with
/// every chosen bond landing on a bond of the same order. With `induced`,
/// `chosen` is a set of atoms instead, and bonded and unbonded pairs among
/// them must stay so.
fn embeds(a: &Skeleton, b: &Skeleton, chosen: &[usize], induced: bool) -> bool {
    let atoms: Vec<usize> = if induced {
        chosen.to_vec()
    } else {
        let mut atoms: Vec<usize> = chosen
            .iter()
            .flat_map(|&k| [a.bonds[k].0, a.bonds[k].1])
            .collect();
        atoms.sort_unstable();
        atoms.dedup();
        atoms
    };
    let wanted = |x: usize, y: usize| -> Option<Option<BondOrder>> {
        if induced {
            return Some(a.order[x][y]);
        }
        chosen
            .iter()
            .any(|&k| a.bonds[k] == (x.min(y), x.max(y)))
            .then_some(a.order[x][y])
    };
    let mut image = vec![usize::MAX; a.atoms.len()];
    let mut used = vec![false; b.atoms.len()];
    fn place(
        k: usize,
        atoms: &[usize],
        a: &Skeleton,
        b: &Skeleton,
        wanted: &dyn Fn(usize, usize) -> Option<Option<BondOrder>>,
        image: &mut Vec<usize>,
        used: &mut Vec<bool>,
    ) -> bool {
        let Some(&u) = atoms.get(k) else { return true };
        for v in 0..b.atoms.len() {
            if used[v] || a.atoms[u] != b.atoms[v] {
                continue;
            }
            let fits = atoms[..k]
                .iter()
                .all(|&p| wanted(u, p).is_none_or(|o| b.order[v][image[p]] == o));
            if fits {
                image[u] = v;
                used[v] = true;
                if place(k + 1, atoms, a, b, wanted, image, used) {
                    return true;
                }
                used[v] = false;
            }
        }
        false
    }
    place(0, &atoms, a, b, &wanted, &mut image, &mut used)
}

/// Subsets of `0..n`, largest first.
fn subsets(n: usize) -> Vec<Vec<usize>> {
    let mut all: Vec<Vec<usize>> = (0..1u32 << n)
        .map(|s| (0..n).filter(|&k| s >> k & 1 == 1).collect())
        .collect();
    all.sort_by_key(|s: &Vec<usize>| std::cmp::Reverse(s.len()));
    all
}

fn connected(a: &Skeleton, bonds: &[usize]) -> bool {
    let mut reached = vec![false; bonds.len()];
    let mut stack = vec![0];
    reached[0] = true;
    while let Some(i) = stack.pop() {
        let (p, q) = a.bonds[bonds[i]];
        for (j, &k) in bonds.iter().enumerate() {
            let (r, s) = a.bonds[k];
            if !reached[j] && (p == r || p == s || q == r || q == s) {
                reached[j] = true;
                stack.push(j);
            }
        }
    }
    reached.iter().all(|&r| r)
}

#[test]
fn pairwise_edge_search_finds_the_most_bonds() {
    for [x, y] in PAIRS {
        let ((ma, a), (mb, b)) = (skeleton(x), skeleton(y));
        let want = subsets(a.bonds.len())
            .into_iter()
            .find(|s| !s.is_empty() && embeds(&a, &b, s, false))
            .map_or(0, |s| s.len());
        let got = find_maximum_common_edge_subgraph(&ma, &mb).map_or(0, |r| r.num_bonds());
        assert_eq!(got, want, "{x} {y}");
    }
}

#[test]
fn induced_search_finds_the_most_bonded_atoms() {
    for [x, y] in PAIRS {
        let ((ma, a), (mb, b)) = (skeleton(x), skeleton(y));
        let bonded = |s: &Vec<usize>| {
            s.iter()
                .all(|&u| s.iter().any(|&w| a.order[u][w].is_some()))
        };
        let want = subsets(a.atoms.len())
            .into_iter()
            .find(|s| !s.is_empty() && bonded(s) && embeds(&a, &b, s, true))
            .map_or(0, |s| s.len());
        let got = find_maximum_common_induced_subgraph(&ma, &mb).map_or(0, |r| r.num_atoms());
        assert_eq!(got, want, "{x} {y}");
    }
}

/// Bonds and atoms of the best connected bond set of `a` that every
/// skeleton in `others` holds: most bonds, then most atoms.
fn best_connected_core(a: &Skeleton, others: &[&Skeleton]) -> (usize, usize) {
    let mut best = (0, 0);
    for s in subsets(a.bonds.len()) {
        if s.len() < best.0 || s.is_empty() {
            break;
        }
        let mut atoms: Vec<usize> = s
            .iter()
            .flat_map(|&k| [a.bonds[k].0, a.bonds[k].1])
            .collect();
        atoms.sort_unstable();
        atoms.dedup();
        if (s.len(), atoms.len()) > best
            && connected(a, &s)
            && others.iter().all(|b| embeds(a, b, &s, false))
        {
            best = (s.len(), atoms.len());
        }
    }
    best
}

#[test]
fn multi_search_finds_the_largest_connected_core() {
    for [x, y, z] in TRIPLES {
        let ((ma, a), (mb, b), (mc, c)) = (skeleton(x), skeleton(y), skeleton(z));
        let want = best_connected_core(&a, &[&b, &c]);
        let got = find_common_edge_subgraph_multi(&[ma, mb, mc])
            .map_or((0, 0), |r| (r.num_bonds, r.num_atoms));
        assert_eq!(got, want, "{x} {y} {z}");
    }
}

#[test]
fn connected_core_of_two_has_the_most_bonds_then_atoms() {
    for [x, y] in PAIRS.iter().chain(TIES) {
        let ((ma, a), (mb, b)) = (skeleton(x), skeleton(y));
        let want = best_connected_core(&a, &[&b]);
        let got = find_common_edge_subgraph_multi(&[ma, mb])
            .map_or((0, 0), |r| (r.num_bonds, r.num_atoms));
        assert_eq!(got, want, "{x} {y}");
    }
}
