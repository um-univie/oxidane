//! The searches against brute force.
//!
//! The oracle shares nothing with the searches: it enumerates bond or atom
//! subsets of the first molecule, largest first, and looks for an atom
//! embedding into the others by plain backtracking. Atoms compare by
//! element and aromaticity, bonds by order, which is the whole label for
//! these molecules (no charges, isotopes or stereo). Most pairs below are
//! ones the searches used to get wrong.
use oxidane::graph_algorithms::mcsplit::{
    find_maximum_common_edge_subgraph, find_maximum_common_induced_subgraph,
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
