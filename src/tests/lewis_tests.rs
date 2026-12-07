//! Lewis structures from connectivity and charge.
use crate::graph_algorithms::mol_canonization::{canonize_mol, reorder_molecule};
use crate::molecule::lewis::{
    ChargeSpec, LewisOptions, LewisTracker, assign_lewis_structure, bonds_from_geometry,
};
use crate::prelude::*;

/// The molecule of `smiles` with hydrogens as atoms, no stereo.
fn molecule(smiles: &str) -> MolecularGraph {
    let parts = MolecularGraph::from_smiles(smiles).expect("parses");
    let mut m = MolecularGraph::combine(&parts.iter().collect::<Vec<_>>());
    m.add_hydrogens();
    m.chiral_classes = None;
    m
}

/// Its atoms and bonds only: every order single, no charges, no radicals.
fn skeleton(m: &MolecularGraph) -> MolecularGraph {
    let atoms: Vec<Atom> = m.atomic_numbers().iter().map(|&z| Atom::new(z)).collect();
    let mut s = MolecularGraph::from_atoms(&atoms);
    for (a, bonds) in m.atom_bonds().iter().enumerate() {
        for b in bonds {
            if a < b.target() {
                s.add_bond(a, b.target(), BondOrder::Single);
            }
        }
    }
    s
}

fn reassigned(smiles: &str) -> String {
    let m = molecule(smiles);
    let total: i32 = m.charges().iter().map(|&c| i32::from(c)).sum();
    let g = assign_lewis_structure(
        &skeleton(&m),
        &ChargeSpec::Total(total),
        None,
        &LewisOptions::default(),
    )
    .expect("assigns");
    canonize_mol(&g).to_smiles()
}

/// The familiar structure comes back from atoms, bonds and charge alone.
#[test]
fn familiar_structures_come_back() {
    for smiles in [
        "CC(=O)O",
        "CC(=O)[O-]",
        "C[NH3+]",
        "C[N+](=O)[O-]",
        "CS(C)(=O)=O",
        "[C-]#[O+]",
        "C=[N+]=[N-]",
        "CN=[N+]=[N-]",
        "O=c1cc[nH]cc1",
        "Nc1nc2[nH]cnc2c(=O)[nH]1",
        "[CH3]",
        "C[CH2+]",
        "[O-][n+]1ccccc1",
        "c1cc[cH-]c1",
        "F[P-](F)(F)(F)(F)F",
        "FCl(F)F",
        "ClP([S-])[O-]",
        "CC(=O)Oc1ccccc1C(=O)O",
        "O=C(N)c1ccc(N=[N+]=[N-])cc1[N+](=O)[O-]",
    ] {
        assert_eq!(
            reassigned(smiles),
            canonize_mol(&molecule(smiles)).to_smiles(),
            "{smiles}"
        );
    }
}

/// Renumbering the atoms does not change the structure chosen, also where
/// several cost the same.
#[test]
fn the_structure_does_not_depend_on_atom_order() {
    for smiles in [
        "c1ccc2ccccc2c1",
        "C=CC=CC=C",
        "NC(=[NH2+])N",
        "CC(=O)[O-]",
        "C1=CC=CC=CC=C1",
    ] {
        let m = molecule(smiles);
        let total: i32 = m.charges().iter().map(|&c| i32::from(c)).sum();
        let n = m.len();
        let reference = canonize_mol(
            &assign_lewis_structure(
                &skeleton(&m),
                &ChargeSpec::Total(total),
                None,
                &LewisOptions::default(),
            )
            .unwrap(),
        )
        .to_smiles();
        for shift in 1..n {
            let mut order: Vec<usize> = (0..n).collect();
            order.rotate_left(shift);
            order.reverse();
            let mut shuffled = m.clone();
            reorder_molecule(&mut shuffled, &order);
            let got = canonize_mol(
                &assign_lewis_structure(
                    &skeleton(&shuffled),
                    &ChargeSpec::Total(total),
                    None,
                    &LewisOptions::default(),
                )
                .unwrap(),
            )
            .to_smiles();
            assert_eq!(got, reference, "{smiles}, shift {shift}");
        }
    }
}

/// An odd electron count gives exactly one unpaired electron.
#[test]
fn an_odd_electron_count_gives_one_radical() {
    let m = molecule("C[CH2]");
    let g = assign_lewis_structure(
        &skeleton(&m),
        &ChargeSpec::Total(0),
        None,
        &LewisOptions::default(),
    )
    .unwrap();
    assert_eq!(
        g.radical_states()
            .iter()
            .map(|&r| u32::from(r))
            .sum::<u32>(),
        1
    );
}

/// Charge groups put the charge where they say.
#[test]
fn charge_groups_are_respected() {
    // Ammonia and methanol, the charge on the second molecule's atoms.
    let m = molecule("N.CO");
    let sk = skeleton(&m);
    let oxygen_side: Vec<usize> = (0..m.len())
        .filter(|&a| {
            let comps = m.get_components();
            comps
                .iter()
                .any(|c| c.contains(&a) && c.iter().any(|&x| m.atomic_numbers()[x] == 8))
        })
        .collect();
    // Methanol with one hydrogen fewer would be needed for a closed shell;
    // here the group simply must carry the charge.
    let g = assign_lewis_structure(
        &sk,
        &ChargeSpec::Groups(vec![(oxygen_side.clone(), 1)]),
        None,
        &LewisOptions::default(),
    )
    .unwrap();
    let sum: i32 = oxygen_side.iter().map(|&a| i32::from(g.charges()[a])).sum();
    assert_eq!(sum, 1);
}

/// With a previous structure, a charge that could sit on either of two equal
/// atoms stays where it was.
#[test]
fn a_charge_stays_where_it_was() {
    // The allyl cation: the charge can sit at either end.
    let m = molecule("C=C[CH2+]");
    let sk = skeleton(&m);
    let ends: Vec<usize> = (0..m.len())
        .filter(|&a| {
            m.atomic_numbers()[a] == 6
                && m.atom_bonds()[a]
                    .iter()
                    .filter(|b| m.atomic_numbers()[b.target()] == 6)
                    .count()
                    == 1
        })
        .collect();
    assert_eq!(ends.len(), 2);
    for &end in &ends {
        let mut previous =
            assign_lewis_structure(&sk, &ChargeSpec::Total(1), None, &LewisOptions::default())
                .unwrap();
        // Put the previous charge on `end` by hand.
        for c in previous.charges_mut().iter_mut() {
            *c = 0;
        }
        previous.charges_mut()[end] = 1;
        let g = assign_lewis_structure(
            &sk,
            &ChargeSpec::Total(1),
            Some(&previous),
            &LewisOptions::default(),
        )
        .unwrap();
        assert_eq!(g.charges()[end], 1, "charge left atom {end}");
    }
}

/// A bond between the two cutoffs neither forms nor breaks, and a hydrogen
/// keeps one partner.
#[test]
fn bonds_have_hysteresis() {
    let z = [6u8, 6];
    // C-C single bond radius sum about 1.52 A; 1.95 A is 1.28 times it.
    let far = [[0.0, 0.0, 0.0], [1.95, 0.0, 0.0]];
    assert!(bonds_from_geometry(&z, &far, None, 1.2, 1.35).is_empty());
    assert_eq!(
        bonds_from_geometry(&z, &far, Some(&[(0, 1)]), 1.2, 1.35),
        vec![(0, 1)]
    );
    // A hydrogen between two oxygens keeps the partner it had.
    let z = [8u8, 1, 8];
    let mid = [[0.0, 0.0, 0.0], [1.2, 0.0, 0.0], [2.3, 0.0, 0.0]];
    let kept = bonds_from_geometry(&z, &mid, Some(&[(0, 1)]), 1.2, 1.35);
    assert_eq!(kept, vec![(0, 1)]);
}

/// A tracker carries the structure from frame to frame.
#[test]
fn the_tracker_follows_a_trajectory() {
    let mut tracker = LewisTracker::default();
    // Methyl cation at two slightly different geometries.
    let z = [6u8, 1, 1, 1];
    let frame = |s: f64| {
        [
            [0.0, 0.0, 0.0],
            [1.09 * s, 0.0, 0.0],
            [-0.545 * s, 0.944 * s, 0.0],
            [-0.545 * s, -0.944 * s, 0.0],
        ]
    };
    for s in [1.0, 1.02, 0.98] {
        let g = tracker
            .perceive(&z, &frame(s), &ChargeSpec::Total(1))
            .unwrap();
        assert_eq!(g.charges()[0], 1);
    }
}
