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

/// QM9 molecule 3541 (B3LYP geometry): an oxetane fused into a cage, where the
/// two far atoms of the four-membered ring come within the distance cutoff and
/// one carbon gets five bonds. No Lewis structure fits; leaving out that one
/// long contact gives the GDB-17 graph the geometry was built from.
const QM9_3541: &str = "15
gdb 3541
C -0.0285058724 1.5837289519 -0.0089789934
C 1.5082015778 1.8689951493 -0.0226979615
C 2.0488202086 0.4443154191 0.0126944634
C 1.1429772208 -0.4851854355 -0.8486504492
O 1.3602663086 -1.6116285807 0.069630923
C 1.1501040899 -0.4383420853 0.929029499
C -0.0211341802 0.0600575254 0.0311221006
H -0.5274297878 2.0173165744 0.8632385623
H -0.5345675888 1.9709391206 -0.8987273865
H 1.8261513118 2.4091038199 -0.9198474811
H 1.833265032 2.4556079026 0.842114998
H 3.1223186663 0.2587199698 0.0132819234
H 1.170874412 -0.6868391546 -1.9204724189
H 1.1866268379 -0.5832786889 2.0097255705
H -0.9563389265 -0.4984185981 0.0495868705
";

#[test]
fn a_contact_across_a_strained_ring_is_left_out_when_no_structure_fits() {
    use crate::molecule::lewis::{LOOSE_BOND_RATIO, assign_lewis_structure_from_geometry};
    use chemistry_consts::ElementProperties;
    let path = std::env::temp_dir().join(format!("qm9_3541_{}.xyz", std::process::id()));
    std::fs::write(&path, QM9_3541).unwrap();
    let mut read = MolecularGeometry::from_xyz(&path).unwrap();
    std::fs::remove_file(&path).ok();
    let mut molecule = read.remove(0);

    let positions: Vec<[f64; 3]> = molecule.positions.iter().map(|p| [p.x, p.y, p.z]).collect();
    let bonds = bonds_from_geometry(
        molecule.atomic_numbers(),
        &positions,
        None,
        crate::consts::BOND_TOLERANCE,
        crate::consts::BOND_TOLERANCE,
    );
    let (_, kept) = assign_lewis_structure_from_geometry(
        molecule.atomic_numbers(),
        &positions,
        &bonds,
        &ChargeSpec::Total(0),
        None,
        &LewisOptions::default(),
    )
    .expect("a structure fits once the contact is gone");
    assert_eq!(kept.len() + 1, bonds.len(), "exactly one bond is left out");
    let (a, b) = *bonds.iter().find(|bond| !kept.contains(bond)).unwrap();
    let d = molecule.positions[a].distance(&molecule.positions[b]);
    let sum = molecule.atomic_numbers()[a].covalent_radius().unwrap()
        + molecule.atomic_numbers()[b].covalent_radius().unwrap();
    assert!(
        d / sum >= LOOSE_BOND_RATIO,
        "the bond left out is a long contact"
    );

    molecule.identify_bond_types();
    let expected = MolecularGraph::from_smiles_single("O1C2C3CCC2C13")
        .unwrap()
        .to_canonical_smiles();
    assert_eq!(molecule.to_canonical_smiles(), expected);
}

/// tmQMg complex ACODUR (CSD refcode; DFT geometry from Kneiding et al. 2023):
/// a cyclopentadienyl iron dicarbonyl cyanide, CpFe(CO)2CN. Iron is outside
/// the electron model, so its bonds are dative and it takes the charge the
/// ligands leave: Fe(II) with a cyclopentadienide, a cyanide and two neutral
/// carbonyls, the structure the dataset's xyz2mol_tm SMILES also gives.
const ACODUR: &str = "17\ntmQMg ACODUR\nFe 0.0414 0.0000 -0.0596\nC 1.0368 -0.0024 1.5488\nC 1.0573 -1.2833 -0.6918\nO 1.7069 2.1477 -1.1108\nC 1.0563 1.2861 -0.6878\nC -1.7024 0.7147 -0.9802\nH -1.7233 1.3603 -1.8665\nO 1.7085 -2.1430 -1.1176\nN 1.6160 -0.0040 2.5757\nC -1.6469 -0.0020 1.2255\nH -1.5682 -0.0034 2.3185\nC -1.6672 1.1601 0.3931\nH -1.6439 2.1997 0.7390\nC -1.6668 -1.1618 0.3900\nH -1.6431 -2.2024 0.7331\nC -1.7022 -0.7129 -0.9821\nH -1.7227 -1.3561 -1.8701\n";

#[test]
fn bonds_to_a_metal_are_dative_and_the_metal_takes_the_remaining_charge() {
    let path = std::env::temp_dir().join(format!("acodur_{}.xyz", std::process::id()));
    std::fs::write(&path, ACODUR).unwrap();
    let mut molecule = MolecularGeometry::from_xyz(&path).unwrap().remove(0);
    std::fs::remove_file(&path).ok();
    let start = std::time::Instant::now();
    molecule.identify_bond_types_with_charge(0);
    assert!(
        start.elapsed().as_secs() < 5,
        "a few small searches, not one large one"
    );
    assert_eq!(molecule.charges()[0], 2, "iron(II)");
    let iron_bonds: Vec<BondOrder> = molecule.atom_bonds[0]
        .iter()
        .map(|b| b.bond_order())
        .collect();
    assert!(
        !iron_bonds.is_empty() && iron_bonds.iter().all(|&o| o == BondOrder::CoordinateIn),
        "every bond to iron is dative, towards it"
    );
    let expected = MolecularGraph::from_smiles_single(
        "N#[C-]->[Fe+2]1234(<-[C-]#[O+])(<-[C-]#[O+])<-c5c->1c->2[cH-]->3c->45",
    )
    .unwrap()
    .to_canonical_smiles();
    assert_eq!(molecule.to_canonical_smiles(), expected);
}
