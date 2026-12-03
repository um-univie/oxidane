use oxidane::graph_algorithms::mcsplit::{
    AtomComparison, BondComparison, McsOptions, find_common_core,
};
use oxidane::prelude::*;
use std::time::Duration;

fn mol(s: &str) -> MolecularGraph {
    MolecularGraph::from_smiles_single(s).unwrap()
}

fn fmcs() -> McsOptions {
    McsOptions {
        atoms: AtomComparison::Elements,
        bonds: BondComparison::Order,
        ring_matches_ring_only: true,
        complete_rings_only: true,
        connected: true,
    }
}

#[test]
fn element_comparison_ignores_stereo_and_charge() {
    let a = mol("N[C@@H](C)C(=O)O");
    let b = mol("N[C@H](C)C(=O)[O-]");
    let exact = find_common_core(&[a.clone(), b.clone()], &McsOptions::default(), None).unwrap();
    let loose = find_common_core(
        &[a, b],
        &McsOptions {
            atoms: AtomComparison::Elements,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert!(loose.reference_bonds.len() > exact.reference_bonds.len());
    assert_eq!(loose.reference_bonds.len(), 5);
}

#[test]
fn connected_core_is_one_piece() {
    // Two shared pieces (phenyl and an ethyl ester) separated by different linkers.
    let a = mol("c1ccccc1CCCOC(=O)CC");
    let b = mol("c1ccccc1NNNNOC(=O)CC");
    let core = find_common_core(&[a.clone(), b], &fmcs(), None).unwrap();
    let (smarts, order) = core.smarts(&a, &fmcs());
    assert!(!smarts.contains('.'), "{smarts}");
    assert_eq!(order.len(), core.reference_atoms.len());
}

#[test]
fn partial_rings_are_dropped() {
    // Cyclohexane vs hexane: no complete ring is shared, and ring bonds may
    // not match chain bonds.
    assert!(find_common_core(&[mol("C1CCCCC1"), mol("CCCCCC")], &fmcs(), None).is_none());
    // Tetralin vs indane: the benzene ring survives, the cut aliphatic ring does not.
    let a = mol("c1ccc2CCCCc2c1");
    let core = find_common_core(&[a.clone(), mol("c1ccc2CCCc2c1")], &fmcs(), None).unwrap();
    assert_eq!(core.reference_atoms.len(), 6);
    assert!(core.smarts(&a, &fmcs()).0.matches(':').count() >= 6);
}

#[test]
fn any_bond_comparison_writes_tilde() {
    let a = mol("C=CC");
    let core = find_common_core(
        &[a.clone(), mol("CCC")],
        &McsOptions {
            atoms: AtomComparison::Elements,
            bonds: BondComparison::Any,
            connected: true,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    assert_eq!(
        core.smarts(
            &a,
            &McsOptions {
                bonds: BondComparison::Any,
                atoms: AtomComparison::Elements,
                ..Default::default()
            }
        )
        .0,
        "[#6]~[#6]~[#6]"
    );
}

#[test]
fn an_expired_budget_still_answers() {
    let steroid = "CC(CCC(=O)O)C1CCC2C1(CCC3C2CCC4C3(CCC(C4)O)C)C";
    let others = [
        "CC(CCC(=O)O)C1CCC2C1(CCC3C2C(CC4C3(CCC(C4)O)C)O)C",
        "CC(CCC(=O)NCCS(=O)(=O)O)C1CCC2C1(CCC3C2CCC4C3(CCC(C4)O)C)C",
    ];
    let mut ms = vec![mol(steroid)];
    ms.extend(others.iter().map(|s| mol(s)));
    let core = find_common_core(&ms, &fmcs(), Some(Duration::ZERO)).unwrap();
    assert!(core.timed_out);
    assert!(!core.reference_bonds.is_empty());
    let full = find_common_core(&ms, &fmcs(), None).unwrap();
    assert!(!full.timed_out);
    assert!(full.reference_bonds.len() >= core.reference_bonds.len());
}

#[test]
fn smarts_round_trips_onto_every_input() {
    let inputs = [
        "Oc1ccc(CC(N)C(=O)O)cc1",
        "Nc1ccc(CC(N)C(=O)O)cc1",
        "c1ccc(CC(N)C(=O)O)cc1",
    ];
    let ms: Vec<_> = inputs.iter().map(|s| mol(s)).collect();
    let core = find_common_core(&ms, &fmcs(), None).unwrap();
    let (smarts, order) = core.smarts(&ms[0], &fmcs());
    let query = oxidane::io::parse_cxsmarts(&smarts).unwrap();
    assert_eq!(query.atoms.len(), order.len());
    for m in &ms {
        assert!(
            oxidane::io::SMARTSMatcher::new(&query, m)
                .find_mappings(true, 1)
                .len()
                == 1,
            "{smarts} in {}",
            m.to_smiles()
        );
    }
}

#[test]
fn core_of_all_does_not_depend_on_order() {
    // The first two share a benzene ring, which pairwise reduction keeps and
    // the third lacks; the carboxylic acid common to all three is only found
    // by searching all three at once.
    let inputs = [
        "C1=CC2=C(C=C1)NC(=CC2=O)C(=O)O",
        "O=C(O)[C@@H]1OCCO[C@@H]1c1ccccc1",
        "O=C(O)c1cnc(-n2ccnc2)cc1",
    ];
    for order in [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1]] {
        let ms: Vec<_> = order.iter().map(|&i| mol(inputs[i])).collect();
        let core = find_common_core(&ms, &fmcs(), None).unwrap();
        assert!(!core.timed_out);
        assert_eq!(core.reference_bonds.len(), 3, "order {order:?}");
    }
}

#[test]
fn a_triangle_is_not_a_star() {
    // Cyclopropane's three bonds pairwise share an atom, as do the three
    // bonds of isobutane's centre: same line graph, different molecules.
    let options = McsOptions {
        atoms: AtomComparison::Elements,
        ..Default::default()
    };
    let ms = [mol("C1CC1"), mol("CC(C)C")];
    let core = find_common_core(&ms, &options, None).unwrap();
    assert_eq!(core.reference_bonds.len(), 2);
    let ms = [mol("CC(C)C"), mol("C1CC1"), mol("CC(C)C")];
    let core = find_common_core(&ms, &options, None).unwrap();
    assert_eq!(core.reference_bonds.len(), 2);
}
