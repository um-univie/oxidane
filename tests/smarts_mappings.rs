use oxidane::io::{SMARTSMatcher, parse_cxsmarts};
use oxidane::prelude::*;

#[test]
fn mappings_preserve_query_order() {
    let molecule = MolecularGraph::from_smiles_single("CCO").unwrap();
    let query = parse_cxsmarts("OC").unwrap();
    let matcher = SMARTSMatcher::new(&query, &molecule);
    assert_eq!(matcher.find_mappings(true, 10), vec![vec![2, 1]]);
    assert!(matcher.find_mappings(false, 0).is_empty());
}

#[test]
fn symmetry_uniqueness_and_limits() {
    let molecule = MolecularGraph::from_smiles_single("c1ccccc1").unwrap();
    let query = parse_cxsmarts("c1ccccc1").unwrap();
    let matcher = SMARTSMatcher::new(&query, &molecule);
    assert_eq!(matcher.find_mappings(false, 100).len(), 12);
    assert_eq!(matcher.find_mappings(true, 100).len(), 1);
    assert_eq!(matcher.find_mappings(false, 5).len(), 5);
}

#[test]
fn uniqueness_is_by_atom_set_not_overlap() {
    let molecule = MolecularGraph::from_smiles_single("CCC").unwrap();
    let query = parse_cxsmarts("CC").unwrap();
    let matcher = SMARTSMatcher::new(&query, &molecule);
    assert_eq!(matcher.find_mappings(false, 100).len(), 4);
    assert_eq!(matcher.find_mappings(true, 100).len(), 2);
}

#[test]
fn a_limit_stops_a_combinatorial_search() {
    let molecule = MolecularGraph::from_smiles_single("CCCCCCCCCCCC").unwrap();
    let query = parse_cxsmarts(&vec!["[#6]"; 12].join(".")).unwrap();
    // Enumerating first and truncating afterwards would visit 12! mappings.
    assert_eq!(
        SMARTSMatcher::new(&query, &molecule)
            .find_mappings(false, 2)
            .len(),
        2
    );
}

#[test]
fn mappings_keep_stereo_and_recursive_predicates() {
    let molecule = MolecularGraph::from_smiles_single("C[C@H](F)O").unwrap();
    for (pattern, count) in [("C[C@H](F)O", 1), ("C[C@@H](F)O", 0), ("[$([OX2H1])]", 1)] {
        let query = parse_cxsmarts(pattern).unwrap();
        assert_eq!(
            SMARTSMatcher::new(&query, &molecule)
                .find_mappings(false, 100)
                .len(),
            count
        );
    }
}

#[test]
fn ignoring_stereo_drops_double_bond_geometry() {
    let molecule = MolecularGraph::from_smiles_single("c1ccccc1/C=C/C").unwrap();
    let query = parse_cxsmarts("c/C=C\\C").unwrap();
    let matcher = SMARTSMatcher::new(&query, &molecule);
    assert!(matcher.find_mappings(true, 10).is_empty());
    assert_eq!(matcher.ignoring_stereo().find_mappings(true, 10).len(), 1);
}
