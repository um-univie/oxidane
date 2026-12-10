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
    let query = parse_cxsmarts(&["[#6]"; 12].join(".")).unwrap();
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

/// A compiled pattern skips mappings its symmetry turns into each other, and
/// must still reach every set of atoms and give every mapping when asked.
#[test]
fn compiled_patterns_find_what_bare_patterns_find() {
    use oxidane::io::{CompiledSmarts, MoleculeMatchContext};
    let patterns = [
        "*1~*~*~*~*~*~1",
        "*1~*~*~*~*~1",
        "*~*(~*)(~*)~*",
        "c1ccccc1",
        "C(=O)O",
        "[#6]~[#6]~[#6]",
        "[!#1]1~[!#1]~[!#1]~[!#1]~1",
        "[$(*~[CH2]~[CH2]~*),$(*1~[CH2]~[CH2]1)]",
        "[$([CH3]~*~*~[CH2]~*)]",
        "C1CC1.C1CC1",
        "[O;!R]~C~[O;!R]",
        "N[C@H](C)C(=O)O",
        "*@*!@*@*",
    ];
    let molecules = [
        "c1ccc2ccccc2c1",
        "C1CC1C1CC1",
        "CC(C)(C)C(C)(C)C",
        "OC(=O)CC(=O)O",
        "C1CC2CCC1C2",
        "c1ccc2c(c1)ccc1ccccc12",
        "C1CCC2(CC1)CCCC2",
        "N[C@@H](C)C(=O)O",
        "CCCCCCCC",
        "C12C3C4C1C5C2C3C45",
    ];
    for smiles in molecules {
        let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        let context = MoleculeMatchContext::new(&molecule);
        for source in patterns {
            let pattern = parse_cxsmarts(source).unwrap();
            let compiled = CompiledSmarts::new(pattern.clone());
            let bare = SMARTSMatcher::with_context(&pattern, &molecule, &context);
            let fast = compiled.matcher(&molecule, &context);
            let sets = |mappings: Vec<Vec<usize>>| {
                let mut sets: Vec<Vec<usize>> = mappings
                    .into_iter()
                    .map(|mut atoms| {
                        atoms.sort_unstable();
                        atoms
                    })
                    .collect();
                sets.sort();
                sets.dedup();
                sets
            };
            let mut all_bare = bare.find_mappings(false, usize::MAX);
            let mut all_fast = fast.find_mappings(false, usize::MAX);
            all_bare.sort();
            all_fast.sort();
            assert_eq!(all_fast, all_bare, "{source} on {smiles}");
            assert_eq!(
                sets(fast.find_mappings(true, usize::MAX)),
                sets(bare.find_mappings(true, usize::MAX)),
                "{source} on {smiles}"
            );
            assert_eq!(fast.has_match(), bare.has_match(), "{source} on {smiles}");
            assert_eq!(
                fast.count_mappings(),
                all_bare.len(),
                "{source} on {smiles}"
            );
            assert_eq!(
                bare.count_mappings(),
                all_bare.len(),
                "{source} on {smiles}"
            );
        }
    }
}
