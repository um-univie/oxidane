//! Stereo tags whose inversion gives the same molecule are taken off by
//! canonization; tags that mean something stay, however symmetric the
//! molecule around them.

use crate::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;

fn canonical(smiles: &str) -> String {
    canonicalize_and_sort_smiles(smiles, true).unwrap()
}

fn has_stereo(smiles: &str) -> bool {
    smiles.contains('@') || smiles.contains('/') || smiles.contains('\\')
}

#[test]
fn tags_on_centres_with_equivalent_ligands_go() {
    for (tagged, plain) in [
        ("C[C@H](C)O", "CC(C)O"),
        ("C[C@@H](C)O", "CC(C)O"),
        ("CC[C@](C)(CC)O", "CCC(C)(O)CC"),
        ("OC[C@H](CO)O", "OCC(O)CO"),
        // The middle carbon of a pentitol whose arms have one configuration.
        (
            "OC[C@@H](O)[C@@H](O)[C@H](O)CO",
            "OC[C@@H](O)C(O)[C@H](O)CO",
        ),
    ] {
        assert_eq!(canonical(tagged), canonical(plain), "{tagged}");
    }
}

#[test]
fn geometry_on_a_double_bond_with_two_equal_substituents_goes() {
    for (tagged, plain) in [
        ("CC/C=C(/C)C", "CCC=C(C)C"),
        ("CC/C=C(\\C)C", "CCC=C(C)C"),
        // A terpenoid's last unit; the inner double bonds keep theirs.
        ("C/C(=C\\CC/C(C)=C/CO)C", "CC(C)=CCC/C(C)=C/CO"),
    ] {
        assert_eq!(canonical(tagged), canonical(plain), "{tagged}");
    }
    assert!(has_stereo(&canonical("C/C(=C\\CC/C(C)=C/CO)C")));
}

#[test]
fn tags_that_mean_something_stay() {
    for (one, other) in [
        // Ring cis/trans: each ring carbon has two equivalent ring arms.
        ("C[C@H]1CC[C@@H](C)CC1", "C[C@H]1CC[C@H](C)CC1"),
        ("C[C@H]1C[C@@H](C)C1", "C[C@H]1C[C@H](C)C1"),
        // Pseudo-asymmetric middle carbon: ribitol and xylitol.
        (
            "OC[C@@H](O)[C@@H](O)[C@@H](O)CO",
            "OC[C@@H](O)[C@H](O)[C@@H](O)CO",
        ),
        // meso and (R,R)-tartaric acid.
        (
            "O[C@H](C(=O)O)[C@@H](O)C(=O)O",
            "O[C@H](C(=O)O)[C@H](O)C(=O)O",
        ),
        ("N[C@@H](C)C(=O)O", "N[C@H](C)C(=O)O"),
        ("C/C=C/C", "C/C=C\\C"),
    ] {
        let (one, other) = (canonical(one), canonical(other));
        assert_ne!(one, other);
        assert!(has_stereo(&one) && has_stereo(&other), "{one} {other}");
        assert_eq!(canonical(&one), one);
    }
}
