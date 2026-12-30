//! Inputs that used to crash the process: each now parses, or is refused
//! with an error.

use crate::atom::Atom;
use crate::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use crate::io::{InChIError, parse_sdf_file, to_dot_file};
use crate::molecule::MolecularGeometry;
use crate::molecule::base::MoleculeCore;
use crate::molecule::molecular_graph::SplitError;
use crate::molecule::reaction::ReactionSmarts;
use crate::molecule::rule_algebra::ExactRuleError;
use crate::prelude::*;
use std::io::Cursor;

#[test]
fn a_property_line_with_a_huge_count_is_read_without_reserving_it() {
    let pentene = std::fs::read_to_string("tests/pentene.sdf").unwrap();
    let hostile = pentene.replacen("M  END", "M  CHG 99999999999999999\nM  END", 1);
    assert_eq!(parse_sdf_file(Cursor::new(hostile)).unwrap().len(), 1);
}

#[test]
fn a_five_coordinate_atom_with_no_axis_is_not_chiral_and_does_not_panic() {
    let pentene = std::fs::read_to_string("tests/pentene.sdf").unwrap();
    let five = pentene.replacen("\n  2  8  1  0", "\n  1  8  1  0", 1);
    assert_ne!(five, pentene);
    assert_eq!(parse_sdf_file(Cursor::new(five)).unwrap().len(), 1);
}

#[test]
fn hostile_inchis_are_errors() {
    for inchi in [
        "InChI=1S/CH4/é",
        "InChI=1S/CH4/h99999999999*1H4",
        "InChI=1S/CH4/h1H4/p+2000000000",
        "InChI=1S/999999999999C",
        "InChI=1S/C4000000000",
        "InChI=1S/C2H2/c1-2/h1H4294967295,2H4294967295",
        "InChI=1S/H4294967295H1",
        "InChI=1S/CH4/h1H4/i1D4294967295D1",
        "InChI=1S/CH4/h1H4/i1T4294967296",
        "InChI=1S/CH4/h1H4/q+200",
        "InChI=1S/CH4/h1H4/i1+99999999999",
        "InChI=1S/CH4/h1H4/i1-20",
        "InChI=1S/CH4/h1H4/i1+70000",
    ] {
        assert!(MolecularGraph::from_inchi(inchi).is_err(), "{inchi}");
    }
    // Within the limits, the same layers still read.
    assert!(MolecularGraph::from_inchi("InChI=1S/CH4/h1H4/i1D4").is_ok());
    assert!(MolecularGraph::from_inchi("InChI=1S/CH4/h1H4/i1+1").is_ok());
    assert!(matches!(
        MolecularGraph::from_inchi("InChI=1S/C40000"),
        Err(InChIError::Unsupported(_))
    ));
}

/// A GML rule with one node labelled `label`.
fn rule_with_label(label: &str) -> String {
    format!(
        r#"rule [ ruleID "r" left [ node [ id 1 label "{label}" ] ] right [ node [ id 1 label "{label}" ] ] ]"#
    )
}

#[test]
fn hostile_gml_rules_are_errors() {
    for label in ["Cé", "C-128-", "C-1-", "C+-1", "é"] {
        assert!(
            ReactionSmarts::from_gml(&rule_with_label(label)).is_err(),
            "{label}"
        );
    }
    assert!(ReactionSmarts::from_gml(&rule_with_label("O-")).is_ok());
    assert!(ReactionSmarts::from_gml(&rule_with_label("Fe2+")).is_ok());
    assert!(ReactionSmarts::from_gml(&"a [ ".repeat(200_000)).is_err());
}

#[test]
fn long_chains_write_and_drop_on_a_small_stack() {
    // rayon's and std's default thread stack; the writer used to recurse
    // once per atom and overflowed this at about 4000.
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(|| {
            let chain = "C".repeat(30_000);
            let molecule = MolecularGraph::from_smiles_single(&chain).unwrap();
            assert_eq!(molecule.to_smiles(), chain);
            assert_eq!(molecule.get_smiles_path().len(), 30_000);
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn a_ring_closure_between_bonded_atoms_is_an_error() {
    for smiles in ["C1C1", "C1[C@@H]1F", "F[C@@H]1C1", "C1[C@@H]1C", "C=1CC#1"] {
        assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
    }
    // Directional marks read opposite ways at the two ends of one bond.
    assert!(MolecularGraph::from_smiles("C/1=C/CCCC/1").is_ok());
    assert!(MolecularGraph::from_smiles("C=1CCC=1").is_ok());
}

#[test]
fn a_ring_bond_across_a_dot_is_added_once() {
    for (smiles, expected) in [
        ("C1CC.C1", "CCCC"),
        ("C1CCC.C1", "CCCCC"),
        ("CC1.C1", "CCC"),
        ("C1.C1", "CC"),
    ] {
        assert_eq!(
            canonicalize_and_sort_smiles(smiles, false).unwrap(),
            canonicalize_and_sort_smiles(expected, false).unwrap(),
            "{smiles}"
        );
    }
}

#[test]
fn composing_past_the_step_limit_gives_up_instead_of_running_for_hours() {
    // An eight-ring rule with its own inverse ran past two minutes. The
    // limit is checked here with a small budget so the test stays fast in a
    // debug build; the default allows seven times what a six-ring needs.
    let ring = "[C:1]1-[C:2]-[C:3]-[C:4]-[C:5]-[C:6]-[C:7]-[C:8]-1";
    let smarts = ReactionSmarts::parse_dpo(&format!("{ring}>>{ring}")).unwrap();
    let rule = smarts.to_exact().unwrap();
    let inverse = smarts.inverse().unwrap().to_exact().unwrap();
    assert!(matches!(
        rule.compose_within(&inverse, 2_000),
        Err(ExactRuleError::TooManyOverlaps)
    ));
    let small = ReactionSmarts::parse_dpo("[C:1]1-[C:2]-[C:3]-1>>[C:1]1-[C:2]-[C:3]-1").unwrap();
    let forth = small.to_exact().unwrap();
    let back = small.inverse().unwrap().to_exact().unwrap();
    assert!(forth.compose_within(&back, 2_000).is_ok());
}

#[test]
fn a_dot_file_that_cannot_be_written_is_an_error() {
    let molecule = MolecularGraph::from_smiles_single("F/C=C/F").unwrap();
    assert!(to_dot_file(&molecule, Some("/nonexistent-directory/x.dot")).is_err());
}

#[test]
fn a_missing_xyz_file_is_an_error() {
    assert!(MolecularGeometry::from_xyz("tests/no-such-file.xyz").is_err());
}

#[test]
fn coordinates_past_the_grid_still_bond() {
    let carbon = |x: f64| Atom::new(6).with_position((x, 0.0, 0.0));
    let molecule = MolecularGeometry::from_atoms(&[
        carbon(3e19),
        carbon(3e19 + 1.0),
        carbon(0.0),
        carbon(1.5),
    ]);
    assert_eq!(molecule.atom_bonds()[2].len(), 1);
}

#[test]
fn subgraph_refuses_atoms_out_of_range_or_named_twice() {
    let molecule = MolecularGraph::from_smiles_single("F[C@](Cl)(Br)I").unwrap();
    assert!(matches!(
        molecule.subgraph(&[0, 99]),
        Err(SplitError::InvalidAtomIndex(99))
    ));
    assert!(matches!(
        molecule.subgraph(&[0, 0, 1]),
        Err(SplitError::OverlappingGroups(0))
    ));
    assert!(molecule.subgraph(&[1, 0]).is_ok());
}

/// Inputs found by coverage-guided fuzzing (`fuzz/`), minimized. Each read to
/// a molecule no SMILES could spell back, panicked, or ran for half a minute.
mod fuzzing_finds {
    use super::*;

    fn stable(smiles: &str) {
        let once = canonicalize_and_sort_smiles(smiles, true).expect("parses");
        let twice = canonicalize_and_sort_smiles(&once, true).expect("reparses");
        assert_eq!(once, twice, "{smiles}");
    }

    #[test]
    fn a_bare_symbol_outside_the_organic_subset_is_refused() {
        for smiles in ["CH", "CHC", "NH", "YK", "C[Si]CH"] {
            assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
        }
        for smiles in ["Cl", "BrCCl", "c1ccccc1", "*C", "[H]", "C[Si](C)C"] {
            assert!(MolecularGraph::from_smiles(smiles).is_ok(), "{smiles}");
        }
    }

    #[test]
    fn a_bracket_without_an_element_is_refused() {
        for smiles in ["[&H]", "[?@@H]", "C[-H]", "[0:H]", "CH[Cl][2|H]"] {
            assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
        }
    }

    #[test]
    fn an_aromatic_atom_left_between_valences_is_refused() {
        assert!(MolecularGraph::from_smiles(r"C([N]pppp1(C(P(C)C)))/C=C\C=1").is_err());
    }

    #[test]
    fn bracket_aromatic_radicals_are_recounted_after_localizing() {
        stable("C1pp[b]*[b]1");
        stable("[c]1ccccc1");
    }

    #[test]
    fn both_ends_of_a_marked_ring_closure_agree() {
        stable(r"[H]\C/[b-]1:[C]=C:C/1=S");
        stable(r"C[C@H]\\C/[b-]1:[13C]=C:C/1=CSC");
    }

    #[test]
    fn a_degenerate_octahedron_gets_no_class() {
        let file = std::fs::read("tests/fuzz/degenerate_octahedron.sdf").unwrap();
        if let Ok(entries) = parse_sdf_file(Cursor::new(file))
            && let Ok(molecules) = MolecularGeometry::from_sdf_entries(entries)
        {
            for molecule in molecules {
                let _ = molecule.to_smiles();
            }
        }
    }

    #[test]
    fn a_formula_without_connections_is_refused_at_once() {
        let started = std::time::Instant::now();
        assert!(matches!(
            MolecularGraph::from_inchi("InChI=1S/C3000"),
            Err(InChIError::Inconsistent(_))
        ));
        assert!(started.elapsed() < std::time::Duration::from_secs(1));
        assert!(MolecularGraph::from_inchi("InChI=1S/CH4/h1H4").is_ok());
    }

    #[test]
    fn a_direction_mark_cannot_share_a_ring_closure_with_a_multiple_bond() {
        assert!(MolecularGraph::from_smiles("CC$1CCC/1=C/C").is_err());
        stable(r"C1**1#C/1=C/******11**1");
        stable(r"C/C=C1/CCC$1C");
    }

    #[test]
    fn chlorine_and_bromine_letters_must_be_adjacent() {
        for smiles in ["C$l", "CC$l", "C=l", "B/r"] {
            assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
        }
        stable("ClCBr");
    }

    #[test]
    fn an_over_valent_atom_written_aromatic_reads_back() {
        stable("C$C1=CC=CC=C1");
        assert!(MolecularGraph::from_smiles("C1:IC=I1").is_err());
    }

    #[test]
    fn a_hydrogen_stereocentre_does_not_panic() {
        stable("[S](C(C)[H@](C)C)[S](C(C))[H@](C)C");
    }

    #[test]
    fn bridging_hydrogens_are_vertices() {
        stable("C1N([H](C2=CC=CC=C21)[C]34CC4N3(O)C5C(C5))");
        stable("B1[H]B[H]1");
    }

    #[test]
    fn higher_order_stereo_with_two_ring_closures_is_written_as_read() {
        for smiles in [
            "C[P@]12(F)CC1CC2O",
            "C[Br@H]12CC1CC2O",
            "C[Co@OH5]12(F)(Cl)CC1CC2O",
            "F[Pt@SP1]12CC1CC2",
        ] {
            stable(smiles);
        }
    }

    #[test]
    fn an_unpaired_cis_trans_class_does_not_colour_the_labelling() {
        stable("C3(CC3)N4[C]5[C]6[C@H]([C]54)=[C@H]6");
    }

    #[test]
    fn semipolar_writings_of_one_compound_agree() {
        // Spellings of one semipolar bond: one normalized tautomer.
        let rules = crate::molecule::tautomer::TautomerRules::new();
        let canon =
            |s: &str| crate::molecule::tautomer::normalized_smiles(s, &rules).expect("parses");
        for group in [
            &["CC[S-](=O)=O", "CCS(=O)[O-]", "CC[S+]([O-])[O-]"][..],
            &["CS(=[18O])(=[18O])[O-]", "CS(=[18O])(=O)[18O-]"][..],
            &[
                "Cc1ccc(cc1)S(=O)(=O)[N-]",
                "Cc1ccc(cc1)[S+2]([N-])([O-])[O-]",
            ][..],
            &["C[C@H]1CCC[S@@+]1[O-]", "C[C@H]1CCC[S@@+]1[O-]"][..],
        ] {
            let first = canon(group[0]);
            for other in &group[1..] {
                assert_eq!(canon(other), first, "{other}");
            }
            stable(group[0]);
        }
    }

    #[test]
    fn semipolar_bonds_to_substituted_anions_have_one_form() {
        // A sulfoximine or an iminophosphorane whose nitrogen carries a
        // substituent: every spelling gives one key, one normalized tautomer
        // and one parent.
        use crate::molecule::mass_spec::{ParentOptions, parent_smiles};
        use crate::molecule::tautomer::{normalized_smiles, tautomer_key_from_smiles};
        let rules = crate::molecule::tautomer::TautomerRules::new();
        let options = ParentOptions::default();
        let levels = |s: &str| {
            (
                tautomer_key_from_smiles(s, &rules).expect("parses"),
                normalized_smiles(s, &rules).expect("parses").to_string(),
                parent_smiles(s, &options).expect("parses"),
            )
        };
        for group in [
            &["CS(C)(=O)=NC", "C[S+](C)(=O)[N-]C", "C[S+2](C)([O-])[N-]C"][..],
            &["CS(C)(=O)=N", "C[S+](C)(=O)[NH-]"][..],
            &["CP(C)(C)=NC", "C[P+](C)(C)[N-]C"][..],
            &["CP(C)(C)=N", "C[P+](C)(C)[NH-]"][..],
        ] {
            let first = levels(group[0]);
            for other in &group[1..] {
                assert_eq!(levels(other), first, "{other}");
            }
            stable(group[0]);
        }
    }

    #[test]
    fn a_remaining_charge_on_terminal_chalcogens_stays_on_the_most_electronegative() {
        // One charge, an oxide and a sulfide on one sulfur: the semipolar form
        // folds the sulfur, as the tautomer model would place the charge.
        let separated = MolecularGraph::from_smiles_single("C[S+]([O-])[S-]").unwrap();
        let expected = MolecularGraph::from_smiles_single("CS(=S)[O-]").unwrap();
        assert_eq!(
            crate::molecule::tautomer::semipolar_normal_form(&separated).to_canonical_smiles(),
            expected.to_canonical_smiles()
        );
    }

    #[test]
    fn a_polysulfide_chain_keeps_its_key_when_normalized() {
        // An anionic sulfur inside the chain is no end of a semipolar bond.
        use crate::molecule::tautomer::{normalized_smiles, tautomer_key_from_smiles};
        let rules = crate::molecule::tautomer::TautomerRules::new();
        for smiles in [
            "CO[S-](=S)=S(=S)=S(=S)=S",
            "CS(=S(=S)=S(=S)=S(=S)=[S-](=S)I)C",
            "CCCCO[S-](=S)=S(=S)=S(=S)=S=S",
            "CS[S-](=S)=S(=S)=S(=S)=S",
            "CCCO[S-](=S)=S(=S)=S(=S)=S",
        ] {
            let normalized = normalized_smiles(smiles, &rules)
                .expect("parses")
                .to_string();
            assert_eq!(
                tautomer_key_from_smiles(&normalized, &rules).expect("parses"),
                tautomer_key_from_smiles(smiles, &rules).expect("parses"),
                "{smiles}"
            );
        }
    }

    #[test]
    fn semipolar_bonds_in_rings_and_at_imines_have_one_form() {
        // Spellings of one semipolar bond: one normalized tautomer.
        let rules = crate::molecule::tautomer::TautomerRules::new();
        let canon =
            |s: &str| crate::molecule::tautomer::normalized_smiles(s, &rules).expect("parses");
        for group in [
            &[
                "O=S1c2ccccc2-c2ccccc12",
                "[O-][s+]1c2ccccc2c2ccccc12",
                "[O-][S+]1c2ccccc2-c2ccccc12",
            ][..],
            &[
                "O=s1cccc1",
                "[O-][s+]1cccc1",
                "O=S1C=CC=C1",
                "[O+]#[S-]1C=CC=C1",
            ][..],
            &["CS(C)(=O)=NC", "C[S+](C)([O-])=NC"][..],
            &["O=n1ccccc1", "[O-][n+]1ccccc1"][..],
        ] {
            let first = canon(group[0]);
            for other in &group[1..] {
                assert_eq!(canon(other), first, "{other}");
            }
            stable(group[0]);
        }
    }

    #[test]
    fn a_lone_pair_centre_is_not_written_first() {
        let once = canonicalize_and_sort_smiles("CC1=CC=C(C=C1)[S@@](=O)C", true).unwrap();
        assert!(!once.starts_with("[S"), "{once}");
    }

    #[test]
    fn an_over_valent_atom_is_not_aromatic() {
        stable(r"C(C1C(C1)C21(C[te]1)OC2(C23(CC3))C4(CC4)C5(C(C2NC3=C(C3))[CH]4=CC=C(C=C45C)))");
        stable("c1ccc2c(c1)ccc1ccccc12");
    }

    #[test]
    fn a_selenophosphonate_centre_survives_renumbering() {
        use crate::graph_algorithms::mol_canonization::{canonize_mol, reorder_molecule};
        let smiles = "C1=CC=C(C=C1)[P@](=[Se])(F)[Se-]";
        let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
        let canonical = canonize_mol(&molecule).to_smiles();
        let n = molecule.len();
        for shift in 1..n {
            let order: Vec<usize> = (0..n).map(|i| (i + shift) % n).collect();
            let mut permuted = molecule.clone();
            reorder_molecule(&mut permuted, &order);
            let again = MolecularGraph::from_smiles_single(&permuted.to_smiles()).unwrap();
            assert_eq!(canonize_mol(&again).to_smiles(), canonical, "shift {shift}");
        }
    }

    #[test]
    fn aromaticity_is_independent_of_atom_order() {
        use crate::graph_algorithms::mol_canonization::reorder_molecule;
        use crate::molecule::aromaticity::default_aromaticity_model;
        // A four- and a nine-membered ring whose 4n + 2 envelope only an
        // exhaustive cycle search finds; the seed-based search missed it in
        // 7 of 200 numberings.
        let smiles = "*1=C(C(=C(C(C1)C1CC1)C1=CC=CC=C0)C1=CC=CC=C1)C1=CC=CC=C0";
        let base = MolecularGraph::from_smiles_single_raw(smiles).unwrap();
        let count = |m: &MolecularGraph| {
            (0..m.len())
                .flat_map(|a| {
                    m.atom_bonds()[a]
                        .iter()
                        .filter(move |b| b.bond_order() == BondOrder::Aromatic && a < b.target())
                })
                .count()
        };
        let mut seen = std::collections::BTreeSet::new();
        let n = base.len();
        for shift in 0..n {
            for reverse in [false, true] {
                let mut order: Vec<usize> = (0..n).map(|i| (i * 7 + shift) % n).collect();
                if reverse {
                    order.reverse();
                }
                let mut m = base.clone();
                reorder_molecule(&mut m, &order);
                let _ = m.aromatize(default_aromaticity_model(), None, false);
                seen.insert(count(&m));
            }
        }
        assert_eq!(seen.len(), 1, "{seen:?}");
        stable(smiles);
    }

    #[test]
    fn a_non_ascii_smarts_is_refused() {
        assert!(crate::io::parse_cxsmarts("[$(C[H:J2.C\u{B938}I)]").is_err());
    }
}
