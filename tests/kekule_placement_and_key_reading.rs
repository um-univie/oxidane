//! Canonical SMILES independent of the Kekulé placement, and tautomer keys read
//! back into structures.
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use oxidane::io::SmilesParseOptions;
use oxidane::molecule::bond::BondOrder;
use oxidane::molecule::experimental::MoleculeExperimental;
use oxidane::molecule::pi_system::pi_demands;
use oxidane::molecule::tautomer::{TautomerRules, tautomer_key, tautomer_key_from_smiles};
use oxidane::molecule::tautomer_key_reader::{
    structure_from_tautomer_key, structure_from_tautomer_key_within,
};
use oxidane::prelude::*;
use std::collections::BTreeSet;

/// Every Kekulé structure (up to `limit`) of the conjugated atoms that need one
/// π bond, each written in input order and canonicalized.
fn canonical_forms_over_kekule_structures(smiles: &str, limit: usize) -> BTreeSet<String> {
    let options = SmilesParseOptions {
        aromaticity: None,
        ..SmilesParseOptions::default()
    };
    let mut molecule = MolecularGraph::from_smiles_single_with(smiles, options).unwrap();
    molecule.kekulize().unwrap();
    let n = molecule.len();
    let demand = pi_demands(&molecule);
    let mut double_inside = vec![0u8; n];
    let mut outside = vec![0u8; n];
    let mut edges = Vec::new();
    for atom in 0..n {
        for bond in &molecule.atom_bonds()[atom] {
            let (target, order) = (bond.target(), bond.bond_order());
            if demand[atom] == 1
                && demand[target] == 1
                && matches!(order, BondOrder::Single | BondOrder::Double)
            {
                if order == BondOrder::Double {
                    double_inside[atom] += 1;
                }
                if atom < target {
                    edges.push((atom, target));
                }
            } else if matches!(order, BondOrder::Double | BondOrder::Triple) {
                outside[atom] += 1;
            }
        }
    }
    let matched: Vec<bool> = (0..n)
        .map(|a| demand[a] == 1 && double_inside[a] == 1 && outside[a] == 0)
        .collect();
    edges.retain(|&(a, b)| matched[a] && matched[b]);
    let atoms: Vec<usize> = (0..n).filter(|&a| matched[a]).collect();
    let mut structures = Vec::new();
    fn walk(
        atoms: &[usize],
        edges: &[(usize, usize)],
        partner: &mut Vec<Option<usize>>,
        out: &mut Vec<Vec<Option<usize>>>,
        limit: usize,
    ) {
        if out.len() >= limit {
            return;
        }
        let Some(&first) = atoms.iter().find(|&&a| partner[a].is_none()) else {
            out.push(partner.clone());
            return;
        };
        for &(a, b) in edges {
            let other = if a == first {
                b
            } else if b == first {
                a
            } else {
                continue;
            };
            if partner[other].is_none() {
                partner[first] = Some(other);
                partner[other] = Some(first);
                walk(atoms, edges, partner, out, limit);
                partner[first] = None;
                partner[other] = None;
            }
        }
    }
    walk(&atoms, &edges, &mut vec![None; n], &mut structures, limit);
    let mut forms = BTreeSet::new();
    for structure in structures {
        let mut copy = molecule.clone();
        for &(a, b) in &edges {
            let order = if structure[a] == Some(b) {
                BondOrder::Double
            } else {
                BondOrder::Single
            };
            for (from, to) in [(a, b), (b, a)] {
                for bond in copy.atom_bonds_mut()[from].iter_mut() {
                    if bond.target() == to {
                        bond.bond_order = order;
                    }
                }
            }
        }
        forms.insert(canonicalize_and_sort_smiles(&copy.write_smiles_as_stored(), false).unwrap());
    }
    forms
}

#[test]
fn aromaticity_does_not_depend_on_the_written_kekule_structure() {
    // Deposited PubChem structures whose canonical SMILES depended on the
    // Kekulé placement: a [2.2]paracyclophane-diene came out with aromatic or
    // quinoid rings depending on which structure was written.
    for smiles in [
        "[2H]C1=C2C=CC(=CC=C3C=CC(=C1)C=C3)C=C2",
        "[2H]C([2H])([2H])C1=C(N=C(C(=N1)C([2H])([2H])[2H])C2=CC3=C(C=C2)C4=C(C=C(C=C4)C5=CC=CC6=C5SC7=CC=CC=C67)C8=CC=CC=C8C9=CC=CC=C93)C1=CC2=C(C=C1)C1=C(C3=CC=CC=C3C3=CC=CC=C32)N=CC=C1",
        "c1ccc2ccccc2c1",
        "C1=CC=C2C(=C1)C=C1C=CC=CC1=C2",
        "c1cc2cc3ccc(cc4ccc(cc5ccc(cc1n2)[nH]5)n4)[nH]3",
    ] {
        let forms = canonical_forms_over_kekule_structures(smiles, 64);
        assert_eq!(forms.len(), 1, "{smiles}: {forms:?}");
    }
}

#[test]
fn a_non_aromatic_conjugated_ring_keeps_its_written_placement() {
    // An azete is not aromatic, and its two Kekulé structures are different
    // graphs under SMILES semantics.
    let forms = canonical_forms_over_kekule_structures("CC1=CC=N1", 8);
    assert_eq!(forms.len(), 2, "{forms:?}");
}

#[test]
fn tautomer_keys_read_back_into_structures_with_the_same_key() {
    let rules = TautomerRules::new();
    for smiles in [
        "O=c1cccc[nH]1",
        "CC(=O)N",
        "CN.Cl",
        "CS(=O)(=O)Nc1ccccc1",
        "OP(=O)(O)OCC1OC(n2cnc3c(N)ncnc32)C(O)C1O",
        "OC(=O)CC(O)C(=O)[O-]",
        "N#CN",
        "C[S+]([O-])c1ccccc1",
        "CSCCC(C(=O)NC(CCCCN)C(=O)O)NC(=O)C(CCC(=O)O)NC(=O)C(CS)N",
        "CC(=O)[O-].CC(=O)[O-].[Cu+2]",
        "c1ccccc1",
    ] {
        let key = tautomer_key_from_smiles(smiles, &rules).unwrap();
        let read = structure_from_tautomer_key(&key).unwrap_or_else(|_| panic!("{smiles}: {key}"));
        assert_eq!(tautomer_key(&read, &rules), key, "{smiles}");
    }
}

#[test]
fn a_string_that_is_no_key_is_rejected() {
    assert!(structure_from_tautomer_key("not a key").is_err());
}

#[test]
fn every_spelling_of_an_ambiguous_ylide_gives_one_form() {
    // A phosphonium with two different carbanions: folding the charge onto
    // either is a choice the molecule does not make, so the normalized
    // tautomer of every spelling is the charge-separated form. Canonical
    // SMILES keep the three spellings apart.
    let rules = TautomerRules::new();
    let normalized =
        |smiles: &str| oxidane::molecule::tautomer::normalized_smiles(smiles, &rules).unwrap();
    let spellings = [
        "C[P+](C)([CH2-])[CH-]C",
        "CP(C)(=C)[CH-]C",
        "CP(C)(=CC)[CH2-]",
    ];
    let forms: BTreeSet<String> = spellings.iter().map(|smiles| normalized(smiles)).collect();
    assert_eq!(forms.len(), 1, "{forms:?}");
    let canonical: BTreeSet<String> = spellings
        .iter()
        .map(|smiles| canonicalize_and_sort_smiles(smiles, false).unwrap())
        .collect();
    assert_eq!(canonical.len(), 3, "{canonical:?}");
    // Interchangeable terminal oxygens still fold.
    assert_eq!(normalized("C[S+]([O-])C"), normalized("CS(C)=O"));
}

/// Every writing of one molecule gives one canonical SMILES, for molecules
/// whose atoms hold π bonds beyond the single one of a conjugated carbon: a
/// silicon radical in a ring, a distannene bridging a xanthene, a cyclic
/// phosphine oxide, and a phosphaalkene beside an ylide.
#[test]
fn writings_with_radicals_hypervalent_centres_and_distannenes_agree() {
    use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
    let groups: &[&[&str]] = &[
        &[
            "C1=CC=C2C(=C1)C3=CC=C4C5=CC=C[Si]=C5C=C4C3=N2",
            "[si]1cccc-2c1C=c3c4=Nc5ccccc5-c4ccc-23",
            "[si]1cccc=2c1=Cc3c=2ccc4=c5ccccc5=Nc34",
        ],
        &[
            "CC1(C)c2cccc3c2Oc2c1cccc2[Sn](C)=[Sn]3C",
            "CC1(C)C2=CC=CC3=C2OC2=C1C=CC=C2[Sn](C)=[Sn]3C",
        ],
        &[
            "CC1=C2C=[P+](C2=C(C(=C1Cl)Cl)Cl)[O-]",
            "Clc1c2[P+]([O-])=Cc2c(c(Cl)c1Cl)C",
        ],
        &["C1C=P[C-]=[P+]=C1", "[P+]=1=CCC=P[C-]=1"],
    ];
    for group in groups {
        let canonical: Vec<String> = group
            .iter()
            .map(|smiles| canonicalize_and_sort_smiles(smiles, false).unwrap())
            .collect();
        for (smiles, string) in group.iter().zip(&canonical) {
            assert_eq!(string, &canonical[0], "{smiles}");
            assert_eq!(
                &canonicalize_and_sort_smiles(string, false).unwrap(),
                string,
                "not idempotent: {smiles}"
            );
        }
    }
}

/// A ring atom with two π bonds (a cumulated `=C=`) keeps both through
/// perception: no radicals appear, and every writing gives one form. PubChem
/// CID 144439943 holds such a ring.
#[test]
fn a_cumulated_ring_atom_keeps_its_two_pi_bonds() {
    let writings = [
        "CC(C#CC1=CC2=C(C=C1)N=CN2C3=NC(=C=C=N3)N)(C4=NC=CS4)O",
        "C1=C(N)N=C(N2C=NC3=C2C=C(C#CC(O)(C)C2=NC=CS2)C=C3)N=C=1",
        "C1=NC(n2c3c(ccc(C#CC(C)(c4sccn4)O)c3)nc2)=NC(N)=C=1",
        "C1=C=C(N)N=C(n2cnc3ccc(C#CC(c4sccn4)(C)O)cc32)N=1",
    ];
    let canonical: Vec<String> = writings
        .iter()
        .map(|smiles| canonicalize_and_sort_smiles(smiles, false).unwrap())
        .collect();
    for (smiles, form) in writings.iter().zip(&canonical) {
        assert_eq!(form, &canonical[0], "{smiles}");
        assert!(
            !form.contains("[C]") && !form.contains("[N]"),
            "{smiles} -> {form}"
        );
    }
    assert_eq!(
        canonicalize_and_sort_smiles("C1=CC(N)=C=C=N1", false).unwrap(),
        "NC=1C=CN=C=C=1"
    );
}

/// An aromatic system holding an element without an aromatic symbol (a
/// hypervalent iodine or chlorine) is written in Kekulé form, and the canonical
/// form is its own canonical form. PubChem CIDs 142672066 and 140483499.
#[test]
fn a_ring_with_a_hypervalent_halogen_is_written_kekule_and_reads_back() {
    for smiles in [
        "I=1C=Cc2n(c3ccccc3c2C=1)CCCC",
        "Cl=1C=c2cc(oc2=CC=1)C(N(O)C(=O)N)C",
    ] {
        let once = canonicalize_and_sort_smiles(smiles, false).unwrap();
        assert!(
            !once.contains("i1") && !once.contains("cl1"),
            "{smiles} -> {once}"
        );
        assert_eq!(
            canonicalize_and_sort_smiles(&once, false).unwrap(),
            once,
            "{smiles}"
        );
    }
}

/// An atom marked as the end of two double bonds, a phosphorus `N=P(=N)N`,
/// can carry the geometry of neither, since a cis/trans class is stored once
/// per atom. Both are dropped whichever comes first in the numbering, so every
/// atom order gives one form (PubChem CIDs 58602387, 59092755).
#[test]
fn an_atom_ending_two_marked_double_bonds_keeps_neither_geometry() {
    let writings = [
        r"C/N=N/N=P(/N=N/C)=N\N=N\C",
        r"C/N=N/N=P(=N\N=N\C)/N=N/C",
        r"N(/N=N/C)=P(\N=N\C)=N/N=N/C",
        r"N(/N=P(/N=N/C)=N\N=N\C)=N\C",
        r"N(/P(=N/N=N/C)=N/N=N/C)=N\C",
        r"N(=P(=N/N=N/C)\N=N\C)/N=N/C",
        r"N(\C)=N/P(=N/N=N/C)=N/N=N/C",
        r"P(=N\N=N\C)(=N\N=N\C)/N=N/C",
    ];
    let canonical: Vec<String> = writings
        .iter()
        .map(|smiles| canonicalize_and_sort_smiles(smiles, false).unwrap())
        .collect();
    for (smiles, form) in writings.iter().zip(&canonical) {
        assert_eq!(form, &canonical[0], "{smiles}");
    }
}

/// A phosphorus with `P=S` beside a marked `P=C` states the geometry of the
/// `P=C`, whose other end carries the partner class, and keeps it through
/// tautomer normalization when the molecule has a tautomeric group elsewhere:
/// the normalized tautomer has the key of its input (PubChem CID 16143708).
#[test]
fn a_thiophosphoryl_ylide_keeps_its_geometry_in_the_normalized_tautomer() {
    use oxidane::molecule::tautomer::normalized_smiles;
    let rules = TautomerRules::new();
    for smiles in [
        "C1=CC=C(C=C1)/P(=C/C2=CC=C(C=C2)[N+](=O)[O-])=S",
        "C/P(=C/c1ccc(O)cc1)=S",
    ] {
        let normalized = normalized_smiles(smiles, &rules).unwrap();
        assert!(normalized.contains('/'), "{smiles} -> {normalized}");
        assert_eq!(
            tautomer_key_from_smiles(&normalized, &rules).unwrap(),
            tautomer_key_from_smiles(smiles, &rules).unwrap(),
            "{smiles}"
        );
    }
}

/// A geometry stated on a bond that perception then reads as aromatic is one
/// the aromatic writing cannot state, so it is dropped and perception runs
/// again without the bond held double: the rings it would have shaped do not
/// depend on whether the input stated it. A porphyrin with an iodine in its
/// macrocycle and stated macrocycle geometries (PubChem CID 88564979).
#[test]
fn a_geometry_on_a_bond_read_as_aromatic_does_not_shape_perception() {
    let stated = r"CCN(C)CCCOC1=CC=C(C=C1)/C/2=C/3\C=CC(=N3)/C=C\4/C=C/C(=C(/C5=I/C(=C\C6=CC=C2N6)/C=C5)\C7=CC=C(C=C7)OCC[N+](CC)(CC)CC)/N4";
    let unstated: String = stated.chars().filter(|&c| c != '/' && c != '\\').collect();
    let once = canonicalize_and_sort_smiles(stated, false).unwrap();
    assert_eq!(canonicalize_and_sort_smiles(&once, false).unwrap(), once);
    assert_eq!(
        canonicalize_and_sort_smiles(&unstated, false).unwrap(),
        once
    );
}

/// Two exocyclic double bonds on adjacent atoms of a ring read as aromatic
/// keep their geometries: the ring bond between them has a cis/trans tag at
/// each end, but neither tag is about that bond. The two geometries of an
/// ortho-quinodimethane give two canonical SMILES, and each is the same from
/// every writing (PubChem CID 163817866).
#[test]
fn exocyclic_geometries_on_adjacent_aromatic_atoms_are_kept() {
    let both_e = canonicalize_and_sort_smiles(r"C/C(F)=C1/C=CC=C/C1=C(/C)Cl", false).unwrap();
    let one_z = canonicalize_and_sort_smiles(r"C/C(F)=C1/C=CC=C/C1=C(\C)Cl", false).unwrap();
    assert_ne!(both_e, one_z);
    for form in [&both_e, &one_z] {
        assert_eq!(&canonicalize_and_sort_smiles(form, false).unwrap(), form);
    }
    assert_eq!(
        canonicalize_and_sort_smiles(r"Cl/C(C)=C1\C=CC=C\C1=C(\C)F", false).unwrap(),
        both_e
    );
    let record = r"CC1=C(N=CC=C1)C2=CC(=CC=C2)/C(=C/3\C=CC=C\C3=C(\C=C)/C4=CC=C(C5=CC=CC=C54)C6=C(C=C(C=C6C)C)C)/C";
    assert!(
        canonicalize_and_sort_smiles(record, false)
            .unwrap()
            .contains('/')
    );
}

/// The identity levels that merge semipolar spellings agree on records whose
/// merge involved a choice: a carbanion between two cations stays charge
/// separated whatever the atom order, a ring phosphine oxide normalizes to
/// one form from every spelling and that form is its own normalized tautomer,
/// and a phosphazenium's normalized tautomer has its key (PubChem CIDs
/// 176441957, 129713218, 23418319).
#[test]
fn semipolar_merges_in_the_identity_levels_are_order_free_and_fixed_points() {
    use oxidane::molecule::tautomer::normalized_smiles;
    let rules = TautomerRules::new();
    let normalized = |smiles: &str| normalized_smiles(smiles, &rules).unwrap();
    let ylide = [
        "C[S+]([CH-][P+](C1=CC=CC=C1)(C2=CC=CC=C2)C3=CC=CC=C3)C4=CC=CC=C4",
        "c1ccc(cc1)[P+](c1ccccc1)(c1ccccc1)[CH-][S+](C)c1ccccc1",
        "C[S+](c1ccccc1)[CH-][P+](c1ccccc1)(c1ccccc1)c1ccccc1",
    ];
    let keys: BTreeSet<String> = ylide
        .iter()
        .map(|smiles| tautomer_key_from_smiles(smiles, &rules).unwrap())
        .collect();
    assert_eq!(keys.len(), 1, "{keys:?}");
    let forms: BTreeSet<String> = ["C1=CN=P(=O)N=C1", "O=[p+]1nccc[n-]1", "[O-][p+]1ncccn1"]
        .iter()
        .map(|smiles| normalized(smiles))
        .collect();
    assert_eq!(forms.len(), 1, "{forms:?}");
    let form = forms.into_iter().next().unwrap();
    assert_eq!(normalized(&form), form);
    let phosphazenium = "CCCNP(=[N+]=P(N)(N)NCCC)(N)N";
    assert_eq!(
        tautomer_key_from_smiles(&normalized(phosphazenium), &rules).unwrap(),
        tautomer_key_from_smiles(phosphazenium, &rules).unwrap()
    );
}

/// A carbanion shared by two hypervalent centres that each hold another
/// carbanion of the same rank (PubChem CIDs 58771585, 58931902, 136657307,
/// 167327492 and 177470457), or whose second centre gets its charge from a
/// nitrogen (168348211): the rules must end, at a fixed point.
#[test]
fn a_contested_anion_beside_a_rival_fold_settles() {
    use oxidane::molecule::tautomer::normalized_smiles;
    let rules = TautomerRules::new();
    for spellings in [
        // A fold that makes a double bond the centre already has ambiguous
        // (CIDs 169085523 and 168332167).
        vec![
            "CC[P+](=C[P+](=O)O)[O-]",
            "CCP(=C[P+](=O)O)=O",
            "CC[P+](=O)[CH-][P+](=O)O",
        ],
        vec!["CC(C)(C)[C-]1C(=[PH+]C(=[PH+]1)C(C)(C)C)C(C)(C)C"],
        vec![
            "CC(C)(C)[NH+]=P(C=P(C)(C)[N-]C(C)(C)C)(C)C",
            "CC(C)(C)N[P+]([CH-][P+](C)(C)[N-]C(C)(C)C)(C)C",
        ],
        vec![
            "C[C-](P(=C)(C)C)P(=C)(C)C",
            "C[C-]([P+]([CH2-])(C)C)[P+]([CH2-])(C)C",
            "C=P(C)(C)[C-](C)P(C)(C)=C",
        ],
        vec!["CP(=C)[C-](P(=C)C)P(=C)C", "C=P(C)[C-](P(C)=C)P(=C)C"],
        vec![
            "CCO/N=C(/CC1C2N(C1=O)C(=C)[C-](CS2)[SH+][C-]3N=C(C=[S+]3)C4=CC=[N+](C=C4)C)\\C5=NSC(=N5)C",
        ],
        vec![
            "[2H]P=S(P(P1(=S2(=P1(I2P)P3(=[S-]4=[P+]3[I-]4)[2H])P5(=[S-]6=[P+]5[I-]6)[2H])[2H])P7(=S8(=P7(I8P9(=[S-]1=[P+]9[I-]1)[2H])P1(=[S-]2=[P+]1[I-]2)[2H])P1(=S2(=P1(I2S)S)O)[2H])[2H])I",
        ],
        vec![
            "CC(C)(C)C(=P(C1=CC=CC=C1)(C2=CC=CC=C2)[C-](P(=N[Si](C)(C)C)(C3=CC=CC=C3)C4=CC=CC=C4)[P+](C5=CC=CC=C5)(C6=CC=CC=C6)[Si](C)(C)C)[Si](C)(C)C",
        ],
    ] {
        let forms: BTreeSet<String> = spellings
            .iter()
            .map(|smiles| normalized_smiles(smiles, &rules).unwrap())
            .collect();
        assert_eq!(forms.len(), 1, "{forms:?}");
        let form = forms.into_iter().next().unwrap();
        assert_eq!(normalized_smiles(&form, &rules).unwrap(), form);
        assert_eq!(
            tautomer_key_from_smiles(&form, &rules).unwrap(),
            tautomer_key_from_smiles(spellings[0], &rules).unwrap()
        );
    }
}

/// Totals no structure can hold are refused at once, without overflowing.
#[test]
fn impossible_key_totals_are_refused() {
    // The same fields with possible totals are read, so the keys below are
    // refused for their totals and not for their format.
    for key in ["p|[O]C|0|1", "[O]C|0|1:0"] {
        assert!(structure_from_tautomer_key(key).is_ok(), "{key}");
    }
    for key in [
        "p|[O]C|0|9223372036854775807",
        "p|[O]C|0|-9223372036854775808",
        "[O]C|0|4294967295:0",
        "[O]C|0|1:-2147483648",
        "[O]C|0|1:0:4294967295",
        "[O+127]C|0,1|0:1",
    ] {
        assert!(structure_from_tautomer_key(key).is_err(), "{key}");
    }
}

/// A charge and a number of charged endpoints of different parity have no
/// placement; the search must not walk through all of them to find that out.
#[test]
fn a_key_without_a_structure_uses_up_its_work_and_stops() {
    let key = format!("{}|{}|0:0", ["[O]P([O])[O]"; 12].join("."), "0");
    assert!(structure_from_tautomer_key_within(&key, 200_000).is_err());
}

/// Under rules that key each component on its own, the key comes back from the
/// SMILES of the structure read.
#[test]
fn a_key_per_component_round_trips_through_smiles() {
    let rules = TautomerRules {
        whole_record: false,
        ionizable_endpoints: false,
        ..TautomerRules::default()
    };
    let key = tautomer_key_from_smiles("CC(=O)N.O=c1cccc[nH]1", &rules).unwrap();
    assert!(key.starts_with("h|"), "{key}");
    let read = structure_from_tautomer_key(&key).unwrap();
    assert_eq!(
        tautomer_key_from_smiles(&read.to_smiles(), &rules).unwrap(),
        key
    );
}
