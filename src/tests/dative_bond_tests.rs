//! Dative bonds, `->` and `<-`, as RDKit writes metal complexes. The arrow
//! points from the atom giving the electron pair to the one taking it, and
//! the molecule keeps that direction.

use crate::graph_algorithms::mol_canonization::{canonicalize_and_sort_smiles, canonize_mol};
use crate::io::ReactionRecord;
use crate::molecule::mass_spec::{ParentOptions, parent_smiles};
use crate::prelude::*;

fn read(smiles: &str) -> MolecularGraph {
    MolecularGraph::from_smiles_single(smiles).unwrap()
}

fn canonical(smiles: &str) -> String {
    canonicalize_and_sort_smiles(smiles, true).unwrap()
}

/// The order `atom` lists its bond to `other` with.
fn order(mol: &MolecularGraph, atom: usize, other: usize) -> BondOrder {
    mol.atom_bonds()[atom]
        .iter()
        .find(|bond| bond.target() == other)
        .unwrap()
        .bond_order()
}

#[test]
fn each_end_reads_the_arrow_from_itself() {
    let mol = read("[NH3]->[Pt+2]");
    assert_eq!(order(&mol, 0, 1), BondOrder::Coordinate);
    assert_eq!(order(&mol, 1, 0), BondOrder::CoordinateIn);
    let reversed = read("[Pt+2]<-[NH3]");
    assert_eq!(order(&reversed, 0, 1), BondOrder::CoordinateIn);
    assert_eq!(order(&reversed, 1, 0), BondOrder::Coordinate);
    assert_eq!(canonical("[NH3]->[Pt+2]"), canonical("[Pt+2]<-[NH3]"));
}

#[test]
fn the_direction_is_part_of_the_molecule() {
    let forward = canonical("[NH3]->[BH3]");
    let backward = canonical("[NH3]<-[BH3]");
    assert_ne!(forward, backward);
    assert_eq!(canonical(&forward), forward);
    assert_eq!(canonical(&backward), backward);
}

#[test]
fn a_dative_bond_counts_toward_the_acceptor_only() {
    // The donor keeps its hydrogens; the boron is four bonds into its
    // valence, so it takes two hydrogens unbracketed and its bracket stays.
    let mol = read("CN->B");
    assert_eq!(mol.molecular_formula().to_string(), "CH7BN");
    let out = canonize_mol(&read("C[NH2]->[BH3]")).to_smiles();
    assert!(out.contains("[BH3]"), "{out}");
    // A pyridine stays a pyridine when it donates.
    let pyridine = read("c1cc[n](->[Ag+])cc1");
    assert!(pyridine.is_atom_aromatic(3));
}

#[test]
fn complexes_round_trip() {
    for smiles in [
        "[NH3]->[Pt](<-[NH3])([Cl])[Cl]",
        "[OH2]->[Ag+2](<-[OH2])(<-[OH2])<-[OH2]",
        "c1cc[n](->[Ag+2](<-[n]2ccccc2)(<-[n]2ccccc2)<-[n]2ccccc2)cc1",
        // A dative bond closing a ring, the arrow at either end of the label.
        "[Cu+2]1<-[NH2]CC[NH2]->1",
        "[NH2]1CC[NH2]->[Cu+2]<-1",
        "[NH2]->1CC[NH2]->[Cu+2]1",
    ] {
        let once = canonical(smiles);
        assert_eq!(canonical(&once), once, "{smiles}");
        let a = read(smiles);
        let b = read(&once);
        assert_eq!(
            a.molecular_formula(),
            b.molecular_formula(),
            "{smiles} -> {once}"
        );
        let accepted = |mol: &MolecularGraph| {
            let mut counts: Vec<usize> = mol
                .atom_bonds()
                .iter()
                .map(|bonds| {
                    bonds
                        .iter()
                        .filter(|bond| bond.bond_order() == BondOrder::CoordinateIn)
                        .count()
                })
                .filter(|&count| count > 0)
                .collect();
            counts.sort();
            counts
        };
        assert_eq!(accepted(&a), accepted(&b), "{smiles} -> {once}");
    }
    // The three writings of the chelate are one molecule.
    assert_eq!(
        canonical("[Cu+2]1<-[NH2]CC[NH2]->1"),
        canonical("[NH2]1CC[NH2]->[Cu+2]<-1")
    );
    assert_eq!(
        canonical("[Cu+2]1<-[NH2]CC[NH2]->1"),
        canonical("[NH2]->1CC[NH2]->[Cu+2]1")
    );
}

#[test]
fn malformed_arrows_are_refused() {
    for smiles in ["C<C", "C<", "C->", "C<-", "->C", "C-><-C"] {
        assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
    }
    // Both ends of the ring bond claim to give the pair.
    assert!(MolecularGraph::from_smiles("[NH2]->1CC[NH2]->[Cu+2]->1").is_err());
}

#[test]
fn a_molfile_dative_bond_points_from_the_first_atom() {
    let block = "\n\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 N   0  0  0  0  0  0  0  0  0  0  0  0\n    1.0000    0.0000    0.0000 B   0  0  0  0  0  0  0  0  0  0  0  0\n  1  2  9  0  0  0  0\nM  END\n";
    let entries = crate::io::parse_sdf_file(std::io::Cursor::new(block.as_bytes())).unwrap();
    let mol = crate::molecule::MolecularGeometry::from_sdf_entries(entries).unwrap()[0].to_graph();
    assert_eq!(order(&mol, 0, 1), BondOrder::Coordinate);
    assert_eq!(order(&mol, 1, 0), BondOrder::CoordinateIn);
}

#[test]
fn a_dative_bond_to_an_ionic_metal_is_cut_without_moving_charge() {
    let options = ParentOptions::default();
    assert_eq!(
        parent_smiles("c1cc[n](->[Mg+2])cc1", &options).unwrap(),
        canonical("c1ccncc1")
    );
}

#[test]
fn a_dative_bond_does_not_split_a_reaction_smiles() {
    let reaction =
        ReactionRecord::from_reaction_smiles("[NH3]->[Cu+2].N>>[NH3]->[Cu+2]<-[NH3]").unwrap();
    assert_eq!(reaction.reactants.len(), 2);
    assert!(reaction.agents.is_empty());
    assert_eq!(reaction.products.len(), 1);
}

#[test]
fn a_smarts_arrow_matches_one_direction() {
    use crate::io::find_cxsmarts_matches;
    let complex = read("[NH3]->[Cu+2]");
    let found = |smarts: &str| !find_cxsmarts_matches(&complex, smarts).unwrap().is_empty();
    assert!(found("[#7]->[Cu]"));
    assert!(found("[Cu]<-[#7]"));
    assert!(!found("[#7]<-[Cu]"));
    assert!(!found("[Cu]->[#7]"));
    assert!(found("[#7]~[Cu]"));
    // Through a ring closure, the chelate's two donors.
    let chelate = read("[Cu+2]1<-[NH2]CC[NH2]->1");
    assert!(
        !find_cxsmarts_matches(&chelate, "[Cu]1<-NCCN->1")
            .unwrap()
            .is_empty()
    );
    assert!(
        find_cxsmarts_matches(&chelate, "[Cu]1->NCCN->1")
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_reaction_forms_and_breaks_dative_bonds_the_way_it_says() {
    use crate::molecule::reaction::ReactionSmarts;
    let reactants = MolecularGraph::from_smiles("N.[Cu+2]").unwrap();
    let reactants = MolecularGraph::combine(&reactants.iter().collect::<Vec<_>>());
    for rule in [
        "[N:1].[Cu+2:2]>>[N:1]->[Cu+2:2]",
        "[N:1].[Cu+2:2]>>[Cu+2:2]<-[N:1]",
    ] {
        let products = ReactionSmarts::parse(rule).unwrap().apply(&reactants);
        assert_eq!(products.len(), 1, "{rule}");
        assert_eq!(
            canonize_mol(&products[0]).to_smiles(),
            canonical("[NH3]->[Cu+2]"),
            "{rule}"
        );
    }
    // The rule that breaks it matches only the bond pointing its way.
    let complex = read("[NH3]->[Cu+2]");
    let breaks = ReactionSmarts::parse("[N:1]->[Cu+2:2]>>[N:1].[Cu+2:2]").unwrap();
    assert_eq!(breaks.apply(&complex).len(), 1);
    let wrong_way = ReactionSmarts::parse("[N:1]<-[Cu+2:2]>>[N:1].[Cu+2:2]").unwrap();
    assert!(wrong_way.apply(&complex).is_empty());
}

#[test]
fn bonds_that_overfill_a_donor_beside_a_metal_are_read_as_dative() {
    for (smiles, dative) in [
        ("C1=CC=N([Ag+])C=C1", "[Ag+]<-n1ccccc1"),
        ("c1ccn([Ag+])cc1", "[Ag+]<-n1ccccc1"),
        ("[NH3][Pt]([NH3])(Cl)Cl", "[NH3]->[Pt](<-[NH3])(Cl)Cl"),
        ("CS(C)[Pt]", "CS(C)->[Pt]"),
        ("[OH2][Cu+2]", "[OH2]->[Cu+2]"),
    ] {
        assert_eq!(canonical(smiles), canonical(dative), "{smiles}");
    }
    // At a valence its element has, a bond to a metal stays a bond.
    for smiles in [
        "N[Cu]",
        "CC(=O)O[Na]",
        "C[N+](C)(C)[Cu]",
        "c1cc[n]([Mg+])c1",
    ] {
        let mol = MolecularGraph::from_smiles(smiles).unwrap();
        assert!(
            mol.iter().all(|part| part
                .atom_bonds()
                .iter()
                .flatten()
                .all(|bond| !bond.bond_order().is_dative())),
            "{smiles}"
        );
    }
}

/// A porphyrin drawn aromatic with four plain bonds to its metal: the
/// Kekulé structure decides which two nitrogens lend a pair.
#[test]
fn an_aromatic_porphyrin_bonded_to_its_metal() {
    let mol = read(
        "[Mg]123n4c5c(c(c4C=C6N1=C(C=c7n2c(c(c7C)CCC(O)=O)=CC8=N3C(=C5)C(C)=C8CCC(O)=O)C(C=C)=C6C)C=C)C",
    );
    let magnesium = mol.atomic_numbers().iter().position(|&z| z == 12).unwrap();
    let accepted = mol.atom_bonds()[magnesium]
        .iter()
        .filter(|bond| bond.bond_order() == BondOrder::CoordinateIn)
        .count();
    assert_eq!(accepted, 2);
}

/// Past the carbon-like charge a cation's valence falls again: S3+ is
/// aluminium-like and takes one hydrogen beside two bonds, not three.
#[test]
fn a_highly_charged_chalcogen_has_the_valence_of_its_isoelectronic_element() {
    use crate::molecule::base::saturating_valency;
    assert_eq!(saturating_valency(16, 3, 2), Some(3));
    assert_eq!(saturating_valency(7, 1, 1), Some(4));
    assert_eq!(saturating_valency(7, 2, 1), Some(3));
    assert_eq!(saturating_valency(8, 1, 1), Some(3));
    assert_eq!(saturating_valency(8, 2, 1), Some(4));
    assert_eq!(saturating_valency(8, 3, 1), Some(3));
    assert_eq!(saturating_valency(17, 3, 1), Some(4));
}

/// A bracket atom states its hydrogens. A bond to a metal that turns dative
/// leaves no gap for one: the radical the reader inferred from the bond count
/// is taken back instead.
#[test]
fn a_bracket_donor_gains_no_hydrogen_from_a_dative_bond() {
    for (smiles, formula) in [
        ("[S-]([Fe])[Fe]", "Fe2S"),
        ("[S]([Fe])([Fe])[Fe]", "Fe3S"),
        ("S1[Fe]2[S-][Fe]3[S-][Fe]1[S]23", "Fe3S4"),
    ] {
        let mol = MolecularGraph::from_smiles_single(smiles).unwrap();
        assert_eq!(mol.molecular_formula().to_string(), formula, "{smiles}");
        assert_eq!(canonical(&mol.to_smiles()), canonical(smiles), "{smiles}");
    }
}

/// An aromatic nitrogen whose ring bonds carry `/` marks is still aromatic:
/// its bond to tin stays covalent and the canonical SMILES reads back.
/// PubChem CID 169322127.
#[test]
fn a_marked_aromatic_donor_keeps_its_metal_bond() {
    let smiles = "CC1=C2CC3C(=C(C(=N3)/C=C\\4/C(=C(/C/5=C/C6=N/C(=C\\C(=C1CCC(=O)OC)N2[Sn](N45)(F)F)/C(=C6CCC(=O)OC)C)CCC(=O)OC)C)C)CCC(=O)OC";
    let written = canonize_mol(&MolecularGraph::from_smiles_single(smiles).unwrap()).to_smiles();
    let reread = MolecularGraph::from_smiles_single(&written).expect("reads back");
    assert_eq!(canonize_mol(&reread).to_smiles(), written);
}
