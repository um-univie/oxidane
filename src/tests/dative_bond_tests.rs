//! Dative bonds, `->` and `<-`, as RDKit writes metal complexes.

use crate::graph_algorithms::mol_canonization::{canonicalize_and_sort_smiles, canonize_mol};
use crate::io::ReactionRecord;
use crate::prelude::*;

fn written(smiles: &str) -> String {
    canonize_mol(&MolecularGraph::from_smiles_single(smiles).unwrap()).to_smiles()
}

#[test]
fn a_dative_bond_is_read_as_a_coordinate_bond() {
    let mol = MolecularGraph::from_smiles_single("[NH3]->[Pt+2]").unwrap();
    assert_eq!(mol.atom_bonds()[0][0].bond_order(), BondOrder::Coordinate);
    let reversed = MolecularGraph::from_smiles_single("[Pt+2]<-[NH3]").unwrap();
    assert_eq!(
        reversed.atom_bonds()[0][0].bond_order(),
        BondOrder::Coordinate
    );
    // The donor keeps its hydrogens and the acceptor its charge.
    assert_eq!(mol.molecular_formula(), reversed.molecular_formula());
}

#[test]
fn the_arrow_points_at_the_metal() {
    for smiles in ["[NH3]->[Pt+2]", "[Pt+2]<-[NH3]"] {
        let out = written(smiles);
        assert!(
            out.contains("->[Pt+2]") || out.contains("[Pt+2]<-"),
            "{out}"
        );
    }
    // A dative bond leaves both valences alone, so neither end needs a
    // bracket: `N(C)->B`, as RDKit reads it.
    let out = written("C[NH2]->[BH3]");
    assert!(out.ends_with("->B") || out.starts_with("B<-"), "{out}");
}

#[test]
fn complexes_round_trip() {
    for smiles in [
        "[NH3]->[Pt](<-[NH3])([Cl])[Cl]",
        "[OH2]->[Ag+2](<-[OH2])(<-[OH2])<-[OH2]",
        "c1cc[n](->[Ag+2](<-[n]2ccccc2)(<-[n]2ccccc2)<-[n]2ccccc2)cc1",
        // A dative bond closing a ring, at either end of the ring label.
        "[Cu+2]1<-[NH2]CC[NH2]->1",
        "[NH2]1CC[NH2]->[Cu+2]<-1",
    ] {
        let once = canonicalize_and_sort_smiles(smiles, true).unwrap();
        let twice =
            canonicalize_and_sort_smiles(&once, true).unwrap_or_else(|e| panic!("{once}: {e:?}"));
        assert_eq!(once, twice, "{smiles}");
        let a = MolecularGraph::from_smiles(smiles).unwrap();
        let b = MolecularGraph::from_smiles(&once).unwrap();
        let formula = |parts: &[MolecularGraph]| {
            parts
                .iter()
                .map(|part| part.molecular_formula().to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(formula(&a), formula(&b), "{smiles} -> {once}");
    }
}

#[test]
fn malformed_arrows_are_refused() {
    for smiles in ["C<C", "C<", "C->", "C<-", "->C", "C-><-C"] {
        assert!(MolecularGraph::from_smiles(smiles).is_err(), "{smiles}");
    }
}

#[test]
fn a_dative_bond_does_not_split_a_reaction_smiles() {
    let reaction =
        ReactionRecord::from_reaction_smiles("[NH3]->[Cu+2].N>>[NH3]->[Cu+2]<-[NH3]").unwrap();
    assert_eq!(reaction.reactants.len(), 2);
    assert!(reaction.agents.is_empty());
    assert_eq!(reaction.products.len(), 1);
}
