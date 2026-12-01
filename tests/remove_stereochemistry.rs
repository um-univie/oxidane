use oxidane::molecule::bond::BondOrder;
use oxidane::prelude::*;

#[test]
fn clearing_stereo_keeps_atoms_charges_isotopes_and_connectivity() {
    for smiles in ["[13CH3][C@@H](F)O", "F/C=C/F", "F/C=C\\F"] {
        let mut graph = MolecularGraph::from_smiles_single(smiles).unwrap();
        let before = graph.clone();
        graph.remove_stereochemistry();
        assert!(!graph.has_stereochemistry());
        assert_eq!(graph.atomic_numbers(), before.atomic_numbers());
        assert_eq!(graph.charges(), before.charges());
        assert_eq!(graph.isotopes(), before.isotopes());
        for (after, old) in graph.atom_bonds().iter().zip(before.atom_bonds()) {
            assert_eq!(after.len(), old.len());
            for (after, old) in after.iter().zip(old) {
                assert_eq!(after.target(), old.target());
                let expected = match old.bond_order() {
                    BondOrder::Up | BondOrder::Down => BondOrder::Single,
                    order => order,
                };
                assert_eq!(after.bond_order(), expected);
            }
        }
        let once = graph.to_smiles();
        graph.remove_stereochemistry();
        assert_eq!(graph.to_smiles(), once);
    }
}

#[test]
fn marked_aromatic_bonds_keep_their_underlying_order() {
    for smiles in ["c1/ccccc1", "c1/c/cccc1"] {
        let mut graph = MolecularGraph::from_smiles_single(smiles).unwrap();
        graph.remove_stereochemistry();
        assert_eq!(graph.molecular_formula().to_string(), "C6H6");
        for bond in graph.get_all_heavy_atom_bonds() {
            assert_eq!(bond.bond_order, BondOrder::Aromatic);
        }
        assert!(!graph.to_smiles().contains('/'));
    }
}
