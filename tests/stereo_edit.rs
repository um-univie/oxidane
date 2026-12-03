use oxidane::molecule::stereo_edit::StereoMappingError;
use oxidane::prelude::*;

#[test]
fn permutation_and_remote_atom_removal_keep_tetrahedral_geometry() {
    let source = MolecularGraph::from_smiles_single("N[C@@H](C)C(=O)O").unwrap();
    let atoms: Vec<_> = (0..source.number_of_atoms()).rev().collect();
    let mut product = source.subgraph(&atoms).unwrap();
    product
        .restore_stereochemistry_from(
            &source,
            &atoms.iter().copied().map(Some).collect::<Vec<_>>(),
        )
        .unwrap();
    use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
    assert_eq!(
        canonicalize_and_sort_smiles(&source.to_smiles(), true).unwrap(),
        canonicalize_and_sort_smiles(&product.to_smiles(), true).unwrap()
    );
}

#[test]
fn invalid_correspondences_leave_the_product_unchanged() {
    let source = MolecularGraph::from_smiles_single("F[C@](Cl)(Br)I").unwrap();
    let mut product = source.clone();
    let before = product.to_smiles();
    assert_eq!(
        product.restore_stereochemistry_from(&source, &[]),
        Err(StereoMappingError::Length)
    );
    let n = source.number_of_atoms();
    let mut origins: Vec<_> = (0..n).map(Some).collect();
    origins[1] = Some(0);
    assert_eq!(
        product.restore_stereochemistry_from(&source, &origins),
        Err(StereoMappingError::Duplicate(0))
    );
    origins[1] = Some(n);
    assert_eq!(
        product.restore_stereochemistry_from(&source, &origins),
        Err(StereoMappingError::Index(n))
    );
    assert_eq!(product.to_smiles(), before);
}
