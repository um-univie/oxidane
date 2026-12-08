//! The method forms in `molecule::methods` give what the free functions give.

use crate::molecule::fingerprint::{
    atom_pair_fingerprint, circular_fingerprint, maccs_keys, map4_fingerprint, mhfp_fingerprint,
    topological_torsion_fingerprint,
};
use crate::molecule::forcefield::Field;
use crate::molecule::scaffold::{framework_key, murcko_scaffold, scaffold_key};
use crate::molecule::shape::usr;
use crate::molecule::tautomer::{TautomerRules, normalize, tautomer_key};
use crate::prelude::*;

#[test]
fn graph_methods_match_the_free_functions() {
    let mol = MolecularGraph::from_smiles_single("CC(=O)Nc1ccc(O)cc1C1CC1").unwrap();
    assert_eq!(mol.morgan_fingerprint(2), circular_fingerprint(&mol, 2));
    assert_eq!(mol.atom_pair_fingerprint(30), atom_pair_fingerprint(&mol, 30));
    assert_eq!(mol.topological_torsion_fingerprint(), topological_torsion_fingerprint(&mol));
    assert_eq!(mol.mhfp_fingerprint(3, 64), mhfp_fingerprint(&mol, 3, 64));
    assert_eq!(mol.map4_fingerprint(2, 10, 64), map4_fingerprint(&mol, 2, 10, 64));
    assert_eq!(mol.maccs_keys(), maccs_keys(&mol));
    assert_eq!(
        mol.murcko_scaffold().to_canonical_smiles(),
        murcko_scaffold(&mol).to_canonical_smiles()
    );
    assert_eq!(mol.scaffold_key(), scaffold_key(&mol));
    assert_eq!(mol.framework_key(), framework_key(&mol));
    let rules = TautomerRules::new();
    assert_eq!(mol.tautomer_key(&rules), tautomer_key(&mol, &rules));
    assert_eq!(
        mol.normalized_tautomer(&rules).map(|m| m.to_canonical_smiles()),
        normalize(&mol, &rules).map(|m| m.to_canonical_smiles())
    );
    assert_eq!(mol.smallest_rings().len(), 2);
}

#[test]
fn conformer_methods_match_the_force_field() {
    let mol = MolecularGraph::from_smiles_single("CCO").unwrap();
    let mut conformer = mol.embed_3d().unwrap();
    let field = Field::best_for(&conformer).unwrap();
    assert_eq!(conformer.energy().unwrap(), field.energy(&conformer.positions));
    let before = conformer.energy().unwrap();
    let after = conformer.minimize(200).unwrap();
    assert!(after <= before + 1e-9, "{after} > {before}");
    assert!((conformer.energy().unwrap() - after).abs() < 1e-6);
    assert_eq!(conformer.usr(), usr(&conformer.positions));
    assert_eq!(conformer.usrcat().len(), 60);
}

#[test]
fn conformer_ensembles_are_reproducible_and_cover_more_than_one_minimum() {
    use crate::molecule::embed::{Embed3D, EmbedConfig};
    let molecule = MolecularGraph::from_smiles_single("CCCCCCO").unwrap();
    let config = EmbedConfig::fast();
    let first = molecule.embed_conformers(6, &config).unwrap();
    let again = molecule.embed_conformers(6, &config).unwrap();
    assert_eq!(first.len(), 6);
    assert!(
        first
            .iter()
            .zip(&again)
            .all(|(a, b)| a.positions == b.positions),
        "same seed, same ensemble"
    );
    let distinct = first
        .iter()
        .skip(1)
        .filter(|c| c.positions != first[0].positions)
        .count();
    assert!(
        distinct > 0,
        "different conformer seeds give different conformers"
    );
    assert!(molecule.embed_conformers(0, &config).unwrap().is_empty());
}
