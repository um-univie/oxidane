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
    assert_eq!(
        mol.atom_pair_fingerprint(30),
        atom_pair_fingerprint(&mol, 30)
    );
    assert_eq!(
        mol.topological_torsion_fingerprint(),
        topological_torsion_fingerprint(&mol)
    );
    assert_eq!(mol.mhfp_fingerprint(3, 64), mhfp_fingerprint(&mol, 3, 64));
    assert_eq!(
        mol.map4_fingerprint(2, 10, 64),
        map4_fingerprint(&mol, 2, 10, 64)
    );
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
        mol.normalized_tautomer(&rules)
            .map(|m| m.to_canonical_smiles()),
        normalize(&mol, &rules).map(|m| m.to_canonical_smiles())
    );
    assert_eq!(mol.smallest_rings().len(), 2);
}

#[test]
fn conformer_methods_match_the_force_field() {
    let mol = MolecularGraph::from_smiles_single("CCO").unwrap();
    let mut conformer = mol.embed_3d().unwrap();
    let field = Field::best_for(&conformer).unwrap();
    assert_eq!(
        conformer.energy().unwrap(),
        field.energy(&conformer.positions)
    );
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

/// FNV-1a over the bit patterns, so the expected value below pins every bit.
fn bits_hash(values: impl IntoIterator<Item = f64>) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for value in values {
        for byte in value.to_bits().to_le_bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
    }
    hash
}

/// Embedding, MMFF94 relaxation and torsion search end in the same bits on
/// every platform and CPU: the elementary functions come from
/// `crate::portable_math`, not from the platform's maths library, whose
/// variants differ in the last place by CPU feature (glibc) and by operating
/// system. Continuous integration runs this on Linux, macOS and Windows, and
/// on x86-64 and aarch64; one expected value serves them all.
#[test]
fn conformers_and_energies_are_the_same_bits_on_every_platform() {
    use crate::molecule::embed::{Embed3D, EmbedConfig};
    let molecule = MolecularGraph::from_smiles_single("CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O").unwrap();
    let conformer = molecule
        .embed_3d_with_config(&EmbedConfig::default())
        .unwrap();
    let coordinates = bits_hash(conformer.positions.iter().flat_map(|p| [p.x, p.y, p.z]));
    let energy = conformer.energy().unwrap().to_bits();
    assert_eq!(
        (coordinates, energy),
        (EXPECTED_CONFORMER_BITS, EXPECTED_ENERGY_BITS),
        "coordinates hash {coordinates:#018x}, energy bits {energy:#018x}"
    );
}

const EXPECTED_CONFORMER_BITS: u64 = 0x5b2c_b8cf_033f_9ce3;
const EXPECTED_ENERGY_BITS: u64 = 0x4037_ca25_c17f_4306;

#[test]
fn xyz_text_reads_as_the_same_file_reads() {
    let text = "3\ncarbon dioxide\nC 0 0 0\nO 1.16 0 0\nO -1.16 0 0\n3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n";
    let path = std::env::temp_dir().join(format!("xyz_text_{}.xyz", std::process::id()));
    std::fs::write(&path, text).unwrap();
    let from_file = MolecularGeometry::from_xyz_frames(&path).unwrap();
    std::fs::remove_file(&path).ok();
    let from_text = MolecularGeometry::from_xyz_frames_str(text).unwrap();
    assert_eq!(from_text.len(), 2);
    for ((comment_a, a), (comment_b, b)) in from_file.iter().zip(&from_text) {
        assert_eq!(comment_a, comment_b);
        assert_eq!(a.positions, b.positions);
        assert_eq!(a.atomic_numbers(), b.atomic_numbers());
    }
}
