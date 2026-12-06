//! Recorded reactions read from reaction SMILES and RXN files.

use crate::io::{ReactionRecord, ReactionRecordError};
use crate::prelude::*;

const ESTERIFICATION: &str =
    "[CH3:1][C:2](=[O:3])[OH:4].[CH3:5][OH:6]>[H+]>[CH3:1][C:2](=[O:3])[O:6][CH3:5].[OH2:4]";

#[test]
fn reaction_smiles_sides_and_map() {
    let reaction = ReactionRecord::from_reaction_smiles(ESTERIFICATION).unwrap();
    assert_eq!(reaction.reactants.len(), 2);
    assert_eq!(reaction.agents.len(), 1);
    assert_eq!(reaction.products.len(), 2);
    assert_eq!(reaction.to_reaction_smiles(true), ESTERIFICATION);
    let map = reaction.atom_map();
    assert_eq!(map.len(), 6);
    // Class 6, the methanol oxygen, ends in the ester.
    assert!(map.contains(&((1, 1), (0, 3))));
    // Class 4, the acid's hydroxyl oxygen, ends in water.
    assert!(map.contains(&((0, 3), (1, 0))));
}

#[test]
fn reaction_smiles_ignores_an_extension_and_allows_empty_sides() {
    let reaction = ReactionRecord::from_reaction_smiles("CCO>>CC=O |f:0|").unwrap();
    assert_eq!(reaction.reactants.len(), 1);
    assert!(reaction.agents.is_empty());
    assert_eq!(reaction.to_reaction_smiles(false), "CCO>>CC=O");
    assert!(
        ReactionRecord::from_reaction_smiles(">>C")
            .unwrap()
            .reactants
            .is_empty()
    );
}

#[test]
fn reaction_smiles_errors() {
    assert!(matches!(
        ReactionRecord::from_reaction_smiles("CCO.CC"),
        Err(ReactionRecordError::NotAReaction(_))
    ));
    assert!(matches!(
        ReactionRecord::from_reaction_smiles("C(C>>C"),
        Err(ReactionRecordError::Smiles(_))
    ));
}

#[test]
fn canonical_reaction_smiles_ignores_how_the_reaction_was_written() {
    let one = ReactionRecord::from_reaction_smiles(ESTERIFICATION).unwrap();
    let two = ReactionRecord::from_reaction_smiles(
        "[OH:6][CH3:5].[OH:4][C:2]([CH3:1])=[O:3]>[H+]>[OH2:4].[CH3:5][O:6][C:2](=[O:3])[CH3:1]",
    )
    .unwrap();
    assert_eq!(
        one.to_canonical_reaction_smiles(true),
        two.to_canonical_reaction_smiles(true)
    );
    assert_eq!(
        one.to_canonical_reaction_smiles(false),
        two.to_canonical_reaction_smiles(false)
    );
    assert!(!one.to_canonical_reaction_smiles(false).contains(':'));
}

const RXN: &str = "$RXN

      ISIS     090220091541

  2  1
$MOL

  -ISIS-  09022009152D

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  1  0  0
    1.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  2  0  0
  1  2  1  0  0  0  0
M  END
$MOL

  -ISIS-  09022009152D

  1  0  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 Na  0  3  0  0  0  0  0  0  0  3  0  0
M  CHG  1   1   1
M  END
$MOL

  -ISIS-  09022009152D

  2  1  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  1  0  0
    1.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  2  0  0
  1  2  1  0  0  0  0
M  CHG  1   2  -1
M  END
";

#[test]
fn rxn_file_participants_and_map() {
    let reaction = ReactionRecord::from_rxn(RXN).unwrap();
    assert_eq!(reaction.reactants.len(), 2);
    assert_eq!(reaction.products.len(), 1);
    assert_eq!(
        reaction.to_reaction_smiles(true),
        "[CH3:1][OH:2].[Na+:3]>>[CH3:1][O-:2]"
    );
    assert_eq!(
        reaction.atom_map(),
        vec![((0, 0), (0, 0)), ((0, 1), (0, 1))]
    );
}

#[test]
fn rxn_file_errors() {
    assert!(matches!(
        ReactionRecord::from_rxn("$RXN V3000\n\n\n\nM  V30 COUNTS 1 1\n"),
        Err(ReactionRecordError::Header(_))
    ));
    assert!(matches!(
        ReactionRecord::from_rxn("CCO"),
        Err(ReactionRecordError::Header(_))
    ));
    let truncated = RXN.split("$MOL").take(3).collect::<Vec<_>>().join("$MOL");
    assert!(matches!(
        ReactionRecord::from_rxn(&truncated),
        Err(ReactionRecordError::Count {
            expected: 3,
            found: 2
        })
    ));
}

#[test]
fn rxn_and_reaction_smiles_agree() {
    let from_file = ReactionRecord::from_rxn(RXN).unwrap();
    let from_smiles =
        ReactionRecord::from_reaction_smiles(&from_file.to_reaction_smiles(true)).unwrap();
    assert_eq!(
        from_file.to_canonical_reaction_smiles(true),
        from_smiles.to_canonical_reaction_smiles(true)
    );
}

#[test]
fn rxn_with_an_r_group() {
    let block = RXN.replacen(
        "1.0000    0.0000    0.0000 O   0",
        "1.0000    0.0000    0.0000 R#  0",
        1,
    );
    let reaction = ReactionRecord::from_rxn(&block).unwrap();
    assert_eq!(reaction.reactants[0].atomic_numbers()[1], 0);
}

/// Hydrogens drawn as atoms give the same canonical reaction SMILES as
/// hydrogens folded into counts. The molecule is dihydropteroate as an
/// EC-BLAST RXN file in ChemRecon draws it, every hydrogen an atom.
#[test]
fn canonical_rxn_with_explicit_hydrogens() {
    let mol = include_str!("../../tests/dihydropteroate_explicit_h.mol");
    let rxn = format!("$RXN\n\n  test\n\n  1  0\n$MOL\n{mol}");
    let reaction = ReactionRecord::from_rxn(&rxn).unwrap();
    let smiles = reaction.to_reaction_smiles(false);
    assert_eq!(
        reaction.to_canonical_reaction_smiles(false),
        ReactionRecord::from_reaction_smiles(&smiles)
            .unwrap()
            .to_canonical_reaction_smiles(false)
    );
}
