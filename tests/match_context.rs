//! A combined match context is the analysis of the combined graph, and
//! applying a reaction with contexts gives what applying it without does.

use oxidane::io::MoleculeMatchContext;
use oxidane::molecule::reaction::ReactionSmarts;
use oxidane::prelude::*;

const MOLECULES: &[&str] = &[
    "CCO",
    "c1ccccc1O",
    "C1CCCCC1",
    "c1ccc2ccccc2c1",
    "C1CCCCCCCCCCCC1",
    "O=C1CC[C@H](N)CC1",
    "[O-]c1ccncc1",
    "C1CC2CCC1C2",
    "OCC=O",
    "OC1CCCCC1",
    "C=O",
];

fn molecule(smiles: &str) -> MolecularGraph {
    MolecularGraph::from_smiles_single(smiles).unwrap()
}

#[test]
fn combined_context_is_the_context_of_the_combined_graph() {
    let molecules: Vec<MolecularGraph> = MOLECULES.iter().map(|s| molecule(s)).collect();
    let contexts: Vec<MoleculeMatchContext> =
        molecules.iter().map(MoleculeMatchContext::new).collect();
    for (i, a) in molecules.iter().enumerate() {
        for (j, b) in molecules.iter().enumerate() {
            let combined = MolecularGraph::combine(&[a, b]);
            assert_eq!(
                MoleculeMatchContext::combine(&[&contexts[i], &contexts[j]]),
                MoleculeMatchContext::new(&combined),
                "{} + {}",
                MOLECULES[i],
                MOLECULES[j]
            );
        }
    }
    let all: Vec<&MolecularGraph> = molecules.iter().collect();
    let all_contexts: Vec<&MoleculeMatchContext> = contexts.iter().collect();
    assert_eq!(
        MoleculeMatchContext::combine(&all_contexts),
        MoleculeMatchContext::new(&MolecularGraph::combine(&all))
    );
}

#[test]
fn applying_with_contexts_changes_nothing() {
    let reactions = [
        // RDKit's reading, with ring and aromaticity primitives.
        ReactionSmarts::parse("[C;R:1]-[OH1:2].[C;!R:3]=[O:4]>>[C:1]-[O:2]-[C:3]-[O:4]").unwrap(),
        ReactionSmarts::parse("[c;r6:1]-[OH1:2].[C:3]=[O:4]>>[c:1]-[O:2]-[C:3]-[O:4]").unwrap(),
        ReactionSmarts::parse("[C:1]=[O:2]>>[C:1]-[O:2]").unwrap(),
        // A double pushout, which matches the Kekule bonds of aromatic rings.
        ReactionSmarts::parse_dpo(
            "[#6+0:1]=[#6+0:2]-[#8+0:3]-[#1+0:4]>>[#6+0:1](-[#1+0:4])-[#6+0:2]=[#8+0:3]",
        )
        .unwrap(),
        ReactionSmarts::parse_dpo(
            "[#6+0:1](-[#1+0:7])-[#6+0:2]=[#8+0:3].[#8+0:5]=[#6+0:6]\
             >>[#6+0:1](-[#6+0:6]-[#8+0:5]-[#1+0:7])-[#6+0:2]=[#8+0:3]",
        )
        .unwrap(),
    ];
    let molecules: Vec<MolecularGraph> = MOLECULES.iter().map(|s| molecule(s)).collect();
    let contexts: Vec<MoleculeMatchContext> =
        molecules.iter().map(MoleculeMatchContext::new).collect();
    let smiles = |products: Vec<MolecularGraph>| -> Vec<String> {
        products.iter().map(|p| p.to_smiles()).collect()
    };
    for reaction in &reactions {
        let mut products = 0;
        for (i, a) in molecules.iter().enumerate() {
            assert_eq!(
                smiles(reaction.apply_with(a, &contexts[i])),
                smiles(reaction.apply(a))
            );
            products += reaction.apply(a).len();
            for (j, b) in molecules.iter().enumerate() {
                products += reaction.apply_to(&[a, b]).len();
                assert_eq!(
                    smiles(reaction.apply_to_with(&[a, b], &[&contexts[i], &contexts[j]])),
                    smiles(reaction.apply_to(&[a, b])),
                    "{} + {}",
                    MOLECULES[i],
                    MOLECULES[j]
                );
            }
        }
        assert!(products > 0, "a reaction that never applies tests nothing");
    }
}
