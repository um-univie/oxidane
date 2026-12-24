//! The formose rules and start species shared by the network tests.

#![allow(dead_code)]

use oxidane::molecule::canonical::CanonicalMolecule;
use oxidane::molecule::rule::{ReactionRule, RuleArity};

/// Formaldehyde dimerization, aldol addition, retro-aldol cleavage and
/// keto-enol (aldose-ketose) isomerization, products capped at
/// `max_carbons` carbons.
pub fn formose_rules(max_carbons: Option<usize>) -> Vec<ReactionRule> {
    [
        (
            "Formaldehyde Dimerization",
            "[C;H2:1]=[O:2].[C;H2:3]=[O:4]>>[O:2]-[C:1]-[C:3]=[O:4]",
            RuleArity::Bimolecular,
        ),
        (
            "Aldol Addition",
            "[C;!H0:1]-[C:2]=[O:3].[C:4]=[O:5]>>[C:2](=[O:3])-[C:1]-[C:4]-[O:5]",
            RuleArity::Bimolecular,
        ),
        (
            "Retro-Aldol Cleavage",
            "[C:2](=[O:3])-[C:1]-[C:4]-[O:5]>>[C:1]-[C:2]=[O:3].[C:4]=[O:5]",
            RuleArity::Unimolecular,
        ),
        (
            "Keto-Enol / Aldose-Ketose Isomerization",
            "[O:1]-[C;!H0:2]-[C:3]=[O:4]>>[O:1]=[C:2]-[C:3]-[O:4]",
            RuleArity::Unimolecular,
        ),
    ]
    .into_iter()
    .map(|(name, smarts, arity)| {
        let rule = ReactionRule::new(name, smarts, arity).unwrap();
        match max_carbons {
            Some(m) => rule.with_max_carbons(m),
            None => rule,
        }
    })
    .collect()
}

pub fn formaldehyde() -> CanonicalMolecule {
    CanonicalMolecule::from_smiles("C=O").unwrap()
}

pub fn glycolaldehyde() -> CanonicalMolecule {
    CanonicalMolecule::from_smiles("OCC=O").unwrap()
}
