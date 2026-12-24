//! Which events a rule finds, and how often it counts each.

use oxidane::molecule::canonical::CanonicalMolecule;
use oxidane::molecule::rule::{ReactionRule, RuleArity};

fn molecules(smiles: &[&str]) -> Vec<CanonicalMolecule> {
    let parse = |s: &&str| CanonicalMolecule::from_smiles(s).unwrap();
    smiles.iter().map(parse).collect()
}

/// (products, multiplicity) of every outcome.
fn outcomes(rule: &ReactionRule, reactants: &[&str]) -> Vec<(Vec<String>, usize)> {
    let reactants = molecules(reactants);
    rule.execute_unique(&reactants.iter().collect::<Vec<_>>())
        .into_iter()
        .map(|outcome| {
            assert_eq!(outcome.atom_maps.len(), outcome.multiplicity);
            let products = outcome.products.iter();
            (
                products.map(|p| p.smiles().to_string()).collect(),
                outcome.multiplicity,
            )
        })
        .collect()
}

fn multiplicities(smarts: &str, arity: RuleArity, reactants: &[&str]) -> Vec<usize> {
    let rule = ReactionRule::new_with_options("rule", smarts, arity, false).unwrap();
    outcomes(&rule, reactants)
        .into_iter()
        .map(|(_, n)| n)
        .collect()
}

#[test]
fn two_reactants_match_in_either_order() {
    const HYDRATION: &str = "[C:1]=[O:2].[OH2:3]>>[C:1]([O:2])[O:3]";
    for arity in [RuleArity::Any, RuleArity::Bimolecular] {
        let rule = ReactionRule::new("hydration", HYDRATION, arity).unwrap();
        let forward = outcomes(&rule, &["C=O", "O"]);
        assert_eq!(forward.len(), 1, "{arity:?}");
        assert_eq!(forward, outcomes(&rule, &["O", "C=O"]), "{arity:?}");
    }
}

#[test]
fn symmetric_rules_count_an_event_once() {
    const COUPLING: &str = "[C:1][Cl:3].[C:2][Cl:4]>>[C:1][C:2].[Cl:3][Cl:4]";
    assert_eq!(
        multiplicities(COUPLING, RuleArity::Bimolecular, &["CCl", "CCl"]),
        [1]
    );
    assert_eq!(
        multiplicities(COUPLING, RuleArity::Bimolecular, &["CCl", "CCCl"]),
        [1]
    );
    // Either chlorine of the first with the one of the second.
    assert_eq!(
        multiplicities(COUPLING, RuleArity::Bimolecular, &["ClCCl", "CCl"]),
        [2]
    );
    let reduction = "[C:1]=[C:2]>>[C:1][C:2]";
    assert_eq!(
        multiplicities(reduction, RuleArity::Unimolecular, &["C=C"]),
        [1]
    );
    // Atoms the rule adds alike on both ends.
    let dihydroxylation = "[C:1]=[C:2]>>[C:1](O)[C:2]O";
    assert_eq!(
        multiplicities(dihydroxylation, RuleArity::Unimolecular, &["C=C"]),
        [1]
    );
}

#[test]
fn equivalent_sites_are_different_events() {
    let oxidation = "[CH3:1]>>[C:1]O";
    assert_eq!(
        multiplicities(oxidation, RuleArity::Unimolecular, &["CCC"]),
        [2]
    );
    assert_eq!(
        multiplicities(oxidation, RuleArity::Unimolecular, &["CC(C)(C)C"]),
        [4]
    );
    // Each hydrogen named by the rule is an atom of its own.
    let abstraction = "[C:1][H:2]>>[C:1].[H:2]";
    assert_eq!(
        multiplicities(abstraction, RuleArity::Unimolecular, &["C"]),
        [4]
    );
    // Dihydroxyacetone isomerizes through either arm.
    let isomerization = "[O:1]-[C;!H0:2]-[C:3]=[O:4]>>[O:1]=[C:2]-[C:3]-[O:4]";
    assert_eq!(
        multiplicities(isomerization, RuleArity::Unimolecular, &["OCC(=O)CO"]),
        [2]
    );
}

/// Attack on either face of a ketone changes the same atoms in the same way
/// but sets the opposite configuration.
#[test]
fn faces_that_give_enantiomers_stay_apart() {
    let rule = ReactionRule::new(
        "addition",
        "[C:1](=[O:2])([C:3])[C:4]>>[C@H:1]([O:2])([C:3])[C:4]",
        RuleArity::Unimolecular,
    )
    .unwrap();
    let found = outcomes(&rule, &["CC(=O)CC"]);
    assert_eq!(found.len(), 2, "{found:?}");
    assert!(found.iter().all(|&(_, n)| n == 1), "{found:?}");
}

/// The SMARTS and the MØD form of one symmetric rule count alike.
#[test]
fn smarts_and_gml_rules_count_alike() {
    let gml = r#"rule [ ruleID "c"
        left [ edge [ source 1 target 3 label "-" ] edge [ source 2 target 4 label "-" ] ]
        context [ node [ id 1 label "C" ] node [ id 2 label "C" ]
                  node [ id 3 label "Cl" ] node [ id 4 label "Cl" ] ]
        right [ edge [ source 1 target 2 label "-" ] edge [ source 3 target 4 label "-" ] ] ]"#;
    let gml = ReactionRule::from_gml(gml).unwrap();
    let smarts = ReactionRule::new(
        "c",
        "[C:1][Cl:3].[C:2][Cl:4]>>[C:1][C:2].[Cl:3][Cl:4]",
        RuleArity::Bimolecular,
    )
    .unwrap();
    for pair in [
        ["CCl", "CCl"],
        ["CCl", "CCCl"],
        ["ClCCl", "ClCCl"],
        ["ClCCl", "CCCl"],
    ] {
        assert_eq!(outcomes(&gml, &pair), outcomes(&smarts, &pair), "{pair:?}");
    }
}
