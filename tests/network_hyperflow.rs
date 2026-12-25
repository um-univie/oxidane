//! Hyperflows: integer pathways through a network, and whether they run.

#![cfg(feature = "network")]

mod common;

use common::{formaldehyde, formose_rules, glycolaldehyde};
use oxidane::network::NetworkError;
use oxidane::network::expansion::{ExpansionLimits, expand};
use oxidane::network::hyperflow::{
    FlowNetwork, FlowQuery, Hyperflow, MAX_COUNT, hyperflows, realize,
};
use std::collections::HashMap;

fn formose(max_carbons: usize) -> FlowNetwork {
    let limits = ExpansionLimits {
        max_carbons: Some(max_carbons),
        ..Default::default()
    };
    let net = expand(
        &formose_rules(Some(max_carbons)),
        &[formaldehyde(), glycolaldehyde()],
        limits,
    );
    FlowNetwork::from_expansion(&net)
}

fn id(net: &FlowNetwork, smiles: &str) -> usize {
    let canonical = oxidane::molecule::CanonicalMolecule::from_smiles(smiles).unwrap();
    net.species_index(canonical.smiles()).unwrap()
}

/// Every species balances: in + made = out + used.
fn check_balance(net: &FlowNetwork, flow: &Hyperflow) {
    let mut net_change: HashMap<usize, i64> = HashMap::new();
    for &(r, n) in &flow.reactions {
        for &s in &net.reactions[r].reactants {
            *net_change.entry(s).or_insert(0) -= i64::from(n);
        }
        for &s in &net.reactions[r].products {
            *net_change.entry(s).or_insert(0) += i64::from(n);
        }
    }
    for &(s, n) in &flow.inputs {
        *net_change.entry(s).or_insert(0) += i64::from(n);
    }
    for &(s, n) in &flow.outputs {
        *net_change.entry(s).or_insert(0) -= i64::from(n);
    }
    assert!(net_change.values().all(|&v| v == 0), "{net_change:?}");
}

fn query(net: &FlowNetwork, inputs: &[&str], target: &str) -> FlowQuery {
    FlowQuery {
        inputs: inputs.iter().map(|s| id(net, s)).collect(),
        outputs: Vec::new(),
        target: id(net, target),
        amount: 1,
        autocatalytic: false,
        max_count: 10,
        max_firings: None,
        minimal: true,
        rounds: Some(12),
    }
}

#[test]
fn routes_to_a_tetrose_cheapest_first() {
    let net = formose(4);
    let q = query(&net, &["C=O", "OCC=O"], "OCC(O)C(O)C=O");
    let flows = hyperflows(&net, &q, 4).unwrap();
    assert!(flows.len() >= 2, "{}", flows.len());
    for pair in flows.windows(2) {
        assert!(pair[0].len() <= pair[1].len());
    }
    for flow in &flows {
        check_balance(&net, flow);
        assert_eq!(flow.outputs, vec![(q.target, 1)]);
        let order = realize(&net, flow, &[], 100_000)
            .unwrap()
            .expect("runs from its inputs");
        assert_eq!(order.len() as u32, flow.len());
    }
    // The cheapest: glycolaldehyde adds to glycolaldehyde; then two
    // formaldehydes add to it, with isomerizations between.
    let (hcho, gly) = (id(&net, "C=O"), id(&net, "OCC=O"));
    assert_eq!(
        (flows[0].inputs.clone(), flows[0].len()),
        (vec![(gly, 2)], 1)
    );
    assert_eq!(flows[1].inputs, vec![(hcho, 2), (gly, 1)]);
    assert_eq!(flows[1].len(), 4);
    // Supports differ, and none contains another.
    for (i, a) in flows.iter().enumerate() {
        for b in &flows[i + 1..] {
            let (sa, sb): (Vec<_>, Vec<_>) = (
                a.reactions.iter().map(|r| r.0).collect(),
                b.reactions.iter().map(|r| r.0).collect(),
            );
            assert!(!sa.iter().all(|r| sb.contains(r)));
        }
    }
}

/// The formose cycle: glycolaldehyde and two formaldehydes make two
/// glycolaldehydes, through a tetrose and its retro-aldol cleavage.
#[test]
fn glycolaldehyde_is_autocatalytic() {
    let net = formose(4);
    let mut q = query(&net, &["C=O"], "OCC=O");
    q.autocatalytic = true;
    let flows = hyperflows(&net, &q, 1).unwrap();
    let flow = &flows[0];
    check_balance(&net, flow);
    let (hcho, gly) = (id(&net, "C=O"), id(&net, "OCC=O"));
    assert_eq!(flow.inputs, vec![(hcho, 2), (gly, 1)]);
    assert_eq!(flow.outputs, vec![(gly, 2)]);
    assert!(
        flow.reactions
            .iter()
            .any(|&(r, _)| net.reactions[r].label.contains("Retro"))
    );
    let order = realize(&net, flow, &[], 100_000).unwrap().expect("runs");
    assert_eq!(order.len() as u32, flow.len());
}

/// A catalyst must be there before it is made again: the flow balances,
/// but runs only if it may borrow one.
#[test]
fn a_catalytic_flow_runs_only_with_a_borrowed_catalyst() {
    let net = FlowNetwork::new(
        Vec::new(),
        [
            (
                vec!["CC".into(), "[Pt]".into()],
                vec!["C=C.[Pt]".into()],
                "bind".into(),
            ),
            (
                vec!["C=C.[Pt]".into()],
                vec!["[Pt]".into(), "C=C".into()],
                "release".into(),
            ),
        ],
    );
    let flow = Hyperflow {
        reactions: vec![(0, 1), (1, 1)],
        inputs: vec![(0, 1)],
        outputs: vec![(3, 1)],
    };
    check_balance(&net, &flow);
    assert_eq!(realize(&net, &flow, &[], 1000).unwrap(), None);
    let borrow = [(1, 1)];
    assert_eq!(
        realize(&net, &flow, &borrow, 1000).unwrap(),
        Some(vec![0, 1])
    );
}

#[test]
fn nothing_found_when_nothing_reaches_the_target() {
    let net = formose(4);
    let q = query(&net, &["OCC=O"], "OCC(O)C(O)C=O");
    let mut q2 = q.clone();
    q2.inputs.clear();
    assert!(hyperflows(&net, &q2, 3).unwrap().is_empty());
}

/// Unrealizable flows are skipped when asked, and found when not.
#[test]
fn only_flows_that_can_fire_when_asked() {
    // The cheapest balanced flow to CCCC borrows a CC that `swap` gives
    // back, so it cannot fire from C alone; making the CC first can, and
    // leaves it over as a byproduct.
    let net = FlowNetwork::new(
        Vec::new(),
        [
            (vec!["C".into()], vec!["CC".into()], "slow".into()),
            (vec!["CC".into()], vec!["CCC".into()], "grow".into()),
            (
                vec!["CCC".into(), "C".into()],
                vec!["CC".into(), "CCCC".into()],
                "swap".into(),
            ),
        ],
    );
    let mut q = FlowQuery {
        inputs: vec![0],
        outputs: vec![1],
        target: 3,
        amount: 1,
        autocatalytic: false,
        max_count: 5,
        max_firings: None,
        minimal: true,
        rounds: None,
    };
    let any = hyperflows(&net, &q, 1).unwrap();
    assert_eq!(any[0].len(), 2, "grow + swap, borrowing CC");
    assert_eq!(realize(&net, &any[0], &[], 1000).unwrap(), None);
    q.rounds = Some(12);
    let runnable = hyperflows(&net, &q, 1).unwrap();
    assert_eq!(runnable[0].len(), 3, "slow + grow + swap");
    check_balance(&net, &runnable[0]);
}

fn network(reactions: &[(&[&str], &[&str])]) -> FlowNetwork {
    let names = |side: &[&str]| side.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    FlowNetwork::new(
        Vec::new(),
        reactions
            .iter()
            .map(|(from, to)| (names(from), names(to), String::new())),
    )
}

/// A catalyst goes in and comes out again. The flow lists it, in the least
/// amount that lets the reactions fire.
#[test]
fn scheduled_flows_list_the_catalysts_they_need() {
    let net = network(&[(&["A", "E"], &["X"]), (&["X"], &["T", "E"])]);
    let [a, e, t] = ["A", "E", "T"].map(|s| net.species_index(s).unwrap());
    let query = |amount| FlowQuery {
        inputs: vec![a, e],
        outputs: vec![e],
        target: t,
        amount,
        autocatalytic: false,
        max_count: 5,
        max_firings: None,
        minimal: true,
        rounds: Some(6),
    };
    for amount in [1, 3] {
        let flows = hyperflows(&net, &query(amount), 3).unwrap();
        assert_eq!(flows.len(), 1);
        assert_eq!(flows[0].inputs, vec![(a, amount), (e, 1)]);
        let mut outputs = vec![(e, 1), (t, amount)];
        outputs.sort_unstable();
        assert_eq!(flows[0].outputs, outputs);
        check_balance(&net, &flows[0]);
        assert!(realize(&net, &flows[0], &[], 1000).unwrap().is_some());
    }
    // A flow that only has to balance needs no catalyst present.
    let balanced = FlowQuery {
        rounds: None,
        ..query(1)
    };
    assert_eq!(
        hyperflows(&net, &balanced, 1).unwrap()[0].inputs,
        vec![(a, 1)]
    );
}

/// Firing order is searched without recursion, so long flows do not overflow
/// the stack.
#[test]
fn long_flows_are_realized() {
    const FIRINGS: u32 = 200_000;
    let net = network(&[(&["A"], &["B"])]);
    let flow = Hyperflow {
        reactions: vec![(0, FIRINGS)],
        inputs: vec![(net.species_index("A").unwrap(), FIRINGS)],
        outputs: vec![(net.species_index("B").unwrap(), FIRINGS)],
    };
    let order = realize(&net, &flow, &[], FIRINGS as usize + 1)
        .unwrap()
        .unwrap();
    assert_eq!(order.len(), FIRINGS as usize);
}

/// On random networks, every scheduled flow fires from the inputs it lists,
/// and no catalyst among them could be left out.
#[test]
fn scheduled_flows_fire_on_random_networks() {
    use rand::{RngExt, SeedableRng, rngs::StdRng};
    const SPECIES: usize = 7;
    const NETWORKS: u64 = 150;
    let mut catalysed = 0;
    for seed in 0..NETWORKS {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut side = |most: usize| -> Vec<String> {
            let n = rng.random_range(1..=most);
            (0..n)
                .map(|_| format!("S{}", rng.random_range(0..SPECIES)))
                .collect()
        };
        let reactions: Vec<_> = (0..8).map(|_| (side(2), side(2), String::new())).collect();
        let net = FlowNetwork::new((0..SPECIES).map(|i| format!("S{i}")), reactions);
        let query = FlowQuery {
            inputs: vec![0, 1, 2],
            outputs: vec![1, 2, 3],
            target: SPECIES - 1,
            amount: 1,
            autocatalytic: false,
            max_count: 4,
            max_firings: Some(6),
            minimal: true,
            rounds: Some(6),
        };
        for flow in hyperflows(&net, &query, 3).unwrap() {
            check_balance(&net, &flow);
            let fires = |flow: &Hyperflow| realize(&net, flow, &[], 100_000).unwrap().is_some();
            assert!(fires(&flow), "seed {seed}: {flow:?}");
            for &(s, _) in &flow.inputs {
                if !flow.outputs.iter().any(|&(o, _)| o == s) {
                    continue;
                }
                catalysed += 1;
                let less = |side: &[(usize, u32)]| {
                    side.iter()
                        .map(|&(o, n)| (o, n - u32::from(o == s)))
                        .collect()
                };
                let without = Hyperflow {
                    reactions: flow.reactions.clone(),
                    inputs: less(&flow.inputs),
                    outputs: less(&flow.outputs),
                };
                assert!(!fires(&without), "seed {seed}: {flow:?} needs less of S{s}");
            }
        }
    }
    assert!(catalysed > 0);
}

/// `max_count` up to its limit finds every route; above, where the solver
/// can no longer tell a reaction in use from one that is not, is an error.
#[test]
fn large_counts_are_exact_or_refused() {
    let net = network(&[
        (&["A"], &["B"]),
        (&["B"], &["D"]),
        (&["A"], &["C"]),
        (&["C"], &["D"]),
    ]);
    let [a, d] = ["A", "D"].map(|s| net.species_index(s).unwrap());
    let query = |max_count| FlowQuery {
        max_count,
        ..FlowQuery::new(vec![a], d)
    };
    for max_count in [1, 10, MAX_COUNT] {
        let flows = hyperflows(&net, &query(max_count), 5).unwrap();
        assert_eq!(flows.len(), 2, "max_count {max_count}");
        assert_ne!(flows[0].reactions, flows[1].reactions);
    }
    assert!(matches!(
        hyperflows(&net, &query(MAX_COUNT + 1), 5),
        Err(NetworkError::Invalid(_))
    ));
}

#[test]
fn chains_longer_than_the_rounds_are_not_found() {
    let net = network(&[(&["A"], &["B"]), (&["B"], &["C"]), (&["C"], &["D"])]);
    let [a, d] = ["A", "D"].map(|s| net.species_index(s).unwrap());
    let found = |rounds| {
        let query = FlowQuery {
            rounds: Some(rounds),
            ..FlowQuery::new(vec![a], d)
        };
        hyperflows(&net, &query, 5).unwrap().len()
    };
    assert_eq!([1, 2, 3, 9].map(found), [0, 0, 1, 1]);
}

/// Fewer rounds need more of a catalyst, as fewer of its turns fit in.
#[test]
fn catalysts_are_the_least_the_rounds_allow() {
    let net = network(&[(&["A", "E"], &["X"]), (&["X"], &["T", "E"])]);
    let [a, e, t] = ["A", "E", "T"].map(|s| net.species_index(s).unwrap());
    let catalyst = |rounds| {
        let query = FlowQuery {
            outputs: vec![e],
            amount: 4,
            rounds: Some(rounds),
            ..FlowQuery::new(vec![a, e], t)
        };
        let flows = hyperflows(&net, &query, 1).unwrap();
        check_balance(&net, &flows[0]);
        let input = flows[0].inputs.iter().find(|&&(s, _)| s == e);
        input.unwrap().1
    };
    assert_eq!([2, 4, 8].map(catalyst), [4, 2, 1]);
}
