//! Hyperflows: integer pathways through a network, and whether they run.

#![cfg(feature = "network")]

mod common;

use common::{formaldehyde, formose_rules, glycolaldehyde};
use oxidane::network::expansion::{ExpansionLimits, expand};
use oxidane::network::hyperflow::{FlowNetwork, FlowQuery, Hyperflow, hyperflows, realize};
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
