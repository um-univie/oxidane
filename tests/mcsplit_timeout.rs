use oxidane::graph_algorithms::mcsplit::*;
use oxidane::molecule::MolecularGraph;
use std::time::Duration;

#[test]
fn zero_budget_is_not_a_no_match_result() {
    let a = MolecularGraph::from_smiles_single("CCO").unwrap();
    let b = MolecularGraph::from_smiles_single("CCCO").unwrap();
    assert!(matches!(
        find_maximum_common_edge_subgraph_with_timeout(&a, &b, Some(Duration::ZERO)),
        Err(SearchTimeout)
    ));
    assert!(matches!(
        find_maximum_common_induced_subgraph_with_timeout(&a, &b, Some(Duration::ZERO)),
        Err(SearchTimeout)
    ));
    assert!(matches!(
        find_common_edge_subgraph_multi_with_timeout(&[a, b], Some(Duration::ZERO)),
        Err(SearchTimeout)
    ));
}

#[test]
fn completed_timed_searches_agree_with_unlimited_searches() {
    let a = MolecularGraph::from_smiles_single("C1CCCCC1").unwrap();
    let b = MolecularGraph::from_smiles_single("CCCCCC").unwrap();
    let budget = Some(Duration::from_secs(5));
    let edge = find_maximum_common_edge_subgraph_with_timeout(&a, &b, budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        edge.num_bonds(),
        find_maximum_common_edge_subgraph(&a, &b)
            .unwrap()
            .num_bonds()
    );
    let induced = find_maximum_common_induced_subgraph_with_timeout(&a, &b, budget)
        .unwrap()
        .unwrap();
    assert_eq!(
        induced.num_atoms(),
        find_maximum_common_induced_subgraph(&a, &b)
            .unwrap()
            .num_atoms()
    );
    let unrelated = MolecularGraph::from_smiles_single("NN").unwrap();
    assert!(
        find_maximum_common_edge_subgraph_with_timeout(&a, &unrelated, budget)
            .unwrap()
            .is_none()
    );
    assert!(
        find_common_edge_subgraph_multi_with_timeout(&[a, b, unrelated], budget)
            .unwrap()
            .is_none()
    );
}
