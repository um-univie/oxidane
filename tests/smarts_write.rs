use oxidane::atom::Atom;
use oxidane::io::{SMARTSMatcher, SmartsWriteError, parse_cxsmarts};
use oxidane::prelude::*;

#[test]
fn extracted_query_preserves_atoms_edges_and_mapping_order() {
    let source = MolecularGraph::from_smiles_single("CC(O)C(=O)N").unwrap();
    let order = [5, 0, 4, 2, 3, 1];
    let fragment = source.subgraph(&order).unwrap();
    let query = parse_cxsmarts(&fragment.to_smarts(false).unwrap()).unwrap();
    assert_eq!(query.atoms.len(), order.len());
    assert_eq!(query.bonds.len(), 5);
    assert_eq!(
        SMARTSMatcher::new(&query, &source).find_mappings(false, 100),
        vec![order.to_vec()]
    );
}

#[test]
fn ring_labels_use_portable_single_and_double_digit_syntax() {
    let mut graph = MolecularGraph::from_atoms(&vec![Atom::new(6); 20]);
    for atom in 0..10 {
        graph.add_bond(atom, atom + 10, BondOrder::Single);
    }
    let text = graph.to_smarts(false).unwrap();
    assert!(text.starts_with("[#6;+0]-1.[#6;+0]-2."));
    assert!(!text.contains("%0"));
    assert_eq!(text.matches("%10").count(), 2);
    assert_eq!(parse_cxsmarts(&text).unwrap().bonds.len(), 10);
}

#[test]
fn extended_labels_and_reuse_preserve_large_graphs() {
    let mut graph = MolecularGraph::from_atoms(&vec![Atom::new(6); 200]);
    for atom in 0..100 {
        graph.add_bond(atom, atom + 100, BondOrder::Single);
    }
    let text = graph.to_smarts(false).unwrap();
    assert!(text.contains("%(100)"));
    assert_eq!(parse_cxsmarts(&text).unwrap().bonds.len(), 100);
    let order: Vec<_> = (0..100).flat_map(|atom| [atom, atom + 100]).collect();
    let query = parse_cxsmarts(&graph.subgraph(&order).unwrap().to_smarts(false).unwrap()).unwrap();
    assert_eq!(query.atoms.len(), 200);
    assert_eq!(query.bonds.len(), 100);
}

#[test]
fn unsupported_graphs_return_errors() {
    let empty = MolecularGraph::from_atoms(&[]);
    assert_eq!(empty.to_smarts(false), Err(SmartsWriteError::Empty));
    let stereo = MolecularGraph::from_smiles_single("F/C=C/F").unwrap();
    assert!(stereo.to_smarts(false).is_ok());
    assert!(stereo.to_smarts(true).is_ok());
    // A dative bond has a direction, so `C->C` maps onto itself one way only.
    for (order, mappings) in [(BondOrder::Coordinate, 1), (BondOrder::Quadruple, 2)] {
        let mut graph = MolecularGraph::from_atoms(&[Atom::new(6), Atom::new(6)]);
        graph.add_bond(0, 1, order);
        let query = parse_cxsmarts(&graph.to_smarts(false).unwrap()).unwrap();
        assert_eq!(
            SMARTSMatcher::new(&query, &graph)
                .find_mappings(false, 10)
                .len(),
            mappings
        );
    }
}

#[test]
fn malformed_extended_ring_labels_are_rejected() {
    for text in [
        "C%().C%()",
        "C%(1",
        "C%(1].C%(1]",
        "C%(x).C%(x)",
        "C%(999999999999999999999999999)",
    ] {
        assert!(parse_cxsmarts(text).is_err(), "{text}");
    }
}

#[test]
fn incomplete_stereo_frames_require_explicit_opt_out() {
    use oxidane::molecule::chirality::ChiralClass;
    let mut graph = MolecularGraph::from_atoms(&[Atom::new(6)]);
    graph.initialize_chiral_classes();
    for class in [
        ChiralClass::TH(1),
        ChiralClass::AL(1),
        ChiralClass::SP(1),
        ChiralClass::TB(1),
        ChiralClass::OH(1),
    ] {
        graph.chiral_classes_mut().unwrap()[0] = class;
        assert_eq!(
            graph.to_smarts(false),
            Err(SmartsWriteError::Stereochemistry)
        );
        assert!(graph.to_smarts(true).is_ok());
        assert_eq!(graph.get_chiral_class(0), class);
    }
}

#[test]
fn coordinate_arrows_and_quadruple_bonds_are_predicates_not_reactions() {
    let mut graph = MolecularGraph::from_atoms(&[Atom::new(7), Atom::new(29)]);
    graph.add_bond(0, 1, BondOrder::Coordinate);
    // The arrow is read from the atom before it, at a ring closure from the
    // atom the digit is written on.
    for text in [
        "N->[Cu]",
        "[Cu]<-N",
        "N->1.[Cu]1",
        "N1.[Cu]<-1",
        "N!-,!$[Cu]",
    ] {
        let query = parse_cxsmarts(text).unwrap();
        assert!(!query.is_reaction);
        assert!(SMARTSMatcher::new(&query, &graph).has_match(), "{text}");
    }
    for text in ["N-[Cu]", "N$[Cu]", "N<-[Cu]", "[Cu]->N", "N<-1.[Cu]1"] {
        let query = parse_cxsmarts(text).unwrap();
        assert!(!SMARTSMatcher::new(&query, &graph).has_match());
    }
    assert!(
        parse_cxsmarts("[N:1]->[Cu:2]>>[N:1].[Cu:2]")
            .unwrap()
            .is_reaction
    );
    assert!(parse_cxsmarts("[$(N->[Cu])]").is_ok());
    for text in ["N<Cu", "N<", "N->", "C$", "C%(10).C%(11)"] {
        assert!(parse_cxsmarts(text).is_err(), "{text}");
    }
}
