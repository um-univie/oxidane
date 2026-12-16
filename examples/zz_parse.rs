use oxidane::prelude::*;
fn main() {
    for s in std::env::args().skip(1) {
        let perceived = MolecularGraph::from_smiles_single(&s).map(|m| m.to_smiles());
        let canon =
            oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles(&s, false);
        println!("{s}\n  perceived: {perceived:?}\n  canonical: {canon:?}");
    }
}
