//! `canon_cli SMILES...`: prints the canonical SMILES of each argument.
fn main() {
    for s in std::env::args().skip(1) {
        match oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles(&s, false) {
            Ok(c) => println!("{s}\t{c}"),
            Err(e) => println!("{s}\tERR {e:?}"),
        }
    }
}
