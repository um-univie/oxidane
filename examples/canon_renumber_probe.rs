//! Debug probe: canonical SMILES of one SMILES under random renumberings.
use oxidane::graph_algorithms::mol_canonization::{Canonizer, reorder_molecule};
use oxidane::prelude::*;
use std::collections::BTreeMap;
use std::io::BufRead;
fn main() {
    let line = std::io::stdin().lock().lines().next().unwrap().unwrap();
    let base = MolecularGraph::from_smiles_single(line.trim()).unwrap();
    let n = base.len();
    let mut state: u64 = 7;
    let mut seen: BTreeMap<String, usize> = BTreeMap::new();
    for _ in 0..40 {
        let mut order: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            order.swap(i, (state >> 33) as usize % (i + 1));
        }
        let mut m = base.clone();
        reorder_molecule(&mut m, &order);
        let written = m.to_smiles();
        let read = MolecularGraph::from_smiles_single(&written).unwrap();
        let canonical = Canonizer::new().canonize(&read).to_smiles();
        *seen.entry(canonical).or_default() += 1;
    }
    for (smiles, count) in seen {
        println!("{count}\t{smiles}");
    }
}
