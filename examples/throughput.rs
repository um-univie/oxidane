//! Single-threaded throughput of the operations most pipelines run on every
//! record, on a fixed PubChem sample (`benches/data/pubchem_3000.tsv`, public
//! domain, every 1246th CID-SMILES record of the PubChem compound collection).
//!
//! Prints one line per operation, `name microseconds-per-record`, the best of
//! `ROUNDS` passes. The CI throughput check builds this example on the base
//! and the head of a pull request and compares the two on one runner, since
//! absolute times differ between machines.
//!
//! ```text
//! cargo run --release --example throughput [-- path/to/records.tsv]
//! ```

use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use oxidane::io::{MoleculeMatchContext, parse_cxsmarts, smarts_matches_with};
use oxidane::molecule::tautomer::TautomerRules;
use oxidane::prelude::*;
use std::time::Instant;

/// Passes per operation; the fastest counts, which removes most scheduling
/// noise on a shared runner.
const ROUNDS: usize = 3;

/// Functional groups common in screening.
const SMARTS: [&str; 12] = [
    "c1ccccc1",
    "[OX2H]",
    "C(=O)[OX2H1]",
    "C(=O)N",
    "S(=O)(=O)N",
    "[#6]Cl",
    "[F,Cl,Br,I]",
    "c1ccncc1",
    "[nH]",
    "C#N",
    "[N+](=O)[O-]",
    "C=CC=O",
];

fn best(mut work: impl FnMut() -> usize) -> (f64, usize) {
    let mut fastest = f64::INFINITY;
    let mut checksum = 0;
    for _ in 0..ROUNDS {
        let start = Instant::now();
        checksum = work();
        fastest = fastest.min(start.elapsed().as_secs_f64());
    }
    (fastest, checksum)
}

fn main() {
    let path = std::env::args().nth(1).unwrap_or_else(|| {
        concat!(env!("CARGO_MANIFEST_DIR"), "/benches/data/pubchem_3000.tsv").to_string()
    });
    let text = std::fs::read_to_string(&path).expect("readable record file");
    let smiles: Vec<&str> = text
        .lines()
        .filter_map(|line| line.split('\t').nth(1))
        .collect();
    let records = smiles.len() as f64;
    let per_record = |seconds: f64| 1e6 * seconds / records;

    let (seconds, checksum) = best(|| {
        smiles
            .iter()
            .filter(|s| MolecularGraph::from_smiles(s).is_ok())
            .count()
    });
    println!("parse {:.2} {checksum}", per_record(seconds));

    let (seconds, checksum) = best(|| {
        smiles
            .iter()
            .filter_map(|s| canonicalize_and_sort_smiles(s, true).ok())
            .map(|c| c.len())
            .sum()
    });
    println!("canonical_smiles {:.2} {checksum}", per_record(seconds));

    let molecules: Vec<MolecularGraph> = smiles
        .iter()
        .filter_map(|s| MolecularGraph::from_smiles(s).ok())
        .map(|parts| MolecularGraph::combine(&parts.iter().collect::<Vec<_>>()))
        .collect();
    let rules = TautomerRules::default();
    let (seconds, checksum) = best(|| molecules.iter().map(|m| m.tautomer_key(&rules).len()).sum());
    println!("tautomer_key {:.2} {checksum}", per_record(seconds));

    let queries: Vec<_> = SMARTS
        .iter()
        .map(|q| parse_cxsmarts(q).expect("valid SMARTS"))
        .collect();
    let (seconds, checksum) = best(|| {
        molecules
            .iter()
            .map(|m| {
                let context = MoleculeMatchContext::new(m);
                queries
                    .iter()
                    .filter(|q| smarts_matches_with(q, m, &context))
                    .count()
            })
            .sum()
    });
    println!(
        "substructure_12_queries {:.2} {checksum}",
        per_record(seconds)
    );
}
