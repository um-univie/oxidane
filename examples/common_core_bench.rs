//! Wall-clock cost of `find_common_core` over groups of molecules.
//!
//! Reads a tab-separated file, one group per line: a name, then the
//! group's SMILES. Prints each group's core size, time and whether it timed
//! out, then the total. Unparsable SMILES are skipped, as a library search
//! would skip them.
//!
//! ```text
//! cargo run --release --example common_core_bench -- groups.tsv [timeout_s] [group ...]
//! ```
//!
//! `CORE_OPTIONS=relaxed` or `CORE_OPTIONS=mces` switches from ambispec's
//! core search to its fallback or its MCES search.
use oxidane::graph_algorithms::mcsplit::{
    AtomComparison, BondComparison, McsOptions, find_common_core,
};
use oxidane::io::SmilesParseOptions;
use oxidane::prelude::*;
use std::time::{Duration, Instant};

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .expect("usage: common_core_bench groups.tsv [timeout_s] [group ...]");
    let timeout = args
        .next()
        .map(|t| t.parse::<f64>().expect("timeout in seconds"))
        .filter(|&t| t > 0.0)
        .map(Duration::from_secs_f64);
    let only: Vec<String> = args.collect();
    // CORE_OPTIONS=relaxed or mces picks ambispec's other two searches.
    let options = match std::env::var("CORE_OPTIONS").as_deref() {
        Ok("relaxed") => McsOptions {
            atoms: AtomComparison::Elements,
            bonds: BondComparison::Any,
            connected: true,
            ..Default::default()
        },
        Ok("mces") => McsOptions {
            atoms: AtomComparison::Elements,
            bonds: BondComparison::Order,
            complete_rings_only: true,
            ..Default::default()
        },
        _ => McsOptions {
            atoms: AtomComparison::Elements,
            bonds: BondComparison::AromaticAsSingle,
            ring_matches_ring_only: true,
            complete_rings_only: true,
            connected: true,
        },
    };
    let parse = SmilesParseOptions::default();
    let text = std::fs::read_to_string(&path).expect("read groups");
    let (mut total, mut timeouts) = (Duration::ZERO, 0);
    for line in text.lines() {
        let mut fields = line.split('\t');
        let name = fields.next().unwrap_or_default();
        if !only.is_empty() && !only.iter().any(|o| o == name) {
            continue;
        }
        let molecules: Vec<MolecularGraph> = fields
            .filter_map(|s| MolecularGraph::from_smiles_single_with(s, parse).ok())
            .collect();
        if molecules.len() < 2 {
            continue;
        }
        let start = Instant::now();
        let core = find_common_core(&molecules, &options, timeout);
        let elapsed = start.elapsed();
        total += elapsed;
        let (bonds, timed_out) =
            core.map_or((0, false), |c| (c.reference_bonds.len(), c.timed_out));
        timeouts += usize::from(timed_out);
        println!(
            "{name}\t{}\t{bonds}\t{:.4}\t{}",
            molecules.len(),
            elapsed.as_secs_f64(),
            if timed_out { "timeout" } else { "" }
        );
    }
    println!("total\t{:.2}s\ttimeouts\t{timeouts}", total.as_secs_f64());
}
