//! Tautomer keys read back into structures.
//!
//! Reads one SMILES per line from stdin, computes its tautomer key under the
//! default rules, reads the key back with
//! `tautomer_key_reader::structure_from_tautomer_key` and checks that the
//! structure has the same key. Prints, tab-separated, the input, `ok`,
//! `no_structure`, `mismatch`, `error` or `panic`, the key and the structure read.
use oxidane::molecule::tautomer::{TautomerRules, tautomer_key, tautomer_key_from_smiles};
use oxidane::molecule::tautomer_key_reader::structure_from_tautomer_key;
use oxidane::prelude::*;
use std::io::{self, BufRead, Write};

fn main() {
    let rules = TautomerRules::new();
    let mut out = io::stdout().lock();
    for line in io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let smiles = line.split_whitespace().next().unwrap_or("").to_string();
        if smiles.is_empty() {
            continue;
        }
        let rules = rules.clone();
        let row = std::panic::catch_unwind(move || {
            let Ok(key) = tautomer_key_from_smiles(&smiles, &rules) else {
                return format!("{smiles}\terror");
            };
            match structure_from_tautomer_key(&key) {
                Ok(read) => {
                    let again = tautomer_key(&read, &rules);
                    let status = if again == key { "ok" } else { "mismatch" };
                    format!("{smiles}\t{status}\t{key}\t{}", read.to_smiles())
                }
                Err(_) => format!("{smiles}\tno_structure\t{key}"),
            }
        })
        .unwrap_or_else(|_| format!("{}\tpanic", line.split_whitespace().next().unwrap_or("")));
        let _ = writeln!(out, "{row}");
    }
}
