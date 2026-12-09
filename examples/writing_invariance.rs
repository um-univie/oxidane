//! Writing invariance: every writing of one record must give one canonical SMILES.
//!
//! stdin: ID<TAB>KIND<TAB>SMILES, the writings of a record on consecutive lines,
//! the first being the original. For each record prints one line:
//! ID<TAB>STATUS<TAB>detail, STATUS one of
//!   ok            all writings parse, keep the formula, agree and are idempotent
//!   unparsed      the original does not parse (nothing else checked)
//!   writing_unparsed  a writing does not parse
//!   formula       a writing parses to a different molecular formula (the writer changed the molecule)
//!   idempotence   canonical(canonical(x)) != canonical(x) for some writing
//!   disagree      two writings of the same formula give different canonical SMILES
use oxidane::graph_algorithms::mol_canonization::{canonicalize_and_sort_smiles, reorder_molecule};
use oxidane::molecular_formula::MolecularFormula;
use oxidane::molecule::tautomer::{TautomerRules, normalized_smiles, tautomer_key_from_smiles};
use oxidane::prelude::*;
use rayon::prelude::*;
use std::io::{BufRead, Write};

fn formula(smiles: &str) -> Option<Vec<String>> {
    let mols = MolecularGraph::from_smiles(smiles).ok()?;
    let mut f: Vec<String> = mols
        .iter()
        .map(|m| format!("{:?}", MolecularFormula::from_molecule(m)))
        .collect();
    f.sort();
    Some(f)
}

/// `count` writings of `smiles` made by oxidane itself: every component's atoms
/// shuffled with a seeded generator, written in that order, components in a
/// shuffled order. Tests notational freedom without another toolkit's writer.
fn own_writings(smiles: &str, count: usize, seed: u64) -> Vec<(String, String)> {
    let Ok(mols) = MolecularGraph::from_smiles(smiles) else {
        return Vec::new();
    };
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..count)
        .map(|k| {
            let mut parts: Vec<String> = mols
                .iter()
                .map(|m| {
                    let mut order: Vec<usize> = (0..m.len()).collect();
                    for i in (1..order.len()).rev() {
                        order.swap(i, (next() % (i as u64 + 1)) as usize);
                    }
                    let mut m = m.clone();
                    reorder_molecule(&mut m, &order);
                    m.to_smiles()
                })
                .collect();
            for i in (1..parts.len()).rev() {
                parts.swap(i, (next() % (i as u64 + 1)) as usize);
            }
            (format!("ox{k}"), parts.join("."))
        })
        .collect()
}

fn check(id: &str, given: &[(String, String)]) -> String {
    let (_, orig) = &given[0];
    let seed = id
        .bytes()
        .fold(0u64, |h, b| h.wrapping_mul(31).wrapping_add(b as u64));
    // oxidane's own writings right after the original, so that a failure in
    // them is reported before any in another toolkit's writings.
    let mut writings = vec![given[0].clone()];
    if std::env::var("OWN_WRITINGS").is_ok_and(|v| v != "0") {
        writings.extend(own_writings(orig, 8, seed));
    }
    writings.extend(given[1..].iter().cloned());
    let writings = &writings[..];
    let Some(f0) = formula(orig) else {
        return format!("{id}\tunparsed\t{orig}");
    };
    let Ok(c0) = canonicalize_and_sort_smiles(orig, true) else {
        return format!("{id}\tunparsed\t{orig}");
    };
    for (kind, w) in writings {
        let Some(f) = formula(w) else {
            return format!("{id}\twriting_unparsed\t{kind}\t{w}");
        };
        if f != f0 {
            return format!("{id}\tformula\t{kind}\t{w}\t{f0:?}\t{f:?}");
        }
        let Ok(c) = canonicalize_and_sort_smiles(w, true) else {
            return format!("{id}\twriting_unparsed\t{kind}\t{w}");
        };
        match canonicalize_and_sort_smiles(&c, true) {
            Ok(again) if again == c => {}
            again => return format!("{id}\tidempotence\t{kind}\t{w}\t{c}\t{again:?}"),
        }
        if c != c0 {
            return format!("{id}\tdisagree\t{kind}\t{w}\t{c0}\t{c}");
        }
    }
    // With NORMALIZED=1, the normalized tautomer must not depend on the
    // writing either, must be idempotent, and must share the input's key.
    if std::env::var("NORMALIZED").is_ok_and(|v| v != "0") {
        let rules = TautomerRules::new();
        let Ok(n0) = normalized_smiles(orig, &rules) else {
            return format!("{id}\tnorm_error\t{orig}");
        };
        let k0 = tautomer_key_from_smiles(orig, &rules).unwrap_or_default();
        for (kind, w) in writings {
            match normalized_smiles(w, &rules) {
                Ok(n) if n == n0 => {}
                n => return format!("{id}\tnorm_disagree\t{kind}\t{w}\t{n0}\t{n:?}"),
            }
        }
        match normalized_smiles(&n0, &rules) {
            Ok(again) if again == n0 => {}
            again => return format!("{id}\tnorm_idempotence\t{n0}\t{again:?}"),
        }
        if tautomer_key_from_smiles(&n0, &rules).unwrap_or_default() != k0 {
            return format!("{id}\tnorm_key\t{n0}");
        }
    }
    format!("{id}\tok\t{c0}")
}

fn main() {
    let mut groups: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut parts = line.splitn(3, '\t');
        let (Some(id), Some(kind), Some(smiles)) = (parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        match groups.last_mut() {
            Some((last, ws)) if last == id => ws.push((kind.to_string(), smiles.to_string())),
            _ => groups.push((id.to_string(), vec![(kind.to_string(), smiles.to_string())])),
        }
    }
    let lines: Vec<String> = groups
        .par_iter()
        .map(|(id, ws)| {
            std::panic::catch_unwind(|| check(id, ws)).unwrap_or_else(|_| format!("{id}\tpanic"))
        })
        .collect();
    let mut out = std::io::stdout().lock();
    for l in lines {
        writeln!(out, "{l}").unwrap();
    }
}
