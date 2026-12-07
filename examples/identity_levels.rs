//! stdin: SMILES per line. stdout: input, canonical, tautomer key, normalized, parent.
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use oxidane::molecule::mass_spec::{ParentOptions, parent_smiles};
use oxidane::molecule::tautomer::{TautomerRules, normalized_smiles, tautomer_key_from_smiles};
use std::io::BufRead;
fn main() {
    let rules = TautomerRules::new();
    let opts = ParentOptions::default();
    for line in std::io::stdin().lock().lines() {
        let s = line.unwrap();
        let s = s.trim();
        if s.is_empty() || s.starts_with('#') {
            println!("{s}");
            continue;
        }
        let c = canonicalize_and_sort_smiles(s, true).map_err(|e| format!("ERR {e:?}"));
        let k = tautomer_key_from_smiles(s, &rules).map_err(|e| format!("ERR {e:?}"));
        let n = normalized_smiles(s, &rules).map_err(|e| format!("ERR {e:?}"));
        let p = parent_smiles(s, &opts).map_err(|e| format!("ERR {e:?}"));
        let f = |r: Result<String, String>| r.unwrap_or_else(|e| e);
        println!(
            "{s}\n   canon  {}\n   key    {}\n   norm   {}\n   parent {}",
            f(c),
            f(k),
            f(n.map(|x| x.to_string())),
            f(p)
        );
    }
}
