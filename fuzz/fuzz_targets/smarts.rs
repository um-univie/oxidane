//! The (CX)SMARTS reader refuses malformed input with an error and never
//! panics, and a pattern that reads can be matched against a molecule.
//! (`matches`, not `find_matches`: a pattern of k unconnected atoms has
//! n^k embeddings, and listing them all is slow by design.)
#![no_main]
use libfuzzer_sys::fuzz_target;
use oxidane::io::parse_cxsmarts;
use oxidane::prelude::*;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    if text.len() > 300 {
        return;
    }
    let Ok(pattern) = parse_cxsmarts(text) else { return };
    let molecule = MolecularGraph::from_smiles_single("CC(=O)Oc1ccccc1C(=O)O").expect("aspirin");
    let _ = pattern.matches(&molecule);
});
