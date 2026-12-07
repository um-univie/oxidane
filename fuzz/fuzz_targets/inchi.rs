//! The InChI reader refuses malformed input with an error and never panics.
#![no_main]
use libfuzzer_sys::fuzz_target;
use oxidane::prelude::*;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    if text.len() > 600 {
        return;
    }
    if let Ok(molecules) = MolecularGraph::from_inchi(text) {
        for molecule in molecules {
            let _ = molecule.to_smiles();
        }
    }
});
