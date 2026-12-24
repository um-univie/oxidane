//! The MOL/SDF reader refuses malformed input with an error and never panics.
#![no_main]
use libfuzzer_sys::fuzz_target;
use oxidane::io::parse_sdf_file;
use oxidane::prelude::*;

fuzz_target!(|data: &[u8]| {
    if data.len() > 20_000 {
        return;
    }
    let Ok(entries) = parse_sdf_file(std::io::Cursor::new(data)) else { return };
    if let Ok(molecules) = MolecularGeometry::from_sdf_entries(entries) {
        for molecule in molecules {
            let _ = molecule.to_smiles();
        }
    }
});
