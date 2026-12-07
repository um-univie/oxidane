//! Any byte string given to the SMILES reader either is refused with an error
//! or reads to a molecule whose canonical SMILES reads back to itself.
#![no_main]
use libfuzzer_sys::fuzz_target;
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    if text.len() > 400 {
        return;
    }
    let Ok(once) = canonicalize_and_sort_smiles(text, true) else { return };
    let twice = canonicalize_and_sort_smiles(&once, true)
        .unwrap_or_else(|e| panic!("canonical SMILES {once:?} of {text:?} does not read back: {e:?}"));
    assert_eq!(once, twice, "canonical form of {text:?} is not stable");
});
