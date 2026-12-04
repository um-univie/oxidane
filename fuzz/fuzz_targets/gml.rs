//! The GML rule reader refuses malformed input with an error and never panics.
#![no_main]
use libfuzzer_sys::fuzz_target;
use oxidane::molecule::reaction::ReactionSmarts;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    if text.len() > 4_000 {
        return;
    }
    let _ = ReactionSmarts::from_gml(text);
});
