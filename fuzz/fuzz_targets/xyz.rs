//! XYZ atom lines read to atoms or an error, and any set of atoms perceives
//! to a graph without panicking.
#![no_main]
use libfuzzer_sys::fuzz_target;
use oxidane::atom::Atom;
use oxidane::prelude::*;

fuzz_target!(|data: &[u8]| {
    let Ok(text) = std::str::from_utf8(data) else { return };
    let atoms: Vec<Atom> = text
        .lines()
        .take(64)
        .filter_map(|line| Atom::from_xyz_line(line).ok())
        .collect();
    let bad = |a: &Atom| a.position_vector.is_none_or(|p| [p.x, p.y, p.z].iter().any(|c| !c.is_finite() || c.abs() > 1e4));
    if atoms.is_empty() || atoms.iter().any(bad) {
        return;
    }
    let molecule = MolecularGeometry::from_atoms(&atoms);
    let _ = molecule.to_graph().to_smiles();
});
