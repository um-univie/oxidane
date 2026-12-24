//! An atom holds at most `BOND_CAPACITY` bonds, in place. Everything that
//! adds bonds from an input has to refuse, or stop at, one that would go past
//! that rather than panic.

use crate::atom::{Atom, BOND_CAPACITY};
use crate::consts::BOND_TOLERANCE;
use crate::io::{InChIError, MOLParseError, SDFParseError, parse_sdf_file};
use crate::molecule::base::MoleculeCore;
use crate::prelude::*;
use chemistry_consts::ElementProperties;
use std::io::Cursor;

#[test]
fn an_inchi_asking_for_too_many_bonds_is_an_error() {
    for inchi in [
        "InChI=1S/CH12/h1H12",
        "InChI=1S/CF11/c2-1(3,4,5,6,7,8,9,10,11)12",
        "InChI=1S/F11U/c1-12(2,3,4,5,6,7,8,9,10)11",
    ] {
        assert!(
            matches!(
                MolecularGraph::from_inchi(inchi),
                Err(InChIError::Unsupported(_))
            ),
            "{inchi}"
        );
    }
}

/// A V2000 record of `atoms` (symbol and valence column, `0` for none) and
/// single bonds between the 1-based atom numbers given.
fn molfile(atoms: &[(&str, u8)], bonds: &[(usize, usize)]) -> String {
    let mut out = format!(
        "\n  test\n\n{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000\n",
        atoms.len(),
        bonds.len()
    );
    for (index, &(symbol, valence)) in atoms.iter().enumerate() {
        let mut line = format!(
            "{:>10.4}{:>10.4}{:>10.4} {symbol:<3}{:>2}{}",
            index as f64,
            0.0,
            0.0,
            0,
            "  0".repeat(11)
        );
        line.replace_range(48..51, &format!("{valence:>3}"));
        out.push_str(&line);
        out.push('\n');
    }
    for &(a, b) in bonds {
        out.push_str(&format!("{a:>3}{b:>3}  1  0\n"));
    }
    out.push_str("M  END\n$$$$\n");
    out
}

#[test]
fn an_sdf_atom_with_more_bonds_than_it_holds_is_an_error() {
    let mut atoms = vec![("C", 0)];
    atoms.extend(std::iter::repeat_n(("F", 0), BOND_CAPACITY + 1));
    let bonds: Vec<(usize, usize)> = (2..=BOND_CAPACITY + 2).map(|f| (1, f)).collect();
    let entries = parse_sdf_file(Cursor::new(molfile(&atoms, &bonds))).unwrap();
    assert!(matches!(
        MolecularGeometry::from_sdf_entries(entries),
        Err(SDFParseError::MOLParseError(MOLParseError::TooManyBonds(0)))
    ));
}

/// A molfile valence goes up to fourteen; the hydrogens it asks for stop
/// where the atom is full.
#[test]
fn a_stated_valence_past_what_an_atom_holds_fills_it_and_no_further() {
    let entries = parse_sdf_file(Cursor::new(molfile(&[("C", 14)], &[]))).unwrap();
    let molecule = MolecularGeometry::from_sdf_entries(entries)
        .unwrap()
        .remove(0);
    assert_eq!(molecule.atom_bonds()[0].len(), BOND_CAPACITY);
    assert_eq!(molecule.len(), 1 + BOND_CAPACITY);
}

/// Points from a fixed xorshift stream, uniform in a cube of side `side`.
fn scatter(count: usize, side: f64, seed: u64) -> Vec<(f64, f64, f64)> {
    let mut state = seed;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * side
    };
    (0..count).map(|_| (next(), next(), next())).collect()
}

fn molecule_at(elements: &[u8], points: &[(f64, f64, f64)]) -> MolecularGeometry {
    let atoms: Vec<Atom> = elements
        .iter()
        .cycle()
        .zip(points)
        .map(|(&element, &point)| Atom::new(element).with_position(point))
        .collect();
    MolecularGeometry::from_atoms(&atoms)
}

fn bonded(molecule: &MolecularGeometry, a: usize, b: usize) -> bool {
    molecule.atom_bonds()[a]
        .iter()
        .any(|bond| bond.target() == b)
}

/// Far denser than any molecule: the cloud used to overflow an atom's bonds.
/// Each atom keeps those nearest relative to their cutoff, and both ends of
/// every bond agree.
#[test]
fn a_crowded_cloud_keeps_its_nearest_bonds_on_both_ends() {
    for (count, side) in [(40, 1.0), (300, 4.0), (1000, 5.0)] {
        let molecule = molecule_at(&[6, 1, 8, 26], &scatter(count, side, 0x5EED + count as u64));
        for (atom, bonds) in molecule.atom_bonds().iter().enumerate() {
            assert!(bonds.len() <= BOND_CAPACITY);
            for bond in bonds {
                assert!(
                    bonded(&molecule, bond.target(), atom),
                    "{atom}-{}",
                    bond.target()
                );
            }
        }
        assert!(molecule.atom_bonds().iter().any(|bonds| !bonds.is_empty()));
    }
}

/// Where no atom is crowded, the bonds are exactly the pairs within cutoff.
#[test]
fn an_uncrowded_structure_bonds_every_pair_within_cutoff() {
    let elements = [6, 1, 8, 7, 16];
    let points = scatter(400, 18.0, 0xB0D5);
    let molecule = molecule_at(&elements, &points);
    let element = |index: usize| elements[index % elements.len()];
    assert!(
        molecule
            .atom_bonds()
            .iter()
            .all(|bonds| bonds.len() < BOND_CAPACITY)
    );
    let mut pairs = 0;
    for a in 0..points.len() {
        for b in 0..points.len() {
            if a == b {
                continue;
            }
            let (p, q) = (points[a], points[b]);
            let distance_squared = (p.0 - q.0).powi(2) + (p.1 - q.1).powi(2) + (p.2 - q.2).powi(2);
            let cutoff = (element(a).covalent_radius().unwrap()
                + element(b).covalent_radius().unwrap())
                * BOND_TOLERANCE;
            let within = distance_squared < cutoff * cutoff;
            pairs += within as usize;
            assert_eq!(bonded(&molecule, a, b), within, "{a}-{b}");
        }
    }
    assert!(pairs > 0, "the scatter has to bond something to test it");
}
