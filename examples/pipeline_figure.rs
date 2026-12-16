//! Data and drawings for the canonicalization-pipeline figure of the thesis.
//!
//! `pipeline_figure SMILES OUT_DIR` reads a Kekulé SMILES without perception and
//! writes, all in the input atom order and with one layout:
//! * `written.svg` -- the structure as written;
//! * `other.svg` -- the Kekulé structure that differs most from it on the
//!   alternating bonds (the first of all structures with the largest difference);
//! * `alternating.txt` -- the alternating bonds, one `i-j` per line;
//! * `canonical.svg` -- the canonical structure mapped back onto the input atoms;
//! * `aromatic.txt` -- the bonds it writes aromatic;
//! * `canonical.smi` -- the canonical SMILES of both writings, one per line.
use oxidane::graph_algorithms::mol_canonization::Canonizer;
use oxidane::io::SmilesParseOptions;
use oxidane::molecule::bond::BondOrder;
use oxidane::molecule::draw::DrawOptions;
use oxidane::molecule::experimental::MoleculeExperimental;
use oxidane::molecule::pi_system::kekule_classes;
use oxidane::prelude::*;
use std::path::Path;

fn set_order(molecule: &mut MolecularGraph, a: usize, b: usize, order: BondOrder) {
    for (from, to) in [(a, b), (b, a)] {
        for bond in molecule.atom_bonds_mut()[from].iter_mut() {
            if bond.target() == to {
                bond.bond_order = order;
            }
        }
    }
}

fn order_of(molecule: &MolecularGraph, a: usize, b: usize) -> Option<BondOrder> {
    molecule.atom_bonds()[a]
        .iter()
        .find(|bond| bond.target() == b)
        .map(|bond| bond.bond_order())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let smiles = &args[1];
    let out = Path::new(&args[2]);
    std::fs::create_dir_all(out)?;
    let options = SmilesParseOptions {
        aromaticity: None,
        ..SmilesParseOptions::default()
    };
    let mut written =
        MolecularGraph::from_smiles_single_with(smiles, options).map_err(|e| format!("{e:?}"))?;
    written.kekulize()?;
    let classes = kekule_classes(&written);
    let atoms: Vec<usize> = (0..written.len()).filter(|&a| classes.matched[a]).collect();
    let edges: Vec<(usize, usize)> = classes.alternating.clone();

    // Every Kekulé structure over the alternating bonds; keep the one that
    // differs most from the written structure.
    let mut best: Option<(usize, Vec<Option<usize>>)> = None;
    fn walk(
        atoms: &[usize],
        edges: &[(usize, usize)],
        partner: &mut Vec<Option<usize>>,
        visit: &mut dyn FnMut(&[Option<usize>]),
    ) {
        let Some(&first) = atoms.iter().find(|&&a| partner[a].is_none()) else {
            visit(partner);
            return;
        };
        for &(a, b) in edges {
            let other = if a == first {
                b
            } else if b == first {
                a
            } else {
                continue;
            };
            if partner[other].is_none() {
                partner[first] = Some(other);
                partner[other] = Some(first);
                walk(atoms, edges, partner, visit);
                partner[first] = None;
                partner[other] = None;
            }
        }
    }
    // Atoms whose double bond lies outside the alternating bonds are paired already.
    let mut start = vec![None; written.len()];
    for &a in &atoms {
        if !edges.iter().any(|&(x, y)| x == a || y == a) {
            start[a] = Some(usize::MAX);
        }
    }
    walk(&atoms, &edges, &mut start, &mut |partner| {
        let difference = edges
            .iter()
            .filter(|&&(a, b)| {
                (partner[a] == Some(b)) != (order_of(&written, a, b) == Some(BondOrder::Double))
            })
            .count();
        if best.as_ref().is_none_or(|(d, _)| difference > *d) {
            best = Some((difference, partner.to_vec()));
        }
    });
    let mut other = written.clone();
    if let Some((_, partner)) = &best {
        for &(a, b) in &edges {
            let order = if partner[a] == Some(b) {
                BondOrder::Double
            } else {
                BondOrder::Single
            };
            set_order(&mut other, a, b, order);
        }
    }

    // The canonical structure, mapped back onto the input atoms.
    let mut tagged = written.clone();
    *tagged.atom_classes_mut() = Some((0..written.len()).collect());
    let mut perceived = tagged.clone();
    perceived.aromatize(
        oxidane::molecule::aromaticity::default_aromaticity_model(),
        None,
        false,
    )?;
    let canonical = Canonizer::new().canonize(&perceived);
    let origins = canonical.atom_classes().clone().unwrap_or_default();
    let mut drawn = written.clone();
    let mut aromatic = Vec::new();
    for (position, bonds) in canonical.atom_bonds().iter().enumerate() {
        for bond in bonds {
            let (a, b) = (origins[position], origins[bond.target()]);
            if a < b && a < drawn.len() && b < drawn.len() {
                set_order(&mut drawn, a, b, bond.bond_order());
                if bond.bond_order() == BondOrder::Aromatic {
                    aromatic.push(format!("{a}-{b}"));
                }
            }
        }
    }

    let layout = DrawOptions {
        cleanup: true,
        ..Default::default()
    };
    let coordinates = written.get_2d_coordinates_with_options(&layout);
    let draw = DrawOptions {
        coordinates: Some(coordinates),
        ..Default::default()
    };
    std::fs::write(out.join("written.svg"), written.to_svg_with_options(&draw))?;
    std::fs::write(out.join("other.svg"), other.to_svg_with_options(&draw))?;
    std::fs::write(out.join("canonical.svg"), drawn.to_svg_with_options(&draw))?;
    std::fs::write(
        out.join("alternating.txt"),
        edges
            .iter()
            .map(|(a, b)| format!("{a}-{b}\n"))
            .collect::<String>(),
    )?;
    std::fs::write(out.join("aromatic.txt"), aromatic.join("\n") + "\n")?;
    let canonical_of = |molecule: &MolecularGraph| -> Result<String, Box<dyn std::error::Error>> {
        let text = molecule.write_smiles_as_stored();
        Ok(
            oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles(&text, false)
                .map_err(|e| format!("{e:?}"))?,
        )
    };
    std::fs::write(
        out.join("canonical.smi"),
        format!("{}\n{}\n", canonical_of(&written)?, canonical_of(&other)?),
    )?;
    Ok(())
}
