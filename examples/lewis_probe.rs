//! stdin: SMILES per line. For each: strip bond orders, charges and radicals,
//! reassign with the total charge, compare canonical SMILES; also on a shuffled
//! atom order. stdout: status<TAB>input<TAB>original<TAB>reassigned
use oxidane::graph_algorithms::mol_canonization::{canonize_mol, reorder_molecule};
use oxidane::molecule::lewis::{ChargeSpec, LewisOptions, assign_lewis_structure};
use oxidane::prelude::*;
use std::io::BufRead;

fn skeleton(m: &MolecularGraph) -> MolecularGraph {
    let mut s = MolecularGraph::from_atoms(
        &m.atomic_numbers()
            .iter()
            .map(|&z| Atom::new(z))
            .collect::<Vec<_>>(),
    );
    for (a, bonds) in m.atom_bonds().iter().enumerate() {
        for b in bonds {
            if a < b.target() {
                s.add_bond(a, b.target(), BondOrder::Single);
            }
        }
    }
    s
}

fn main() {
    let opts = LewisOptions::default();
    for line in std::io::stdin().lock().lines() {
        let s = line.unwrap();
        let s = s.trim();
        if s.is_empty() {
            continue;
        }
        let Ok(m) = MolecularGraph::from_smiles_single(s) else {
            println!("unparsed\t{s}");
            continue;
        };
        let mut m = m.clone();
        m.add_hydrogens();
        m.chiral_classes = None;
        let total: i32 = m.charges().iter().map(|&c| c as i32).sum();
        let want = canonize_mol(&m).to_smiles();
        let sk = skeleton(&m);
        let got = match assign_lewis_structure(&sk, &ChargeSpec::Total(total), None, &opts) {
            Ok(g) => canonize_mol(&g).to_smiles(),
            Err(e) => {
                println!("error\t{s}\t{want}\t{e:?}");
                continue;
            }
        };
        // shuffled
        let n = sk.len();
        let mut order: Vec<usize> = (0..n).rev().collect();
        order.rotate_left(n / 3);
        let mut sh = m.clone();
        reorder_molecule(&mut sh, &order);
        let got2 = assign_lewis_structure(&skeleton(&sh), &ChargeSpec::Total(total), None, &opts)
            .map(|g| canonize_mol(&g).to_smiles())
            .unwrap_or_else(|e| format!("{e:?}"));
        let status = if got != got2 {
            "ORDER"
        } else if got == want {
            "same"
        } else {
            "differ"
        };
        println!("{status}\t{s}\t{want}\t{got}");
    }
}
