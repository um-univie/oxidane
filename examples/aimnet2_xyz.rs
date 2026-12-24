//! Energy, forces and charges of an XYZ file with AIMNet2.
//!
//! ```text
//! cargo run --release --example aimnet2_xyz -- molecule.xyz [charge] [multiplicity] [model]
//! ```
//!
//! `model` is `aimnet2-nse` (the default, which takes a multiplicity),
//! `aimnet2` or `aimnet2-rxn` (neutral H, C, N, O only). The weights come from `OXIDANE_AIMNET2_DIR` or
//! `~/.cache/oxidane/aimnet2`, and are downloaded there if missing.
use chemistry_consts::ElementProperties;
use oxidane::ml::aimnet2::Aimnet2;
use oxidane::prelude::*;

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        eprintln!("usage: aimnet2_xyz <file.xyz> [charge] [multiplicity] [model]");
        std::process::exit(2);
    };
    let charge: f64 = args
        .next()
        .map(|s| s.parse().expect("charge"))
        .unwrap_or(0.0);
    let multiplicity: f64 = args
        .next()
        .map(|s| s.parse().expect("multiplicity"))
        .unwrap_or(1.0);
    let name = args.next().unwrap_or_else(|| "aimnet2-nse".to_string());

    let molecules = MolecularGeometry::from_xyz(&path).unwrap_or_else(|e| {
        eprintln!("{path}: {e:?}");
        std::process::exit(1);
    });
    let model = Aimnet2::load_or_fetch(&name).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });

    for molecule in &molecules {
        let numbers = molecule.atomic_numbers().to_vec();
        let positions: Vec<[f64; 3]> = (0..numbers.len())
            .map(|i| {
                let p = molecule.get_atom_position(i).expect("position");
                [p.x, p.y, p.z]
            })
            .collect();
        let started = std::time::Instant::now();
        let out = model
            .evaluate(&numbers, &positions, charge, multiplicity)
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
        let elapsed = started.elapsed();

        println!(
            "energy {:.6} eV = {:.8} Ha  (network {:.6}, coulomb {:.6}, dispersion {:.6} eV) in {:.1} ms",
            out.energy,
            out.energy / chemistry_consts::HARTREE_EV,
            out.network_energy,
            out.coulomb_energy,
            out.dispersion_energy,
            elapsed.as_secs_f64() * 1e3
        );
        println!(
            "{:>4} {:>8} {:>8} {:>12} {:>12} {:>12}",
            "atom", "charge", "spin", "fx", "fy", "fz"
        );
        for (i, (&z, force)) in numbers.iter().zip(&out.forces).enumerate() {
            let spin = out
                .spin_charges
                .as_ref()
                .map_or(String::new(), |s| format!("{:8.4}", s[i]));
            println!(
                "{:>4} {:>8.4} {:>8} {:>12.6} {:>12.6} {:>12.6}",
                z.atomic_symbol().unwrap_or("X"),
                out.charges[i],
                spin,
                force[0],
                force[1],
                force[2]
            );
        }
    }
}
