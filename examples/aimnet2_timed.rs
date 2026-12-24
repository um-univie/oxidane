//! Times one AIMNet2 evaluation of an XYZ file, best of several runs.
//!
//! ```text
//! RAYON_NUM_THREADS=1 cargo run --release --example aimnet2_timed -- molecule.xyz [repeats]
//! ```
//!
//! One thread is the honest setting: the matrices are small, so more threads
//! cost more in hand-offs than they save, and a path method runs its images
//! in parallel on top.
use chemistry_consts::ElementProperties;
use oxidane::ml::aimnet2::Aimnet2;
use oxidane::prelude::*;
fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap();
    let reps: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(20);
    let m = &MolecularGeometry::from_xyz(&path).unwrap()[0];
    let numbers = m.atomic_numbers().to_vec();
    let pos: Vec<[f64; 3]> = (0..numbers.len())
        .map(|i| {
            let p = m.get_atom_position(i).unwrap();
            [p.x, p.y, p.z]
        })
        .collect();
    let model = Aimnet2::load_named("aimnet2-nse").unwrap();
    model.evaluate(&numbers, &pos, 0.0, 1.0).unwrap();
    let mut best = f64::INFINITY;
    for _ in 0..reps {
        let t = std::time::Instant::now();
        std::hint::black_box(model.evaluate(&numbers, &pos, 0.0, 1.0).unwrap());
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    eprintln!(
        "{} atoms ({}): best of {reps}: {:.2} ms/eval",
        numbers.len(),
        numbers[0].atomic_symbol().unwrap_or("?"),
        best
    );
}
