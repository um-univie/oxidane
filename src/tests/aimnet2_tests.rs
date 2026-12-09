//! The AIMNet2 port against the Python package it was ported from.
//!
//! `tests/aimnet2_reference.json` holds energies, forces and charges from
//! `aimnet` 0.2.0 for 35 molecules, embedded by this crate: neutral closed
//! shells across all fourteen elements, ions, radicals and radical cations,
//! each at one geometry. `scripts/export_aimnet2.py` documents how the
//! reference file and the weights were made, and
//! `scripts/aimnet2_rxn_reference.py` how the rxn results were added to it.
//!
//! The weights are not in the repository. Without them the tests pass
//! trivially and say so on stderr, so a checkout without the 18 MB of
//! weights still runs the suite.

use crate::ml::aimnet2::{Aimnet2, Evaluation, Precision};
use crate::molecule::minimize::Energy;
use crate::vector::Vector3D;
use chemistry_consts::ELECTRON_VOLT_KCAL_PER_MOL as EV_KCAL_MOL;
use serde_json::Value;

const REFERENCE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/aimnet2_reference.json");

/// The reference runs the network in single precision and sums the atomic
/// energies in it too, so a total near -5000 eV carries about 1e-3 eV of
/// rounding: the energy tolerance is relative. Forces and charges are
/// per-atom quantities and agree far better.
const ENERGY_RELATIVE_TOLERANCE: f64 = 5e-7;
const FORCE_TOLERANCE: f64 = 2e-3;
const CHARGE_TOLERANCE: f64 = 2e-4;

fn energy_tolerance(energy: f64) -> f64 {
    (ENERGY_RELATIVE_TOLERANCE * energy.abs()).max(2e-4)
}

struct Case {
    name: String,
    numbers: Vec<u8>,
    coord: Vec<[f64; 3]>,
    charge: f64,
    mult: f64,
    nse: Reference,
    closed: Option<Reference>,
    /// Neutral closed shells of H, C, N and O only.
    rxn: Option<Reference>,
}

struct Reference {
    energy: f64,
    forces: Vec<f64>,
    charges: Vec<f64>,
    spin_charges: Option<Vec<f64>>,
}

fn floats(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("an array")
        .iter()
        .map(|v| v.as_f64().expect("a number"))
        .collect()
}

fn reference(value: &Value) -> Reference {
    Reference {
        energy: value["energy"].as_f64().expect("energy"),
        forces: floats(&value["forces"]),
        charges: floats(&value["charges"]),
        spin_charges: value["spin_charges"]
            .as_array()
            .map(|_| floats(&value["spin_charges"])),
    }
}

fn cases() -> Vec<Case> {
    let text = std::fs::read_to_string(REFERENCE).expect("the reference file");
    let json: Value = serde_json::from_str(&text).expect("valid JSON");
    json.as_array()
        .expect("a list of cases")
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().expect("name").to_string(),
            numbers: floats(&c["numbers"]).into_iter().map(|z| z as u8).collect(),
            coord: c["coord"]
                .as_array()
                .expect("coordinates")
                .iter()
                .map(|p| {
                    let p = floats(p);
                    [p[0], p[1], p[2]]
                })
                .collect(),
            charge: c["charge"].as_f64().expect("charge"),
            mult: c["mult"].as_f64().expect("mult"),
            nse: reference(&c["nse"]),
            closed: c["closed"].as_object().map(|_| reference(&c["closed"])),
            rxn: c["rxn"].as_object().map(|_| reference(&c["rxn"])),
        })
        .collect()
}

fn load(name: &str) -> Option<Aimnet2> {
    match Aimnet2::load_named(name) {
        Ok(model) => Some(model),
        Err(e) => {
            eprintln!("skipping: the {name} weights could not be loaded ({e})");
            None
        }
    }
}

fn largest_difference(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len(), "lengths differ");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

fn check(name: &str, model: &str, got: &Evaluation, want: &Reference) {
    let forces: Vec<f64> = got.forces.iter().flatten().copied().collect();
    let de = (got.energy - want.energy).abs();
    let df = largest_difference(&forces, &want.forces);
    let dq = largest_difference(&got.charges, &want.charges);
    eprintln!("{name:>20} {model:>6}: ΔE {de:.2e} eV, max ΔF {df:.2e} eV/Å, max Δq {dq:.2e}");
    assert!(
        de < energy_tolerance(want.energy),
        "{name} ({model}): energy {} vs {}",
        got.energy,
        want.energy
    );
    assert!(
        df < FORCE_TOLERANCE,
        "{name} ({model}): forces differ by {df}"
    );
    assert!(
        dq < CHARGE_TOLERANCE,
        "{name} ({model}): charges differ by {dq}"
    );
    if let (Some(got), Some(want)) = (&got.spin_charges, &want.spin_charges) {
        let ds = largest_difference(got, want);
        assert!(
            ds < CHARGE_TOLERANCE,
            "{name} ({model}): spin charges differ by {ds}"
        );
    }
}

#[test]
fn nse_matches_the_python_reference() {
    let Some(model) = load("aimnet2-nse") else {
        return;
    };
    assert!(model.has_spin());
    for case in cases() {
        let got = model
            .evaluate(&case.numbers, &case.coord, case.charge, case.mult)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        check(&case.name, "nse", &got, &case.nse);
        // The equilibration spreads the charge deficit in proportion to
        // predicted weights and divides by their sum plus 1e-6, so a small
        // sum leaves a residual of that order; the reference has it too.
        let total: f64 = got.charges.iter().sum();
        assert!(
            (total - case.charge).abs() < 1e-3,
            "{}: charges sum to {total}",
            case.name
        );
        let spin: f64 = got.spin_charges.as_ref().expect("spin").iter().sum();
        assert!(
            (spin - (case.mult - 1.0)).abs() < 1e-3,
            "{}: spins sum to {spin}",
            case.name
        );
    }
}

#[test]
fn closed_shell_matches_the_python_reference() {
    let Some(model) = load("aimnet2") else { return };
    assert!(!model.has_spin());
    for case in cases() {
        let Some(want) = &case.closed else { continue };
        let got = model
            .evaluate(&case.numbers, &case.coord, case.charge, 1.0)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        assert!(got.spin_charges.is_none());
        check(&case.name, "closed", &got, want);
    }
}

#[test]
fn rxn_matches_the_python_reference() {
    let Some(model) = load("aimnet2-rxn") else {
        return;
    };
    assert!(!model.has_spin());
    assert!(!model.supports_charged_systems());
    assert_eq!(model.species(), &[1, 6, 7, 8]);
    let mut checked = 0;
    for case in cases() {
        let Some(want) = &case.rxn else { continue };
        let got = model
            .evaluate(&case.numbers, &case.coord, 0.0, 1.0)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        check(&case.name, "rxn", &got, want);
        checked += 1;
    }
    assert!(checked >= 10, "only {checked} rxn cases in the reference");
}

#[test]
fn rxn_refuses_charged_systems_and_foreign_elements() {
    let Some(model) = load("aimnet2-rxn") else {
        return;
    };
    let case = cases()
        .into_iter()
        .find(|c| c.name == "ammonium")
        .expect("case");
    assert!(
        model
            .evaluate(&case.numbers, &case.coord, case.charge, 1.0)
            .is_err()
    );
    let case = cases()
        .into_iter()
        .find(|c| c.name == "chloromethane")
        .expect("case");
    assert!(
        model
            .evaluate(&case.numbers, &case.coord, 0.0, 1.0)
            .is_err()
    );
}

#[test]
fn older_models_accept_charged_systems() {
    for name in ["aimnet2", "aimnet2-nse"] {
        let Some(model) = load(name) else { continue };
        assert!(model.supports_charged_systems(), "{name}");
    }
}

#[test]
fn double_precision_agrees_with_the_reference() {
    let Some(model) = load("aimnet2-nse") else {
        return;
    };
    let model = model.precision(Precision::Double);
    for case in cases() {
        let got = model
            .evaluate(&case.numbers, &case.coord, case.charge, case.mult)
            .unwrap_or_else(|e| panic!("{}: {e}", case.name));
        check(&case.name, "nse-f64", &got, &case.nse);
    }
    let back = model.precision(Precision::Single);
    let case = cases()
        .into_iter()
        .find(|c| c.name == "water")
        .expect("case");
    let got = back.evaluate(&case.numbers, &case.coord, 0.0, 1.0).unwrap();
    check(&case.name, "nse", &got, &case.nse);
}

#[test]
fn refuses_unphysical_input() {
    let Some(model) = load("aimnet2-nse") else {
        return;
    };
    let water = [
        [0.0, 0.0, 0.1173],
        [0.0, 0.7572, -0.4692],
        [0.0, -0.7572, f64::NAN],
    ];
    assert!(model.evaluate(&[8, 1, 1], &water, 0.0, 1.0).is_err());
    let water = [
        [0.0, 0.0, 0.1173],
        [0.0, 0.7572, -0.4692],
        [0.0, -0.7572, -0.4692],
    ];
    assert!(
        model
            .evaluate(&[8, 1, 1], &water, f64::INFINITY, 1.0)
            .is_err()
    );
    assert!(model.evaluate(&[8, 1, 1], &water, 0.0, 0.0).is_err());
    assert!(model.evaluate(&[8, 1, 1], &water, 0.0, 1.0).is_ok());
}

/// A fresh directory under the system's temporary one, removed on drop.
struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new(tag: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("oxidane-aimnet2-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn url(&self) -> String {
        format!("file://{}", self.0.display())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn curl_available() -> bool {
    std::process::Command::new("curl")
        .arg("--version")
        .output()
        .is_ok()
}

#[test]
fn fetch_copies_and_verifies_the_published_files() {
    use crate::ml::aimnet2::DFTD3_WEIGHTS;
    let Some(source) = Aimnet2::default_dir() else {
        return;
    };
    let model = Aimnet2::weight_file("aimnet2-rxn").unwrap();
    // Only weights identical to the release can stand in for its server.
    let published = [model, DFTD3_WEIGHTS]
        .iter()
        .all(|file| std::fs::metadata(source.join(file.file)).is_ok_and(|m| m.len() == file.bytes));
    if !published || !curl_available() {
        eprintln!(
            "skipping: no published weights in {} or no curl",
            source.display()
        );
        return;
    }
    let target = Scratch::new("fetch");
    let mirror = format!("file://{}", source.display());
    Aimnet2::fetch_from("aimnet2-rxn", &target.0, &mirror).unwrap();
    let model =
        Aimnet2::load(target.0.join(model.file), target.0.join(DFTD3_WEIGHTS.file)).unwrap();
    assert_eq!(model.species(), &[1, 6, 7, 8]);
    let leftovers: Vec<_> = std::fs::read_dir(&target.0)
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains("partial"))
        .collect();
    assert!(leftovers.is_empty(), "partial files left behind");
    // A second fetch finds both files and downloads nothing.
    Aimnet2::fetch_from("aimnet2-rxn", &target.0, "file:///nonexistent").unwrap();
}

#[test]
fn fetch_refuses_a_file_that_is_not_the_published_one() {
    use crate::ml::aimnet2::{Aimnet2Error, DFTD3_WEIGHTS};
    if !curl_available() {
        return;
    }
    let mirror = Scratch::new("mirror");
    let model = Aimnet2::weight_file("aimnet2").unwrap();
    std::fs::write(mirror.0.join(model.file), vec![0u8; model.bytes as usize]).unwrap();
    std::fs::write(mirror.0.join(DFTD3_WEIGHTS.file), b"short").unwrap();
    let target = Scratch::new("refuse");
    let error = Aimnet2::fetch_from("aimnet2", &target.0, &mirror.url()).unwrap_err();
    assert!(
        matches!(&error, Aimnet2Error::Download(m) if m.contains("SHA-256")),
        "{error}"
    );
    assert_eq!(
        std::fs::read_dir(&target.0).unwrap().count(),
        0,
        "a rejected file stayed behind"
    );

    let error =
        Aimnet2::fetch_from("aimnet2", &target.0, "file:///nonexistent/oxidane").unwrap_err();
    assert!(matches!(error, Aimnet2Error::Download(_)), "{error}");
    assert!(matches!(
        Aimnet2::fetch_from("aimnet9", &target.0, &mirror.url()),
        Err(Aimnet2Error::UnknownModel(_))
    ));
}

#[test]
fn reports_missing_and_malformed_weights() {
    use crate::ml::aimnet2::Aimnet2Error;
    let dir = std::env::temp_dir().join(format!("oxidane-aimnet2-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let missing = dir.join("absent.safetensors");
    assert!(matches!(
        Aimnet2::load(&missing, &missing),
        Err(Aimnet2Error::Io { .. })
    ));
    let garbage = dir.join("garbage.safetensors");
    std::fs::write(&garbage, b"not a safetensors file").unwrap();
    assert!(matches!(
        Aimnet2::load(&garbage, &garbage),
        Err(Aimnet2Error::Format(_))
    ));
    assert!(matches!(
        Aimnet2::load_named("aimnet3"),
        Err(Aimnet2Error::UnknownModel(_))
    ));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn forces_are_the_gradient_of_the_energy() {
    let Some(model) = load("aimnet2-nse") else {
        return;
    };
    // In double precision the energy is smooth enough for a central
    // difference to check the backward pass to 1e-5 eV/Å.
    let model = model.precision(Precision::Double);
    let case = cases()
        .into_iter()
        .find(|c| c.name == "glyceraldehyde")
        .expect("case");
    let base = model
        .evaluate(&case.numbers, &case.coord, 0.0, 1.0)
        .unwrap();
    let step = 1e-4;
    let mut worst = 0.0f64;
    for atom in 0..case.numbers.len() {
        for axis in 0..3 {
            let mut plus = case.coord.clone();
            let mut minus = case.coord.clone();
            plus[atom][axis] += step;
            minus[atom][axis] -= step;
            let e_plus = model
                .evaluate(&case.numbers, &plus, 0.0, 1.0)
                .unwrap()
                .energy;
            let e_minus = model
                .evaluate(&case.numbers, &minus, 0.0, 1.0)
                .unwrap()
                .energy;
            let numeric = -(e_plus - e_minus) / (2.0 * step);
            worst = worst.max((numeric - base.forces[atom][axis]).abs());
        }
    }
    assert!(
        worst < 1e-5,
        "analytic and numeric forces differ by {worst} eV/Å"
    );
}

/// A path method evaluates its images from several threads at once with one
/// model between them, each thread single-threaded; the graphs must not
/// interfere.
#[test]
fn evaluations_can_run_in_parallel() {
    use rayon::prelude::*;
    let Some(model) = load("aimnet2-nse") else {
        return;
    };
    let cases = cases();
    let sequential: Vec<f64> = cases
        .iter()
        .map(|c| {
            model
                .evaluate(&c.numbers, &c.coord, c.charge, c.mult)
                .unwrap()
                .energy
        })
        .collect();
    let parallel: Vec<f64> = cases
        .par_iter()
        .map(|c| {
            model
                .evaluate(&c.numbers, &c.coord, c.charge, c.mult)
                .unwrap()
                .energy
        })
        .collect();
    assert_eq!(sequential, parallel);
}

#[test]
fn refuses_unknown_elements_and_mismatched_input() {
    let Some(model) = load("aimnet2-nse") else {
        return;
    };
    assert!(
        model
            .evaluate(&[11, 17], &[[0.0; 3], [2.4, 0.0, 0.0]], 0.0, 1.0)
            .is_err()
    );
    assert!(model.evaluate(&[8, 1], &[[0.0; 3]], 0.0, 1.0).is_err());
    assert!(model.evaluate(&[], &[], 0.0, 1.0).is_err());
}

#[test]
fn bound_system_reports_kcal_per_mol() {
    let Some(model) = load("aimnet2-nse") else {
        return;
    };
    let case = cases()
        .into_iter()
        .find(|c| c.name == "water")
        .expect("case");
    let positions: Vec<Vector3D> = case
        .coord
        .iter()
        .map(|p| Vector3D::new(p[0], p[1], p[2]))
        .collect();
    let system = model.system(case.numbers.clone(), 0.0, 1.0);
    let mut gradient = vec![Vector3D::default(); positions.len()];
    let energy = system.energy_and_gradient(&positions, &mut gradient);
    assert!(
        (energy - case.nse.energy * EV_KCAL_MOL).abs()
            < energy_tolerance(case.nse.energy) * EV_KCAL_MOL
    );
    assert!((system.energy(&positions) - energy).abs() < 1e-9);
    let force_x = -gradient[0].x / EV_KCAL_MOL;
    assert!((force_x - case.nse.forces[0]).abs() < FORCE_TOLERANCE);
}
