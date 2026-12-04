//! Runs ordinary canonicalization and tautomer normalization over a corpus, checking the properties each
//! promises. Written for PubChem's `CID-SMILES`: 124 million lines of
//! `<cid>\t<smiles>`, streamed rather than read in.
//!
//! Every check here is one the crate can make on its own, so it needs no
//! reference implementation and can therefore run over everything rather than
//! over a sample:
//!
//! * the SMILES parses at all (counted, not a failure -- PubChem holds some
//!   records this crate does not read),
//! * `normalize` returns an answer. It always should: the input molecule is
//!   itself a feasible point of the constraint system, so an empty feasible set
//!   means the model disagrees with the molecule,
//! * the answer has the formula it started with,
//! * the answer parses back,
//! * normalizing it again changes nothing,
//! * it shares a tautomer key with what it came from,
//! * ordinary canonical SMILES preserves formula, reparses and is idempotent,
//! * one CID-seeded atom permutation, written out and read back, preserves
//!   ordinary canonical SMILES,
//!   normalized tautomer SMILES and tautomer keys for every component,
//! * the canonical SMILES, read back, has the key its input had,
//! * a record of several components, keyed as one molecule the way the default
//!   key pools it, keeps that key under a permutation of all its atoms,
//!   through its components' canonical SMILES and through normalization,
//! * and nothing panics.
//!
//! With `--parent on` each record's parent compound (see
//! `oxidane::molecule::mass_spec`) is checked as well: it reads back as
//! itself, it is its own parent, it survives a shuffle of the atoms and the
//! components, it is the parent of the record's canonical tautomer too, and it
//! holds no heavy atom the record did not.
//!
//! ```text
//! cargo run --release --example pubchem_sweep -- <path> [--limit N] [--threads N] [--max-atoms N] [--tautomers on|off] [--normalize on|off] [--ionizable on|off] [--parent on|off]
//! ```
//!
//! The corpus is mapped rather than read: the records are found by looking for
//! newlines in the mapped bytes, the file is cut into one span per worker at
//! record boundaries, and each worker walks its own span. There is no shared
//! reader and no barrier between batches, so one slow record holds up only its
//! own worker. Each worker publishes the record it is on, and a reporter
//! prints anything that has been in flight too long.
//!
//! The default atom limit is zero (unlimited); positive limits count heavy
//! atoms per component and log every skipped record.
//! `--tautomers off` runs the canonicalization checks alone, leaving
//! normalization and tautomer keys out, so the two halves can be told apart.
//! `--normalize off` keeps the keys and leaves out only normalization, which
//! is three quarters of the sweep's time and the part fewest callers need.
//! Failures are written to stderr with their CID so they can be looked up.

use oxidane::graph_algorithms::mol_canonization::{
    canonicalize_and_sort_smiles, canonize_mol_perceived, reorder_molecule,
};
use oxidane::molecular_formula::MolecularFormula;
use oxidane::molecule::mass_spec::{ParentOptions, parent_components, parent_smiles};
use oxidane::molecule::tautomer::{
    NormalizationError, TautomerRules, normalize, tautomer_key, try_normalize,
};
use oxidane::prelude::*;
use rand::{SeedableRng, rngs::StdRng, seq::SliceRandom};
use rayon::prelude::*;
use std::fmt::Write as _;
use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// How long a record may be in flight before the reporter names it.
const TOO_LONG: Duration = Duration::from_secs(30);

/// How often the reporter looks.
const REPORT_EVERY: Duration = Duration::from_secs(10);

/// What each worker is doing, so that a stall can say so itself.
struct InFlight {
    /// The record each worker started last, and when, in milliseconds since
    /// the sweep began. Two numbers rather than a lock: the reporter reads
    /// them while the workers write them, and a torn pair costs a misleading
    /// line rather than anything worse.
    record: Vec<AtomicU64>,
    started: Vec<AtomicU64>,
    reported: Vec<AtomicU64>,
}

impl InFlight {
    fn new(workers: usize) -> Self {
        Self {
            record: (0..workers).map(|_| AtomicU64::new(u64::MAX)).collect(),
            started: (0..workers).map(|_| AtomicU64::new(0)).collect(),
            reported: (0..workers).map(|_| AtomicU64::new(u64::MAX)).collect(),
        }
    }

    fn taking(&self, worker: usize, record: u64, elapsed: Duration) {
        self.record[worker].store(record, Ordering::Relaxed);
        self.started[worker].store(elapsed.as_millis() as u64, Ordering::Relaxed);
    }
}

/// What one sweep checks, and under what limits.
struct Options {
    max_atoms: usize,
    tautomers: bool,
    normalize: bool,
    parent: bool,
}

#[derive(Default)]
struct Counts {
    seen: AtomicU64,
    unparsed: AtomicU64,
    normalized: AtomicU64,
    no_answer: AtomicU64,
    formula: AtomicU64,
    reparse: AtomicU64,
    idempotence: AtomicU64,
    key: AtomicU64,
    oversize: AtomicU64,
    panics: AtomicU64,
    canonical_formula: AtomicU64,
    canonical_reparse: AtomicU64,
    canonical_idempotence: AtomicU64,
    canonical_permutation: AtomicU64,
    canonical_kekule: AtomicU64,
    canonical_hydrogens: AtomicU64,
    canonical_semipolar: AtomicU64,
    tautomer_permutation: AtomicU64,
    key_permutation: AtomicU64,
    /// The canonical SMILES, read back, keyed differently from its input.
    key_canonical: AtomicU64,
    /// The same three questions asked of a whole record; see `check_record`.
    record_key_permutation: AtomicU64,
    record_key_canonical: AtomicU64,
    record_key: AtomicU64,
    nonconverged: AtomicU64,
    /// The parent compound's promises; see `check_parent`.
    parent_reparse: AtomicU64,
    parent_idempotence: AtomicU64,
    parent_permutation: AtomicU64,
    parent_tautomer: AtomicU64,
    parent_atoms: AtomicU64,
    /// Records whose valences no element allows, which are not molecules to
    /// normalize and are counted apart from the failures that would be bugs.
    impossible: AtomicU64,
}

impl Counts {
    fn merge(&self, other: &Self) {
        for (target, source) in [
            (&self.seen, &other.seen),
            (&self.unparsed, &other.unparsed),
            (&self.normalized, &other.normalized),
            (&self.no_answer, &other.no_answer),
            (&self.formula, &other.formula),
            (&self.reparse, &other.reparse),
            (&self.idempotence, &other.idempotence),
            (&self.key, &other.key),
            (&self.canonical_formula, &other.canonical_formula),
            (&self.canonical_reparse, &other.canonical_reparse),
            (&self.canonical_idempotence, &other.canonical_idempotence),
            (&self.canonical_permutation, &other.canonical_permutation),
            (&self.canonical_kekule, &other.canonical_kekule),
            (&self.canonical_hydrogens, &other.canonical_hydrogens),
            (&self.canonical_semipolar, &other.canonical_semipolar),
            (&self.tautomer_permutation, &other.tautomer_permutation),
            (&self.key_permutation, &other.key_permutation),
            (&self.key_canonical, &other.key_canonical),
            (&self.record_key_permutation, &other.record_key_permutation),
            (&self.record_key_canonical, &other.record_key_canonical),
            (&self.record_key, &other.record_key),
            (&self.nonconverged, &other.nonconverged),
            (&self.parent_reparse, &other.parent_reparse),
            (&self.parent_idempotence, &other.parent_idempotence),
            (&self.parent_permutation, &other.parent_permutation),
            (&self.parent_tautomer, &other.parent_tautomer),
            (&self.parent_atoms, &other.parent_atoms),
            (&self.impossible, &other.impossible),
            (&self.oversize, &other.oversize),
            (&self.panics, &other.panics),
        ] {
            target.fetch_add(source.load(Ordering::Relaxed), Ordering::Relaxed);
        }
    }

    /// Empties the counters, for a worker that has just folded its tally into
    /// the total. Keeping the running total visible is what lets the reporter
    /// print progress without the workers contending on one atomic per record.
    fn reset(&self) {
        for counter in [
            &self.seen,
            &self.unparsed,
            &self.normalized,
            &self.no_answer,
            &self.formula,
            &self.reparse,
            &self.idempotence,
            &self.key,
            &self.canonical_formula,
            &self.canonical_reparse,
            &self.canonical_idempotence,
            &self.canonical_permutation,
            &self.canonical_kekule,
            &self.canonical_hydrogens,
            &self.canonical_semipolar,
            &self.tautomer_permutation,
            &self.key_permutation,
            &self.key_canonical,
            &self.record_key_permutation,
            &self.record_key_canonical,
            &self.record_key,
            &self.nonconverged,
            &self.parent_reparse,
            &self.parent_idempotence,
            &self.parent_permutation,
            &self.parent_tautomer,
            &self.parent_atoms,
            &self.impossible,
            &self.oversize,
            &self.panics,
        ] {
            counter.store(0, Ordering::Relaxed);
        }
    }

    fn report(&self, elapsed: f64) {
        let seen = self.seen.load(Ordering::Relaxed);
        let rate = seen as f64 / elapsed.max(1e-9);
        println!("{seen} lines in {elapsed:.0}s ({rate:.0}/s)");
        println!(
            "  unparsed by this crate : {}",
            self.unparsed.load(Ordering::Relaxed)
        );
        println!(
            "  normalized             : {}",
            self.normalized.load(Ordering::Relaxed)
        );
        println!(
            "  no answer (should be 0): {}",
            self.no_answer.load(Ordering::Relaxed)
        );
        println!(
            "  formula changed        : {}",
            self.formula.load(Ordering::Relaxed)
        );
        println!(
            "  output did not reparse : {}",
            self.reparse.load(Ordering::Relaxed)
        );
        println!(
            "  not idempotent         : {}",
            self.idempotence.load(Ordering::Relaxed)
        );
        println!(
            "  key changed            : {}",
            self.key.load(Ordering::Relaxed)
        );
        println!(
            "  canonical_formula : {}",
            self.canonical_formula.load(Ordering::Relaxed)
        );
        println!(
            "  canonical_reparse : {}",
            self.canonical_reparse.load(Ordering::Relaxed)
        );
        println!(
            "  canonical_idempotence : {}",
            self.canonical_idempotence.load(Ordering::Relaxed)
        );
        println!(
            "  canonical_permutation : {}",
            self.canonical_permutation.load(Ordering::Relaxed)
        );
        println!(
            "  canonical_kekule : {}",
            self.canonical_kekule.load(Ordering::Relaxed)
        );
        println!(
            "  canonical_hydrogens : {}",
            self.canonical_hydrogens.load(Ordering::Relaxed)
        );
        println!(
            "  canonical_semipolar : {}",
            self.canonical_semipolar.load(Ordering::Relaxed)
        );
        println!(
            "  tautomer_permutation : {}",
            self.tautomer_permutation.load(Ordering::Relaxed)
        );
        println!(
            "  key_permutation : {}",
            self.key_permutation.load(Ordering::Relaxed)
        );
        println!(
            "  key_canonical : {}",
            self.key_canonical.load(Ordering::Relaxed)
        );
        println!(
            "  record_key_permutation : {}",
            self.record_key_permutation.load(Ordering::Relaxed)
        );
        println!(
            "  record_key_canonical : {}",
            self.record_key_canonical.load(Ordering::Relaxed)
        );
        println!("  record_key : {}", self.record_key.load(Ordering::Relaxed));
        println!(
            "  did not converge       : {}",
            self.nonconverged.load(Ordering::Relaxed)
        );
        for (label, counter) in [
            ("parent_reparse", &self.parent_reparse),
            ("parent_idempotence", &self.parent_idempotence),
            ("parent_permutation", &self.parent_permutation),
            ("parent_tautomer", &self.parent_tautomer),
            ("parent_atoms", &self.parent_atoms),
        ] {
            println!("  {label} : {}", counter.load(Ordering::Relaxed));
        }
        println!(
            "  impossible valence     : {}",
            self.impossible.load(Ordering::Relaxed)
        );
        println!(
            "  panics                 : {}",
            self.panics.load(Ordering::Relaxed)
        );
        println!(
            "  skipped as oversize    : {}",
            self.oversize.load(Ordering::Relaxed)
        );
    }
}

/// Checks one molecule, bumping whichever counters it trips.
fn check(cid: &str, smiles: &str, rules: &TautomerRules, counts: &Counts, options: &Options) {
    counts.seen.fetch_add(1, Ordering::Relaxed);
    // A component at a time, as the rest of the module does.
    let Ok(molecules) = MolecularGraph::from_smiles(smiles) else {
        counts.unparsed.fetch_add(1, Ordering::Relaxed);
        eprintln!("unparsed\t{cid}\t{smiles}");
        return;
    };
    // What `check_record` needs of each component, kept as the component
    // checks produce it. A component that is skipped or fails leaves its list
    // short, and the record-wide check that needs it is not asked.
    let pooled = options.tautomers && rules.whole_record && molecules.len() > 1;
    let mut whole = pooled;
    let mut oversized = false;
    let mut rereads: Vec<MolecularGraph> = Vec::new();
    let mut normals: Vec<MolecularGraph> = Vec::new();
    for molecule in &molecules {
        // Canonization uses heavy atoms as graph vertices. SMILES length is
        // neither an atom count nor a useful bound for disconnected records.
        let heavy = molecule.atomic_numbers().iter().filter(|&&z| z > 1).count();
        if options.max_atoms > 0 && heavy > options.max_atoms {
            counts.oversize.fetch_add(1, Ordering::Relaxed);
            eprintln!("oversize\t{cid}\t{smiles}\t{heavy}");
            whole = false;
            oversized = true;
            continue;
        }
        // One deterministic random relabelling per component, reproducible across shards/threads.
        let mut labeling: Vec<usize> = (0..molecule.len()).collect();
        let mut rng = StdRng::seed_from_u64(cid.parse::<u64>().unwrap_or(0) ^ 0xBEEF);
        labeling.shuffle(&mut rng);
        let mut permuted = molecule.clone();
        reorder_molecule(&mut permuted, &labeling);
        // `from_smiles` has perceived aromaticity already, and perceiving it
        // again is a fifth of what canonizing costs. The permuted copy still
        // goes through `canonize_mol`, so perception in a different atom order
        // is checked against this answer rather than assumed to agree.
        let canonical = canonize_mol_perceived(molecule);
        let canonical_smiles = canonical.to_smiles();
        if MolecularFormula::from_molecule(&canonical) != MolecularFormula::from_molecule(molecule)
        {
            counts.canonical_formula.fetch_add(1, Ordering::Relaxed);
            eprintln!("canonical_formula\t{cid}\t{smiles}\t{canonical_smiles}");
        }
        let reread = MolecularGraph::from_smiles_single(&canonical_smiles);
        match &reread {
            Ok(again) => {
                if pooled {
                    rereads.push(again.clone());
                }
                if MolecularFormula::from_molecule(again)
                    != MolecularFormula::from_molecule(molecule)
                {
                    counts.canonical_formula.fetch_add(1, Ordering::Relaxed);
                    eprintln!("canonical_roundtrip_formula\t{cid}\t{smiles}\t{canonical_smiles}");
                }
                let rewritten = canonize_mol_perceived(again).to_smiles();
                if rewritten != canonical_smiles {
                    counts.canonical_idempotence.fetch_add(1, Ordering::Relaxed);
                    eprintln!(
                        "canonical_idempotence\t{cid}\t{smiles}\t{canonical_smiles}\t{rewritten}"
                    );
                }
            }
            Err(_) => {
                counts.canonical_reparse.fetch_add(1, Ordering::Relaxed);
                eprintln!("canonical_reparse\t{cid}\t{smiles}\t{canonical_smiles}");
            }
        }
        // The permuted molecule is written out and read back, so aromaticity,
        // hydrogens and stereo are perceived again from a different writing,
        // not only labelled again: reordering the parsed graph tests the
        // labelling alone.
        let permuted_canonical = match MolecularGraph::from_smiles_single(&permuted.to_smiles()) {
            Ok(reread) => canonize_mol_perceived(&reread).to_smiles(),
            Err(_) => String::from("<written permutation did not read back>"),
        };
        if permuted_canonical != canonical_smiles {
            counts.canonical_permutation.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "canonical_permutation\t{cid}\t{smiles}\t{canonical_smiles}\t{permuted_canonical}"
            );
        }
        // The other notational freedoms, each applied to the permuted
        // molecule: Kekule bonds for an aromatic system, every hydrogen count
        // written in brackets, and semipolar bonds written charge-separated.
        // Each writing must canonicalize to the same string.
        let writings = [
            (
                &counts.canonical_kekule,
                "canonical_kekule",
                kekule_writing(&permuted),
            ),
            (
                &counts.canonical_hydrogens,
                "canonical_hydrogens",
                bracket_writing(&permuted.to_smiles()),
            ),
            (
                &counts.canonical_semipolar,
                "canonical_semipolar",
                semipolar_writing(&permuted),
            ),
        ];
        for (counter, label, writing) in writings {
            let Some(writing) = writing else { continue };
            let found = match MolecularGraph::from_smiles_single(&writing) {
                Ok(reread) => canonize_mol_perceived(&reread).to_smiles(),
                Err(_) => String::from("<writing did not read back>"),
            };
            if found != canonical_smiles {
                counter.fetch_add(1, Ordering::Relaxed);
                eprintln!("{label}\t{cid}\t{smiles}\t{writing}\t{canonical_smiles}\t{found}");
            }
        }
        if !options.tautomers {
            continue;
        }
        let key = tautomer_key(molecule, rules);
        if tautomer_key(&permuted, rules) != key {
            counts.key_permutation.fetch_add(1, Ordering::Relaxed);
            eprintln!("key_permutation\t{cid}\t{smiles}");
        }
        if let Ok(again) = &reread
            && tautomer_key(again, rules) != key
        {
            counts.key_canonical.fetch_add(1, Ordering::Relaxed);
            eprintln!("key_canonical\t{cid}\t{smiles}\t{canonical_smiles}");
        }
        if !options.normalize {
            continue;
        }
        let normal = match try_normalize(molecule, rules) {
            Ok(normal) => normal,
            Err(error) => {
                let (counter, label) = match error {
                    NormalizationError::NoAssignment => (&counts.no_answer, "no answer"),
                    NormalizationError::DidNotConverge => (&counts.nonconverged, "nonconvergence"),
                    NormalizationError::ImpossibleValence(_) => {
                        (&counts.impossible, "impossible valence")
                    }
                };
                counter.fetch_add(1, Ordering::Relaxed);
                eprintln!("{label}\t{cid}\t{smiles}");
                continue;
            }
        };
        counts.normalized.fetch_add(1, Ordering::Relaxed);
        if pooled {
            normals.push(normal.clone());
        }
        let written = normal.to_smiles();
        let permuted_normal = normalize(&permuted, rules).map(|m| m.to_smiles());
        if permuted_normal.as_deref() != Some(written.as_str()) {
            counts.tautomer_permutation.fetch_add(1, Ordering::Relaxed);
            eprintln!("tautomer_permutation\t{cid}\t{smiles}\t{written}\t{permuted_normal:?}");
        }

        if MolecularFormula::from_molecule(&normal) != MolecularFormula::from_molecule(molecule) {
            counts.formula.fetch_add(1, Ordering::Relaxed);
            eprintln!("formula\t{cid}\t{smiles}\t{written}");
            continue;
        }
        let Ok(reparsed) = MolecularGraph::from_smiles_single(&written) else {
            counts.reparse.fetch_add(1, Ordering::Relaxed);
            eprintln!("reparse\t{cid}\t{smiles}\t{written}");
            continue;
        };
        if MolecularFormula::from_molecule(&reparsed) != MolecularFormula::from_molecule(molecule) {
            counts.formula.fetch_add(1, Ordering::Relaxed);
            eprintln!("tautomer_roundtrip_formula\t{cid}\t{smiles}\t{written}");
        }
        if tautomer_key(&reparsed, rules) != key {
            counts.key.fetch_add(1, Ordering::Relaxed);
            eprintln!("key\t{cid}\t{smiles}\t{written}");
        }
        if normalize(&reparsed, rules)
            .map(|again| again.to_smiles())
            .as_deref()
            != Some(&written)
        {
            counts.idempotence.fetch_add(1, Ordering::Relaxed);
            eprintln!("idempotence\t{cid}\t{smiles}\t{written}");
        }
    }
    if whole {
        check_record(cid, smiles, &molecules, &rereads, &normals, rules, counts);
    }
    if options.parent && !oversized {
        check_parent(cid, smiles, &molecules, rules, counts);
    }
}

/// The parent compound's promises, asked of the whole record.
///
/// The parent reads back as itself and is its own parent; a relabelling of
/// all the atoms, which also shuffles the components, gives it again; so does
/// the record written as its components' canonical tautomers, which the
/// parent starts from, except where the parent leaves a record as it was
/// written -- a complex with a lone metal ion, or a record without carbon --
/// and so promises nothing about its other writings; and it holds no more
/// atoms of any heavy element than the record did.
fn check_parent(
    cid: &str,
    smiles: &str,
    molecules: &[MolecularGraph],
    rules: &TautomerRules,
    counts: &Counts,
) {
    let options = ParentOptions::default();
    let written = |parts: &[MolecularGraph]| {
        parts
            .iter()
            .map(|part| part.to_smiles())
            .collect::<Vec<_>>()
            .join(".")
    };
    let parents = parent_components(molecules.to_vec(), &options);
    let parent = written(&parents);
    if canonicalize_and_sort_smiles(&parent, false).ok().as_deref() != Some(parent.as_str()) {
        counts.parent_reparse.fetch_add(1, Ordering::Relaxed);
        eprintln!("parent_reparse\t{cid}\t{smiles}\t{parent}");
    }
    match parent_smiles(&parent, &options) {
        Ok(again) if again == parent => {}
        again => {
            counts.parent_idempotence.fetch_add(1, Ordering::Relaxed);
            eprintln!("parent_idempotence\t{cid}\t{smiles}\t{parent}\t{again:?}");
        }
    }
    let mut rng = StdRng::seed_from_u64(cid.parse::<u64>().unwrap_or(0) ^ 0xFA7E);
    let mut shuffled = molecules.to_vec();
    shuffled.shuffle(&mut rng);
    for component in &mut shuffled {
        let mut labeling: Vec<usize> = (0..component.len()).collect();
        labeling.shuffle(&mut rng);
        reorder_molecule(component, &labeling);
    }
    let permuted = written(&parent_components(shuffled, &options));
    if permuted != parent {
        counts.parent_permutation.fetch_add(1, Ordering::Relaxed);
        eprintln!("parent_permutation\t{cid}\t{smiles}\t{parent}\t{permuted}");
    }
    let complex = molecules.iter().any(|molecule| {
        let heavy: Vec<u8> = molecule
            .atomic_numbers()
            .iter()
            .copied()
            .filter(|&z| z != 1)
            .collect();
        heavy.len() == 1 && matches!(heavy[0], 13 | 21..=31 | 39..=50 | 57..=83 | 89..=103)
    });
    let organic = molecules
        .iter()
        .any(|molecule| molecule.atomic_numbers().contains(&6));
    if organic && !complex {
        let tautomers: Vec<MolecularGraph> = molecules
            .iter()
            .map(|molecule| normalize(molecule, rules).unwrap_or_else(|| molecule.clone()))
            .collect();
        let from_tautomers = written(&parent_components(tautomers, &options));
        if from_tautomers != parent {
            counts.parent_tautomer.fetch_add(1, Ordering::Relaxed);
            eprintln!("parent_tautomer\t{cid}\t{smiles}\t{parent}\t{from_tautomers}");
        }
    }
    let heavy_atoms = |parts: &[MolecularGraph]| {
        let mut counts = std::collections::BTreeMap::<u8, usize>::new();
        for part in parts {
            for &z in part.atomic_numbers() {
                if z != 1 {
                    *counts.entry(z).or_default() += 1;
                }
            }
        }
        counts
    };
    let before = heavy_atoms(molecules);
    if heavy_atoms(&parents)
        .iter()
        .any(|(z, count)| before.get(z).is_none_or(|had| count > had))
    {
        counts.parent_atoms.fetch_add(1, Ordering::Relaxed);
        eprintln!("parent_atoms\t{cid}\t{smiles}\t{parent}");
    }
}

/// The checks `check` makes of a component's key, made of the whole record.
///
/// The default key pools the record, so a proton may cross from one component
/// to another -- `CN.Cl` and `C[NH3+].[Cl-]`, or an amine beside a bare `[H+]`
/// -- and keying each component alone never sees it. So a record of several
/// components is keyed as one molecule too, and that key has to survive what a
/// component's does: a relabelling of all its atoms, which also shuffles the
/// components among themselves; its components' canonical SMILES, read back;
/// and normalization, which works one component at a time.
/// The molecule with its aromatic bonds localized, written as stored; `None`
/// when it has no aromatic bond or no Kekule structure.
fn kekule_writing(molecule: &MolecularGraph) -> Option<String> {
    let aromatic = (0..molecule.len()).any(|atom| {
        molecule.atom_bonds()[atom]
            .iter()
            .any(|bond| bond.bond_order() == BondOrder::Aromatic)
    });
    if !aromatic {
        return None;
    }
    let mut kekule = molecule.clone();
    kekule.localize_aromatic_bonds().ok()?;
    Some(kekule.write_smiles_as_stored())
}

/// `smiles` with every organic-subset atom written in brackets with its
/// hydrogen count, `C` as `[CH3]` and `c` as `[cH]`. The counts come from
/// reading the string, whose atoms are numbered in the order they are written.
fn bracket_writing(smiles: &str) -> Option<String> {
    let molecule = MolecularGraph::from_smiles_single(smiles).ok()?;
    let hydrogens = |atom: usize| {
        molecule.atom_bonds()[atom]
            .iter()
            .filter(|bond| {
                let h = bond.target();
                molecule.atomic_numbers()[h] == 1 && molecule.get_isotope(h).is_none()
            })
            .count()
    };
    let bytes = smiles.as_bytes();
    let mut out = String::with_capacity(smiles.len() * 2);
    let (mut at, mut atom) = (0usize, 0usize);
    while at < bytes.len() {
        let symbol = match bytes[at] {
            b'[' => {
                let end = at + smiles[at..].find(']')?;
                // A bracket hydrogen is an atom of the string too, but the
                // reader may fold it; such writings are left alone.
                if smiles[at..=end].starts_with("[H") {
                    return None;
                }
                out.push_str(&smiles[at..=end]);
                at = end + 1;
                atom += 1;
                continue;
            }
            b'C' if bytes.get(at + 1) == Some(&b'l') => "Cl",
            b'B' if bytes.get(at + 1) == Some(&b'r') => "Br",
            b'B' | b'C' | b'N' | b'O' | b'P' | b'S' | b'F' | b'I' | b'b' | b'c' | b'n' | b'o'
            | b'p' | b's' => &smiles[at..at + 1],
            b'*' => {
                out.push('*');
                at += 1;
                atom += 1;
                continue;
            }
            b'%' => {
                out.push_str(smiles.get(at..at + 3)?);
                at += 3;
                continue;
            }
            other => {
                out.push(other as char);
                at += 1;
                continue;
            }
        };
        if molecule.atomic_numbers().get(atom).copied()? == 1 {
            return None;
        }
        match hydrogens(atom) {
            0 => write!(out, "[{symbol}]").ok()?,
            1 => write!(out, "[{symbol}H]").ok()?,
            n => write!(out, "[{symbol}H{n}]").ok()?,
        }
        at += symbol.len();
        atom += 1;
    }
    Some(out)
}

/// The molecule with every terminal oxygen double-bonded to a heavier
/// p-block atom written charge-separated, `[S+2]([O-])[O-]` for `S(=O)=O`;
/// `None` when it has no such bond.
fn semipolar_writing(molecule: &MolecularGraph) -> Option<String> {
    let mut separated = molecule.clone();
    let mut changed = false;
    for oxygen in 0..molecule.len() {
        if molecule.atomic_numbers()[oxygen] != 8 || molecule.charges()[oxygen] != 0 {
            continue;
        }
        let heavy: Vec<_> = molecule.atom_bonds()[oxygen]
            .iter()
            .filter(|bond| molecule.atomic_numbers()[bond.target()] != 1)
            .collect();
        let [bond] = heavy.as_slice() else { continue };
        let centre = bond.target();
        if bond.bond_order() != BondOrder::Double
            || !matches!(
                molecule.atomic_numbers()[centre],
                15 | 16 | 17 | 33 | 34 | 35 | 52 | 53
            )
            || outside_semipolar_rule(molecule, centre)
        {
            continue;
        }
        for (from, to) in [(oxygen, centre), (centre, oxygen)] {
            for b in separated.atom_bonds_mut()[from].iter_mut() {
                if b.target() == to {
                    *b = oxidane::molecule::bond::BondTarget::new(to, BondOrder::Single);
                }
            }
        }
        separated.charges_mut()[oxygen] -= 1;
        separated.charges_mut()[centre] += 1;
        changed = true;
    }
    if !changed {
        return None;
    }
    // A charge-separated centre short of its valence reads as a radical
    // under bracket-atom semantics, `[O-][S+2][O-]` being a diradical; that
    // is a different molecule, not another writing of this one.
    let writing = separated.to_smiles();
    let radicals = |m: &MolecularGraph| m.radical_states().iter().map(|&r| r as u32).sum::<u32>();
    let reread = MolecularGraph::from_smiles_single(&writing).ok()?;
    (radicals(&reread) == radicals(molecule)).then_some(writing)
}

/// Centres the reader's semipolar rule leaves as written: aromatic ones, ones
/// with a double bond to a non-terminal atom, and ones in a ring whose other
/// atoms all carry a pi bond. Approximated here by "a neighbour other than a
/// terminal partner carries a pi bond and the centre is in a ring".
fn outside_semipolar_rule(molecule: &MolecularGraph, centre: usize) -> bool {
    let bonds = &molecule.atom_bonds()[centre];
    // Terminal as the reader counts it: one bond, hydrogens included.
    let terminal = |atom: usize| molecule.atom_bonds()[atom].len() == 1;
    if bonds.iter().any(|b| {
        b.bond_order() == BondOrder::Aromatic
            || (matches!(b.bond_order(), BondOrder::Double | BondOrder::Triple)
                && !terminal(b.target()))
    }) {
        return true;
    }
    let carries_pi = |atom: usize| {
        molecule.atom_bonds()[atom].iter().any(|b| {
            b.target() != centre
                && matches!(
                    b.bond_order(),
                    BondOrder::Double | BondOrder::Triple | BondOrder::Aromatic
                )
        })
    };
    let neighbours: Vec<usize> = bonds
        .iter()
        .map(|b| b.target())
        .filter(|&n| molecule.atomic_numbers()[n] != 1 && !terminal(n))
        .collect();
    if !neighbours.iter().any(|&n| carries_pi(n)) {
        return false;
    }
    // In a ring: two neighbours joined by a path that avoids the centre.
    let mut seen = vec![false; molecule.len()];
    seen[centre] = true;
    for &start in &neighbours {
        if seen[start] {
            return true;
        }
        let mut stack = vec![start];
        seen[start] = true;
        while let Some(atom) = stack.pop() {
            for b in &molecule.atom_bonds()[atom] {
                let next = b.target();
                if next != centre && neighbours.contains(&next) && next != start && !seen[next] {
                    return true;
                }
                if !seen[next] {
                    seen[next] = true;
                    stack.push(next);
                }
            }
        }
    }
    false
}

fn check_record(
    cid: &str,
    smiles: &str,
    molecules: &[MolecularGraph],
    rereads: &[MolecularGraph],
    normals: &[MolecularGraph],
    rules: &TautomerRules,
    counts: &Counts,
) {
    let combined = |parts: &[MolecularGraph]| {
        let parts: Vec<&MolecularGraph> = parts.iter().collect();
        MolecularGraph::combine(&parts)
    };
    let record = combined(molecules);
    let key = tautomer_key(&record, rules);
    let mut labeling: Vec<usize> = (0..record.len()).collect();
    let mut rng = StdRng::seed_from_u64(cid.parse::<u64>().unwrap_or(0) ^ 0xBEEF);
    labeling.shuffle(&mut rng);
    let mut permuted = record.clone();
    reorder_molecule(&mut permuted, &labeling);
    if tautomer_key(&permuted, rules) != key {
        counts
            .record_key_permutation
            .fetch_add(1, Ordering::Relaxed);
        eprintln!("record_key_permutation\t{cid}\t{smiles}");
    }
    if rereads.len() == molecules.len() && tautomer_key(&combined(rereads), rules) != key {
        counts.record_key_canonical.fetch_add(1, Ordering::Relaxed);
        eprintln!("record_key_canonical\t{cid}\t{smiles}");
    }
    if normals.len() == molecules.len() && tautomer_key(&combined(normals), rules) != key {
        counts.record_key.fetch_add(1, Ordering::Relaxed);
        eprintln!("record_key\t{cid}\t{smiles}");
    }
}

fn main() {
    let mut arguments = std::env::args().skip(1);
    let path = arguments
        .next()
        .expect("usage: pubchem_sweep <path> [--limit N]");
    let mut limit = usize::MAX;
    let mut threads = 0usize;
    let mut max_atoms = 0usize;
    let mut tautomers = true;
    let mut normalize = true;
    let mut ionizable = false;
    let mut parent = false;
    while let Some(option) = arguments.next() {
        let value = arguments.next().expect("each option requires a value");
        match option.as_str() {
            "--limit" => limit = value.parse().expect("--limit takes a number"),
            "--threads" => threads = value.parse().expect("--threads takes a number"),
            "--max-atoms" => max_atoms = value.parse().expect("--max-atoms takes a number"),
            "--tautomers" => {
                tautomers = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => panic!("--tautomers takes on or off"),
                }
            }
            "--normalize" => {
                normalize = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => panic!("--normalize takes on or off"),
                }
            }
            "--ionizable" => {
                ionizable = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => panic!("--ionizable takes on or off"),
                }
            }
            "--parent" => {
                parent = match value.as_str() {
                    "on" => true,
                    "off" => false,
                    _ => panic!("--parent takes on or off"),
                }
            }
            _ => panic!("unknown option: {option}"),
        }
    }
    if threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .expect("the thread pool is built once");
    }

    let options = Options {
        max_atoms,
        tautomers,
        normalize,
        parent,
    };
    let mut rules = TautomerRules::new();
    rules.ionizable_endpoints = ionizable;
    let counts = Counts::default();
    let started = Instant::now();

    let file = File::open(&path).expect("the corpus opens");
    // Safety: the corpus is read-only for the length of the sweep. A file
    // truncated underneath a mapping would fault, which is a worse failure than
    // a short read -- and is why nothing else in the crate maps a file.
    let corpus = unsafe { memmap2::Mmap::map(&file).expect("the corpus maps") };
    let corpus: &[u8] = &corpus;

    // Every record the sweep will look at, as one span of bytes.
    let end_of_work = if limit == usize::MAX {
        corpus.len()
    } else {
        let mut seen = 0;
        let mut at = 0;
        loop {
            match memchr::memchr(b'\n', &corpus[at..]) {
                Some(offset) => {
                    at += offset + 1;
                    seen += 1;
                    if seen >= limit || at >= corpus.len() {
                        break at.min(corpus.len());
                    }
                }
                None => break corpus.len(),
            }
        }
    };
    let work = &corpus[..end_of_work];

    // Spans cut at record boundaries, many per worker. No reader thread, no
    // barrier: a slow record holds up its own span and nothing else. Four per
    // worker left the last forty minutes of a full PubChem run on a handful of
    // threads, because the later records are larger and their spans finish
    // last; small spans let idle workers take the rest of the work.
    let workers = if threads > 0 {
        threads
    } else {
        rayon::current_num_threads()
    };
    let spans = cut_into_spans(work, workers * 64);
    let in_flight = InFlight::new(spans.len());
    let finished = AtomicBool::new(false);

    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut next = REPORT_EVERY;
            while !finished.load(Ordering::Relaxed) {
                std::thread::sleep(Duration::from_millis(200));
                let elapsed = started.elapsed();
                if elapsed < next {
                    continue;
                }
                next = elapsed + REPORT_EVERY;
                let seen = counts.seen.load(Ordering::Relaxed);
                eprintln!(
                    "... {seen} records, {:.0}/s",
                    seen as f64 / elapsed.as_secs_f64()
                );
                let now = elapsed.as_millis() as u64;
                for worker in 0..in_flight.record.len() {
                    let record = in_flight.record[worker].load(Ordering::Relaxed);
                    if record == u64::MAX {
                        continue;
                    }
                    let since =
                        now.saturating_sub(in_flight.started[worker].load(Ordering::Relaxed));
                    if since < TOO_LONG.as_millis() as u64 {
                        continue;
                    }
                    // Say it once per record, not once per look.
                    if in_flight.reported[worker].swap(record, Ordering::Relaxed) == record {
                        continue;
                    }
                    eprintln!("still on record {record} after {} s", since / 1000);
                }
                let _ = std::io::stderr().flush();
            }
        });

        spans.par_iter().enumerate().for_each(|(worker, span)| {
            let local = Counts::default();
            let mut at = 0usize;
            let mut record = span.first_record;
            while at < span.bytes.len() {
                let line = match memchr::memchr(b'\n', &span.bytes[at..]) {
                    Some(offset) => &span.bytes[at..at + offset],
                    None => &span.bytes[at..],
                };
                at += line.len() + 1;
                record += 1;
                if line.is_empty() {
                    continue;
                }
                in_flight.taking(worker, record, started.elapsed());
                let Ok(line) = std::str::from_utf8(line) else {
                    eprintln!("record {record} is not text");
                    continue;
                };
                let mut fields = line.split('\t');
                let (Some(cid), Some(smiles)) = (fields.next(), fields.next()) else {
                    panic!("malformed corpus record {record}");
                };
                check_catching_panics(cid, smiles, &rules, &local, &options);
                if record % 4096 == 0 {
                    counts.merge(&local);
                    local.reset();
                }
            }
            in_flight.record[worker].store(u64::MAX, Ordering::Relaxed);
            counts.merge(&local);
        });

        finished.store(true, Ordering::Relaxed);
    });

    counts.report(started.elapsed().as_secs_f64());
    if [
        &counts.no_answer,
        &counts.formula,
        &counts.reparse,
        &counts.idempotence,
        &counts.canonical_formula,
        &counts.canonical_reparse,
        &counts.canonical_idempotence,
        &counts.canonical_permutation,
        &counts.canonical_kekule,
        &counts.canonical_hydrogens,
        &counts.canonical_semipolar,
        &counts.tautomer_permutation,
        &counts.key_permutation,
        &counts.key_canonical,
        &counts.record_key_permutation,
        &counts.record_key_canonical,
        &counts.record_key,
        &counts.key,
        &counts.panics,
        &counts.oversize,
        &counts.nonconverged,
        &counts.parent_reparse,
        &counts.parent_idempotence,
        &counts.parent_permutation,
        &counts.parent_tautomer,
        &counts.parent_atoms,
    ]
    .iter()
    .any(|count| count.load(Ordering::Relaxed) != 0)
    {
        std::process::exit(1);
    }
}

/// One worker's share of the corpus: a span of whole records, and how many
/// records come before it so that a stall can name the line.
struct Span<'a> {
    bytes: &'a [u8],
    first_record: u64,
}

/// Cuts the corpus into roughly `pieces` spans, each ending on a record
/// boundary.
///
/// The record numbers are what the reporter prints, so they are counted rather
/// than guessed: one pass over the newlines of each cut point, which costs a
/// scan of the file and is what makes a stalled record findable by `sed -n`.
fn cut_into_spans(corpus: &[u8], pieces: usize) -> Vec<Span<'_>> {
    if corpus.is_empty() {
        return Vec::new();
    }
    let pieces = pieces.max(1);
    let stride = corpus.len().div_ceil(pieces);

    let mut cuts = vec![0usize];
    let mut at = stride.min(corpus.len());
    while at < corpus.len() {
        match memchr::memchr(b'\n', &corpus[at..]) {
            Some(offset) => {
                let cut = at + offset + 1;
                if cut >= corpus.len() {
                    break;
                }
                cuts.push(cut);
                at = (cut + stride).min(corpus.len());
            }
            None => break,
        }
    }
    cuts.push(corpus.len());

    // How many records precede each cut, counted in parallel: it is one pass
    // over the bytes and it is what lets the reporter name a line number.
    let counts: Vec<u64> = cuts
        .windows(2)
        .collect::<Vec<_>>()
        .par_iter()
        .map(|window| memchr::memchr_iter(b'\n', &corpus[window[0]..window[1]]).count() as u64)
        .collect();

    let mut before = 0u64;
    let mut spans = Vec::with_capacity(counts.len());
    for (window, records) in cuts.windows(2).zip(&counts) {
        spans.push(Span {
            bytes: &corpus[window[0]..window[1]],
            first_record: before,
        });
        before += records;
    }
    spans
}

// Isolate a bad record while preserving its identity. The default panic hook
// still prints the cause; a nonzero exit status makes failures machine-visible.
fn check_catching_panics(
    cid: &str,
    smiles: &str,
    rules: &TautomerRules,
    counts: &Counts,
    options: &Options,
) {
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        check(cid, smiles, rules, counts, options);
    }))
    .is_err()
    {
        counts.panics.fetch_add(1, Ordering::Relaxed);
        eprintln!("panic\t{cid}\t{smiles}");
    }
}
