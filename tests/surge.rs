// SPDX-License-Identifier: Apache-2.0
//! Tests of the surge port. The oracle test compares against the C surge 2.0
//! executable named by SURGE_REFERENCE and is skipped when that is unset.
#![cfg(feature = "surge")]

use canonaut::structs::{CanonautManager, DenseGraph};
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use oxidane::molecular_formula::MolecularFormula;
use oxidane::prelude::*;
use oxidane::surge::{
    AromaticDedup, ElementDefinition, IsomerError, IsomerGenerator, IsomerOptions,
};
use std::collections::BTreeSet;
use std::ops::ControlFlow;
use std::process::Command;

fn smiles(formula: &str, options: &IsomerOptions) -> Vec<String> {
    let mut out = Vec::new();
    let stats = IsomerGenerator::from_surge_formula(formula, options)
        .unwrap()
        .generate(|m| {
            out.push(m.smiles());
            ControlFlow::Continue(())
        })
        .unwrap();
    assert!(stats.completed);
    assert_eq!(stats.molecules as usize, out.len());
    out
}

#[test]
fn known_isomer_counts() {
    // C surge 2.0 output; C6H6 and C7H8 are classical enumeration results.
    for (formula, count) in [
        ("CH4", 1),
        ("C2H6O", 2),
        ("C4H10", 2),
        ("C4H6", 9),
        ("C6H6", 217),
        ("C7H8", 1031),
        ("C5H8O", 205),
        ("C3H7NO2", 391),
    ] {
        let stats = IsomerGenerator::from_surge_formula(formula, &IsomerOptions::default())
            .unwrap()
            .count()
            .unwrap();
        assert_eq!(stats.molecules, count, "{formula}");
    }
}

/// A canonical form that tells Kekulé structures apart: atoms coloured by
/// element and hydrogen count, each bond a vertex coloured by its order.
fn kekule_key(m: &oxidane::surge::Isomer<'_>) -> (Vec<u32>, Vec<usize>) {
    let bonds: Vec<_> = m.bonds().collect();
    let n = m.atom_count() + bonds.len();
    let mut graph = DenseGraph::new(n);
    let mut colors = Vec::with_capacity(n);
    for i in 0..m.atom_count() {
        let name = m.element(i).name.as_bytes();
        colors.push(
            ((name[0] as u32) << 16 | (*name.get(1).unwrap_or(&0) as u32) << 8)
                + m.hydrogens(i) as u32,
        );
    }
    for (k, &(x, y, order)) in bonds.iter().enumerate() {
        let v = m.atom_count() + k;
        graph.add_edge(x, v);
        graph.add_edge(y, v);
        colors.push(order as u32);
    }
    let mut manager = CanonautManager::new(n).with_canonization();
    manager.canonize_graph_with_colors(&graph, &colors);
    let relabelled = manager
        .labeling()
        .iter()
        .map(|&v| colors[v as usize])
        .collect();
    (relabelled, manager.canonical_graph.clone())
}

/// Every output parses, has the requested formula, and is a distinct
/// molecule; this checks the port independently of the C program.
#[test]
fn outputs_are_valid_distinct_and_have_the_formula() {
    for formula in ["C5H8O", "C4H4N2O", "C3H5Cl", "C3H6S", "C6H6", "C4H5NO"] {
        let expected: MolecularFormula = formula.parse().unwrap();
        let mut keys = BTreeSet::new();
        let stats = IsomerGenerator::from_surge_formula(formula, &IsomerOptions::default())
            .unwrap()
            .generate(|m| {
                let s = m.smiles();
                let parsed =
                    MolecularGraph::from_smiles(&s).unwrap_or_else(|e| panic!("{s}: {e:?}"));
                assert_eq!(parsed.len(), 1, "{s}");
                assert_eq!(parsed[0].molecular_formula(), expected, "{s}");
                assert!(keys.insert(kekule_key(m)), "duplicate {s}");
                ControlFlow::Continue(())
            })
            .unwrap();
        assert_eq!(keys.len() as u64, stats.molecules);
    }
}

#[test]
fn restrictions_are_subsets() {
    let all: BTreeSet<_> = smiles("C6H8", &IsomerOptions::default())
        .into_iter()
        .collect();
    for options in [
        IsomerOptions {
            no_triple_bonds: true,
            ..Default::default()
        },
        IsomerOptions {
            three_cycles: Some((0, Some(0))),
            ..Default::default()
        },
        IsomerOptions {
            four_cycles: Some((0, Some(1))),
            ..Default::default()
        },
        IsomerOptions {
            even_cycles_only: true,
            ..Default::default()
        },
        IsomerOptions {
            forbidden: (1..=9).collect(),
            ..Default::default()
        },
    ] {
        let some: BTreeSet<_> = smiles("C6H8", &options).into_iter().collect();
        assert!(
            some.len() < all.len() && some.is_subset(&all),
            "{options:?}"
        );
    }
    let none = IsomerOptions {
        no_triple_bonds: true,
        ..Default::default()
    };
    assert!(smiles("C4H6", &none).iter().all(|s| !s.contains('#')));
}

#[test]
fn early_stop_formats_and_errors() {
    let mut seen = 0;
    let stats = IsomerGenerator::from_surge_formula("C8H18", &IsomerOptions::default())
        .unwrap()
        .generate(|_| {
            seen += 1;
            if seen == 3 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert!(!stats.completed);
    assert_eq!(seen, 3);

    let mut records = Vec::new();
    IsomerGenerator::from_surge_formula("C2H6O", &IsomerOptions::default())
        .unwrap()
        .generate(|m| {
            let mut a = Vec::new();
            m.write_alphabetic(&mut a);
            let mut sdf = Vec::new();
            m.write_sdf(&mut sdf);
            records.push((
                String::from_utf8(a).unwrap(),
                String::from_utf8(sdf).unwrap(),
                m.bonds().count(),
            ));
            ControlFlow::Continue(())
        })
        .unwrap();
    assert_eq!(records[0].0, "3 2 C2OH6 0-2 0-1");
    assert!(records[0].1.ends_with("M  END\n$$$$\n"));
    assert_eq!(records[0].2, 2);

    let opts = IsomerOptions::default();
    assert!(matches!(
        IsomerGenerator::from_surge_formula("C2Xy", &opts),
        Err(IsomerError::UnknownElement(_))
    ));
    assert!(matches!(
        IsomerGenerator::from_surge_formula("CH3", &opts),
        Err(IsomerError::ImpossibleParity)
    ));
    assert!(matches!(
        IsomerGenerator::from_surge_formula("CH6", &opts),
        Err(IsomerError::NegativeDbe)
    ));
    assert!(matches!(
        IsomerGenerator::from_surge_formula("H2", &opts),
        Err(IsomerError::OnlyHydrogen)
    ));
    // C surge 2.0: -P C6H6 gives 216 of 217 (only the K3,3 skeleton
    // fails); -P C10H8 gives 444 745 of 488 125.
    let planar = IsomerOptions {
        planar: true,
        ..Default::default()
    };
    let count = |f: &str| {
        IsomerGenerator::from_surge_formula(f, &planar)
            .unwrap()
            .count()
            .unwrap()
            .molecules
    };
    assert_eq!(count("C6H6"), 216);
    assert_eq!(count("C10H8"), 444_745);

    let (def, rest) = ElementDefinition::parse_prefix("XxSi43,rest").unwrap();
    assert_eq!(
        (
            def.input_name.as_str(),
            def.name.as_deref(),
            def.valence,
            def.max_coordination,
            rest
        ),
        ("Xx", Some("Si"), 4, Some(3), ",rest")
    );
    let custom = IsomerOptions {
        extra_elements: vec![def],
        ..Default::default()
    };
    // C surge: -EXxSi43 CXxH4 gives one molecule.
    assert_eq!(
        IsomerGenerator::from_surge_formula("CXxH4", &custom)
            .unwrap()
            .count()
            .unwrap()
            .molecules,
        1
    );
}

/// Byte-for-byte comparison with C surge. With `-t0`, `-f0` and `-b`, C surge
/// builds those graph classes with separate generators, so the order differs
/// and only the output sets are compared.
#[test]
fn matches_c_surge() {
    let Some(reference) = std::env::var_os("SURGE_REFERENCE") else {
        eprintln!("SURGE_REFERENCE unset; skipping the C comparison");
        return;
    };
    let ours = env!("CARGO_BIN_EXE_surge");
    let formulas = [
        "C6H6", "C7H8", "C5H8O", "C3H7NO2", "C4H4N2O", "C5H5N", "C6H5Cl", "C2H4O2S", "C3H9P",
        "CH3NxO2", "C2H6SxO", "C2H6SyO2", "C4H11Si", "C3H9B", "C6H10O", "C10H8", "C8H8", "C2N2",
    ];
    let options = [
        "",
        "-T",
        "-t1",
        "-t0:2",
        "-f1",
        "-p1",
        "-h1:2",
        "-C1",
        "-B1",
        "-B2",
        "-B3",
        "-B4",
        "-B5",
        "-B6",
        "-B7",
        "-B8",
        "-B9",
        "-B1,2,3,4,5,6,7,8,9",
        "-R",
        "-R -B1,2",
        "-d3",
        "-c3",
        "-e7:9",
        "-EXx3 -B1",
        "-t0",
        "-f0",
        "-b",
        "-t0 -f0 -B9",
        "-P",
        "-P -B1,2,3",
        "-P -T -R",
    ];
    // Standard output and the >Z counts, or None if the program refused.
    let run = |program: &std::ffi::OsStr, args: &[&str]| {
        let out = Command::new(program).args(args).output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        let z = stderr
            .lines()
            .find(|l| l.starts_with(">Z"))?
            .split(" in ")
            .next()?
            .to_string();
        out.status.success().then_some((out.stdout, z))
    };
    for formula in formulas {
        for opt in options {
            let restricted = opt.contains("-t0") || opt.contains("-f0") || opt.contains("-b");
            for format in ["-S", "-A", "-F"] {
                let mut args: Vec<&str> = vec![format];
                args.extend(opt.split_whitespace());
                args.push(formula);
                let (ours, theirs) = (run(ours.as_ref(), &args), run(&reference, &args));
                assert_eq!(ours.is_some(), theirs.is_some(), "{args:?}");
                let (Some((a, za)), Some((b, zb))) = (ours, theirs) else {
                    continue;
                };
                assert_eq!(za, zb, "{args:?}");
                if restricted {
                    let sorted = |v: &[u8]| {
                        let mut l: Vec<_> = v.split(|&c| c == b'\n').collect();
                        l.sort();
                        l.into_iter().map(|s| s.to_vec()).collect::<Vec<_>>()
                    };
                    if format == "-S" {
                        assert_eq!(sorted(&a), sorted(&b), "{args:?}");
                    }
                } else {
                    assert!(a == b, "output differs: {args:?}");
                }
            }
        }
    }
}

#[test]
fn molecular_formula_methods() {
    let benzene: MolecularFormula = "C6H6".parse().unwrap();
    assert_eq!(benzene.isomer_count().unwrap(), 217);
    let options = IsomerOptions {
        three_cycles: Some((0, Some(0))),
        ..Default::default()
    };
    assert_eq!(benzene.isomer_count_with(&options).unwrap(), 68);

    // The formula route and surge's own syntax agree.
    for text in ["C5H8O", "C3H7NO2", "C2H4O2S", "C6H5Cl", "C3H9B"] {
        let formula: MolecularFormula = text.parse().unwrap();
        let direct = IsomerGenerator::from_surge_formula(text, &IsomerOptions::default())
            .unwrap()
            .count()
            .unwrap()
            .molecules;
        assert_eq!(formula.isomer_count().unwrap(), direct, "{text}");
    }

    let butyne: MolecularFormula = "C4H6".parse().unwrap();
    let molecules = butyne.isomers().unwrap();
    assert_eq!(molecules.len(), 9);
    assert!(molecules.iter().all(|m| m.molecular_formula() == butyne));
    let no_triples = IsomerOptions {
        no_triple_bonds: true,
        ..Default::default()
    };
    assert_eq!(butyne.isomers_with(&no_triples).unwrap().len(), 7);

    let mut seen = 0;
    let stats = butyne
        .for_each_isomer(|_| {
            seen += 1;
            if seen == 2 {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .unwrap();
    assert!(!stats.completed);
    let stats = butyne
        .for_each_isomer_with(&no_triples, |_| ControlFlow::Continue(()))
        .unwrap();
    assert_eq!(stats.molecules, 7);

    // Elements surge has no entry for are refused; -E definitions under the
    // element's symbol make them usable.
    let selenide: MolecularFormula = "C2H6Se".parse().unwrap();
    assert!(matches!(
        selenide.isomer_count(),
        Err(IsomerError::UnknownElement(_))
    ));
    let (se, _) = ElementDefinition::parse_prefix("Se2").unwrap();
    let with_se = IsomerOptions {
        extra_elements: vec![se],
        ..Default::default()
    };
    assert_eq!(selenide.isomer_count_with(&with_se).unwrap(), 2);
}

/// Parallel output is the sequential output, in order, for any thread count.
#[test]
fn parallel_output_matches_sequential() {
    let cases: [(&str, IsomerOptions); 7] = [
        ("C7H8O", IsomerOptions::default()),
        (
            "C6H6N2",
            IsomerOptions {
                forbidden: (1..=9).collect(),
                ..Default::default()
            },
        ),
        (
            "C8H8",
            IsomerOptions {
                aromatic_dedup: AromaticDedup::CarbonRings,
                ..Default::default()
            },
        ),
        (
            "C7H5NO",
            IsomerOptions {
                aromatic_dedup: AromaticDedup::Perceived,
                ..Default::default()
            },
        ),
        (
            "C8H10",
            IsomerOptions {
                planar: true,
                ..Default::default()
            },
        ),
        (
            "C6H5ClO",
            IsomerOptions {
                three_cycles: Some((0, Some(0))),
                ..Default::default()
            },
        ),
        ("C2H6", IsomerOptions::default()),
    ];
    for (formula, options) in &cases {
        let mut sequential = Vec::new();
        let expected = IsomerGenerator::from_surge_formula(formula, options)
            .unwrap()
            .generate(|m| {
                m.write_smiles(&mut sequential);
                sequential.push(b'\n');
                ControlFlow::Continue(())
            })
            .unwrap();
        for threads in [1, 2, 3, 8, 0] {
            let mut parallel = Vec::new();
            let stats = IsomerGenerator::from_surge_formula(formula, options)
                .unwrap()
                .generate_parallel(
                    threads,
                    |m, batch: &mut Vec<u8>| {
                        m.write_smiles(batch);
                        batch.push(b'\n');
                    },
                    |batch| {
                        parallel.extend_from_slice(&batch);
                        ControlFlow::Continue(())
                    },
                )
                .unwrap();
            assert!(parallel == sequential, "{formula} with {threads} threads");
            assert_eq!(stats, expected, "{formula} with {threads} threads");
        }
    }
}

#[test]
fn parallel_early_stop_and_formula_threads() {
    // Stop after the first batch: what was consumed is a prefix of the output.
    let mut all = Vec::new();
    IsomerGenerator::from_surge_formula("C7H10O", &IsomerOptions::default())
        .unwrap()
        .generate(|m| {
            all.push(m.smiles());
            ControlFlow::Continue(())
        })
        .unwrap();
    let mut prefix = Vec::new();
    let stats = IsomerGenerator::from_surge_formula("C7H10O", &IsomerOptions::default())
        .unwrap()
        .generate_parallel(
            4,
            |m, batch: &mut Vec<String>| batch.push(m.smiles()),
            |batch| {
                prefix.extend(batch);
                if prefix.len() > 100 {
                    ControlFlow::Break(())
                } else {
                    ControlFlow::Continue(())
                }
            },
        )
        .unwrap();
    assert!(!stats.completed);
    assert!(prefix.len() > 100 && prefix.len() < all.len());
    assert_eq!(&all[..prefix.len()], &prefix[..]);
    assert_eq!(stats.molecules as usize, prefix.len());

    let formula: MolecularFormula = "C6H6O".parse().unwrap();
    let threaded = IsomerOptions {
        threads: 4,
        ..Default::default()
    };
    assert_eq!(
        formula.isomer_count_with(&threaded).unwrap(),
        formula.isomer_count().unwrap()
    );
    let a: Vec<_> = formula
        .isomers()
        .unwrap()
        .iter()
        .map(|m| m.to_smiles())
        .collect();
    let b: Vec<_> = formula
        .isomers_with(&threaded)
        .unwrap()
        .iter()
        .map(|m| m.to_smiles())
        .collect();
    assert_eq!(a, b);
    assert_eq!(
        IsomerGenerator::from_surge_formula("C9H12", &IsomerOptions::default())
            .unwrap()
            .count_parallel(0)
            .unwrap()
            .molecules,
        IsomerGenerator::from_surge_formula("C9H12", &IsomerOptions::default())
            .unwrap()
            .count()
            .unwrap()
            .molecules
    );
}

fn canonical_set(formula: &str, options: &IsomerOptions) -> (usize, BTreeSet<String>) {
    let mut count = 0;
    let mut set = BTreeSet::new();
    IsomerGenerator::from_surge_formula(formula, options)
        .unwrap()
        .generate(|m| {
            count += 1;
            set.insert(canonicalize_and_sort_smiles(&m.smiles(), false).unwrap());
            ControlFlow::Continue(())
        })
        .unwrap();
    (count, set)
}

#[test]
fn perceived_dedup_keeps_one_per_canonical_smiles() {
    // Heteroaromatic rings, exocyclic double bonds and fused rings, which
    // surge's carbon-ring test does not merge.
    let perceived = IsomerOptions {
        aromatic_dedup: AromaticDedup::Perceived,
        ..Default::default()
    };
    let carbon = IsomerOptions {
        aromatic_dedup: AromaticDedup::CarbonRings,
        ..Default::default()
    };
    for formula in [
        "C6H6", "C8H8", "C4H4N2", "C4H4N2O", "C7H6O", "C6H4O2", "C5H5NO", "C6H5NS",
    ] {
        let (_, all) = canonical_set(formula, &IsomerOptions::default());
        let (count, kept) = canonical_set(formula, &perceived);
        assert_eq!(
            count,
            kept.len(),
            "{formula}: two kept molecules share a canonical SMILES"
        );
        assert_eq!(kept, all, "{formula}: a canonical SMILES was lost");
        let (carbon_count, carbon_kept) = canonical_set(formula, &carbon);
        assert_eq!(carbon_kept, all, "{formula}");
        assert!(count <= carbon_count, "{formula}");
    }
    // Pyridazine's two Kekule structures are one molecule, and so are those of
    // five fused bicycles with an aromatic perimeter, whose shared bond
    // alternates with the ring (CN1C2=CN=C12 and CN1C=2C=NC12).
    let (count, _) = canonical_set("C4H4N2", &perceived);
    assert_eq!(count, 999);
    assert_eq!(canonical_set("C4H4N2", &carbon).0, 1005);
}
