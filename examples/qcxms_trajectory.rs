//! Perceive one QCxMS collision-induced dissociation run, following the
//! charge from frame to frame.
//!
//! Usage: qcxms_trajectory RUN_DIR [OUT_DIR]
//!
//! A QCxMS CID run directory holds, in time order, the heating MD
//! `MDtrj.<run>.0.1`, then for each collision `k` the collision MD `CID<k>.xyz`
//! (the last two atoms are the N2 collision gas) followed by the mean free path
//! MDs `MDtrj.<run>.<k>.<m>`. After each of these segments `qcxms.out` gives a
//! fragment assignment of the atoms and, when there is more than one fragment,
//! the charge of each. The charged fragment is what the next segment continues
//! with, its atoms in their previous order.
//!
//! Every frame is perceived with oxidane's `LewisTracker`: bonds with hysteresis,
//! then bond orders, charges and unpaired electrons, the previous frame's
//! structure breaking ties. Once a segment's fragments are apart, each carries
//! the charge QCxMS assigned it; while they are bonded, only the total is fixed.
//!
//! Writes OUT_DIR/changes.tsv (every change of the canonical SMILES:
//! segment, frame, SMILES, unpaired electrons, charged atoms) and prints a summary.
use oxidane::graph_algorithms::mol_canonization::canonize_mol;
use oxidane::molecule::lewis::{ChargeSpec, LewisTracker};
use oxidane::prelude::*;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

struct Assignment {
    fragment_of: Vec<u8>,
    charges: Vec<(u8, f64)>,
}

/// The fragment assignments and fragment charges of `qcxms.out`, in order.
fn assignments(out: &str) -> Vec<Assignment> {
    let mut list: Vec<Assignment> = Vec::new();
    for line in out.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("fragment assigment list:") {
            list.push(Assignment {
                fragment_of: rest.trim().bytes().map(|b| b - b'0').collect(),
                charges: Vec::new(),
            });
        } else if let Some(rest) = line.strip_prefix("- Fragment #")
            && let Some(last) = list.last_mut()
        {
            let mut parts = rest.split_whitespace();
            if let (Some(f), Some(q)) = (parts.next(), parts.next())
                && let (Ok(f), Ok(q)) = (f.parse::<u8>(), q.parse::<f64>())
            {
                last.charges.push((f, q));
            }
        }
    }
    list
}

/// Segment files in time order.
fn segments(dir: &Path) -> Vec<(PathBuf, bool)> {
    let mut mds: Vec<(usize, usize, PathBuf)> = Vec::new();
    let mut run = String::new();
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if let Some(rest) = name.strip_prefix("MDtrj.") {
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() == 3
                && let (Ok(k), Ok(m)) = (parts[1].parse(), parts[2].parse())
            {
                run = parts[0].to_string();
                mds.push((k, m, entry.path()));
            }
        }
    }
    let _ = run;
    mds.sort();
    let mut out = Vec::new();
    let collisions = (1..)
        .take_while(|k| dir.join(format!("CID{k}.xyz")).exists())
        .count();
    for k in 0..=collisions {
        if k > 0 {
            out.push((dir.join(format!("CID{k}.xyz")), true));
        }
        for (kk, _, path) in &mds {
            if *kk == k {
                out.push((path.clone(), false));
            }
        }
    }
    out
}

/// Frames of a multi-frame XYZ file: elements and positions.
fn frames(path: &Path) -> Vec<(Vec<u8>, Vec<[f64; 3]>)> {
    let text = std::fs::read_to_string(path).unwrap();
    let mut lines = text.lines();
    let mut out = Vec::new();
    while let Some(first) = lines.next() {
        let Ok(n) = first.trim().parse::<usize>() else {
            break;
        };
        lines.next();
        let mut z = Vec::with_capacity(n);
        let mut p = Vec::with_capacity(n);
        for _ in 0..n {
            let line = lines.next().unwrap();
            let f: Vec<&str> = line.split_whitespace().collect();
            let atom = Atom::from_xyz_line(line).expect("xyz atom");
            z.push(atom.atomic_number);
            let num = |s: &str| s.replace(['D', 'd'], "E").parse::<f64>().unwrap();
            p.push([num(f[1]), num(f[2]), num(f[3])]);
        }
        out.push((z, p));
    }
    out
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let dir = PathBuf::from(&args[1]);
    let out_dir = args.get(2).map(PathBuf::from);
    let log = std::fs::read_to_string(dir.join("qcxms.out"))?;
    let assignments = assignments(&log);
    let segments = segments(&dir);
    let mut tracker = LewisTracker::default();
    let mut table = String::from("segment\tframe\tfile\tsmiles\tunpaired\tcharged_atoms\n");
    let mut previous = String::new();
    let (mut changes, mut frames_total, mut failures) = (0, 0, 0);
    let mut carried: Option<Vec<u8>> = None;
    for (s, (path, collision)) in segments.iter().enumerate() {
        let assignment = assignments.get(s);
        let all = frames(path);
        let Some((z0, _)) = all.first() else { continue };
        let keep = if *collision { z0.len() - 2 } else { z0.len() };
        // Continue from the carried fragment if the elements line up.
        if carried.as_deref() != Some(&z0[..keep]) && carried.is_some() {
            tracker = LewisTracker::default();
        }
        // Fragment groups with integer charges: the largest statistical
        // charge gets the unit when QCxMS splits it.
        let groups: Option<Vec<(Vec<usize>, i32)>> = assignment
            .filter(|a| a.fragment_of.len() == keep && a.charges.len() > 1)
            .map(|a| {
                let best = a
                    .charges
                    .iter()
                    .max_by(|x, y| x.1.total_cmp(&y.1))
                    .map(|c| c.0)
                    .unwrap_or(1);
                let mut ids: Vec<u8> = a.fragment_of.clone();
                ids.sort_unstable();
                ids.dedup();
                ids.into_iter()
                    .map(|f| {
                        let atoms: Vec<usize> =
                            (0..keep).filter(|&i| a.fragment_of[i] == f).collect();
                        (atoms, i32::from(f == best))
                    })
                    .collect()
            });
        for (f, (z, p)) in all.iter().enumerate() {
            frames_total += 1;
            let (z, p) = (&z[..keep], &p[..keep]);
            // Groups only once no bond joins two fragments.
            let spec = match &groups {
                Some(groups) => {
                    let bonds = tracker.next_bonds(z, p);
                    let frag = |i: usize| groups.iter().position(|(atoms, _)| atoms.contains(&i));
                    if bonds.iter().any(|&(a, b)| frag(a) != frag(b)) {
                        ChargeSpec::Total(1)
                    } else {
                        ChargeSpec::Groups(groups.clone())
                    }
                }
                None => ChargeSpec::Total(1),
            };
            // A frame QCxMS's split cannot explain (a bond still joins its
            // fragments by the tracker's count) falls back to the total.
            let started = std::time::Instant::now();
            if std::env::var("QCX_TRACE").is_ok() {
                eprintln!("start {path:?} frame {f}");
            }
            // QCX_INDEPENDENT=1: every frame on its own, no hysteresis, no
            // previous structure, total charge only -- the comparison.
            if std::env::var("QCX_INDEPENDENT").is_ok() {
                tracker = LewisTracker::default();
                tracker.keep = tracker.form;
                tracker.persistence = 1;
            }
            let spec = if std::env::var("QCX_INDEPENDENT").is_ok() {
                ChargeSpec::Total(1)
            } else {
                spec
            };
            let result = tracker
                .perceive(z, p, &spec)
                .or_else(|_| tracker.perceive(z, p, &ChargeSpec::Total(1)));
            if started.elapsed().as_secs_f64() > 0.5 {
                eprintln!(
                    "slow {:.1}s {path:?} frame {f} {:?} {}",
                    started.elapsed().as_secs_f64(),
                    spec,
                    result
                        .as_ref()
                        .map(|g| canonize_mol(g).to_smiles())
                        .unwrap_or_default()
                );
            }
            match result {
                Ok(g) => {
                    let smiles = canonize_mol(&g).to_smiles();
                    if smiles != previous {
                        changes += 1;
                        let unpaired: u32 = g.radical_states().iter().map(|&r| u32::from(r)).sum();
                        let charged = g.charges().iter().filter(|&&c| c != 0).count();
                        let file = path.file_name().unwrap().to_string_lossy();
                        writeln!(table, "{s}\t{f}\t{file}\t{smiles}\t{unpaired}\t{charged}")?;
                        previous = smiles;
                    }
                }
                Err(e) => {
                    failures += 1;
                    eprintln!("{path:?} frame {f}: {e:?}");
                }
            }
        }
        // The next segment continues with the charged fragment.
        if let Some(a) = assignment.filter(|a| a.fragment_of.len() == keep && a.charges.len() > 1) {
            let charged = a
                .charges
                .iter()
                .max_by(|x, y| x.1.total_cmp(&y.1))
                .map(|c| c.0)
                .unwrap_or(1);
            let kept: Vec<usize> = (0..keep).filter(|&i| a.fragment_of[i] == charged).collect();
            carried = Some(kept.iter().map(|&i| z0[i]).collect());
            tracker.restrict(&kept);
        } else {
            carried = Some(z0[..keep].to_vec());
        }
    }
    if let Some(out) = out_dir {
        std::fs::create_dir_all(&out)?;
        std::fs::write(out.join("changes.tsv"), &table)?;
    }
    println!(
        "{}\tsegments {}\tframes {frames_total}\tchanges {changes}\tfailures {failures}",
        dir.display(),
        segments.len()
    );
    Ok(())
}
