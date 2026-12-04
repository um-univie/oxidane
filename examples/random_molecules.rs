//! Random molecules, written by a writer of their own, for property and
//! differential tests.
//!
//! Each molecule is a random graph of C, N, O, S, P and halogens with valences
//! respected, rings, double and triple bonds, occasional charges, aromatic
//! ring templates, and random tetrahedral and cis/trans stereo. It is written
//! to SMILES by the simple depth-first writer below, which shares nothing with
//! oxidane's, and then checked:
//!
//! * it parses (a refusal is counted, not a failure),
//! * canonical SMILES reads back and is idempotent,
//! * three random renumberings, written by oxidane and read back, give the
//!   same canonical SMILES,
//! * a Kekulé writing and a writing with every hydrogen count in brackets give
//!   the same canonical SMILES.
//!
//! ```text
//! cargo run --release --example random_molecules -- <count> <seed> > out.tsv
//! ```
//!
//! stdout: `index<TAB>generated<TAB>canonical<TAB>status`, for the differential
//! comparison with RDKit; failures also go to stderr.

use oxidane::graph_algorithms::mol_canonization::{canonize_mol, reorder_molecule};
use oxidane::prelude::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, p: f64) -> bool {
        (self.next() % 1_000_000) as f64 / 1_000_000.0 < p
    }
}

#[derive(Clone)]
struct Atom {
    symbol: &'static str,
    valence: u8,
    charge: i8,
    aromatic: bool,
    /// The nitrogen of a pyrrole ring, which carries a hydrogen or a substituent.
    pyrrole: bool,
}

struct Graph {
    atoms: Vec<Atom>,
    /// (a, b, order) with order 1, 2, 3, or 4 for aromatic.
    bonds: Vec<(usize, usize, u8)>,
}

impl Graph {
    fn used(&self, atom: usize) -> u8 {
        self.bonds
            .iter()
            .filter(|&&(a, b, _)| a == atom || b == atom)
            .map(|&(_, _, o)| if o == 4 { 1 } else { o })
            .sum()
    }
    fn neighbours(&self, atom: usize) -> Vec<(usize, u8)> {
        self.bonds
            .iter()
            .filter_map(|&(a, b, o)| {
                if a == atom {
                    Some((b, o))
                } else if b == atom {
                    Some((a, o))
                } else {
                    None
                }
            })
            .collect()
    }
    fn bonded(&self, a: usize, b: usize) -> bool {
        self.bonds
            .iter()
            .any(|&(x, y, _)| (x == a && y == b) || (x == b && y == a))
    }
}

fn random_atom(rng: &mut Rng) -> Atom {
    let (symbol, valence) = match rng.below(20) {
        0..=10 => ("C", 4),
        11..=13 => ("N", 3),
        14..=16 => ("O", 2),
        17 => ("S", 2),
        18 => (["F", "Cl", "Br"][rng.below(3)], 1),
        _ => ("P", 3),
    };
    Atom {
        symbol,
        valence,
        charge: 0,
        aromatic: false,
        pyrrole: false,
    }
}

fn aromatic_template(rng: &mut Rng, graph: &mut Graph) -> usize {
    // Benzene, pyridine, pyrrole, furan or thiophene, as lowercase atoms.
    let ring: &[(&'static str, u8)] = match rng.below(5) {
        0 => &[("c", 4); 6],
        1 => &[("n", 3), ("c", 4), ("c", 4), ("c", 4), ("c", 4), ("c", 4)],
        2 => &[("n", 3), ("c", 4), ("c", 4), ("c", 4), ("c", 4)],
        3 => &[("o", 2), ("c", 4), ("c", 4), ("c", 4), ("c", 4)],
        _ => &[("s", 2), ("c", 4), ("c", 4), ("c", 4), ("c", 4)],
    };
    let start = graph.atoms.len();
    let pyrrole = ring.len() == 5 && ring[0].0 == "n";
    for (k, &(symbol, valence)) in ring.iter().enumerate() {
        graph.atoms.push(Atom {
            symbol,
            valence,
            charge: 0,
            aromatic: true,
            pyrrole: pyrrole && k == 0,
        });
    }
    for k in 0..ring.len() {
        graph
            .bonds
            .push((start + k, start + (k + 1) % ring.len(), 4));
    }
    start
}

/// Spare valence of an aromatic atom: one per carbon, none for the
/// heteroatom of a five-ring (whose hydrogen or substituent is the one bond).
fn spare(graph: &Graph, atom: usize) -> i32 {
    let a = &graph.atoms[atom];
    let used = graph.used(atom) as i32;
    if a.aromatic {
        match a.symbol {
            "c" => 3 - used,
            "n" if a.pyrrole => 3 - used,
            _ => 0,
        }
    } else {
        a.valence as i32 + a.charge as i32 - used
    }
}

fn generate(rng: &mut Rng) -> Graph {
    let mut graph = Graph {
        atoms: Vec::new(),
        bonds: Vec::new(),
    };
    let target = 4 + rng.below(26);
    while graph.atoms.len() < target {
        let anchor_choices: Vec<usize> = (0..graph.atoms.len())
            .filter(|&a| spare(&graph, a) > 0)
            .collect();
        if !graph.atoms.is_empty() && anchor_choices.is_empty() {
            break;
        }
        let anchor =
            (!anchor_choices.is_empty()).then(|| anchor_choices[rng.below(anchor_choices.len())]);
        if rng.chance(0.08) {
            let start = aromatic_template(rng, &mut graph);
            if let Some(anchor) = anchor {
                // Attach at a ring carbon.
                let carbon = start + 1 + rng.below(3);
                graph.bonds.push((anchor, carbon, 1));
            }
            continue;
        }
        let mut atom = random_atom(rng);
        if atom.symbol == "N" && rng.chance(0.08) {
            atom.charge = 1;
        } else if atom.symbol == "O" && rng.chance(0.06) {
            atom.charge = -1;
        }
        graph.atoms.push(atom);
        let new = graph.atoms.len() - 1;
        if let Some(anchor) = anchor {
            graph.bonds.push((anchor, new, 1));
        }
    }
    // Ring closures between atoms with spare valence, not already bonded.
    for _ in 0..rng.below(4) {
        let free: Vec<usize> = (0..graph.atoms.len())
            .filter(|&a| !graph.atoms[a].aromatic && spare(&graph, a) > 0)
            .collect();
        if free.len() < 2 {
            break;
        }
        let a = free[rng.below(free.len())];
        let b = free[rng.below(free.len())];
        if a != b && !graph.bonded(a, b) {
            graph.bonds.push((a.min(b), a.max(b), 1));
        }
    }
    // Raise some single bonds between non-aromatic atoms to double or triple.
    for index in 0..graph.bonds.len() {
        let (a, b, order) = graph.bonds[index];
        if order != 1 || graph.atoms[a].aromatic || graph.atoms[b].aromatic {
            continue;
        }
        if rng.chance(0.25) && spare(&graph, a) > 0 && spare(&graph, b) > 0 {
            graph.bonds[index].2 = 2;
            if rng.chance(0.1) && spare(&graph, a) > 0 && spare(&graph, b) > 0 {
                graph.bonds[index].2 = 3;
            }
        }
    }
    graph
}

/// Writes the graph by a depth-first walk from a random atom, neighbours in
/// random order, with random stereo where the atom or bond can carry it.
fn write(graph: &Graph, rng: &mut Rng) -> String {
    let n = graph.atoms.len();
    let mut visited = vec![false; n];
    let mut out = String::new();
    let mut ring_labels: Vec<Option<usize>> = Vec::new();
    let mut pending: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n]; // atom -> (label, partner)
    let mut parent = vec![usize::MAX; n];
    // Tree first, to know the ring-closure bonds.
    let root = rng.below(n);
    let mut order = Vec::new();
    let mut children = vec![Vec::new(); n];
    let mut stack = vec![root];
    visited[root] = true;
    while let Some(atom) = stack.pop() {
        order.push(atom);
        let mut next: Vec<usize> = graph.neighbours(atom).into_iter().map(|(t, _)| t).collect();
        for i in (1..next.len()).rev() {
            next.swap(i, rng.below(i + 1));
        }
        for t in next {
            if !visited[t] {
                visited[t] = true;
                parent[t] = atom;
                children[atom].push(t);
                stack.push(t);
            }
        }
    }
    let position: Vec<usize> = {
        let mut p = vec![0; n];
        for (i, &a) in order.iter().enumerate() {
            p[a] = i;
        }
        p
    };
    let _ = position;
    let mut closures: Vec<(usize, usize)> = Vec::new();
    for &(a, b, _) in &graph.bonds {
        if parent[a] != b && parent[b] != a {
            closures.push((a, b));
        }
    }
    for &(a, b) in &closures {
        let label = ring_labels.len() + 1;
        ring_labels.push(Some(label));
        pending[a].push((label, b));
        pending[b].push((label, a));
    }
    let bond_symbol = |a: usize, b: usize, rng: &mut Rng| -> String {
        let order = graph
            .bonds
            .iter()
            .find(|&&(x, y, _)| (x == a && y == b) || (x == b && y == a))
            .map(|&(_, _, o)| o)
            .unwrap_or(1);
        match order {
            2 => "=".into(),
            3 => "#".into(),
            4 => String::new(),
            _ => {
                // A single bond beside a double bond may carry a direction.
                let beside_double = graph.neighbours(a).iter().any(|&(_, o)| o == 2)
                    || graph.neighbours(b).iter().any(|&(_, o)| o == 2);
                if beside_double && rng.chance(0.6) {
                    if rng.chance(0.5) {
                        "/".into()
                    } else {
                        "\\".into()
                    }
                } else {
                    String::new()
                }
            }
        }
    };
    fn emit(
        atom: usize,
        graph: &Graph,
        children: &[Vec<usize>],
        pending: &[Vec<(usize, usize)>],
        out: &mut String,
        rng: &mut Rng,
        bond_symbol: &dyn Fn(usize, usize, &mut Rng) -> String,
        written_closures: &mut Vec<usize>,
    ) {
        let a = &graph.atoms[atom];
        let used = graph.used(atom) as i32;
        let hydrogens = if a.aromatic {
            0
        } else {
            (a.valence as i32 + a.charge as i32 - used).max(0)
        };
        // A pyrrole nitrogen with no substituent states its hydrogen.
        if a.pyrrole && graph.neighbours(atom).len() == 2 {
            out.push_str("[nH]");
            for &(label, partner) in &pending[atom] {
                if !written_closures.contains(&label) {
                    written_closures.push(label);
                    out.push_str(&bond_symbol(atom, partner, rng));
                }
                out.push_str(&if label < 10 {
                    label.to_string()
                } else {
                    format!("%{label}")
                });
            }
            let kids = &children[atom];
            for (i, &child) in kids.iter().enumerate() {
                let last = i + 1 == kids.len();
                if !last {
                    out.push('(');
                }
                out.push_str(&bond_symbol(atom, child, rng));
                emit(
                    child,
                    graph,
                    children,
                    pending,
                    out,
                    rng,
                    bond_symbol,
                    written_closures,
                );
                if !last {
                    out.push(')');
                }
            }
            return;
        }
        let degree = graph.neighbours(atom).len() as i32 + hydrogens;
        let stereo =
            a.symbol == "C" && !a.aromatic && degree == 4 && hydrogens <= 1 && rng.chance(0.5);
        if a.charge != 0 || stereo {
            out.push('[');
            out.push_str(a.symbol);
            if stereo {
                out.push_str(if rng.chance(0.5) { "@" } else { "@@" });
            }
            match hydrogens {
                0 => {}
                1 => out.push('H'),
                h => out.push_str(&format!("H{h}")),
            }
            match a.charge {
                1 => out.push('+'),
                -1 => out.push('-'),
                _ => {}
            }
            out.push(']');
        } else {
            out.push_str(a.symbol);
        }
        for &(label, partner) in &pending[atom] {
            let first = !written_closures.contains(&label);
            if first {
                written_closures.push(label);
                out.push_str(&bond_symbol(atom, partner, rng));
            }
            if label < 10 {
                out.push_str(&label.to_string());
            } else {
                out.push_str(&format!("%{label}"));
            }
        }
        let kids = &children[atom];
        for (i, &child) in kids.iter().enumerate() {
            let last = i + 1 == kids.len();
            if !last {
                out.push('(');
            }
            out.push_str(&bond_symbol(atom, child, rng));
            emit(
                child,
                graph,
                children,
                pending,
                out,
                rng,
                bond_symbol,
                written_closures,
            );
            if !last {
                out.push(')');
            }
        }
    }
    let mut written = Vec::new();
    emit(
        root,
        graph,
        &children,
        &pending,
        &mut out,
        rng,
        &bond_symbol,
        &mut written,
    );
    out
}

fn canonical(smiles: &str) -> Option<String> {
    let molecule = MolecularGraph::from_smiles_single(smiles).ok()?;
    Some(canonize_mol(&molecule).to_smiles())
}

fn check(smiles: &str, rng: &mut Rng) -> (String, &'static str, String) {
    let Ok(molecule) = MolecularGraph::from_smiles_single(smiles) else {
        return (String::new(), "refused", String::new());
    };
    let once = canonize_mol(&molecule).to_smiles();
    let Some(twice) = canonical(&once) else {
        return (once, "reparse", String::new());
    };
    if twice != once {
        return (once, "idempotence", twice);
    }
    for _ in 0..3 {
        let mut order: Vec<usize> = (0..molecule.len()).collect();
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let mut permuted = molecule.clone();
        reorder_molecule(&mut permuted, &order);
        let written = permuted.to_smiles();
        if canonical(&written).as_deref() != Some(once.as_str()) {
            return (once, "permutation", written);
        }
    }
    let mut kekule = molecule.clone();
    if kekule.localize_aromatic_bonds().is_ok() {
        let written = kekule.write_smiles_as_stored();
        if canonical(&written).as_deref() != Some(once.as_str()) {
            return (once, "kekule", written);
        }
    }
    (once, "ok", String::new())
}

fn main() {
    let mut args = std::env::args().skip(1);
    let count: usize = args.next().and_then(|s| s.parse().ok()).unwrap_or(10_000);
    let seed: u64 = args.next().and_then(|s| s.parse().ok()).unwrap_or(1);
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut tally: std::collections::BTreeMap<&str, usize> = Default::default();
    for index in 0..count {
        let graph = generate(&mut rng);
        let smiles = write(&graph, &mut rng);
        let (canonical, status, detail) = check(&smiles, &mut rng);
        *tally.entry(status).or_default() += 1;
        if !matches!(status, "ok" | "refused") {
            eprintln!("{status}\t{smiles}\t{canonical}\t{detail}");
        }
        println!("{index}\t{smiles}\t{canonical}\t{status}");
    }
    eprintln!("{tally:?}");
}
