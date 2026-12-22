//! Maximum common subgraph search via **McSplit** (McCreesh, Prosser &
//! Trimble, *"A Partitioning Algorithm for Maximum Common Subgraph
//! Problems"*, IJCAI 2017).
//!
//! [`super::mces`] reduces the problem to maximum clique on a generic
//! modular-product graph. That reduction is textbook-correct but scales
//! badly on real molecules: coarse atom labels (many carbons look alike)
//! plus the "type-0" padding needed to let non-adjacent bond-pairs coexist
//! in one clique produce a large, dense, highly symmetric search graph.
//! Concretely, before that module's search was hardened this session,
//! comparing a 14-carbon fused tricyclic ring system against itself did not
//! finish in over a minute, and two real, differently-sized drugs sharing a
//! large scaffold (lovastatin vs. simvastatin, ~30 heavy atoms each) still
//! don't, even after hardening.
//!
//! McSplit instead searches directly over vertex-to-vertex mappings,
//! tracking remaining candidates as **bidomains**: groups of not-yet-mapped
//! vertices in each graph that are, given the vertices mapped so far, still
//! structurally indistinguishable. Every time a new pair is chosen, every
//! bidomain is refined (split by matching-edge-label to the newly mapped
//! vertices), which both shrinks the search rapidly and gives a
//! branch-and-bound bound — the sum of `min(|left|, |right|)` over all
//! remaining bidomains — that is far tighter than a flat candidate count.
//! That tighter bound, not any implementation trick, is what makes it
//! asymptotically better suited to exactly the symmetric/large-scaffold
//! cases [`super::mces`] struggles with (see `search` for the generic
//! algorithm and the concrete before/after timings recorded in this crate's
//! test suite).
//!
//! # Two variants
//!
//! - [`find_maximum_common_edge_subgraph`] runs the search on the two
//!   molecules' **line graphs** (vertex = bond, edge = shared atom — see
//!   `line_graph`) rather than on the atoms directly. A line-graph vertex
//!   *is* a bond, so maximizing matched line-graph vertices directly
//!   maximizes matched bonds: this is genuinely the same maximum-common-
//!   *edge*-subgraph guarantee [`super::mces`] provides (same objective,
//!   same freedom to combine independently-matching fragments — two bonds
//!   sharing no atom in *either* molecule are just non-adjacent on both
//!   sides of the line graph, which already satisfies bidomain-splitting
//!   trivially, no separate mechanism needed), just reached through
//!   McSplit's much tighter bound instead of a clique reduction. **This is
//!   the recommended default.** Matching bonds keeps which bonds share an
//!   atom but not always which atom (three bonds round a three-membered ring
//!   and three bonds on one atom look alike), so a match only counts once
//!   one atom mapping carries every matched bond onto its partner.
//! - [`find_maximum_common_induced_subgraph`] runs the search directly on
//!   the atoms: it maximizes matched **atom** count under the *induced*
//!   constraint (if two atoms are mapped, whether — and how — they're
//!   bonded must agree between the two molecules). Only atoms on a matched
//!   bond count: an atom paired with nothing bonded to it is not part of a
//!   shared substructure, so the search neither scores nor reports it. This
//!   is a different,
//!   stricter guarantee than edge-subgraph maximization (e.g. cyclohexane
//!   vs. hexane: induced matching must drop to a 5-atom/4-bond path, since
//!   mapping all 6 atoms sequentially would require the ring-closing bond to
//!   also exist in hexane; edge-maximizing finds the full 6-atom/5-bond
//!   path instead, simply not counting that one bond as matched). Kept
//!   because it's occasionally the more natural question to ask (e.g. "how
//!   much of this scaffold's shape, not just its bonds, is shared"), and
//!   because it's the more direct/simpler translation of the reference
//!   algorithm if that's ever useful for comparison.
//!
//! [`find_common_edge_subgraph_multi`] finds the largest connected
//! substructure of 2 or more molecules exactly, through [`find_common_core`]
//! (see its own docs for why it stays in one piece).
//!
//! The `_with_timeout` variants accept one optional wall-clock budget. They
//! return [`SearchTimeout`] on expiry instead of a result that may not be the
//! largest.
//! Deadlines are cooperative: the search and line-graph loops check them, while
//! individual chemistry preprocessing operations run to their next checkpoint.
//!
//! [`super::mces`] remains available unchanged as a fallback for when
//! something here misbehaves or its still-open items below matter for your
//! case.
//!
//! # Example
//!
//! Finding the shared core between Morphine and Codeine:
//!
//! ```rust
//! use oxidane::prelude::*;
//! use oxidane::graph_algorithms::mcsplit::find_maximum_common_edge_subgraph;
//!
//! let morphine = MolecularGraph::from_smiles_single(
//!     "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)O)O[C@H]3[C@H](C=C4)O"
//! ).unwrap();
//! let codeine = MolecularGraph::from_smiles_single(
//!     "CN1CC[C@]23[C@@H]4[C@H]1CC5=C2C(=C(C=C5)OC)O[C@H]3[C@H](C=C4)O"
//! ).unwrap();
//!
//! let mcs = find_maximum_common_edge_subgraph(&morphine, &codeine).unwrap();
//! assert!(mcs.num_atoms() >= 20);
//! ```
//!
//! # What counts as "the same atom"
//!
//! Atom compatibility is exact equality of everything
//! [`crate::molecule::graph::AtomLabel`] carries — element, formal charge,
//! aromaticity, isotope, and whether the atom is a stereocentre — **plus its
//! CIP absolute configuration** (R/S/E/Z), supplied via [`CipConfigs`].
//! Bond compatibility is exact [`crate::molecule::bond::BondOrder`]
//! equality, plus (for the edge variant) matching endpoint atom labels.
//!
//! ## Why CIP rather than the raw `@`/`@@` parity
//!
//! [`AtomLabel`](crate::molecule::graph::AtomLabel) alone is not enough:
//! `get_chiral_type` collapses both handednesses to `ChiralType::TH`, so it
//! distinguishes a stereocentre from a non-stereocentre but not R from S.
//!
//! The obvious fix — comparing the stored `ChiralClass` (`TH(1)`/`TH(2)`,
//! i.e. `@`/`@@`) — would be **wrong**, because that parity is defined
//! relative to the order an atom's neighbours happen to be listed in, not
//! by the structure itself. The same L-alanine gives `TH(2)` written
//! `N[C@@H](C)C(=O)O` and `TH(1)` written `C[C@H](N)C(=O)O`; matching on it
//! would report false mismatches purely from how the input was written.
//! CIP descriptors are order-independent, so they are what gets compared.
//!
//! ## CIP depends on the whole molecule
//!
//! CIP priority is a property of the **whole molecule**. If two molecules'
//! shared core has genuinely identical handedness, but a substituent
//! *outside* the matched region changes the priority ranking at a centre,
//! that centre gets different R/S labels and this search will refuse to
//! match it — even though the local 3-D arrangement agrees. The
//! theoretically exact alternative is to check the parity of the
//! *permutation induced on matched neighbours*, which depends only on the
//! matched region; that is a constraint on the mapping rather than a vertex
//! label, so it does not fit the bidomain-splitting framework and is not
//! implemented (see "Still to do").
//!
//! Note this is *stricter* than [`super::mces`], which is still
//! stereocentre-vs-not only: the two modules will disagree on stereoisomers.
//!
//! ## What CIP covers here
//!
//! [`MolecularGraph::assign_cip_configs`] is a port of RDKit's `CIPLabeler`
//! implementing sequence rules 1a/1b/2/3/4a/4b/4c/5/6 with auxiliary
//! descriptors, so labels agree with `rdCIPLabeler` on 381 of a 383-molecule
//! stereoisomer set (the two exceptions are a documented deviation over how a
//! three-coordinate centre's bracketed hydrogen is ordered). Pseudo-asymmetric
//! centres get their own [`CipConfig`] variants rather than collapsing onto
//! *R*/*S*, so they will not match an ordinary stereocentre.
//!
//! ## Stereochemistry CIP does not describe
//!
//! Allene, square-planar, trigonal-bipyramidal and octahedral centres get no
//! CIP descriptor — the rules do not cover them, and neither does RDKit's
//! labeller. On its own that made two different isomers completely
//! interchangeable: `S[Co@OH1](F)(I)(Cl)(C)Br` matched its `@OH2` isomer on
//! all seven atoms.
//!
//! These therefore carry a second label, [`HigherStereo`], holding the SMILES
//! chirality index read in the molecule's *canonical* atom ordering rather
//! than the one it was written with — so it distinguishes the isomers while
//! still agreeing between equivalent spellings of the same molecule. It costs
//! a canonization, so molecules are scanned first and only those that actually
//! contain such a centre pay for it.
//!
//! # Still to do
//!
//! - **`find_all_maximum_common_edge_subgraphs`.** Only single-best search
//!   is implemented; [`super::mces`] additionally returns every result tied
//!   for the maximum. Mechanical extension (collect instead of replacing on
//!   ties) but not done.
//! - **Local-parity stereo matching**, as described above — the
//!   context-independent alternative to CIP labels.
//! - **[`super::mces`] has not been given the same treatment**; it still
//!   compares chirality by type only, so the fallback keeps exactly the
//!   behaviour it was validated with.
//! - **[`MolecularGeometry`] gets no CIP descriptors** (see [`CipConfigs`]), so
//!   3-D molecules silently fall back to stereocentre-vs-not matching.
//! - **Explicit-stack search.** Recursion depth here is bounded by
//!   `min(|V(G1)|, |V(G2)|)` — safe for any realistic molecule, so plain
//!   recursion was the right call for readability — but if this is ever
//!   pushed at very large synthetic graphs, converting to an explicit stack
//!   (as `mces`'s `CliqueIterator` already does, for the same reason) is a
//!   mechanical follow-up, not a redesign.
//! - **Line-graph construction is `O(bonds²)`** (`line_graph`'s adjacency
//!   pass compares every bond pair) — fine at molecular scale, would need
//!   revisiting for anything much bigger.

mod budget;
mod graph;
mod grow;
mod line_graph;
mod multi;
mod reconstruct;
mod rings;
mod search;

pub use super::mces::{AtomMapping, BondMapping, MaximumCommonEdgeSubgraph};
use crate::graph_algorithms::mol_canonization::canonical_chiral_classes;
use crate::molecule::base::{Molecule, MoleculeCore};
use crate::molecule::chirality::ChiralClass;
use crate::molecule::cip::CipConfig;
use crate::molecule::{MolecularGeometry, MolecularGraph};
use budget::Budget;
pub use budget::SearchTimeout;
use graph::Graph;
pub use graph::HigherStereo;
use grow::Score;
use line_graph::LineGraph;
use rustc_hash::FxHashMap;
use rustc_hash::FxHashSet as HashSet;
use std::time::Duration;

/// Supplies each atom's CIP absolute configuration, so stereocentres can be
/// compared by handedness (R vs S) rather than merely by "is or isn't a
/// stereocentre" — see the module docs.
///
/// This exists because CIP assignment currently lives on
/// [`MolecularGraph`] as an inherent method rather than on the
/// [`Molecule`] trait, so generic code can't reach it directly.
/// How atoms are compared in a common-substructure search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AtomComparison {
    /// Element only: aromatic and aliphatic carbon, charged and neutral
    /// nitrogen, R and S centres all match.
    Elements,
    /// Element, charge, aromaticity, isotope and stereo configuration.
    #[default]
    Exact,
}

/// How bonds are compared in a common-substructure search.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BondComparison {
    /// Bond orders must agree (aromatic is its own order).
    #[default]
    Order,
    /// As `Order`, except aromatic and single bonds match each other, so a
    /// benzene ring and a cyclohexane ring are the same ring. This is what
    /// RDKit's FMCS calls `CompareOrder`.
    AromaticAsSingle,
    /// Any bond matches any bond.
    Any,
}

/// What a common substructure has to respect. The default is the plain
/// maximum common edge subgraph: exact atoms, bond orders, no ring or
/// connectivity requirement.
#[derive(Debug, Clone, Default)]
pub struct McsOptions {
    pub atoms: AtomComparison,
    pub bonds: BondComparison,
    /// Ring atoms and bonds match only ring atoms and bonds.
    pub ring_matches_ring_only: bool,
    /// A ring bond stays only if a whole ring it lies in stays.
    pub complete_rings_only: bool,
    /// One connected piece, as a scaffold is.
    pub connected: bool,
}

/// A substructure common to every molecule of a search, in the first
/// molecule's atom indices.
#[derive(Debug, Clone)]
pub struct CommonCore {
    /// Atoms of the first molecule, ascending.
    pub reference_atoms: Vec<usize>,
    /// Bonds of the first molecule, each `(a, b)` with `a < b`, ascending.
    pub reference_bonds: Vec<(usize, usize)>,
    /// The time budget ran out: the core is common to all molecules but may
    /// not be the largest.
    pub timed_out: bool,
    /// For each of [`CommonCore::reference_bonds`], the bond orders it has in
    /// the molecules searched, the first molecule's first.
    pub observed_orders: Vec<Vec<crate::molecule::bond::BondOrder>>,
}

/// The largest substructure common to all `molecules`, under `options`, in
/// the first molecule's atom indices.
///
/// The molecules are first reduced pairwise against the first one, which is
/// fast and finds a core common to all of them. Whether a larger one exists
/// is then settled by bounds, cheapest first:
///
/// - No core of all molecules is larger than the core of any subset of
///   them. For a connected core, the exact core of a small subset (starting
///   with the first two molecules) is computed; if it is no larger than the
///   reduction's, the reduction's core is optimal, and if every other
///   molecule holds it, it is the answer. Otherwise a molecule that does not
///   hold it joins the subset, and the step repeats.
/// - Failing that, the best core of any two molecules bounds the answer, and
///   the search over all molecules at once runs from the reduction's size:
///   a connected core is grown bond by bond from the smallest molecule,
///   keeping each molecule's embeddings separately (see `grow`); a
///   disconnected one is found by McSplit over all molecules together.
///
/// Without a timeout, or when [`CommonCore::timed_out`] is false, the core is
/// therefore a maximum one, and its size does not depend on the order of
/// `molecules`; which of several equally large cores is returned may.
///
/// Every search drops bonds that ring completeness rules out as it goes, and
/// a connected search drops bonds it can no longer reach and bounds itself
/// by the largest piece that can still form, so rings that cannot be whole
/// and branches cut off from the core do not hold the bound up. Bonds to
/// interchangeable terminal atoms (the fluorines of a CF3) are tried once.
/// Whitney's exception to line-graph matching is checked: three bonds that
/// pairwise share an atom may form a triangle in one molecule and a star in
/// another, which is not a common substructure.
///
/// Unlike the other searches this one always answers: when `timeout` runs
/// out, the best core found so far is returned with [`CommonCore::timed_out`]
/// set, possibly with no bonds. `None` means the search finished and no bond
/// is common to all molecules.
///
/// ```
/// use oxidane::prelude::*;
/// use oxidane::graph_algorithms::mcsplit::{find_common_core, AtomComparison, McsOptions};
/// let a = MolecularGraph::from_smiles_single("Oc1ccccc1CC").unwrap();
/// let b = MolecularGraph::from_smiles_single("Nc1ccccc1").unwrap();
/// let options = McsOptions {
///     atoms: AtomComparison::Elements,
///     ring_matches_ring_only: true,
///     complete_rings_only: true,
///     connected: true,
///     ..Default::default()
/// };
/// let core = find_common_core(&[a.clone(), b], &options, None).unwrap();
/// assert_eq!(core.reference_atoms, vec![1, 2, 3, 4, 5, 6]);
/// assert_eq!(
///     core.smarts(&a, &options).0,
///     "[#6;r6,!R1]1:&@[#6;r6,!R1]:&@[#6;r6,!R1]:&@[#6;r6,!R1]:&@[#6;r6,!R1]:&@[#6;r6,!R1]:&@1"
/// );
/// ```
pub fn find_common_core<T: Molecule + CipConfigs>(
    molecules: &[T],
    options: &McsOptions,
    timeout: Option<Duration>,
) -> Option<CommonCore> {
    let molecules: Vec<&T> = molecules.iter().collect();
    core_of(&molecules, options, &Budget::new(timeout))
}

/// [`find_common_core`] under a shared `budget`, so that the searches on
/// subsets it starts draw on the same deadline.
fn core_of<T: Molecule + CipConfigs>(
    molecules: &[&T],
    options: &McsOptions,
    budget: &Budget,
) -> Option<CommonCore> {
    let first: &T = molecules.first()?;
    let mut accumulated = Graph::from_molecule_with(first, options);
    let ring_edges_of = |m: &T| -> Vec<Vec<(usize, usize)>> {
        if !options.complete_rings_only {
            return Vec::new();
        }
        crate::molecule::topology::smallest_rings(m)
            .iter()
            .map(|ring| {
                (0..ring.len())
                    .map(|k| {
                        let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                        (a.min(b), a.max(b))
                    })
                    .collect()
            })
            .collect()
    };
    let first_rings = ring_edges_of(first);
    let mut timed_out = false;
    let real_order = |m: &T, a: usize, b: usize| {
        m.atom_bonds()[a]
            .iter()
            .find(|bond| bond.target() == b)
            .map(|bond| bond.bond_order())
            .expect("a matched bond exists")
    };
    let mut observed: Observed = accumulated
        .bonds()
        .map(|((a, b), _)| {
            let (a, b) = (accumulated.original_index[a], accumulated.original_index[b]);
            ((a.min(b), a.max(b)), vec![real_order(first, a, b)])
        })
        .collect();
    if molecules.len() == 1 {
        let all: Vec<(usize, usize)> = accumulated.bonds().map(|(pair, _)| pair).collect();
        let pairs: Vec<_> = all.iter().map(|&e| (e, e)).collect();
        let kept = prune_pairs(
            &accumulated,
            &accumulated,
            &pairs,
            &first_rings,
            &first_rings,
            options,
        );
        if kept.is_empty() {
            return None;
        }
        accumulated = accumulated.edge_subgraph(&kept.iter().map(|&(e, _)| e).collect::<Vec<_>>());
    }
    // Reduce pairwise first: fast, and usually already the answer. The
    // search over all molecules below then only has to beat it.
    // The best core of the first molecule with molecule g, where a step of
    // the reduction already found it: each is an upper bound on the core of
    // all molecules.
    let mut pair_best: Vec<Option<Score>> = vec![None; molecules.len()];
    let whole = accumulated.bonds().count();
    for (step, &other) in molecules[1..].iter().enumerate() {
        let g_other = Graph::from_molecule_with(other, options);
        let other_rings = ring_edges_of(other);
        let unlimited = Budget::new(None);
        let lg_acc = LineGraph::from_graph(&accumulated, &unlimited).expect("no deadline");
        let lg_other = LineGraph::from_graph(&g_other, &unlimited).expect("no deadline");
        let as_bonds = |matched: &[(usize, usize)]| -> Vec<BondPair> {
            matched
                .iter()
                .map(|&(i, j)| (lg_acc.endpoints[i], lg_other.endpoints[j]))
                .collect()
        };
        let pruner = PairPruner::new(&accumulated, &g_other, &first_rings, &other_rings, options);
        let score = |matched: &[(usize, usize)]| pruner.size(&as_bonds(matched));
        let ring_sets = options.complete_rings_only.then(|| {
            rings::RingSets::new(&[
                (&accumulated, &lg_acc, &first_rings),
                (&g_other, &lg_other, &other_rings),
            ])
        });
        let (matched, ran_out) = search::search_partial(
            &lg_acc,
            &lg_other,
            budget,
            options.connected,
            &score,
            ring_sets.as_ref(),
        );
        let mut ran_out = ran_out;
        let mut kept = prune_pairs(
            &accumulated,
            &g_other,
            &as_bonds(&matched),
            &first_rings,
            &other_rings,
            options,
        );
        // With more molecules, the search over all of them below settles
        // the atoms; here they would cost a search per molecule.
        let pair_only = molecules.len() == 2;
        if !ran_out && pair_only {
            ran_out = more_atoms(
                &accumulated,
                &g_other,
                &first_rings,
                &other_rings,
                options,
                budget,
                (0, 0),
                &mut kept,
            );
        }
        timed_out |= ran_out;
        if !ran_out && accumulated.bonds().count() == whole {
            let (bonds, atoms) = score_of_pairs(&kept);
            // Unless `more_atoms` ran, a core this large may cover up to
            // `bonds + 1` atoms.
            let atoms = if pair_only || !options.connected {
                atoms
            } else {
                bonds + 1
            };
            pair_best[step + 1] = Some((bonds, atoms));
        }
        if kept.is_empty() {
            // Nothing survives the reduction; the search over all molecules
            // below may still find a smaller core they share.
            accumulated = accumulated.edge_subgraph(&[]);
            observed.clear();
            break;
        }
        for &(e, f) in &kept {
            let (a, b) = (
                accumulated.original_index[e.0],
                accumulated.original_index[e.1],
            );
            let order = real_order(
                other,
                g_other.original_index[f.0],
                g_other.original_index[f.1],
            );
            let seen = observed.entry((a.min(b), a.max(b))).or_default();
            if !seen.contains(&order) {
                seen.push(order);
            }
        }
        let keep: Vec<(usize, usize)> = kept.iter().map(|&(e, _)| e).collect();
        accumulated = accumulated.edge_subgraph(&keep);
    }
    observed.retain(|bond, _| {
        accumulated.original_index.contains(&bond.0) && accumulated.original_index.contains(&bond.1)
    });
    // Reducing pairwise can lose a core that is smaller than each pair's best
    // but common to all; search all molecules at once for anything larger
    // than what the reduction kept.
    if molecules.len() > 2 && !budget.is_spent() {
        let graphs: Vec<Graph> = molecules
            .iter()
            .map(|&m| Graph::from_molecule_with(m, options))
            .collect();
        let rings: Vec<_> = molecules.iter().map(|&m| ring_edges_of(m)).collect();
        let unlimited = Budget::new(None);
        let lines: Vec<LineGraph> = graphs
            .iter()
            .map(|g| LineGraph::from_graph(g, &unlimited).expect("no deadline"))
            .collect();
        let graph_refs: Vec<&Graph> = graphs.iter().collect();
        let as_bonds = |mapping: &[Vec<usize>]| -> Vec<Vec<(usize, usize)>> {
            mapping
                .iter()
                .map(|tuple| {
                    tuple
                        .iter()
                        .enumerate()
                        .map(|(g, &i)| lines[g].endpoints[i])
                        .collect()
                })
                .collect()
        };
        let score = |mapping: &[Vec<usize>]| {
            prune_tuples(&graph_refs, &as_bonds(mapping), &rings, options).len()
        };
        // Cores rank by bonds, then atoms (see `Score`).
        let floor: Score = score_of_graph(&accumulated);
        let mut ceiling: Score = pair_best
            .iter()
            .flatten()
            .copied()
            .min()
            .unwrap_or((usize::MAX, usize::MAX));
        // For a connected core, refine on subsets first: the exact core of a
        // few molecules bounds the core of all of them, and when it is no
        // larger than the reduction's, or every other molecule holds it too,
        // it settles the answer without searching all molecules at once.
        let mut tuples: Vec<Vec<(usize, usize)>> = Vec::new();
        let mut ran_out = false;
        let mut settled = false;
        if options.connected {
            let mut subset: Vec<usize> = vec![0, 1];
            while subset.len() < molecules.len() && ceiling > floor {
                let members: Vec<&T> = subset.iter().map(|&g| molecules[g]).collect();
                let Some(core) = core_of(&members, options, budget) else {
                    // Nothing common to the subset, so nothing to all.
                    ceiling = (0, 0);
                    break;
                };
                if core.timed_out {
                    ran_out = true;
                    break;
                }
                let size: Score = (core.reference_bonds.len(), core.reference_atoms.len());
                ceiling = ceiling.min(size);
                if size <= floor {
                    break;
                }
                // The subset's core, in the first molecule's compact indices.
                let compact: FxHashMap<usize, usize> = graphs[0]
                    .original_index
                    .iter()
                    .enumerate()
                    .map(|(c, &o)| (o, c))
                    .collect();
                let core_bonds: Vec<(usize, usize)> = core
                    .reference_bonds
                    .iter()
                    .map(|&(a, b)| (compact[&a], compact[&b]))
                    .collect();
                let core_graph = graphs[0].edge_subgraph(&core_bonds);
                let holds = |targets: &[usize]| {
                    let mut parts: Vec<&Graph> = vec![&core_graph];
                    parts.extend(targets.iter().map(|&g| &graphs[g]));
                    let mut part_rings: Vec<&[Vec<(usize, usize)>]> = vec![rings[0].as_slice()];
                    part_rings.extend(targets.iter().map(|&g| rings[g].as_slice()));
                    grow::grow_core(
                        &parts,
                        &part_rings,
                        options.ring_matches_ring_only,
                        options.complete_rings_only,
                        budget,
                        (size.0, size.1 - 1),
                        size,
                    )
                };
                let everyone: Vec<usize> = (1..molecules.len()).collect();
                let (found, out) = holds(&everyone);
                if out {
                    ran_out = true;
                    break;
                }
                if !found.is_empty() {
                    // Every molecule holds the subset's core: it is the answer.
                    tuples = found
                        .into_iter()
                        .map(|mut tuple| {
                            let (a, b) = tuple[0];
                            let (a, b) = (
                                compact[&core_graph.original_index[a]],
                                compact[&core_graph.original_index[b]],
                            );
                            tuple[0] = (a.min(b), a.max(b));
                            tuple
                        })
                        .collect();
                    settled = true;
                    break;
                }
                // Add a molecule that does not hold it, and refine again.
                let mut added = false;
                for g in (1..molecules.len()).filter(|g| !subset.contains(g)) {
                    let (found, out) = holds(&[g]);
                    if out {
                        ran_out = true;
                        break;
                    }
                    if found.is_empty() {
                        subset.push(g);
                        added = true;
                        break;
                    }
                }
                if ran_out || !added {
                    break;
                }
            }
        }
        if !settled && !ran_out && ceiling > floor {
            // No core of all molecules beats the best core of any two of them;
            // when the reduction already reached that, it is optimal. Pairs with
            // the first molecule come first (the reduction may have found some
            // of them already), then the rest, smallest molecules first, as the
            // cheapest to search and the likeliest to share least.
            let size = |g: usize| lines[g].endpoints.len();
            let mut pairs: Vec<(usize, usize)> = (1..graphs.len())
                .filter(|&g| pair_best[g].is_none())
                .map(|g| (0, g))
                .collect();
            pairs.sort_by_key(|&(_, g)| size(g));
            let mut others: Vec<(usize, usize)> = (1..graphs.len())
                .flat_map(|i| (i + 1..graphs.len()).map(move |j| (i, j)))
                .collect();
            others.sort_by_key(|&(i, j)| size(i) + size(j));
            pairs.extend(others);
            for (i, j) in pairs {
                if ceiling <= floor || budget.is_spent() {
                    break;
                }
                let as_pairs = |matched: &[(usize, usize)]| -> Vec<BondPair> {
                    matched
                        .iter()
                        .map(|&(x, y)| (lines[i].endpoints[x], lines[j].endpoints[y]))
                        .collect()
                };
                let pruner = PairPruner::new(&graphs[i], &graphs[j], &rings[i], &rings[j], options);
                let pair_score = |matched: &[(usize, usize)]| pruner.size(&as_pairs(matched));
                let ring_sets = options.complete_rings_only.then(|| {
                    rings::RingSets::new(&[
                        (&graphs[i], &lines[i], &rings[i]),
                        (&graphs[j], &lines[j], &rings[j]),
                    ])
                });
                let (matched, ran_out) = search::search_partial(
                    &lines[i],
                    &lines[j],
                    budget,
                    options.connected,
                    &pair_score,
                    ring_sets.as_ref(),
                );
                if !ran_out {
                    let bonds = pair_score(&matched);
                    // Its atoms matter only on a tie with the floor; above
                    // it, `bonds + 1` atoms is bound enough (see
                    // `more_atoms`).
                    let bound = if bonds == floor.0 && options.connected {
                        let mut kept = prune_pairs(
                            &graphs[i],
                            &graphs[j],
                            &as_pairs(&matched),
                            &rings[i],
                            &rings[j],
                            options,
                        );
                        let ran_out = more_atoms(
                            &graphs[i], &graphs[j], &rings[i], &rings[j], options, budget, floor,
                            &mut kept,
                        );
                        let score = score_of_pairs(&kept).max(floor);
                        if ran_out { (bonds, bonds + 1) } else { score }
                    } else {
                        (
                            bonds,
                            if options.connected {
                                bonds + 1
                            } else {
                                usize::MAX
                            },
                        )
                    };
                    ceiling = ceiling.min(bound);
                }
            }
            // Search with the smallest molecule first: its bonds are what the
            // search branches on, and refining against small molecules early
            // closes branches soonest. Tuples come back in input order.
            let mut perm: Vec<usize> = (0..graphs.len()).collect();
            perm.sort_by_key(|&g| lines[g].endpoints.len());
            let permuted: Vec<&LineGraph> = perm.iter().map(|&g| &lines[g]).collect();
            let unpermute = |mapping: &[Vec<usize>]| -> Vec<Vec<usize>> {
                mapping
                    .iter()
                    .map(|tuple| {
                        let mut ordered = vec![0; tuple.len()];
                        for (position, &g) in perm.iter().enumerate() {
                            ordered[g] = tuple[position];
                        }
                        ordered
                    })
                    .collect()
            };
            let permuted_score = |mapping: &[Vec<usize>]| score(&unpermute(mapping));
            let ring_sets = options.complete_rings_only.then(|| {
                let parts: Vec<_> = perm
                    .iter()
                    .map(|&g| (&graphs[g], &lines[g], rings[g].as_slice()))
                    .collect();
                rings::RingSets::new(&parts)
            });
            let (found, out) = if floor >= ceiling {
                (Vec::new(), false)
            } else if options.connected {
                // Connected cores grow from the smallest molecule (see `grow`).
                let permuted_graphs: Vec<&Graph> = perm.iter().map(|&g| &graphs[g]).collect();
                let permuted_rings: Vec<&[Vec<(usize, usize)>]> =
                    perm.iter().map(|&g| rings[g].as_slice()).collect();
                let (tuples, ran_out) = grow::grow_core(
                    &permuted_graphs,
                    &permuted_rings,
                    options.ring_matches_ring_only,
                    options.complete_rings_only,
                    budget,
                    floor,
                    ceiling,
                );
                let ordered = tuples
                    .into_iter()
                    .map(|tuple| {
                        let mut ordered = vec![(0, 0); tuple.len()];
                        for (position, &g) in perm.iter().enumerate() {
                            ordered[g] = tuple[position];
                        }
                        ordered
                    })
                    .collect();
                (ordered, ran_out)
            } else {
                let (mapping, ran_out) = multi::search_multi(
                    &permuted,
                    budget,
                    options.connected,
                    &permuted_score,
                    floor.0,
                    ceiling.0,
                    ring_sets.as_ref(),
                );
                (as_bonds(&unpermute(&mapping)), ran_out)
            };
            tuples = found;
            ran_out = out;
        }
        timed_out |= ran_out;
        if !tuples.is_empty() {
            let kept = prune_tuples(&graph_refs, &tuples, &rings, options);
            observed = Observed::new();
            for tuple in &kept {
                let (a, b) = (
                    graphs[0].original_index[tuple[0].0],
                    graphs[0].original_index[tuple[0].1],
                );
                let seen = observed.entry((a.min(b), a.max(b))).or_default();
                for (g, &(x, y)) in tuple.iter().enumerate() {
                    let order = real_order(
                        molecules[g],
                        graphs[g].original_index[x],
                        graphs[g].original_index[y],
                    );
                    if !seen.contains(&order) {
                        seen.push(order);
                    }
                }
            }
            accumulated =
                graphs[0].edge_subgraph(&kept.iter().map(|tuple| tuple[0]).collect::<Vec<_>>());
        }
    }
    // Nothing common is only a finding when the search finished.
    if accumulated.bonds().next().is_none() && !timed_out {
        return None;
    }
    let mut reference_bonds: Vec<(usize, usize)> = accumulated
        .bonds()
        .map(|((a, b), _)| {
            let (a, b) = (accumulated.original_index[a], accumulated.original_index[b]);
            (a.min(b), a.max(b))
        })
        .collect();
    reference_bonds.sort_unstable();
    let mut reference_atoms = accumulated.original_index.clone();
    reference_atoms.sort_unstable();
    let observed_orders = reference_bonds
        .iter()
        .map(|bond| observed.get(bond).cloned().unwrap_or_default())
        .collect();
    Some(CommonCore {
        reference_atoms,
        reference_bonds,
        timed_out,
        observed_orders,
    })
}

/// Replaces `kept`, a connected core of `g1` and `g2` with the most bonds,
/// by one as large covering more atoms where there is one, so that cores
/// rank by bonds, then atoms. The bond search stops at the first core of a
/// size; another of that size covers more atoms only if this one holds a
/// ring (a connected core of `b` bonds covers at most `b + 1` atoms, fewer
/// by one per ring). Those are looked for by growing bond sets, which counts
/// each set of `g1`'s bonds once rather than once per way it maps. Only a
/// core beating `floor` too is looked for. Returns whether `budget` ran out.
#[allow(clippy::too_many_arguments)]
fn more_atoms(
    g1: &Graph,
    g2: &Graph,
    rings1: &[Vec<(usize, usize)>],
    rings2: &[Vec<(usize, usize)>],
    options: &McsOptions,
    budget: &Budget,
    floor: Score,
    kept: &mut Vec<BondPair>,
) -> bool {
    let found = score_of_pairs(kept).max(floor);
    if !options.connected || kept.is_empty() || found.1 > found.0 {
        return false;
    }
    let (tuples, ran_out) = grow::grow_core(
        &[g1, g2],
        &[rings1, rings2],
        options.ring_matches_ring_only,
        options.complete_rings_only,
        budget,
        found,
        (found.0, found.0 + 1),
    );
    if !tuples.is_empty() {
        *kept = tuples.into_iter().map(|t| (t[0], t[1])).collect();
    }
    ran_out
}

/// How many bonds and atoms of the first graph `pairs` cover.
fn score_of_pairs(pairs: &[BondPair]) -> Score {
    let mut atoms: Vec<usize> = pairs.iter().flat_map(|&((a, b), _)| [a, b]).collect();
    atoms.sort_unstable();
    atoms.dedup();
    (pairs.len(), atoms.len())
}

/// How many bonds `g` has and how many atoms they cover.
fn score_of_graph(g: &Graph) -> Score {
    let mut atoms: Vec<usize> = g.bonds().flat_map(|((a, b), _)| [a, b]).collect();
    atoms.sort_unstable();
    atoms.dedup();
    (g.bonds().count(), atoms.len())
}

/// Bond orders each reference bond had across the molecules searched.
type Observed = std::collections::HashMap<(usize, usize), Vec<crate::molecule::bond::BondOrder>>;

/// [`prune_pairs`] for a bond tuple across several graphs (`tuple[g]` a
/// compact bond of `graphs[g]`): a ring bond stays only while some whole
/// ring through it stays in every graph; then the largest connected piece of
/// the first graph's bonds.
fn prune_tuples(
    graphs: &[&Graph],
    tuples: &[Vec<(usize, usize)>],
    rings: &[Vec<Vec<(usize, usize)>>],
    options: &McsOptions,
) -> Vec<Vec<(usize, usize)>> {
    let original = |g: &Graph, (a, b): (usize, usize)| {
        let (a, b) = (g.original_index[a], g.original_index[b]);
        (a.min(b), a.max(b))
    };
    let mut kept: Vec<Vec<(usize, usize)>> = tuples.to_vec();
    loop {
        let before = kept.len();
        if options.complete_rings_only {
            loop {
                let present: Vec<HashSet<(usize, usize)>> = graphs
                    .iter()
                    .enumerate()
                    .map(|(g, graph)| kept.iter().map(|t| original(graph, t[g])).collect())
                    .collect();
                let whole = |g: usize, bond: (usize, usize)| {
                    let mut in_some_ring = false;
                    for edges in &rings[g] {
                        if edges.contains(&bond) {
                            in_some_ring = true;
                            if edges.iter().all(|edge| present[g].contains(edge)) {
                                return true;
                            }
                        }
                    }
                    !in_some_ring
                };
                let before = kept.len();
                kept.retain(|t| {
                    graphs
                        .iter()
                        .enumerate()
                        .all(|(g, graph)| whole(g, original(graph, t[g])))
                });
                if kept.len() == before {
                    break;
                }
            }
        }
        drop_triangle_star(&mut kept, graphs.len(), |t, g| t[g]);
        if kept.len() == before {
            break;
        }
    }
    if options.connected && kept.len() > 1 {
        let first: Vec<BondPair> = kept.iter().map(|t| (t[0], t[0])).collect();
        let piece: HashSet<(usize, usize)> = prune_pairs(
            graphs[0],
            graphs[0],
            &first,
            &[],
            &[],
            &McsOptions {
                complete_rings_only: false,
                ..options.clone()
            },
        )
        .into_iter()
        .map(|(e, _)| e)
        .collect();
        kept.retain(|t| piece.contains(&t[0]));
    }
    kept
}

/// A bond of one graph matched to a bond of another, as compact atom pairs.
type BondPair = ((usize, usize), (usize, usize));

/// [`prune_pairs`]'s size, for scoring every mapping a pairwise search
/// finishes: the same rules on dense arrays, with each graph's rings indexed
/// by bond once per search instead of scanned per mapping.
struct PairPruner {
    n1: usize,
    n2: usize,
    /// `rings_of1[a * n1 + b]`: the rings of `g1` through compact bond `a-b`.
    rings_of1: Vec<Vec<usize>>,
    rings_of2: Vec<Vec<usize>>,
    ring_len1: Vec<usize>,
    ring_len2: Vec<usize>,
    complete_rings: bool,
    connected: bool,
}

impl PairPruner {
    fn new(
        g1: &Graph,
        g2: &Graph,
        rings1: &[Vec<(usize, usize)>],
        rings2: &[Vec<(usize, usize)>],
        options: &McsOptions,
    ) -> Self {
        let index = |g: &Graph, rings: &[Vec<(usize, usize)>]| {
            let n = g.labels.len();
            let compact: FxHashMap<usize, usize> = g
                .original_index
                .iter()
                .enumerate()
                .map(|(c, &o)| (o, c))
                .collect();
            let mut rings_of = vec![Vec::new(); n * n];
            let mut lengths = Vec::with_capacity(rings.len());
            for (r, edges) in rings.iter().enumerate() {
                lengths.push(edges.len());
                for &(a, b) in edges {
                    if let (Some(&a), Some(&b)) = (compact.get(&a), compact.get(&b)) {
                        rings_of[a * n + b].push(r);
                        rings_of[b * n + a].push(r);
                    }
                }
            }
            (rings_of, lengths)
        };
        let (rings_of1, ring_len1) = index(g1, rings1);
        let (rings_of2, ring_len2) = index(g2, rings2);
        Self {
            n1: g1.labels.len(),
            n2: g2.labels.len(),
            rings_of1,
            rings_of2,
            ring_len1,
            ring_len2,
            complete_rings: options.complete_rings_only,
            connected: options.connected,
        }
    }

    fn size(&self, pairs: &[BondPair]) -> usize {
        let mut alive = vec![true; pairs.len()];
        let mut count1 = vec![0usize; self.ring_len1.len()];
        let mut count2 = vec![0usize; self.ring_len2.len()];
        let rings1 = |&((a, b), _): &BondPair| &self.rings_of1[a * self.n1 + b];
        let rings2 = |&(_, (a, b)): &BondPair| &self.rings_of2[a * self.n2 + b];
        loop {
            let mut changed = false;
            if self.complete_rings {
                loop {
                    count1.iter_mut().for_each(|c| *c = 0);
                    count2.iter_mut().for_each(|c| *c = 0);
                    for (pair, _) in pairs.iter().zip(&alive).filter(|(_, a)| **a) {
                        rings1(pair).iter().for_each(|&r| count1[r] += 1);
                        rings2(pair).iter().for_each(|&r| count2[r] += 1);
                    }
                    let mut dropped = false;
                    for (pair, alive) in pairs.iter().zip(alive.iter_mut()).filter(|(_, a)| **a) {
                        let whole1 = rings1(pair).is_empty()
                            || rings1(pair).iter().any(|&r| count1[r] == self.ring_len1[r]);
                        let whole2 = rings2(pair).is_empty()
                            || rings2(pair).iter().any(|&r| count2[r] == self.ring_len2[r]);
                        if !(whole1 && whole2) {
                            *alive = false;
                            dropped = true;
                        }
                    }
                    if !dropped {
                        break;
                    }
                    changed = true;
                }
            }
            // Whitney: a three-bond piece with different atom counts.
            let mut parent: Vec<usize> = (0..self.n1).collect();
            fn find(parent: &mut [usize], mut x: usize) -> usize {
                while parent[x] != x {
                    parent[x] = parent[parent[x]];
                    x = parent[x];
                }
                x
            }
            for (&((a, b), _), _) in pairs.iter().zip(&alive).filter(|(_, a)| **a) {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                if ra != rb {
                    parent[ra.max(rb)] = ra.min(rb);
                }
            }
            let mut members: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
            for (i, pair) in pairs.iter().enumerate().filter(|&(i, _)| alive[i]) {
                members
                    .entry(find(&mut parent, pair.0.0))
                    .or_default()
                    .push(i);
            }
            let mut dropped = false;
            for piece in members.values().filter(|piece| piece.len() == 3) {
                let atoms = |side: usize| {
                    let mut atoms: Vec<usize> = piece
                        .iter()
                        .flat_map(|&i| {
                            let (a, b) = if side == 0 { pairs[i].0 } else { pairs[i].1 };
                            [a, b]
                        })
                        .collect();
                    atoms.sort_unstable();
                    atoms.dedup();
                    atoms.len()
                };
                if atoms(0) != atoms(1) {
                    alive[*piece.iter().max().expect("three members")] = false;
                    dropped = true;
                }
            }
            if !dropped && !changed {
                if !self.connected {
                    return alive.iter().filter(|&&a| a).count();
                }
                return members.values().map(Vec::len).max().unwrap_or(0);
            }
        }
    }
}

/// Matched bond pairs (compact bonds of `g1`, `g2`) that survive the ring
/// and connectivity requirements: a ring bond stays only while some whole
/// ring through it stays, on both sides; then the largest connected piece.
/// Ring edges are in each molecule's own atom indices.
fn prune_pairs(
    g1: &Graph,
    g2: &Graph,
    pairs: &[BondPair],
    rings1: &[Vec<(usize, usize)>],
    rings2: &[Vec<(usize, usize)>],
    options: &McsOptions,
) -> Vec<BondPair> {
    let mut kept: Vec<BondPair> = pairs.to_vec();
    loop {
        let before = kept.len();
        drop_rings_not_whole(g1, g2, &mut kept, rings1, rings2, options);
        drop_triangle_star(&mut kept, 2, |&(e, f), g| if g == 0 { e } else { f });
        if kept.len() == before {
            break;
        }
    }
    connected_piece_of_pairs(g1, kept, options)
}

/// Line-graph matching keeps which bonds share an atom, and by Whitney's
/// theorem that fixes a connected piece of molecule, with one exception:
/// three bonds that pairwise share an atom form either a triangle or a star.
/// Drops one bond from every piece matched triangle-to-star, which leaves a
/// valid two-bond path. `bond(item, g)` is the item's bond in graph `g`.
fn drop_triangle_star<I>(
    items: &mut Vec<I>,
    graphs: usize,
    bond: impl Fn(&I, usize) -> (usize, usize),
) {
    if items.len() < 3 {
        return;
    }
    // Pieces, by the first graph's atoms.
    let mut parent: FxHashMap<usize, usize> = FxHashMap::default();
    fn find(parent: &mut FxHashMap<usize, usize>, x: usize) -> usize {
        let p = *parent.entry(x).or_insert(x);
        if p == x {
            return x;
        }
        let root = find(parent, p);
        parent.insert(x, root);
        root
    }
    for item in items.iter() {
        let (a, b) = bond(item, 0);
        let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
        if ra != rb {
            parent.insert(ra.max(rb), ra.min(rb));
        }
    }
    let mut pieces: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
    for (index, item) in items.iter().enumerate() {
        let root = find(&mut parent, bond(item, 0).0);
        pieces.entry(root).or_default().push(index);
    }
    let mut drop: Vec<usize> = Vec::new();
    for members in pieces.values() {
        if members.len() != 3 {
            continue;
        }
        let atoms = |g: usize| {
            let mut atoms: Vec<usize> = members
                .iter()
                .flat_map(|&i| {
                    let (a, b) = bond(&items[i], g);
                    [a, b]
                })
                .collect();
            atoms.sort_unstable();
            atoms.dedup();
            atoms.len()
        };
        let first = atoms(0);
        if (1..graphs).any(|g| atoms(g) != first) {
            drop.push(*members.iter().max().expect("three members"));
        }
    }
    if drop.is_empty() {
        return;
    }
    let mut index = 0;
    items.retain(|_| {
        index += 1;
        !drop.contains(&(index - 1))
    });
}

/// The ring-completeness half of [`prune_pairs`].
fn drop_rings_not_whole(
    g1: &Graph,
    g2: &Graph,
    kept: &mut Vec<BondPair>,
    rings1: &[Vec<(usize, usize)>],
    rings2: &[Vec<(usize, usize)>],
    options: &McsOptions,
) {
    let original = |g: &Graph, (a, b): (usize, usize)| {
        let (a, b) = (g.original_index[a], g.original_index[b]);
        (a.min(b), a.max(b))
    };
    if options.complete_rings_only {
        let whole = |bond: (usize, usize),
                     present: &HashSet<(usize, usize)>,
                     rings: &[Vec<(usize, usize)>]| {
            let mut in_some_ring = false;
            for edges in rings {
                if edges.contains(&bond) {
                    in_some_ring = true;
                    if edges.iter().all(|edge| present.contains(edge)) {
                        return true;
                    }
                }
            }
            !in_some_ring
        };
        loop {
            let present1: HashSet<_> = kept.iter().map(|&(e, _)| original(g1, e)).collect();
            let present2: HashSet<_> = kept.iter().map(|&(_, f)| original(g2, f)).collect();
            let before = kept.len();
            kept.retain(|&(e, f)| {
                whole(original(g1, e), &present1, rings1)
                    && whole(original(g2, f), &present2, rings2)
            });
            if kept.len() == before {
                break;
            }
        }
    }
}

/// The largest connected piece of `kept`, when `options` ask for one.
fn connected_piece_of_pairs(
    g1: &Graph,
    mut kept: Vec<BondPair>,
    options: &McsOptions,
) -> Vec<BondPair> {
    if options.connected && kept.len() > 1 {
        let mut parent: FxHashMap<usize, usize> = FxHashMap::default();
        fn find(parent: &mut FxHashMap<usize, usize>, x: usize) -> usize {
            let p = *parent.entry(x).or_insert(x);
            if p == x {
                return x;
            }
            let root = find(parent, p);
            parent.insert(x, root);
            root
        }
        for &((a, b), _) in &kept {
            let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
            if ra != rb {
                parent.insert(ra.max(rb), ra.min(rb));
            }
        }
        let mut size: FxHashMap<usize, (usize, HashSet<usize>, usize)> = FxHashMap::default();
        for &((a, b), _) in &kept {
            let root = find(&mut parent, a);
            let entry = size
                .entry(root)
                .or_insert((0, HashSet::default(), usize::MAX));
            entry.0 += 1;
            entry.1.extend([a, b]);
            entry.2 = entry.2.min(g1.original_index[a]).min(g1.original_index[b]);
        }
        // Most bonds, then most atoms; ties to the piece holding the lowest
        // reference atom.
        let best = size
            .iter()
            .max_by(|x, y| {
                (x.1.0, x.1.1.len())
                    .cmp(&(y.1.0, y.1.1.len()))
                    .then(y.1.2.cmp(&x.1.2))
            })
            .map(|(&root, _)| root)
            .expect("kept is not empty");
        kept.retain(|&((a, _), _)| find(&mut parent, a) == best);
    }
    kept
}

impl CommonCore {
    /// The core as a SMARTS over `reference` (the first molecule searched),
    /// written depth-first, with the reference atom each SMARTS atom stands
    /// for in SMARTS order.
    ///
    /// Written as RDKit's FMCS writes a core: atoms are `[#n]` (with charge
    /// and aromaticity under [`AtomComparison::Exact`]); a bond lists the
    /// orders it has across the molecules searched, `:` where all were
    /// aromatic and `:,-` where one was single, or `~` under
    /// [`BondComparison::Any`]. Under ring-only matching a chain atom is
    /// `[#n&!R]`; a ring atom whose ring the core does not include is
    /// `[#n&R]`; one whose ring it does include, in exactly one ring of size
    /// *k*, is `[#n;rk,!R1]` (strict ring fusion: it may not land in one ring
    /// of another size), and a fusion atom `[#n]`. Bonds carry `@` or `!@`.
    pub fn smarts<T: MoleculeCore>(
        &self,
        reference: &T,
        options: &McsOptions,
    ) -> (String, Vec<usize>) {
        let observed: std::collections::HashMap<
            (usize, usize),
            Vec<crate::molecule::bond::BondOrder>,
        > = self
            .reference_bonds
            .iter()
            .copied()
            .zip(self.observed_orders.iter().cloned())
            .collect();
        write_core_smarts(
            reference,
            &self.reference_atoms,
            &self.reference_bonds,
            &observed,
            options,
        )
    }
}

fn write_core_smarts<T: MoleculeCore>(
    m: &T,
    atoms: &[usize],
    bonds: &[(usize, usize)],
    observed: &std::collections::HashMap<(usize, usize), Vec<crate::molecule::bond::BondOrder>>,
    options: &McsOptions,
) -> (String, Vec<usize>) {
    use crate::molecule::bond::BondOrder;
    use std::collections::{BTreeMap, BTreeSet};
    let mut adjacency: BTreeMap<usize, BTreeSet<usize>> =
        atoms.iter().map(|&a| (a, BTreeSet::new())).collect();
    for &(a, b) in bonds {
        adjacency.entry(a).or_default().insert(b);
        adjacency.entry(b).or_default().insert(a);
    }
    // Per atom: how many smallest rings hold it, and the smallest such ring.
    let mut ring_count: std::collections::HashMap<usize, (usize, usize)> =
        std::collections::HashMap::new();
    let mut ring_bonds: HashSet<(usize, usize)> = HashSet::default();
    if options.ring_matches_ring_only {
        for ring in crate::molecule::topology::smallest_rings(m) {
            for (k, &a) in ring.iter().enumerate() {
                let entry = ring_count.entry(a).or_insert((0, usize::MAX));
                entry.0 += 1;
                entry.1 = entry.1.min(ring.len());
                let b = ring[(k + 1) % ring.len()];
                ring_bonds.insert((a.min(b), a.max(b)));
            }
        }
    }
    let order = |a: usize, b: usize| {
        m.atom_bonds()[a]
            .iter()
            .find(|bond| bond.target() == b)
            .map(|bond| bond.bond_order())
    };
    let atom_text = |a: usize| {
        let mut text = format!("[#{}", m.atomic_numbers()[a]);
        if options.atoms == AtomComparison::Exact {
            let q = m.charges()[a];
            text.push_str(&format!(
                "&{}{}",
                if q < 0 { '-' } else { '+' },
                q.unsigned_abs()
            ));
            text.push_str(if m.is_atom_aromatic(a) { "&a" } else { "&A" });
        }
        if options.ring_matches_ring_only {
            // As RDKit's FMCS writes it: a ring atom whose ring is not part of
            // the core only has to be in some ring; one whose ring is, and that
            // sits in a single ring, may not land in one ring of another size.
            let ring_bond_in_core = adjacency.get(&a).is_some_and(|next| {
                next.iter()
                    .any(|&b| ring_bonds.contains(&(a.min(b), a.max(b))))
            });
            match ring_count.get(&a) {
                None => text.push_str("&!R"),
                Some(_) if !ring_bond_in_core => text.push_str("&R"),
                Some(&(1, size)) => text.push_str(&format!(";r{size},!R1")),
                Some(_) => {}
            }
        }
        text.push(']');
        text
    };
    let symbol = |order: Option<BondOrder>| match order {
        Some(BondOrder::Double) => "=",
        Some(BondOrder::Triple) => "#",
        Some(BondOrder::Quadruple) => "$",
        Some(BondOrder::Aromatic) => ":",
        _ => "-",
    };
    let bond_text = |a: usize, b: usize| {
        let mut text = match options.bonds {
            BondComparison::Any => String::from("~"),
            BondComparison::Order | BondComparison::AromaticAsSingle => {
                let seen = observed
                    .get(&(a.min(b), a.max(b)))
                    .filter(|v| !v.is_empty());
                match seen {
                    Some(orders) => {
                        let mut parts: Vec<&str> = Vec::new();
                        for &o in orders {
                            let s = symbol(Some(o));
                            if !parts.contains(&s) {
                                parts.push(s);
                            }
                        }
                        parts.join(",")
                    }
                    None => String::from(symbol(order(a, b))),
                }
            }
        };
        if options.ring_matches_ring_only {
            // `&` binds tighter than `,`: `-,:&@` would read as `-` or `:@`.
            let and = if text.contains(',') { ";" } else { "&" };
            text.push_str(and);
            text.push_str(if ring_bonds.contains(&(a.min(b), a.max(b))) {
                "@"
            } else {
                "!@"
            });
        }
        text
    };

    // Pass 1: depth-first discovery order, tree edges and ring-closure edges.
    let mut discovered: Vec<usize> = Vec::new();
    let mut rank: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut parent: std::collections::HashMap<usize, Option<usize>> =
        std::collections::HashMap::new();
    let mut roots = Vec::new();
    for &start in adjacency.keys() {
        if rank.contains_key(&start) {
            continue;
        }
        roots.push(start);
        let mut stack = vec![(start, None)];
        while let Some((atom, from)) = stack.pop() {
            if rank.contains_key(&atom) {
                continue;
            }
            rank.insert(atom, discovered.len());
            discovered.push(atom);
            parent.insert(atom, from);
            for &next in adjacency[&atom].iter().rev() {
                if !rank.contains_key(&next) {
                    stack.push((next, Some(atom)));
                }
            }
        }
    }
    let tree = |a: usize, b: usize| parent[&b] == Some(a) || parent[&a] == Some(b);
    // Ring-closure edges, keyed at the endpoint discovered first.
    let mut closures_at: std::collections::HashMap<usize, Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    for &(a, b) in bonds {
        if !tree(a, b) {
            let (first, second) = if rank[&a] < rank[&b] { (a, b) } else { (b, a) };
            closures_at.entry(first).or_default().push((first, second));
            closures_at.entry(second).or_default().push((first, second));
        }
    }
    for list in closures_at.values_mut() {
        list.sort_by_key(|&(x, y)| (rank[&x], rank[&y]));
    }
    let children = |a: usize| -> Vec<usize> {
        let mut c: Vec<usize> = adjacency[&a]
            .iter()
            .copied()
            .filter(|&b| parent[&b] == Some(a))
            .collect();
        c.sort_by_key(|b| rank[b]);
        c
    };

    // Pass 2: write.
    let mut out = String::new();
    let mut written = Vec::new();
    let mut open: std::collections::HashMap<(usize, usize), usize> =
        std::collections::HashMap::new();
    let mut free: BTreeSet<usize> = (1..=99_999).take(1000).collect();
    let label = |n: usize| {
        if n < 10 {
            n.to_string()
        } else {
            format!("%{n}")
        }
    };
    for (k, &root) in roots.iter().enumerate() {
        if k > 0 {
            out.push('.');
        }
        // Explicit stack of (atom, incoming bond text) frames with branch markup.
        enum Step {
            Atom(usize, String),
            Text(&'static str),
        }
        let mut stack = vec![Step::Atom(root, String::new())];
        while let Some(step) = stack.pop() {
            match step {
                Step::Text(t) => out.push_str(t),
                Step::Atom(atom, incoming) => {
                    out.push_str(&incoming);
                    out.push_str(&atom_text(atom));
                    written.push(atom);
                    for &(first, second) in
                        closures_at.get(&atom).map(|v| v.as_slice()).unwrap_or(&[])
                    {
                        if atom == first {
                            let n = *free.iter().next().expect("ring labels left");
                            free.remove(&n);
                            open.insert((first, second), n);
                            out.push_str(&label(n));
                        } else if let Some(n) = open.remove(&(first, second)) {
                            // The bond goes on the closing digit, as RDKit writes it.
                            out.push_str(&bond_text(first, second));
                            out.push_str(&label(n));
                            free.insert(n);
                        }
                    }
                    let kids = children(atom);
                    // Push in reverse: the last child continues the chain,
                    // earlier ones are parenthesised branches.
                    for (i, &child) in kids.iter().enumerate().rev() {
                        let text = bond_text(atom, child);
                        if i + 1 < kids.len() {
                            stack.push(Step::Text(")"));
                            stack.push(Step::Atom(child, text));
                            stack.push(Step::Text("("));
                        } else {
                            stack.push(Step::Atom(child, text));
                        }
                    }
                }
            }
        }
    }
    (out, written)
}

pub trait CipConfigs {
    /// One entry per atom, parallel to `atomic_numbers()`.
    fn cip_configs(&self) -> Vec<CipConfig>;

    /// Stereochemistry CIP does not describe — octahedral,
    /// trigonal-bipyramidal, square-planar and allene centres — one entry per
    /// atom, parallel to `atomic_numbers()`.
    ///
    /// A shorter (or empty) result is read as [`HigherStereo::None`] for the
    /// missing atoms, so an implementation with no higher-order stereo to
    /// report can leave this alone.
    fn higher_order_stereo(&self) -> Vec<HigherStereo> {
        Vec::new()
    }
}

impl CipConfigs for MolecularGraph {
    fn cip_configs(&self) -> Vec<CipConfig> {
        self.assign_cip_configs()
    }

    /// Reads the canonical chirality classes and keeps the four that CIP says
    /// nothing about.
    ///
    /// Canonization is expensive — far more so than the rest of building a
    /// `Graph` — and these geometries are rare, so the molecule is scanned
    /// first and canonized only if it actually contains one.
    fn higher_order_stereo(&self) -> Vec<HigherStereo> {
        let Some(classes) = self.chiral_classes() else {
            return Vec::new();
        };
        let has_higher_order = classes.iter().any(|class| {
            matches!(
                class,
                ChiralClass::OH(_) | ChiralClass::TB(_) | ChiralClass::SP(_) | ChiralClass::AL(_)
            )
        });
        if !has_higher_order {
            return Vec::new();
        }

        canonical_chiral_classes(self)
            .into_iter()
            .map(|class| match class {
                ChiralClass::OH(n) => HigherStereo::Octahedral(n),
                ChiralClass::TB(n) => HigherStereo::TrigonalBipyramidal(n),
                ChiralClass::SP(n) => HigherStereo::SquarePlanar(n),
                ChiralClass::AL(n) => HigherStereo::Allene(n),
                _ => HigherStereo::None,
            })
            .collect()
    }
}

impl CipConfigs for MolecularGeometry {
    /// CIP assignment is only implemented for [`MolecularGraph`], so 3D
    /// molecules fall back to no descriptors: their stereocentres are still
    /// distinguished from non-stereocentres (via
    /// [`crate::molecule::graph::AtomLabel`]), but R is not distinguished
    /// from S. Convert to a [`MolecularGraph`] first if that matters.
    fn cip_configs(&self) -> Vec<CipConfig> {
        vec![CipConfig::None; self.atomic_numbers().len()]
    }
}

/// Finds a maximum common **edge** subgraph between `mol_a` and `mol_b` —
/// the same guarantee as [`super::mces::find_maximum_common_edge_subgraph`],
/// reached via McSplit's tighter bound instead of a clique reduction (see
/// the module docs). This is the recommended default.
///
/// Returns `None` if the molecules share no bond at all.
pub fn find_maximum_common_edge_subgraph<T: Molecule + CipConfigs>(
    mol_a: &T,
    mol_b: &T,
) -> Option<MaximumCommonEdgeSubgraph> {
    find_maximum_common_edge_subgraph_with_timeout(mol_a, mol_b, None)
        .expect("an unlimited search cannot time out")
}

/// Edge search with a cooperative wall-clock budget, including preprocessing.
/// Zero expires immediately; `None` is unlimited. Checks inside the search and
/// between preprocessing/reconstruction stages abort with [`SearchTimeout`],
/// never with a result falsely presented as optimal. Individual chemistry
/// preprocessing operations are not preemptible, so this is not a hard deadline.
pub fn find_maximum_common_edge_subgraph_with_timeout<T: Molecule + CipConfigs>(
    mol_a: &T,
    mol_b: &T,
    timeout: Option<Duration>,
) -> Result<Option<MaximumCommonEdgeSubgraph>, SearchTimeout> {
    let budget = Budget::new(timeout);
    budget.check()?;
    let g1 = Graph::from_molecule(mol_a);
    budget.check()?;
    let g2 = Graph::from_molecule(mol_b);
    budget.check()?;
    let lg1 = LineGraph::from_graph(&g1, &budget)?;
    let lg2 = LineGraph::from_graph(&g2, &budget)?;

    let matched_bonds = search::search(&lg1, &lg2, &budget)?;
    if matched_bonds.is_empty() {
        return Ok(None);
    }

    let (atom_pairs, bond_pairs) =
        reconstruct::resolve(&g1, &g2, &matched_bonds, &lg1.endpoints, &lg2.endpoints);

    let bond_mapping: Vec<BondMapping> = bond_pairs
        .iter()
        .map(|&((a1, a2), (b1, b2))| BondMapping {
            bond_a: (g1.original_index[a1], g1.original_index[a2]),
            bond_b: (g2.original_index[b1], g2.original_index[b2]),
        })
        .collect();

    let atom_mapping: Vec<AtomMapping> = atom_pairs
        .iter()
        .map(|&(a, b)| {
            let atom_a = g1.original_index[a];
            let atom_b = g2.original_index[b];
            AtomMapping {
                atom_a,
                atom_b,
                atomic_number: mol_a.atomic_numbers()[atom_a],
            }
        })
        .collect();

    budget.check()?;
    Ok(Some(MaximumCommonEdgeSubgraph {
        atom_mapping,
        bond_mapping,
    }))
}

/// The common substructure shared by three or more molecules, reported in
/// the first molecule's atom indices.
#[derive(Debug, Clone)]
pub struct CommonSubstructure {
    pub num_atoms: usize,
    pub num_bonds: usize,
    /// Atoms of `molecules[0]` that make up the common substructure.
    pub reference_atoms: Vec<usize>,
    /// Bonds of `molecules[0]` that make up it, as atom-index pairs.
    pub reference_bonds: Vec<(usize, usize)>,
}

/// Finds the largest connected substructure shared by **all** of
/// `molecules` (2 or more): the most bonds, in one piece, that every
/// molecule holds, under the same atom and bond comparison as
/// [`find_maximum_common_edge_subgraph`].
///
/// Unlike the pairwise search this one does not combine separate pieces. A
/// core shared across a series is a scaffold, and pieces scattered over
/// several molecules rarely mean anything; they also make the search
/// expensive, since every way of placing every piece in every molecule has
/// to be ruled out. This is [`find_common_core`] with
/// [`McsOptions::connected`] set, so the size does not depend on the order
/// of `molecules`; which of several equally large cores is returned may.
///
/// Returns `None` if fewer than 2 molecules are given, or they share no bond.
pub fn find_common_edge_subgraph_multi<T: Molecule + CipConfigs>(
    molecules: &[T],
) -> Option<CommonSubstructure> {
    find_common_edge_subgraph_multi_with_timeout(molecules, None)
        .expect("an unlimited search cannot time out")
}

/// [`find_common_edge_subgraph_multi`] with one budget shared by every step.
/// On expiry returns [`SearchTimeout`], never a substructure that may not be
/// the largest. See [`find_maximum_common_edge_subgraph_with_timeout`] for
/// the cooperative deadline semantics. Fewer than two inputs returns `Ok(None)`.
pub fn find_common_edge_subgraph_multi_with_timeout<T: Molecule + CipConfigs>(
    molecules: &[T],
    timeout: Option<Duration>,
) -> Result<Option<CommonSubstructure>, SearchTimeout> {
    if molecules.len() < 2 {
        return Ok(None);
    }
    let options = McsOptions {
        connected: true,
        ..McsOptions::default()
    };
    let Some(core) = find_common_core(molecules, &options, timeout) else {
        return Ok(None);
    };
    if core.timed_out {
        return Err(SearchTimeout);
    }
    if core.reference_bonds.is_empty() {
        return Ok(None);
    }
    Ok(Some(CommonSubstructure {
        num_atoms: core.reference_atoms.len(),
        num_bonds: core.reference_bonds.len(),
        reference_atoms: core.reference_atoms,
        reference_bonds: core.reference_bonds,
    }))
}

/// Finds a maximum common **induced** subgraph between `mol_a` and `mol_b`
/// — a different, stricter guarantee than
/// [`find_maximum_common_edge_subgraph`]'s; see the module docs for how they
/// diverge and when each is the right question to ask.
///
/// Returns `None` if the molecules share no bond at all (an induced match
/// consisting only of mutually-unbonded atoms isn't a meaningful structural
/// overlap, so it's filtered out the same way an edge-subgraph match with no
/// bonds would be).
pub fn find_maximum_common_induced_subgraph<T: Molecule + CipConfigs>(
    mol_a: &T,
    mol_b: &T,
) -> Option<MaximumCommonEdgeSubgraph> {
    find_maximum_common_induced_subgraph_with_timeout(mol_a, mol_b, None)
        .expect("an unlimited search cannot time out")
}

/// Induced search with the same cooperative deadline semantics as
/// [`find_maximum_common_edge_subgraph_with_timeout`].
pub fn find_maximum_common_induced_subgraph_with_timeout<T: Molecule + CipConfigs>(
    mol_a: &T,
    mol_b: &T,
    timeout: Option<Duration>,
) -> Result<Option<MaximumCommonEdgeSubgraph>, SearchTimeout> {
    let budget = Budget::new(timeout);
    budget.check()?;
    let g1 = Graph::from_molecule(mol_a);
    budget.check()?;
    let g2 = Graph::from_molecule(mol_b);
    budget.check()?;
    // A matched atom with no matched bond is not part of any shared
    // substructure, so only atoms on a matched bond count.
    let matched = search::search_bonded(&g1, &g2, &budget)?;
    let result = induced_result(mol_a, &g1, &g2, &matched);
    budget.check()?;
    Ok(result)
}

fn induced_result<T: Molecule>(
    mol_a: &T,
    g1: &Graph,
    g2: &Graph,
    matched: &[(usize, usize)],
) -> Option<MaximumCommonEdgeSubgraph> {
    let mut bond_mapping = Vec::new();
    for i in 0..matched.len() {
        for j in (i + 1)..matched.len() {
            let (a1, b1) = matched[i];
            let (a2, b2) = matched[j];
            let order_a = g1.bond_order(a1, a2);
            if order_a.is_some() && order_a == g2.bond_order(b1, b2) {
                bond_mapping.push(BondMapping {
                    bond_a: (g1.original_index[a1], g1.original_index[a2]),
                    bond_b: (g2.original_index[b1], g2.original_index[b2]),
                });
            }
        }
    }

    if bond_mapping.is_empty() {
        return None;
    }

    let bonded_atoms_a: HashSet<usize> = bond_mapping
        .iter()
        .flat_map(|b| [b.bond_a.0, b.bond_a.1])
        .collect();

    let atom_mapping: Vec<AtomMapping> = matched
        .iter()
        .map(|&(a, b)| (g1.original_index[a], g2.original_index[b]))
        .filter(|(a, _)| bonded_atoms_a.contains(a))
        .map(|(a, b)| AtomMapping {
            atom_a: a,
            atom_b: b,
            atomic_number: mol_a.atomic_numbers()[a],
        })
        .collect();

    Some(MaximumCommonEdgeSubgraph {
        atom_mapping,
        bond_mapping,
    })
}
