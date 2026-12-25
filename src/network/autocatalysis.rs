//! Autocatalytic cores of a reaction network.
//!
//! A submatrix `S[X', R']` of the stoichiometric matrix is *autocatalytic*
//! if every reaction in `R'` consumes and produces a species of `X'`, and
//! some positive flux `v > 0` gives `S[X', R'] v > 0`: run at those rates,
//! the reactions make more of every species in `X'` than they use. An
//! *autocatalytic core* is an autocatalytic submatrix with no autocatalytic
//! proper submatrix (Blokhuis, Lacoste & Nghe 2020, PNAS 117, 25230). Every
//! core is square: each species is the only reactant from `X'` of exactly
//! one reaction, the core's *child selection*, and so the columns can be
//! ordered to give a Metzler matrix with a negative diagonal. A core means
//! exponential growth under any kinetics that increases with its
//! reactants (Vassena 2024), whatever the food: unlike a hyperflow it asks
//! for no target and no inputs, so pass its reactions to
//! [`crate::network::hyperflow`] to check that given food can feed it.
//!
//! The enumeration follows Golnik, Gatter, Stadler & Vassena (2025),
//! arXiv:2511.18883, and its follow-up, Golnik, Gatter, Vassena & Stadler
//! (2026), doi:10.21203/rs.3.rs-8659930/v1, on the bipartite König graph:
//! species → reaction for each reactant, reaction → species for each
//! product. Cores are exactly the induced *fluffles* of that graph that are
//! Hurwitz-unstable, and every induced fluffle is a union of *MR-chordless*
//! elementary circuits: circuits with no edge from one of their species to
//! one of their reactions other than their own.
//!
//! 1. MR-chordless circuits are listed directly, without listing all
//!    circuits, by a depth-first search from each stem `x → r → y` that
//!    counts, per reaction, its reactants on the path and, per species,
//!    the path reactions it feeds. A circuit that is already autocatalytic
//!    is a core and is not extended, since anything containing it is
//!    autocatalytic too.
//! 2. The non-autocatalytic circuits are merged breadth-first into larger
//!    fluffles (Alg. 1 of the 2025 paper). A union of a fluffle `G` and a
//!    circuit `C` is again a fluffle iff `∅ ≠ V(G) ∩ V(C) = V(E₁(G) ∩
//!    E₁(C))`, with `E₁` the species → reaction edges. A union is kept only
//!    if it is induced (each of its reactions has exactly one reactant among
//!    its species, so its matrix is Metzler); an autocatalytic one is a core
//!    candidate and is not merged further.
//! 3. Candidates whose species and reactions contain another candidate's
//!    are dropped.
//!
//! The instability test is exact integer arithmetic: the signs of the
//! leading principal minors, by fraction-free elimination.
//!
//! The theory assumes no species is reactant and product of the same
//! reaction. Such a reaction, `A + X → 2X` say, is split through an
//! intermediate, `A + X → I`, `I → 2X`, which preserves autocatalysis
//! (Sect. 2 of the 2025 paper). Cores are reported in terms of the original
//! reactions, without intermediates.

use crate::network::NetworkError;
use crate::network::hyperflow::FlowNetwork;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Limits for [`autocatalytic_cores`].
#[derive(Clone, Debug, Default)]
pub struct CoreOptions {
    /// Species left out of the network, by index: food and small molecules
    /// such as formaldehyde or water that would otherwise join every cycle.
    pub exclude: Vec<usize>,
    /// The largest core to look for, in reactions after splitting
    /// (a reaction with a species on both sides counts twice). With a
    /// bound, the result is exactly the cores up to that size; without, all
    /// cores.
    pub max_reactions: Option<usize>,
    /// The most fluffles to find before giving up with an error, elementary
    /// circuits included. This bounds memory. The time is bounded only
    /// through `max_reactions`: a search may follow many paths that close no
    /// circuit.
    pub max_fluffles: Option<usize>,
}

/// One autocatalytic core.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub struct AutocatalyticCore {
    /// Its species, as network indices, ascending.
    pub species: Vec<usize>,
    /// Its reactions, as network indices, ascending.
    pub reactions: Vec<usize>,
    /// The child selection: each species with the core reaction it is the
    /// core reactant of, by species.
    pub selection: Vec<(usize, usize)>,
}

/// The König graph of a network after excluding species and splitting
/// reactions that have a species on both sides.
struct Konig {
    /// Per reaction node: reactants with stoichiometry, by species.
    reactants: Vec<Vec<(usize, u32)>>,
    /// Per reaction node: products with stoichiometry, by species.
    products: Vec<Vec<(usize, u32)>>,
    /// Per species node: the reaction nodes it is a reactant of, ascending.
    consumers: Vec<Vec<usize>>,
    /// Per species node: the reaction nodes it is a product of, ascending.
    producers: Vec<Vec<usize>>,
    /// Per reaction node: the network reaction it comes from.
    origin: Vec<usize>,
    /// The number of network species; species nodes from here on are
    /// intermediates of split reactions.
    network_species: usize,
}

fn tally(species: &[usize], excluded: &[bool]) -> Vec<(usize, u32)> {
    let mut counts: Vec<(usize, u32)> = Vec::new();
    let mut sorted: Vec<usize> = species.iter().copied().filter(|&s| !excluded[s]).collect();
    sorted.sort_unstable();
    for s in sorted {
        match counts.last_mut() {
            Some((last, n)) if *last == s => *n += 1,
            _ => counts.push((s, 1)),
        }
    }
    counts
}

impl Konig {
    fn new(net: &FlowNetwork, exclude: &[usize]) -> Result<Self, NetworkError> {
        let n = net.species.len();
        let mut excluded = vec![false; n];
        for &s in exclude {
            *excluded.get_mut(s).ok_or(NetworkError::SpeciesIndex(s))? = true;
        }
        let mut graph = Konig {
            reactants: Vec::new(),
            products: Vec::new(),
            consumers: Vec::new(),
            producers: Vec::new(),
            origin: Vec::new(),
            network_species: n,
        };
        let mut species = n;
        for (r, reaction) in net.reactions.iter().enumerate() {
            if let Some(&s) = reaction
                .reactants
                .iter()
                .chain(&reaction.products)
                .find(|&&s| s >= n)
            {
                return Err(NetworkError::Invalid(format!(
                    "reaction {r} names species {s}, but there are {n}"
                )));
            }
            let reactants = tally(&reaction.reactants, &excluded);
            let products = tally(&reaction.products, &excluded);
            // A reaction without a reactant or a product left is on no circuit.
            if reactants.is_empty() || products.is_empty() {
                continue;
            }
            let catalysed = reactants
                .iter()
                .any(|&(s, _)| products.binary_search_by_key(&s, |&(p, _)| p).is_ok());
            if catalysed {
                let intermediate = species;
                species += 1;
                graph.add(reactants, vec![(intermediate, 1)], r);
                graph.add(vec![(intermediate, 1)], products, r);
            } else {
                graph.add(reactants, products, r);
            }
        }
        graph.consumers = vec![Vec::new(); species];
        graph.producers = vec![Vec::new(); species];
        for q in 0..graph.reaction_count() {
            for &(s, _) in &graph.reactants[q] {
                graph.consumers[s].push(q);
            }
            for &(s, _) in &graph.products[q] {
                graph.producers[s].push(q);
            }
        }
        Ok(graph)
    }

    fn add(&mut self, reactants: Vec<(usize, u32)>, products: Vec<(usize, u32)>, origin: usize) {
        self.reactants.push(reactants);
        self.products.push(products);
        self.origin.push(origin);
    }

    fn species_count(&self) -> usize {
        self.consumers.len()
    }

    fn reaction_count(&self) -> usize {
        self.reactants.len()
    }

    fn produces(&self, q: usize, s: usize) -> bool {
        self.products[q]
            .binary_search_by_key(&s, |&(p, _)| p)
            .is_ok()
    }

    /// The net change of species `s` in one firing of reaction node `q`.
    fn net(&self, s: usize, q: usize) -> i128 {
        let count = |side: &[(usize, u32)]| {
            side.binary_search_by_key(&s, |&(p, _)| p)
                .map_or(0, |i| i128::from(side[i].1))
        };
        count(&self.products[q]) - count(&self.reactants[q])
    }

    /// The strongly connected component of reaction node `start` in the
    /// graph without reaction nodes below `start`, as membership flags for
    /// species and reaction nodes: what reaches `start` and is reached
    /// from it.
    fn component(&self, start: usize) -> (Vec<bool>, Vec<bool>) {
        let (forward_species, forward_reactions) = self.reach(start, true);
        let (backward_species, backward_reactions) = self.reach(start, false);
        let both = |a: Vec<bool>, b: Vec<bool>| a.into_iter().zip(b).map(|(a, b)| a && b).collect();
        (
            both(forward_species, backward_species),
            both(forward_reactions, backward_reactions),
        )
    }

    /// Species and reaction nodes reached from reaction node `start`, or
    /// reaching it, without passing a reaction node below `start`.
    fn reach(&self, start: usize, forward: bool) -> (Vec<bool>, Vec<bool>) {
        let mut species = vec![false; self.species_count()];
        let mut reactions = vec![false; self.reaction_count()];
        reactions[start] = true;
        let mut stack = vec![start];
        while let Some(q) = stack.pop() {
            let next = if forward {
                &self.products[q]
            } else {
                &self.reactants[q]
            };
            for &(s, _) in next {
                if species[s] {
                    continue;
                }
                species[s] = true;
                let reactions_of = if forward {
                    &self.consumers[s]
                } else {
                    &self.producers[s]
                };
                for &p in reactions_of {
                    if p >= start && !reactions[p] {
                        reactions[p] = true;
                        stack.push(p);
                    }
                }
            }
        }
        (species, reactions)
    }

    /// The square matrix of a child selection, columns in selection order:
    /// entry `(i, j)` is the net change of the `i`th species by the reaction
    /// selected for the `j`th.
    fn matrix(&self, selection: &[(usize, usize)]) -> Vec<Vec<i128>> {
        selection
            .iter()
            .map(|&(s, _)| selection.iter().map(|&(_, q)| self.net(s, q)).collect())
            .collect()
    }

    /// Whether an induced fluffle is autocatalytic.
    fn autocatalytic(&self, selection: &[(usize, usize)]) -> Result<bool, NetworkError> {
        hurwitz_unstable(&self.matrix(selection))
    }
}

/// Whether an irreducible Metzler matrix `a` has an eigenvalue with
/// positive real part, by exact integer arithmetic.
///
/// For a Metzler matrix that is the case iff its spectral abscissa, a real
/// eigenvalue, is positive, which for an irreducible one is equivalent to
/// some `v > 0` with `a v > 0`, i.e. to autocatalysis (Lemma 11 of the 2025
/// paper). Let `b = −a`, a Z-matrix with leading principal minors `d₁ …
/// dₙ`; `a` is stable or marginal iff `b` is an M-matrix (Berman &
/// Plemmons 1994, Nonnegative Matrices in the Mathematical Sciences,
/// ch. 6). If `b` is an M-matrix and irreducible, every proper principal
/// submatrix is a nonsingular M-matrix (a proper principal submatrix of an
/// irreducible Metzler matrix has a strictly smaller abscissa), so
/// `d₁ … dₙ₋₁ > 0`. Given that, `b` is an M-matrix iff its Schur complement
/// on the leading block, `dₙ / dₙ₋₁`, is nonnegative. Hence `a` is
/// unstable iff `dₖ ≤ 0` for some `k < n`, or `dₙ < 0`.
///
/// The minors are the pivots of fraction-free Gaussian elimination
/// (Bareiss 1968, Math. Comp. 22, 565), stopped at the first nonpositive
/// one; every division is exact. `O(n³)`. Errors if an intermediate value
/// overflows `i128`, far beyond any core of stoichiometric integers.
fn hurwitz_unstable(a: &[Vec<i128>]) -> Result<bool, NetworkError> {
    let n = a.len();
    let mut m: Vec<Vec<i128>> = a
        .iter()
        .map(|row| row.iter().map(|&x| -x).collect())
        .collect();
    let overflow = || NetworkError::Limit("integer overflow in the autocatalysis test".into());
    let mut previous: i128 = 1;
    for k in 0..n {
        let d = m[k][k];
        if k + 1 == n {
            return Ok(d < 0);
        }
        if d <= 0 {
            return Ok(true);
        }
        for i in k + 1..n {
            for j in k + 1..n {
                let value = m[i][j]
                    .checked_mul(d)
                    .and_then(|x| x.checked_sub(m[i][k].checked_mul(m[k][j])?))
                    .ok_or_else(overflow)?;
                m[i][j] = value / previous;
            }
        }
        previous = d;
    }
    Ok(false)
}

/// What the circuit search keeps: autocatalytic circuits (cores already)
/// and the others, for assembly. Each is a child selection sorted by
/// species.
#[derive(Default)]
struct Circuits {
    autocatalytic: Vec<Vec<(usize, usize)>>,
    other: Vec<Vec<(usize, usize)>>,
}

/// The depth-first search for MR-chordless circuits through one reaction
/// node, as the lowest-numbered reaction on them.
struct Search<'a> {
    graph: &'a Konig,
    species: Vec<bool>,
    reactions: Vec<bool>,
    /// Per reaction node: its reactants on the path.
    fed: Vec<u32>,
    /// Per species node: the path reactions it is a reactant of.
    feeds: Vec<u32>,
    path: Vec<usize>,
    max_reactions: usize,
    /// The circuits found by all searches so far, and the most allowed.
    found: &'a AtomicUsize,
    max_found: usize,
}

impl Search<'_> {
    fn push_species(&mut self, s: usize) {
        for &q in &self.graph.consumers[s] {
            self.fed[q] += 1;
        }
        self.path.push(s);
    }

    fn push_reaction(&mut self, q: usize) {
        for &(s, _) in &self.graph.reactants[q] {
            self.feeds[s] += 1;
        }
        self.path.push(q);
    }

    fn pop(&mut self) {
        let last = self.path.len() - 1;
        let v = self.path.pop().expect("path is never empty here");
        if last.is_multiple_of(2) {
            for &q in &self.graph.consumers[v] {
                self.fed[q] -= 1;
            }
        } else {
            for &(s, _) in &self.graph.reactants[v] {
                self.feeds[s] -= 1;
            }
        }
    }

    /// The circuit closed by reaction node `q`, as a child selection.
    fn selection(&self, q: usize) -> Vec<(usize, usize)> {
        let mut selection: Vec<(usize, usize)> = self
            .path
            .chunks(2)
            .map(|pair| (pair[0], *pair.get(1).unwrap_or(&q)))
            .collect();
        selection.sort_unstable();
        selection
    }

    /// Every MR-chordless circuit whose lowest reaction is `start`.
    ///
    /// The path alternates species and reactions, from the stem `x → start
    /// → y`. A reaction may follow the last species only if no earlier
    /// path species is one of its reactants (`fed == 1`), and a species may
    /// follow a reaction only if it is a reactant of no path reaction
    /// (`feeds == 0`). So no edge species → reaction joins two path
    /// vertices except along the path, and a reaction that also makes `x`
    /// closes an MR-chordless circuit. Every such circuit through the stem
    /// is found once: its own edges always pass both tests (Thm. 5 of the
    /// 2026 paper). Reaction → species chords are allowed, so the path goes
    /// on past a closing reaction unless the circuit is autocatalytic.
    fn run(&mut self, start: usize, out: &mut Circuits) -> Result<(), NetworkError> {
        let graph = self.graph;
        for &(x, _) in &graph.reactants[start] {
            if !self.species[x] {
                continue;
            }
            for &(y, _) in &graph.products[start] {
                if !self.species[y] {
                    continue;
                }
                self.push_species(x);
                self.push_reaction(start);
                self.push_species(y);
                if self.fed[start] == 1 {
                    self.extend(x, out)?;
                }
                self.pop();
                self.pop();
                self.pop();
            }
        }
        Ok(())
    }

    fn extend(&mut self, x: usize, out: &mut Circuits) -> Result<(), NetworkError> {
        let graph = self.graph;
        let last = *self.path.last().expect("the stem is on the path");
        let reactions_on_path = self.path.len() / 2;
        if self.path.len() % 2 == 1 {
            if reactions_on_path >= self.max_reactions {
                return Ok(());
            }
            for &q in &graph.consumers[last] {
                if !self.reactions[q] || self.fed[q] != 1 {
                    continue;
                }
                if graph.produces(q, x) {
                    if self.found.fetch_add(1, Ordering::Relaxed) >= self.max_found {
                        return Err(too_many(self.max_found));
                    }
                    let selection = self.selection(q);
                    if graph.autocatalytic(&selection)? {
                        out.autocatalytic.push(selection);
                        continue;
                    }
                    out.other.push(selection);
                }
                // A longer circuit needs at least one more reaction.
                if reactions_on_path + 1 < self.max_reactions {
                    self.push_reaction(q);
                    self.extend(x, out)?;
                    self.pop();
                }
            }
        } else {
            for &(s, _) in &graph.products[last] {
                if !self.species[s] || self.feeds[s] != 0 {
                    continue;
                }
                self.push_species(s);
                self.extend(x, out)?;
                self.pop();
            }
        }
        Ok(())
    }
}

fn too_many(limit: usize) -> NetworkError {
    NetworkError::Limit(format!(
        "more than {limit} fluffles; exclude more species or lower max_reactions"
    ))
}

fn circuits(
    graph: &Konig,
    max_reactions: usize,
    max_found: usize,
) -> Result<Circuits, NetworkError> {
    let count = AtomicUsize::new(0);
    let found: Vec<Result<Circuits, NetworkError>> = (0..graph.reaction_count())
        .into_par_iter()
        .map(|start| {
            let (species, reactions) = graph.component(start);
            let mut out = Circuits::default();
            let mut search = Search {
                graph,
                species,
                reactions,
                fed: vec![0; graph.reaction_count()],
                feeds: vec![0; graph.species_count()],
                path: Vec::new(),
                max_reactions,
                found: &count,
                max_found,
            };
            search.run(start, &mut out)?;
            Ok(out)
        })
        .collect();
    let mut all = Circuits::default();
    for circuits in found {
        let circuits = circuits?;
        all.autocatalytic.extend(circuits.autocatalytic);
        all.other.extend(circuits.other);
    }
    Ok(all)
}

/// A set of small integers as a bitset.
type Bits = Box<[u64]>;

fn empty(n: usize) -> Bits {
    vec![0; n.div_ceil(64)].into_boxed_slice()
}

fn insert(bits: &mut [u64], i: usize) {
    bits[i / 64] |= 1 << (i % 64);
}

fn union(a: &[u64], b: &[u64]) -> Bits {
    a.iter().zip(b).map(|(x, y)| x | y).collect()
}

fn common(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x & y).count_ones()).sum()
}

fn is_subset(a: &[u64], b: &[u64]) -> bool {
    a.iter().zip(b).all(|(x, y)| x & !y == 0)
}

fn members(bits: &[u64]) -> impl Iterator<Item = usize> + '_ {
    bits.iter().enumerate().flat_map(|(w, &word)| {
        (0..64)
            .filter(move |b| word >> b & 1 == 1)
            .map(move |b| w * 64 + b)
    })
}

/// A fluffle as bitsets of its species → reaction edges (by dense edge
/// index), species and reaction nodes. Each species has one such edge and
/// each reaction one, so all three have `size` members.
struct Fluffle {
    edges: Bits,
    species: Bits,
    reactions: Bits,
    size: u32,
}

/// Merges the non-autocatalytic circuits into larger induced fluffles,
/// returning the autocatalytic ones (Alg. 1 of the 2025 paper).
///
/// A union of fluffles `G` and `C` is a fluffle iff `∅ ≠ V(G) ∩ V(C) =
/// V(E₁(G) ∩ E₁(C))`. The shared edges always lie inside the shared
/// vertices, and in a fluffle distinct edges have distinct species and
/// distinct reactions, so the condition is that the numbers of shared
/// edges, shared species and shared reactions are equal and positive.
fn assemble(
    graph: &Konig,
    circuits: &[Vec<(usize, usize)>],
    autocatalytic_circuits: usize,
    options: &CoreOptions,
    max_reactions: usize,
) -> Result<Vec<Vec<(usize, usize)>>, NetworkError> {
    let mut edge_index: HashMap<(usize, usize), usize> = HashMap::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for c in circuits {
        for &e in c {
            edge_index.entry(e).or_insert_with(|| {
                edges.push(e);
                edges.len() - 1
            });
        }
    }
    let (ns, nq) = (graph.species_count(), graph.reaction_count());
    let fluffle = |selection: &[(usize, usize)]| {
        let mut f = Fluffle {
            edges: empty(edges.len()),
            species: empty(ns),
            reactions: empty(nq),
            size: selection.len() as u32,
        };
        for &(s, q) in selection {
            insert(&mut f.edges, edge_index[&(s, q)]);
            insert(&mut f.species, s);
            insert(&mut f.reactions, q);
        }
        f
    };
    let circuits: Vec<Fluffle> = circuits.iter().map(|c| fluffle(c)).collect();
    let mut by_edge: Vec<Vec<usize>> = vec![Vec::new(); edges.len()];
    for (i, c) in circuits.iter().enumerate() {
        for e in members(&c.edges) {
            by_edge[e].push(i);
        }
    }
    let reactant_sets: Vec<Bits> = graph
        .reactants
        .iter()
        .map(|reactants| {
            let mut bits = empty(ns);
            for &(s, _) in reactants {
                insert(&mut bits, s);
            }
            bits
        })
        .collect();

    let mut seen: HashSet<Bits> = circuits.iter().map(|c| c.edges.clone()).collect();
    let mut queue: VecDeque<Fluffle> = circuits
        .iter()
        .map(|c| Fluffle {
            edges: c.edges.clone(),
            species: c.species.clone(),
            reactions: c.reactions.clone(),
            size: c.size,
        })
        .collect();
    // The last fluffle each circuit was paired with, to pair it only once.
    let mut paired = vec![usize::MAX; circuits.len()];
    let mut found = Vec::new();
    let mut round = 0;
    while let Some(g) = queue.pop_front() {
        round += 1;
        for e in members(&g.edges) {
            for &i in &by_edge[e] {
                if paired[i] == round {
                    continue;
                }
                paired[i] = round;
                let c = &circuits[i];
                let shared = common(&g.edges, &c.edges);
                if shared == c.size
                    || shared == g.size
                    || common(&g.species, &c.species) != shared
                    || common(&g.reactions, &c.reactions) != shared
                {
                    continue;
                }
                if (g.size + c.size - shared) as usize > max_reactions {
                    continue;
                }
                let union_edges = union(&g.edges, &c.edges);
                if seen.contains(&union_edges) {
                    continue;
                }
                let species = union(&g.species, &c.species);
                let reactions = union(&g.reactions, &c.reactions);
                // Induced: each reaction has exactly one reactant among the
                // species, so the matrix is Metzler.
                if !members(&reactions).all(|q| common(&reactant_sets[q], &species) == 1) {
                    continue;
                }
                seen.insert(union_edges.clone());
                if let Some(limit) = options.max_fluffles
                    && autocatalytic_circuits + seen.len() > limit
                {
                    return Err(too_many(limit));
                }
                let mut selection: Vec<(usize, usize)> =
                    members(&union_edges).map(|e| edges[e]).collect();
                selection.sort_unstable();
                if graph.autocatalytic(&selection)? {
                    found.push(selection);
                } else {
                    queue.push_back(Fluffle {
                        edges: union_edges,
                        species,
                        reactions,
                        size: g.size + c.size - shared,
                    });
                }
            }
        }
    }
    Ok(found)
}

/// The inclusion-minimal candidates. A core's vertices fix its child
/// selection, so containment of vertex sets is containment of submatrices.
/// Kept candidates are filed under their lowest reaction, so a candidate
/// is compared only with those whose lowest reaction it has.
fn minimal(graph: &Konig, mut candidates: Vec<Vec<(usize, usize)>>) -> Vec<Vec<(usize, usize)>> {
    candidates.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    candidates.dedup();
    let (ns, nq) = (graph.species_count(), graph.reaction_count());
    type Kept = (Bits, Bits, Vec<(usize, usize)>);
    let mut kept: Vec<Kept> = Vec::new();
    let mut by_lowest: Vec<Vec<usize>> = vec![Vec::new(); nq];
    for c in candidates {
        let (mut species, mut reactions) = (empty(ns), empty(nq));
        for &(s, q) in &c {
            insert(&mut species, s);
            insert(&mut reactions, q);
        }
        let contains_kept = members(&reactions).any(|q| {
            by_lowest[q].iter().any(|&k| {
                let (s, r, _) = &kept[k];
                is_subset(s, &species) && is_subset(r, &reactions)
            })
        });
        if contains_kept {
            continue;
        }
        let lowest = members(&reactions)
            .next()
            .expect("a candidate has a reaction");
        by_lowest[lowest].push(kept.len());
        kept.push((species, reactions, c));
    }
    kept.into_iter().map(|(_, _, c)| c).collect()
}

/// The autocatalytic cores of a network, with the species in
/// `options.exclude` left out, ordered by size and then by species.
///
/// Exponential in the worst case, like any enumeration of circuits; bound
/// it with `options.max_reactions` on large networks.
///
/// # Errors
/// If an excluded or reaction species is not in the network, if there are
/// more than `options.max_fluffles` fluffles, or on integer overflow in
/// the autocatalysis test.
pub fn autocatalytic_cores(
    net: &FlowNetwork,
    options: &CoreOptions,
) -> Result<Vec<AutocatalyticCore>, NetworkError> {
    let graph = Konig::new(net, &options.exclude)?;
    let max_reactions = options.max_reactions.unwrap_or(usize::MAX);
    let max_found = options.max_fluffles.unwrap_or(usize::MAX);
    let circuits = circuits(&graph, max_reactions, max_found)?;
    let autocatalytic_circuits = circuits.autocatalytic.len();
    let mut candidates = circuits.autocatalytic;
    candidates.extend(assemble(
        &graph,
        &circuits.other,
        autocatalytic_circuits,
        options,
        max_reactions,
    )?);
    let kept = minimal(&graph, candidates);

    let mut cores: Vec<AutocatalyticCore> = kept
        .into_iter()
        .map(|selection| {
            let selection: Vec<(usize, usize)> = selection
                .into_iter()
                .filter(|&(s, _)| s < graph.network_species)
                .map(|(s, q)| (s, graph.origin[q]))
                .collect();
            let species = selection.iter().map(|&(s, _)| s).collect();
            let mut reactions: Vec<usize> = selection.iter().map(|&(_, r)| r).collect();
            reactions.sort_unstable();
            reactions.dedup();
            AutocatalyticCore {
                species,
                reactions,
                selection,
            }
        })
        .collect();
    cores.sort_by(|a, b| {
        (a.reactions.len(), &a.species, &a.reactions).cmp(&(
            b.reactions.len(),
            &b.species,
            &b.reactions,
        ))
    });
    Ok(cores)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn net(n: usize, reactions: &[(&[usize], &[usize])]) -> FlowNetwork {
        FlowNetwork {
            species: (0..n).map(|i| format!("S{i}")).collect(),
            reactions: reactions
                .iter()
                .map(|(r, p)| crate::network::hyperflow::FlowReaction {
                    reactants: r.to_vec(),
                    products: p.to_vec(),
                    label: String::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn instability_matches_the_spectrum() {
        // [-1 2; 1 -1]: eigenvalues -1 ± √2.
        assert!(hurwitz_unstable(&[vec![-1, 2], vec![1, -1]]).unwrap());
        // [-1 1; 1 -1]: eigenvalues 0 and -2, marginal.
        assert!(!hurwitz_unstable(&[vec![-1, 1], vec![1, -1]]).unwrap());
        // [-2 1; 1 -2]: stable.
        assert!(!hurwitz_unstable(&[vec![-2, 1], vec![1, -2]]).unwrap());
        assert!(hurwitz_unstable(&[vec![1]]).unwrap());
        assert!(!hurwitz_unstable(&[vec![-1]]).unwrap());
        // A three-cycle with gain 2: eigenvalues -1 + 2^(1/3) ω^k.
        let a = vec![vec![-1, 0, 2], vec![1, -1, 0], vec![0, 1, -1]];
        assert!(hurwitz_unstable(&a).unwrap());
        let a = vec![vec![-1, 0, 1], vec![1, -1, 0], vec![0, 1, -1]];
        assert!(!hurwitz_unstable(&a).unwrap());
    }

    #[test]
    fn a_replicator_is_a_core_through_its_intermediate() {
        // A + X → 2X with the food A left out.
        let n = net(2, &[(&[0, 1], &[1, 1])]);
        let options = CoreOptions {
            exclude: vec![0],
            ..Default::default()
        };
        let cores = autocatalytic_cores(&n, &options).unwrap();
        assert_eq!(
            cores,
            vec![AutocatalyticCore {
                species: vec![1],
                reactions: vec![0],
                selection: vec![(1, 0)],
            }]
        );
        // Without A left out it is still the only core.
        assert_eq!(
            autocatalytic_cores(&n, &CoreOptions::default())
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn a_two_step_cycle_with_gain_is_a_core() {
        // X → Y, Y → 2X.
        let n = net(2, &[(&[0], &[1]), (&[1], &[0, 0])]);
        let cores = autocatalytic_cores(&n, &CoreOptions::default()).unwrap();
        assert_eq!(cores.len(), 1);
        assert_eq!(cores[0].species, vec![0, 1]);
        assert_eq!(cores[0].selection, vec![(0, 0), (1, 1)]);
        // X → Y, Y → X conserves and is no core.
        let n = net(2, &[(&[0], &[1]), (&[1], &[0])]);
        assert!(
            autocatalytic_cores(&n, &CoreOptions::default())
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn a_chorded_circuit_is_not_a_candidate() {
        // X → Y, X + Y → 3X. Split, the second is X + Y → I, I → 3X; the
        // circuit through Y has the chord X → (X + Y → I), so the only core
        // is X with the second reaction, Y acting as its food.
        let n = net(2, &[(&[0], &[1]), (&[0, 1], &[0, 0, 0])]);
        let cores = autocatalytic_cores(&n, &CoreOptions::default()).unwrap();
        assert_eq!(
            cores,
            vec![AutocatalyticCore {
                species: vec![0],
                reactions: vec![1],
                selection: vec![(0, 1)],
            }]
        );
    }

    #[test]
    fn bad_indices_are_errors() {
        let n = net(1, &[(&[0], &[3])]);
        assert!(autocatalytic_cores(&n, &CoreOptions::default()).is_err());
        let n = net(1, &[(&[0], &[0])]);
        let options = CoreOptions {
            exclude: vec![5],
            ..Default::default()
        };
        assert!(autocatalytic_cores(&n, &options).is_err());
    }
}
