use super::budget::{Budget, SearchTimeout};
use super::rings::RingSets;
use rustc_hash::FxHashMap;
use std::hash::Hash;

/// The minimal interface [`search`] needs: a labelled graph on compact
/// `0..len()` vertex indices. Implemented once for the plain atom graph
/// ([`super::graph::Graph`] — vertex = atom, edge label = bond order) and
/// once for its line graph ([`super::line_graph::LineGraph`] — vertex =
/// bond, edge label = shared atom), so the same search (and its
/// branch-and-bound bound) drives both maximum-common-*induced*-subgraph and
/// maximum-common-*edge*-subgraph search without duplicating the algorithm.
pub(super) trait McsplitGraph {
    type NodeLabel: Copy + Eq + Hash;
    type EdgeLabel: Copy + Eq + Hash;
    /// Whether [`McsplitGraph::pin`] can reject a pairing the labels allow,
    /// which narrows when a pair is free (see [`free_pair`]).
    const PINNED: bool = false;

    fn len(&self) -> usize;
    fn node_label(&self, index: usize) -> Self::NodeLabel;
    /// The label of the edge between `a` and `b`, or `None` if they aren't
    /// adjacent.
    fn edge_label(&self, a: usize, b: usize) -> Option<Self::EdgeLabel>;
    /// How many vertices `index` is adjacent to. Used only to order the
    /// search (see [`select_bidomain`]); it never affects which mappings are
    /// considered valid.
    fn degree(&self, index: usize) -> usize;
    /// A class shared by vertices that a symmetry of the graph swaps while
    /// fixing everything else, such as the bonds to the three fluorines of a
    /// CF3 group. Mapping a vertex to one or another member of a class gives
    /// the same search below, so only one is tried. `None` for no class.
    fn twin(&self, _index: usize) -> Option<usize> {
        None
    }
    /// Records in `pins` what mapping `v` to `w` requires beyond the vertex
    /// and edge labels, given the vertices already mapped (`partner[u]` is
    /// the partner of `u`, or [`UNMAPPED`]), and whether that agrees with
    /// what is pinned already. Pins only accumulate down a branch, so once
    /// this fails it fails for every extension, and the branch is cut.
    /// Always true for atoms. For bonds, see
    /// [`super::line_graph::LineGraph`]'s implementation.
    fn pin(
        &self,
        _other: &Self,
        _v: usize,
        _w: usize,
        _partner: &[usize],
        _pins: &mut Pins,
    ) -> bool {
        true
    }
    /// Calls `f` with every vertex adjacent to `index`.
    fn for_each_neighbour(&self, index: usize, f: &mut dyn FnMut(usize)) {
        for other in 0..self.len() {
            if other != index && self.edge_label(index, other).is_some() {
                f(other);
            }
        }
    }
}

/// No partner, in [`McsplitGraph::pin`]'s `partner`.
pub(super) const UNMAPPED: usize = usize::MAX;

/// A partial injective map from items of the first graph to items of the
/// second (for bonds: atoms), with an undo log so that a branch can take
/// back what it pinned.
#[derive(Default)]
pub(super) struct Pins {
    forward: Vec<usize>,
    backward: Vec<usize>,
    log: Vec<(usize, usize)>,
}

impl Pins {
    /// Pins `a` to `b`, or says why not: either is pinned to something else.
    pub(super) fn pin(&mut self, a: usize, b: usize) -> bool {
        if a >= self.forward.len() {
            self.forward.resize(a + 1, UNMAPPED);
        }
        if b >= self.backward.len() {
            self.backward.resize(b + 1, UNMAPPED);
        }
        match (self.forward[a], self.backward[b]) {
            (x, y) if x == b && y == a => true,
            (UNMAPPED, UNMAPPED) => {
                self.forward[a] = b;
                self.backward[b] = a;
                self.log.push((a, b));
                true
            }
            _ => false,
        }
    }

    fn mark(&self) -> usize {
        self.log.len()
    }

    fn undo(&mut self, mark: usize) {
        for (a, b) in self.log.drain(mark..) {
            self.forward[a] = UNMAPPED;
            self.backward[b] = UNMAPPED;
        }
    }
}

/// What the search carries down a branch besides the mapping itself.
struct State {
    /// `partner[v]`: the vertex of the second graph `v` is mapped to.
    partner: Vec<usize>,
    pins: Pins,
    /// With [`Mode::bonded`]: how many mapped vertices have a mapped
    /// neighbour, and the mapped vertices that have none (yet).
    bonded: usize,
    isolated: Vec<usize>,
}

impl State {
    fn new(n: usize) -> Self {
        Self {
            partner: vec![UNMAPPED; n],
            pins: Pins::default(),
            bonded: 0,
            isolated: Vec::new(),
        }
    }
}

/// Keeps in each candidate set only the vertices a connected search can
/// still reach: those joined to a mapped vertex through other candidates.
/// A vertex cut off from the mapping (a sugar whose only link to it was left
/// unmapped, say) can never join, yet would still count in the bound.
/// `mapped` are the mapped vertices of `graph`, `sets` its candidate sets.
pub(super) fn reachable_only<G: McsplitGraph>(
    graph: &G,
    mapped: &[usize],
    sets: &mut [&mut Vec<usize>],
) {
    let n = graph.len();
    let mut candidate = vec![false; n];
    for set in sets.iter() {
        for &x in set.iter() {
            candidate[x] = true;
        }
    }
    let mut reached = vec![false; n];
    let mut stack: Vec<usize> = mapped.to_vec();
    for &v in mapped {
        reached[v] = true;
    }
    while let Some(v) = stack.pop() {
        graph.for_each_neighbour(v, &mut |w| {
            if candidate[w] && !reached[w] {
                reached[w] = true;
                stack.push(w);
            }
        });
    }
    for set in sets.iter_mut() {
        set.retain(|&x| reached[x]);
    }
}

/// A "bidomain": a set of not-yet-mapped vertices in each graph that are,
/// given the vertex pairs already chosen, still structurally
/// indistinguishable — every vertex in `left` has the same relationship
/// (unrelated, or related with the same edge label) to every already-mapped
/// vertex as every other vertex in `left` does, and likewise for `right`.
/// Any vertex in `left` could still be validly paired with any vertex in
/// `right`.
#[derive(Clone)]
struct Bidomain {
    left: Vec<usize>,
    right: Vec<usize>,
    /// Whether these vertices are adjacent to some vertex already mapped.
    /// A connected search grows only from such bidomains.
    adjacent: bool,
}

/// Values a complete mapping; see [`search_partial`].
pub(super) type Scorer<'a> = &'a dyn Fn(&[(usize, usize)]) -> usize;

/// How a search may extend a mapping.
#[derive(Clone, Copy)]
struct Mode<'r> {
    /// Only grow from vertices adjacent to the mapping, once one exists.
    connected: bool,
    /// Follow the first branch to its leaf and stop: a bounded answer for
    /// when the time budget has run out.
    greedy: bool,
    /// Rings of `g1` and `g2` that must stay whole (see [`RingSets`]).
    rings: Option<&'r RingSets>,
    /// Count only mapped vertices with a mapped neighbour (see
    /// [`search_bonded`]).
    bonded: bool,
}

/// Searches for a maximum common induced subgraph of `g1` and `g2`,
/// returning the chosen vertex correspondence as compact-index pairs.
///
/// At each step, one not-yet-decided vertex `v` (from some bidomain) is
/// either mapped to a candidate `w` from that same bidomain's `right` side,
/// or left unmapped — for every candidate tried, every remaining bidomain is
/// refined by splitting on matching-edge-label-to-`v`/`w`, which is what
/// lets branch-and-bound prune on the *sum of bidomain sizes* (a much
/// tighter bound than a flat candidate count) instead of exploring every
/// possible pairing blindly.
pub(super) fn search<G: McsplitGraph>(
    g1: &G,
    g2: &G,
    budget: &Budget,
) -> Result<Vec<(usize, usize)>, SearchTimeout> {
    search_with(g1, g2, budget, false)
}

/// [`search`] counting only mapped vertices with a mapped neighbour: for
/// atoms, the atoms on a matched bond. Mapped but unbonded vertices are
/// worth nothing, so two refinements keep the search from trying every way
/// of pairing them up.
///
/// - Bound: a vertex ends on a matched bond only through a neighbour that
///   is mapped already or still a candidate, and its partner likewise in
///   the other graph, since bonds between mapped vertices match. A mapped
///   vertex without a mapped neighbour, and each bidomain's candidates,
///   count only when they have such a neighbour; a candidate whose every
///   neighbour has been left out drops from the bound at once.
/// - Dominance: once such a vertex `v` can no longer gain a neighbour, every
///   completion of the branch is worth exactly as much without the pair
///   `(v, w)`, and that smaller mapping lies in the branch that left `v`
///   unmapped, which the search explores too. The branch is cut.
///
/// The value found is therefore the maximum; only which of several equally
/// good mappings comes back depends on the search order.
pub(super) fn search_bonded<G: McsplitGraph>(
    g1: &G,
    g2: &G,
    budget: &Budget,
) -> Result<Vec<(usize, usize)>, SearchTimeout> {
    budget.check()?;
    let domains = initial_bidomains(g1, g2, budget)?;
    let mut current = Vec::new();
    let mut best = Best {
        mapping: Vec::new(),
        score: 0,
        scorer: None,
    };
    let mode = Mode {
        connected: false,
        greedy: false,
        rings: None,
        bonded: true,
    };
    let mut state = State::new(g1.len());
    recurse(
        g1,
        g2,
        domains,
        &mut current,
        &mut state,
        &mut best,
        budget,
        mode,
    )?;
    budget.check()?;
    Ok(best.mapping)
}

/// [`search`], optionally restricted to *connected* common subgraphs: once
/// a first pair is mapped, only vertices adjacent to the mapping may join it
/// (the connected McSplit variant). The bound still counts every bidomain,
/// which stays a valid upper bound.
pub(super) fn search_with<G: McsplitGraph>(
    g1: &G,
    g2: &G,
    budget: &Budget,
    connected: bool,
) -> Result<Vec<(usize, usize)>, SearchTimeout> {
    budget.check()?;
    let domains = initial_bidomains(g1, g2, budget)?;
    let mut current = Vec::new();
    let mut best = Best {
        mapping: Vec::new(),
        score: 0,
        scorer: None,
    };
    let mode = Mode {
        connected,
        greedy: false,
        rings: None,
        bonded: false,
    };
    let mut state = State::new(g1.len());
    recurse(
        g1,
        g2,
        domains,
        &mut current,
        &mut state,
        &mut best,
        budget,
        mode,
    )?;
    budget.check()?;
    Ok(best.mapping)
}

/// [`search_with`] that answers even when `budget` runs out: the best
/// mapping found by then, or, if none was, the one reached by following the
/// first branch to its leaf. The flag says whether the budget ran out, in
/// which case the mapping is valid but may not be maximum.
///
/// `score` values a complete mapping; the search keeps the mapping with the
/// highest score instead of the most pairs. It must never exceed the number
/// of pairs, which keeps the bound valid (a pruned size qualifies). With
/// `rings`, the score must also drop every ring bond whose rings are not
/// whole, as the search drops such bonds early to tighten its bound. A
/// connected search skips `score` where it would change nothing: a mapping
/// with every ring whole and other than three vertices (the one size where
/// Whitney's triangle and star differ) scores its size.
pub(super) fn search_partial<G: McsplitGraph>(
    g1: &G,
    g2: &G,
    budget: &Budget,
    connected: bool,
    score: Scorer<'_>,
    rings: Option<&RingSets>,
) -> (Vec<(usize, usize)>, bool) {
    let mut best = Best {
        mapping: Vec::new(),
        score: 0,
        scorer: Some(score),
    };
    let completed = budget.check().is_ok()
        && initial_bidomains(g1, g2, budget).is_ok_and(|domains| {
            let mut current = Vec::new();
            let mode = Mode {
                connected,
                greedy: false,
                rings,
                bonded: false,
            };
            let mut state = State::new(g1.len());
            recurse(
                g1,
                g2,
                domains,
                &mut current,
                &mut state,
                &mut best,
                budget,
                mode,
            )
            .is_ok()
        });
    if completed {
        return (best.mapping, false);
    }
    if best.mapping.is_empty() {
        let unlimited = Budget::new(None);
        if let Ok(domains) = initial_bidomains(g1, g2, &unlimited) {
            let mut current = Vec::new();
            let mode = Mode {
                connected,
                greedy: true,
                rings,
                bonded: false,
            };
            let mut state = State::new(g1.len());
            let _ = recurse(
                g1,
                g2,
                domains,
                &mut current,
                &mut state,
                &mut best,
                &unlimited,
                mode,
            );
        }
    }
    (best.mapping, true)
}

/// The best mapping so far and its score: its size, or what `scorer` makes
/// of it.
struct Best<'a> {
    mapping: Vec<(usize, usize)>,
    score: usize,
    scorer: Option<Scorer<'a>>,
}

impl Best<'_> {
    fn offer(&mut self, current: &[(usize, usize)]) {
        let score = self.scorer.map_or(current.len(), |f| f(current));
        self.take(current, score);
    }

    fn take(&mut self, current: &[(usize, usize)], score: usize) {
        if score > self.score
            || (self.mapping.is_empty() && !current.is_empty() && score == self.score)
        {
            self.score = score;
            self.mapping = current.to_vec();
        }
    }
}

/// Groups every vertex of each graph by its node label — the coarsest
/// possible bidomains, before any adjacency information is known.
fn initial_bidomains<G: McsplitGraph>(
    g1: &G,
    g2: &G,
    budget: &Budget,
) -> Result<Vec<Bidomain>, SearchTimeout> {
    let mut by_label_1: FxHashMap<G::NodeLabel, Vec<usize>> = FxHashMap::default();
    for i in 0..g1.len() {
        budget.check()?;
        by_label_1.entry(g1.node_label(i)).or_default().push(i);
    }
    let mut by_label_2: FxHashMap<G::NodeLabel, Vec<usize>> = FxHashMap::default();
    for i in 0..g2.len() {
        budget.check()?;
        by_label_2.entry(g2.node_label(i)).or_default().push(i);
    }

    Ok(by_label_1
        .into_iter()
        .filter_map(|(label, left)| {
            by_label_2.get(&label).map(|right| Bidomain {
                left,
                right: right.clone(),
                adjacent: false,
            })
        })
        .collect())
}

/// Picks which bidomain to branch on next: the one with the smallest
/// `max(|left|, |right|)`.
///
/// Branching on the most-constrained bidomain first is the standard McSplit
/// selection rule, and it is *not* optional in practice — with arbitrary
/// selection (branch on whichever bidomain comes first), molecules
/// containing long unbranched alkyl chains blow up combinatorially, because
/// every C-C bond along such a chain carries an identical label and so sits
/// in one large bidomain that gets explored exhaustively before anything
/// forces a decision. Picking the smallest first instead resolves the
/// genuinely constrained parts of the structure early, which tightens the
/// bound (and so prunes the chain's permutations) long before that happens.
///
/// This affects only search *order*: every mapping remains reachable, so the
/// result is unchanged.
fn select_bidomain<G: McsplitGraph>(
    g1: &G,
    domains: &[Bidomain],
    only_adjacent: bool,
) -> Option<usize> {
    domains
        .iter()
        .enumerate()
        .filter(|(_, d)| !d.left.is_empty() && !d.right.is_empty())
        .filter(|(_, d)| !only_adjacent || d.adjacent)
        .min_by_key(|(_, d)| {
            let size = d.left.len().max(d.right.len());
            // Tie-break towards the bidomain holding the highest-degree
            // vertex: mapping a hub vertex constrains more of what's left
            // than mapping a peripheral one.
            let max_degree = d.left.iter().map(|&v| g1.degree(v)).max().unwrap_or(0);
            (size, std::cmp::Reverse(max_degree))
        })
        .map(|(i, _)| i)
}

#[allow(clippy::too_many_arguments)]
fn recurse<G: McsplitGraph>(
    g1: &G,
    g2: &G,
    mut domains: Vec<Bidomain>,
    current: &mut Vec<(usize, usize)>,
    state: &mut State,
    best: &mut Best<'_>,
    budget: &Budget,
    mode: Mode<'_>,
) -> Result<(), SearchTimeout> {
    budget.check()?;
    let (lost, kept) = match mode.rings {
        Some(rings) => drop_unkeepable(g1.len(), g2.len(), &mut domains, current, rings),
        None => (0, vec![true; current.len()]),
    };
    if mode.connected && !current.is_empty() {
        let mapped1: Vec<usize> = current.iter().map(|&(v, _)| v).collect();
        let mapped2: Vec<usize> = current.iter().map(|&(_, w)| w).collect();
        let mut lefts: Vec<&mut Vec<usize>> = domains.iter_mut().map(|d| &mut d.left).collect();
        reachable_only(g1, &mapped1, &mut lefts);
        let mut rights: Vec<&mut Vec<usize>> = domains.iter_mut().map(|d| &mut d.right).collect();
        reachable_only(g2, &mapped2, &mut rights);
        domains.retain(|d| !d.left.is_empty() && !d.right.is_empty());
    }
    // What the mapping is worth now, and at most what a completion adds.
    let (worth, bound) = if mode.bonded {
        // McSplit's bound first: when it prunes already, the finer one
        // below (never larger) need not be computed.
        let plain = state.bonded
            + state.isolated.len()
            + domains
                .iter()
                .map(|d| d.left.len().min(d.right.len()))
                .sum::<usize>();
        if plain <= best.score && !best.mapping.is_empty() {
            return Ok(());
        }
        // A vertex ends on a matched bond only through a neighbour mapped
        // now or taken later from a bidomain that can still pair, in both
        // graphs (see `search_bonded`).
        let mut reach1 = vec![false; g1.len()];
        let mut reach2 = vec![false; g2.len()];
        for &(v, w) in current.iter() {
            reach1[v] = true;
            reach2[w] = true;
        }
        for d in domains
            .iter()
            .filter(|d| !d.left.is_empty() && !d.right.is_empty())
        {
            for &x in &d.left {
                reach1[x] = true;
            }
            for &y in &d.right {
                reach2[y] = true;
            }
        }
        let can_bond = |g: &G, reach: &[bool], x: usize| {
            let mut found = false;
            g.for_each_neighbour(x, &mut |u| found |= reach[u]);
            found
        };
        if !mode.greedy && state.isolated.iter().any(|&v| !can_bond(g1, &reach1, v)) {
            return Ok(());
        }
        let joining: usize = domains
            .iter()
            .map(|d| {
                let left = d.left.iter().filter(|&&x| can_bond(g1, &reach1, x)).count();
                let right = d
                    .right
                    .iter()
                    .filter(|&&y| can_bond(g2, &reach2, y))
                    .count();
                left.min(right)
            })
            .sum();
        (state.bonded, state.bonded + state.isolated.len() + joining)
    } else {
        (
            current.len() - lost,
            current.len() - lost
                + domains
                    .iter()
                    .map(|d| d.left.len().min(d.right.len()))
                    .sum::<usize>(),
        )
    };
    let mut bound = bound;
    if mode.connected && lost > 0 && bound > best.score {
        bound = bound.min(piece_bound(g1, current, &kept, &domains));
    }
    if bound <= best.score && !best.mapping.is_empty() {
        return Ok(());
    }

    let only_adjacent = mode.connected && !current.is_empty();
    // A free pair is mapped without trying to leave it out (see
    // `free_pair`).
    let free = if only_adjacent && mode.rings.is_none() {
        free_pair(g1, g2, &domains)
    } else {
        None
    };
    let Some(bd_index) = free.or_else(|| select_bidomain(g1, &domains, only_adjacent)) else {
        // Ring pruning alone already leaves no more than this.
        if worth > best.score || best.mapping.is_empty() {
            if mode.bonded
                || (mode.connected
                    && current.len() != 3
                    && whole(g1.len(), g2.len(), current, mode.rings))
            {
                // Bonded: `worth` is the score. Connected, every ring whole,
                // no triangle to tell from a star: the score would prune
                // nothing.
                best.take(current, worth);
            } else {
                best.offer(current);
            }
        }
        return Ok(());
    };

    // Within the chosen bidomain, branch on its highest-degree vertex, for
    // the same reason the tie-break above prefers one.
    let v_pos = domains[bd_index]
        .left
        .iter()
        .enumerate()
        .max_by_key(|&(_, &v)| g1.degree(v))
        .map(|(i, _)| i)
        .expect("select_bidomain only returns non-empty bidomains");
    let v = domains[bd_index].left[v_pos];

    let mut remaining_left = domains[bd_index].left.clone();
    remaining_left.swap_remove(v_pos);

    let candidates = domains[bd_index].right.clone();

    let mut tried_twins: Vec<usize> = Vec::new();
    let mut mapped_free = false;
    for &w in &candidates {
        budget.check()?;
        if let Some(class) = g2.twin(w) {
            if tried_twins.contains(&class) {
                continue;
            }
            tried_twins.push(class);
        }
        let mark = state.pins.mark();
        if !g1.pin(g2, v, w, &state.partner, &mut state.pins) {
            // No mapping extending this one is real.
            state.pins.undo(mark);
            continue;
        }
        let mut new_domains = Vec::with_capacity(domains.len());
        for (i, d) in domains.iter().enumerate() {
            let left = if i == bd_index {
                &remaining_left[..]
            } else {
                &d.left[..]
            };
            split_into(
                g1,
                g2,
                left,
                &d.right,
                v,
                w,
                i == bd_index,
                d.adjacent,
                &mut new_domains,
                budget,
            )?;
        }
        let saved = mode.bonded.then(|| (state.bonded, state.isolated.clone()));
        if mode.bonded {
            let mut joined = 0;
            let partner = &state.partner;
            g1.for_each_neighbour(v, &mut |u| joined += usize::from(partner[u] != UNMAPPED));
            if joined == 0 {
                state.isolated.push(v);
            } else {
                // `v` and every neighbour that had no mapped one before.
                let before = state.isolated.len();
                state.isolated.retain(|&u| g1.edge_label(v, u).is_none());
                state.bonded += 1 + before - state.isolated.len();
            }
        }
        state.partner[v] = w;
        current.push((v, w));
        let result = recurse(g1, g2, new_domains, current, state, best, budget, mode);
        current.pop();
        state.partner[v] = UNMAPPED;
        state.pins.undo(mark);
        if let Some((bonded, isolated)) = saved {
            state.bonded = bonded;
            state.isolated = isolated;
        }
        result?;
        mapped_free = free.is_some();
        if mode.greedy {
            return Ok(());
        }
    }

    if mapped_free {
        return Ok(());
    }
    // Leave v unmapped: it's no longer a candidate, but everything else
    // about the current bidomains is unchanged.
    domains[bd_index].left = remaining_left;
    if domains[bd_index].left.is_empty() {
        domains.remove(bd_index);
    }
    recurse(g1, g2, domains, current, state, best, budget, mode)
}

/// In a connected search, a bidomain `({v}, {w})` touching the mapping
/// whose pairing costs nothing: every other bidomain relates to `v` in `g1`
/// exactly as to `w` in `g2`, so mapping them splits no bidomain and keeps
/// every candidate pair. Any mapping that leaves `v` out then gains
/// `(v, w)` at no cost (`w` has no other taker, and `v` touches the mapping,
/// so it stays connected), and the search need not try leaving `v` out.
/// This is the maximality reduction of RRSplit (Yu et al. 2025).
///
/// Where [`McsplitGraph::PINNED`], neither may touch any candidate: a later
/// pair that touches `v` could disagree with it about atoms in a way the
/// labels do not show. Callers keep rings out of it: a pair added to a ring
/// that cannot become whole would not count.
fn free_pair<G: McsplitGraph>(g1: &G, g2: &G, domains: &[Bidomain]) -> Option<usize> {
    domains.iter().enumerate().position(|(i, d)| {
        if d.left.len() != 1 || d.right.len() != 1 || !d.adjacent {
            return false;
        }
        let (v, w) = (d.left[0], d.right[0]);
        domains.iter().enumerate().all(|(j, e)| {
            if j == i || e.left.is_empty() || e.right.is_empty() {
                return true;
            }
            let label = g1.edge_label(v, e.left[0]);
            (label.is_none() || !G::PINNED)
                && e.left.iter().all(|&x| g1.edge_label(v, x) == label)
                && e.right.iter().all(|&y| g2.edge_label(w, y) == label)
        })
    })
}

/// Whether ring pruning would keep every pair of `current`.
fn whole(n1: usize, n2: usize, current: &[(usize, usize)], rings: Option<&RingSets>) -> bool {
    let Some(rings) = rings else { return true };
    let mut alive = [vec![false; n1], vec![false; n2]];
    for &(v, w) in current {
        alive[0][v] = true;
        alive[1][w] = true;
    }
    rings.settle(&mut alive);
    current.iter().all(|&(v, w)| alive[0][v] && alive[1][w])
}

/// Removes from `domains` every vertex that `rings` says can no longer be
/// kept, and returns how many mapped pairs can no longer be kept either.
fn drop_unkeepable(
    n1: usize,
    n2: usize,
    domains: &mut Vec<Bidomain>,
    current: &[(usize, usize)],
    rings: &RingSets,
) -> (usize, Vec<bool>) {
    let mut alive = [vec![false; n1], vec![false; n2]];
    for &(v, w) in current {
        alive[0][v] = true;
        alive[1][w] = true;
    }
    for d in domains.iter() {
        for &x in &d.left {
            alive[0][x] = true;
        }
        for &y in &d.right {
            alive[1][y] = true;
        }
    }
    rings.settle(&mut alive);
    for d in domains.iter_mut() {
        d.left.retain(|&x| alive[0][x]);
        d.right.retain(|&y| alive[1][y]);
    }
    domains.retain(|d| !d.left.is_empty() && !d.right.is_empty());
    let kept: Vec<bool> = current
        .iter()
        .map(|&(v, w)| alive[0][v] && alive[1][w])
        .collect();
    (kept.iter().filter(|&&k| !k).count(), kept)
}

/// The most a connected core can still reach: it lies in one connected
/// piece of the kept mapped vertices of `g1` and its candidates, so no more
/// than the largest such piece holds.
fn piece_bound<G: McsplitGraph>(
    g1: &G,
    current: &[(usize, usize)],
    kept: &[bool],
    domains: &[Bidomain],
) -> usize {
    let n = g1.len();
    // 1: kept mapped vertex, 2: candidate.
    let mut kind = vec![0u8; n];
    for (&(v, _), &k) in current.iter().zip(kept) {
        if k {
            kind[v] = 1;
        }
    }
    for d in domains {
        for &x in &d.left {
            kind[x] = 2;
        }
    }
    let mut seen = vec![false; n];
    let mut best = 0;
    for start in 0..n {
        if kind[start] == 0 || seen[start] {
            continue;
        }
        seen[start] = true;
        let mut stack = vec![start];
        let mut size = 0;
        while let Some(v) = stack.pop() {
            size += 1;
            g1.for_each_neighbour(v, &mut |w| {
                if kind[w] != 0 && !seen[w] {
                    seen[w] = true;
                    stack.push(w);
                }
            });
        }
        best = best.max(size);
    }
    best
}

/// Splits one bidomain's `left`/`right` sets on their relationship to the
/// just-chosen pair `(v, w)`: vertices unrelated to `v`/`w` in the same way
/// (same edge label, or both unrelated) stay grouped together as a new
/// (smaller) bidomain; vertices that relate differently on the two sides
/// (e.g. adjacent to `v` in `g1` but not to `w` in `g2`) can never be
/// validly paired given this choice, so they're simply dropped from further
/// consideration.
#[allow(clippy::too_many_arguments)]
fn split_into<G: McsplitGraph>(
    g1: &G,
    g2: &G,
    left: &[usize],
    right: &[usize],
    v: usize,
    w: usize,
    exclude_w: bool,
    adjacent: bool,
    out: &mut Vec<Bidomain>,
    budget: &Budget,
) -> Result<(), SearchTimeout> {
    budget.check()?;
    // A bidomain holds few distinct relations to `v`; filter once per
    // relation rather than hashing every vertex.
    let mut keys: Vec<Option<G::EdgeLabel>> = Vec::new();
    for &x in left {
        let key = g1.edge_label(v, x);
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    for key in keys {
        budget.check()?;
        let right_vertices: Vec<usize> = right
            .iter()
            .copied()
            .filter(|&y| !(exclude_w && y == w) && g2.edge_label(w, y) == key)
            .collect();
        if right_vertices.is_empty() {
            continue;
        }
        let left_vertices: Vec<usize> = left
            .iter()
            .copied()
            .filter(|&x| g1.edge_label(v, x) == key)
            .collect();
        out.push(Bidomain {
            left: left_vertices,
            right: right_vertices,
            adjacent: adjacent || key.is_some(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod timeout_tests {
    use super::*;
    use std::cell::Cell;
    use std::time::Duration;

    struct SlowEdges {
        calls: Cell<usize>,
    }
    impl McsplitGraph for SlowEdges {
        type NodeLabel = u8;
        type EdgeLabel = bool;
        fn len(&self) -> usize {
            8
        }
        fn node_label(&self, _: usize) -> u8 {
            0
        }
        fn edge_label(&self, a: usize, b: usize) -> Option<bool> {
            self.calls.set(self.calls.get() + 1);
            std::thread::sleep(Duration::from_millis(5));
            (a.abs_diff(b) == 1).then_some(true)
        }
        fn degree(&self, _: usize) -> usize {
            2
        }
    }

    #[test]
    fn timeout_interrupts_bidomain_refinement() {
        let a = SlowEdges {
            calls: Cell::new(0),
        };
        let b = SlowEdges {
            calls: Cell::new(0),
        };
        let budget = Budget::new(Some(Duration::from_millis(20)));
        assert_eq!(search(&a, &b, &budget), Err(SearchTimeout));
        // One full first refinement needs 15 comparisons. A timeout must
        // unwind inside it, not run to completion then check the clock.
        assert!(a.calls.get() + b.calls.get() < 15);
    }

    #[test]
    fn an_expired_budget_is_not_reset_for_the_next_search() {
        let a = SlowEdges {
            calls: Cell::new(0),
        };
        let budget = Budget::new(Some(Duration::from_millis(1)));
        std::thread::sleep(Duration::from_millis(2));
        assert_eq!(search(&a, &a, &budget), Err(SearchTimeout));
        assert_eq!(a.calls.get(), 0);
    }
}
