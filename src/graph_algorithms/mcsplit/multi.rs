//! McSplit over several graphs at once.
//!
//! [`super::search`] maps one graph onto another. A common core of *k*
//! molecules found by reducing them two at a time can come out too small:
//! the largest core of the first pair may be a ring system that a later
//! molecule lacks, and by then the smaller core all of them share (a
//! carboxylic acid, say) has been discarded. This search instead maps the
//! first graph onto all the others together, so the core it finds is common
//! to every graph from the start, whatever order they come in.
//!
//! A bidomain here holds one vertex set per graph, all still interchangeable
//! given the tuples mapped so far. Mapping a vertex `v` of the first graph
//! picks one partner from each other graph's set, one graph at a time,
//! refining the bidomains after each pick, so a partial choice that cannot
//! beat the best mapping found is abandoned before the remaining graphs are
//! tried. The bound is the sum over bidomains of their smallest set.

use super::budget::{Budget, SearchTimeout};
use super::rings::RingSets;
use super::search::McsplitGraph;
use rustc_hash::FxHashMap;

/// Values a complete mapping, given as one tuple of vertices per mapped
/// vertex of the first graph (`tuple[g]` is the vertex of graph `g`). It
/// must never exceed the number of tuples.
pub(super) type MultiScorer<'a> = &'a dyn Fn(&[Vec<usize>]) -> usize;

#[derive(Clone)]
struct Domain {
    sets: Vec<Vec<usize>>,
    adjacent: bool,
}

impl Domain {
    fn bound(&self) -> usize {
        self.sets.iter().map(Vec::len).min().unwrap_or(0)
    }
}

struct Best<'a> {
    mapping: Vec<Vec<usize>>,
    score: usize,
    scorer: MultiScorer<'a>,
    /// A score known not to be beatable; reaching it ends the search.
    ceiling: usize,
}

impl Best<'_> {
    fn offer(&mut self, current: &[Vec<usize>]) {
        let score = (self.scorer)(current);
        self.take(current, score);
    }

    fn take(&mut self, current: &[Vec<usize>], score: usize) {
        if score > self.score {
            self.score = score;
            self.mapping = current.to_vec();
        }
    }
}

#[derive(Clone, Copy)]
struct Mode<'r> {
    connected: bool,
    greedy: bool,
    rings: Option<&'r RingSets>,
}

/// A mapping of `graphs[0]` onto every other graph at once, scoring more
/// than `floor`, as vertex tuples; empty if none beats `floor`. The flag says
/// whether `budget` ran out first, in which case the mapping is the best
/// found by then. With `floor` 0 and the budget gone before any leaf, the
/// first branch is followed to its leaf instead.
pub(super) fn search_multi<G: McsplitGraph>(
    graphs: &[&G],
    budget: &Budget,
    connected: bool,
    score: MultiScorer<'_>,
    floor: usize,
    ceiling: usize,
    rings: Option<&RingSets>,
) -> (Vec<Vec<usize>>, bool) {
    let mut best = Best {
        mapping: Vec::new(),
        score: floor,
        scorer: score,
        ceiling,
    };
    let domains = initial_domains(graphs);
    let mut current = Vec::new();
    let mode = Mode {
        connected,
        greedy: false,
        rings,
    };
    let completed = recurse(graphs, domains, &mut current, &mut best, budget, mode).is_ok();
    if completed || !best.mapping.is_empty() || floor > 0 {
        return (best.mapping, !completed);
    }
    let unlimited = Budget::new(None);
    let mut current = Vec::new();
    let mode = Mode {
        connected,
        greedy: true,
        rings,
    };
    best.score = 0;
    let _ = recurse(
        graphs,
        initial_domains(graphs),
        &mut current,
        &mut best,
        &unlimited,
        mode,
    );
    (best.mapping, true)
}

fn initial_domains<G: McsplitGraph>(graphs: &[&G]) -> Vec<Domain> {
    let mut by_label: FxHashMap<G::NodeLabel, Vec<Vec<usize>>> = FxHashMap::default();
    for i in 0..graphs[0].len() {
        by_label
            .entry(graphs[0].node_label(i))
            .or_insert_with(|| vec![Vec::new(); graphs.len()])[0]
            .push(i);
    }
    for (g, graph) in graphs.iter().enumerate().skip(1) {
        for i in 0..graph.len() {
            if let Some(sets) = by_label.get_mut(&graph.node_label(i)) {
                sets[g].push(i);
            }
        }
    }
    let mut domains: Vec<(G::NodeLabel, Domain)> = by_label
        .into_iter()
        .filter(|(_, sets)| sets.iter().all(|s| !s.is_empty()))
        .map(|(label, sets)| {
            (
                label,
                Domain {
                    sets,
                    adjacent: false,
                },
            )
        })
        .collect();
    // Deterministic order: by the first graph's lowest vertex.
    domains.sort_by_key(|(_, d)| d.sets[0][0]);
    domains.into_iter().map(|(_, d)| d).collect()
}

fn select<G: McsplitGraph>(first: &G, domains: &[Domain], only_adjacent: bool) -> Option<usize> {
    domains
        .iter()
        .enumerate()
        .filter(|(_, d)| d.sets.iter().all(|s| !s.is_empty()))
        .filter(|(_, d)| !only_adjacent || d.adjacent)
        .min_by_key(|(_, d)| {
            let size = d.sets.iter().map(Vec::len).max().unwrap_or(0);
            let max_degree = d.sets[0]
                .iter()
                .map(|&v| first.degree(v))
                .max()
                .unwrap_or(0);
            (size, std::cmp::Reverse(max_degree))
        })
        .map(|(i, _)| i)
}

/// Whether ring pruning would keep every tuple of `current`.
fn whole<G: McsplitGraph>(graphs: &[&G], current: &[Vec<usize>], rings: Option<&RingSets>) -> bool {
    let Some(rings) = rings else { return true };
    let mut alive: Vec<Vec<bool>> = graphs.iter().map(|g| vec![false; g.len()]).collect();
    for tuple in current {
        for (g, &x) in tuple.iter().enumerate() {
            alive[g][x] = true;
        }
    }
    rings.settle(&mut alive);
    current
        .iter()
        .all(|tuple| tuple.iter().enumerate().all(|(g, &x)| alive[g][x]))
}

/// Removes from `domains` every vertex that `rings` says can no longer be
/// kept, and returns how many mapped tuples can no longer be kept either.
fn drop_unkeepable<G: McsplitGraph>(
    graphs: &[&G],
    domains: &mut Vec<Domain>,
    current: &[Vec<usize>],
    rings: &RingSets,
) -> usize {
    let mut alive: Vec<Vec<bool>> = graphs.iter().map(|g| vec![false; g.len()]).collect();
    for tuple in current {
        for (g, &x) in tuple.iter().enumerate() {
            alive[g][x] = true;
        }
    }
    for d in domains.iter() {
        for (g, set) in d.sets.iter().enumerate() {
            for &x in set {
                alive[g][x] = true;
            }
        }
    }
    rings.settle(&mut alive);
    for d in domains.iter_mut() {
        for (g, set) in d.sets.iter_mut().enumerate() {
            set.retain(|&x| alive[g][x]);
        }
    }
    domains.retain(|d| d.sets.iter().all(|s| !s.is_empty()));
    current
        .iter()
        .filter(|tuple| tuple.iter().enumerate().any(|(g, &x)| !alive[g][x]))
        .count()
}

/// A bidomain part way through refinement against a new tuple, at the level
/// of one graph `g`: its refined set in that graph, and the partial it was
/// refined from at the level of graph `g - 1`. Sets of graphs after `g` are
/// still those of `origin`.
struct Partial<L> {
    origin: usize,
    key: Option<L>,
    parent: usize,
    set: Vec<usize>,
    /// The smallest refined set so far, this one included.
    smallest: usize,
    adjacent: bool,
}

fn recurse<G: McsplitGraph>(
    graphs: &[&G],
    mut domains: Vec<Domain>,
    current: &mut Vec<Vec<usize>>,
    best: &mut Best<'_>,
    budget: &Budget,
    mode: Mode<'_>,
) -> Result<(), SearchTimeout> {
    budget.check()?;
    let lost = match mode.rings {
        Some(rings) => drop_unkeepable(graphs, &mut domains, current, rings),
        None => 0,
    };
    if mode.connected && !current.is_empty() {
        for (g, graph) in graphs.iter().enumerate() {
            let mapped: Vec<usize> = current.iter().map(|tuple| tuple[g]).collect();
            let mut sets: Vec<&mut Vec<usize>> =
                domains.iter_mut().map(|d| &mut d.sets[g]).collect();
            super::search::reachable_only(*graph, &mapped, &mut sets);
        }
        domains.retain(|d| d.sets.iter().all(|s| !s.is_empty()));
    }
    let bound = current.len() - lost + domains.iter().map(Domain::bound).sum::<usize>();
    if bound <= best.score || best.score >= best.ceiling {
        return Ok(());
    }
    let only_adjacent = mode.connected && !current.is_empty();
    let Some(chosen) = select(graphs[0], &domains, only_adjacent) else {
        // Ring pruning alone already leaves no more than this.
        if current.len() - lost > best.score {
            if mode.connected && current.len() != 3 && whole(graphs, current, mode.rings) {
                best.take(current, current.len());
            } else {
                best.offer(current);
            }
        }
        return Ok(());
    };
    let v_pos = domains[chosen].sets[0]
        .iter()
        .enumerate()
        .max_by_key(|&(_, &v)| graphs[0].degree(v))
        .map(|(i, _)| i)
        .expect("selected domains are not empty");
    let v = domains[chosen].sets[0][v_pos];
    let mut rest = domains[chosen].sets[0].clone();
    rest.swap_remove(v_pos);

    // Refine every domain's first-graph set by its relation to `v`.
    let mut first: Vec<Partial<G::EdgeLabel>> = Vec::new();
    for (i, d) in domains.iter().enumerate() {
        let set = if i == chosen { &rest } else { &d.sets[0] };
        let mut keys: Vec<Option<G::EdgeLabel>> = Vec::new();
        for &x in set {
            let key = graphs[0].edge_label(v, x);
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
        for key in keys {
            let xs: Vec<usize> = set
                .iter()
                .copied()
                .filter(|&x| graphs[0].edge_label(v, x) == key)
                .collect();
            first.push(Partial {
                origin: i,
                key,
                parent: usize::MAX,
                smallest: xs.len(),
                set: xs,
                adjacent: d.adjacent || key.is_some(),
            });
        }
    }
    // later[i][g]: the smallest of domain i's sets in graphs g and after.
    let later: Vec<Vec<usize>> = domains
        .iter()
        .map(|d| {
            let mut suffix = vec![usize::MAX; graphs.len() + 1];
            for g in (0..graphs.len()).rev() {
                suffix[g] = suffix[g + 1].min(d.sets[g].len());
            }
            suffix
        })
        .collect();
    let mut levels = vec![first];
    let mut tuple = vec![v];
    let stop = choose(
        graphs,
        &domains,
        &later,
        chosen,
        &mut levels,
        &mut tuple,
        current,
        best,
        budget,
        mode,
    )?;
    if stop {
        return Ok(());
    }

    domains[chosen].sets[0] = rest;
    if domains[chosen].sets[0].is_empty() {
        domains.remove(chosen);
    }
    recurse(graphs, domains, current, best, budget, mode)
}

/// Picks the partner of `tuple[0]` in the next graph, `levels.len()`, and
/// onwards, then recurses with the refined domains. Returns whether the
/// search is over (greedy, or at its ceiling).
#[allow(clippy::too_many_arguments)]
fn choose<G: McsplitGraph>(
    graphs: &[&G],
    domains: &[Domain],
    later: &[Vec<usize>],
    chosen: usize,
    levels: &mut Vec<Vec<Partial<G::EdgeLabel>>>,
    tuple: &mut Vec<usize>,
    current: &mut Vec<Vec<usize>>,
    best: &mut Best<'_>,
    budget: &Budget,
    mode: Mode<'_>,
) -> Result<bool, SearchTimeout> {
    let g = levels.len();
    if best.score >= best.ceiling {
        return Ok(true);
    }
    // Bound with graphs < g refined and the rest as they were.
    let partials = levels.last().expect("level 0 is always there");
    let bound = current.len()
        + 1
        + partials
            .iter()
            .map(|p| p.smallest.min(later[p.origin][g]))
            .sum::<usize>();
    if bound <= best.score {
        return Ok(false);
    }
    if g == graphs.len() {
        let next: Vec<Domain> = (0..partials.len())
            .map(|leaf| {
                let adjacent = partials[leaf].adjacent;
                let mut sets = vec![Vec::new(); graphs.len()];
                let mut index = leaf;
                for level in (0..graphs.len()).rev() {
                    let p = &levels[level][index];
                    sets[level] = p.set.clone();
                    index = p.parent;
                }
                Domain { sets, adjacent }
            })
            .collect();
        current.push(tuple.clone());
        let result = recurse(graphs, next, current, best, budget, mode);
        current.pop();
        result?;
        return Ok(mode.greedy || best.score >= best.ceiling);
    }
    let graph = graphs[g];
    let mut tried_twins: Vec<usize> = Vec::new();
    for &w in &domains[chosen].sets[g] {
        budget.check()?;
        if let Some(class) = graph.twin(w) {
            if tried_twins.contains(&class) {
                continue;
            }
            tried_twins.push(class);
        }
        let partials = levels.last().expect("level 0 is always there");
        let mut refined: Vec<Partial<G::EdgeLabel>> = Vec::with_capacity(partials.len());
        for (index, p) in partials.iter().enumerate() {
            let ys: Vec<usize> = domains[p.origin].sets[g]
                .iter()
                .copied()
                .filter(|&y| !(p.origin == chosen && y == w) && graph.edge_label(w, y) == p.key)
                .collect();
            if !ys.is_empty() {
                refined.push(Partial {
                    origin: p.origin,
                    key: p.key,
                    parent: index,
                    smallest: p.smallest.min(ys.len()),
                    set: ys,
                    adjacent: p.adjacent,
                });
            }
        }
        levels.push(refined);
        tuple.push(w);
        let done = choose(
            graphs, domains, later, chosen, levels, tuple, current, best, budget, mode,
        );
        tuple.pop();
        levels.pop();
        if done? {
            return Ok(true);
        }
    }
    Ok(false)
}
