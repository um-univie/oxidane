//! Subgraph **monomorphism** search — every way a pattern can be laid over a
//! target.
//!
//! Monomorphism, not isomorphism: each bond the pattern asks for must exist in
//! the target, but the target is free to have *extra* bonds between the
//! matched atoms. That is what "does this substructure occur" means to a
//! chemist. A benzene ring occurs in naphthalene; a three-atom chain occurs in
//! cyclopropane six times over, even though its two ends happen to be bonded
//! there and the pattern says nothing about that.
//!
//! The distinction is invisible for acyclic patterns and decisive for rings
//! smaller than the pattern path, which is why an induced search passes most
//! tests and then silently returns nothing for `CCC` in cyclopropane.
//! The VF2 searches graph libraries usually offer are node-*induced*, so the
//! search is written out here.
//!
//! Everything about what *matches* is left to the caller's closures, so the
//! same search serves exact structure queries (label equality) and SMARTS
//! (expression evaluation).

/// A pattern to look for, plus how to recognise it in the target.
///
/// - `neighbours(target_node, out)` appends the target nodes adjacent to one
///   to `out`, which the search reuses rather than allocating per step.
/// - `node_match(pattern_node, target_node)` decides whether a node may stand
///   for another.
/// - `edge_match(pattern_edge, target_a, target_b)` decides whether the
///   pattern's edge is satisfied between two target nodes, given in the order
///   of the edge's own two nodes: `target_a` stands for its first. A directed
///   edge, a dative bond, needs that. It is responsible for rejecting the case
///   where they are not joined at all.
pub(crate) struct Monomorphism<'p, Neighbours, NodeMatch, EdgeMatch> {
    pub pattern_node_count: usize,
    pub pattern_edges: &'p [(usize, usize)],
    pub target_node_count: usize,
    pub neighbours: Neighbours,
    pub node_match: NodeMatch,
    pub edge_match: EdgeMatch,
    /// An estimate of how many target nodes each pattern node can stand for,
    /// such as the count of the element it names. The search starts at the
    /// cheapest node, which changes only how fast it runs: every mapping is
    /// still found. Empty to search in breadth-first order from node 0.
    pub node_cost: &'p [usize],
    /// Pairs `(a, b)` whose targets must come in order: `a`'s below `b`'s.
    /// Constraints derived from the pattern's automorphisms
    /// ([`symmetry_breaking_constraints`]) keep one mapping out of each set
    /// the automorphisms turn into each other. Empty to find every mapping.
    pub order_constraints: &'p [(usize, usize)],
}

impl<Neighbours, NodeMatch, EdgeMatch> Monomorphism<'_, Neighbours, NodeMatch, EdgeMatch>
where
    Neighbours: Fn(usize, &mut Vec<usize>),
    NodeMatch: Fn(usize, usize) -> bool,
    EdgeMatch: Fn(usize, usize, usize) -> bool,
{
    /// Every mapping, each indexed by pattern node and holding the target node
    /// it was assigned.
    pub(crate) fn all(&self) -> Vec<Vec<usize>> {
        let mut matches = Vec::new();
        self.run(&mut |assignment| {
            matches.push(assignment.to_vec());
            true
        });
        matches
    }

    /// Whether the pattern occurs at all. Stops at the first mapping.
    pub(crate) fn any(&self) -> bool {
        let mut found = false;
        self.run(&mut |_| {
            found = true;
            false
        });
        found
    }

    /// Drives the search, reporting each mapping to `found`, which returns
    /// whether to keep looking.
    pub(crate) fn run(&self, found: &mut impl FnMut(&[usize]) -> bool) {
        if self.pattern_node_count == 0 || self.pattern_node_count > self.target_node_count {
            return;
        }
        with_scratch(|scratch| {
            self.plan(false, scratch);
            Search::new(self, scratch).extend(0, found);
        });
    }

    /// For every target node, whether some mapping with pattern node 0 held
    /// there passes `accept` -- the question a recursive SMARTS asks.
    ///
    /// Each root stops at its first accepted mapping, which is never more work
    /// than listing every mapping and reading the roots off, and on a
    /// symmetric pattern it is far less.
    pub(crate) fn rooted_matches(&self, accept: &mut impl FnMut(&[usize]) -> bool) -> Vec<bool> {
        let mut roots = vec![false; self.target_node_count];
        if self.pattern_node_count == 0 || self.pattern_node_count > self.target_node_count {
            return roots;
        }
        with_scratch(|scratch| {
            // The search order always starts from pattern node 0, so holding
            // it fixed is just starting one level down.
            self.plan(true, scratch);
            debug_assert_eq!(scratch.steps.first().map(|step| step.node), Some(0));
            let mut search = Search::new(self, scratch);
            for (target, root) in roots.iter_mut().enumerate() {
                if !(self.node_match)(0, target) {
                    continue;
                }
                search.assignment[0] = target;
                search.used[target] = true;
                search.extend(1, &mut |assignment| {
                    *root = accept(assignment);
                    !*root
                });
                search.used[target] = false;
                search.assignment[0] = usize::MAX;
            }
        });
        roots
    }

    /// The order pattern nodes are assigned in, left in `scratch.order`: each
    /// one after the first is adjacent to something already placed, so
    /// candidates come from a mapped neighbour's neighbours rather than from
    /// the whole target. A pattern in several pieces simply starts a new run
    /// for each.
    ///
    /// Without costs every run starts at its lowest node (node 0 first) and
    /// grows breadth first. With costs, each run starts at the cheapest
    /// unplaced node (node 0 first when `rooted`), and grows by the node with
    /// the most edges to placed nodes, the cheaper one on a tie: a ring closes
    /// as soon as it can, and a rare atom is placed before the common ones
    /// around it.
    fn search_order(&self, rooted: bool, scratch: &mut Scratch) {
        let n = self.pattern_node_count;
        let Scratch {
            adjacency,
            order,
            placed,
            links,
            ..
        } = scratch;
        if adjacency.len() < n {
            adjacency.resize_with(n, Vec::new);
        }
        for list in &mut adjacency[..n] {
            list.clear();
        }
        for &(first, second) in self.pattern_edges {
            if first < n && second < n {
                adjacency[first].push(second);
                adjacency[second].push(first);
            }
        }
        order.clear();
        placed.clear();
        placed.resize(n, false);

        if self.node_cost.len() != n {
            for seed in 0..n {
                if placed[seed] {
                    continue;
                }
                placed[seed] = true;
                order.push(seed);
                let mut position = order.len() - 1;
                while position < order.len() {
                    let current = order[position];
                    position += 1;
                    for &neighbour in &adjacency[current] {
                        if !placed[neighbour] {
                            placed[neighbour] = true;
                            order.push(neighbour);
                        }
                    }
                }
            }
            return;
        }

        let cost = self.node_cost;
        links.clear();
        links.resize(n, 0);
        while order.len() < n {
            let seed = if rooted && order.is_empty() {
                0
            } else {
                (0..n)
                    .filter(|&node| !placed[node])
                    .min_by_key(|&node| (cost[node], node))
                    .expect("an unplaced node remains")
            };
            let mut next = Some(seed);
            while let Some(node) = next {
                placed[node] = true;
                order.push(node);
                for &neighbour in &adjacency[node] {
                    links[neighbour] += 1;
                }
                next = (0..n)
                    .filter(|&node| !placed[node] && links[node] > 0)
                    .min_by_key(|&node| (std::cmp::Reverse(links[node]), cost[node], node));
            }
        }
    }

    /// What each depth of the search does, worked out once from the order
    /// and left in `scratch.steps` and `scratch.back_edges`.
    ///
    /// The nodes assigned before depth `d` are always `order[..d]`, so which
    /// neighbour a node's candidates come from and which of its edges reach an
    /// already-placed node are the same every time that depth is entered.
    /// Both are taken from the edges in their given order, so the candidates
    /// and the checks come in the order a search that worked them out afresh
    /// would use.
    fn plan(&self, rooted: bool, scratch: &mut Scratch) {
        self.search_order(rooted, scratch);
        let n = self.pattern_node_count;
        let Scratch {
            order,
            placed,
            steps,
            back_edges,
            order_checks,
            ..
        } = scratch;
        placed.clear();
        placed.resize(n, false);
        steps.clear();
        back_edges.clear();
        order_checks.clear();
        for &node in order.iter() {
            let mut anchor = None;
            let start = back_edges.len();
            for (edge_index, &(first, second)) in self.pattern_edges.iter().enumerate() {
                let (other, node_is_first) = if first == node {
                    (second, true)
                } else if second == node {
                    (first, false)
                } else {
                    continue;
                };
                if other >= n || !placed[other] {
                    continue;
                }
                anchor.get_or_insert(other);
                back_edges.push((edge_index, other, node_is_first));
            }
            let checks_start = order_checks.len();
            for &(lower, upper) in self.order_constraints {
                if lower == node && upper < n && placed[upper] {
                    order_checks.push((upper, true));
                } else if upper == node && lower < n && placed[lower] {
                    order_checks.push((lower, false));
                }
            }
            placed[node] = true;
            steps.push(Step {
                node,
                anchor,
                back_edges: start..back_edges.len(),
                order_checks: checks_start..order_checks.len(),
            });
        }
    }
}

/// One depth of the search: the pattern node it assigns, the placed node its
/// candidates are the neighbours of (or `None` to try the whole target), and
/// where in [`Scratch::back_edges`] the edges back to placed nodes that a
/// candidate has to satisfy are.
struct Step {
    node: usize,
    anchor: Option<usize>,
    back_edges: std::ops::Range<usize>,
    /// Where in [`Scratch::order_checks`] the order constraints with the
    /// other node already placed are.
    order_checks: std::ops::Range<usize>,
}

/// Buffers for planning and running one search, kept between searches so
/// that a search on a small molecule allocates nothing.
#[derive(Default)]
struct Scratch {
    adjacency: Vec<Vec<usize>>,
    order: Vec<usize>,
    placed: Vec<bool>,
    links: Vec<usize>,
    steps: Vec<Step>,
    /// The edge, the placed node at its other end, and whether the step's
    /// node is the edge's first.
    back_edges: Vec<(usize, usize, bool)>,
    /// The placed node a step's node is ordered against, and whether the
    /// step's node must take the lower target.
    order_checks: Vec<(usize, bool)>,
    assignment: Vec<usize>,
    used: Vec<bool>,
    candidates: Vec<Vec<usize>>,
}

thread_local! {
    /// Idle scratch buffers. A search that starts inside another one -- a
    /// recursive SMARTS evaluated for a candidate -- takes a second set.
    static SCRATCH: std::cell::RefCell<Vec<Scratch>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_scratch<R>(work: impl FnOnce(&mut Scratch) -> R) -> R {
    let mut scratch = SCRATCH
        .with(|pool| pool.borrow_mut().pop())
        .unwrap_or_default();
    let result = work(&mut scratch);
    SCRATCH.with(|pool| pool.borrow_mut().push(scratch));
    result
}

/// The state of one search: the mapping so far, which target nodes it uses,
/// and a candidate buffer per depth so that no step allocates.
struct Search<'s, Neighbours, NodeMatch, EdgeMatch> {
    problem: &'s Monomorphism<'s, Neighbours, NodeMatch, EdgeMatch>,
    steps: &'s [Step],
    back_edges: &'s [(usize, usize, bool)],
    order_checks: &'s [(usize, bool)],
    assignment: &'s mut Vec<usize>,
    used: &'s mut Vec<bool>,
    candidates: &'s mut Vec<Vec<usize>>,
}

impl<'s, Neighbours, NodeMatch, EdgeMatch> Search<'s, Neighbours, NodeMatch, EdgeMatch>
where
    Neighbours: Fn(usize, &mut Vec<usize>),
    NodeMatch: Fn(usize, usize) -> bool,
    EdgeMatch: Fn(usize, usize, usize) -> bool,
{
    fn new(
        problem: &'s Monomorphism<'s, Neighbours, NodeMatch, EdgeMatch>,
        scratch: &'s mut Scratch,
    ) -> Self {
        let Scratch {
            steps,
            back_edges,
            order_checks,
            assignment,
            used,
            candidates,
            ..
        } = scratch;
        assignment.clear();
        assignment.resize(problem.pattern_node_count, usize::MAX);
        used.clear();
        used.resize(problem.target_node_count, false);
        if candidates.len() < steps.len() {
            candidates.resize_with(steps.len(), Vec::new);
        }
        Self {
            problem,
            steps,
            back_edges,
            order_checks,
            assignment,
            used,
            candidates,
        }
    }

    /// Assigns `steps[depth]`'s node every way it can be, then recurses.
    /// Returns whether the search should continue.
    ///
    /// Extra target edges are not checked -- that is exactly what makes this
    /// a monomorphism rather than an induced isomorphism.
    fn extend(&mut self, depth: usize, found: &mut impl FnMut(&[usize]) -> bool) -> bool {
        if depth == self.steps.len() {
            return found(self.assignment);
        }
        let step = &self.steps[depth];
        let mut candidates = std::mem::take(&mut self.candidates[depth]);
        candidates.clear();
        match step.anchor {
            Some(anchor) => (self.problem.neighbours)(self.assignment[anchor], &mut candidates),
            None => candidates.extend(0..self.problem.target_node_count),
        }

        let mut keep_going = true;
        for &target in &candidates {
            if self.used[target]
                || (!step.order_checks.is_empty()
                    && !self.order_checks[step.order_checks.clone()]
                        .iter()
                        .all(|&(other, lower)| (target < self.assignment[other]) == lower))
                || !(self.problem.node_match)(step.node, target)
            {
                continue;
            }
            if !self.back_edges[step.back_edges.clone()].iter().all(
                |&(edge_index, other, node_is_first)| {
                    let placed = self.assignment[other];
                    if node_is_first {
                        (self.problem.edge_match)(edge_index, target, placed)
                    } else {
                        (self.problem.edge_match)(edge_index, placed, target)
                    }
                },
            ) {
                continue;
            }
            self.assignment[step.node] = target;
            self.used[target] = true;
            keep_going = self.extend(depth + 1, found);
            self.used[target] = false;
            self.assignment[step.node] = usize::MAX;
            if !keep_going {
                break;
            }
        }
        self.candidates[depth] = candidates;
        keep_going
    }
}

/// Order constraints that keep exactly one mapping out of each set of
/// mappings an automorphism group turns into each other.
///
/// `automorphisms` lists every element of the group, the identity included,
/// as images of the pattern nodes. Two mappings `f` and `f ∘ g` lay the
/// pattern over the same target nodes, and a group acts on injective mappings
/// without fixed points, so each orbit has `|G|` mappings. Following Grochow
/// and Kellis (RECOMB 2007), the constraints come from a stabilizer chain:
/// take the lowest node `b` some element moves, require `b`'s target to be
/// lower than that of every other node of `b`'s orbit, and continue with the
/// elements that fix `b`. Exactly one mapping of each orbit satisfies them
/// all.
pub(crate) fn symmetry_breaking_constraints(automorphisms: &[Vec<usize>]) -> Vec<(usize, usize)> {
    let mut group: Vec<&Vec<usize>> = automorphisms.iter().collect();
    let mut constraints = Vec::new();
    while group.len() > 1 {
        let Some(base) = (0..group[0].len()).find(|&node| group.iter().any(|g| g[node] != node))
        else {
            break;
        };
        let mut orbit: Vec<usize> = group.iter().map(|g| g[base]).collect();
        orbit.sort_unstable();
        orbit.dedup();
        constraints.extend(
            orbit
                .into_iter()
                .filter(|&node| node != base)
                .map(|node| (base, node)),
        );
        group.retain(|g| g[base] == base);
    }
    constraints
}
