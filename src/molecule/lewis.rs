//! Lewis structures from connectivity and charge: bond orders, formal charges
//! and unpaired electrons for a molecule whose atoms and bonds are known but
//! whose electrons are not, as after reading coordinates.
//!
//! # What is chosen
//!
//! Every atom takes one *state*: a formal charge `q`, a number of extra bond
//! units `π` beyond its single bonds, and a number of unpaired electrons `r`.
//! Its valence electrons left after bonding, `e - q - (degree + π)`, must be
//! non-negative, and those not unpaired must pair up; the electrons around it,
//! shared and unshared, must fit its shell (two for hydrogen, eight for the
//! second period, twelve for the heavier p-block atoms that expand their
//! octet). The extra bond units must then be realisable as bond orders: a
//! multigraph on the bonds, at most a triple bond each, in which every atom
//! has exactly its `π`. The charges must sum to what each charge group is
//! given.
//!
//! Among all such structures the one with the least cost is returned, the cost
//! being compared in this order:
//!
//! 1. unpaired electrons,
//! 2. electrons missing from the octet of the p-block atoms of groups 14 to
//!    17,
//! 3. the sum of absolute formal charges,
//! 4. how far opposite charges are from each other in the graph, so that
//!    the two charges of a nitro group, an azide or an N-oxide stay together,
//! 5. multiple bonds to silicon, germanium, tin and lead (the double bond
//!    rule),
//! 6. changes from a previous structure of the same atoms, when one is given
//!    (formal charges and unpaired electrons per atom), so that a charge stays
//!    where it was while nothing forces it to move,
//! 7. charge against electronegativity: a positive charge costs more on an
//!    electronegative atom, a negative one on an electropositive atom.
//!
//! The order is what makes the familiar structures come out: a nitro group is
//! `[N+](=O)[O-]` because nitrogen has no room for a fifth bond, a sulfone is
//! `S(=O)(=O)` because sulfur has room and charges cost, carbon monoxide is
//! `[C-]#[O+]` because the octet comes before the charges, and a protonated
//! amine puts its charge on nitrogen, whose octet is full, not on a carbon
//! with six electrons.
//!
//! # Exactness and invariance
//!
//! The search is exact: a branch and bound over the atom states, bounded below
//! by the cheapest state every remaining atom could take, with each complete
//! assignment checked for realisable bond orders by an exhaustive search. Where
//! several structures cost the same -- the Kekulé structures of benzene, the
//! two oxygens an allyl-like anion could charge -- the atoms are visited in the
//! canonical order of the connectivity graph and the first optimum found is
//! kept, so that every numbering of one molecule gets the same structure up to
//! its symmetry. No step budget decides an answer; the node limit in
//! [`LewisOptions`] only turns a search that would not finish into an error.

use crate::molecule::bond::BondOrder;
use crate::molecule::molecular_graph::MolecularGraph;
use crate::portable_math::PortableMath;
use crate::prelude::*;
use chemistry_consts::ElementProperties;
use rustc_hash::FxHashMap;

/// The two atoms of a bond, as atom indices.
type AtomPair = (usize, usize);
/// A bond as its two atom indices and its bond order.
type BondWithOrder = (usize, usize, u8);

/// How the total charge is distributed over the atoms.
#[derive(Debug, Clone)]
pub enum ChargeSpec {
    /// One total over the whole molecule.
    Total(i32),
    /// Disjoint atom groups, each with its own total; atoms in no group form
    /// one more group with total zero.
    Groups(Vec<(Vec<usize>, i32)>),
}

/// Limits of the search.
#[derive(Debug, Clone)]
pub struct LewisOptions {
    /// Largest absolute formal charge one atom may carry.
    pub max_abs_charge: i8,
    /// Largest number of unpaired electrons on one atom.
    pub max_unpaired: u8,
    /// Search nodes after which the search gives up with an error.
    pub node_limit: u64,
}

impl Default for LewisOptions {
    fn default() -> Self {
        Self {
            max_abs_charge: 2,
            max_unpaired: 2,
            node_limit: 50_000_000,
        }
    }
}

/// Why no structure was returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LewisError {
    /// No assignment satisfies the charges and the shells.
    Infeasible,
    /// The search passed [`LewisOptions::node_limit`].
    TooComplex,
    /// A charge group names an atom that does not exist or twice.
    BadGroups,
}

const W_RADICAL: i64 = 1_000_000_000_000_000;
const W_OCTET: i64 = 1_000_000_000_000;
const W_CHARGE: i64 = 1_000_000_000;
const W_HEAVY_PI: i64 = 100_000;
const W_SEPARATION: i64 = 10_000_000;
const W_CHANGE: i64 = 1_000;
const W_ELECTRONEGATIVITY: i64 = 1;
/// Graph distance at which two opposite charges count as fully separated.
const SEPARATION_CAP: i64 = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct State {
    charge: i8,
    pi: u8,
    unpaired: u8,
    cost: i64,
}

/// Valence electrons and shell size of the elements this model covers. Others
/// keep their single bonds, no charge and no unpaired electrons.
fn shell(atomic_number: u8) -> Option<(i32, i32)> {
    let (valence, capacity) = match atomic_number {
        1 => (1, 2),
        3 | 11 | 19 | 37 | 55 => (1, 8),
        4 | 12 | 20 | 38 | 56 => (2, 8),
        5 => (3, 8),
        13 | 31 | 49 => (3, 8),
        6 => (4, 8),
        14 | 32 | 50 | 82 => (4, 8),
        7 => (5, 8),
        15 | 33 | 51 | 83 => (5, 12),
        8 => (6, 8),
        16 | 34 | 52 | 84 => (6, 12),
        9 => (7, 8),
        17 | 35 | 53 | 85 => (7, 12),
        _ => return None,
    };
    Some((valence, capacity))
}

/// The p-block atoms of groups 14 to 17, which a structure should give at
/// least an octet. Group 13 is content with six electrons, as in a borane.
fn wants_octet(atomic_number: u8) -> bool {
    matches!(
        atomic_number,
        6 | 7
            | 8
            | 9
            | 14
            | 15
            | 16
            | 17
            | 32
            | 33
            | 34
            | 35
            | 50
            | 51
            | 52
            | 53
            | 82
            | 83
            | 84
            | 85
    )
}

/// Pauling electronegativity times ten, 25 where the table has none.
fn electronegativity(atomic_number: u8) -> i64 {
    atomic_number
        .electronegativity()
        .map(|value| i64::from(value) / 10)
        .unwrap_or(25)
}

fn states_of(
    atomic_number: u8,
    degree: usize,
    pi_room: usize,
    previous: Option<(i8, u8)>,
    options: &LewisOptions,
) -> Vec<State> {
    let Some((valence, capacity)) = shell(atomic_number) else {
        return vec![State {
            charge: 0,
            pi: 0,
            unpaired: 0,
            cost: 0,
        }];
    };
    let mut states = Vec::new();
    let max_charge = i32::from(options.max_abs_charge);
    for charge in -max_charge..=max_charge {
        for pi in 0..=pi_room as i32 {
            let bonding = degree as i32 + pi;
            let nonbonding = valence - charge - bonding;
            if nonbonding < 0 {
                continue;
            }
            let around = 2 * bonding + nonbonding;
            if around > capacity {
                continue;
            }
            // An anion or a radical expands its octet only through single
            // bonds, as in PF6- or a five-bonded tellurium radical; an anionic
            // halogen with a double bond, or a doubly bonded halogen radical
            // with nine electrons, is not a structure.
            let expanded_by_pi = around > 8 && pi > 0;
            // And only a centre expands: an atom with fewer than three bonds
            // holding more than eight electrons, such as a doubly charged
            // terminal chlorine, is not one.
            if around > 8 && bonding < 3 {
                continue;
            }
            for unpaired in 0..=i32::from(options.max_unpaired).min(nonbonding) {
                if (nonbonding - unpaired) % 2 != 0 {
                    continue;
                }
                if expanded_by_pi && (charge < 0 || unpaired > 0) {
                    continue;
                }
                let missing = if wants_octet(atomic_number) {
                    (8 - around).max(0)
                } else {
                    0
                };
                let charge8 = charge as i8;
                let unpaired8 = unpaired as u8;
                let changed = previous.map_or(0, |(q, r)| {
                    i64::from(q != charge8) + i64::from(r != unpaired8)
                });
                let en = electronegativity(atomic_number);
                let polarity = if charge > 0 {
                    en * i64::from(charge)
                } else if charge < 0 {
                    (40 - en).max(0) * i64::from(-charge)
                } else {
                    0
                };
                // The double bond rule: silicon and its heavier congeners
                // rarely form multiple bonds, so a structure that needs none
                // on them is preferred among otherwise equal ones.
                let heavy_pi = if matches!(atomic_number, 14 | 32 | 50 | 82) {
                    pi
                } else {
                    0
                };
                let cost = W_RADICAL * i64::from(unpaired)
                    + W_OCTET * i64::from(missing)
                    + W_CHARGE * i64::from(charge.abs())
                    + W_HEAVY_PI * i64::from(heavy_pi)
                    + W_CHANGE * changed
                    + W_ELECTRONEGATIVITY * polarity;
                states.push(State {
                    charge: charge8,
                    pi: pi as u8,
                    unpaired: unpaired8,
                    cost,
                });
            }
        }
    }
    // Cheapest first; the rest of the order only has to be fixed.
    states.sort_by_key(|s| (s.cost, s.pi, s.charge, s.unpaired));
    states
}

/// Canonical rank of every atom in the graph of `bonds`, atoms coloured by
/// element: isomorphic inputs get ranks that correspond under the isomorphism.
fn canonical_ranks(atomic_numbers: &[u8], neighbours: &[Vec<usize>]) -> Vec<usize> {
    let n = atomic_numbers.len();
    if n == 0 {
        return Vec::new();
    }
    let bits = usize::BITS as usize;
    let words = n.div_ceil(bits);
    let mut matrix = vec![0usize; n * words];
    for (a, list) in neighbours.iter().enumerate() {
        for &b in list {
            matrix[a * words + b / bits] |= 1usize << (bits - 1 - b % bits);
        }
    }
    let mut elements: Vec<u8> = atomic_numbers.to_vec();
    elements.sort_unstable();
    elements.dedup();
    let colors: Vec<u32> = atomic_numbers
        .iter()
        .map(|z| elements.binary_search(z).unwrap() as u32)
        .collect();
    let mut manager = canonaut::structs::CanonautManager::new(n);
    manager.canonize_with_colors(&matrix, &colors);
    let mut rank = vec![0; n];
    for (position, &atom) in manager.labeling().iter().enumerate() {
        rank[atom as usize] = position;
    }
    rank
}

struct Problem<'a> {
    neighbours: &'a [Vec<usize>],
    order: Vec<usize>,
    states: Vec<Vec<State>>,
    group_of: Vec<usize>,
    group_target: Vec<i32>,
    /// Per group, the smallest and largest charge its atoms after position
    /// `k` of `order` can still add.
    suffix_charge: Vec<Vec<(i32, i32)>>,
    suffix_cost: Vec<i64>,
    previous_order: FxHashMap<(usize, usize), u8>,
    rank: Vec<usize>,
    node_limit: u64,
    nodes: u64,
    /// Nodes whose cost plus bound exceeds this are cut in the current pass;
    /// the smallest such value is the next pass's threshold.
    threshold: i64,
    next_threshold: i64,
    /// Parity of the electron count of every charge group, which the group's
    /// unpaired electrons must share; known when every atom has a shell model
    /// and no bond joins two groups, else one parity for the whole molecule.
    electron_parity: Option<Vec<i32>>,
}

struct Search {
    unpaired: Vec<i32>,
    chosen: Vec<usize>,
    group_sum: Vec<i32>,
    pi_left: Vec<i32>,
    best: Option<(i64, Vec<usize>, Vec<BondWithOrder>)>,
}

impl Problem<'_> {
    fn pi_of(&self, atom: usize, chosen: &[usize]) -> Option<u8> {
        (chosen[atom] != usize::MAX).then(|| self.states[atom][chosen[atom]].pi)
    }

    /// Unpaired electrons still owed: one for every parity group whose
    /// unpaired electrons so far have the wrong parity.
    fn parity_debt(&self, search: &Search) -> i64 {
        self.electron_parity.as_ref().map_or(0, |parity| {
            parity
                .iter()
                .zip(&search.unpaired)
                .filter(|&(p, u)| (p - u).rem_euclid(2) == 1)
                .count() as i64
        })
    }

    /// The parity group of `atom`: its charge group, or the one group of the
    /// whole molecule.
    fn parity_group(&self, atom: usize) -> usize {
        match &self.electron_parity {
            Some(parity) if parity.len() > 1 => self.group_of[atom],
            _ => 0,
        }
    }

    /// How far apart opposite charges are: for every charged atom, the graph
    /// distance to the nearest atom of opposite charge, capped, summed. A
    /// nitro group, an azide or an N-oxide keeps its two charges side by
    /// side; a structure that moves one of them across a ring does not.
    fn separation(&self, chosen: &[usize]) -> i64 {
        let charge = |a: usize| self.states[a][chosen[a]].charge;
        let charged: Vec<usize> = (0..chosen.len()).filter(|&a| charge(a) != 0).collect();
        if !charged.iter().any(|&a| charge(a) > 0) || !charged.iter().any(|&a| charge(a) < 0) {
            return 0;
        }
        let n = chosen.len();
        let mut total = 0;
        for &start in &charged {
            let sign = charge(start).signum();
            let mut distance = vec![i64::MAX; n];
            distance[start] = 0;
            let mut queue = std::collections::VecDeque::from([start]);
            let mut found = SEPARATION_CAP;
            while let Some(a) = queue.pop_front() {
                if distance[a] >= found {
                    break;
                }
                if charge(a).signum() == -sign {
                    found = distance[a];
                    break;
                }
                for &b in &self.neighbours[a] {
                    if distance[b] == i64::MAX {
                        distance[b] = distance[a] + 1;
                        queue.push_back(b);
                    }
                }
            }
            total += found;
        }
        total
    }

    /// Necessary condition for the extra bond units around `atom`: its
    /// neighbours can still take them.
    fn locally_feasible(&self, atom: usize, search: &Search) -> bool {
        let need = search.pi_left[atom];
        if need == 0 {
            return true;
        }
        let mut room = 0;
        for &other in &self.neighbours[atom] {
            let other_room = match self.pi_of(other, &search.chosen) {
                Some(_) => search.pi_left[other],
                None => self.states[other]
                    .iter()
                    .map(|s| i32::from(s.pi))
                    .max()
                    .unwrap_or(0),
            };
            room += other_room.min(2);
        }
        room >= need
    }

    /// Necessary condition for the whole assignment so far: extra bond units
    /// can be placed, half-integrally, so that every decided atom gets exactly
    /// its units and every open atom a number its states allow. Tested as a
    /// flow with lower bounds on the bipartite double cover of the bonds.
    fn globally_feasible(&self, search: &Search) -> bool {
        let n = self.neighbours.len();
        let bounds: Vec<(i32, i32)> = (0..n)
            .map(|a| match self.pi_of(a, &search.chosen) {
                Some(pi) => (i32::from(pi), i32::from(pi)),
                None => (
                    self.states[a]
                        .iter()
                        .map(|s| i32::from(s.pi))
                        .min()
                        .unwrap_or(0),
                    self.states[a]
                        .iter()
                        .map(|s| i32::from(s.pi))
                        .max()
                        .unwrap_or(0),
                ),
            })
            .collect();
        if bounds.iter().all(|&(_, hi)| hi == 0) {
            return true;
        }
        // Nodes: s, t, s', t', then L_i and R_i.
        let (s, t, ss, tt) = (0, 1, 2, 3);
        let left = |i: usize| 4 + i;
        let right = |i: usize| 4 + n + i;
        let mut flow = Flow::new(4 + 2 * n);
        let mut required = 0;
        let mut demand = vec![0i32; 4 + 2 * n];
        for i in 0..n {
            let (lo, hi) = bounds[i];
            if hi == 0 {
                continue;
            }
            for (from, to) in [(s, left(i)), (right(i), t)] {
                flow.arc(from, to, hi - lo);
                demand[to] += lo;
                demand[from] -= lo;
            }
            for &j in &self.neighbours[i] {
                if bounds[j].1 > 0 {
                    flow.arc(left(i), right(j), 2);
                }
            }
        }
        flow.arc(t, s, i32::MAX / 4);
        for (v, &d) in demand.iter().enumerate() {
            if d > 0 {
                flow.arc(ss, v, d);
                required += d;
            } else if d < 0 {
                flow.arc(v, tt, -d);
            }
        }
        flow.max_flow(ss, tt) == required
    }

    fn descend(&mut self, depth: usize, cost: i64, search: &mut Search) -> Result<(), LewisError> {
        self.nodes += 1;
        if self.nodes > self.node_limit {
            return Err(LewisError::TooComplex);
        }
        if let Some((best, _, _)) = &search.best
            && cost + self.suffix_cost[depth] >= *best
        {
            return Ok(());
        }
        // Unpaired electrons have the parity of the electron count: if what is
        // left must still supply an odd number, it costs at least one.
        let parity_debt = self.parity_debt(search);
        let bound = cost + self.suffix_cost[depth] + W_RADICAL * parity_debt;
        if bound > self.threshold {
            self.next_threshold = self.next_threshold.min(bound);
            return Ok(());
        }
        if depth == self.order.len() {
            if search
                .group_sum
                .iter()
                .zip(&self.group_target)
                .any(|(sum, target)| sum != target)
            {
                return Ok(());
            }
            let total = cost + W_SEPARATION * self.separation(&search.chosen);
            if total > self.threshold {
                self.next_threshold = self.next_threshold.min(total);
                return Ok(());
            }
            if search
                .best
                .as_ref()
                .is_some_and(|(best, _, _)| total >= *best)
            {
                return Ok(());
            }
            if let Some(orders) = self.realise(&search.pi_left) {
                search.best = Some((total, search.chosen.clone(), orders));
            }
            return Ok(());
        }
        let atom = self.order[depth];
        let group = self.group_of[atom];
        for index in 0..self.states[atom].len() {
            let state = self.states[atom][index];
            let sum = search.group_sum[group] + i32::from(state.charge);
            let (low, high) = self.suffix_charge[depth + 1][group];
            let target = self.group_target[group];
            if sum + low > target || sum + high < target {
                continue;
            }
            search.chosen[atom] = index;
            let pg = self.parity_group(atom);
            search.unpaired[pg] += i32::from(state.unpaired);
            search.group_sum[group] = sum;
            search.pi_left[atom] = i32::from(state.pi);
            let ok = self.locally_feasible(atom, search)
                && self.neighbours[atom].iter().all(|&other| {
                    search.chosen[other] == usize::MAX || self.locally_feasible(other, search)
                })
                && (index == 0 || self.globally_feasible(search));
            if ok {
                self.descend(depth + 1, cost + state.cost, search)?;
            }
            search.chosen[atom] = usize::MAX;
            search.unpaired[pg] -= i32::from(state.unpaired);
            search.group_sum[group] -= i32::from(state.charge);
            search.pi_left[atom] = 0;
            if let Some((best, _, _)) = &search.best
                && cost + state.cost + self.suffix_cost[depth + 1] >= *best
            {
                // States are sorted by cost: no later one can do better.
                break;
            }
        }
        Ok(())
    }

    /// Bond orders realising the extra units `demand`, if any: an exhaustive
    /// search that tries each atom's previous bond orders first, then its
    /// neighbours in canonical order.
    fn realise(&mut self, demand: &[i32]) -> Option<Vec<(usize, usize, u8)>> {
        let left = demand.to_vec();
        // Parity: every extra unit joins two atoms, in each connected piece of
        // atoms that still need some.
        let n = left.len();
        let mut seen = vec![false; n];
        for start in 0..n {
            if seen[start] || left[start] == 0 {
                continue;
            }
            let mut stack = vec![start];
            seen[start] = true;
            let mut total = 0;
            while let Some(a) = stack.pop() {
                total += left[a];
                for &b in &self.neighbours[a] {
                    if !seen[b] && left[b] > 0 {
                        seen[b] = true;
                        stack.push(b);
                    }
                }
            }
            if total % 2 != 0 {
                return None;
            }
        }
        self.realise_by_matching(&left)
    }

    /// Exact realisation as a perfect matching (Edmonds' blossom algorithm) in
    /// the usual gadget: atom `i` becomes `demand[i]` vertices, a bond that can
    /// take `c` units becomes `c` pairs of vertices, the first of each pair
    /// joined to every copy of one end, the second to every copy of the other,
    /// and the two to each other. A unit on the bond is a pair whose first
    /// vertex is matched to an atom. Previous bond orders seed the matching,
    /// and vertices are numbered in canonical order, so the realisation keeps
    /// what it can and depends on the graph alone.
    fn realise_by_matching(&mut self, demand: &[i32]) -> Option<Vec<(usize, usize, u8)>> {
        let n = demand.len();
        let mut atoms_by_rank: Vec<usize> = (0..n).filter(|&a| demand[a] > 0).collect();
        atoms_by_rank.sort_by_key(|&a| self.rank[a]);
        let mut copies: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut count = 0;
        for &a in &atoms_by_rank {
            for _ in 0..demand[a] {
                copies[a].push(count);
                count += 1;
            }
        }
        // Bonds between atoms that both need units, in canonical order.
        let mut bonds: Vec<(usize, usize)> = Vec::new();
        for &a in &atoms_by_rank {
            for &b in &self.neighbours[a] {
                if demand[b] > 0 && self.rank[a] < self.rank[b] {
                    bonds.push((a, b));
                }
            }
        }
        bonds.sort_by_key(|&(a, b)| (self.rank[a], self.rank[b]));
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut pairs: Vec<(usize, usize, usize, usize)> = Vec::new(); // (a, b, x, y)
        let link = |adjacency: &mut Vec<Vec<usize>>, u: usize, v: usize| {
            adjacency[u].push(v);
            adjacency[v].push(u);
        };
        for &(a, b) in &bonds {
            let capacity = 2.min(demand[a]).min(demand[b]);
            for _ in 0..capacity {
                let x = adjacency.len();
                let y = x + 1;
                adjacency.push(Vec::new());
                adjacency.push(Vec::new());
                for &c in &copies[a] {
                    link(&mut adjacency, c, x);
                }
                for &c in &copies[b] {
                    link(&mut adjacency, y, c);
                }
                link(&mut adjacency, x, y);
                pairs.push((a, b, x, y));
            }
        }
        let total = adjacency.len();
        if !total.is_multiple_of(2) {
            return None;
        }
        let mut mate = vec![usize::MAX; total];
        // Seed: previous units first, then every pair matched to itself.
        let mut seeded: FxHashMap<(usize, usize), u8> = FxHashMap::default();
        for &(a, b, x, y) in &pairs {
            let want = self.previous_order.get(&key(a, b)).copied().unwrap_or(0);
            let have = seeded.get(&key(a, b)).copied().unwrap_or(0);
            if have < want
                && let (Some(&ca), Some(&cb)) = (
                    copies[a].iter().find(|&&c| mate[c] == usize::MAX),
                    copies[b].iter().find(|&&c| mate[c] == usize::MAX),
                )
            {
                mate[ca] = x;
                mate[x] = ca;
                mate[cb] = y;
                mate[y] = cb;
                *seeded.entry(key(a, b)).or_default() += 1;
                continue;
            }
            mate[x] = y;
            mate[y] = x;
        }
        if !perfect_matching(&adjacency, &mut mate, &mut self.nodes) {
            return None;
        }
        let mut extra: FxHashMap<(usize, usize), u8> = FxHashMap::default();
        for &(a, b, x, _) in &pairs {
            if mate[x] < count && copies[a].contains(&mate[x]) {
                *extra.entry(key(a, b)).or_default() += 1;
            }
        }
        let mut orders: Vec<(usize, usize, u8)> =
            extra.into_iter().map(|((a, b), k)| (a, b, k)).collect();
        orders.sort_unstable();
        Some(orders)
    }
}

/// Extends `mate` to a perfect matching of the graph by Edmonds' blossom
/// algorithm, augmenting from each exposed vertex in index order. Returns
/// whether every vertex ends up matched.
fn perfect_matching(adjacency: &[Vec<usize>], mate: &mut [usize], work: &mut u64) -> bool {
    let n = adjacency.len();
    const NONE: usize = usize::MAX;
    for root in 0..n {
        if mate[root] != NONE {
            continue;
        }
        // BFS for an augmenting path from `root`, contracting blossoms.
        let mut parent = vec![NONE; n];
        let mut base: Vec<usize> = (0..n).collect();
        let mut used = vec![false; n];
        used[root] = true;
        let mut queue = std::collections::VecDeque::from([root]);
        let mut augmented = false;
        'search: while let Some(v) = queue.pop_front() {
            for &to in &adjacency[v] {
                *work += 1;
                if base[v] == base[to] || mate[v] == to {
                    continue;
                }
                if to == root || (mate[to] != NONE && parent[mate[to]] != NONE) {
                    // Blossom: find the base, mark, contract.
                    let lca = {
                        let mut seen = vec![false; n];
                        let mut a = v;
                        loop {
                            a = base[a];
                            seen[a] = true;
                            if mate[a] == NONE {
                                break;
                            }
                            a = parent[mate[a]];
                        }
                        let mut b = to;
                        loop {
                            b = base[b];
                            if seen[b] {
                                break b;
                            }
                            b = parent[mate[b]];
                        }
                    };
                    let mut in_blossom = vec![false; n];
                    let mark = |start: usize,
                                child: usize,
                                parent: &mut Vec<usize>,
                                in_blossom: &mut Vec<bool>| {
                        let (mut v, mut child) = (start, child);
                        while base[v] != lca {
                            in_blossom[base[v]] = true;
                            in_blossom[base[mate[v]]] = true;
                            parent[v] = child;
                            child = mate[v];
                            v = parent[mate[v]];
                        }
                    };
                    mark(v, to, &mut parent, &mut in_blossom);
                    mark(to, v, &mut parent, &mut in_blossom);
                    for i in 0..n {
                        if in_blossom[base[i]] {
                            base[i] = lca;
                            if !used[i] {
                                used[i] = true;
                                queue.push_back(i);
                            }
                        }
                    }
                } else if parent[to] == NONE {
                    parent[to] = v;
                    if mate[to] == NONE {
                        // Augment along the path ending at `to`.
                        let mut v = to;
                        while v != NONE {
                            let pv = parent[v];
                            let next = mate[pv];
                            mate[v] = pv;
                            mate[pv] = v;
                            v = next;
                        }
                        augmented = true;
                        break 'search;
                    }
                    used[mate[to]] = true;
                    queue.push_back(mate[to]);
                }
            }
        }
        if !augmented {
            return false;
        }
    }
    true
}

/// Electron-count parity per charge group (see `Problem::electron_parity`).
fn electron_parity(
    atomic_numbers: &[u8],
    neighbours: &[Vec<usize>],
    group_of: &[usize],
    group_target: &[i32],
) -> Option<Vec<i32>> {
    let valence: Vec<i32> = atomic_numbers
        .iter()
        .map(|&z| shell(z).map(|(v, _)| v))
        .collect::<Option<_>>()?;
    let separate = neighbours
        .iter()
        .enumerate()
        .all(|(a, list)| list.iter().all(|&b| group_of[a] == group_of[b]));
    if separate {
        let mut electrons: Vec<i32> = group_target.iter().map(|&q| -q).collect();
        for (a, &v) in valence.iter().enumerate() {
            electrons[group_of[a]] += v;
        }
        Some(electrons.iter().map(|e| e.rem_euclid(2)).collect())
    } else {
        let total: i32 = valence.iter().sum::<i32>() - group_target.iter().sum::<i32>();
        Some(vec![total.rem_euclid(2)])
    }
}

fn key(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

/// The bonds of `molecule` as neighbour lists, each bond once per end,
/// whatever its order.
fn neighbour_lists<M: Molecule>(molecule: &M) -> Vec<Vec<usize>> {
    molecule
        .atom_bonds()
        .iter()
        .map(|bonds| {
            let mut list: Vec<usize> = bonds.iter().map(|b| b.target()).collect();
            list.sort_unstable();
            list.dedup();
            list
        })
        .collect()
}

/// Assigns bond orders, formal charges and unpaired electrons to the atoms
/// and bonds of `connectivity`, whose own orders, charges and radicals are
/// ignored. Hydrogens must be atoms. `previous`, a structure of the same atoms
/// in the same order, makes the least change from it the tie-breaker after the
/// number of charges. See the module documentation for the model.
pub fn assign_lewis_structure(
    connectivity: &MolecularGraph,
    charges: &ChargeSpec,
    previous: Option<&MolecularGraph>,
    options: &LewisOptions,
) -> Result<MolecularGraph, LewisError> {
    let n = connectivity.len();
    let atomic_numbers = connectivity.atomic_numbers().to_vec();
    let neighbours = neighbour_lists(connectivity);
    let previous = previous.filter(|p| p.len() == n && p.atomic_numbers() == atomic_numbers);

    // Charge groups.
    let mut group_of = vec![usize::MAX; n];
    let mut group_target = Vec::new();
    match charges {
        ChargeSpec::Total(total) => {
            group_of.iter_mut().for_each(|g| *g = 0);
            group_target.push(*total);
        }
        ChargeSpec::Groups(groups) => {
            for (index, (atoms, total)) in groups.iter().enumerate() {
                for &atom in atoms {
                    if atom >= n || group_of[atom] != usize::MAX {
                        return Err(LewisError::BadGroups);
                    }
                    group_of[atom] = index;
                }
                group_target.push(*total);
            }
            if group_of.contains(&usize::MAX) {
                let rest = group_target.len();
                group_of
                    .iter_mut()
                    .filter(|g| **g == usize::MAX)
                    .for_each(|g| *g = rest);
                group_target.push(0);
            }
        }
    }

    let rank = canonical_ranks(&atomic_numbers, &neighbours);
    // Breadth first from the canonically first atom of each component,
    // neighbours by rank: an atom's neighbours are decided soon after it, so
    // the local tests below cut early, and the order is still a function of
    // the graph alone.
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut placed = vec![false; n];
    let mut by_rank: Vec<usize> = (0..n).collect();
    by_rank.sort_by_key(|&a| rank[a]);
    for &root in &by_rank {
        if placed[root] {
            continue;
        }
        placed[root] = true;
        let mut queue = std::collections::VecDeque::from([root]);
        while let Some(a) = queue.pop_front() {
            order.push(a);
            let mut next: Vec<usize> = neighbours[a]
                .iter()
                .copied()
                .filter(|&b| !placed[b])
                .collect();
            next.sort_by_key(|&b| rank[b]);
            for b in next {
                placed[b] = true;
                queue.push_back(b);
            }
        }
    }

    // How many extra units an atom could take at most: two per bond to a
    // neighbour that has a shell model and is not hydrogen.
    let pi_room = |atom: usize| -> usize {
        if shell(atomic_numbers[atom]).is_none() || atomic_numbers[atom] == 1 {
            return 0;
        }
        2 * neighbours[atom]
            .iter()
            .filter(|&&b| atomic_numbers[b] != 1 && shell(atomic_numbers[b]).is_some())
            .count()
    };
    let states: Vec<Vec<State>> = (0..n)
        .map(|atom| {
            let before = previous.map(|p| (p.charges()[atom], p.radical_states()[atom]));
            states_of(
                atomic_numbers[atom],
                neighbours[atom].len(),
                pi_room(atom),
                before,
                options,
            )
        })
        .collect();
    if states.iter().any(Vec::is_empty) {
        return Err(LewisError::Infeasible);
    }

    let groups = group_target.len();
    let mut suffix_charge = vec![vec![(0, 0); groups]; n + 1];
    let mut suffix_cost = vec![0i64; n + 1];
    for depth in (0..n).rev() {
        let atom = order[depth];
        suffix_charge[depth] = suffix_charge[depth + 1].clone();
        let low = states[atom]
            .iter()
            .map(|s| i32::from(s.charge))
            .min()
            .unwrap();
        let high = states[atom]
            .iter()
            .map(|s| i32::from(s.charge))
            .max()
            .unwrap();
        let g = group_of[atom];
        suffix_charge[depth][g].0 += low;
        suffix_charge[depth][g].1 += high;
        suffix_cost[depth] = suffix_cost[depth + 1] + states[atom][0].cost;
    }

    let mut previous_order = FxHashMap::default();
    if let Some(p) = previous {
        for (a, bonds) in p.atom_bonds().iter().enumerate() {
            for bond in bonds {
                let extra = match bond.bond_order() {
                    BondOrder::Double => 1,
                    BondOrder::Triple => 2,
                    _ => 0,
                };
                if extra > 0 {
                    previous_order.insert(key(a, bond.target()), extra);
                }
            }
        }
    }

    let parity = electron_parity(&atomic_numbers, &neighbours, &group_of, &group_target);
    let mut problem = Problem {
        neighbours: &neighbours,
        order,
        states,
        group_of,
        group_target,
        suffix_charge,
        suffix_cost,
        previous_order,
        rank,
        node_limit: options.node_limit,
        nodes: 0,
        threshold: 0,
        next_threshold: i64::MAX,
        electron_parity: parity,
    };
    let parity_groups = problem.electron_parity.as_ref().map_or(1, Vec::len);
    let mut search = Search {
        unpaired: vec![0; parity_groups],
        chosen: vec![usize::MAX; n],
        group_sum: vec![0; groups],
        pi_left: vec![0; n],
        best: None,
    };
    // Iterative deepening on the cost: a pass explores only what can still
    // cost at most the threshold, and the next threshold is the cheapest bound
    // a pass cut, widened to the rest of its tier of the change and
    // electronegativity terms. Without it a search with no solution yet has no
    // bound, and walks every cheap but impossible way to place charges.
    // Exact: a pass that finds a structure has explored every node that could
    // beat it.
    let radicals_forced = problem
        .electron_parity
        .as_ref()
        .is_some_and(|p| p.contains(&1));
    problem.threshold = problem.suffix_cost[0]
        + W_RADICAL
            * problem
                .electron_parity
                .as_ref()
                .map_or(0, |p| p.iter().map(|&x| i64::from(x)).sum());
    let result = loop {
        problem.next_threshold = i64::MAX;
        if let Err(e) = problem.descend(0, 0, &mut search) {
            break Err(e);
        }
        if search.best.is_some() || problem.next_threshold == i64::MAX {
            break Ok(());
        }
        let next = problem.next_threshold;
        // Widen to the end of the cost tier the jump reached, at least a
        // charge's worth: small steps where costs are fine-grained, large
        // ones when the answer needs another radical or octet hole.
        // An unpaired electron nearly always leaves an octet short too, which
        // the bound cannot see; with one forced, step by whole octet tiers.
        let jump = next - problem.threshold;
        let floor = if radicals_forced { W_OCTET } else { W_CHARGE };
        let unit = [W_RADICAL, W_OCTET, W_CHARGE]
            .into_iter()
            .find(|&w| jump >= w)
            .unwrap_or(floor)
            .max(floor);
        problem.threshold = next + (unit - 1 - next.rem_euclid(unit));
    };
    result?;
    if problem.nodes > problem.node_limit {
        return Err(LewisError::TooComplex);
    }
    let Some((_, chosen, orders)) = search.best else {
        return Err(LewisError::Infeasible);
    };

    // Build the answer: the atoms with their charges and unpaired electrons,
    // every bond single unless the realisation raised it.
    let mut out = MolecularGraph::from_atoms(
        &atomic_numbers
            .iter()
            .map(|&z| crate::atom::Atom::new(z))
            .collect::<Vec<_>>(),
    );
    let raised: FxHashMap<(usize, usize), u8> =
        orders.into_iter().map(|(a, b, k)| ((a, b), k)).collect();
    for a in 0..n {
        for &b in &neighbours[a] {
            if a < b {
                let order = match raised.get(&(a, b)).copied().unwrap_or(0) {
                    0 => BondOrder::Single,
                    1 => BondOrder::Double,
                    _ => BondOrder::Triple,
                };
                out.add_bond(a, b, order);
            }
        }
    }
    for atom in 0..n {
        let state = problem.states[atom][chosen[atom]];
        out.charges_mut()[atom] = state.charge;
        out.radical_states_mut()[atom] = state.unpaired;
    }
    Ok(out)
}

/// Bonds between atoms at `positions`: every pair closer than the sum of
/// their covalent radii times `form`, and, when `previous` bonds are given,
/// every one of those still closer than the sum times `keep` (`keep >= form`).
/// A bond in the band between the two cutoffs neither forms nor breaks, so an
/// atom vibrating about a cutoff does not make and break a bond every frame.
/// A hydrogen keeps at most one bond: its previous partner while that is
/// within `keep`, else its nearest atom within `form`.
pub fn bonds_from_geometry(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    previous: Option<&[(usize, usize)]>,
    form: f64,
    keep: f64,
) -> Vec<(usize, usize)> {
    let n = atomic_numbers.len();
    let radius: Vec<Option<f64>> = atomic_numbers.iter().map(|z| z.covalent_radius()).collect();
    let had: rustc_hash::FxHashSet<(usize, usize)> = previous
        .map(|bonds| bonds.iter().map(|&(a, b)| key(a, b)).collect())
        .unwrap_or_default();
    let distance = |a: usize, b: usize| -> f64 {
        let (p, q) = (positions[a], positions[b]);
        ((p[0] - q[0]).powi_portable(2)
            + (p[1] - q[1]).powi_portable(2)
            + (p[2] - q[2]).powi_portable(2))
        .sqrt()
    };
    // Ratio of distance to the radius sum, or None for elements without radii.
    let ratio =
        |a: usize, b: usize| -> Option<f64> { Some(distance(a, b) / (radius[a]? + radius[b]?)) };
    let mut bonds = Vec::new();
    for a in 0..n {
        if atomic_numbers[a] == 1 {
            continue;
        }
        for b in a + 1..n {
            if atomic_numbers[b] == 1 {
                continue;
            }
            let Some(r) = ratio(a, b) else { continue };
            if r < form || (had.contains(&(a, b)) && r < keep) {
                bonds.push((a, b));
            }
        }
    }
    for h in (0..n).filter(|&a| atomic_numbers[a] == 1) {
        let kept = had
            .iter()
            .filter(|&&(a, b)| a == h || b == h)
            .map(|&(a, b)| if a == h { b } else { a })
            .filter(|&other| ratio(h, other).is_some_and(|r| r < keep))
            .min_by(|&x, &y| ratio(h, x).unwrap().total_cmp(&ratio(h, y).unwrap()));
        let partner = kept.or_else(|| {
            (0..n)
                .filter(|&other| other != h)
                .filter_map(|other| ratio(h, other).map(|r| (r, other)))
                .filter(|&(r, _)| r < form)
                .min_by(|x, y| x.0.total_cmp(&y.0).then(x.1.cmp(&y.1)))
                .map(|(_, other)| other)
        });
        if let Some(other) = partner {
            bonds.push(key(h, other));
        }
    }
    bonds.sort_unstable();
    bonds
}

/// Charges a ligand may take in the dative model, from a tetra-anion such as
/// EDTA or two porphyrin-like dianions joined, to a dication.
const LIGAND_CHARGES: std::ops::RangeInclusive<i32> = -4..=2;

/// Pauling electronegativity (times ten, as [`electronegativity`]) from which
/// a donor bonded to a metal is expected to keep a full octet of its own:
/// nitrogen (3.04) and above. Below it, a carbene carbon, a phosphorus or a
/// sulfur may lean on the metal for the electrons it lacks.
const OWN_OCTET_ELECTRONEGATIVITY: i64 = 30;

/// Whether `atomic_number` is outside the electron model ([`shell`]): a
/// transition metal, lanthanide or actinide, whose bonds are taken as dative.
fn is_metal_centre(atomic_number: u8) -> bool {
    shell(atomic_number).is_none()
}

/// How a ligand structure ranks in the dative model, smaller first: unpaired
/// electrons, missing octets, formal charges, isolated cations, size of the
/// ligand's charge, and whether its sign is the one a metal's ligand should
/// have.
type LigandRank = (i64, i64, i64, i64, i32, bool);

/// Positive formal charges with no negative charge within two bonds: the
/// isolated cations of a structure, as opposed to the adjacent pairs of a
/// carbonyl ligand, an isocyanide, a nitro group or an N-oxide.
fn isolated_cations(structure: &MolecularGraph) -> i64 {
    let charges = structure.charges();
    let mut count = 0;
    for (atom, &q) in charges.iter().enumerate() {
        if q <= 0 {
            continue;
        }
        let near_anion = structure.atom_bonds()[atom].iter().any(|b| {
            charges[b.target()] < 0
                || structure.atom_bonds()[b.target()]
                    .iter()
                    .any(|c| charges[c.target()] < 0)
        });
        if !near_anion {
            count += i64::from(q);
        }
    }
    count
}

/// [`assign_lewis_structure`] for atoms that include metals outside the
/// electron model, with every bond to such a metal dative.
///
/// The metal's bonds are set aside and each ligand -- each connected piece of
/// the rest -- gets the structure and the charge that suit it alone: fewest
/// unpaired electrons, then fewest electrons missing from octets, then fewest
/// formal charges, then fewest cations without an anion within two bonds,
/// then the smallest charge,
/// and on a tie the negative one, since a ligand gives its electrons to the
/// metal. Within one charge, a structure with the charge on a donor atom is
/// preferred among those the search finds equally good. A donor less electronegative than nitrogen may
/// lack two electrons per metal bond without cost, so a carbene or a
/// carbonyl stays neutral while an oxide or an amide is anionic. The metals
/// take what charge is left, split as evenly as possible in atom order, and
/// their bonds come back as dative bonds from the donor, `[O-]->[Pd+2]`. This
/// is the formal-charge picture of a coordination compound, in which the
/// metal's charge is its oxidation state.
///
/// Without the split, a metal outside the model holds charge zero and every
/// donor bond to it must be balanced by charges on the ligands; with several
/// aromatic ligands the search then faces a plateau of equal-cost assignments
/// and does not finish (953 of 956 tmQMg complexes past five seconds). Split,
/// each ligand is a small search of its own: `|LIGAND_CHARGES|` calls per
/// ligand.
///
/// # Errors
///
/// [`LewisError::Infeasible`] if some ligand has no structure at any charge
/// in [`LIGAND_CHARGES`]; [`LewisError::TooComplex`] as for
/// [`assign_lewis_structure`].
fn assign_with_metal_centres(
    atomic_numbers: &[u8],
    bonds: &[(usize, usize)],
    total: i32,
    options: &LewisOptions,
) -> Result<MolecularGraph, LewisError> {
    let n = atomic_numbers.len();
    let metal: Vec<bool> = atomic_numbers.iter().map(|&z| is_metal_centre(z)).collect();
    let mut metal_degree = vec![0usize; n];
    let mut parent: Vec<usize> = (0..n).collect();
    fn find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    for &(a, b) in bonds {
        match (metal[a], metal[b]) {
            (false, false) => {
                let (ra, rb) = (find(&mut parent, a), find(&mut parent, b));
                parent[ra.max(rb)] = ra.min(rb);
            }
            (true, false) => metal_degree[b] += 1,
            (false, true) => metal_degree[a] += 1,
            (true, true) => {}
        }
    }
    let mut ligands: Vec<Vec<usize>> = Vec::new();
    let mut ligand_of: FxHashMap<usize, usize> = FxHashMap::default();
    for atom in (0..n).filter(|&a| !metal[a]) {
        let root = find(&mut parent, atom);
        let index = *ligand_of.entry(root).or_insert_with(|| {
            ligands.push(Vec::new());
            ligands.len() - 1
        });
        ligands[index].push(atom);
    }

    let mut out = MolecularGraph::from_atoms(
        &atomic_numbers
            .iter()
            .map(|&z| crate::atom::Atom::new(z))
            .collect::<Vec<_>>(),
    );
    let mut ligand_charge = 0;
    for atoms in &ligands {
        let local: FxHashMap<usize, usize> =
            atoms.iter().enumerate().map(|(i, &a)| (a, i)).collect();
        let mut piece = MolecularGraph::from_atoms(
            &atoms
                .iter()
                .map(|&a| crate::atom::Atom::new(atomic_numbers[a]))
                .collect::<Vec<_>>(),
        );
        for &(a, b) in bonds {
            if let (Some(&i), Some(&j)) = (local.get(&a), local.get(&b)) {
                piece.add_bond(i, j, BondOrder::Single);
            }
        }
        let touches_metal = atoms.iter().any(|&a| metal_degree[a] > 0);
        // A donor gives the metal a lone pair, so among structures that tie
        // on charges the one with its charge on the donor -- the carbanion
        // of an alkyl, not its enolate -- is preferred, through the search's
        // least-change tie-breaker against a structure charged there.
        let mut hint = piece.clone();
        for (i, &atom) in atoms.iter().enumerate() {
            hint.charges_mut()[i] = if metal_degree[atom] > 0 { -1 } else { 0 };
        }
        let hint = touches_metal.then_some(&hint);
        let mut best: Option<(LigandRank, i32, MolecularGraph)> = None;
        let mut too_complex = false;
        // Smallest charges first, the preferred sign first among equals; once
        // a structure without unpaired electrons or missing octets is in
        // hand, no later charge can beat it and none is searched, which
        // spares proving that an implausible charge has no structure.
        // A charge that leaves an odd number of electrons forces an unpaired
        // one, and searching where it could sit in a large aromatic ligand is
        // slow; those charges come after all the others.
        let electrons: i32 = atoms
            .iter()
            .filter_map(|&a| shell(atomic_numbers[a]))
            .map(|(v, _)| v)
            .sum();
        let mut order: Vec<i32> = LIGAND_CHARGES.collect();
        order.sort_by_key(|&q| {
            (
                (electrons - q) % 2 != 0,
                q.abs(),
                if touches_metal { q > 0 } else { q < 0 },
            )
        });
        for charge in order {
            // The order is the preference among structures without unpaired
            // electrons or missing octets, so the first such one wins.
            // Every charge counts at least |q| towards the charges a
            // structure carries, so once one without unpaired electrons,
            // missing octets or isolated cations is in hand, a charge of at
            // least that many cannot beat it.
            if best
                .as_ref()
                .is_some_and(|((u, m, total, isolated, _, _), _, _)| {
                    *u == 0 && *m == 0 && *isolated == 0 && i64::from(charge.abs()) >= *total
                })
            {
                break;
            }
            let structure =
                match assign_lewis_structure(&piece, &ChargeSpec::Total(charge), hint, options) {
                    Ok(s) => s,
                    Err(LewisError::Infeasible) => continue,
                    Err(LewisError::TooComplex) => {
                        too_complex = true;
                        continue;
                    }
                    Err(other) => return Err(other),
                };
            let mut unpaired = 0i64;
            let mut short = 0i64;
            let charges_total: i64 = structure
                .charges()
                .iter()
                .map(|&q| i64::from(q.unsigned_abs()))
                .sum();
            let isolated = isolated_cations(&structure);
            for (i, &atom) in atoms.iter().enumerate() {
                let z = atomic_numbers[atom];
                unpaired += i64::from(structure.radical_states()[i]);
                if !wants_octet(z) {
                    continue;
                }
                let Some((valence, _)) = shell(z) else {
                    continue;
                };
                let bonding: i32 = structure.atom_bonds()[i]
                    .iter()
                    .map(|b| match b.bond_order() {
                        BondOrder::Double => 2,
                        BondOrder::Triple => 3,
                        _ => 1,
                    })
                    .sum();
                let nonbonding = valence - i32::from(structure.charges()[i]) - bonding;
                let missing = i64::from((8 - (2 * bonding + nonbonding)).max(0));
                let excused = if electronegativity(z) < OWN_OCTET_ELECTRONEGATIVITY {
                    2 * metal_degree[atom] as i64
                } else {
                    0
                };
                short += (missing - excused).max(0);
            }
            // Smaller is better: unpaired electrons, missing octets, formal
            // charges, cations with no anion within two bonds (an oxonium in
            // a ligand that could instead be a phenolate, unlike the adjacent
            // pair of a carbonyl or a nitro group), size of the ligand's
            // charge, then the sign a ligand of a metal should have.
            let key = (
                unpaired,
                short,
                charges_total,
                isolated,
                charge.abs(),
                if touches_metal {
                    charge > 0
                } else {
                    charge < 0
                },
            );
            if best.as_ref().is_none_or(|(k, _, _)| key < *k) {
                best = Some((key, charge, structure));
            }
        }
        let Some((_, charge, structure)) = best else {
            return Err(if too_complex {
                LewisError::TooComplex
            } else {
                LewisError::Infeasible
            });
        };
        ligand_charge += charge;
        for (i, &atom) in atoms.iter().enumerate() {
            out.charges_mut()[atom] = structure.charges()[i];
            out.radical_states_mut()[atom] = structure.radical_states()[i];
            for b in &structure.atom_bonds()[i] {
                if i < b.target() {
                    out.add_bond(atom, atoms[b.target()], b.bond_order());
                }
            }
        }
    }
    for &(a, b) in bonds {
        match (metal[a], metal[b]) {
            (false, true) => out.add_bond(a, b, BondOrder::Coordinate),
            (true, false) => out.add_bond(b, a, BondOrder::Coordinate),
            (true, true) => out.add_bond(a, b, BondOrder::Single),
            (false, false) => {}
        }
    }
    let metals: Vec<usize> = (0..n).filter(|&a| metal[a]).collect();
    if !metals.is_empty() {
        let left = total - ligand_charge;
        let count = metals.len() as i32;
        for (k, &atom) in metals.iter().enumerate() {
            let share = left.div_euclid(count) + i32::from((k as i32) < left.rem_euclid(count));
            out.charges_mut()[atom] = share.clamp(i32::from(i8::MIN), i32::from(i8::MAX)) as i8;
        }
    } else if ligand_charge != total {
        return Err(LewisError::Infeasible);
    }
    Ok(out)
}

/// Bonds at least this long, as a multiple of the sum of the two covalent
/// radii, may be left out when no Lewis structure fits the bonds as found.
///
/// The value separates the two populations seen on QM9 (B3LYP equilibrium
/// geometries): in the molecules where the distance cutoff bonded an atom
/// across a strained ring -- a five-bonded carbon in an oxetane-fused cage --
/// the spurious bond lay at 1.156 to 1.200 times the radius sum, and the
/// longest real bond of the same molecules at most at 1.144.
pub const LOOSE_BOND_RATIO: f64 = 1.10;

/// The most bonds [`assign_lewis_structure_from_geometry`] leaves out.
pub const MAX_LEFT_OUT_BONDS: usize = 3;

/// [`assign_lewis_structure`] on the `bonds` among atoms at `positions`, and,
/// when no structure fits them, on the bonds left after leaving out the
/// fewest *loose* ones, those at least [`LOOSE_BOND_RATIO`] times the sum of
/// the covalent radii.
///
/// A distance cutoff cannot tell a long bond from a short contact: across a
/// strained four-membered ring the two far atoms come within it, and an atom
/// gets more bonds than its shell can hold. That no Lewis structure exists is
/// the evidence that a bond is spurious, so nothing is left out while one
/// does. Among the sets of loose bonds of the smallest size that make a
/// structure fit, the first in order of decreasing length is taken (ties by
/// atom index), so the longest contacts go first. At most
/// [`MAX_LEFT_OUT_BONDS`] bonds are left out, which bounds the search by
/// `C(loose, 3)` calls; the search over each remaining bond set is exact.
///
/// Returns the structure and the bonds it was built on.
///
/// # Errors
///
/// What [`assign_lewis_structure`] returns for the bonds as given, when no
/// allowed set of left-out bonds makes a structure fit.
pub fn assign_lewis_structure_from_geometry(
    atomic_numbers: &[u8],
    positions: &[[f64; 3]],
    bonds: &[(usize, usize)],
    charges: &ChargeSpec,
    previous: Option<&MolecularGraph>,
    options: &LewisOptions,
) -> Result<(MolecularGraph, Vec<(usize, usize)>), LewisError> {
    let build = |kept: &[(usize, usize)]| {
        let mut connectivity = MolecularGraph::from_atoms(
            &atomic_numbers
                .iter()
                .map(|&z| crate::atom::Atom::new(z))
                .collect::<Vec<_>>(),
        );
        for &(a, b) in kept {
            connectivity.add_bond(a, b, BondOrder::Single);
        }
        connectivity
    };
    // Bonds to a metal outside the electron model are dative; see
    // `assign_with_metal_centres`.
    let solve = |kept: &[(usize, usize)]| -> Result<MolecularGraph, LewisError> {
        let metal_bonded = kept.iter().any(|&(a, b)| {
            is_metal_centre(atomic_numbers[a]) || is_metal_centre(atomic_numbers[b])
        });
        match charges {
            ChargeSpec::Total(total) if metal_bonded => {
                assign_with_metal_centres(atomic_numbers, kept, *total, options)
            }
            _ => assign_lewis_structure(&build(kept), charges, previous, options),
        }
    };
    let first = match solve(bonds) {
        Ok(structure) => return Ok((structure, bonds.to_vec())),
        Err(LewisError::Infeasible) => LewisError::Infeasible,
        Err(other) => return Err(other),
    };
    let ratio = |a: usize, b: usize| -> Option<f64> {
        let (p, q) = (positions.get(a)?, positions.get(b)?);
        let d = ((p[0] - q[0]).powi_portable(2)
            + (p[1] - q[1]).powi_portable(2)
            + (p[2] - q[2]).powi_portable(2))
        .sqrt();
        Some(d / (atomic_numbers[a].covalent_radius()? + atomic_numbers[b].covalent_radius()?))
    };
    let mut loose: Vec<(f64, (usize, usize))> = bonds
        .iter()
        .filter_map(|&(a, b)| ratio(a, b).map(|r| (r, key(a, b))))
        .filter(|&(r, _)| r >= LOOSE_BOND_RATIO)
        .collect();
    loose.sort_by(|x, y| y.0.total_cmp(&x.0).then(x.1.cmp(&y.1)));
    for size in 1..=MAX_LEFT_OUT_BONDS.min(loose.len()) {
        let mut chosen: Vec<usize> = (0..size).collect();
        loop {
            let left_out: rustc_hash::FxHashSet<(usize, usize)> =
                chosen.iter().map(|&i| loose[i].1).collect();
            let kept: Vec<(usize, usize)> = bonds
                .iter()
                .copied()
                .filter(|&(a, b)| !left_out.contains(&key(a, b)))
                .collect();
            match solve(&kept) {
                Ok(structure) => return Ok((structure, kept)),
                Err(LewisError::Infeasible) => {}
                Err(other) => return Err(other),
            }
            // Next combination of `size` indices into `loose`, in
            // lexicographic order, which is decreasing bond length.
            let mut i = size;
            while i > 0 && chosen[i - 1] == loose.len() - size + i - 1 {
                i -= 1;
            }
            if i == 0 {
                break;
            }
            chosen[i - 1] += 1;
            for j in i..size {
                chosen[j] = chosen[j - 1] + 1;
            }
        }
    }
    Err(first)
}

/// Perceives a sequence of geometries of the same atoms, as along a molecular
/// dynamics trajectory, each from the one before: bonds with hysteresis
/// ([`bonds_from_geometry`]) and electrons with the previous structure as the
/// tie-breaker ([`assign_lewis_structure`]).
///
/// A bond also breaks only after `persistence` consecutive frames beyond the
/// `keep` cutoff: in a hot trajectory a stretching vibration crosses any
/// cutoff for a frame or two without the bond being gone.
#[derive(Debug, Clone)]
pub struct LewisTracker {
    pub form: f64,
    pub keep: f64,
    pub persistence: u32,
    pub options: LewisOptions,
    bonds: Option<Vec<(usize, usize)>>,
    stretched: FxHashMap<(usize, usize), u32>,
    structure: Option<MolecularGraph>,
}

impl Default for LewisTracker {
    fn default() -> Self {
        Self {
            form: crate::consts::BOND_TOLERANCE,
            keep: 1.35,
            persistence: 3,
            options: LewisOptions::default(),
            bonds: None,
            stretched: FxHashMap::default(),
            structure: None,
        }
    }
}

impl LewisTracker {
    fn continues(&self, atomic_numbers: &[u8]) -> bool {
        self.structure
            .as_ref()
            .is_some_and(|s| s.atomic_numbers() == atomic_numbers)
    }

    /// The bonds the next frame would get, and the stretch counters that go
    /// with them, without perceiving it.
    fn bonds_and_stretch(
        &self,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
    ) -> (Vec<AtomPair>, FxHashMap<AtomPair, u32>) {
        let previous = self
            .bonds
            .as_deref()
            .filter(|_| self.continues(atomic_numbers));
        let mut bonds =
            bonds_from_geometry(atomic_numbers, positions, previous, self.form, self.keep);
        let mut stretched = FxHashMap::default();
        if let Some(previous) = previous {
            let now: rustc_hash::FxHashSet<(usize, usize)> = bonds.iter().copied().collect();
            let mut held: Vec<(usize, usize)> = Vec::new();
            for &bond in previous {
                if now.contains(&bond) {
                    continue;
                }
                let count = self.stretched.get(&bond).copied().unwrap_or(0) + 1;
                if count < self.persistence {
                    stretched.insert(bond, count);
                    held.push(bond);
                }
            }
            // A held bond of a hydrogen keeps it from taking a new partner.
            let held_h: rustc_hash::FxHashSet<usize> = held
                .iter()
                .flat_map(|&(a, b)| [a, b])
                .filter(|&x| atomic_numbers[x] == 1)
                .collect();
            bonds.retain(|&(a, b)| {
                !(held_h.contains(&a) || held_h.contains(&b)) || previous.contains(&(a, b))
            });
            bonds.extend(held);
            bonds.sort_unstable();
            bonds.dedup();
        }
        (bonds, stretched)
    }

    /// The bonds the next frame would get, without perceiving it.
    pub fn next_bonds(&self, atomic_numbers: &[u8], positions: &[[f64; 3]]) -> Vec<(usize, usize)> {
        self.bonds_and_stretch(atomic_numbers, positions).0
    }

    /// Perceives the next frame.
    pub fn perceive(
        &mut self,
        atomic_numbers: &[u8],
        positions: &[[f64; 3]],
        charges: &ChargeSpec,
    ) -> Result<MolecularGraph, LewisError> {
        let (bonds, stretched) = self.bonds_and_stretch(atomic_numbers, positions);
        let previous = self
            .structure
            .as_ref()
            .filter(|_| self.continues(atomic_numbers));
        let (structure, bonds) = assign_lewis_structure_from_geometry(
            atomic_numbers,
            positions,
            &bonds,
            charges,
            previous,
            &self.options,
        )?;
        self.bonds = Some(bonds);
        self.stretched = stretched;
        self.structure = Some(structure.clone());
        Ok(structure)
    }

    /// Continues with a subset of the atoms, `kept[i]` being the index in the
    /// current frame of atom `i` of the next one, as when a trajectory goes on
    /// with one fragment.
    pub fn restrict(&mut self, kept: &[usize]) {
        let (Some(bonds), Some(structure)) = (&self.bonds, &self.structure) else {
            return;
        };
        let position: FxHashMap<usize, usize> = kept
            .iter()
            .enumerate()
            .map(|(new, &old)| (old, new))
            .collect();
        let map = |(a, b): (usize, usize)| Some(key(*position.get(&a)?, *position.get(&b)?));
        let bonds: Vec<(usize, usize)> = bonds.iter().filter_map(|&bond| map(bond)).collect();
        let stretched = self
            .stretched
            .iter()
            .filter_map(|(&bond, &count)| Some((map(bond)?, count)))
            .collect();
        match structure.subgraph(kept) {
            Ok(sub) => {
                self.bonds = Some(bonds);
                self.stretched = stretched;
                self.structure = Some(sub);
            }
            Err(_) => {
                self.bonds = None;
                self.stretched = FxHashMap::default();
                self.structure = None;
            }
        }
    }
}

/// Max flow by Dinic's algorithm on a small graph, for the feasibility test.
struct Flow {
    head: Vec<usize>,
    next: Vec<usize>,
    to: Vec<usize>,
    cap: Vec<i32>,
    level: Vec<i32>,
    iter: Vec<usize>,
}

impl Flow {
    fn new(nodes: usize) -> Self {
        Self {
            head: vec![usize::MAX; nodes],
            next: Vec::new(),
            to: Vec::new(),
            cap: Vec::new(),
            level: vec![0; nodes],
            iter: vec![0; nodes],
        }
    }

    fn arc(&mut self, from: usize, to: usize, cap: i32) {
        for (a, b, c) in [(from, to, cap), (to, from, 0)] {
            self.to.push(b);
            self.cap.push(c);
            self.next.push(self.head[a]);
            self.head[a] = self.to.len() - 1;
        }
    }

    fn bfs(&mut self, s: usize, t: usize) -> bool {
        self.level.iter_mut().for_each(|l| *l = -1);
        self.level[s] = 0;
        let mut queue = std::collections::VecDeque::from([s]);
        while let Some(v) = queue.pop_front() {
            let mut e = self.head[v];
            while e != usize::MAX {
                let w = self.to[e];
                if self.cap[e] > 0 && self.level[w] < 0 {
                    self.level[w] = self.level[v] + 1;
                    queue.push_back(w);
                }
                e = self.next[e];
            }
        }
        self.level[t] >= 0
    }

    fn dfs(&mut self, v: usize, t: usize, f: i32) -> i32 {
        if v == t {
            return f;
        }
        while self.iter[v] != usize::MAX {
            let e = self.iter[v];
            let w = self.to[e];
            if self.cap[e] > 0 && self.level[w] == self.level[v] + 1 {
                let d = self.dfs(w, t, f.min(self.cap[e]));
                if d > 0 {
                    self.cap[e] -= d;
                    self.cap[e ^ 1] += d;
                    return d;
                }
            }
            self.iter[v] = self.next[e];
        }
        0
    }

    fn max_flow(&mut self, s: usize, t: usize) -> i32 {
        let mut total = 0;
        while self.bfs(s, t) {
            self.iter.clone_from(&self.head);
            loop {
                let f = self.dfs(s, t, i32::MAX);
                if f == 0 {
                    break;
                }
                total += f;
            }
        }
        total
    }
}
