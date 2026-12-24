//! Hyperflows: integer pathways through a reaction network, found by
//! integer programming, and whether one can run from its inputs.
//!
//! A hyperflow fires each reaction of a network a whole number of times,
//! so that every species is balanced except the inputs it may consume and
//! the outputs it may make; it is a pathway in the sense of MØD (Andersen et
//! al., *J. Syst. Chem.* 2019). [`hyperflows`] finds those that make a
//! target, firing as few reactions as possible, one after another, each
//! with reactions the previous ones did not use. A flow may require its
//! target to be autocatalytic: consumed, and made in larger amount.
//!
//! A flow is only a count per reaction, and a balanced one may still be
//! unable to fire: it may need a molecule it makes only later, as a cycle
//! needs one of its own intermediates. [`realize`] looks for an order in
//! which it can fire from its inputs (plus any molecules it may borrow and
//! must give back).
//!
//! The integer programs are solved by `microlp`, through `good_lp`, which is
//! pure Rust and exact but suited to networks of hundreds of reactions, not
//! tens of thousands: cap the expansion (`max_carbons`) accordingly.

use crate::network::NetworkError;
use crate::network::expansion::Expansion;
use good_lp::{
    Expression, ResolutionError, Solution, SolverModel, constraint, variable, variables,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// One reaction of a flow network: species indices, with repeats for
/// stoichiometry, and a label (the rule).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlowReaction {
    pub reactants: Vec<usize>,
    pub products: Vec<usize>,
    pub label: String,
}

/// A reaction network for flows: species by SMILES, reactions by index.
#[derive(Clone, Debug, Default)]
pub struct FlowNetwork {
    pub species: Vec<String>,
    pub reactions: Vec<FlowReaction>,
}

impl FlowNetwork {
    /// Builds a network from reactions given by SMILES; species are added
    /// in order of first appearance, after `species`.
    pub fn new(
        species: impl IntoIterator<Item = String>,
        reactions: impl IntoIterator<Item = (Vec<String>, Vec<String>, String)>,
    ) -> Self {
        let mut net = Self::default();
        let mut index: HashMap<String, usize> = HashMap::new();
        let mut id = |s: String, net: &mut Self| {
            *index.entry(s.clone()).or_insert_with(|| {
                net.species.push(s);
                net.species.len() - 1
            })
        };
        for s in species {
            id(s, &mut net);
        }
        for (reactants, products, label) in reactions {
            let reactants = reactants.into_iter().map(|s| id(s, &mut net)).collect();
            let products = products.into_iter().map(|s| id(s, &mut net)).collect();
            net.reactions.push(FlowReaction {
                reactants,
                products,
                label,
            });
        }
        net
    }

    /// The network an expansion found.
    pub fn from_expansion(expansion: &Expansion) -> Self {
        Self::new(
            expansion.species.iter().map(|m| m.smiles().to_string()),
            expansion
                .reactions
                .iter()
                .map(|r| (r.reactants.clone(), r.products.clone(), r.rule.clone())),
        )
    }

    pub fn species_index(&self, smiles: &str) -> Option<usize> {
        self.species.iter().position(|s| s == smiles)
    }

    /// Net change of each species when reaction `r` fires once.
    fn stoichiometry(&self, r: usize) -> BTreeMap<usize, i64> {
        let mut change = BTreeMap::new();
        for &s in &self.reactions[r].reactants {
            *change.entry(s).or_insert(0) -= 1;
        }
        for &s in &self.reactions[r].products {
            *change.entry(s).or_insert(0) += 1;
        }
        change
    }
}

/// The largest [`FlowQuery::max_count`].
///
/// A 0/1 variable `y` marks each reaction in use, by `firings ≤ max_count · y`.
/// The solver takes a value within 1e-6 of a whole number as that number, so
/// a `y` read as 0 may allow up to `1e-6 · max_count` firings. Below one
/// firing that rounds to none; this limit keeps it at a tenth.
pub const MAX_COUNT: u32 = 100_000;

/// What a flow must do. [`FlowQuery::new`] fills in the usual values:
///
/// ```
/// use oxidane::network::hyperflow::FlowQuery;
///
/// let query = FlowQuery {
///     rounds: Some(6),
///     ..FlowQuery::new(vec![0, 1], 4)
/// };
/// assert_eq!(query.amount, 1);
/// ```
#[derive(Clone, Debug)]
pub struct FlowQuery {
    /// Species it may consume.
    pub inputs: Vec<usize>,
    /// Species it may make; the target is always one.
    pub outputs: Vec<usize>,
    pub target: usize,
    /// How much of the target it makes, net.
    pub amount: u32,
    /// Whether the target must be autocatalytic: at least one in, all of
    /// it used by reactions, and `amount` more out than in.
    pub autocatalytic: bool,
    /// The most times any one reaction fires, at most [`MAX_COUNT`].
    pub max_count: u32,
    /// The most reaction firings in all. Bounding it is what keeps proving
    /// that no further flow exists affordable.
    pub max_firings: Option<u32>,
    /// Whether to skip flows that use every reaction of one already found,
    /// which would add only a detour or a futile cycle to it.
    pub minimal: bool,
    /// If set, only flows that can fire from their inputs, in at most this
    /// many rounds; see [`hyperflows`]. A balanced flow need not: it may
    /// need a molecule it makes only later.
    pub rounds: Option<usize>,
}

impl FlowQuery {
    /// Asks for flows from `inputs` to one `target`: minimal ones, balanced
    /// but not necessarily able to fire, each reaction at most ten times,
    /// with no other outputs.
    pub fn new(inputs: Vec<usize>, target: usize) -> Self {
        const MAX_COUNT_BY_DEFAULT: u32 = 10;
        Self {
            inputs,
            outputs: Vec::new(),
            target,
            amount: 1,
            autocatalytic: false,
            max_count: MAX_COUNT_BY_DEFAULT,
            max_firings: None,
            minimal: true,
            rounds: None,
        }
    }
}

/// An integer hyperflow: how often each reaction fires, and how much of
/// each species goes in and comes out. Reactions and species by index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hyperflow {
    pub reactions: Vec<(usize, u32)>,
    pub inputs: Vec<(usize, u32)>,
    pub outputs: Vec<(usize, u32)>,
}

impl Hyperflow {
    /// The number of reaction firings.
    pub fn len(&self) -> u32 {
        self.reactions.iter().map(|(_, n)| n).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.reactions.is_empty()
    }
}

/// Reactions whose reactants can all be made from `sources`.
fn reachable(net: &FlowNetwork, sources: &[usize]) -> Vec<usize> {
    let mut have: HashSet<usize> = sources.iter().copied().collect();
    let mut usable = vec![false; net.reactions.len()];
    loop {
        let mut grew = false;
        for (r, reaction) in net.reactions.iter().enumerate() {
            if !usable[r] && reaction.reactants.iter().all(|s| have.contains(s)) {
                usable[r] = true;
                grew = true;
                have.extend(reaction.products.iter().copied());
            }
        }
        if !grew {
            break;
        }
    }
    (0..net.reactions.len()).filter(|&r| usable[r]).collect()
}

/// The reactions of `usable` that can be in a balanced flow with these
/// `outputs`: everything a reaction makes must be used by another or leave,
/// so a reaction making a species that is neither an output nor taken by a
/// remaining reaction is dropped, until none is.
fn drain(net: &FlowNetwork, mut usable: Vec<usize>, outputs: &[usize]) -> Vec<usize> {
    loop {
        let taken: HashSet<usize> = usable
            .iter()
            .flat_map(|&r| net.reactions[r].reactants.iter().copied())
            .chain(outputs.iter().copied())
            .collect();
        let before = usable.len();
        usable.retain(|&r| net.reactions[r].products.iter().all(|s| taken.contains(s)));
        if usable.len() == before {
            return usable;
        }
    }
}

/// Up to `limit` hyperflows for `query`, cheapest first: each fires as few
/// reactions as it can while using a set of reactions no earlier one used
/// (with `minimal`, no superset of one either).
///
/// With `rounds`, a flow must also be able to fire from its inputs. The
/// program then schedules the firings in that many rounds: a round fires
/// any reactions whose reactants were all present before it began, which
/// is exact, since rounds can be fired one reaction at a time and any order
/// of firings grouped into rounds. A flow whose causal chains are longer
/// than `rounds` is not found. A catalyst, consumed and made again, is listed
/// among the inputs and the outputs, in the least amount with which the
/// flow fires in that many rounds.
///
/// # Errors
/// If the query names a species the network lacks, takes the target as an
/// input of a flow that is not autocatalytic, or has a `max_count` above
/// [`MAX_COUNT`]; and if the solver fails, which is not the same as finding
/// that there is no flow.
pub fn hyperflows(
    net: &FlowNetwork,
    query: &FlowQuery,
    limit: usize,
) -> Result<Vec<Hyperflow>, NetworkError> {
    if query.max_count > MAX_COUNT {
        return Err(NetworkError::Invalid(format!(
            "max_count is {}, but the solver is exact only up to {MAX_COUNT}",
            query.max_count
        )));
    }
    let n_species = net.species.len();
    for &s in query
        .inputs
        .iter()
        .chain(&query.outputs)
        .chain([&query.target])
    {
        if s >= n_species {
            return Err(NetworkError::SpeciesIndex(s));
        }
    }
    let mut inputs: Vec<usize> = query.inputs.clone();
    let mut outputs: Vec<usize> = query.outputs.clone();
    if query.autocatalytic {
        inputs.push(query.target);
    } else if inputs.contains(&query.target) {
        return Err(NetworkError::Invalid(
            "the target is an input; ask for an autocatalytic flow instead".into(),
        ));
    }
    outputs.push(query.target);
    inputs.sort_unstable();
    inputs.dedup();
    outputs.sort_unstable();
    outputs.dedup();

    // Only reactions whose products can go somewhere can be in a balanced
    // flow, and only those the inputs can feed in one that can fire; a flow
    // that need not fire may lean on molecules it would borrow.
    let fed = if query.rounds.is_some() {
        reachable(net, &inputs)
    } else {
        (0..net.reactions.len()).collect()
    };
    let usable = drain(net, fed, &outputs);
    let changes: Vec<BTreeMap<usize, i64>> = usable.iter().map(|&r| net.stoichiometry(r)).collect();
    let mut found: Vec<Hyperflow> = Vec::new();
    let mut supports: Vec<Vec<usize>> = Vec::new();

    let problem = Problem {
        net,
        query,
        usable,
        changes,
        inputs,
        outputs,
    };
    while found.len() < limit {
        // The cheapest balanced flow, if it can fire, is the cheapest that
        // can; only otherwise is it worth scheduling.
        let Some(mut flow) = problem.solve(&supports, None)? else {
            break;
        };
        if let Some(rounds) = query.rounds.map(|rounds| rounds.max(1))
            && !fires_greedily(net, &flow, rounds)
        {
            let Some(scheduled) = problem.solve(&supports, Some(rounds))? else {
                break;
            };
            flow = problem.with_least_inputs(scheduled, rounds)?;
        }
        if flow.is_empty() {
            break;
        }
        supports.push(flow.reactions.iter().map(|&(r, _)| r).collect());
        found.push(flow);
    }
    Ok(found)
}

/// Whether `flow` fires from its inputs in at most `rounds` rounds when each
/// round fires every reaction, in the order listed, as often as it can.
/// `true` is a proof; `false` is not, as reactions may compete for a species.
fn fires_greedily(net: &FlowNetwork, flow: &Hyperflow, rounds: usize) -> bool {
    let needs: Vec<BTreeMap<usize, u64>> = flow
        .reactions
        .iter()
        .map(|&(r, _)| tally(&net.reactions[r].reactants))
        .collect();
    let mut present: HashMap<usize, u64> = flow
        .inputs
        .iter()
        .map(|&(s, n)| (s, u64::from(n)))
        .collect();
    let mut remaining: Vec<u64> = flow.reactions.iter().map(|&(_, n)| n.into()).collect();
    for _ in 0..rounds {
        let mut made: Vec<(usize, u64)> = Vec::new();
        let mut fired = false;
        for (i, &(r, _)) in flow.reactions.iter().enumerate() {
            let times = needs[i]
                .iter()
                .map(|(s, n)| present.get(s).copied().unwrap_or(0) / n)
                .fold(remaining[i], u64::min);
            if times == 0 {
                continue;
            }
            fired = true;
            remaining[i] -= times;
            for (s, n) in &needs[i] {
                *present.get_mut(s).expect("enough of it is present") -= n * times;
            }
            made.extend(net.reactions[r].products.iter().map(|&s| (s, times)));
        }
        if !fired {
            break;
        }
        for (s, n) in made {
            *present.entry(s).or_insert(0) += n;
        }
    }
    remaining.iter().all(|&n| n == 0)
}

/// How often each species occurs.
fn tally(species: &[usize]) -> BTreeMap<usize, u64> {
    let mut counts = BTreeMap::new();
    for &s in species {
        *counts.entry(s).or_insert(0) += 1;
    }
    counts
}

/// What a solved model gives: `None` if it has no solution, an error if the
/// solver could not tell.
fn outcome<S>(solved: Result<S, ResolutionError>) -> Result<Option<S>, NetworkError> {
    match solved {
        Ok(solution) => Ok(Some(solution)),
        Err(ResolutionError::Infeasible) => Ok(None),
        Err(e) => Err(NetworkError::Solver(e.to_string())),
    }
}

/// What [`hyperflows`] solves for, fixed across its solutions.
struct Problem<'a> {
    net: &'a FlowNetwork,
    query: &'a FlowQuery,
    usable: Vec<usize>,
    changes: Vec<BTreeMap<usize, i64>>,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
}

impl Problem<'_> {
    /// The cheapest flow avoiding `supports`, scheduled in `rounds` rounds
    /// if given, else only balanced.
    fn solve(
        &self,
        supports: &[Vec<usize>],
        rounds: Option<usize>,
    ) -> Result<Option<Hyperflow>, NetworkError> {
        let Self {
            net,
            query,
            usable,
            changes,
            inputs,
            outputs,
        } = self;
        let n_species = net.species.len();
        let scheduled = rounds.is_some();
        let rounds = rounds.unwrap_or(1).max(1);
        // No reaction fires more often than all of them together may.
        let most_firings = query.max_firings.unwrap_or(u32::MAX);
        let big = f64::from(query.max_count.min(most_firings).max(1));
        let mut vars = variables!();
        // fire[t][i]: firings of usable reaction i in round t.
        let fire: Vec<Vec<_>> = (0..rounds)
            .map(|_| {
                usable
                    .iter()
                    .map(|_| vars.add(variable().integer().min(0).max(big)))
                    .collect()
            })
            .collect();
        let used: Vec<_> = usable
            .iter()
            .map(|_| vars.add(variable().binary()))
            .collect();
        // Whether each round fires anything; idle rounds come last.
        let active: Vec<_> = (0..rounds).map(|_| vars.add(variable().binary())).collect();
        let input: BTreeMap<usize, _> = inputs
            .iter()
            .map(|&s| (s, vars.add(variable().integer().min(0))))
            .collect();
        let output: BTreeMap<usize, _> = outputs
            .iter()
            .map(|&s| (s, vars.add(variable().integer().min(0))))
            .collect();
        let total = |i: usize| -> Expression { fire.iter().map(|round| round[i]).sum() };

        let objective: Expression = (0..usable.len()).map(total).sum();
        let firings = objective.clone();
        let mut model = vars.minimise(objective).using(good_lp::microlp);

        // What is present before each round, per species, starting from the
        // inputs; each round takes no more than that.
        let mut present: Vec<Expression> = vec![Expression::from(0.0); n_species];
        for (&s, &v) in &input {
            present[s] += v;
        }
        for round in &fire {
            if scheduled {
                let mut takes: BTreeMap<usize, Expression> = BTreeMap::new();
                for (i, &r) in usable.iter().enumerate() {
                    for &s in &net.reactions[r].reactants {
                        *takes.entry(s).or_insert_with(|| Expression::from(0.0)) += round[i];
                    }
                }
                for (s, take) in takes {
                    model = model.with(constraint!(take - present[s].clone() <= 0));
                }
            }
            for (i, change) in changes.iter().enumerate() {
                for (&s, &c) in change {
                    present[s] += c as f64 * round[i];
                }
            }
        }
        // What is left at the end leaves as outputs; nothing else is left.
        for (s, left) in present.into_iter().enumerate() {
            match output.get(&s) {
                Some(&o) => model = model.with(constraint!(left - o == 0)),
                None => model = model.with(constraint!(left == 0)),
            }
        }
        if scheduled {
            let most = big * usable.len() as f64;
            for (t, round) in fire.iter().enumerate() {
                let fired: Expression = round.iter().copied().sum();
                model = model.with(constraint!(fired - most * active[t] <= 0));
                if t > 0 {
                    model = model.with(constraint!(active[t] - active[t - 1] <= 0));
                }
            }
        }
        for (i, y) in used.iter().enumerate() {
            let f = total(i);
            model = model.with(constraint!(f.clone() - big * *y <= 0));
            model = model.with(constraint!(*y - f <= 0));
        }
        if let Some(most) = query.max_firings {
            model = model.with(constraint!(firings <= f64::from(most)));
        }
        let amount = f64::from(query.amount.max(1));
        let out_t = output[&query.target];
        if query.autocatalytic {
            let in_t = input[&query.target];
            // What goes in must be used by a reaction, not passed through.
            let consumed: Expression = usable
                .iter()
                .enumerate()
                .map(|(i, &r)| {
                    let uses = net.reactions[r]
                        .reactants
                        .iter()
                        .filter(|&&s| s == query.target)
                        .count();
                    uses as f64 * total(i)
                })
                .sum();
            model = model.with(constraint!(in_t >= 1));
            model = model.with(constraint!(consumed - in_t >= 0));
            model = model.with(constraint!(out_t - in_t >= amount));
        } else {
            model = model.with(constraint!(out_t >= amount));
        }
        for support in supports {
            let positions: Vec<usize> = support
                .iter()
                .map(|r| usable.iter().position(|u| u == r).expect("usable"))
                .collect();
            let inside: Expression = positions.iter().map(|&i| used[i]).sum();
            let size = positions.len() as f64;
            if query.minimal {
                // Not all of these again.
                model = model.with(constraint!(inside <= size - 1.0));
            } else {
                // Not exactly these again.
                let outside: Expression = (0..usable.len())
                    .filter(|i| !positions.contains(i))
                    .map(|i| used[i])
                    .sum();
                model = model.with(constraint!(outside - inside >= 1.0 - size));
            }
        }

        let Some(solution) = outcome(model.solve())? else {
            return Ok(None);
        };
        let count = |v| solution.value(v).round() as u32;
        let reactions: Vec<(usize, u32)> = usable
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, fire.iter().map(|round| count(round[i])).sum::<u32>()))
            .filter(|&(_, n)| n > 0)
            .collect();
        let collect = |side: &BTreeMap<usize, _>| {
            let mut out: Vec<(usize, u32)> = side
                .iter()
                .map(|(&s, &v)| (s, count(v)))
                .filter(|&(_, n)| n > 0)
                .collect();
            out.sort_unstable();
            out
        };
        let (mut ins, mut outs) = (collect(&input), collect(&output));
        // What goes in and comes out again cancels; the autocatalytic target
        // is meant to do both.
        for (s, i) in &mut ins {
            if query.autocatalytic && *s == query.target {
                continue;
            }
            if let Some((_, o)) = outs.iter_mut().find(|(t, _)| t == s) {
                let through = (*i).min(*o);
                *i -= through;
                *o -= through;
            }
        }
        ins.retain(|&(_, n)| n > 0);
        outs.retain(|&(_, n)| n > 0);
        let flow = Hyperflow {
            inputs: ins,
            outputs: outs,
            reactions,
        };
        self.check(&flow)?;
        Ok(Some(flow))
    }

    /// Checks in integers that a flow read off the solver's floating-point
    /// solution balances and keeps the limits.
    fn check(&self, flow: &Hyperflow) -> Result<(), NetworkError> {
        let change = self.net_change(&flow.reactions);
        let mut left: BTreeMap<usize, i64> = change;
        for &(s, n) in &flow.inputs {
            *left.entry(s).or_insert(0) += i64::from(n);
        }
        for &(s, n) in &flow.outputs {
            *left.entry(s).or_insert(0) -= i64::from(n);
        }
        let firings: u64 = flow.reactions.iter().map(|&(_, n)| u64::from(n)).sum();
        let within = flow
            .reactions
            .iter()
            .all(|&(_, n)| n <= self.query.max_count.max(1))
            && self
                .query
                .max_firings
                .is_none_or(|most| firings <= most.into());
        if within && left.values().all(|&n| n == 0) {
            Ok(())
        } else {
            Err(NetworkError::Solver(
                "the solution does not balance in whole numbers".into(),
            ))
        }
    }

    /// The net change of each species when `reactions` fire.
    fn net_change(&self, reactions: &[(usize, u32)]) -> BTreeMap<usize, i64> {
        let mut change = BTreeMap::new();
        for &(r, n) in reactions {
            for (s, c) in self.net.stoichiometry(r) {
                *change.entry(s).or_insert(0) += c * i64::from(n);
            }
        }
        change
    }

    /// `flow`, which some schedule of `rounds` rounds can fire, with the
    /// smallest total of inputs with which one can. Its reactions and their
    /// counts stay, so this is a second, much smaller integer program over
    /// how the firings are spread over the rounds.
    fn with_least_inputs(&self, flow: Hyperflow, rounds: usize) -> Result<Hyperflow, NetworkError> {
        let net = self.net;
        // One firing a round is the longest schedule there is any use for.
        let firings: u64 = flow.reactions.iter().map(|&(_, n)| u64::from(n)).sum();
        let rounds = usize::try_from(firings).map_or(rounds, |firings| rounds.min(firings));
        let mut vars = variables!();
        let input: BTreeMap<usize, _> = self
            .inputs
            .iter()
            .map(|&s| (s, vars.add(variable().integer().min(0))))
            .collect();
        let fire: Vec<Vec<_>> = (0..rounds)
            .map(|_| {
                flow.reactions
                    .iter()
                    .map(|&(_, n)| vars.add(variable().integer().min(0).max(n)))
                    .collect()
            })
            .collect();
        let total: Expression = input.values().copied().sum();
        let mut model = vars.minimise(total).using(good_lp::microlp);
        for (i, &(_, n)) in flow.reactions.iter().enumerate() {
            let fired: Expression = fire.iter().map(|round| round[i]).sum();
            model = model.with(constraint!(fired == f64::from(n)));
        }
        let mut present: BTreeMap<usize, Expression> = input
            .iter()
            .map(|(&s, &v)| (s, Expression::from(v)))
            .collect();
        for round in &fire {
            let mut takes: BTreeMap<usize, Expression> = BTreeMap::new();
            for (&(r, _), &times) in flow.reactions.iter().zip(round) {
                for &s in &net.reactions[r].reactants {
                    *takes.entry(s).or_default() += times;
                }
            }
            for (s, take) in takes {
                let there = present.entry(s).or_default().clone();
                model = model.with(constraint!(take - there <= 0));
            }
            for (&(r, _), &times) in flow.reactions.iter().zip(round) {
                for (s, c) in net.stoichiometry(r) {
                    *present.entry(s).or_default() += c as f64 * times;
                }
            }
        }
        // What is left at the end must be an output.
        let change = self.net_change(&flow.reactions);
        for (s, &c) in &change {
            if let Some(&v) = input.get(s) {
                if self.outputs.contains(s) {
                    model = model.with(constraint!(v >= -c as f64));
                } else {
                    model = model.with(constraint!(v == -c as f64));
                }
            }
        }
        if self.query.autocatalytic {
            let target = self.query.target;
            let consumed: u64 = flow
                .reactions
                .iter()
                .map(|&(r, n)| {
                    let reactants = &net.reactions[r].reactants;
                    reactants.iter().filter(|&&s| s == target).count() as u64 * u64::from(n)
                })
                .sum();
            let v = input[&target];
            model = model.with(constraint!(v >= 1));
            model = model.with(constraint!(v <= consumed as f64));
        }
        let solution = outcome(model.solve())?
            .ok_or_else(|| NetworkError::Solver("a scheduled flow has no schedule".into()))?;
        let inputs: Vec<(usize, u32)> = input
            .iter()
            .map(|(&s, &v)| (s, solution.value(v).round() as u32))
            .filter(|&(_, n)| n > 0)
            .collect();
        let mut left = change;
        for &(s, n) in &inputs {
            *left.entry(s).or_insert(0) += i64::from(n);
        }
        let outputs = left
            .into_iter()
            .filter(|&(_, n)| n > 0)
            .map(|(s, n)| (s, n as u32))
            .collect();
        let flow = Hyperflow {
            reactions: flow.reactions,
            inputs,
            outputs,
        };
        self.check(&flow)?;
        Ok(flow)
    }
}

/// An order in which `flow` can fire, starting from its inputs and the
/// `borrow`ed molecules, as reaction indices; `None` if there is none.
///
/// # Errors
/// [`NetworkError::Limit`] after visiting `budget` states without an answer.
pub fn realize(
    net: &FlowNetwork,
    flow: &Hyperflow,
    borrow: &[(usize, u32)],
    budget: usize,
) -> Result<Option<Vec<usize>>, NetworkError> {
    let mut tokens: HashMap<usize, i64> = HashMap::new();
    for &(s, n) in flow.inputs.iter().chain(borrow) {
        *tokens.entry(s).or_insert(0) += i64::from(n);
    }
    let reactions: Vec<usize> = flow.reactions.iter().map(|&(r, _)| r).collect();
    let needs: Vec<HashMap<usize, i64>> = reactions
        .iter()
        .map(|&r| {
            let mut need = HashMap::new();
            for &s in &net.reactions[r].reactants {
                *need.entry(s).or_insert(0) += 1;
            }
            need
        })
        .collect();
    let changes: Vec<BTreeMap<usize, i64>> =
        reactions.iter().map(|&r| net.stoichiometry(r)).collect();
    let mut remaining: Vec<u32> = flow.reactions.iter().map(|&(_, n)| n).collect();
    let mut dead: HashSet<Vec<u32>> = HashSet::new();
    let mut visited = 0usize;

    // Depth first, with the path in `chosen` rather than on the call stack: a
    // flow can fire tens of thousands of times.
    let mut chosen: Vec<usize> = Vec::new();
    let mut next = 0;
    loop {
        // A state is entered with every reaction still to be tried.
        let mut known_dead = false;
        if next == 0 {
            if remaining.iter().all(|&n| n == 0) {
                return Ok(Some(chosen.into_iter().map(|i| reactions[i]).collect()));
            }
            known_dead = dead.contains(&remaining);
            if !known_dead {
                visited += 1;
                if visited > budget {
                    return Err(NetworkError::Limit(format!(
                        "undecided after {budget} states"
                    )));
                }
            }
        }
        let fireable = |i: &usize| {
            remaining[*i] > 0
                && needs[*i]
                    .iter()
                    .all(|(s, &n)| tokens.get(s).copied().unwrap_or(0) >= n)
        };
        let found = if known_dead {
            None
        } else {
            (next..reactions.len()).find(fireable)
        };
        if let Some(i) = found {
            remaining[i] -= 1;
            for (&s, &c) in &changes[i] {
                *tokens.entry(s).or_insert(0) += c;
            }
            chosen.push(i);
            next = 0;
            continue;
        }
        if !known_dead {
            dead.insert(remaining.clone());
        }
        let Some(i) = chosen.pop() else {
            return Ok(None);
        };
        for (&s, &c) in &changes[i] {
            *tokens.entry(s).or_insert(0) -= c;
        }
        remaining[i] += 1;
        next = i + 1;
    }
}
