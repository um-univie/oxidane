//! Autocatalytic cores against brute force: on small random networks, every
//! submatrix `S[X', R']` is tested against the definition by linear
//! programming, and the inclusion-minimal autocatalytic ones must be
//! exactly the cores found.

#![cfg(feature = "network")]

use good_lp::{Expression, SolverModel, constraint, default_solver, variable, variables};
use oxidane::network::autocatalysis::{CoreOptions, autocatalytic_cores};
use oxidane::network::hyperflow::{FlowNetwork, FlowReaction};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use std::collections::BTreeSet;

const NETWORKS: usize = 300;
const SEED: u64 = 20_261_209;

/// A random network with `n` species and `m` reactions in which no species
/// is on both sides of a reaction.
fn random_network(rng: &mut StdRng, n: usize, m: usize) -> FlowNetwork {
    let mut reactions = Vec::new();
    for _ in 0..m {
        let mut order: Vec<usize> = (0..n).collect();
        order.shuffle(rng);
        let k = rng.random_range(1..=2.min(n - 1));
        let l = rng.random_range(1..=2.min(n - k));
        let side = |species: &[usize], rng: &mut StdRng| -> Vec<usize> {
            species
                .iter()
                .flat_map(|&s| std::iter::repeat_n(s, rng.random_range(1..=2)))
                .collect()
        };
        let reactants = side(&order[..k], rng);
        let products = side(&order[k..k + l], rng);
        reactions.push(FlowReaction {
            reactants,
            products,
            label: String::new(),
        });
    }
    FlowNetwork {
        species: (0..n).map(|i| format!("S{i}")).collect(),
        reactions,
    }
}

fn stoichiometry(net: &FlowNetwork) -> Vec<Vec<i64>> {
    let mut s = vec![vec![0; net.reactions.len()]; net.species.len()];
    for (r, reaction) in net.reactions.iter().enumerate() {
        for &x in &reaction.reactants {
            s[x][r] -= 1;
        }
        for &x in &reaction.products {
            s[x][r] += 1;
        }
    }
    s
}

/// The definition: each column has a negative and a positive entry, and
/// some `v ≥ 1` gives `S' v ≥ 1` (equivalent to `v > 0`, `S' v > 0` by
/// scaling).
fn autocatalytic(s: &[Vec<i64>], rows: &[usize], cols: &[usize]) -> bool {
    let signs = cols
        .iter()
        .all(|&r| rows.iter().any(|&x| s[x][r] < 0) && rows.iter().any(|&x| s[x][r] > 0));
    if !signs {
        return false;
    }
    let mut vars = variables!();
    let v: Vec<_> = cols.iter().map(|_| vars.add(variable().min(1.0))).collect();
    let objective: Expression = v.iter().sum();
    let mut problem = vars.minimise(objective).using(default_solver);
    for &x in rows {
        let row: Expression = cols
            .iter()
            .zip(&v)
            .map(|(&r, &var)| s[x][r] as f64 * var)
            .sum();
        problem = problem.with(constraint!(row >= 1.0));
    }
    problem.solve().is_ok()
}

fn members(mask: usize, n: usize) -> Vec<usize> {
    (0..n).filter(|i| mask >> i & 1 == 1).collect()
}

fn brute_force(net: &FlowNetwork) -> BTreeSet<(Vec<usize>, Vec<usize>)> {
    let s = stoichiometry(net);
    let (n, m) = (net.species.len(), net.reactions.len());
    let mut found: Vec<(usize, usize)> = Vec::new();
    for xs in 1..1usize << n {
        for rs in 1..1usize << m {
            if autocatalytic(&s, &members(xs, n), &members(rs, m)) {
                found.push((xs, rs));
            }
        }
    }
    found
        .iter()
        .filter(|&&(xs, rs)| {
            !found
                .iter()
                .any(|&(ys, qs)| (ys, qs) != (xs, rs) && ys & !xs == 0 && qs & !rs == 0)
        })
        .map(|&(xs, rs)| (members(xs, n), members(rs, m)))
        .collect()
}

/// Whether one circuit along the child selection visits every species of a
/// core; if none does, the core is a union of several circuits.
fn one_circuit(net: &FlowNetwork, selection: &[(usize, usize)]) -> bool {
    fn permutations(rest: &mut Vec<usize>, k: usize, f: &mut dyn FnMut(&[usize]) -> bool) -> bool {
        if k == rest.len() {
            return f(rest);
        }
        for i in k..rest.len() {
            rest.swap(k, i);
            if permutations(rest, k + 1, f) {
                return true;
            }
            rest.swap(k, i);
        }
        false
    }
    let n = selection.len();
    let mut rest: Vec<usize> = (1..n).collect();
    permutations(&mut rest, 0, &mut |rest| {
        let order: Vec<usize> = std::iter::once(0).chain(rest.iter().copied()).collect();
        (0..n).all(|k| {
            let (_, r) = selection[order[k]];
            let (next, _) = selection[order[(k + 1) % n]];
            net.reactions[r].products.contains(&next)
        })
    })
}

#[test]
fn cores_match_brute_force_on_random_networks() {
    let mut rng = StdRng::seed_from_u64(SEED);
    let mut with_cores = 0;
    let mut unions = 0;
    for i in 0..NETWORKS {
        let (n, m) = if i % 2 == 0 {
            (rng.random_range(2..=5), rng.random_range(2..=5))
        } else {
            (rng.random_range(5..=6), rng.random_range(5..=6))
        };
        let net = random_network(&mut rng, n, m);
        let expected = brute_force(&net);
        let cores = autocatalytic_cores(&net, &CoreOptions::default()).unwrap();
        unions += cores
            .iter()
            .filter(|c| !one_circuit(&net, &c.selection))
            .count();
        let found: BTreeSet<(Vec<usize>, Vec<usize>)> = cores
            .into_iter()
            .map(|c| (c.species, c.reactions))
            .collect();
        assert_eq!(found, expected, "network {i}: {:?}", net.reactions);
        for (species, reactions) in &expected {
            assert_eq!(species.len(), reactions.len(), "cores are square");
        }
        with_cores += usize::from(!expected.is_empty());
    }
    assert!(
        with_cores > NETWORKS / 10,
        "only {with_cores} networks had cores"
    );
    assert!(unions > 0, "no core needed assembly from several circuits");
}

#[test]
fn a_size_bound_gives_exactly_the_small_cores() {
    let mut rng = StdRng::seed_from_u64(SEED + 1);
    for _ in 0..NETWORKS {
        let (n, m) = (rng.random_range(2..=6), rng.random_range(2..=6));
        let net = random_network(&mut rng, n, m);
        let all = autocatalytic_cores(&net, &CoreOptions::default()).unwrap();
        for bound in 1..=3 {
            let options = CoreOptions {
                max_reactions: Some(bound),
                ..Default::default()
            };
            let small = autocatalytic_cores(&net, &options).unwrap();
            let expected: Vec<_> = all
                .iter()
                .filter(|c| c.reactions.len() <= bound)
                .cloned()
                .collect();
            assert_eq!(small, expected);
        }
    }
}

/// Layers in which every species makes every species of the next, and the
/// last the first again: WIDTH^LAYERS circuits from few reactions.
#[test]
fn the_fluffle_limit_covers_the_circuits() {
    const LAYERS: usize = 5;
    const WIDTH: usize = 4;
    let reactions = (0..LAYERS).flat_map(|layer| {
        (0..WIDTH * WIDTH).map(move |i| {
            let name = |l: usize, w: usize| format!("{}-{w}", l % LAYERS);
            (
                vec![name(layer, i / WIDTH)],
                vec![name(layer + 1, i % WIDTH)],
                String::new(),
            )
        })
    });
    let net = FlowNetwork::new(Vec::new(), reactions);
    let options = CoreOptions {
        max_fluffles: Some(10),
        ..Default::default()
    };
    assert!(matches!(
        autocatalytic_cores(&net, &options),
        Err(oxidane::network::NetworkError::Limit(_))
    ));
}
