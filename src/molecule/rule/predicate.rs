//! Predicates that decide which applications of a reaction rule count, as
//! MØD's `leftPredicate` and `rightPredicate` do (Andersen, Flamm, Merkle &
//! Stadler 2016, doi:10.1007/978-3-319-40530-8_5).
//!
//! A [`ReactionPredicate`] looks at one application: the reactants a rule is
//! applied to and the products it gives. An application the predicate
//! rejects is dropped as if the rule had not matched, so a network expanded
//! with it lacks the reaction, and a simulation never fires it.
//!
//! Most predicates are a [`MoleculeTest`] with a quantifier over one side:
//! "some product contains a benzene ring" is
//! `ReactionPredicate::products(Quantifier::Any, MoleculeTest::contains("c1ccccc1")?)`.
//! For anything else, [`ReactionPredicate::left`] and
//! [`ReactionPredicate::reaction`] take a function of the reactants, or of
//! both sides.
//!
//! Each part of a predicate is checked as early as it can be:
//!
//! 1. Parts that look only at the reactants run before the rule is applied.
//! 2. Element, heavy-atom and charge tests on products run on the raw
//!    products, before they are canonicalized.
//! 3. Everything else runs on the canonical products.
//!
//! Only the top-level conjunction is split this way; a disjunction or
//! negation runs at the stage of its latest part.

use std::fmt;
use std::ops::{Bound, Not, RangeBounds};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::io::{AtomExpression, CxSMARTSError, CxSMARTSPattern, parse_cxsmarts};
use crate::molecule::canonical::CanonicalMolecule;
use crate::molecule::molecular_graph::MolecularGraph;

/// Atomic number of hydrogen, which canonical molecules keep implicit, so
/// that element tests cannot count it.
const HYDROGEN: u8 = 1;

/// Why a predicate could not be built.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum PredicateError {
    /// The SMARTS did not parse.
    Smarts(CxSMARTSError),
    /// A reaction SMARTS (with `>>`) was given where a molecule pattern belongs.
    ReactionSmarts(String),
    /// Hydrogens are implicit in canonical molecules; count them with a
    /// SMARTS such as `[#6;H2]` instead.
    Hydrogen,
}

impl fmt::Display for PredicateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Smarts(e) => write!(f, "invalid SMARTS: {e}"),
            Self::ReactionSmarts(s) => write!(
                f,
                "{s:?} is a reaction SMARTS; a molecule test takes a pattern without '>>'"
            ),
            Self::Hydrogen => write!(
                f,
                "hydrogens are implicit and cannot be counted as an element; use a SMARTS such as [#6;H2]"
            ),
        }
    }
}

impl std::error::Error for PredicateError {}

impl From<CxSMARTSError> for PredicateError {
    fn from(e: CxSMARTSError) -> Self {
        Self::Smarts(e)
    }
}

/// A parsed SMARTS pattern with the text it came from.
pub struct Substructure {
    smarts: String,
    pattern: CxSMARTSPattern,
}

impl Substructure {
    /// Parses a molecule SMARTS.
    ///
    /// # Errors
    /// If it does not parse, or is a reaction SMARTS.
    pub fn new(smarts: &str) -> Result<Self, PredicateError> {
        if smarts.contains(">>") {
            return Err(PredicateError::ReactionSmarts(smarts.to_string()));
        }
        Ok(Self {
            smarts: smarts.to_string(),
            pattern: parse_cxsmarts(smarts)?,
        })
    }

    /// The SMARTS text.
    pub fn smarts(&self) -> &str {
        &self.smarts
    }

    /// Whether the SMARTS tests a mass number, as `[13C]` and `[!13C]` do,
    /// also inside `$()`.
    fn names_isotope(&self) -> bool {
        self.pattern.atoms.iter().any(tests_isotope)
    }

    /// Whether the molecule contains the pattern.
    pub fn matches(&self, molecule: &CanonicalMolecule) -> bool {
        self.pattern
            .matches_with(molecule.graph(), molecule.match_context())
    }

    /// The number of distinct atom sets the pattern matches, so that a
    /// benzene ring counts once however many of its symmetries match.
    /// Lists every match: exponential in the worst case, like any
    /// subgraph enumeration.
    pub fn count(&self, molecule: &CanonicalMolecule) -> usize {
        let mut sets = self
            .pattern
            .find_matches_with(molecule.graph(), molecule.match_context());
        sets.sort_unstable();
        sets.dedup();
        sets.len()
    }
}

impl fmt::Debug for Substructure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Substructure({:?})", self.smarts)
    }
}

fn tests_isotope(atom: &AtomExpression) -> bool {
    match atom {
        AtomExpression::Isotope(_) => true,
        AtomExpression::Recursive(smarts) => {
            parse_cxsmarts(smarts).is_ok_and(|p| p.atoms.iter().any(tests_isotope))
        }
        AtomExpression::Logical { operands, .. } => operands.iter().any(tests_isotope),
        _ => false,
    }
}

/// The inclusive `(min, max)` of a range; `min > max` if it is empty.
fn bounds<T: Copy + Ord>(
    range: impl RangeBounds<T>,
    lowest: T,
    highest: T,
    pred: impl Fn(T) -> Option<T>,
    succ: impl Fn(T) -> Option<T>,
) -> (T, T) {
    let lo = match range.start_bound() {
        Bound::Included(&v) => Some(v),
        Bound::Excluded(&v) => succ(v),
        Bound::Unbounded => Some(lowest),
    };
    let hi = match range.end_bound() {
        Bound::Included(&v) => Some(v),
        Bound::Excluded(&v) => pred(v),
        Bound::Unbounded => Some(highest),
    };
    match (lo, hi) {
        (Some(lo), Some(hi)) => (lo, hi),
        _ => (highest, lowest),
    }
}

fn count_bounds(range: impl RangeBounds<usize>) -> (usize, usize) {
    bounds(
        range,
        0,
        usize::MAX,
        |v| v.checked_sub(1),
        |v| v.checked_add(1),
    )
}

/// A function of one molecule, for [`MoleculeTest::custom`].
pub type MoleculeFn = Arc<dyn Fn(&CanonicalMolecule) -> bool + Send + Sync>;
/// A function of the reactants, for [`ReactionPredicate::left`].
pub type LeftFn = Arc<dyn Fn(&[&CanonicalMolecule]) -> bool + Send + Sync>;
/// A function of the reactants and products, for [`ReactionPredicate::reaction`].
pub type ReactionFn =
    Arc<dyn Fn(&[&CanonicalMolecule], &[CanonicalMolecule]) -> bool + Send + Sync>;

/// A test on one molecule. Combine tests with [`MoleculeTest::and`],
/// [`MoleculeTest::or`] and `!`.
#[derive(Clone)]
#[non_exhaustive]
pub enum MoleculeTest {
    /// The molecule contains the substructure.
    Contains(Arc<Substructure>),
    /// The number of distinct matches of the substructure is within `min..=max`.
    Count {
        pattern: Arc<Substructure>,
        min: usize,
        max: usize,
    },
    /// The number of atoms of element `z` is within `min..=max`.
    Element { z: u8, min: usize, max: usize },
    /// The number of heavy atoms is within `min..=max`.
    HeavyAtoms { min: usize, max: usize },
    /// The total formal charge is within `min..=max`.
    Charge { min: i32, max: i32 },
    /// The test fails.
    Not(Box<MoleculeTest>),
    /// Every test passes; true if there are none.
    All(Vec<MoleculeTest>),
    /// Some test passes; false if there are none.
    Any(Vec<MoleculeTest>),
    /// A function of the canonical molecule.
    Custom(MoleculeFn),
}

impl MoleculeTest {
    /// The molecule contains the SMARTS substructure.
    ///
    /// # Errors
    /// If the SMARTS does not parse or is a reaction SMARTS.
    pub fn contains(smarts: &str) -> Result<Self, PredicateError> {
        Ok(Self::Contains(Arc::new(Substructure::new(smarts)?)))
    }

    /// The SMARTS matches a number of distinct atom sets within `range`,
    /// such as `..=2` for at most two benzene rings.
    ///
    /// # Errors
    /// If the SMARTS does not parse or is a reaction SMARTS.
    pub fn count(smarts: &str, range: impl RangeBounds<usize>) -> Result<Self, PredicateError> {
        let (min, max) = count_bounds(range);
        Ok(Self::Count {
            pattern: Arc::new(Substructure::new(smarts)?),
            min,
            max,
        })
    }

    /// The number of atoms of atomic number `z` is within `range`, such as
    /// `element(6, ..=6)` for at most six carbons.
    ///
    /// # Errors
    /// For hydrogen, which canonical molecules keep implicit.
    pub fn element(z: u8, range: impl RangeBounds<usize>) -> Result<Self, PredicateError> {
        if z == HYDROGEN {
            return Err(PredicateError::Hydrogen);
        }
        let (min, max) = count_bounds(range);
        Ok(Self::Element { z, min, max })
    }

    /// The number of heavy atoms is within `range`.
    pub fn heavy_atoms(range: impl RangeBounds<usize>) -> Self {
        let (min, max) = count_bounds(range);
        Self::HeavyAtoms { min, max }
    }

    /// The total formal charge is within `range`.
    pub fn charge(range: impl RangeBounds<i32>) -> Self {
        let (min, max) = bounds(
            range,
            i32::MIN,
            i32::MAX,
            |v| v.checked_sub(1),
            |v| v.checked_add(1),
        );
        Self::Charge { min, max }
    }

    /// A function of the canonical molecule. It runs after canonicalization,
    /// on every product it is asked about, so it is slower than the built-in
    /// tests.
    pub fn custom(f: impl Fn(&CanonicalMolecule) -> bool + Send + Sync + 'static) -> Self {
        Self::Custom(Arc::new(f))
    }

    /// Both tests pass.
    pub fn and(self, other: Self) -> Self {
        match self {
            Self::All(mut tests) => {
                tests.push(other);
                Self::All(tests)
            }
            first => Self::All(vec![first, other]),
        }
    }

    /// Either test passes.
    pub fn or(self, other: Self) -> Self {
        match self {
            Self::Any(mut tests) => {
                tests.push(other);
                Self::Any(tests)
            }
            first => Self::Any(vec![first, other]),
        }
    }

    fn may_see_isotopes(&self) -> bool {
        match self {
            Self::Contains(p) | Self::Count { pattern: p, .. } => p.names_isotope(),
            Self::Element { .. } | Self::HeavyAtoms { .. } | Self::Charge { .. } => false,
            Self::Custom(_) => true,
            Self::Not(t) => t.may_see_isotopes(),
            Self::All(ts) | Self::Any(ts) => ts.iter().any(Self::may_see_isotopes),
        }
    }

    /// Whether the test needs only element counts and charges, which the raw
    /// product graph already has.
    fn is_formula(&self) -> bool {
        match self {
            Self::Element { .. } | Self::HeavyAtoms { .. } | Self::Charge { .. } => true,
            Self::Contains(_) | Self::Count { .. } | Self::Custom(_) => false,
            Self::Not(t) => t.is_formula(),
            Self::All(ts) | Self::Any(ts) => ts.iter().all(Self::is_formula),
        }
    }

    /// The test on a raw graph; only for tests with [`Self::is_formula`].
    fn test_graph(&self, graph: &MolecularGraph) -> bool {
        match self {
            Self::Element { z, min, max } => {
                let n = graph.atomic_numbers.iter().filter(|&&a| a == *z).count();
                (*min..=*max).contains(&n)
            }
            Self::HeavyAtoms { min, max } => {
                let n = graph
                    .atomic_numbers
                    .iter()
                    .filter(|&&a| a > HYDROGEN)
                    .count();
                (*min..=*max).contains(&n)
            }
            Self::Charge { min, max } => {
                let q: i32 = graph.charges.iter().map(|&c| i32::from(c)).sum();
                (*min..=*max).contains(&q)
            }
            Self::Not(t) => !t.test_graph(graph),
            Self::All(ts) => ts.iter().all(|t| t.test_graph(graph)),
            Self::Any(ts) => ts.iter().any(|t| t.test_graph(graph)),
            Self::Contains(_) | Self::Count { .. } | Self::Custom(_) => {
                unreachable!("structural tests run on canonical molecules")
            }
        }
    }

    /// Whether the molecule passes the test.
    pub fn test(&self, molecule: &CanonicalMolecule) -> bool {
        match self {
            Self::Contains(p) => p.matches(molecule),
            Self::Count { pattern, min, max } => {
                let n = pattern.count(molecule);
                (*min..=*max).contains(&n)
            }
            Self::Element { .. } | Self::HeavyAtoms { .. } | Self::Charge { .. } => {
                self.test_graph(molecule.graph())
            }
            Self::Not(t) => !t.test(molecule),
            Self::All(ts) => ts.iter().all(|t| t.test(molecule)),
            Self::Any(ts) => ts.iter().any(|t| t.test(molecule)),
            Self::Custom(f) => f(molecule),
        }
    }
}

impl Not for MoleculeTest {
    type Output = Self;
    fn not(self) -> Self {
        match self {
            Self::Not(inner) => *inner,
            other => Self::Not(Box::new(other)),
        }
    }
}

impl fmt::Debug for MoleculeTest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Contains(p) => write!(f, "contains({:?})", p.smarts()),
            Self::Count { pattern, min, max } => {
                write!(f, "count({:?}, {min}..={max})", pattern.smarts())
            }
            Self::Element { z, min, max } => write!(f, "element({z}, {min}..={max})"),
            Self::HeavyAtoms { min, max } => write!(f, "heavy_atoms({min}..={max})"),
            Self::Charge { min, max } => write!(f, "charge({min}..={max})"),
            Self::Not(t) => write!(f, "!{t:?}"),
            Self::All(ts) => f.debug_tuple("all").field(ts).finish(),
            Self::Any(ts) => f.debug_tuple("any").field(ts).finish(),
            Self::Custom(_) => write!(f, "custom(..)"),
        }
    }
}

/// How many molecules of a side must pass a test.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Quantifier {
    /// Every molecule; true for an empty side.
    All,
    /// At least one molecule.
    Any,
    /// No molecule.
    None,
}

impl Quantifier {
    fn over<T>(self, items: &[T], test: impl Fn(&T) -> bool) -> bool {
        match self {
            Self::All => items.iter().all(test),
            Self::Any => items.iter().any(test),
            Self::None => !items.iter().any(test),
        }
    }
}

/// A test on one application of a rule: its reactants and products.
/// Combine predicates with [`ReactionPredicate::and`],
/// [`ReactionPredicate::or`] and `!`.
#[derive(Clone)]
#[non_exhaustive]
pub enum ReactionPredicate {
    /// The quantified test over the reactants.
    Reactants(Quantifier, MoleculeTest),
    /// The quantified test over the products, each connected component a
    /// molecule.
    Products(Quantifier, MoleculeTest),
    /// A function of the reactants, run before the rule is applied.
    Left(LeftFn),
    /// A function of the reactants and the canonical products.
    Reaction(ReactionFn),
    /// The products hold more distinct matches of the substructure, in
    /// all, than the reactants: the reaction makes one.
    Forms(Arc<Substructure>),
    /// The products hold fewer distinct matches of the substructure, in
    /// all, than the reactants: the reaction destroys one.
    Breaks(Arc<Substructure>),
    /// The predicate fails.
    Not(Box<ReactionPredicate>),
    /// Every predicate holds; true if there are none.
    All(Vec<ReactionPredicate>),
    /// Some predicate holds; false if there are none.
    Any(Vec<ReactionPredicate>),
}

/// When a predicate can first be checked, in the order they come.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    Reactants,
    RawProducts,
    Products,
}

/// The products as far as they are known when a predicate runs.
#[derive(Clone, Copy)]
enum ProductView<'a> {
    Raw(&'a [MolecularGraph]),
    Canonical(&'a [CanonicalMolecule]),
}

impl ReactionPredicate {
    /// The quantified test over the reactants.
    pub fn reactants(quantifier: Quantifier, test: MoleculeTest) -> Self {
        Self::Reactants(quantifier, test)
    }

    /// The quantified test over the products.
    pub fn products(quantifier: Quantifier, test: MoleculeTest) -> Self {
        Self::Products(quantifier, test)
    }

    /// A function of the reactants, as MØD's `leftPredicate`. It runs
    /// before the rule is applied, so it saves the work of applying it.
    pub fn left(f: impl Fn(&[&CanonicalMolecule]) -> bool + Send + Sync + 'static) -> Self {
        Self::Left(Arc::new(f))
    }

    /// A function of the reactants and canonical products, as MØD's
    /// `rightPredicate`.
    pub fn reaction(
        f: impl Fn(&[&CanonicalMolecule], &[CanonicalMolecule]) -> bool + Send + Sync + 'static,
    ) -> Self {
        Self::Reaction(Arc::new(f))
    }

    /// The reaction makes the SMARTS substructure: the products hold more
    /// distinct matches of it, in all, than the reactants. Ring closures
    /// such as `forms("c1ccccc1")` are the usual case.
    ///
    /// # Errors
    /// If the SMARTS does not parse or is a reaction SMARTS.
    pub fn forms(smarts: &str) -> Result<Self, PredicateError> {
        Ok(Self::Forms(Arc::new(Substructure::new(smarts)?)))
    }

    /// The reaction destroys the SMARTS substructure: the products hold
    /// fewer distinct matches of it, in all, than the reactants.
    ///
    /// # Errors
    /// If the SMARTS does not parse or is a reaction SMARTS.
    pub fn breaks(smarts: &str) -> Result<Self, PredicateError> {
        Ok(Self::Breaks(Arc::new(Substructure::new(smarts)?)))
    }

    /// Both predicates hold.
    pub fn and(self, other: Self) -> Self {
        match self {
            Self::All(mut ps) => {
                ps.push(other);
                Self::All(ps)
            }
            first => Self::All(vec![first, other]),
        }
    }

    /// Either predicate holds.
    pub fn or(self, other: Self) -> Self {
        match self {
            Self::Any(mut ps) => {
                ps.push(other);
                Self::Any(ps)
            }
            first => Self::Any(vec![first, other]),
        }
    }

    /// Whether the predicate may decide differently for isotopologues of
    /// the same structure: true if a SMARTS names a mass number or a
    /// function is involved. Simulators that rewrite unlabelled skeletons
    /// and carry labels over afterwards can do so only when this is false.
    pub fn may_see_isotopes(&self) -> bool {
        match self {
            Self::Reactants(_, t) | Self::Products(_, t) => t.may_see_isotopes(),
            Self::Left(_) | Self::Reaction(_) => true,
            Self::Forms(p) | Self::Breaks(p) => p.names_isotope(),
            Self::Not(p) => p.may_see_isotopes(),
            Self::All(ps) | Self::Any(ps) => ps.iter().any(Self::may_see_isotopes),
        }
    }

    fn stage(&self) -> Stage {
        match self {
            Self::Reactants(..) | Self::Left(_) => Stage::Reactants,
            Self::Products(_, t) if t.is_formula() => Stage::RawProducts,
            Self::Products(..) | Self::Reaction(_) | Self::Forms(_) | Self::Breaks(_) => {
                Stage::Products
            }
            Self::Not(p) => p.stage(),
            Self::All(ps) | Self::Any(ps) => {
                ps.iter().map(Self::stage).max().unwrap_or(Stage::Reactants)
            }
        }
    }

    /// Evaluates the predicate; `products` must be known as far as the
    /// predicate's stage needs.
    fn eval(&self, reactants: &[&CanonicalMolecule], products: ProductView<'_>) -> bool {
        match self {
            Self::Reactants(q, t) => q.over(reactants, |m| t.test(m)),
            Self::Left(f) => f(reactants),
            Self::Products(q, t) => match products {
                ProductView::Raw(graphs) => q.over(graphs, |g| t.test_graph(g)),
                ProductView::Canonical(mols) => q.over(mols, |m| t.test(m)),
            },
            Self::Reaction(f) => match products {
                ProductView::Canonical(mols) => f(reactants, mols),
                _ => unreachable!("reaction predicates are staged after canonicalization"),
            },
            Self::Forms(p) | Self::Breaks(p) => match products {
                ProductView::Canonical(mols) => {
                    let before: usize = reactants.iter().map(|m| p.count(m)).sum();
                    let after: usize = mols.iter().map(|m| p.count(m)).sum();
                    if matches!(self, Self::Forms(_)) {
                        after > before
                    } else {
                        after < before
                    }
                }
                _ => unreachable!("substructure balances are staged after canonicalization"),
            },
            Self::Not(p) => !p.eval(reactants, products),
            Self::All(ps) => ps.iter().all(|p| p.eval(reactants, products)),
            Self::Any(ps) => ps.iter().any(|p| p.eval(reactants, products)),
        }
    }

    /// Whether the application passes, with everything known; for tests and
    /// for callers that apply rules themselves.
    pub fn holds(&self, reactants: &[&CanonicalMolecule], products: &[CanonicalMolecule]) -> bool {
        self.eval(reactants, ProductView::Canonical(products))
    }
}

impl Not for ReactionPredicate {
    type Output = Self;
    fn not(self) -> Self {
        match self {
            Self::Not(inner) => *inner,
            other => Self::Not(Box::new(other)),
        }
    }
}

impl fmt::Debug for ReactionPredicate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reactants(q, t) => write!(f, "reactants({q:?}, {t:?})"),
            Self::Products(q, t) => write!(f, "products({q:?}, {t:?})"),
            Self::Left(_) => write!(f, "left(..)"),
            Self::Reaction(_) => write!(f, "reaction(..)"),
            Self::Forms(p) => write!(f, "forms({:?})", p.smarts()),
            Self::Breaks(p) => write!(f, "breaks({:?})", p.smarts()),
            Self::Not(p) => write!(f, "!{p:?}"),
            Self::All(ps) => f.debug_tuple("all").field(ps).finish(),
            Self::Any(ps) => f.debug_tuple("any").field(ps).finish(),
        }
    }
}

/// A reactant predicate with its molecule tests numbered, so that callers
/// that know the test results for each species can pass them in.
#[derive(Clone)]
enum Gate {
    Quantified(Quantifier, usize),
    Left(LeftFn),
    Not(Box<Gate>),
    All(Vec<Gate>),
    Any(Vec<Gate>),
}

impl Gate {
    fn compile(p: &ReactionPredicate, tests: &mut Vec<MoleculeTest>) -> Self {
        match p {
            ReactionPredicate::Reactants(q, t) => {
                tests.push(t.clone());
                Self::Quantified(*q, tests.len() - 1)
            }
            ReactionPredicate::Left(f) => Self::Left(f.clone()),
            ReactionPredicate::Not(p) => Self::Not(Box::new(Self::compile(p, tests))),
            ReactionPredicate::All(ps) => {
                Self::All(ps.iter().map(|p| Self::compile(p, tests)).collect())
            }
            ReactionPredicate::Any(ps) => {
                Self::Any(ps.iter().map(|p| Self::compile(p, tests)).collect())
            }
            _ => unreachable!("only reactant predicates become gates"),
        }
    }

    /// Kleene's three-valued logic: `None` when the answer depends on the
    /// `unknown` reactants that follow the `known` ones. `result(t, i)` is
    /// test `t` on known reactant `i`.
    fn eval(
        &self,
        known: &[&CanonicalMolecule],
        unknown: usize,
        result: &dyn Fn(usize, usize) -> bool,
    ) -> Option<bool> {
        match self {
            Self::Quantified(q, t) => {
                let (mut some, mut every) = (false, true);
                for i in 0..known.len() {
                    if result(*t, i) {
                        some = true;
                    } else {
                        every = false;
                    }
                }
                let any = if some {
                    Some(true)
                } else if unknown == 0 {
                    Some(false)
                } else {
                    None
                };
                let all = if !every {
                    Some(false)
                } else if unknown == 0 {
                    Some(true)
                } else {
                    None
                };
                match q {
                    Quantifier::All => all,
                    Quantifier::Any => any,
                    Quantifier::None => any.map(|b| !b),
                }
            }
            Self::Left(f) => (unknown == 0).then(|| f(known)),
            Self::Not(g) => g.eval(known, unknown, result).map(|b| !b),
            Self::All(gs) => {
                let mut open = false;
                for g in gs {
                    match g.eval(known, unknown, result) {
                        Some(false) => return Some(false),
                        None => open = true,
                        Some(true) => {}
                    }
                }
                (!open).then_some(true)
            }
            Self::Any(gs) => {
                let mut open = false;
                for g in gs {
                    match g.eval(known, unknown, result) {
                        Some(true) => return Some(true),
                        None => open = true,
                        Some(false) => {}
                    }
                }
                (!open).then_some(false)
            }
        }
    }
}

/// A predicate with its top-level conjuncts sorted by the stage at which
/// they can first run.
#[derive(Clone)]
pub(crate) struct StagedPredicate {
    id: u64,
    whole: ReactionPredicate,
    gates: Vec<Gate>,
    reactant_tests: Vec<MoleculeTest>,
    raw_products: Vec<ReactionPredicate>,
    products: Vec<ReactionPredicate>,
}

impl StagedPredicate {
    pub(crate) fn new(whole: ReactionPredicate) -> Self {
        let mut conjuncts = Vec::new();
        flatten(&whole, &mut conjuncts);
        let (mut reactants, mut raw_products, mut products) = (Vec::new(), Vec::new(), Vec::new());
        for p in conjuncts {
            match p.stage() {
                Stage::Reactants => reactants.push(p),
                Stage::RawProducts => raw_products.push(p),
                Stage::Products => products.push(p),
            }
        }
        let mut reactant_tests = Vec::new();
        let gates = reactants
            .iter()
            .map(|p| Gate::compile(p, &mut reactant_tests))
            .collect();
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            whole,
            gates,
            reactant_tests,
            raw_products,
            products,
        }
    }

    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn whole(&self) -> &ReactionPredicate {
        &self.whole
    }

    pub(crate) fn reactant_tests(&self) -> &[MoleculeTest] {
        &self.reactant_tests
    }

    pub(crate) fn before(&self, reactants: &[&CanonicalMolecule]) -> bool {
        self.before_with(reactants, &|t, i| self.reactant_tests[t].test(reactants[i]))
    }

    pub(crate) fn before_with(
        &self,
        reactants: &[&CanonicalMolecule],
        result: &dyn Fn(usize, usize) -> bool,
    ) -> bool {
        self.gates
            .iter()
            .all(|g| g.eval(reactants, 0, result) == Some(true))
    }

    pub(crate) fn may_admit(&self, known: &[&CanonicalMolecule], unknown: usize) -> bool {
        let result = |t: usize, i: usize| self.reactant_tests[t].test(known[i]);
        self.gates
            .iter()
            .all(|g| g.eval(known, unknown, &result) != Some(false))
    }

    pub(crate) fn has_raw(&self) -> bool {
        !self.raw_products.is_empty()
    }

    pub(crate) fn raw(
        &self,
        reactants: &[&CanonicalMolecule],
        products: &[MolecularGraph],
    ) -> bool {
        self.raw_products
            .iter()
            .all(|p| p.eval(reactants, ProductView::Raw(products)))
    }

    pub(crate) fn has_after(&self) -> bool {
        !self.products.is_empty()
    }

    pub(crate) fn after(
        &self,
        reactants: &[&CanonicalMolecule],
        products: &[CanonicalMolecule],
    ) -> bool {
        self.products
            .iter()
            .all(|p| p.eval(reactants, ProductView::Canonical(products)))
    }
}

fn flatten(p: &ReactionPredicate, out: &mut Vec<ReactionPredicate>) {
    match p {
        ReactionPredicate::All(ps) => ps.iter().for_each(|q| flatten(q, out)),
        other => out.push(other.clone()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mol(smiles: &str) -> CanonicalMolecule {
        CanonicalMolecule::from_smiles(smiles).unwrap()
    }

    #[test]
    fn isotope_tests_are_recognised_however_they_are_written() {
        let sees = |smarts| MoleculeTest::contains(smarts).unwrap().may_see_isotopes();
        for smarts in ["[13C]", "[!13C]", "[#6&13C]", "[$(C[13C])]", "C[O,18O]"] {
            assert!(sees(smarts), "{smarts}");
        }
        for smarts in ["[C]", "[CH3:13]", "C1CC1", "[#6;!$(C=O)]"] {
            assert!(!sees(smarts), "{smarts}");
        }
    }

    #[test]
    fn molecule_tests() {
        let toluene = mol("Cc1ccccc1");
        assert!(MoleculeTest::contains("c1ccccc1").unwrap().test(&toluene));
        assert!(!MoleculeTest::contains("C=O").unwrap().test(&toluene));
        assert!(MoleculeTest::element(6, ..=7).unwrap().test(&toluene));
        assert!(!MoleculeTest::element(6, ..7).unwrap().test(&toluene));
        assert!(MoleculeTest::heavy_atoms(7..=7).test(&toluene));
        assert!(MoleculeTest::charge(0..=0).test(&toluene));
        assert!(!MoleculeTest::charge(1..).test(&toluene));
        let biphenyl = mol("c1ccccc1-c1ccccc1");
        assert!(
            MoleculeTest::count("c1ccccc1", 2..=2)
                .unwrap()
                .test(&biphenyl)
        );
        assert!(
            !MoleculeTest::count("c1ccccc1", ..2)
                .unwrap()
                .test(&biphenyl)
        );
        assert!(!MoleculeTest::count("C", ..0).unwrap().test(&mol("O")));
        let t = !MoleculeTest::contains("O")
            .unwrap()
            .or(MoleculeTest::heavy_atoms(..=1));
        assert!(t.test(&mol("CC")));
        assert!(!t.test(&mol("C")));
        assert!(MoleculeTest::custom(|m| m.smiles() == "CC").test(&mol("CC")));
    }

    #[test]
    fn bad_input_is_an_error() {
        assert!(matches!(
            MoleculeTest::contains("C>>O"),
            Err(PredicateError::ReactionSmarts(_))
        ));
        assert!(matches!(
            MoleculeTest::element(1, ..2),
            Err(PredicateError::Hydrogen)
        ));
        assert!(matches!(
            MoleculeTest::contains("C(("),
            Err(PredicateError::Smarts(_))
        ));
    }

    #[test]
    fn conjuncts_are_staged() {
        let p =
            ReactionPredicate::reactants(Quantifier::None, MoleculeTest::contains("C#N").unwrap())
                .and(ReactionPredicate::products(
                    Quantifier::All,
                    MoleculeTest::element(6, ..=6).unwrap(),
                ))
                .and(ReactionPredicate::products(
                    Quantifier::Any,
                    MoleculeTest::contains("c1ccccc1").unwrap(),
                ))
                .and(
                    ReactionPredicate::reactants(Quantifier::All, MoleculeTest::heavy_atoms(..))
                        .or(ReactionPredicate::reaction(|_, _| true)),
                );
        let s = StagedPredicate::new(p);
        assert_eq!(
            (s.gates.len(), s.raw_products.len(), s.products.len()),
            (1, 1, 2)
        );
    }

    #[test]
    fn partial_reactants_follow_kleene_logic() {
        let ring = MoleculeTest::contains("c1ccccc1").unwrap();
        let (benzene, ethane) = (mol("c1ccccc1"), mol("CC"));
        let check = |p: ReactionPredicate, known: &[&CanonicalMolecule], unknown: usize| {
            StagedPredicate::new(p).may_admit(known, unknown)
        };
        let all = || ReactionPredicate::reactants(Quantifier::All, ring.clone());
        let any = || ReactionPredicate::reactants(Quantifier::Any, ring.clone());
        let none = || ReactionPredicate::reactants(Quantifier::None, ring.clone());
        // One failing reactant settles All, whatever its partner.
        assert!(!check(all(), &[&ethane], 1));
        assert!(check(all(), &[&benzene], 1));
        // Any is open until a partner is known.
        assert!(check(any(), &[&ethane], 1));
        assert!(!check(any(), &[&ethane], 0));
        assert!(!check(none(), &[&benzene], 1));
        assert!(check(!all(), &[&benzene], 1));
        assert!(!check(!any(), &[&benzene], 1));
        assert!(check(
            all().or(ReactionPredicate::left(|_| false)),
            &[&benzene],
            1
        ));
        assert!(!check(
            all().and(ReactionPredicate::left(|_| true)),
            &[&ethane],
            1
        ));
        assert!(!check(
            ReactionPredicate::left(|rs| rs.len() == 2),
            &[&ethane],
            0
        ));
        // The exact check agrees with evaluating the whole predicate.
        for p in [all(), any(), none(), !any(), all().or(none())] {
            for rs in [
                [&benzene, &ethane],
                [&ethane, &ethane],
                [&benzene, &benzene],
            ] {
                assert_eq!(check(p.clone(), &rs, 0), p.holds(&rs, &[]));
            }
        }
    }

    #[test]
    fn forms_and_breaks_compare_match_totals() {
        let forms = ReactionPredicate::forms("c1ccccc1").unwrap();
        let breaks = ReactionPredicate::breaks("c1ccccc1").unwrap();
        let acetylene = mol("C#C");
        let (r, p) = ([&acetylene, &acetylene, &acetylene], [mol("c1ccccc1")]);
        assert!(forms.holds(&r, &p) && !breaks.holds(&r, &p));
        let benzene = mol("c1ccccc1");
        let toluene = [mol("Cc1ccccc1")];
        assert!(!forms.holds(&[&benzene], &toluene) && !breaks.holds(&[&benzene], &toluene));
        assert!(breaks.holds(&[&benzene], &[mol("C1CCCCC1")]));
        assert!(matches!(
            ReactionPredicate::forms("C>>C"),
            Err(PredicateError::ReactionSmarts(_))
        ));
    }

    #[test]
    fn quantifiers() {
        let benzene = MoleculeTest::contains("c1ccccc1").unwrap();
        let (r, p) = ([&mol("CC")], [mol("c1ccccc1"), mol("O")]);
        let any = ReactionPredicate::products(Quantifier::Any, benzene.clone());
        let all = ReactionPredicate::products(Quantifier::All, benzene.clone());
        let none = ReactionPredicate::products(Quantifier::None, benzene.clone());
        assert!(any.holds(&r, &p));
        assert!(!all.holds(&r, &p));
        assert!(!none.holds(&r, &p));
        assert!((!none).holds(&r, &p));
        assert!(ReactionPredicate::reactants(Quantifier::None, benzene).holds(&r, &p));
    }
}
