//! Reaction rules applied to canonical molecules: a reaction SMARTS (or a
//! MØD GML rule, applied as a double pushout) with an arity, whose
//! applications give canonical products, their multiplicity and the
//! heavy-atom map of each matching site.

mod gml;
pub mod predicate;

use crate::graph_algorithms::mol_canonization::{self, Canonizer};
use crate::io::{GmlRuleError, ToSMILES};
use crate::molecule::canonical::CanonicalMolecule;
use crate::molecule::molecular_graph::MolecularGraph;
use crate::molecule::reaction::{ReactionError, ReactionSmarts, Semantics};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use predicate::StagedPredicate;
pub use predicate::{MoleculeTest, PredicateError, Quantifier, ReactionPredicate};

/// Mass check of a parsed rule. oxidane reads a reactant atom given only by
/// recursive SMARTS, such as `[$(C=CO)!$(C(C)=CO):1]`, as having no element,
/// and then reports the product's carbon as a transmutation. When every
/// positive `$()` clause of such an atom starts with the same element, the
/// check runs on a copy that names it: `[#6;$(C=CO)!$(C(C)=CO):1]`.
fn mass_check(smarts: &str, reaction: &ReactionSmarts) -> Result<(), ReactionError> {
    let explicit = with_recursive_elements(smarts);
    if explicit == smarts {
        return reaction
            .check_mass_conservation()
            .map_err(ReactionError::MassNotConserved);
    }
    ReactionSmarts::parse_with_auto_mapping(&explicit)?
        .check_mass_conservation()
        .map_err(ReactionError::MassNotConserved)
}

/// Element symbol for an atomic number: `*` for a wildcard atom, `Z<n>` if
/// there is none, as formulas and mass-balance messages write it.
pub fn element_symbol(z: u8) -> String {
    use chemistry_consts::ElementProperties;
    match z {
        0 => "*".to_string(),
        _ => z.atomic_symbol().map_or(format!("Z{z}"), |s| s.to_string()),
    }
}

/// Atomic number of the first atom of a SMARTS fragment (`C=O`, `[CH2]O`, `cc`).
fn leading_element(fragment: &str) -> Option<u8> {
    let body = fragment.strip_prefix('[').unwrap_or(fragment);
    let body = body.trim_start_matches(|c: char| c.is_ascii_digit());
    if let Some(z) = body.strip_prefix('#') {
        let digits: String = z.chars().take_while(char::is_ascii_digit).collect();
        return digits.parse().ok();
    }
    let two = body.get(..2);
    for (sym, z) in [("Cl", 17), ("Br", 35)] {
        if two == Some(sym) {
            return Some(z);
        }
    }
    match body.chars().next()? {
        'B' | 'b' => Some(5),
        'C' | 'c' => Some(6),
        'N' | 'n' => Some(7),
        'O' | 'o' => Some(8),
        'F' => Some(9),
        'P' | 'p' => Some(15),
        'S' | 's' => Some(16),
        'I' => Some(53),
        _ => None,
    }
}

/// The element shared by the positive recursive clauses of a bracket atom
/// body that starts with `$(`, if there is exactly one.
fn recursive_element(body: &str) -> Option<u8> {
    if !body.starts_with("$(") {
        return None;
    }
    let bytes = body.as_bytes();
    let mut found = None;
    let mut i = 0;
    while i + 1 < bytes.len() {
        if bytes[i] == b'$' && bytes[i + 1] == b'(' {
            let negated = i > 0 && bytes[i - 1] == b'!';
            let start = i + 2;
            let mut depth = 1;
            let mut j = start;
            while j < bytes.len() && depth > 0 {
                match bytes[j] {
                    b'(' => depth += 1,
                    b')' => depth -= 1,
                    _ => {}
                }
                j += 1;
            }
            if !negated {
                let z = leading_element(&body[start..j.saturating_sub(1)])?;
                if found.is_some_and(|f| f != z) {
                    return None;
                }
                found = Some(z);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    found
}

/// The reactant side of `smarts` with every recursive-only atom given its element.
fn with_recursive_elements(smarts: &str) -> String {
    let Some(split) = smarts.find(">>") else {
        return smarts.to_string();
    };
    let (reactants, rest) = smarts.split_at(split);
    let mut out = String::with_capacity(smarts.len() + 8);
    let chars: Vec<char> = reactants.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '[' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        // Find the closing bracket of this atom, skipping nested ones in $( ).
        let (mut depth, mut j) = (0i32, i + 1);
        while j < chars.len() && !(chars[j] == ']' && depth == 0) {
            match chars[j] {
                '[' | '(' => depth += 1,
                ']' | ')' => depth -= 1,
                _ => {}
            }
            j += 1;
        }
        let body: String = chars[i + 1..j.min(chars.len())].iter().collect();
        out.push('[');
        if let Some(z) = recursive_element(&body) {
            out.push_str(&format!("#{z};"));
        }
        out.push_str(&body);
        if j < chars.len() {
            out.push(']');
        }
        i = j + 1;
    }
    out.push_str(rest);
    out
}

/// The expected number of reactants for a reaction rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuleArity {
    Unimolecular,
    Bimolecular,
    Any,
}

impl RuleArity {
    /// Returns true if this arity permits unimolecular (single-reactant) evaluation.
    #[inline]
    pub fn allows_unimolecular(&self) -> bool {
        matches!(self, RuleArity::Unimolecular | RuleArity::Any)
    }

    /// Returns true if this arity permits bimolecular (two-reactant) evaluation.
    #[inline]
    pub fn allows_bimolecular(&self) -> bool {
        matches!(self, RuleArity::Bimolecular | RuleArity::Any)
    }
}

/// The canonical SMILES of the pieces of `product` with their atom classes
/// written, sorted. Atoms with different classes are never interchangeable.
fn labelled_smiles(product: &MolecularGraph) -> Vec<String> {
    let pieces = product
        .split_components()
        .unwrap_or_else(|_| vec![product.clone()]);
    let mut smiles: Vec<String> = pieces
        .iter()
        .map(|piece| {
            Canonizer::new()
                .canonize_with_atom_classes(piece)
                .to_smiles_with_atom_classes()
        })
        .collect();
    smiles.sort_unstable();
    smiles
}

/// A deduplicated outcome of a reaction execution, tracking the canonical product
/// molecules, multiplicity, and the exact atom mapping.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReactionOutcome {
    /// The produced molecules, canonically sorted.
    pub products: Vec<CanonicalMolecule>,
    /// Number of distinct events leading to this outcome (its reaction-path
    /// degeneracy). An event is a set of changes to particular reactant atoms.
    /// Equivalent sites are different events, because they move different
    /// atoms; the matches of a symmetric rule that change the same atoms in
    /// the same way are one.
    pub multiplicity: usize,
    /// One atom mapping per event, from reactant heavy atoms to product heavy
    /// atoms, so `atom_maps.len() == multiplicity`.
    pub atom_maps: Vec<Vec<AtomTransfer>>,
}

/// A single atom transfer from a reactant heavy atom to a product heavy atom.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AtomTransfer {
    /// Index of the reactant molecule (0-indexed in the reaction's reactant list)
    pub reactant_idx: usize,
    /// Heavy atom index within that reactant molecule (0-indexed)
    pub reactant_atom: usize,
    /// Index of the product molecule (0-indexed in the reaction's product list)
    pub product_idx: usize,
    /// Heavy atom index within that product molecule (0-indexed)
    pub product_atom: usize,
}

impl AtomTransfer {
    pub fn new(
        reactant_idx: usize,
        reactant_atom: usize,
        product_idx: usize,
        product_atom: usize,
    ) -> Self {
        Self {
            reactant_idx,
            reactant_atom,
            product_idx,
            product_atom,
        }
    }
}

/// Splits a reactant pattern at its top-level `.`, or returns `None` unless
/// there are exactly two components outside any brackets or parentheses.
pub fn split_components(side: &str) -> Option<[String; 2]> {
    let mut depth = 0i32;
    let mut cuts = Vec::new();
    for (i, ch) in side.char_indices() {
        match ch {
            '[' | '(' => depth += 1,
            ']' | ')' => depth -= 1,
            '.' if depth == 0 => cuts.push(i),
            _ => {}
        }
    }
    let [cut] = cuts[..] else { return None };
    Some([side[..cut].to_string(), side[cut + 1..].to_string()])
}

/// An atom-mapped chemical reaction rule.
#[derive(Clone)]
pub struct ReactionRule {
    name: String,
    smarts: String,
    reaction: Arc<ReactionSmarts>,
    arity: RuleArity,
    max_carbons: Option<usize>,
    predicate: Option<Arc<StagedPredicate>>,
}

impl ReactionRule {
    /// Parses a reaction SMARTS pattern and creates a new `ReactionRule`.
    pub fn new(
        name: impl Into<String>,
        smarts: impl Into<String>,
        arity: RuleArity,
    ) -> Result<Self, ReactionError> {
        Self::new_with_options(name, smarts, arity, true)
    }

    /// Parses a reaction SMARTS pattern with optional mass conservation check.
    pub fn new_with_options(
        name: impl Into<String>,
        smarts: impl Into<String>,
        arity: RuleArity,
        check_mass_conservation: bool,
    ) -> Result<Self, ReactionError> {
        let name = name.into();
        let smarts = smarts.into();
        let reaction = Arc::new(ReactionSmarts::parse_with_auto_mapping(&smarts)?);
        if check_mass_conservation {
            mass_check(&smarts, &reaction)?;
        }
        Ok(Self {
            name,
            smarts,
            reaction,
            arity,
            max_carbons: None,
            predicate: None,
        })
    }

    /// Reads a rule written in MØD's GML.
    ///
    /// The rule is applied as a double pushout, as MØD applies it: hydrogens
    /// are atoms, a node labelled `H` matches one hydrogen, and nothing
    /// changes that the rule does not write. Labels are exact, so `C` is a
    /// neutral carbon and `O-` an oxide anion, and an aromatic bond is `:`
    /// and matches neither `-` nor `=`. The name is the `ruleID` and
    /// the arity follows from the number of connected components of the
    /// left side, one or two.
    ///
    /// A match counts once per distinct rewrite. A rule that moves one
    /// hydrogen of a methyl group therefore has three sites there, where a
    /// SMARTS rule written on the carbon has one.
    ///
    /// ```
    /// use oxidane::molecule::canonical::CanonicalMolecule;
    /// use oxidane::molecule::rule::{ReactionRule, RuleArity};
    ///
    /// let rule = ReactionRule::from_gml(r#"
    ///     rule [
    ///        ruleID "keto-enol"
    ///        left [
    ///           edge [ source 1 target 2 label "=" ]
    ///           edge [ source 2 target 3 label "-" ]
    ///           edge [ source 3 target 4 label "-" ]
    ///        ]
    ///        context [
    ///           node [ id 1 label "C" ]
    ///           node [ id 2 label "C" ]
    ///           node [ id 3 label "O" ]
    ///           node [ id 4 label "H" ]
    ///        ]
    ///        right [
    ///           edge [ source 1 target 2 label "-" ]
    ///           edge [ source 2 target 3 label "=" ]
    ///           edge [ source 1 target 4 label "-" ]
    ///        ]
    ///     ]
    /// "#).unwrap();
    /// assert_eq!(rule.name(), "keto-enol");
    /// assert_eq!(rule.arity(), RuleArity::Unimolecular);
    ///
    /// let enol = CanonicalMolecule::from_smiles("C=CO").unwrap();
    /// let products = rule.execute(&[&enol]);
    /// assert_eq!(products[0][0], CanonicalMolecule::from_smiles("CC=O").unwrap());
    /// ```
    pub fn from_gml(gml: &str) -> Result<Self, GmlRuleError> {
        Self::from_gml_with_options(gml, None, None, true)
    }

    /// Reads a GML rule, with the name and arity given instead of taken
    /// from the rule, and the mass check optional.
    pub fn from_gml_with_options(
        gml: &str,
        name: Option<&str>,
        arity: Option<RuleArity>,
        check_mass_conservation: bool,
    ) -> Result<Self, GmlRuleError> {
        let (smarts, components) = gml::to_smarts(gml)?;
        let arity = match (arity, components) {
            (Some(arity), _) => arity,
            (None, 1) => RuleArity::Unimolecular,
            (None, 2) => RuleArity::Bimolecular,
            (None, n) => {
                return Err(GmlRuleError::Unsupported(format!(
                    "a left side of {n} connected components; rules take one or two reactants"
                )));
            }
        };
        let name = match name {
            Some(name) => name.to_string(),
            None => gml::rule_id(gml).unwrap_or_else(|| "GML rule".to_string()),
        };
        let reaction = Arc::new(ReactionSmarts::parse_dpo(&smarts)?);
        if check_mass_conservation {
            mass_check(&smarts, &reaction)?;
        }
        Ok(Self {
            name,
            smarts,
            reaction,
            arity,
            max_carbons: None,
            predicate: None,
        })
    }

    /// Whether the rule is applied as a double pushout, as one read from GML
    /// is, rather than the RDKit way.
    pub fn is_dpo(&self) -> bool {
        self.reaction.semantics() == Semantics::Dpo
    }

    /// Checks whether this reaction rule conserves mass.
    pub fn is_mass_conserved(&self) -> bool {
        self.check_mass_conservation().is_ok()
    }

    /// Validates mass conservation, returning an error if mass is not conserved.
    pub fn check_mass_conservation(&self) -> Result<(), ReactionError> {
        mass_check(&self.smarts, &self.reaction)
    }

    /// Validates mass conservation in a builder pipeline.
    pub fn with_mass_conservation_check(self) -> Result<Self, ReactionError> {
        self.check_mass_conservation()?;
        Ok(self)
    }

    /// Sets an optional ceiling on the maximum carbon count of any product molecule.
    pub fn with_max_carbons(mut self, max: usize) -> Self {
        self.max_carbons = Some(max);
        self
    }

    /// Keeps only the applications `predicate` accepts, in addition to any
    /// predicate the rule has; see [`predicate`] for when each part runs.
    ///
    /// ```
    /// use oxidane::molecule::canonical::CanonicalMolecule;
    /// use oxidane::molecule::rule::{MoleculeTest, Quantifier, ReactionPredicate, ReactionRule, RuleArity};
    ///
    /// let hydrate = ReactionRule::new("hydrate", "[C:1]=[O:2].[OH2:3]>>[C:1]([O:2])[O:3]",
    ///                                 RuleArity::Bimolecular).unwrap();
    /// let aromatic = ReactionPredicate::reactants(
    ///     Quantifier::None, MoleculeTest::contains("c1ccccc1").unwrap());
    /// let rule = hydrate.with_predicate(aromatic);
    /// let water = CanonicalMolecule::from_smiles("O").unwrap();
    /// let formaldehyde = CanonicalMolecule::from_smiles("C=O").unwrap();
    /// let benzaldehyde = CanonicalMolecule::from_smiles("O=Cc1ccccc1").unwrap();
    /// assert_eq!(rule.execute(&[&formaldehyde, &water]).len(), 1);
    /// assert!(rule.execute(&[&benzaldehyde, &water]).is_empty());
    /// ```
    pub fn with_predicate(mut self, predicate: ReactionPredicate) -> Self {
        let predicate = match self.predicate.take() {
            Some(own) => own.whole().clone().and(predicate),
            None => predicate,
        };
        self.predicate = Some(Arc::new(StagedPredicate::new(predicate)));
        self
    }

    /// Identifies the rule's predicate, for caches of rule applications
    /// that must not mix rules with the same pattern: equal for clones of a
    /// rule, different after every [`Self::with_predicate`], `None` without
    /// a predicate.
    pub fn predicate_id(&self) -> Option<u64> {
        self.predicate.as_deref().map(StagedPredicate::id)
    }

    /// The molecule tests the rule's reactant predicates use, numbered as
    /// [`Self::admits_reactants_with`] numbers them; empty without such
    /// predicates. Engines that apply a rule to many combinations of the
    /// same species run each test once per species and pass the results in.
    pub fn reactant_tests(&self) -> &[MoleculeTest] {
        self.predicate
            .as_deref()
            .map_or(&[], StagedPredicate::reactant_tests)
    }

    /// Whether the reactants pass the rule's reactant predicates, given
    /// `result(t, i)`: test `t` of [`Self::reactant_tests`] on reactant `i`.
    /// Functions of the reactants ([`ReactionPredicate::left`]) still run.
    pub fn admits_reactants_with(
        &self,
        reactants: &[&CanonicalMolecule],
        result: impl Fn(usize, usize) -> bool,
    ) -> bool {
        self.predicate
            .as_deref()
            .is_none_or(|p| p.before_with(reactants, &result))
    }

    /// False if no application to `known` followed by `unknown` more
    /// reactants can pass the rule's reactant predicates, whatever those
    /// are; true otherwise. With `unknown == 0` it is the exact check. A
    /// simulator uses it to leave a species out of a rule's rate when no
    /// partner could make the rule fire on it.
    pub fn may_admit(&self, known: &[&CanonicalMolecule], unknown: usize) -> bool {
        self.predicate
            .as_deref()
            .is_none_or(|p| p.may_admit(known, unknown))
    }

    /// The rule's predicate, if it has one.
    pub fn predicate(&self) -> Option<&ReactionPredicate> {
        self.predicate.as_deref().map(StagedPredicate::whole)
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn smarts(&self) -> &str {
        &self.smarts
    }

    pub fn arity(&self) -> RuleArity {
        self.arity
    }

    pub fn max_carbons(&self) -> Option<usize> {
        self.max_carbons
    }

    /// Executes the rule on a single reactant.
    /// Returns one list of product molecules per reactive match.
    pub fn execute_unimolecular(
        &self,
        reactant: &CanonicalMolecule,
    ) -> Vec<Vec<CanonicalMolecule>> {
        self.execute(&[reactant])
    }

    /// Executes the rule on two reactants.
    /// Returns one list of product molecules per reactive match.
    pub fn execute_bimolecular(
        &self,
        r1: &CanonicalMolecule,
        r2: &CanonicalMolecule,
    ) -> Vec<Vec<CanonicalMolecule>> {
        self.execute(&[r1, r2])
    }

    /// Executes the rule on a slice of reactants.
    ///
    /// Executes the rule on a slice of reactants, computing exact heavy atom mappings.
    pub fn execute_with_mapping(
        &self,
        reactants: &[&CanonicalMolecule],
    ) -> Vec<(Vec<CanonicalMolecule>, Vec<AtomTransfer>)> {
        self.apply(reactants, true)
    }

    /// [`Self::execute`] for reactants the caller has already checked with
    /// [`Self::admits_reactants_with`]: the reactant predicates are not run
    /// again, the product predicates are.
    pub fn execute_admitted(
        &self,
        reactants: &[&CanonicalMolecule],
    ) -> Vec<Vec<CanonicalMolecule>> {
        self.apply(reactants, false)
            .into_iter()
            .map(|(prods, _)| prods)
            .collect()
    }

    fn apply(
        &self,
        reactants: &[&CanonicalMolecule],
        check_reactants: bool,
    ) -> Vec<(Vec<CanonicalMolecule>, Vec<AtomTransfer>)> {
        match (self.arity, reactants.len()) {
            (RuleArity::Unimolecular, 1) => {}
            (RuleArity::Bimolecular, 2) => {}
            (RuleArity::Any, 1 | 2) => {}
            _ => return Vec::new(),
        }
        let predicate = self.predicate.as_deref();
        if check_reactants && predicate.is_some_and(|p| !p.before(reactants)) {
            return Vec::new();
        }

        // Tag each reactant heavy atom with a distinct sequential class 1, 2, ...
        let mut tagged_graphs = Vec::with_capacity(reactants.len());
        let mut reactant_heavy_counts = Vec::with_capacity(reactants.len());
        let mut current_class = 1usize;

        for r in reactants {
            let mut g = r.graph().clone();
            let heavy_indices = r.heavy_atom_indices();
            reactant_heavy_counts.push(heavy_indices.len());
            let mut classes = vec![0usize; g.atomic_numbers.len()];
            for &idx in heavy_indices {
                classes[idx] = current_class;
                current_class += 1;
            }
            g.atom_classes = Some(classes);
            tagged_graphs.push(g);
        }

        let graph_refs: Vec<&MolecularGraph> = tagged_graphs.iter().collect();

        // Atom classes change nothing about rings or aromaticity, so each
        // reactant's own analysis holds for its tagged copy.
        let contexts: Vec<&crate::io::MoleculeMatchContext> =
            reactants.iter().map(|r| r.match_context()).collect();
        // Reactant slots are unordered: a `.`-separated part of the template
        // may fall on either reactant. Atom classes keep the original order,
        // so the atom mapping below is unaffected.
        let raw_products = self.reaction.apply_in_any_order(&graph_refs, &contexts);

        let mut all_outcomes = Vec::with_capacity(raw_products.len());

        // Matches with equal edits are one event if their products are the
        // same with every reactant atom told apart, which also compares the
        // atoms the rule adds and the stereochemistry it sets.
        let mut same_edits: HashMap<_, Vec<usize>> = HashMap::new();
        for (index, (_, edits)) in raw_products.iter().enumerate() {
            same_edits.entry(edits).or_default().push(index);
        }
        let mut repeated = vec![false; raw_products.len()];
        for group in same_edits.values().filter(|group| group.len() > 1) {
            let mut seen = HashSet::new();
            for &index in group {
                repeated[index] = !seen.insert(labelled_smiles(&raw_products[index].0));
            }
        }
        for (index, (raw_prod, _)) in raw_products.iter().enumerate() {
            if repeated[index] {
                continue;
            }
            let pieces = raw_prod
                .split_components()
                .unwrap_or_else(|_| vec![raw_prod.clone()]);

            // Products over the carbon limit are dropped before the costly
            // part, canonizing them: a carbon count needs no canonical form.
            if let Some(max_c) = self.max_product_carbons_limit()
                && pieces
                    .iter()
                    .any(|piece| piece.atomic_numbers.iter().filter(|&&z| z == 6).count() > max_c)
            {
                continue;
            }
            if let Some(p) = predicate
                && p.has_raw()
                && !p.raw(reactants, &pieces)
            {
                continue;
            }

            let mut piece_entries: Vec<(CanonicalMolecule, Vec<usize>)> =
                Vec::with_capacity(pieces.len());

            for piece in pieces {
                // A double-pushout product leaves the rewrite with its
                // aromaticity perceived as a SMILES parse perceives it, so
                // canonizing need not perceive it again. RDKit's reading
                // leaves a product without a Kekule structure unperceived.
                let canon = if self.is_dpo() {
                    mol_canonization::canonize_mol_perceived(&piece)
                } else {
                    mol_canonization::canonize_mol(&piece)
                };
                let mol = CanonicalMolecule::from_canonical_graph(canon);
                let heavy_indices = mol.heavy_atom_indices();
                let piece_classes: Vec<usize> = mol
                    .graph()
                    .atom_classes
                    .as_ref()
                    .map(|c| {
                        heavy_indices
                            .iter()
                            .map(|&idx| c.get(idx).copied().unwrap_or(0))
                            .collect()
                    })
                    .unwrap_or_else(|| vec![0; heavy_indices.len()]);
                piece_entries.push((mol, piece_classes));
            }

            // Keep products deterministically sorted
            piece_entries.sort_by(|a, b| a.0.cmp(&b.0));
            if let Some(p) = predicate
                && p.has_after()
            {
                let products: Vec<CanonicalMolecule> =
                    piece_entries.iter().map(|(m, _)| m.clone()).collect();
                if !p.after(reactants, &products) {
                    continue;
                }
            }

            // Trace each product heavy atom back to its reactant source
            let mut transfers = Vec::new();
            let mut canon_pieces = Vec::with_capacity(piece_entries.len());

            for (p_idx, (mol, classes)) in piece_entries.into_iter().enumerate() {
                canon_pieces.push(mol);
                for (p_atom, &class_val) in classes.iter().enumerate() {
                    if class_val > 0 {
                        let mut rem = class_val - 1;
                        let mut r_idx = 0;
                        while r_idx < reactant_heavy_counts.len()
                            && rem >= reactant_heavy_counts[r_idx]
                        {
                            rem -= reactant_heavy_counts[r_idx];
                            r_idx += 1;
                        }
                        if r_idx < reactant_heavy_counts.len() {
                            transfers.push(AtomTransfer::new(r_idx, rem, p_idx, p_atom));
                        }
                    }
                }
            }

            all_outcomes.push((canon_pieces, transfers));
        }

        all_outcomes
    }

    /// Executes the rule on a slice of reactants.
    ///
    /// Validates that the number of reactants matches `arity`.
    /// Each distinct event (see [`ReactionOutcome::multiplicity`]) is rewritten,
    /// split into its connected components, canonized, and returned in
    /// canonical order. The order of two reactants does not matter.
    pub fn execute(&self, reactants: &[&CanonicalMolecule]) -> Vec<Vec<CanonicalMolecule>> {
        self.execute_with_mapping(reactants)
            .into_iter()
            .map(|(prods, _)| prods)
            .collect()
    }

    /// Executes the rule and aggregates identical product sets, recording their multiplicity
    /// and the atom mapping of every event.
    pub fn execute_unique(&self, reactants: &[&CanonicalMolecule]) -> Vec<ReactionOutcome> {
        let outcomes = self.execute_with_mapping(reactants);
        let mut maps: HashMap<Vec<CanonicalMolecule>, Vec<Vec<AtomTransfer>>> = HashMap::new();
        for (products, transfers) in outcomes {
            maps.entry(products).or_default().push(transfers);
        }

        let mut results: Vec<ReactionOutcome> = maps
            .into_iter()
            .map(|(products, atom_maps)| ReactionOutcome {
                products,
                multiplicity: atom_maps.len(),
                atom_maps,
            })
            .collect();

        // Sort outcomes for deterministic ordering
        results.sort_by(|a, b| a.products.cmp(&b.products));
        results
    }

    fn max_product_carbons_limit(&self) -> Option<usize> {
        self.max_carbons
    }
}

/// Lets functions that take rules, such as network expansion, accept types
/// that wrap a rule.
impl AsRef<ReactionRule> for ReactionRule {
    fn as_ref(&self) -> &ReactionRule {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recursive_atoms_get_their_element_for_the_mass_check() {
        let smarts =
            "[$(C=C(O))!$(C(CO)=C(O)):1]=[C:2][O:3].[CH2:4]=[O:5]>>[O:3]=[C:2][C:1][C:4][O:5]";
        assert_eq!(
            with_recursive_elements(smarts),
            "[#6;$(C=C(O))!$(C(CO)=C(O)):1]=[C:2][O:3].[CH2:4]=[O:5]>>[O:3]=[C:2][C:1][C:4][O:5]"
        );
        assert!(ReactionRule::new_with_options("aldol", smarts, RuleArity::Any, true).is_ok());
        // Mixed elements stay unknown, so a real transmutation is still caught.
        assert_eq!(recursive_element("$(C=O),$(N=O)"), None);
        assert_eq!(recursive_element("$([CH2]=O)"), Some(6));
        assert!(
            ReactionRule::new_with_options("bad", "[$(C=O):1]>>[N:1]", RuleArity::Any, true)
                .is_err()
        );
    }

    #[test]
    fn splits_only_top_level_dots() {
        let [a, b] = split_components("[C;!H0:1]-[C:2]=[O:3].[C:4]=[O:5]").unwrap();
        assert_eq!(a, "[C;!H0:1]-[C:2]=[O:3]");
        assert_eq!(b, "[C:4]=[O:5]");
        assert!(split_components("[C:1]=[O:2]").is_none());
        assert!(split_components("([C:1].[C:2])").is_none());
    }
}
