//! Reaction scheme (`L → R`) and Imaginary Transition State (ITS / condensed
//! reaction graph) SVG depictions.
//!
//! Both modes work on abstract [`ReactionSmarts`] rules (RDKit and DPO/GML),
//! concrete [`MolecularGraph`] reactions, and concrete applications of a rule
//! to reactants.

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

use chemistry_consts::ElementProperties;
use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    DrawOptions, Highlights, Rgb, color, escape, highlight_layer, label_markup, layout, line,
    note_layer, positive, stereo, visibility,
};
use crate::atom::{Atom, BOND_CAPACITY};
use crate::io::{AtomExpression, BondExpression, CxSMARTSPattern, LogicalOperator};
use crate::molecule::base::{Molecule, MoleculeCore};
use crate::molecule::bond::BondOrder;
use crate::molecule::molecular_graph::MolecularGraph;
use crate::molecule::reaction::{
    ReactionSmarts, Semantics, charge_of, element_of, isotope_of, product_order, simple_order,
};
use crate::portable_math::PortableMath;

/// How a reaction is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ReactionDrawMode {
    /// Side-by-side reactant and product structures separated by an arrow
    /// (`R₁ + R₂ → P₁ + P₂`) with a shared bond-length scale.
    #[default]
    Scheme,
    /// Single unified Imaginary Transition State (ITS / condensed reaction)
    /// graph laying out all mapped atoms together and styling formed, broken,
    /// and order-changed bonds distinctly.
    Its,
}

/// Layout and visual options for reaction scheme and ITS depictions.
#[derive(Debug, Clone)]
pub struct ReactionDrawOptions {
    /// Base molecule drawing parameters (canvas size, bond length, typography,
    /// element coloring, optional 2D cleanup).
    pub draw: DrawOptions,
    /// Reaction scheme (`L → R`) or unified ITS graph.
    pub mode: ReactionDrawMode,
    /// Optional heading drawn in the upper-left corner.
    pub title: Option<String>,
    /// Show atom-map indices beside atoms. `None` shows them on abstract rule
    /// schemes and hides them elsewhere.
    pub show_atom_maps: Option<bool>,
    /// Highlight atoms and bonds belonging to the reaction center.
    pub highlight_reaction_center: bool,
    /// Draw explicit mid-bond order-change badges (e.g. `0→1`, `2→1`) in ITS
    /// mode.
    pub show_bond_labels: bool,
    /// Draw a compact bond-change legend at the bottom. `None` enables it in
    /// ITS mode and disables it in scheme mode.
    pub show_legend: Option<bool>,
    /// Colour for newly formed bonds and bond-order increases.
    pub formed_color: Rgb,
    /// Colour for broken bonds and bond-order decreases.
    pub broken_color: Rgb,
    /// Colour for modified atom labels and order-change highlights.
    pub modified_color: Rgb,
}

impl Default for ReactionDrawOptions {
    fn default() -> Self {
        Self {
            draw: DrawOptions {
                width: 800,
                height: 260,
                ..Default::default()
            },
            mode: ReactionDrawMode::Scheme,
            title: None,
            show_atom_maps: None,
            highlight_reaction_center: true,
            show_bond_labels: false,
            show_legend: None,
            formed_color: Rgb(22, 163, 74),
            broken_color: Rgb(220, 38, 38),
            modified_color: Rgb(217, 119, 6),
        }
    }
}

impl ReactionDrawOptions {
    /// Preset configured for ITS graph rendering (`460 × 340`).
    pub fn its() -> Self {
        Self {
            draw: DrawOptions {
                width: 460,
                height: 340,
                ..Default::default()
            },
            mode: ReactionDrawMode::Its,
            ..Default::default()
        }
    }

    /// Preset configured for side-by-side reaction schemes (`800 × 260`).
    pub fn scheme() -> Self {
        Self::default()
    }
}

/// How a single atom changes across the reaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItsAtomRole {
    /// Present on both sides with the same element, charge, and isotope.
    Context,
    /// Present on both sides with a changed element, charge, or isotope.
    Modified,
    /// Present only on the product side.
    Created,
    /// Present only on the reactant side.
    Destroyed,
}

/// How a bond changes across the reaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItsBondChange {
    Unchanged(BondOrder),
    Formed(BondOrder),
    Broken(BondOrder),
    Changed { from: BondOrder, to: BondOrder },
}

impl ItsBondChange {
    pub fn is_changed(self) -> bool {
        !matches!(self, Self::Unchanged(_))
    }

    fn layout_order(self) -> BondOrder {
        match self {
            Self::Unchanged(o) | Self::Formed(o) | Self::Broken(o) => o,
            Self::Changed { from, to } => {
                if half_order(to) >= half_order(from) {
                    to
                } else {
                    from
                }
            }
        }
    }

    fn attr_name(self) -> &'static str {
        match self {
            Self::Unchanged(_) => "unchanged",
            Self::Formed(_) => "formed",
            Self::Broken(_) => "broken",
            Self::Changed { .. } => "changed",
        }
    }

    fn badge_text(self) -> Option<String> {
        let sym = |o: BondOrder| match o {
            BondOrder::Single | BondOrder::Up | BondOrder::Down => "1",
            BondOrder::Double => "2",
            BondOrder::Triple => "3",
            BondOrder::Quadruple => "4",
            BondOrder::Aromatic => "ar",
            BondOrder::Coordinate | BondOrder::CoordinateIn => "→",
        };
        match self {
            Self::Unchanged(_) => None,
            Self::Formed(o) => Some(format!("0→{}", sym(o))),
            Self::Broken(o) => Some(format!("{}→0", sym(o))),
            Self::Changed { from, to } => Some(format!("{}→{}", sym(from), sym(to))),
        }
    }
}

/// Atom state on one side (reactant or product) of an ITS vertex.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ItsAtomState {
    /// Atomic number, or `0` for a wildcard / unspecified query atom.
    pub atomic_number: u8,
    pub charge: i8,
    pub isotope: Option<u16>,
    pub radical: u8,
    /// Explicit total hydrogen count asserted by a SMARTS query, if any.
    pub query_hydrogens: Option<u8>,
    /// Compact display label when the SMARTS expression is not a single element
    /// (e.g. `*`, `a`, `A`, `C,N`).
    pub query_label: Option<String>,
}

/// One vertex of an [`ItsGraph`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ItsAtom {
    pub map_index: Option<usize>,
    pub before: Option<ItsAtomState>,
    pub after: Option<ItsAtomState>,
    pub role: ItsAtomRole,
    /// Keep even a hydrogen atom explicitly drawn (true for rule templates and
    /// for hydrogens participating in bond changes).
    pub keep_visible: bool,
}

impl ItsAtom {
    fn primary_state(&self) -> &ItsAtomState {
        self.before
            .as_ref()
            .or(self.after.as_ref())
            .expect("ITS atom has at least one side")
    }
}

/// One edge of an [`ItsGraph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ItsBond {
    pub u: usize,
    pub v: usize,
    pub before: Option<BondOrder>,
    pub after: Option<BondOrder>,
    pub change: ItsBondChange,
}

/// Imaginary Transition State (condensed reaction) graph: the union of reactant
/// and product atoms paired by atom map, recording every formed, broken, and
/// order-changed bond.
#[derive(Debug, Clone)]
pub struct ItsGraph {
    atoms: Vec<ItsAtom>,
    bonds: Vec<ItsBond>,
    /// Whether this ITS graph came from an abstract rule template (where
    /// terminal carbons like `C` in `[C:1]-[O:2]>>[C:1]=[O:2]` should display
    /// their symbol explicitly).
    from_rule: bool,
}

impl ItsGraph {
    pub fn atoms(&self) -> &[ItsAtom] {
        &self.atoms
    }

    pub fn bonds(&self) -> &[ItsBond] {
        &self.bonds
    }

    /// Builds an ITS graph from an abstract [`ReactionSmarts`] rule (RDKit or
    /// DPO / GML).
    pub fn from_reaction_smarts(rxn: &ReactionSmarts) -> Self {
        let r_pat = rxn.reactant_pattern();
        let p_pat = rxn.product_pattern();
        let r_maps = rxn.reactant_map_indices();
        let p_maps = rxn.product_map_indices();

        let mut r_by_map: BTreeMap<usize, usize> = BTreeMap::new();
        for (i, &m) in r_maps.iter().enumerate() {
            r_by_map.insert(m, i);
        }
        let mut p_by_map: BTreeMap<usize, usize> = BTreeMap::new();
        for (i, &m) in p_maps.iter().enumerate() {
            p_by_map.insert(m, i);
        }

        // Preserve reactant order first, then product-only atoms in product order.
        let mut ordered_maps: Vec<usize> = Vec::with_capacity(r_maps.len() + p_maps.len());
        let mut map_to_vertex: HashMap<usize, usize> = HashMap::new();
        for &m in r_maps {
            map_to_vertex.entry(m).or_insert_with(|| {
                ordered_maps.push(m);
                ordered_maps.len() - 1
            });
        }
        for &m in p_maps {
            map_to_vertex.entry(m).or_insert_with(|| {
                ordered_maps.push(m);
                ordered_maps.len() - 1
            });
        }

        let r_aromatic: Vec<bool> = r_pat.atoms.iter().map(is_aromatic_expr).collect();
        let p_aromatic: Vec<bool> = p_pat.atoms.iter().map(is_aromatic_expr).collect();

        let mut atoms = Vec::with_capacity(ordered_maps.len());
        for &m in &ordered_maps {
            let before = r_by_map
                .get(&m)
                .map(|&i| atom_state_from_expr(&r_pat.atoms[i]));
            let after = p_by_map
                .get(&m)
                .map(|&i| atom_state_from_expr(&p_pat.atoms[i]));
            let role = classify_atom_role(before.as_ref(), after.as_ref());
            atoms.push(ItsAtom {
                map_index: Some(m),
                before,
                after,
                role,
                keep_visible: true,
            });
        }

        // Collect bonds keyed by (u.min(v), u.max(v)) in vertex indices.
        let mut r_bonds: BTreeMap<(usize, usize), (&BondExpression, BondOrder)> = BTreeMap::new();
        for (a, b, expr) in &r_pat.bonds {
            let ua = map_to_vertex[&r_maps[*a]];
            let ub = map_to_vertex[&r_maps[*b]];
            let order = display_bond_order(expr, r_aromatic[*a] && r_aromatic[*b]);
            let (u, v, ord) = orient_edge(ua, ub, order);
            r_bonds.insert((u, v), (expr, ord));
        }

        let mut p_bonds: BTreeMap<(usize, usize), (&BondExpression, BondOrder)> = BTreeMap::new();
        for (a, b, expr) in &p_pat.bonds {
            let ua = map_to_vertex[&p_maps[*a]];
            let ub = map_to_vertex[&p_maps[*b]];
            let order = display_bond_order(expr, p_aromatic[*a] && p_aromatic[*b]);
            let (u, v, ord) = orient_edge(ua, ub, order);
            p_bonds.insert((u, v), (expr, ord));
        }

        let mut all_pairs: Vec<(usize, usize)> =
            r_bonds.keys().chain(p_bonds.keys()).copied().collect();
        all_pairs.sort_unstable();
        all_pairs.dedup();

        let mut bonds = Vec::with_capacity(all_pairs.len());
        for (u, v) in all_pairs {
            let rb = r_bonds.get(&(u, v)).copied();
            let pb = p_bonds.get(&(u, v)).copied();
            let (before, after, change) = match (rb, pb) {
                (Some((re, ro)), Some((pe, po))) => {
                    // Use oxidane's own product_order semantics so `[C:1]=[C:2]>>[C:1][C:2]`
                    // shows `Double -> Single` while `[c:1][c:2]>>[c:1][c:2]` stays unchanged.
                    let resolved_after = if rxn.semantics() == Semantics::Rdkit {
                        match product_order(re, pe) {
                            Some(ord) => ord,
                            None => {
                                if simple_order(pe).is_some() {
                                    po
                                } else {
                                    ro
                                }
                            }
                        }
                    } else {
                        po
                    };
                    let change = if ro == resolved_after {
                        ItsBondChange::Unchanged(ro)
                    } else {
                        ItsBondChange::Changed {
                            from: ro,
                            to: resolved_after,
                        }
                    };
                    (Some(ro), Some(resolved_after), change)
                }
                (Some((_, ro)), None) => (Some(ro), None, ItsBondChange::Broken(ro)),
                (None, Some((_, po))) => (None, Some(po), ItsBondChange::Formed(po)),
                (None, None) => continue,
            };
            bonds.push(ItsBond {
                u,
                v,
                before,
                after,
                change,
            });
        }

        Self {
            atoms,
            bonds,
            from_rule: true,
        }
    }

    /// Builds an ITS graph from concrete reactant and product molecules paired
    /// by their stored `atom_classes()` map indices (nonzero values pair atoms
    /// across the two sides; zero / unmapped atoms stay unpaired). Unmapped
    /// hydrogens follow the mapped atom they are on: as many as it has on both
    /// sides are paired, and only the difference counts as broken or formed.
    pub fn from_mapped_molecules<M: Molecule>(reactants: &[&M], products: &[&M]) -> Self {
        Self::from_mapped_molecules_inner(reactants, products, false)
    }

    /// Applies `rxn` to concrete `reactants` and builds one [`ItsGraph`] per
    /// reaction outcome, preserving spectator substituents and showing the
    /// reaction center in ITS style.
    pub fn from_applied(rxn: &ReactionSmarts, reactants: &[&MolecularGraph]) -> Vec<Self> {
        if reactants.is_empty() {
            return Vec::new();
        }
        // Tag every reactant atom with a unique nonzero class 1..=N so surviving
        // atoms in each product retain their exact origin.
        let mut tagged: Vec<MolecularGraph> = Vec::with_capacity(reactants.len());
        let mut next_class = 1usize;
        for r in reactants {
            let mut m = (*r).clone();
            let n = m.atomic_numbers().len();
            let classes: Vec<usize> = (next_class..next_class + n).collect();
            next_class += n;
            m.atom_classes = Some(classes);
            tagged.push(m);
        }
        let refs: Vec<&MolecularGraph> = tagged.iter().collect();
        let outcomes = rxn.apply_to(&refs);
        let collapse_implicit_h = rxn.semantics() == Semantics::Rdkit;
        outcomes
            .into_iter()
            .map(|product| {
                let mut its =
                    Self::from_mapped_molecules_inner(&refs, &[&product], collapse_implicit_h);
                // Clear internal synthetic map numbers from concrete display unless the
                // original reactants carried user-supplied atom classes.
                let had_user_maps = reactants.iter().any(|r| {
                    r.atom_classes()
                        .as_ref()
                        .is_some_and(|c| c.iter().any(|&v| v > 0))
                });
                if !had_user_maps {
                    for atom in &mut its.atoms {
                        atom.map_index = None;
                    }
                } else {
                    // Restore user's original map indices where present.
                    let mut orig_by_synth: HashMap<usize, usize> = HashMap::new();
                    let mut synth = 1usize;
                    for r in reactants {
                        let n = r.atomic_numbers().len();
                        for i in 0..n {
                            if let Some(c) =
                                r.atom_classes().as_ref().and_then(|v| v.get(i).copied())
                                && c > 0
                            {
                                orig_by_synth.insert(synth, c);
                            }
                            synth += 1;
                        }
                    }
                    for atom in &mut its.atoms {
                        atom.map_index =
                            atom.map_index.and_then(|s| orig_by_synth.get(&s).copied());
                    }
                }
                its
            })
            .collect()
    }

    fn from_mapped_molecules_inner<M: Molecule>(
        reactants: &[&M],
        products: &[&M],
        collapse_implicit_h: bool,
    ) -> Self {
        let mut atoms: Vec<ItsAtom> = Vec::new();
        let mut map_to_vertex: HashMap<usize, usize> = HashMap::new();
        // (side_mol_idx, local_atom_idx) -> vertex index
        let mut r_vertex: Vec<Vec<usize>> = Vec::with_capacity(reactants.len());
        let mut p_vertex: Vec<Vec<usize>> = Vec::with_capacity(products.len());

        for r in reactants {
            let n = r.len();
            let classes = r.atom_classes().as_deref();
            let mut verts = Vec::with_capacity(n);
            for i in 0..n {
                let map = classes.and_then(|c| c.get(i).copied()).filter(|&v| v > 0);
                let state = atom_state_from_mol(*r, i);
                let v = if let Some(m) = map {
                    if let Some(&existing) = map_to_vertex.get(&m) {
                        existing
                    } else {
                        let idx = atoms.len();
                        map_to_vertex.insert(m, idx);
                        atoms.push(ItsAtom {
                            map_index: Some(m),
                            before: Some(state),
                            after: None,
                            role: ItsAtomRole::Destroyed,
                            keep_visible: false,
                        });
                        idx
                    }
                } else {
                    let idx = atoms.len();
                    atoms.push(ItsAtom {
                        map_index: None,
                        before: Some(state),
                        after: None,
                        role: ItsAtomRole::Destroyed,
                        keep_visible: false,
                    });
                    idx
                };
                verts.push(v);
            }
            r_vertex.push(verts);
        }

        // Hydrogens rarely carry a map index. Those of one mapped atom are
        // interchangeable, so as many as it has on both sides are the same;
        // only the difference was lost or gained.
        let mut hydrogens: HashMap<(usize, ItsAtomState), Vec<usize>> = HashMap::new();
        for (r, verts) in reactants.iter().zip(&r_vertex) {
            for (i, &v) in verts.iter().enumerate() {
                if let Some(parent) = parent_of_unmapped_hydrogen(*r, i) {
                    hydrogens
                        .entry((parent, atom_state_from_mol(*r, i)))
                        .or_default()
                        .push(v);
                }
            }
        }

        for p in products {
            let n = p.len();
            let classes = p.atom_classes().as_deref();
            let mut verts = Vec::with_capacity(n);
            for i in 0..n {
                let map = classes.and_then(|c| c.get(i).copied()).filter(|&v| v > 0);
                let state = atom_state_from_mol(*p, i);
                let kept = parent_of_unmapped_hydrogen(*p, i)
                    .and_then(|parent| hydrogens.get_mut(&(parent, state.clone()))?.pop());
                let v = if let Some(existing) = kept {
                    atoms[existing].after = Some(state);
                    atoms[existing].role = ItsAtomRole::Context;
                    existing
                } else if let Some(m) = map {
                    if let Some(&existing) = map_to_vertex.get(&m) {
                        atoms[existing].after = Some(state);
                        atoms[existing].role = classify_atom_role(
                            atoms[existing].before.as_ref(),
                            atoms[existing].after.as_ref(),
                        );
                        existing
                    } else {
                        let idx = atoms.len();
                        map_to_vertex.insert(m, idx);
                        atoms.push(ItsAtom {
                            map_index: Some(m),
                            before: None,
                            after: Some(state),
                            role: ItsAtomRole::Created,
                            keep_visible: false,
                        });
                        idx
                    }
                } else {
                    let idx = atoms.len();
                    atoms.push(ItsAtom {
                        map_index: None,
                        before: None,
                        after: Some(state),
                        role: ItsAtomRole::Created,
                        keep_visible: false,
                    });
                    idx
                };
                verts.push(v);
            }
            p_vertex.push(verts);
        }

        let mut r_bonds: BTreeMap<(usize, usize), BondOrder> = BTreeMap::new();
        for (mi, r) in reactants.iter().enumerate() {
            for i in 0..r.len() {
                for b in &r.atom_bonds()[i] {
                    let j = b.target();
                    if j <= i {
                        continue;
                    }
                    let (u, v, ord) = orient_edge(r_vertex[mi][i], r_vertex[mi][j], b.bond_order());
                    r_bonds.insert((u, v), ord);
                }
            }
        }

        let mut p_bonds: BTreeMap<(usize, usize), BondOrder> = BTreeMap::new();
        for (mi, p) in products.iter().enumerate() {
            for i in 0..p.len() {
                for b in &p.atom_bonds()[i] {
                    let j = b.target();
                    if j <= i {
                        continue;
                    }
                    let (u, v, ord) = orient_edge(p_vertex[mi][i], p_vertex[mi][j], b.bond_order());
                    p_bonds.insert((u, v), ord);
                }
            }
        }

        let mut all_pairs: Vec<(usize, usize)> =
            r_bonds.keys().chain(p_bonds.keys()).copied().collect();
        all_pairs.sort_unstable();
        all_pairs.dedup();

        let mut bonds: Vec<ItsBond> = Vec::with_capacity(all_pairs.len());
        for (u, v) in all_pairs {
            let before = r_bonds.get(&(u, v)).copied();
            let after = p_bonds.get(&(u, v)).copied();
            let change = match (before, after) {
                (Some(ro), Some(po)) if ro == po => ItsBondChange::Unchanged(ro),
                (Some(ro), Some(po)) => ItsBondChange::Changed { from: ro, to: po },
                (Some(ro), None) => ItsBondChange::Broken(ro),
                (None, Some(po)) => ItsBondChange::Formed(po),
                (None, None) => continue,
            };
            bonds.push(ItsBond {
                u,
                v,
                before,
                after,
                change,
            });
        }

        // Under RDKit semantics, hydrogens added or removed implicitly by
        // valence re-derivation on a surviving heavy atom are folded away so
        // they don't clutter the skeletal ITS with dangling red/green H stubs.
        if collapse_implicit_h {
            let mut incident: Vec<Vec<usize>> = vec![Vec::new(); atoms.len()];
            for (bi, b) in bonds.iter().enumerate() {
                incident[b.u].push(bi);
                incident[b.v].push(bi);
            }
            let mut drop_atom = vec![false; atoms.len()];
            for i in 0..atoms.len() {
                let st = atoms[i].primary_state();
                if st.atomic_number == 1
                    && st.charge == 0
                    && st.isotope.is_none()
                    && st.radical == 0
                    && matches!(atoms[i].role, ItsAtomRole::Created | ItsAtomRole::Destroyed)
                    && incident[i].len() == 1
                {
                    let b = &bonds[incident[i][0]];
                    let other = if b.u == i { b.v } else { b.u };
                    if atoms[other].primary_state().atomic_number != 1
                        && matches!(
                            atoms[other].role,
                            ItsAtomRole::Context | ItsAtomRole::Modified
                        )
                    {
                        drop_atom[i] = true;
                    }
                }
            }
            if drop_atom.iter().any(|&d| d) {
                let mut remap = vec![usize::MAX; atoms.len()];
                let mut new_atoms = Vec::with_capacity(atoms.len());
                for (i, atom) in atoms.into_iter().enumerate() {
                    if !drop_atom[i] {
                        remap[i] = new_atoms.len();
                        new_atoms.push(atom);
                    }
                }
                let new_bonds = bonds
                    .into_iter()
                    .filter(|b| !drop_atom[b.u] && !drop_atom[b.v])
                    .map(|mut b| {
                        let (u, v) = (remap[b.u], remap[b.v]);
                        b.u = u.min(v);
                        b.v = u.max(v);
                        b
                    })
                    .collect();
                atoms = new_atoms;
                bonds = new_bonds;
            }
        }

        // Mark hydrogens that participate in any bond change as explicitly visible.
        for b in &bonds {
            if b.change.is_changed() {
                if atoms[b.u].primary_state().atomic_number == 1 {
                    atoms[b.u].keep_visible = true;
                }
                if atoms[b.v].primary_state().atomic_number == 1 {
                    atoms[b.v].keep_visible = true;
                }
            }
        }
        for atom in &mut atoms {
            if atom.primary_state().atomic_number == 1 && atom.role != ItsAtomRole::Context {
                atom.keep_visible = true;
            }
        }

        Self {
            atoms,
            bonds,
            from_rule: false,
        }
    }

    /// Renders the ITS graph with default [`ReactionDrawOptions::its`].
    pub fn to_svg(&self) -> String {
        self.to_svg_with_options(&ReactionDrawOptions::its())
    }

    /// Renders the ITS graph with custom options.
    pub fn to_svg_with_options(&self, options: &ReactionDrawOptions) -> String {
        render_its(self, options)
    }
}

/// Renders a concrete reaction (`reactants → products`) as SVG in either
/// [`ReactionDrawMode::Scheme`] or [`ReactionDrawMode::Its`] mode.
pub fn reaction_to_svg<M: Molecule>(
    reactants: &[&M],
    products: &[&M],
    options: &ReactionDrawOptions,
) -> String {
    match options.mode {
        ReactionDrawMode::Its => {
            let its = ItsGraph::from_mapped_molecules(reactants, products);
            render_its(&its, options)
        }
        ReactionDrawMode::Scheme => render_concrete_scheme(reactants, products, options),
    }
}

/// Renders an abstract [`ReactionSmarts`] rule as SVG in either
/// [`ReactionDrawMode::Scheme`] or [`ReactionDrawMode::Its`] mode.
pub(crate) fn rule_to_svg(rxn: &ReactionSmarts, options: &ReactionDrawOptions) -> String {
    match options.mode {
        ReactionDrawMode::Its => {
            let its = ItsGraph::from_reaction_smarts(rxn);
            render_its(&its, options)
        }
        ReactionDrawMode::Scheme => render_rule_scheme(rxn, options),
    }
}

/// Applies `rxn` to concrete `reactants` and renders all outcomes stacked
/// vertically in either [`ReactionDrawMode::Scheme`] or
/// [`ReactionDrawMode::Its`] mode.
pub(crate) fn applied_to_svg(
    rxn: &ReactionSmarts,
    reactants: &[&MolecularGraph],
    options: &ReactionDrawOptions,
) -> String {
    let w = options.draw.width.max(1);
    let h = options.draw.height.max(1);
    match options.mode {
        ReactionDrawMode::Its => {
            let graphs = ItsGraph::from_applied(rxn, reactants);
            if graphs.is_empty() {
                return empty_outcomes_svg(w, h, options.title.as_deref(), "its");
            }
            if graphs.len() == 1 {
                return render_its(&graphs[0], options);
            }
            let total_h = h.saturating_mul(graphs.len() as u32);
            let title = options.title.as_deref().unwrap_or("Reaction ITS outcomes");
            let mut svg = String::with_capacity(graphs.len() * 2048);
            write!(
                svg,
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{total_h}" viewBox="0 0 {w} {total_h}" role="img" aria-label="{}" data-reaction-mode="its"><title>{}</title>"#,
                escape(title),
                escape(title)
            )
            .unwrap();
            for (idx, its) in graphs.iter().enumerate() {
                let mut row_opts = options.clone();
                row_opts.title = Some(match &options.title {
                    Some(t) => format!("{t} (outcome {})", idx + 1),
                    None => format!("Outcome {}", idx + 1),
                });
                let inner = render_its(its, &row_opts);
                let y = idx as u32 * h;
                write!(svg, r#"<g transform="translate(0,{y})">"#).unwrap();
                svg.push_str(strip_svg_wrapper(&inner));
                svg.push_str("</g>");
            }
            svg.push_str("</svg>");
            svg
        }
        ReactionDrawMode::Scheme => {
            // Tag reactants so reaction-center highlighting works across each outcome.
            let mut tagged: Vec<MolecularGraph> = Vec::with_capacity(reactants.len());
            let mut next_class = 1usize;
            for r in reactants {
                let mut m = (*r).clone();
                let n = m.atomic_numbers().len();
                m.atom_classes = Some((next_class..next_class + n).collect());
                next_class += n;
                tagged.push(m);
            }
            let refs: Vec<&MolecularGraph> = tagged.iter().collect();
            let outcomes = rxn.apply_to(&refs);
            if outcomes.is_empty() {
                return empty_outcomes_svg(w, h, options.title.as_deref(), "scheme");
            }
            if outcomes.len() == 1 {
                let prods = components(&outcomes[0]);
                let p_refs: Vec<&MolecularGraph> = prods.iter().collect();
                let mut opts = options.clone();
                if opts.show_atom_maps.is_none() {
                    opts.show_atom_maps = Some(false);
                }
                return render_concrete_scheme(&refs, &p_refs, &opts);
            }
            let total_h = h.saturating_mul(outcomes.len() as u32);
            let title = options
                .title
                .as_deref()
                .unwrap_or("Reaction scheme outcomes");
            let mut svg = String::with_capacity(outcomes.len() * 2048);
            write!(
                svg,
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{total_h}" viewBox="0 0 {w} {total_h}" role="img" aria-label="{}" data-reaction-mode="scheme"><title>{}</title>"#,
                escape(title),
                escape(title)
            )
            .unwrap();
            for (idx, product) in outcomes.iter().enumerate() {
                let prods = components(product);
                let p_refs: Vec<&MolecularGraph> = prods.iter().collect();
                let mut row_opts = options.clone();
                if row_opts.show_atom_maps.is_none() {
                    row_opts.show_atom_maps = Some(false);
                }
                row_opts.title = Some(match &options.title {
                    Some(t) => format!("{t} (outcome {})", idx + 1),
                    None => format!("Outcome {}", idx + 1),
                });
                let inner = render_concrete_scheme(&refs, &p_refs, &row_opts);
                let y = idx as u32 * h;
                write!(svg, r#"<g transform="translate(0,{y})">"#).unwrap();
                svg.push_str(strip_svg_wrapper(&inner));
                svg.push_str("</g>");
            }
            svg.push_str("</svg>");
            svg
        }
    }
}

fn empty_outcomes_svg(w: u32, h: u32, title: Option<&str>, mode: &str) -> String {
    let label = title.unwrap_or("No matching reaction outcomes");
    let msg = match title {
        Some(t) => format!("{t}: no matching reaction outcomes"),
        None => "No matching reaction outcomes".to_string(),
    };
    message_svg(w, h, label, &msg, mode)
}

/// A drawing that only says `message`.
fn message_svg(w: u32, h: u32, label: &str, message: &str, mode: &str) -> String {
    format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-label="{}" data-reaction-mode="{mode}"><title>{}</title><text x="16" y="28" font-family="Arial, Helvetica, sans-serif" font-size="14" fill="#5b6474">{}</text></svg>"##,
        escape(label),
        escape(label),
        escape(message)
    )
}

/// Whether an atom of `pattern` has more neighbours than an atom of a
/// molecule can have. Such a pattern matches nothing.
fn exceeds_bond_capacity(pattern: &CxSMARTSPattern) -> bool {
    let mut degree = vec![0; pattern.atoms.len()];
    for &(a, b, _) in &pattern.bonds {
        degree[a] += 1;
        degree[b] += 1;
    }
    degree.into_iter().any(|d| d > BOND_CAPACITY)
}

fn strip_svg_wrapper(svg: &str) -> &str {
    let after_open = svg.find('>').map_or(svg, |i| &svg[i + 1..]);
    let after_title = if after_open.starts_with("<title>")
        && let Some(end) = after_open.find("</title>")
    {
        &after_open[end + "</title>".len()..]
    } else {
        after_open
    };
    after_title.strip_suffix("</svg>").unwrap_or(after_title)
}

// ============================================================================
// SMARTS & atom-state helpers
// ============================================================================

fn half_order(order: BondOrder) -> i8 {
    match order {
        BondOrder::Single | BondOrder::Up | BondOrder::Down => 2,
        BondOrder::Aromatic => 3,
        BondOrder::Double => 4,
        BondOrder::Triple => 6,
        BondOrder::Quadruple => 8,
        BondOrder::Coordinate | BondOrder::CoordinateIn => 1,
    }
}

fn orient_edge(u: usize, v: usize, order: BondOrder) -> (usize, usize, BondOrder) {
    if u <= v {
        (u, v, order)
    } else {
        let flipped = match order {
            BondOrder::Coordinate => BondOrder::CoordinateIn,
            BondOrder::CoordinateIn => BondOrder::Coordinate,
            other => other,
        };
        (v, u, flipped)
    }
}

fn is_aromatic_expr(expr: &AtomExpression) -> bool {
    match expr {
        AtomExpression::Aromatic => true,
        AtomExpression::Element(s) => s.as_bytes().first().is_some_and(u8::is_ascii_lowercase),
        AtomExpression::Logical {
            operator: LogicalOperator::HighAnd | LogicalOperator::LowAnd,
            operands,
        } => operands.iter().any(is_aromatic_expr),
        _ => false,
    }
}

fn total_hydrogens_of(expr: &AtomExpression) -> Option<u8> {
    match expr {
        AtomExpression::TotalHydrogens(h) => Some(*h),
        AtomExpression::Logical {
            operator: LogicalOperator::HighAnd | LogicalOperator::LowAnd,
            operands,
        } => operands.iter().find_map(total_hydrogens_of),
        _ => None,
    }
}

fn query_label_of(expr: &AtomExpression) -> Option<String> {
    match expr {
        AtomExpression::Wildcard => Some("*".to_string()),
        AtomExpression::Aromatic => Some("a".to_string()),
        AtomExpression::Aliphatic => Some("A".to_string()),
        AtomExpression::Logical {
            operator: LogicalOperator::Or,
            operands,
        } => {
            let parts: Vec<String> = operands
                .iter()
                .filter_map(|op| {
                    element_of(op)
                        .and_then(|z| z.atomic_symbol().map(str::to_string))
                        .or_else(|| query_label_of(op))
                })
                .collect();
            if parts.len() == operands.len() && parts.len() <= 3 {
                Some(parts.join(","))
            } else {
                Some("*".to_string())
            }
        }
        AtomExpression::Logical {
            operator: LogicalOperator::HighAnd | LogicalOperator::LowAnd,
            operands,
        } => {
            if element_of(expr).is_some() {
                None
            } else {
                operands.iter().find_map(query_label_of)
            }
        }
        _ => None,
    }
}

fn atom_state_from_expr(expr: &AtomExpression) -> ItsAtomState {
    let z = element_of(expr).unwrap_or(0);
    let charge = charge_of(expr).unwrap_or(0);
    let isotope = isotope_of(expr);
    let query_hydrogens = total_hydrogens_of(expr);
    let query_label = if z == 0 {
        Some(query_label_of(expr).unwrap_or_else(|| "*".to_string()))
    } else {
        None
    };
    ItsAtomState {
        atomic_number: z,
        charge,
        isotope,
        radical: 0,
        query_hydrogens,
        query_label,
    }
}

fn atom_state_from_mol<M: Molecule>(m: &M, i: usize) -> ItsAtomState {
    ItsAtomState {
        atomic_number: m.atomic_numbers()[i],
        charge: m.charges()[i],
        isotope: m.get_isotope(i),
        radical: m.radical_states()[i],
        query_hydrogens: None,
        query_label: None,
    }
}

/// The map index of the atom that the unmapped hydrogen `i` is bonded to, if
/// `i` is one with a single, mapped neighbour.
fn parent_of_unmapped_hydrogen<M: Molecule>(m: &M, i: usize) -> Option<usize> {
    let classes = m.atom_classes().as_deref()?;
    let [bond] = m.atom_bonds()[i][..] else {
        return None;
    };
    let parent = *classes.get(bond.target())?;
    (m.atomic_numbers()[i] == 1 && classes.get(i) == Some(&0) && parent > 0).then_some(parent)
}

fn display_bond_order(expr: &BondExpression, both_aromatic: bool) -> BondOrder {
    if let Some(o) = simple_order(expr) {
        return o;
    }
    match expr {
        BondExpression::Quadruple => BondOrder::Quadruple,
        BondExpression::SingleOrAromatic | BondExpression::Any if both_aromatic => {
            BondOrder::Aromatic
        }
        BondExpression::Logical {
            operator: LogicalOperator::HighAnd | LogicalOperator::LowAnd,
            operands,
        } => {
            for op in operands {
                let o = display_bond_order(op, both_aromatic);
                if o != BondOrder::Single {
                    return o;
                }
            }
            BondOrder::Single
        }
        _ => BondOrder::Single,
    }
}

fn classify_atom_role(before: Option<&ItsAtomState>, after: Option<&ItsAtomState>) -> ItsAtomRole {
    match (before, after) {
        (Some(b), Some(a)) => {
            if b.atomic_number != a.atomic_number
                || b.charge != a.charge
                || b.isotope != a.isotope
                || b.radical != a.radical
            {
                ItsAtomRole::Modified
            } else {
                ItsAtomRole::Context
            }
        }
        (None, Some(_)) => ItsAtomRole::Created,
        (Some(_), None) => ItsAtomRole::Destroyed,
        (None, None) => ItsAtomRole::Context,
    }
}

fn format_charge(q: i8) -> String {
    if q == 0 {
        return "0".to_string();
    }
    let sign = if q > 0 { "+" } else { "−" };
    if q.unsigned_abs() > 1 {
        format!("{}{sign}", q.unsigned_abs())
    } else {
        sign.to_string()
    }
}

fn soft_tint(c: Rgb) -> Rgb {
    // Blend 20% of `c` over white for subtle highlight halos.
    let blend = |v: u8| -> u8 { ((u16::from(v) * 22 + 255 * 78) / 100) as u8 };
    Rgb(blend(c.0), blend(c.1), blend(c.2))
}

// ============================================================================
// ITS graph renderer
// ============================================================================

fn render_its(its: &ItsGraph, options: &ReactionDrawOptions) -> String {
    let o = &options.draw;
    let width = o.width.max(1) as f64;
    let height = o.height.max(1) as f64;
    let bond_len = positive(o.bond_length, 36.0);
    let font = positive(o.font_size, 16.0);
    let stroke = positive(o.stroke_width, 1.8);
    let padding = if o.padding.is_finite() {
        o.padding.max(0.0)
    } else {
        24.0
    };
    let show_legend = options.show_legend.unwrap_or(true);
    let show_maps = options.show_atom_maps.unwrap_or(false);
    let header_h = if options.title.is_some() { 26.0 } else { 0.0 };
    let legend_h = if show_legend { 24.0 } else { 0.0 };
    let plot_y0 = header_h;
    let plot_h = (height - header_h - legend_h).max(20.0);

    let title_attr = options.title.as_deref().unwrap_or("ITS reaction graph");

    if its.atoms.is_empty() {
        return format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{}" data-reaction-mode="its"><title>{}</title></svg>"#,
            escape(title_attr),
            escape(title_attr)
        );
    }

    // Build a MolecularGraph containing all ITS vertices and union edges so
    // oxidane's ring-aware 2D layout engine lays out the transition state as a
    // single unified structure.
    let n = its.atoms.len();
    let mut layout_mol = MolecularGraph::default();
    for atom in &its.atoms {
        let st = atom.primary_state();
        let mut a = Atom::new(st.atomic_number);
        a.charge = st.charge;
        a.isotope = st.isotope;
        a.radical_state = st.radical;
        layout_mol.add_atom(a);
    }
    // An atom of the transition state has its bonds of both sides, which can be
    // more than a molecule's atom holds. The rest are placed after the layout.
    let mut neighbours: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut unplaced: Vec<(usize, usize)> = Vec::new();
    for b in &its.bonds {
        neighbours[b.u].push(b.v);
        neighbours[b.v].push(b.u);
        if layout_mol.has_room_for_bond(b.u) && layout_mol.has_room_for_bond(b.v) {
            layout_mol.add_bond(b.u, b.v, b.change.layout_order());
        } else {
            unplaced.push((b.u, b.v));
        }
    }

    // Visibility: keep all heavy atoms, all rule atoms, and any hydrogen with
    // keep_visible == true or non-standard state; fold unchanged spectator H.
    let mut visible = visibility(&layout_mol);
    for (i, atom) in its.atoms.iter().enumerate() {
        if atom.keep_visible || atom.primary_state().atomic_number != 1 {
            visible[i] = true;
        }
    }

    let (mut p, rings) = layout::depiction_with_visibility(&layout_mol, o.cleanup, &visible);
    let bonded: Vec<bool> = layout_mol
        .atom_bonds()
        .iter()
        .map(|b| !b.is_empty())
        .collect();
    let mut positioned = bonded.clone();
    for (u, v) in unplaced {
        let (hub, leaf) = if bonded[u] { (u, v) } else { (v, u) };
        // The other bonds of `leaf` already fix where it is.
        if positioned[leaf] {
            continue;
        }
        let taken = neighbours[hub]
            .iter()
            .filter(|&&other| positioned[other] && visible[other])
            .map(|&other| p[other]);
        p[leaf] = beside(p[hub], taken);
        positioned[leaf] = true;
    }

    // Build labels for visible atoms.
    let mut labels = vec![String::new(); n];
    let mut label_widths = vec![0.0f64; n];
    let mut label_colors: Vec<Option<String>> = vec![None; n];

    for (i, atom) in its.atoms.iter().enumerate() {
        if !visible[i] {
            continue;
        }
        let before = atom.before.as_ref();
        let after = atom.after.as_ref();
        let st = atom.primary_state();

        let folded_h = neighbours[i].iter().filter(|&&j| !visible[j]).count();
        let vis_deg = neighbours[i].len() - folded_h;

        let elem_changed =
            matches!((before, after), (Some(b), Some(a)) if b.atomic_number != a.atomic_number);
        let charge_changed = matches!((before, after), (Some(b), Some(a)) if b.charge != a.charge);
        let iso_changed = matches!((before, after), (Some(b), Some(a)) if b.isotope != a.isotope);

        let sym_of = |s: &ItsAtomState| -> String {
            if let Some(q) = &s.query_label {
                q.clone()
            } else if s.atomic_number == 0 {
                "*".to_string()
            } else {
                s.atomic_number.atomic_symbol().unwrap_or("*").to_string()
            }
        };

        let explicit_h = st.query_hydrogens.map(usize::from).unwrap_or(folded_h);

        // Hide plain internal skeletal carbons unless rule-terminal, isolated,
        // charged, isotopic, radical, modified, created/destroyed, or H-specified.
        let show_plain_carbon = st.atomic_number == 6
            && st.query_label.is_none()
            && st.isotope.is_none()
            && st.charge == 0
            && st.radical == 0
            && !elem_changed
            && !charge_changed
            && !iso_changed
            && atom.role == ItsAtomRole::Context
            && st.query_hydrogens.is_none()
            && !(its.from_rule && vis_deg <= 1)
            && vis_deg > 0;
        if show_plain_carbon {
            continue;
        }

        let mut plain_chars = 0.0f64;
        let lbl = &mut labels[i];
        if let Some(mass) = st.isotope
            && !iso_changed
        {
            write!(
                lbl,
                r#"<tspan baseline-shift="super" font-size="70%">{mass}</tspan>"#
            )
            .unwrap();
            plain_chars += mass.to_string().len() as f64 * 0.43;
        }

        if elem_changed {
            let bs = sym_of(before.unwrap());
            let as_ = sym_of(after.unwrap());
            write!(lbl, "{}→{}", escape(&bs), escape(&as_)).unwrap();
            plain_chars += (bs.chars().count() + as_.chars().count() + 1) as f64 * 0.62;
            label_colors[i] = Some(options.modified_color.hex());
        } else {
            let s = sym_of(st);
            lbl.push_str(&escape(&s));
            plain_chars += s.chars().count() as f64 * 0.62;
        }

        if explicit_h > 0 && st.atomic_number != 1 {
            lbl.push('H');
            plain_chars += 0.62;
            if explicit_h > 1 {
                write!(
                    lbl,
                    r#"<tspan baseline-shift="sub" font-size="70%">{explicit_h}</tspan>"#
                )
                .unwrap();
                plain_chars += 0.43;
            }
        }

        if charge_changed {
            let bq = format_charge(before.unwrap().charge);
            let aq = format_charge(after.unwrap().charge);
            let text = format!("{bq}→{aq}");
            write!(
                lbl,
                r#"<tspan baseline-shift="super" font-size="70%" fill="{}">{}</tspan>"#,
                options.modified_color.hex(),
                escape(&text)
            )
            .unwrap();
            plain_chars += text.chars().count() as f64 * 0.43;
        } else if st.charge != 0 {
            let q = format_charge(st.charge);
            write!(
                lbl,
                r#"<tspan baseline-shift="super" font-size="70%">{}</tspan>"#,
                escape(&q)
            )
            .unwrap();
            plain_chars += q.chars().count() as f64 * 0.43;
        }

        if st.radical > 0 {
            lbl.push_str(r#"<tspan baseline-shift="super" font-size="70%">•</tspan>"#);
            plain_chars += 0.43;
        }

        if atom.role == ItsAtomRole::Created {
            label_colors[i] = Some(options.formed_color.hex());
        } else if atom.role == ItsAtomRole::Destroyed {
            label_colors[i] = Some(options.broken_color.hex());
        }

        label_widths[i] = plain_chars;
    }

    // Shift long terminal labels (e.g. `O0→−`, `C→N`) away from their single
    // bond so the primary atom symbol stays centred on the vertex.
    let mut shift = vec![0.0f64; n];
    let mut clip_widths = label_widths.clone();
    for i in 0..n {
        if !visible[i] || label_widths[i] <= 2.0 * 0.62 + 1e-9 {
            continue;
        }
        let ns: Vec<usize> = neighbours[i]
            .iter()
            .copied()
            .filter(|&j| visible[j])
            .collect();
        if ns.len() != 1 {
            continue;
        }
        let dx = p[ns[0]].0 - p[i].0;
        if dx.abs() < 0.3 {
            continue;
        }
        let first = 0.62;
        shift[i] = -dx.signum() * (label_widths[i] - first) * 0.5;
        clip_widths[i] = first;
    }

    // Bounding box & viewport transform into (0..width, plot_y0..plot_y0+plot_h).
    let mut min = (f64::INFINITY, f64::INFINITY);
    let mut max = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (i, &(x, y)) in p.iter().enumerate() {
        if visible[i] {
            min.0 = min.0.min(x);
            min.1 = min.1.min(y);
            max.0 = max.0.max(x);
            max.1 = max.1.max(y);
        }
    }
    if !min.0.is_finite() {
        min = (0.0, 0.0);
        max = (0.0, 0.0);
    }
    let inset = padding.max(font * 2.2).min(width.min(plot_h) * 0.42);
    let scale = bond_len
        .min((width - 2.0 * inset) / (max.0 - min.0).max(1.0))
        .min((plot_h - 2.0 * inset) / (max.1 - min.1).max(1.0));
    let text_scale = (scale / bond_len).min(1.0);
    let fs = font * text_scale;
    let sw = stroke * text_scale;

    let points: Vec<(f64, f64)> = p
        .iter()
        .map(|&(x, y)| {
            (
                width / 2.0 + (x - (min.0 + max.0) / 2.0) * scale,
                plot_y0 + plot_h / 2.0 + (y - (min.1 + max.1) / 2.0) * scale,
            )
        })
        .collect();

    let mut svg = String::with_capacity(n * 380 + 1024);
    write!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{}" data-reaction-mode="its"><title>{}</title>"#,
        escape(title_attr),
        escape(title_attr)
    )
    .unwrap();

    if let Some(title) = &options.title {
        write!(
            svg,
            r##"<text x="12" y="19" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="600" fill="#243247">{}</text>"##,
            escape(title)
        )
        .unwrap();
    }

    // 1. Reaction-center highlight layer
    if options.highlight_reaction_center {
        let radius = 0.28 * scale;
        let formed_halo = soft_tint(options.formed_color).hex();
        let broken_halo = soft_tint(options.broken_color).hex();
        let mod_halo = soft_tint(options.modified_color).hex();

        let has_highlights = its.bonds.iter().any(|b| b.change.is_changed())
            || its.atoms.iter().any(|a| a.role != ItsAtomRole::Context);
        if has_highlights {
            svg.push_str(r#"<g data-its-highlights="true" stroke-linecap="round">"#);
            for b in &its.bonds {
                if !visible[b.u] || !visible[b.v] || !b.change.is_changed() {
                    continue;
                }
                let halo = match b.change {
                    ItsBondChange::Formed(_) => &formed_halo,
                    ItsBondChange::Broken(_) => &broken_halo,
                    ItsBondChange::Changed { .. } => &mod_halo,
                    ItsBondChange::Unchanged(_) => continue,
                };
                let (a, c) = (points[b.u], points[b.v]);
                write!(
                    svg,
                    r#"<path data-highlight-bond="{}-{}" d="M {:.2} {:.2} L {:.2} {:.2}" stroke="{halo}" stroke-width="{:.2}" fill="none"/>"#,
                    b.u,
                    b.v,
                    a.0,
                    a.1,
                    c.0,
                    c.1,
                    radius * 1.5
                )
                .unwrap();
            }
            for (i, atom) in its.atoms.iter().enumerate() {
                if !visible[i] || atom.role == ItsAtomRole::Context {
                    continue;
                }
                let halo = match atom.role {
                    ItsAtomRole::Created => &formed_halo,
                    ItsAtomRole::Destroyed => &broken_halo,
                    ItsAtomRole::Modified => &mod_halo,
                    ItsAtomRole::Context => continue,
                };
                let (x, y) = points[i];
                write!(
                    svg,
                    r#"<circle data-highlight-atom="{i}" cx="{x:.2}" cy="{y:.2}" r="{:.2}" fill="{halo}" stroke="none"/>"#,
                    radius * 1.05
                )
                .unwrap();
            }
            svg.push_str("</g>");
        }
    }

    // Unchanged all-aromatic rings get the sleek continuous inset polygon.
    let unchanged_aromatic: FxHashSet<(usize, usize)> = its
        .bonds
        .iter()
        .filter(|b| matches!(b.change, ItsBondChange::Unchanged(BondOrder::Aromatic)))
        .map(|b| (b.u.min(b.v), b.u.max(b.v)))
        .collect();
    let aromatic_rings: Vec<_> = rings
        .iter()
        .filter(|r| {
            (0..r.len()).all(|k| {
                let (a, b) = (r[k], r[(k + 1) % r.len()]);
                unchanged_aromatic.contains(&(a.min(b), a.max(b)))
            })
        })
        .collect();
    let aromatic_edges: FxHashSet<(usize, usize)> = aromatic_rings
        .iter()
        .flat_map(|r| {
            (0..r.len()).map(|k| {
                let (a, b) = (r[k], r[(k + 1) % r.len()]);
                (a.min(b), a.max(b))
            })
        })
        .collect();

    // 2. Bonds layer
    let formed_hex = options.formed_color.hex();
    let broken_hex = options.broken_color.hex();
    let formed_extra = format!(r#" stroke="{formed_hex}" stroke-dasharray="5 3""#);
    let broken_extra = format!(r#" stroke="{broken_hex}" stroke-dasharray="2.5 2.5""#);

    let mut bond_badges: Vec<((f64, f64), String, String)> = Vec::new();

    write!(
        svg,
        r##"<g fill="none" stroke="#243247" stroke-width="{sw:.2}" stroke-linecap="round" stroke-linejoin="round">"##
    )
    .unwrap();
    for b in &its.bonds {
        let (i, j) = (b.u, b.v);
        if !visible[i] || !visible[j] {
            continue;
        }
        let (x, y) = points[i];
        let (xx, yy) = points[j];
        let length = (xx - x).hypot_portable(yy - y);
        if length < 1e-8 {
            continue;
        }
        let (ux, uy) = ((xx - x) / length, (yy - y) / length);
        let clip = |k: usize| {
            if labels[k].is_empty() {
                0.0
            } else {
                ((fs * clip_widths[k] * 0.5 + fs * 0.18) / ux.abs().max(1e-9))
                    .min(fs * 0.68 / uy.abs().max(1e-9))
                    .min(length * 0.42)
            }
        };
        let (a, c) = (
            (x + ux * clip(i), y + uy * clip(i)),
            (xx - ux * clip(j), yy - uy * clip(j)),
        );
        let gap = scale * 0.14;
        let ring = rings.iter().find(|r| {
            r.windows(2)
                .any(|w| (w[0] == i && w[1] == j) || (w[0] == j && w[1] == i))
                || (r.first() == Some(&i) && r.last() == Some(&j))
                || (r.first() == Some(&j) && r.last() == Some(&i))
        });
        let side = ring.map_or(1.0, |r| {
            let center = r.iter().fold((0.0, 0.0), |(cx, cy), &k| {
                (
                    cx + points[k].0 / r.len() as f64,
                    cy + points[k].1 / r.len() as f64,
                )
            });
            if -uy * (center.0 - x) + ux * (center.1 - y) < 0.0 {
                -1.0
            } else {
                1.0
            }
        });

        write!(
            svg,
            r#"<g data-its-bond="{i}-{j}" data-its-change="{}">"#,
            b.change.attr_name()
        )
        .unwrap();

        match b.change {
            ItsBondChange::Unchanged(order) => {
                let draw_order = if order == BondOrder::Aromatic && aromatic_edges.contains(&(i, j))
                {
                    BondOrder::Single
                } else {
                    order
                };
                draw_plain_bond(
                    &mut svg,
                    a,
                    c,
                    ux,
                    uy,
                    gap,
                    ring.is_some(),
                    side,
                    draw_order,
                    "",
                );
            }
            ItsBondChange::Formed(order) => {
                draw_plain_bond(
                    &mut svg,
                    a,
                    c,
                    ux,
                    uy,
                    gap,
                    ring.is_some(),
                    side,
                    order,
                    &formed_extra,
                );
            }
            ItsBondChange::Broken(order) => {
                draw_plain_bond(
                    &mut svg,
                    a,
                    c,
                    ux,
                    uy,
                    gap,
                    ring.is_some(),
                    side,
                    order,
                    &broken_extra,
                );
            }
            ItsBondChange::Changed { from, to } => {
                let bh = half_order(from);
                let ah = half_order(to);
                let increasing = ah > bh;
                let delta_extra = if increasing {
                    &formed_extra
                } else {
                    &broken_extra
                };
                let max_h = bh.max(ah);
                let min_h = bh.min(ah);

                if max_h <= 4 && min_h <= 3 {
                    // Single <-> Double, Single <-> Aromatic, Aromatic <-> Double
                    if ring.is_some() {
                        // Base solid line on the ring perimeter, changed bond dashed inside.
                        line(&mut svg, a, c, "");
                        line(
                            &mut svg,
                            (
                                a.0 + ux * gap - uy * gap * side,
                                a.1 + uy * gap + ux * gap * side,
                            ),
                            (
                                c.0 - ux * gap - uy * gap * side,
                                c.1 - uy * gap + ux * gap * side,
                            ),
                            delta_extra,
                        );
                    } else {
                        // Symmetric double: one solid dark line + one colored dashed line.
                        line(
                            &mut svg,
                            (a.0 + uy * gap * 0.5, a.1 - ux * gap * 0.5),
                            (c.0 + uy * gap * 0.5, c.1 - ux * gap * 0.5),
                            "",
                        );
                        line(
                            &mut svg,
                            (a.0 - uy * gap * 0.5, a.1 + ux * gap * 0.5),
                            (c.0 - uy * gap * 0.5, c.1 + ux * gap * 0.5),
                            delta_extra,
                        );
                    }
                } else {
                    // Higher-order changes (e.g. 1<->3, 2<->3, 3<->4): draw persistent
                    // lines solid and delta lines colored dashed.
                    let total_lines = ((max_h + 1) / 2).max(2) as usize;
                    let base_lines = ((min_h + 1) / 2).max(1) as usize;
                    for k in 0..total_lines {
                        let off = k as f64 - (total_lines as f64 - 1.0) / 2.0;
                        let extra = if k < base_lines { "" } else { delta_extra };
                        line(
                            &mut svg,
                            (a.0 - uy * gap * off, a.1 + ux * gap * off),
                            (c.0 - uy * gap * off, c.1 + ux * gap * off),
                            extra,
                        );
                    }
                }
            }
        }
        svg.push_str("</g>");

        if options.show_bond_labels
            && let Some(text) = b.change.badge_text()
        {
            let mid = ((a.0 + c.0) * 0.5, (a.1 + c.1) * 0.5);
            let badge_color = match b.change {
                ItsBondChange::Formed(_) => formed_hex.clone(),
                ItsBondChange::Broken(_) => broken_hex.clone(),
                ItsBondChange::Changed { from, to } => {
                    if half_order(to) > half_order(from) {
                        formed_hex.clone()
                    } else {
                        broken_hex.clone()
                    }
                }
                ItsBondChange::Unchanged(_) => "#243247".to_string(),
            };
            bond_badges.push((mid, text, badge_color));
        }
    }
    for ring in aromatic_rings {
        let center = ring.iter().fold((0.0, 0.0), |(rx, ry), &i| {
            (
                rx + points[i].0 / ring.len() as f64,
                ry + points[i].1 / ring.len() as f64,
            )
        });
        let mut inner = Vec::with_capacity(ring.len());
        let inset = if ring.iter().any(|&i| !labels[i].is_empty()) {
            (scale * 0.13).max(fs * 0.65)
        } else {
            scale * 0.13
        };
        for k in 0..ring.len() {
            let v = points[ring[k]];
            let prev = points[ring[(k + ring.len() - 1) % ring.len()]];
            let next = points[ring[(k + 1) % ring.len()]];
            let inward = |a: (f64, f64), b: (f64, f64)| {
                let d = (b.0 - a.0, b.1 - a.1);
                let len = d.0.hypot_portable(d.1).max(1e-8);
                let mut n = (-d.1 / len, d.0 / len);
                if n.0 * (center.0 - a.0) + n.1 * (center.1 - a.1) < 0.0 {
                    n = (-n.0, -n.1);
                }
                n
            };
            let n1 = inward(prev, v);
            let n2 = inward(v, next);
            let denominator = (1.0 + n1.0 * n2.0 + n1.1 * n2.1).max(0.1);
            inner.push((
                v.0 + inset * (n1.0 + n2.0) / denominator,
                v.1 + inset * (n1.1 + n2.1) / denominator,
            ));
        }
        let perimeter = (0..inner.len())
            .map(|k| {
                let a = inner[k];
                let b = inner[(k + 1) % inner.len()];
                (a.0 - b.0).hypot_portable(a.1 - b.1)
            })
            .sum::<f64>();
        let dash = perimeter / (perimeter / (scale * 0.14)).round().max(1.0) / 2.0;
        write!(
            svg,
            r#"<path data-aromatic-ring="true" stroke-dasharray="{dash:.3} {dash:.3}" d=""#
        )
        .unwrap();
        for (k, &(x, y)) in inner.iter().enumerate() {
            write!(svg, "{} {x:.2} {y:.2} ", if k == 0 { "M" } else { "L" }).unwrap();
        }
        svg.push_str(r#"Z"/>"#);
    }
    svg.push_str("</g>");

    // 3. Optional mid-bond order-change badges
    if !bond_badges.is_empty() {
        let bfs = (fs * 0.54).max(8.0);
        write!(
            svg,
            r#"<g data-its-bond-labels="true" font-family="Arial, Helvetica, sans-serif" font-size="{bfs:.2}" font-weight="600" text-anchor="middle" dominant-baseline="central">"#
        )
        .unwrap();
        for ((mx, my), text, fill) in bond_badges {
            let bw = (text.chars().count() as f64 * bfs * 0.58 + 5.0).max(16.0);
            let bh = bfs + 3.5;
            write!(
                svg,
                r#"<rect x="{:.2}" y="{:.2}" width="{bw:.2}" height="{bh:.2}" rx="3" fill="white" fill-opacity="0.9" stroke="{fill}" stroke-width="0.75"/><text x="{mx:.2}" y="{my:.2}" fill="{fill}">{}</text>"#,
                mx - bw / 2.0,
                my - bh / 2.0,
                escape(&text)
            )
            .unwrap();
        }
        svg.push_str("</g>");
    }

    // 4. Atom labels
    write!(
        svg,
        r#"<g font-family="Arial, Helvetica, sans-serif" font-size="{fs:.2}" font-weight="500" text-anchor="middle" dominant-baseline="central">"#
    )
    .unwrap();
    for (i, label) in labels.iter().enumerate() {
        if label.is_empty() {
            continue;
        }
        let (x, y) = points[i];
        let x = x + shift[i] * fs;
        let fill = if let Some(c) = &label_colors[i] {
            c.as_str()
        } else if o.atom_colors {
            color(its.atoms[i].primary_state().atomic_number)
        } else {
            "#243247"
        };
        let role_attr = match its.atoms[i].role {
            ItsAtomRole::Context => "context",
            ItsAtomRole::Modified => "modified",
            ItsAtomRole::Created => "created",
            ItsAtomRole::Destroyed => "destroyed",
        };
        write!(
            svg,
            r#"<text data-atom="{i}" data-its-role="{role_attr}" x="{x:.2}" y="{y:.2}" fill="{fill}">{label}</text>"#
        )
        .unwrap();
    }
    svg.push_str("</g>");

    // 5. Optional atom-map notes
    if show_maps {
        let mut h = Highlights::default();
        for (i, atom) in its.atoms.iter().enumerate() {
            if visible[i]
                && let Some(m) = atom.map_index
            {
                h.atom_notes.push((i, m.to_string()));
            }
        }
        note_layer(
            &mut svg,
            &layout_mol,
            &h,
            &visible,
            &points,
            &labels,
            &label_widths,
            fs,
        );
    }

    // 6. Optional compact legend
    if show_legend {
        let ly = height - 11.0;
        let items = [
            ("unchanged", "#243247", ""),
            ("formed / +order", formed_hex.as_str(), "5 3"),
            ("broken / −order", broken_hex.as_str(), "2.5 2.5"),
        ];
        let item_widths: Vec<f64> = items
            .iter()
            .map(|(text, _, _)| 23.0 + text.chars().count() as f64 * 6.0)
            .collect();
        let gap = 16.0f64;
        let total_w: f64 = item_widths.iter().sum::<f64>() + gap * (items.len() - 1) as f64;
        let mut lx = ((width - total_w) * 0.5).max(10.0);
        svg.push_str(r##"<g data-its-legend="true" font-family="Arial, Helvetica, sans-serif" font-size="11" fill="#5b6474">"##);
        for ((text, stroke_col, dash), item_w) in items.iter().zip(&item_widths) {
            let dash_attr = if dash.is_empty() {
                String::new()
            } else {
                format!(r#" stroke-dasharray="{dash}""#)
            };
            write!(
                svg,
                r#"<path d="M {lx:.1} {ly:.1} L {:.1} {ly:.1}" stroke="{stroke_col}" stroke-width="2" stroke-linecap="round"{dash_attr}/><text x="{:.1}" y="{:.1}">{text}</text>"#,
                lx + 18.0,
                lx + 23.0,
                ly + 3.5
            )
            .unwrap();
            lx += item_w + gap;
        }
        svg.push_str("</g>");
    }

    svg.push_str("</svg>");
    svg
}

/// The point one bond length from `centre` in the middle of the widest gap
/// between the directions to `others`.
fn beside(centre: (f64, f64), others: impl Iterator<Item = (f64, f64)>) -> (f64, f64) {
    let mut angles: Vec<f64> = others
        .map(|(x, y)| (y - centre.1).atan2_portable(x - centre.0))
        .collect();
    angles.sort_by(f64::total_cmp);
    let after = |i: usize| match angles.get(i + 1) {
        Some(&next) => next,
        None => angles[0] + std::f64::consts::TAU,
    };
    let direction = (0..angles.len())
        .map(|i| (after(i) - angles[i], (after(i) + angles[i]) / 2.0))
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or(0.0, |(_, middle)| middle);
    (
        centre.0 + direction.cos_portable(),
        centre.1 + direction.sin_portable(),
    )
}

#[allow(clippy::too_many_arguments)]
fn draw_plain_bond(
    svg: &mut String,
    a: (f64, f64),
    c: (f64, f64),
    ux: f64,
    uy: f64,
    gap: f64,
    in_ring: bool,
    side: f64,
    order: BondOrder,
    extra: &str,
) {
    let offsets: &[f64] = match order {
        BondOrder::Double if in_ring => &[0.0],
        BondOrder::Double => &[-0.5, 0.5],
        BondOrder::Triple => &[-1.0, 0.0, 1.0],
        BondOrder::Quadruple => &[-1.5, -0.5, 0.5, 1.5],
        _ => &[0.0],
    };
    let dative_extra = if extra.is_empty() && order.is_dative() {
        r#" stroke-dasharray="3 3""#
    } else {
        extra
    };
    for &off in offsets {
        line(
            svg,
            (a.0 - uy * gap * off, a.1 + ux * gap * off),
            (c.0 - uy * gap * off, c.1 + ux * gap * off),
            dative_extra,
        );
    }
    if (order == BondOrder::Double && in_ring) || order == BondOrder::Aromatic {
        let second_extra = if !extra.is_empty() {
            extra
        } else if order == BondOrder::Aromatic {
            r#" stroke-dasharray="2.5 3""#
        } else {
            ""
        };
        line(
            svg,
            (
                a.0 + ux * gap - uy * gap * side,
                a.1 + uy * gap + ux * gap * side,
            ),
            (
                c.0 - ux * gap - uy * gap * side,
                c.1 - uy * gap + ux * gap * side,
            ),
            second_extra,
        );
    }
}

// ============================================================================
// Reaction scheme (L -> R) renderer
// ============================================================================

struct SchemeItem {
    mol: MolecularGraph,
    highlights: Highlights,
    /// When true, show terminal carbons explicitly (for small SMARTS rule sides).
    is_rule_side: bool,
}

fn render_rule_scheme(rxn: &ReactionSmarts, options: &ReactionDrawOptions) -> String {
    if [rxn.reactant_pattern(), rxn.product_pattern()]
        .into_iter()
        .any(exceeds_bond_capacity)
    {
        return message_svg(
            options.draw.width.max(1),
            options.draw.height.max(1),
            options.title.as_deref().unwrap_or("Reaction rule"),
            &format!("Not drawn: an atom has more than {BOND_CAPACITY} neighbours"),
            "scheme",
        );
    }
    let its = ItsGraph::from_reaction_smarts(rxn);
    let show_maps = options.show_atom_maps.unwrap_or(true);

    // Map each map_index to its ITS atom role, and each bond pair (m1, m2) to its ITS change.
    let mut atom_role: HashMap<usize, ItsAtomRole> = HashMap::new();
    for a in &its.atoms {
        if let Some(m) = a.map_index {
            atom_role.insert(m, a.role);
        }
    }
    let mut bond_change: HashMap<(usize, usize), ItsBondChange> = HashMap::new();
    for b in &its.bonds {
        if let (Some(m1), Some(m2)) = (its.atoms[b.u].map_index, its.atoms[b.v].map_index) {
            bond_change.insert((m1.min(m2), m1.max(m2)), b.change);
        }
    }

    let r_items = pattern_to_scheme_items(
        rxn.reactant_pattern(),
        rxn.reactant_map_indices(),
        true,
        show_maps,
        options,
        &atom_role,
        &bond_change,
    );
    let p_items = pattern_to_scheme_items(
        rxn.product_pattern(),
        rxn.product_map_indices(),
        false,
        show_maps,
        options,
        &atom_role,
        &bond_change,
    );

    render_scheme_items(&r_items, &p_items, options)
}

fn render_concrete_scheme<M: Molecule>(
    reactants: &[&M],
    products: &[&M],
    options: &ReactionDrawOptions,
) -> String {
    let show_maps = options.show_atom_maps.unwrap_or(false);
    let has_maps = reactants.iter().any(|m| {
        m.atom_classes()
            .as_ref()
            .is_some_and(|c| c.iter().any(|&v| v > 0))
    }) && products.iter().any(|m| {
        m.atom_classes()
            .as_ref()
            .is_some_and(|c| c.iter().any(|&v| v > 0))
    });

    let mut atom_role: HashMap<usize, ItsAtomRole> = HashMap::new();
    let mut bond_change: HashMap<(usize, usize), ItsBondChange> = HashMap::new();
    if has_maps && options.highlight_reaction_center {
        let its = ItsGraph::from_mapped_molecules(reactants, products);
        for a in &its.atoms {
            if let Some(m) = a.map_index {
                atom_role.insert(m, a.role);
            }
        }
        for b in &its.bonds {
            if let (Some(m1), Some(m2)) = (its.atoms[b.u].map_index, its.atoms[b.v].map_index) {
                bond_change.insert((m1.min(m2), m1.max(m2)), b.change);
            }
        }
    }

    let build = |mols: &[&M], is_reactant: bool| -> Vec<SchemeItem> {
        mols.iter()
            .map(|m| {
                let g = clone_to_molecular_graph(*m);
                let h = concrete_highlights(
                    &g,
                    is_reactant,
                    show_maps,
                    has_maps && options.highlight_reaction_center,
                    options,
                    &atom_role,
                    &bond_change,
                );
                SchemeItem {
                    mol: g,
                    highlights: h,
                    is_rule_side: false,
                }
            })
            .collect()
    };

    let r_items = build(reactants, true);
    let p_items = build(products, false);
    render_scheme_items(&r_items, &p_items, options)
}

/// `m` as a [`MolecularGraph`]. Bond lists are copied in order, because
/// chirality classes are relative to it.
fn clone_to_molecular_graph<M: Molecule>(m: &M) -> MolecularGraph {
    MolecularGraph::from_parts(
        m.atomic_numbers().to_vec(),
        m.atom_classes().clone(),
        m.charges().to_vec(),
        m.chiral_classes().map(<[_]>::to_vec),
        m.isotopes().cloned(),
        None,
        m.radical_states().to_vec(),
        m.atom_bonds().clone(),
    )
}

fn components(m: &MolecularGraph) -> Vec<MolecularGraph> {
    if m.is_empty() {
        return Vec::new();
    }
    m.split_components().unwrap_or_else(|_| vec![m.clone()])
}

fn concrete_highlights(
    mol: &MolecularGraph,
    is_reactant: bool,
    show_maps: bool,
    highlight_center: bool,
    options: &ReactionDrawOptions,
    atom_role: &HashMap<usize, ItsAtomRole>,
    bond_change: &HashMap<(usize, usize), ItsBondChange>,
) -> Highlights {
    let mut h = Highlights {
        bonds: Some(Vec::new()),
        ..Default::default()
    };
    let classes = mol.atom_classes().as_deref();
    if show_maps && let Some(classes) = classes {
        for (i, &c) in classes.iter().enumerate() {
            if c > 0 {
                h.atom_notes.push((i, c.to_string()));
            }
        }
    }
    if !highlight_center {
        return h;
    }
    let Some(classes) = classes else {
        return h;
    };
    let formed_tint = soft_tint(options.formed_color);
    let broken_tint = soft_tint(options.broken_color);
    let mod_tint = soft_tint(options.modified_color);
    let mut bonds_hl = Vec::new();
    for i in 0..mol.len() {
        let m1 = classes[i];
        if m1 == 0 {
            continue;
        }
        if let Some(&role) = atom_role.get(&m1) {
            match role {
                ItsAtomRole::Modified => h.atoms.push((i, mod_tint)),
                ItsAtomRole::Destroyed if is_reactant => h.atoms.push((i, broken_tint)),
                ItsAtomRole::Created if !is_reactant => h.atoms.push((i, formed_tint)),
                _ => {}
            }
        }
        for b in &mol.atom_bonds()[i] {
            let j = b.target();
            if j <= i {
                continue;
            }
            let m2 = classes[j];
            if m2 == 0 {
                continue;
            }
            if let Some(&chg) = bond_change.get(&(m1.min(m2), m1.max(m2))) {
                match chg {
                    ItsBondChange::Broken(_) if is_reactant => bonds_hl.push(((i, j), broken_tint)),
                    ItsBondChange::Formed(_) if !is_reactant => {
                        bonds_hl.push(((i, j), formed_tint))
                    }
                    ItsBondChange::Changed { .. } => bonds_hl.push(((i, j), mod_tint)),
                    _ => {}
                }
            }
        }
    }
    h.bonds = Some(bonds_hl);
    h
}

#[allow(clippy::too_many_arguments)]
fn pattern_to_scheme_items(
    pattern: &CxSMARTSPattern,
    map_indices: &[usize],
    is_reactant: bool,
    show_maps: bool,
    options: &ReactionDrawOptions,
    atom_role: &HashMap<usize, ItsAtomRole>,
    bond_change: &HashMap<(usize, usize), ItsBondChange>,
) -> Vec<SchemeItem> {
    let n = pattern.atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let aromatic: Vec<bool> = pattern.atoms.iter().map(is_aromatic_expr).collect();

    // Split connected components in pattern order.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &(a, b, _) in &pattern.bonds {
        adj[a].push(b);
        adj[b].push(a);
    }
    let mut visited = vec![false; n];
    let mut comps = Vec::new();
    for start in 0..n {
        if visited[start] {
            continue;
        }
        let mut stack = vec![start];
        visited[start] = true;
        let mut comp = Vec::new();
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }

    let formed_tint = soft_tint(options.formed_color);
    let broken_tint = soft_tint(options.broken_color);
    let mod_tint = soft_tint(options.modified_color);

    let mut items = Vec::with_capacity(comps.len());
    for comp in comps {
        let mut remap = vec![usize::MAX; n];
        let mut mol = MolecularGraph::default();
        let mut h = Highlights {
            bonds: Some(Vec::new()),
            ..Default::default()
        };
        let mut bonds_hl = Vec::new();

        for (local_i, &pat_i) in comp.iter().enumerate() {
            remap[pat_i] = local_i;
            let st = atom_state_from_expr(&pattern.atoms[pat_i]);
            let mut a = Atom::new(st.atomic_number);
            a.charge = st.charge;
            a.isotope = st.isotope;
            a.atom_class = Some(map_indices[pat_i]);
            mol.add_atom(a);

            // Build explicit label when needed (query wildcards, explicit H
            // counts, or terminal carbons in a rule template).
            let deg = adj[pat_i].len();
            if let Some(q) = &st.query_label {
                let mut text = q.clone();
                if let Some(hc) = st.query_hydrogens
                    && hc > 0
                {
                    text.push('H');
                    if hc > 1 {
                        write!(text, "<sub>{hc}</sub>").unwrap();
                    }
                }
                if st.charge != 0 {
                    write!(text, "<sup>{}</sup>", format_charge(st.charge)).unwrap();
                }
                h.atom_labels.push((local_i, text));
            } else if st.query_hydrogens.is_some() || (st.atomic_number == 6 && deg <= 1) {
                let sym = st.atomic_number.atomic_symbol().unwrap_or("*");
                let mut text = String::new();
                if let Some(iso) = st.isotope {
                    write!(text, "<sup>{iso}</sup>").unwrap();
                }
                text.push_str(sym);
                if let Some(hc) = st.query_hydrogens
                    && hc > 0
                    && st.atomic_number != 1
                {
                    text.push('H');
                    if hc > 1 {
                        write!(text, "<sub>{hc}</sub>").unwrap();
                    }
                }
                if st.charge != 0 {
                    write!(text, "<sup>{}</sup>", format_charge(st.charge)).unwrap();
                }
                h.atom_labels.push((local_i, text));
            }

            let m = map_indices[pat_i];
            if show_maps {
                h.atom_notes.push((local_i, m.to_string()));
            }
            if options.highlight_reaction_center
                && let Some(&role) = atom_role.get(&m)
            {
                match role {
                    ItsAtomRole::Modified => h.atoms.push((local_i, mod_tint)),
                    ItsAtomRole::Destroyed if is_reactant => h.atoms.push((local_i, broken_tint)),
                    ItsAtomRole::Created if !is_reactant => h.atoms.push((local_i, formed_tint)),
                    _ => {}
                }
            }
        }

        for (a, b, expr) in &pattern.bonds {
            let (la, lb) = (remap[*a], remap[*b]);
            if la == usize::MAX || lb == usize::MAX {
                continue;
            }
            let order = display_bond_order(expr, aromatic[*a] && aromatic[*b]);
            mol.add_bond(la, lb, order);

            if options.highlight_reaction_center {
                let (m1, m2) = (map_indices[*a], map_indices[*b]);
                if let Some(&chg) = bond_change.get(&(m1.min(m2), m1.max(m2))) {
                    match chg {
                        ItsBondChange::Broken(_) if is_reactant => {
                            bonds_hl.push(((la, lb), broken_tint))
                        }
                        ItsBondChange::Formed(_) if !is_reactant => {
                            bonds_hl.push(((la, lb), formed_tint))
                        }
                        ItsBondChange::Changed { .. } => bonds_hl.push(((la, lb), mod_tint)),
                        _ => {}
                    }
                }
            }
        }

        h.bonds = Some(bonds_hl);
        items.push(SchemeItem {
            mol,
            highlights: h,
            is_rule_side: true,
        });
    }
    items
}

struct PreparedComponent {
    points: Vec<(f64, f64)>,
    rings: Vec<Vec<usize>>,
    visible: Vec<bool>,
    folded: Vec<bool>,
    labels: Vec<String>,
    label_widths: Vec<f64>,
    shift: Vec<f64>,
    clip_widths: Vec<f64>,
    min: (f64, f64),
    max: (f64, f64),
    /// Natural width/height in bond units (including minimal label clearance).
    span_w: f64,
    span_h: f64,
}

fn prepare_component(item: &SchemeItem, o: &DrawOptions) -> PreparedComponent {
    let m = &item.mol;
    let h = &item.highlights;
    let mut visible = visibility(m);
    if item.is_rule_side {
        // Explicit hydrogens written inside a rule template (e.g. DPO/GML) stay visible.
        visible.fill(true);
    }
    let (p, rings) = layout::depiction_with_visibility(m, o.cleanup, &visible);
    let folded = vec![false; m.len()];

    let mut labels = vec![String::new(); m.len()];
    let mut label_widths = vec![0.0; m.len()];
    for i in 0..m.len() {
        if !visible[i] {
            continue;
        }
        if let Some((_, text)) = h
            .atom_labels
            .iter()
            .rev()
            .find(|(j, t)| *j == i && !t.is_empty())
        {
            labels[i] = label_markup(text);
            let plain = text
                .replace("<sub>", "")
                .replace("</sub>", "")
                .replace("<sup>", "")
                .replace("</sup>", "");
            label_widths[i] = plain.chars().count() as f64 * 0.62;
            continue;
        }
        let isotope = m.get_isotope(i);
        let charge = m.charges()[i];
        let h_count = m.atom_bonds()[i]
            .iter()
            .filter(|b| !visible[b.target()])
            .count();
        let isolated = m.atom_bonds()[i].iter().all(|b| !visible[b.target()]);
        if m.atomic_numbers()[i] == 6
            && isotope.is_none()
            && charge == 0
            && m.radical_states()[i] == 0
            && !isolated
        {
            continue;
        }
        label_widths[i] = m.get_atomic_symbol(i).unwrap_or("*").len() as f64 * 0.62
            + isotope.map_or(0.0, |v| v.to_string().len() as f64 * 0.43)
            + if h_count > 0 {
                0.62 + if h_count > 1 { 0.43 } else { 0.0 }
            } else {
                0.0
            }
            + if charge != 0 {
                0.43 + if charge.unsigned_abs() > 1 { 0.43 } else { 0.0 }
            } else {
                0.0
            }
            + if m.radical_states()[i] > 0 { 0.43 } else { 0.0 };
        let label = &mut labels[i];
        if let Some(mass) = isotope {
            write!(
                label,
                r#"<tspan baseline-shift="super" font-size="70%">{mass}</tspan>"#
            )
            .unwrap();
        }
        label.push_str(m.get_atomic_symbol(i).unwrap_or("*"));
        if h_count > 0 {
            label.push('H');
            if h_count > 1 {
                write!(
                    label,
                    r#"<tspan baseline-shift="sub" font-size="70%">{h_count}</tspan>"#
                )
                .unwrap();
            }
        }
        if charge != 0 {
            label.push_str(r#"<tspan baseline-shift="super" font-size="70%">"#);
            if charge.unsigned_abs() > 1 {
                write!(label, "{}", charge.unsigned_abs()).unwrap();
            }
            label.push_str(if charge > 0 { "+" } else { "−" });
            label.push_str("</tspan>");
        }
        if m.radical_states()[i] > 0 {
            label.push_str(r#"<tspan baseline-shift="super" font-size="70%">•</tspan>"#);
        }
    }

    let shift = vec![0.0f64; m.len()];
    let clip_widths = label_widths.clone();

    let mut min = (f64::INFINITY, f64::INFINITY);
    let mut max = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (i, &(x, y)) in p.iter().enumerate() {
        if visible[i] {
            min.0 = min.0.min(x);
            min.1 = min.1.min(y);
            max.0 = max.0.max(x);
            max.1 = max.1.max(y);
        }
    }
    if !min.0.is_finite() {
        min = (0.0, 0.0);
        max = (0.0, 0.0);
    }
    // Add 1.2 bond units of margin around each component for atom labels & notes.
    let span_w = (max.0 - min.0) + 1.2;
    let span_h = (max.1 - min.1) + 1.2;

    PreparedComponent {
        points: p,
        rings,
        visible,
        folded,
        labels,
        label_widths,
        shift,
        clip_widths,
        min,
        max,
        span_w,
        span_h,
    }
}

fn render_scheme_items(
    reactants: &[SchemeItem],
    products: &[SchemeItem],
    options: &ReactionDrawOptions,
) -> String {
    let o = &options.draw;
    let width = o.width.max(1) as f64;
    let height = o.height.max(1) as f64;
    let bond_len = positive(o.bond_length, 36.0);
    let font = positive(o.font_size, 16.0);
    let stroke = positive(o.stroke_width, 1.8);
    let padding = if o.padding.is_finite() {
        o.padding.max(0.0)
    } else {
        24.0
    };
    let header_h = if options.title.is_some() { 26.0 } else { 0.0 };
    let body_y0 = header_h;
    let body_h = (height - header_h).max(20.0);
    let cy = body_y0 + body_h / 2.0;

    let r_prep: Vec<PreparedComponent> = reactants
        .iter()
        .map(|it| prepare_component(it, o))
        .collect();
    let p_prep: Vec<PreparedComponent> =
        products.iter().map(|it| prepare_component(it, o)).collect();

    // Fixed pixel budgets for `+` separators and the reaction arrow.
    let plus_gap_px = 34.0f64;
    let arrow_gap_px = 84.0f64;
    let empty_slot_units = 1.4f64;

    let r_units: f64 = if r_prep.is_empty() {
        empty_slot_units
    } else {
        r_prep.iter().map(|c| c.span_w).sum()
    };
    let p_units: f64 = if p_prep.is_empty() {
        empty_slot_units
    } else {
        p_prep.iter().map(|c| c.span_w).sum()
    };
    let total_units_w = (r_units + p_units).max(1.0);
    let max_units_h = r_prep
        .iter()
        .chain(&p_prep)
        .map(|c| c.span_h)
        .fold(1.0f64, f64::max);

    let plus_count = reactants.len().saturating_sub(1) + products.len().saturating_sub(1);
    let fixed_px = arrow_gap_px + plus_count as f64 * plus_gap_px + 2.0 * padding;
    let avail_w = (width - fixed_px).max(40.0);
    let avail_h = (body_h - 2.0 * padding.min(body_h * 0.25)).max(24.0);

    let scale = bond_len
        .min(avail_w / total_units_w)
        .min(avail_h / max_units_h);
    let text_scale = (scale / bond_len).min(1.0);
    let fs = font * text_scale;
    let sw = stroke * text_scale;

    let content_w = total_units_w * scale + arrow_gap_px + plus_count as f64 * plus_gap_px;
    let mut cursor_x = ((width - content_w) * 0.5).max(padding * 0.5);

    let title_attr = options.title.as_deref().unwrap_or("Reaction scheme");
    let mut svg = String::with_capacity((reactants.len() + products.len()) * 1024 + 512);
    write!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="{}" data-reaction-mode="scheme"><title>{}</title>"#,
        escape(title_attr),
        escape(title_attr)
    )
    .unwrap();

    if let Some(title) = &options.title {
        write!(
            svg,
            r##"<text x="12" y="19" font-family="Arial, Helvetica, sans-serif" font-size="14" font-weight="600" fill="#243247">{}</text>"##,
            escape(title)
        )
        .unwrap();
    }

    // Reactants
    svg.push_str(r#"<g data-reaction-side="reactants">"#);
    if r_prep.is_empty() {
        let cx = cursor_x + empty_slot_units * scale * 0.5;
        write!(
            svg,
            r##"<text x="{cx:.2}" y="{cy:.2}" font-family="Arial, Helvetica, sans-serif" font-size="{:.2}" fill="#5b6474" text-anchor="middle" dominant-baseline="central">∅</text>"##,
            (fs * 1.3).max(14.0)
        )
        .unwrap();
        cursor_x += empty_slot_units * scale;
    } else {
        for (idx, (item, prep)) in reactants.iter().zip(&r_prep).enumerate() {
            if idx > 0 {
                let px = cursor_x + plus_gap_px * 0.5;
                write!(
                    svg,
                    r##"<text x="{px:.2}" y="{cy:.2}" font-family="Arial, Helvetica, sans-serif" font-size="{:.2}" fill="#243247" text-anchor="middle" dominant-baseline="central">+</text>"##,
                    (fs * 1.15).max(13.0)
                )
                .unwrap();
                cursor_x += plus_gap_px;
            }
            let slot_w = prep.span_w * scale;
            draw_prepared_component(
                &mut svg,
                item,
                prep,
                cursor_x + slot_w * 0.5,
                cy,
                scale,
                fs,
                sw,
                o,
            );
            cursor_x += slot_w;
        }
    }
    svg.push_str("</g>");

    // Arrow
    let ax1 = cursor_x + 14.0;
    let ax2 = cursor_x + arrow_gap_px - 14.0;
    let head = 7.0f64.min((ax2 - ax1) * 0.25);
    write!(
        svg,
        r##"<g data-reaction-arrow="true" fill="none" stroke="#243247" stroke-width="{:.2}" stroke-linecap="round" stroke-linejoin="round"><path d="M {ax1:.2} {cy:.2} L {ax2:.2} {cy:.2} M {:.2} {:.2} L {ax2:.2} {cy:.2} L {:.2} {:.2}"/></g>"##,
        (sw * 1.1).max(1.4),
        ax2 - head,
        cy - head * 0.75,
        ax2 - head,
        cy + head * 0.75
    )
    .unwrap();
    cursor_x += arrow_gap_px;

    // Products
    svg.push_str(r#"<g data-reaction-side="products">"#);
    if p_prep.is_empty() {
        let cx = cursor_x + empty_slot_units * scale * 0.5;
        write!(
            svg,
            r##"<text x="{cx:.2}" y="{cy:.2}" font-family="Arial, Helvetica, sans-serif" font-size="{:.2}" fill="#5b6474" text-anchor="middle" dominant-baseline="central">∅</text>"##,
            (fs * 1.3).max(14.0)
        )
        .unwrap();
    } else {
        for (idx, (item, prep)) in products.iter().zip(&p_prep).enumerate() {
            if idx > 0 {
                let px = cursor_x + plus_gap_px * 0.5;
                write!(
                    svg,
                    r##"<text x="{px:.2}" y="{cy:.2}" font-family="Arial, Helvetica, sans-serif" font-size="{:.2}" fill="#243247" text-anchor="middle" dominant-baseline="central">+</text>"##,
                    (fs * 1.15).max(13.0)
                )
                .unwrap();
                cursor_x += plus_gap_px;
            }
            let slot_w = prep.span_w * scale;
            draw_prepared_component(
                &mut svg,
                item,
                prep,
                cursor_x + slot_w * 0.5,
                cy,
                scale,
                fs,
                sw,
                o,
            );
            cursor_x += slot_w;
        }
    }
    svg.push_str("</g></svg>");
    svg
}

#[allow(clippy::too_many_arguments)]
fn draw_prepared_component(
    svg: &mut String,
    item: &SchemeItem,
    prep: &PreparedComponent,
    cx: f64,
    cy: f64,
    scale: f64,
    fs: f64,
    sw: f64,
    o: &DrawOptions,
) {
    let m = &item.mol;
    let h = &item.highlights;
    let mid_x = (prep.min.0 + prep.max.0) * 0.5;
    let mid_y = (prep.min.1 + prep.max.1) * 0.5;
    let points: Vec<(f64, f64)> = prep
        .points
        .iter()
        .map(|&(x, y)| (cx + (x - mid_x) * scale, cy + (y - mid_y) * scale))
        .collect();

    let avoid = vec![false; m.len()];
    let wedges: FxHashMap<_, _> = stereo::wedges_avoiding(m, &points, &prep.folded, &avoid)
        .into_iter()
        .map(|w| ((w.center.min(w.target), w.center.max(w.target)), w))
        .collect();
    let aromatic_rings: Vec<_> = prep
        .rings
        .iter()
        .filter(|r| {
            (0..r.len()).all(|k| {
                m.atom_bonds()[r[k]].iter().any(|b| {
                    b.target() == r[(k + 1) % r.len()] && b.bond_order() == BondOrder::Aromatic
                })
            })
        })
        .collect();
    let aromatic_edges: FxHashSet<_> = aromatic_rings
        .iter()
        .flat_map(|r| {
            (0..r.len()).map(|k| {
                let (a, b) = (r[k], r[(k + 1) % r.len()]);
                (a.min(b), a.max(b))
            })
        })
        .collect();

    svg.push_str("<g>");
    highlight_layer(svg, m, h, &prep.visible, &points, scale);
    write!(
        svg,
        r##"<g fill="none" stroke="#243247" stroke-width="{sw:.2}" stroke-linecap="round" stroke-linejoin="round">"##
    )
    .unwrap();
    for i in 0..m.len() {
        if !prep.visible[i] {
            continue;
        }
        for b in &m.atom_bonds()[i] {
            let j = b.target();
            if j <= i || !prep.visible[j] {
                continue;
            }
            let (x, y) = points[i];
            let (xx, yy) = points[j];
            let length = (xx - x).hypot_portable(yy - y);
            if length < 1e-8 {
                continue;
            }
            let (ux, uy) = ((xx - x) / length, (yy - y) / length);
            let clip = |k: usize| {
                if prep.labels[k].is_empty() {
                    0.0
                } else {
                    ((fs * prep.clip_widths[k] * 0.5 + fs * 0.18) / ux.abs().max(1e-9))
                        .min(fs * 0.68 / uy.abs().max(1e-9))
                        .min(length * 0.42)
                }
            };
            let (a, c) = (
                (x + ux * clip(i), y + uy * clip(i)),
                (xx - ux * clip(j), yy - uy * clip(j)),
            );
            let gap = scale * 0.13;
            let ring = prep.rings.iter().find(|r| {
                r.windows(2)
                    .any(|w| (w[0] == i && w[1] == j) || (w[0] == j && w[1] == i))
                    || (r.first() == Some(&i) && r.last() == Some(&j))
                    || (r.first() == Some(&j) && r.last() == Some(&i))
            });
            let side = ring.map_or(1.0, |r| {
                let center = r.iter().fold((0.0, 0.0), |(rx, ry), &k| {
                    (
                        rx + points[k].0 / r.len() as f64,
                        ry + points[k].1 / r.len() as f64,
                    )
                });
                if -uy * (center.0 - x) + ux * (center.1 - y) < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            });

            write!(svg, r#"<g data-bond="{i}-{j}">"#).unwrap();
            if let Some(wedge) = wedges.get(&(i, j)) {
                let (tip, end) = if wedge.center == i { (a, c) } else { (c, a) };
                let d = (end.0 - tip.0, end.1 - tip.1);
                let len = d.0.hypot_portable(d.1).max(1e-8);
                let normal = (-d.1 / len * scale * 0.105, d.0 / len * scale * 0.105);
                if wedge.solid {
                    write!(
                        svg,
                        r##"<path d="M {:.2} {:.2} L {:.2} {:.2} L {:.2} {:.2} Z" fill="#243247" stroke="none"/>"##,
                        tip.0,
                        tip.1,
                        end.0 + normal.0,
                        end.1 + normal.1,
                        end.0 - normal.0,
                        end.1 - normal.1
                    )
                    .unwrap();
                } else {
                    for k in 1..=7 {
                        let t = k as f64 / 7.0;
                        let q = (tip.0 + d.0 * t, tip.1 + d.1 * t);
                        line(
                            svg,
                            (q.0 - normal.0 * t, q.1 - normal.1 * t),
                            (q.0 + normal.0 * t, q.1 + normal.1 * t),
                            "",
                        );
                    }
                }
                svg.push_str("</g>");
                continue;
            }

            let order = if b.bond_order() == BondOrder::Aromatic && aromatic_edges.contains(&(i, j))
            {
                BondOrder::Single
            } else {
                b.bond_order()
            };
            draw_plain_bond(svg, a, c, ux, uy, gap, ring.is_some(), side, order, "");
            svg.push_str("</g>");
        }
    }
    for ring in aromatic_rings {
        let center = ring.iter().fold((0.0, 0.0), |(rx, ry), &i| {
            (
                rx + points[i].0 / ring.len() as f64,
                ry + points[i].1 / ring.len() as f64,
            )
        });
        let mut inner = Vec::with_capacity(ring.len());
        let inset = if ring.iter().any(|&i| !prep.labels[i].is_empty()) {
            (scale * 0.13).max(fs * 0.65)
        } else {
            scale * 0.13
        };
        for k in 0..ring.len() {
            let v = points[ring[k]];
            let prev = points[ring[(k + ring.len() - 1) % ring.len()]];
            let next = points[ring[(k + 1) % ring.len()]];
            let inward = |a: (f64, f64), b: (f64, f64)| {
                let d = (b.0 - a.0, b.1 - a.1);
                let len = d.0.hypot_portable(d.1).max(1e-8);
                let mut n = (-d.1 / len, d.0 / len);
                if n.0 * (center.0 - a.0) + n.1 * (center.1 - a.1) < 0.0 {
                    n = (-n.0, -n.1);
                }
                n
            };
            let n1 = inward(prev, v);
            let n2 = inward(v, next);
            let denominator = (1.0 + n1.0 * n2.0 + n1.1 * n2.1).max(0.1);
            inner.push((
                v.0 + inset * (n1.0 + n2.0) / denominator,
                v.1 + inset * (n1.1 + n2.1) / denominator,
            ));
        }
        let perimeter = (0..inner.len())
            .map(|k| {
                let a = inner[k];
                let b = inner[(k + 1) % inner.len()];
                (a.0 - b.0).hypot_portable(a.1 - b.1)
            })
            .sum::<f64>();
        let dash = perimeter / (perimeter / (scale * 0.14)).round().max(1.0) / 2.0;
        write!(
            svg,
            r#"<path data-aromatic-ring="true" stroke-dasharray="{dash:.3} {dash:.3}" d=""#
        )
        .unwrap();
        for (k, &(x, y)) in inner.iter().enumerate() {
            write!(svg, "{} {x:.2} {y:.2} ", if k == 0 { "M" } else { "L" }).unwrap();
        }
        svg.push_str(r#"Z"/>"#);
    }
    write!(
        svg,
        r#"</g><g font-family="Arial, Helvetica, sans-serif" font-size="{fs:.2}" font-weight="500" text-anchor="middle" dominant-baseline="central">"#
    )
    .unwrap();
    for (i, label) in prep.labels.iter().enumerate() {
        if label.is_empty() {
            continue;
        }
        let (x, y) = points[i];
        let x = x + prep.shift[i] * fs;
        let fill = if o.atom_colors {
            color(m.atomic_numbers()[i])
        } else {
            "#243247"
        };
        write!(
            svg,
            r#"<text data-atom="{i}" x="{x:.2}" y="{y:.2}" fill="{fill}">{label}</text>"#
        )
        .unwrap();
    }
    svg.push_str("</g>");
    note_layer(
        svg,
        m,
        h,
        &prep.visible,
        &points,
        &prep.labels,
        &prep.label_widths,
        fs,
    );
    svg.push_str("</g>");
}
