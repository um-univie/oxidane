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
    DrawOptions, Highlights, Rgb, color, escape, fold_stereo_hydrogens, highlight_layer,
    label_markup, layout, line, note_layer, positive, stereo, visibility,
};
use crate::atom::{Atom, BOND_CAPACITY};
use crate::io::{AtomExpression, BondExpression, CxSMARTSPattern, LogicalOperator};
use crate::molecule::base::{Molecule, MoleculeCore};
use crate::molecule::bond::BondOrder;
use crate::molecule::chirality::{
    ChiralClass, cis_trans_partner, cis_trans_substituents, tetrahedral_tag_for_order,
};
use crate::molecule::molecular_graph::MolecularGraph;
use crate::molecule::reaction::{
    ReactionSmarts, Semantics, charge_of, element_of, isotope_of, product_order, simple_order,
};
use crate::portable_math::PortableMath;

/// Stroke of a bond whose order a rule leaves open: round dots.
const ANY_ORDER_STROKE: &str = r#" stroke-dasharray="0.1 4""#;
/// Height kept free for the title and for the legend, in pixels.
const TITLE_HEIGHT: f64 = 26.0;
const LEGEND_HEIGHT: f64 = 24.0;
/// Horizontal room a label character takes, as a fraction of the font size.
const CHARACTER_WIDTH: f64 = 0.62;

/// How a reaction is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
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
    /// element coloring, optional 2D cleanup). `coordinates` and
    /// `avoid_wedge_targets` name the atoms of one molecule and are not used
    /// here; `fold_stereo_hydrogens` applies to the molecules of a scheme.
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
///
/// Compared are the element, charge, isotope, radical state and, between
/// molecules, the configuration. A changed hydrogen count alone is not a
/// change: it follows from the bonds and the charge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ItsAtomRole {
    /// Present on both sides and the same on both.
    Context,
    /// Present on both sides with a changed element, charge, isotope, radical
    /// state or configuration.
    Modified,
    /// Present only on the product side.
    Created,
    /// Present only on the reactant side.
    Destroyed,
}

/// What an ITS graph knows of a bond on one side of the reaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItsBondOrder {
    /// The bond has this order. A rule's unwritten bond counts as aromatic
    /// between two aromatic atoms and as single elsewhere.
    Known(BondOrder),
    /// A query bond of a rule that matches several orders, such as `~`.
    Any,
}

impl From<BondOrder> for ItsBondOrder {
    fn from(order: BondOrder) -> Self {
        Self::Known(order)
    }
}

impl ItsBondOrder {
    /// The order to lay the bond out with.
    fn layout_order(self) -> BondOrder {
        match self {
            Self::Known(order) => order,
            Self::Any => BondOrder::Single,
        }
    }

    fn symbol(self) -> &'static str {
        match self {
            Self::Known(BondOrder::Single | BondOrder::Up | BondOrder::Down) => "1",
            Self::Known(BondOrder::Double) => "2",
            Self::Known(BondOrder::Triple) => "3",
            Self::Known(BondOrder::Quadruple) => "4",
            Self::Known(BondOrder::Aromatic) => "ar",
            Self::Known(BondOrder::Coordinate | BondOrder::CoordinateIn) => "→",
            Self::Any => "~",
        }
    }
}

/// How a bond changes across the reaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ItsBondChange {
    Unchanged(ItsBondOrder),
    Formed(ItsBondOrder),
    Broken(ItsBondOrder),
    /// The rule sets the order. From [`ItsBondOrder::Any`] this is no change
    /// for a molecule whose bond already has it.
    Changed {
        from: ItsBondOrder,
        to: ItsBondOrder,
    },
}

impl ItsBondChange {
    pub fn is_changed(self) -> bool {
        !matches!(self, Self::Unchanged(_))
    }

    fn layout_order(self) -> BondOrder {
        match self {
            Self::Unchanged(o) | Self::Formed(o) | Self::Broken(o) => o.layout_order(),
            Self::Changed { from, to } => {
                let (from, to) = (from.layout_order(), to.layout_order());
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
        match self {
            Self::Unchanged(_) => None,
            Self::Formed(o) => Some(format!("0→{}", o.symbol())),
            Self::Broken(o) => Some(format!("{}→0", o.symbol())),
            Self::Changed { from, to } => Some(format!("{}→{}", from.symbol(), to.symbol())),
        }
    }
}

/// Atom state on one side (reactant or product) of an ITS vertex.
///
/// The product side of a rule shows what applying the rule leaves: a charge,
/// isotope or element the product template does not state is the reactant's.
/// Only the charge of an atom whose element an RDKit rule changes is not kept.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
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
#[non_exhaustive]
pub struct ItsAtom {
    pub map_index: Option<usize>,
    pub before: Option<ItsAtomState>,
    pub after: Option<ItsAtomState>,
    pub role: ItsAtomRole,
    /// The atom is a stereocentre or an end of a stereogenic double bond
    /// whose configuration is stated on both sides and differs. An atom with
    /// one exchanged neighbour is compared as if the new neighbour stood in
    /// the old one's place. Always false for rules.
    pub configuration_changed: bool,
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

/// One edge of an [`ItsGraph`]. A coordinate bond points from `u` to `v`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ItsBond {
    pub u: usize,
    pub v: usize,
    pub before: Option<ItsBondOrder>,
    pub after: Option<ItsBondOrder>,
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
                .map(|&i| product_state(before.as_ref(), &p_pat.atoms[i], rxn.semantics()));
            let role = classify_atom_role(before.as_ref(), after.as_ref());
            atoms.push(ItsAtom {
                map_index: Some(m),
                before,
                after,
                role,
                configuration_changed: false,
                keep_visible: true,
            });
        }

        // Collect bonds keyed by (u.min(v), u.max(v)) in vertex indices.
        let mut r_bonds: BTreeMap<(usize, usize), (&BondExpression, ItsBondOrder)> =
            BTreeMap::new();
        for (a, b, expr) in &r_pat.bonds {
            let ua = map_to_vertex[&r_maps[*a]];
            let ub = map_to_vertex[&r_maps[*b]];
            let order = display_bond_order(expr, r_aromatic[*a] && r_aromatic[*b]);
            let (u, v, ord) = orient_edge(ua, ub, order);
            r_bonds.insert((u, v), (expr, ord));
        }

        let mut p_bonds: BTreeMap<(usize, usize), (&BondExpression, ItsBondOrder)> =
            BTreeMap::new();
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
                (Some((re, ro)), Some((pe, _))) => {
                    let resolved_after = product_order(re, pe).map_or(ro, ItsBondOrder::Known);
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
                (None, Some((pe, po))) => {
                    // A new bond is single unless the template names an order.
                    let order = match simple_order(pe) {
                        Some(_) => po,
                        None => ItsBondOrder::Known(BondOrder::Single),
                    };
                    (None, Some(order), ItsBondChange::Formed(order))
                }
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
        let (tagged, user_maps) = tag_atoms(reactants);
        let refs: Vec<&MolecularGraph> = tagged.iter().collect();
        let outcomes = rxn.apply_to(&refs);
        let collapse_implicit_h = rxn.semantics() == Semantics::Rdkit;
        outcomes
            .into_iter()
            .map(|product| {
                let mut its =
                    Self::from_mapped_molecules_inner(&refs, &[&product], collapse_implicit_h);
                for atom in &mut its.atoms {
                    atom.map_index = atom.map_index.and_then(|tag| user_maps.get(&tag).copied());
                }
                its
            })
            .collect()
    }

    /// The order of the bond from vertex `u` to vertex `v` on one side, and
    /// how it changes.
    fn bond_between(
        &self,
        u: usize,
        v: usize,
        is_reactant: bool,
    ) -> Option<(ItsBondOrder, ItsBondChange)> {
        let bond = self
            .bonds
            .iter()
            .find(|b| (b.u, b.v) == (u.min(v), u.max(v)))?;
        let order = if is_reactant { bond.before } else { bond.after }?;
        Some((if u > v { reversed(order) } else { order }, bond.change))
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
                            configuration_changed: false,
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
                        configuration_changed: false,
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
                            configuration_changed: false,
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
                        configuration_changed: false,
                        keep_visible: false,
                    });
                    idx
                };
                verts.push(v);
            }
            p_vertex.push(verts);
        }
        for vertex in changed_configurations(reactants, &r_vertex, products, &p_vertex) {
            atoms[vertex].configuration_changed = true;
            atoms[vertex].role = ItsAtomRole::Modified;
        }

        let mut r_bonds: BTreeMap<(usize, usize), ItsBondOrder> = BTreeMap::new();
        for (mi, r) in reactants.iter().enumerate() {
            for i in 0..r.len() {
                for b in &r.atom_bonds()[i] {
                    let j = b.target();
                    if j <= i {
                        continue;
                    }
                    let (u, v, ord) =
                        orient_edge(r_vertex[mi][i], r_vertex[mi][j], b.bond_order().into());
                    r_bonds.insert((u, v), ord);
                }
            }
        }

        let mut p_bonds: BTreeMap<(usize, usize), ItsBondOrder> = BTreeMap::new();
        for (mi, p) in products.iter().enumerate() {
            for i in 0..p.len() {
                for b in &p.atom_bonds()[i] {
                    let j = b.target();
                    if j <= i {
                        continue;
                    }
                    let (u, v, ord) =
                        orient_edge(p_vertex[mi][i], p_vertex[mi][j], b.bond_order().into());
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
        ReactionDrawMode::Scheme => render_concrete_scheme(reactants, products, options, None),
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
            stack_outcomes(graphs.len(), options, "its", |outcome, options| {
                render_its(&graphs[outcome], options)
            })
        }
        ReactionDrawMode::Scheme => {
            // The tags pair the atoms of both sides for the highlighting.
            let (tagged, user_maps) = tag_atoms(reactants);
            let refs: Vec<&MolecularGraph> = tagged.iter().collect();
            let outcomes = rxn.apply_to(&refs);
            stack_outcomes(outcomes.len(), options, "scheme", |outcome, options| {
                let products = components(&outcomes[outcome]);
                let products: Vec<&MolecularGraph> = products.iter().collect();
                render_concrete_scheme(&refs, &products, options, Some(&user_maps))
            })
        }
    }
    .unwrap_or_else(|| {
        let mode = match options.mode {
            ReactionDrawMode::Its => "its",
            ReactionDrawMode::Scheme => "scheme",
        };
        empty_outcomes_svg(w, h, options.title.as_deref(), mode)
    })
}

/// Copies of `molecules` whose atoms all have their own atom class, and the
/// atom maps the caller gave them, by that class.
fn tag_atoms(molecules: &[&MolecularGraph]) -> (Vec<MolecularGraph>, HashMap<usize, usize>) {
    let mut user_maps = HashMap::new();
    let mut next = 1;
    let tagged = molecules
        .iter()
        .map(|&molecule| {
            let mut tagged = molecule.clone();
            let tags: Vec<usize> = (next..next + molecule.len()).collect();
            next += molecule.len();
            if let Some(classes) = molecule.atom_classes() {
                user_maps.extend(
                    tags.iter()
                        .copied()
                        .zip(classes.iter().copied())
                        .filter(|&(_, class)| class > 0),
                );
            }
            tagged.atom_classes = Some(tags);
            tagged
        })
        .collect();
    (tagged, user_maps)
}

/// One drawing by `draw`, or several below each other with their number in
/// the title. `None` if there is nothing to draw.
fn stack_outcomes(
    count: usize,
    options: &ReactionDrawOptions,
    mode: &str,
    draw: impl Fn(usize, &ReactionDrawOptions) -> String,
) -> Option<String> {
    if count <= 1 {
        return (count == 1).then(|| draw(0, options));
    }
    let w = options.draw.width.max(1);
    let h = u64::from(options.draw.height.max(1));
    let total_h = h * count as u64;
    let title = escape(options.title.as_deref().unwrap_or("Reaction outcomes"));
    let mut svg = format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{total_h}" viewBox="0 0 {w} {total_h}" role="img" aria-label="{title}" data-reaction-mode="{mode}"><title>{title}</title>"#
    );
    for outcome in 0..count {
        let mut row = options.clone();
        row.title = Some(match &options.title {
            Some(title) => format!("{title} (outcome {})", outcome + 1),
            None => format!("Outcome {}", outcome + 1),
        });
        write!(
            svg,
            r#"<g transform="translate(0,{})">{}</g>"#,
            h * outcome as u64,
            strip_svg_wrapper(&draw(outcome, &row))
        )
        .unwrap();
    }
    svg.push_str("</svg>");
    Some(svg)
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

/// `order` read from the other end of the bond.
fn reversed(order: ItsBondOrder) -> ItsBondOrder {
    match order {
        ItsBondOrder::Known(BondOrder::Coordinate) => BondOrder::CoordinateIn.into(),
        ItsBondOrder::Known(BondOrder::CoordinateIn) => BondOrder::Coordinate.into(),
        other => other,
    }
}

fn orient_edge(u: usize, v: usize, order: ItsBondOrder) -> (usize, usize, ItsBondOrder) {
    if u <= v {
        (u, v, order)
    } else {
        (v, u, reversed(order))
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

/// The state a rule leaves an atom in: what the product template states, and
/// for the rest what the atom had, as `ReactionSmarts` applies it.
fn product_state(
    before: Option<&ItsAtomState>,
    after: &AtomExpression,
    semantics: Semantics,
) -> ItsAtomState {
    let mut state = atom_state_from_expr(after);
    let Some(before) = before else {
        return state;
    };
    if element_of(after).is_none() {
        state.atomic_number = before.atomic_number;
        state.query_label.clone_from(&before.query_label);
    }
    let same_element = state.atomic_number == before.atomic_number;
    if charge_of(after).is_none() && (same_element || semantics == Semantics::Dpo) {
        state.charge = before.charge;
    }
    state.isotope = state.isotope.or(before.isotope);
    state
}

/// The tetrahedral tag of `atom` as `1` (`@`) or `2` (`@@`).
fn tetrahedral_tag<M: Molecule>(m: &M, atom: usize) -> Option<u8> {
    match m.chiral_classes()?[atom] {
        ChiralClass::TH(tag @ 1..=2) => Some(tag),
        _ => None,
    }
}

/// Whether two tetrahedral configurations differ, each given as a tag and the
/// neighbours it is relative to. One neighbour may have been exchanged, and
/// the new one then counts as standing where the old one stood.
fn tetrahedral_differs(before: (u8, &[usize]), after: (u8, &[usize])) -> bool {
    let missing_in = |other: &[usize], these: &[usize]| -> Vec<usize> {
        these
            .iter()
            .copied()
            .filter(|vertex| !other.contains(vertex))
            .collect()
    };
    let gone = missing_in(after.1, before.1);
    let new = missing_in(before.1, after.1);
    if before.1.len() != after.1.len() || gone.len() > 1 {
        return false;
    }
    let order: Vec<usize> = after
        .1
        .iter()
        .map(|vertex| {
            if new.contains(vertex) {
                gone[0]
            } else {
                *vertex
            }
        })
        .collect();
    tetrahedral_tag_for_order(before.0, before.1, &order) != after.0
}

/// The configuration of a stereogenic double bond, seen from one end.
struct DoubleBondEnd {
    partner: usize,
    /// The substituents of this end and of the partner, the one the
    /// configuration refers to first.
    substituents: [Vec<usize>; 2],
    /// Whether the two reference substituents are on the same side.
    cis: bool,
}

fn double_bond_end<M: Molecule>(m: &M, atom: usize, vertex: &[usize]) -> Option<DoubleBondEnd> {
    let classes = m.chiral_classes()?;
    let is_end = |class| {
        matches!(
            class,
            ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
        )
    };
    if !is_end(classes[atom]) {
        return None;
    }
    let partner = cis_trans_partner(m, atom)?;
    let substituents = |end: usize, other: usize| -> Vec<usize> {
        cis_trans_substituents(&m.atom_bonds()[end], other)
            .map(|neighbour| vertex[neighbour])
            .collect()
    };
    Some(DoubleBondEnd {
        partner: vertex[partner],
        substituents: [substituents(atom, partner), substituents(partner, atom)],
        cis: classes[atom] == classes[partner],
    })
}

/// Whether a double bond has the other configuration. False if an end shares
/// no substituent with its earlier self, as there is nothing to compare then.
fn double_bond_differs(before: &DoubleBondEnd, after: &DoubleBondEnd) -> bool {
    if before.partner != after.partner {
        return false;
    }
    let mut differs = before.cis != after.cis;
    for (old, new) in before.substituents.iter().zip(&after.substituents) {
        // The two substituents of an end stand on opposite sides.
        let opposite = (0..old.len())
            .flat_map(|i| (0..new.len()).map(move |j| (i, j)))
            .find(|&(i, j)| old[i] == new[j])
            .map(|(i, j)| i != j);
        match opposite {
            Some(opposite) => differs ^= opposite,
            None => return false,
        }
    }
    differs
}

/// The vertices whose configuration both sides state, differently.
/// `r_vertex` and `p_vertex` give the vertex of each atom.
fn changed_configurations<M: Molecule>(
    reactants: &[&M],
    r_vertex: &[Vec<usize>],
    products: &[&M],
    p_vertex: &[Vec<usize>],
) -> Vec<usize> {
    let mut before: HashMap<usize, (usize, usize)> = HashMap::new();
    for (molecule, vertices) in r_vertex.iter().enumerate() {
        for (atom, &vertex) in vertices.iter().enumerate() {
            before.insert(vertex, (molecule, atom));
        }
    }
    let neighbours = |m: &M, atom: usize, vertex: &[usize]| -> Vec<usize> {
        m.atom_bonds()[atom]
            .iter()
            .map(|bond| vertex[bond.target()])
            .collect()
    };
    let mut changed = Vec::new();
    for (&product, new_vertex) in products.iter().zip(p_vertex) {
        for (atom, &vertex) in new_vertex.iter().enumerate() {
            let Some(&(molecule, old_atom)) = before.get(&vertex) else {
                continue;
            };
            let (reactant, old_vertex) = (reactants[molecule], &r_vertex[molecule]);
            let differs = if let (Some(old), Some(new)) = (
                tetrahedral_tag(reactant, old_atom),
                tetrahedral_tag(product, atom),
            ) {
                tetrahedral_differs(
                    (old, &neighbours(reactant, old_atom, old_vertex)),
                    (new, &neighbours(product, atom, new_vertex)),
                )
            } else if let (Some(old), Some(new)) = (
                double_bond_end(reactant, old_atom, old_vertex),
                double_bond_end(product, atom, new_vertex),
            ) {
                double_bond_differs(&old, &new)
            } else {
                false
            };
            if differs {
                changed.push(vertex);
            }
        }
    }
    changed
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

/// The order a rule's bond is known to have. Orders joined by `,` or excluded
/// by `!` leave several, as does a bond that only tests something else.
fn display_bond_order(expr: &BondExpression, both_aromatic: bool) -> ItsBondOrder {
    if let Some(order) = simple_order(expr) {
        return order.into();
    }
    match expr {
        BondExpression::Quadruple => BondOrder::Quadruple.into(),
        BondExpression::SingleOrAromatic if both_aromatic => BondOrder::Aromatic.into(),
        BondExpression::SingleOrAromatic => BondOrder::Single.into(),
        BondExpression::Logical {
            operator: LogicalOperator::HighAnd | LogicalOperator::LowAnd,
            operands,
        } => operands
            .iter()
            .map(|operand| display_bond_order(operand, both_aromatic))
            .find(|&order| order != ItsBondOrder::Any)
            .unwrap_or(ItsBondOrder::Any),
        _ => ItsBondOrder::Any,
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
    let header_h = if options.title.is_some() {
        TITLE_HEIGHT
    } else {
        0.0
    };
    let legend_h = if show_legend { LEGEND_HEIGHT } else { 0.0 };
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

    // The visible neighbour of an atom that has just one.
    let only_neighbour = |i: usize| {
        let mut others = neighbours[i].iter().copied().filter(|&j| visible[j]);
        others.next().filter(|_| others.next().is_none())
    };
    /// From this many bond lengths sideways, a bond counts as going left or
    /// right rather than up or down.
    const SIDEWAYS: f64 = 0.3;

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

        // Parts with their widths, in reading order from the symbol on.
        let mut symbol = (String::new(), 0.0);
        let mut trailing: Vec<(String, f64)> = Vec::new();
        let superscript = |text: &str, fill: &str| {
            (
                format!(
                    r#"<tspan baseline-shift="super" font-size="70%"{fill}>{}</tspan>"#,
                    escape(text)
                ),
                text.chars().count() as f64 * 0.43,
            )
        };
        if let Some(mass) = st.isotope
            && !iso_changed
        {
            symbol = superscript(&mass.to_string(), "");
        }
        let text = if elem_changed {
            label_colors[i] = Some(options.modified_color.hex());
            format!("{}→{}", sym_of(before.unwrap()), sym_of(after.unwrap()))
        } else {
            sym_of(st)
        };
        symbol.0.push_str(&escape(&text));
        symbol.1 += text.chars().count() as f64 * CHARACTER_WIDTH;

        if explicit_h > 0 && st.atomic_number != 1 {
            trailing.push(if explicit_h > 1 {
                (
                    format!(r#"H<tspan baseline-shift="sub" font-size="70%">{explicit_h}</tspan>"#),
                    CHARACTER_WIDTH + 0.43,
                )
            } else {
                ("H".to_string(), CHARACTER_WIDTH)
            });
        }
        if charge_changed {
            let text = format!(
                "{}→{}",
                format_charge(before.unwrap().charge),
                format_charge(after.unwrap().charge)
            );
            let fill = format!(r#" fill="{}""#, options.modified_color.hex());
            trailing.push(superscript(&text, &fill));
        } else if st.charge != 0 {
            trailing.push(superscript(&format_charge(st.charge), ""));
        }
        if st.radical > 0 {
            trailing.push(superscript("•", ""));
        }
        label_widths[i] = symbol.1 + trailing.iter().map(|part| part.1).sum::<f64>();
        // The symbol stays next to the bond, so a label whose bond goes to the
        // right is written the other way round, as in `HO–`.
        let bond_goes_right = matches!(only_neighbour(i), Some(j) if p[j].0 - p[i].0 >= SIDEWAYS);
        if bond_goes_right {
            trailing.reverse();
            trailing.push(symbol);
        } else {
            trailing.insert(0, symbol);
        }
        labels[i] = trailing.into_iter().map(|part| part.0).collect();

        if atom.role == ItsAtomRole::Created {
            label_colors[i] = Some(options.formed_color.hex());
        } else if atom.role == ItsAtomRole::Destroyed {
            label_colors[i] = Some(options.broken_color.hex());
        }
    }

    // Shift long terminal labels (e.g. `O0→−`, `C→N`) away from their single
    // bond so the primary atom symbol stays centred on the vertex.
    let mut shift = vec![0.0f64; n];
    let mut clip_widths = label_widths.clone();
    for i in 0..n {
        if !visible[i] || label_widths[i] <= 2.0 * CHARACTER_WIDTH + 1e-9 {
            continue;
        }
        let Some(neighbour) = only_neighbour(i) else {
            continue;
        };
        let dx = p[neighbour].0 - p[i].0;
        if dx.abs() < SIDEWAYS {
            continue;
        }
        shift[i] = -dx.signum() * (label_widths[i] - CHARACTER_WIDTH) * 0.5;
        clip_widths[i] = CHARACTER_WIDTH;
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
        .filter(|b| {
            matches!(
                b.change,
                ItsBondChange::Unchanged(ItsBondOrder::Known(BondOrder::Aromatic))
            )
        })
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
            ItsBondChange::Unchanged(ItsBondOrder::Any) => line(&mut svg, a, c, ANY_ORDER_STROKE),
            ItsBondChange::Broken(ItsBondOrder::Any) => line(
                &mut svg,
                a,
                c,
                &format!(r#" stroke="{broken_hex}"{ANY_ORDER_STROKE}"#),
            ),
            ItsBondChange::Unchanged(ItsBondOrder::Known(order)) => {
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
                let order = order.layout_order();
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
                let order = order.layout_order();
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
            // Whether the order rises or falls is open, so the colour says
            // only that the rule sets it.
            ItsBondChange::Changed { from, to } if [from, to].contains(&ItsBondOrder::Any) => {
                let extra = format!(r#" stroke="{}""#, options.modified_color.hex());
                draw_plain_bond(
                    &mut svg,
                    a,
                    c,
                    ux,
                    uy,
                    gap,
                    ring.is_some(),
                    side,
                    to.layout_order(),
                    &extra,
                );
            }
            ItsBondChange::Changed { from, to } => {
                let (from, to) = (from.layout_order(), to.layout_order());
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
                ItsBondChange::Changed { from, to } if [from, to].contains(&ItsBondOrder::Any) => {
                    options.modified_color.hex()
                }
                ItsBondChange::Changed { from, to } => {
                    if half_order(to.layout_order()) > half_order(from.layout_order()) {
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
        let any = |order: Option<ItsBondOrder>| order == Some(ItsBondOrder::Any);
        let open = its.bonds.iter().any(|b| any(b.before) || any(b.after));
        let set = its.bonds.iter().any(|b| any(b.before) && !any(b.after));
        let modified_hex = options.modified_color.hex();
        let mut entries = vec![
            ("unchanged", "#243247", 2.0, ""),
            ("formed / +order", formed_hex.as_str(), 2.0, "5 3"),
            ("broken / −order", broken_hex.as_str(), 2.0, "2.5 2.5"),
        ];
        if open {
            entries.push(("any order", "#243247", 2.0, "0.1 4"));
        }
        if set {
            entries.push(("order set", modified_hex.as_str(), 2.0, ""));
        }
        legend(&mut svg, &entries, (width, height), "data-its-legend");
    }

    svg.push_str("</svg>");
    svg
}

/// A centred row of line samples with their meaning at the bottom of the
/// canvas, made smaller if it is wider than that. An entry is its text and the
/// colour, width and dash pattern of its line.
fn legend(
    svg: &mut String,
    entries: &[(&str, &str, f64, &str)],
    (width, height): (f64, f64),
    attribute: &str,
) {
    const FONT_SIZE: f64 = 11.0;
    const SAMPLE: f64 = 18.0;
    const TEXT_START: f64 = 26.0;
    const GAP: f64 = 16.0;
    const MARGIN: f64 = 10.0;
    let widths: Vec<f64> = entries
        .iter()
        .map(|(text, ..)| TEXT_START + text.chars().count() as f64 * 6.0)
        .collect();
    let total = widths.iter().sum::<f64>() + GAP * entries.len().saturating_sub(1) as f64;
    let shrink = ((width - 2.0 * MARGIN).max(1.0) / total).min(1.0);
    write!(
        svg,
        r##"<g {attribute}="true" font-family="Arial, Helvetica, sans-serif" font-size="{:.2}" fill="#5b6474">"##,
        FONT_SIZE * shrink
    )
    .unwrap();
    let y = height - 11.0;
    let mut x = (width - total * shrink) * 0.5;
    for ((text, colour, stroke_width, dash), entry_width) in entries.iter().zip(&widths) {
        let dash = if dash.is_empty() {
            String::new()
        } else {
            format!(r#" stroke-dasharray="{dash}""#)
        };
        write!(
            svg,
            r#"<path d="M {x:.1} {y:.1} L {:.1} {y:.1}" stroke="{colour}" stroke-width="{stroke_width}" stroke-linecap="round"{dash}/><text x="{:.1}" y="{:.1}">{text}</text>"#,
            x + SAMPLE * shrink,
            x + TEXT_START * shrink,
            y + 3.5 * shrink
        )
        .unwrap();
        x += (entry_width + GAP) * shrink;
    }
    svg.push_str("</g>");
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
    /// Bonds of a rule whose order is open, lower atom first.
    open_bonds: FxHashSet<(usize, usize)>,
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

    let r_items = pattern_to_scheme_items(
        rxn.reactant_pattern(),
        rxn.reactant_map_indices(),
        true,
        show_maps,
        options,
        &its,
    );
    let p_items = pattern_to_scheme_items(
        rxn.product_pattern(),
        rxn.product_map_indices(),
        false,
        show_maps,
        options,
        &its,
    );

    render_scheme_items(&r_items, &p_items, options)
}

/// Draws molecules paired by their atom classes. `shown_maps` gives the map to
/// show for each class if that is not the class itself.
fn render_concrete_scheme<M: Molecule>(
    reactants: &[&M],
    products: &[&M],
    options: &ReactionDrawOptions,
    shown_maps: Option<&HashMap<usize, usize>>,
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
                let mut h = if has_maps && options.highlight_reaction_center {
                    concrete_highlights(&g, is_reactant, options, &atom_role, &bond_change)
                } else {
                    Highlights {
                        bonds: Some(Vec::new()),
                        ..Default::default()
                    }
                };
                if show_maps && let Some(classes) = g.atom_classes() {
                    h.atom_notes = classes
                        .iter()
                        .enumerate()
                        .filter_map(|(atom, class)| {
                            let map = match shown_maps {
                                Some(maps) => maps.get(class)?,
                                None => class,
                            };
                            (*map > 0).then(|| (atom, map.to_string()))
                        })
                        .collect();
                }
                SchemeItem {
                    open_bonds: FxHashSet::default(),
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
    options: &ReactionDrawOptions,
    atom_role: &HashMap<usize, ItsAtomRole>,
    bond_change: &HashMap<(usize, usize), ItsBondChange>,
) -> Highlights {
    let mut h = Highlights {
        bonds: Some(Vec::new()),
        ..Default::default()
    };
    let classes = mol.atom_classes().as_deref();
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

fn pattern_to_scheme_items(
    pattern: &CxSMARTSPattern,
    map_indices: &[usize],
    is_reactant: bool,
    show_maps: bool,
    options: &ReactionDrawOptions,
    its: &ItsGraph,
) -> Vec<SchemeItem> {
    let n = pattern.atoms.len();
    if n == 0 {
        return Vec::new();
    }
    let vertex_of_map: HashMap<usize, usize> = its
        .atoms
        .iter()
        .enumerate()
        .filter_map(|(vertex, atom)| Some((atom.map_index?, vertex)))
        .collect();
    let vertex: Vec<usize> = map_indices.iter().map(|map| vertex_of_map[map]).collect();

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
        let mut open_bonds = FxHashSet::default();

        for (local_i, &pat_i) in comp.iter().enumerate() {
            remap[pat_i] = local_i;
            let atom = &its.atoms[vertex[pat_i]];
            let side = if is_reactant {
                &atom.before
            } else {
                &atom.after
            };
            let st = side.as_ref().expect("the graph has every template atom");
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
            if options.highlight_reaction_center {
                match atom.role {
                    ItsAtomRole::Modified => h.atoms.push((local_i, mod_tint)),
                    ItsAtomRole::Destroyed if is_reactant => h.atoms.push((local_i, broken_tint)),
                    ItsAtomRole::Created if !is_reactant => h.atoms.push((local_i, formed_tint)),
                    _ => {}
                }
            }
        }

        for (a, b, _) in &pattern.bonds {
            let (la, lb) = (remap[*a], remap[*b]);
            if la == usize::MAX || lb == usize::MAX {
                continue;
            }
            let Some((order, change)) = its.bond_between(vertex[*a], vertex[*b], is_reactant)
            else {
                continue;
            };
            mol.add_bond(la, lb, order.layout_order());
            let key = (la.min(lb), la.max(lb));
            if order == ItsBondOrder::Any {
                open_bonds.insert(key);
            }
            if options.highlight_reaction_center {
                match change {
                    ItsBondChange::Broken(_) if is_reactant => bonds_hl.push((key, broken_tint)),
                    ItsBondChange::Formed(_) if !is_reactant => bonds_hl.push((key, formed_tint)),
                    ItsBondChange::Changed { .. } => bonds_hl.push((key, mod_tint)),
                    _ => {}
                }
            }
        }

        h.bonds = Some(bonds_hl);
        items.push(SchemeItem {
            mol,
            highlights: h,
            open_bonds,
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
    let mut folded = vec![false; m.len()];
    if o.fold_stereo_hydrogens && !item.is_rule_side {
        fold_stereo_hydrogens(m, &rings, &mut visible, &mut folded);
    }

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

    // Room around each atom for its label and notes, in bond lengths.
    const MARGIN: f64 = 0.6;
    let font_in_bonds = positive(o.font_size, 16.0) / positive(o.bond_length, 36.0);
    let mut min = (f64::INFINITY, f64::INFINITY);
    let mut max = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (i, &(x, y)) in p.iter().enumerate() {
        if visible[i] {
            let half_label = MARGIN.max(label_widths[i] * font_in_bonds * 0.5);
            min.0 = min.0.min(x - half_label);
            min.1 = min.1.min(y - MARGIN);
            max.0 = max.0.max(x + half_label);
            max.1 = max.1.max(y + MARGIN);
        }
    }
    if !min.0.is_finite() {
        min = (-MARGIN, -MARGIN);
        max = (MARGIN, MARGIN);
    }
    let span_w = max.0 - min.0;
    let span_h = max.1 - min.1;

    PreparedComponent {
        points: p,
        rings,
        visible,
        folded,
        labels,
        label_widths,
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
    let header_h = if options.title.is_some() {
        TITLE_HEIGHT.min(height * 0.5)
    } else {
        0.0
    };
    let show_legend = options.show_legend.unwrap_or(false);
    let legend_h = if show_legend {
        LEGEND_HEIGHT.min((height - header_h) * 0.5)
    } else {
        0.0
    };
    let body_h = height - header_h - legend_h;
    let cy = header_h + body_h / 2.0;

    let r_prep: Vec<PreparedComponent> = reactants
        .iter()
        .map(|it| prepare_component(it, o))
        .collect();
    let p_prep: Vec<PreparedComponent> =
        products.iter().map(|it| prepare_component(it, o)).collect();

    // Pixels between molecules; `fit` below shrinks them on narrow canvases.
    const PLUS_GAP: f64 = 34.0;
    const ARROW_GAP: f64 = 84.0;
    const ARROW_MARGIN: f64 = 14.0;
    // The most of the width the gaps may take.
    const MAX_GAP_SHARE: f64 = 0.5;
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
    let gaps = ARROW_GAP + plus_count as f64 * PLUS_GAP + 2.0 * padding;
    let fit = (MAX_GAP_SHARE * width / gaps).min(1.0);
    let plus_gap_px = PLUS_GAP * fit;
    let arrow_gap_px = ARROW_GAP * fit;
    let arrow_margin = ARROW_MARGIN * fit;
    let avail_w = width - gaps * fit;
    let avail_h = body_h - 2.0 * padding.min(body_h * 0.25);

    let scale = bond_len
        .min(avail_w / total_units_w)
        .min(avail_h / max_units_h);
    let text_scale = (scale / bond_len).min(1.0);
    let fs = font * text_scale;
    let sw = stroke * text_scale;

    let content_w = total_units_w * scale + arrow_gap_px + plus_count as f64 * plus_gap_px;
    let mut cursor_x = (width - content_w) * 0.5;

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
            (fs * 1.3).max(14.0 * fit)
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
                    (fs * 1.15).max(13.0 * fit)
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
    let ax1 = cursor_x + arrow_margin;
    let ax2 = cursor_x + arrow_gap_px - arrow_margin;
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
            (fs * 1.3).max(14.0 * fit)
        )
        .unwrap();
    } else {
        for (idx, (item, prep)) in products.iter().zip(&p_prep).enumerate() {
            if idx > 0 {
                let px = cursor_x + plus_gap_px * 0.5;
                write!(
                    svg,
                    r##"<text x="{px:.2}" y="{cy:.2}" font-family="Arial, Helvetica, sans-serif" font-size="{:.2}" fill="#243247" text-anchor="middle" dominant-baseline="central">+</text>"##,
                    (fs * 1.15).max(13.0 * fit)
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
    if show_legend {
        let [formed, broken, modified] = [
            options.formed_color,
            options.broken_color,
            options.modified_color,
        ]
        .map(|colour| soft_tint(colour).hex());
        let mut entries = Vec::new();
        if options.highlight_reaction_center {
            entries.extend([
                ("broken", broken.as_str(), 8.0, ""),
                ("formed", formed.as_str(), 8.0, ""),
                ("changed", modified.as_str(), 8.0, ""),
            ]);
        }
        if reactants
            .iter()
            .chain(products)
            .any(|item| !item.open_bonds.is_empty())
        {
            entries.push(("any order", "#243247", 2.0, "0.1 4"));
        }
        legend(&mut svg, &entries, (width, height), "data-reaction-legend");
    }
    svg.push_str("</svg>");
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
                    ((fs * prep.label_widths[k] * 0.5 + fs * 0.18) / ux.abs().max(1e-9))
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

            if item.open_bonds.contains(&(i, j)) {
                line(svg, a, c, ANY_ORDER_STROKE);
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
