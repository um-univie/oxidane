//! Deterministic, dependency-free SVG depiction with skeletal atom labels.
//!
//! Ordinary terminal hydrogens are folded into labels; hydrogens on tetrahedral
//! stereocenters stay visible for unambiguous wedges. Dative bonds are drawn
//! dashed, whichever way they point. Coordinates use
//! unit bond lengths and retain atom indexing; hidden hydrogens share their
//! parent's position. Tetrahedral tags become solid/hashed wedges, and stored
//! cis/trans tags constrain alkene geometry. Extended stereo classes (allene,
//! square planar, etc.) are not depicted. Complex bridged cages and macrocycles
//! use a best-effort projection.
use crate::molecule::{base::Molecule, bond::BondOrder};
use crate::portable_math::PortableMath;
use std::fmt::Write;
mod cleanup;
mod layout;
pub(crate) mod reaction;
mod stereo;

pub use reaction::{
    ItsAtom, ItsAtomRole, ItsAtomState, ItsBond, ItsBondChange, ItsGraph, ReactionDrawMode,
    ReactionDrawOptions, reaction_to_svg,
};

/// SVG layout and presentation settings. Invalid numeric values fall back to defaults.
#[derive(Debug, Clone)]
pub struct DrawOptions {
    pub width: u32,
    pub height: u32,
    /// Preferred bond length in pixels; shrinks to fit the viewport.
    pub bond_length: f64,
    pub padding: f64,
    pub font_size: f64,
    pub stroke_width: f64,
    pub atom_colors: bool,
    /// Refine crowded layouts with a bounded 2D optimization. Off by default.
    pub cleanup: bool,
    /// Atom positions to draw instead of the generated layout, in atom-index
    /// order and any unit (they are scaled to fit). Ignored unless there is one
    /// finite point per atom. Wedges are derived from these positions, so a
    /// mirrored or rotated layout still depicts the stored configuration.
    pub coordinates: Option<Vec<(f64, f64)>>,
    /// Fold the hydrogen of a stereocentre into the centre when the centre has
    /// three heavy neighbours, one of them through a non-ring single bond: the
    /// wedge then goes on a heavy bond, as is usual for ring substituents.
    /// Ring-fusion centres keep their hydrogen. Off by default.
    pub fold_stereo_hydrogens: bool,
    /// Atoms a wedge should not point at, such as stereogenic centres whose
    /// configuration is unassigned: a wedge ending there reads as if that
    /// centre were defined. Such bonds are used only when nothing else works.
    pub avoid_wedge_targets: Vec<usize>,
}
impl Default for DrawOptions {
    fn default() -> Self {
        Self {
            width: 400,
            height: 300,
            bond_length: 36.0,
            padding: 24.0,
            font_size: 16.0,
            stroke_width: 1.8,
            atom_colors: true,
            cleanup: false,
            coordinates: None,
            fold_stereo_hydrogens: false,
            avoid_wedge_targets: Vec::new(),
        }
    }
}

/// An sRGB colour, written into SVG as `#rrggbb`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rgb(pub u8, pub u8, pub u8);
impl Rgb {
    /// Light red, the colour used when a highlight names no colour.
    pub const DEFAULT_HIGHLIGHT: Rgb = Rgb(255, 128, 128);
    pub(super) fn hex(self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.0, self.1, self.2)
    }
}

/// Coloured atom and bond backgrounds plus short text notes beside atoms.
///
/// Indices refer to the molecule's own atoms, hydrogens included. Highlights
/// and notes on hydrogens folded into a label are not drawn.
#[derive(Debug, Clone)]
pub struct Highlights {
    pub atoms: Vec<(usize, Rgb)>,
    /// `None` highlights every bond whose two atoms carry the same highlight
    /// colour; `Some` draws exactly the listed bonds, so `Some(vec![])` draws none.
    pub bonds: Option<Vec<((usize, usize), Rgb)>>,
    /// Text placed beside an atom, on the side away from its bonds.
    pub atom_notes: Vec<(usize, String)>,
    /// Text drawn in place of an atom's element label, such as `R` for an
    /// attachment point. Also labels carbons, which are otherwise unlabeled.
    /// `<sub>…</sub>` and `<sup>…</sup>` become sub- and superscripts; all
    /// other text is escaped.
    pub atom_labels: Vec<(usize, String)>,
    /// Disc radius and bond-band half width, as a fraction of the bond length.
    pub radius: f64,
    /// Note font size as a fraction of the label font size.
    pub note_scale: f64,
}
impl Default for Highlights {
    fn default() -> Self {
        Self {
            atoms: Vec::new(),
            bonds: None,
            atom_notes: Vec::new(),
            atom_labels: Vec::new(),
            radius: 0.3,
            note_scale: 0.6,
        }
    }
}
impl Highlights {
    /// Notes with each visible heavy atom's index, as in a numbered depiction.
    pub fn with_atom_indices<M: Molecule>(mut self, m: &M) -> Self {
        let visible = visibility(m);
        self.atom_notes.extend(
            (0..m.len())
                .filter(|&i| visible[i] && m.atomic_numbers()[i] != 1)
                .map(|i| (i, i.to_string())),
        );
        self
    }
}

pub trait Draw<M: Molecule> {
    /// Render a centered skeletal SVG with the default style.
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// let molecule = MolecularGraph::from_smiles_single("CC(=O)Oc1ccccc1C(=O)O").unwrap();
    /// let svg = molecule.to_svg();
    /// assert!(svg.starts_with("<svg"));
    /// ```
    fn to_svg(&self) -> String
    where
        Self: Molecule + Sized,
    {
        self.to_svg_with_options(&DrawOptions::default())
    }
    /// Render with custom dimensions, typography and element coloring.
    fn to_svg_with_options(&self, options: &DrawOptions) -> String
    where
        Self: Molecule + Sized,
    {
        render_highlighted(self, options, &Highlights::default()).0
    }
    /// Render with highlighted atoms and bonds and atom notes.
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::molecule::draw::{Highlights, Rgb};
    /// let m = MolecularGraph::from_smiles_single("CCO").unwrap();
    /// let h = Highlights { atoms: vec![(1, Rgb(0, 160, 80)), (2, Rgb(0, 160, 80))], ..Default::default() };
    /// let svg = m.to_svg_with_highlights(&DrawOptions::default(), &h);
    /// assert!(svg.contains("data-highlight-bond=\"1-2\""));
    /// ```
    fn to_svg_with_highlights(&self, options: &DrawOptions, highlights: &Highlights) -> String
    where
        Self: Molecule + Sized,
    {
        render_highlighted(self, options, highlights).0
    }
    /// [`Draw::to_svg_with_highlights`], with where each atom was drawn, in
    /// SVG pixels and atom-index order. A folded hydrogen reports its
    /// parent's position.
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// let m = MolecularGraph::from_smiles_single("CCO").unwrap();
    /// let (svg, points) = m.to_svg_with_positions(&DrawOptions::default(), &Highlights::default());
    /// assert_eq!(points.len(), m.len());
    /// assert!(points.iter().all(|&(x, y)| (0.0..=400.0).contains(&x) && (0.0..=300.0).contains(&y)));
    /// assert_eq!(svg, m.to_svg());
    /// ```
    fn to_svg_with_positions(
        &self,
        options: &DrawOptions,
        highlights: &Highlights,
    ) -> (String, Vec<(f64, f64)>)
    where
        Self: Molecule + Sized,
    {
        render_highlighted(self, options, highlights)
    }
    /// Generate repeatable unit-bond coordinates in atom-index order.
    fn get_2d_coordinates(&self) -> Vec<(f64, f64)>
    where
        Self: Molecule + Sized,
    {
        layout::coordinates(self)
    }

    /// Generate coordinates with the same optional cleanup used by SVG rendering.
    fn get_2d_coordinates_with_options(&self, options: &DrawOptions) -> Vec<(f64, f64)>
    where
        Self: Molecule + Sized,
    {
        layout::depiction_with_cleanup(self, options.cleanup).0
    }

    fn scale_coordinate(
        &self,
        (x, y): (f64, f64),
        (min_x, min_y): (f64, f64),
        scale_factor: f64,
        margin: i32,
    ) -> (i32, i32) {
        let x = ((x - min_x) * scale_factor) as i32 + margin;
        let y = ((y - min_y) * scale_factor) as i32 + margin;
        (x, y)
    }

    fn get_parallel_offset(&self, x1: i32, y1: i32, x2: i32, y2: i32, distance: f64) -> (i32, i32) {
        let dx = (x2 - x1) as f64;
        let dy = (y2 - y1) as f64;
        let length = (dx * dx + dy * dy).sqrt();

        if length == 0.0 {
            return (0, 0);
        }

        let ox = -dy * distance / length;
        let oy = dx * distance / length;

        (ox as i32, oy as i32)
    }
    /// Checks if the molecule contains any cycles
    fn is_cyclic(&self) -> bool
    where
        Self: Molecule,
    {
        let mut visited = vec![false; self.len()];
        let mut stack = vec![false; self.len()];

        for start in 0..self.len() {
            if !visited[start] && self.has_cycle_dfs(start, None, &mut visited, &mut stack) {
                return true;
            }
        }
        false
    }

    /// Helper function for cycle detection using DFS
    fn has_cycle_dfs(
        &self,
        vertex: usize,
        parent: Option<usize>,
        visited: &mut [bool],
        stack: &mut [bool],
    ) -> bool
    where
        Self: Molecule,
    {
        visited[vertex] = true;
        stack[vertex] = true;

        if let Some(bonds) = self.get_atom_bonds(vertex) {
            for bond in bonds {
                let neighbor = bond.target();
                if !visited[neighbor] {
                    if self.has_cycle_dfs(neighbor, Some(vertex), visited, stack) {
                        return true;
                    }
                } else if stack[neighbor] && Some(neighbor) != parent {
                    return true;
                }
            }
        }

        stack[vertex] = false;
        false
    }

    /// Adjusts the layout for cyclic molecules to make them more regular
    fn adjust_cyclic_layout(&self, positions: &mut [(f64, f64)])
    where
        Self: Molecule,
    {
        let cycles = self.find_cycles();

        for cycle in cycles {
            if cycle.len() >= 3 {
                let center = cycle.iter().fold((0.0, 0.0), |acc, &idx| {
                    (acc.0 + positions[idx].0, acc.1 + positions[idx].1)
                });
                let center = (center.0 / cycle.len() as f64, center.1 / cycle.len() as f64);

                // Arrange atoms in a regular polygon
                let radius = 0.3; // Adjust this value to change the size of cycles
                for (i, &idx) in cycle.iter().enumerate() {
                    let angle = 2.0 * std::f64::consts::PI * i as f64 / cycle.len() as f64;
                    positions[idx] = (
                        center.0 + radius * angle.cos_portable(),
                        center.1 + radius * angle.sin_portable(),
                    );
                }
            }
        }
    }

    /// Finds all cycles in the molecule
    fn find_cycles(&self) -> Vec<Vec<usize>>
    where
        Self: Molecule,
    {
        let mut cycles = Vec::new();
        let mut visited = vec![false; self.len()];
        let mut path = Vec::new();

        for start in 0..self.len() {
            if !visited[start] {
                self.find_cycles_dfs(start, None, &mut visited, &mut path, &mut cycles);
            }
        }

        cycles
    }

    /// Helper function for cycle detection using DFS
    fn find_cycles_dfs(
        &self,
        vertex: usize,
        parent: Option<usize>,
        visited: &mut [bool],
        path: &mut Vec<usize>,
        cycles: &mut Vec<Vec<usize>>,
    ) where
        Self: Molecule,
    {
        visited[vertex] = true;
        path.push(vertex);

        if let Some(bonds) = self.get_atom_bonds(vertex) {
            for bond in bonds {
                let neighbor = bond.target();
                if !visited[neighbor] {
                    self.find_cycles_dfs(neighbor, Some(vertex), visited, path, cycles);
                } else if Some(neighbor) != parent && path.contains(&neighbor) {
                    // Found a cycle
                    if let Some(start_idx) = path.iter().position(|&x| x == neighbor) {
                        let cycle: Vec<_> = path[start_idx..].to_vec();
                        if !cycles.contains(&cycle) && cycle.len() > 2 {
                            cycles.push(cycle);
                        }
                    }
                }
            }
        }

        path.pop();
    }
}
impl<M: Molecule> Draw<M> for M {}

pub(super) fn visibility<M: Molecule>(m: &M) -> Vec<bool> {
    (0..m.len())
        .map(|i| {
            !(m.atomic_numbers()[i] == 1
                && m.charges()[i] == 0
                && m.get_isotope(i).is_none()
                && m.radical_states()[i] == 0
                && m.atom_bonds()[i].len() == 1
                && m.atomic_numbers()[m.atom_bonds()[i][0].target()] != 1
                && m.atom_bonds()[i][0].bond_order() == BondOrder::Single
                && !m.chiral_classes().is_some_and(|classes| {
                    stereo::tetrahedral(classes[m.atom_bonds()[i][0].target()])
                }))
        })
        .collect()
}
pub(super) fn positive(value: f64, default: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        default
    }
}
pub(super) fn color(z: u8) -> &'static str {
    match z {
        7 => "#2563eb",
        8 => "#dc2626",
        9 | 17 => "#16803c",
        15 => "#c26913",
        16 => "#a67b08",
        35 => "#a33c24",
        53 => "#7c3aed",
        _ => "#243247",
    }
}
fn render_highlighted<M: Molecule>(
    m: &M,
    o: &DrawOptions,
    h: &Highlights,
) -> (String, Vec<(f64, f64)>) {
    let width = o.width.max(1) as f64;
    let height = o.height.max(1) as f64;
    let bond = positive(o.bond_length, 36.0);
    let font = positive(o.font_size, 16.0);
    let stroke = positive(o.stroke_width, 1.8);
    let padding = if o.padding.is_finite() {
        o.padding.max(0.0)
    } else {
        24.0
    };
    let (mut p, rings) = layout::depiction_with_cleanup(m, o.cleanup);
    if let Some(given) = &o.coordinates
        && given.len() == m.len()
        && given.iter().all(|(x, y)| x.is_finite() && y.is_finite())
    {
        p.clone_from(given);
    }
    let mut visible = visibility(m);
    let mut folded = vec![false; m.len()];
    if o.fold_stereo_hydrogens {
        let in_ring = |a: usize, b: usize| {
            rings.iter().any(|r| {
                (0..r.len()).any(|k| {
                    let (x, y) = (r[k], r[(k + 1) % r.len()]);
                    (x, y) == (a, b) || (x, y) == (b, a)
                })
            })
        };
        for i in 0..m.len() {
            if !visible[i] || m.atomic_numbers()[i] != 1 || m.atom_bonds()[i].len() != 1 {
                continue;
            }
            let c = m.atom_bonds()[i][0].target();
            if !m
                .chiral_classes()
                .is_some_and(|k| stereo::tetrahedral(k[c]))
            {
                continue;
            }
            let heavy: Vec<_> = m.atom_bonds()[c]
                .iter()
                .filter(|b| m.atomic_numbers()[b.target()] != 1)
                .collect();
            if heavy.len() == 3
                && m.atom_bonds()[c].len() == 4
                && heavy
                    .iter()
                    .any(|b| b.bond_order() == BondOrder::Single && !in_ring(c, b.target()))
            {
                visible[i] = false;
                folded[i] = true;
            }
        }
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
        let h = m.atom_bonds()[i]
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
            + if h > 0 {
                0.62 + if h > 1 { 0.43 } else { 0.0 }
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
                "<tspan baseline-shift=\"super\" font-size=\"70%\">{mass}</tspan>"
            )
            .unwrap();
        }
        label.push_str(m.get_atomic_symbol(i).unwrap_or("*"));
        if h > 0 {
            label.push('H');
            if h > 1 {
                write!(
                    label,
                    "<tspan baseline-shift=\"sub\" font-size=\"70%\">{h}</tspan>"
                )
                .unwrap();
            }
        }
        if charge != 0 {
            label.push_str("<tspan baseline-shift=\"super\" font-size=\"70%\">");
            if charge.unsigned_abs() > 1 {
                write!(label, "{}", charge.unsigned_abs()).unwrap();
            }
            label.push_str(if charge > 0 { "+" } else { "−" });
            label.push_str("</tspan>");
        }
        if m.radical_states()[i] > 0 {
            label.push_str("<tspan baseline-shift=\"super\" font-size=\"70%\">•</tspan>");
        }
    }
    // A long custom label on a terminal atom starts at the atom and runs away
    // from its bond, as `OH/O−` or `CO2R` are usually written; `shift` holds the
    // text-centre offset in label widths and `clip_widths` the width the bond
    // must clear on the atom side.
    let mut shift = vec![0.0f64; m.len()];
    let mut clip_widths = label_widths.clone();
    for (i, text) in h.atom_labels.iter() {
        let i = *i;
        if i >= m.len() || !visible[i] {
            continue;
        }
        let first = text
            .chars()
            .find(|c| c.is_alphanumeric())
            .map_or(1.0, |_| 0.62);
        if label_widths[i] <= 2.0 * 0.62 + 1e-9 {
            continue;
        }
        let ns: Vec<_> = m.atom_bonds()[i]
            .iter()
            .map(|b| b.target())
            .filter(|&j| visible[j])
            .collect();
        if ns.len() != 1 {
            continue;
        }
        let dx = p[ns[0]].0 - p[i].0;
        if dx.abs() < 0.3 {
            continue;
        }
        shift[i] = -dx.signum() * (label_widths[i] - first) * 0.5;
        clip_widths[i] = first;
    }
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
        max = min;
    }
    // Reserve room for multi-character labels and super/subscripts before scaling.
    let inset = padding.max(font * 2.2).min(width.min(height) * 0.45);
    let scale = bond
        .min((width - 2.0 * inset) / (max.0 - min.0).max(1.0))
        .min((height - 2.0 * inset) / (max.1 - min.1).max(1.0));
    let text_scale = (scale / bond).min(1.0);
    let fs = font * text_scale;
    let sw = stroke * text_scale;
    let points: Vec<_> = p
        .iter()
        .map(|&(x, y)| {
            (
                width / 2.0 + (x - (min.0 + max.0) / 2.0) * scale,
                height / 2.0 + (y - (min.1 + max.1) / 2.0) * scale,
            )
        })
        .collect();
    let mut avoid = vec![false; m.len()];
    for &i in &o.avoid_wedge_targets {
        if i < m.len() {
            avoid[i] = true;
        }
    }
    let wedges: rustc_hash::FxHashMap<_, _> = stereo::wedges_avoiding(m, &points, &folded, &avoid)
        .into_iter()
        .map(|w| ((w.center.min(w.target), w.center.max(w.target)), w))
        .collect();
    let aromatic_rings: Vec<_> = rings
        .iter()
        .filter(|r| {
            (0..r.len()).all(|k| {
                m.atom_bonds()[r[k]].iter().any(|b| {
                    b.target() == r[(k + 1) % r.len()] && b.bond_order() == BondOrder::Aromatic
                })
            })
        })
        .collect();
    let aromatic_edges: rustc_hash::FxHashSet<_> = aromatic_rings
        .iter()
        .flat_map(|r| {
            (0..r.len()).map(|k| {
                let (a, b) = (r[k], r[(k + 1) % r.len()]);
                (a.min(b), a.max(b))
            })
        })
        .collect();
    let mut svg = String::with_capacity(m.len() * 320 + 512);
    write!(svg,r##"<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Molecular structure"><title>Molecular structure</title>"##).unwrap();
    highlight_layer(&mut svg, m, h, &visible, &points, scale);
    write!(svg,r##"<g fill="none" stroke="#243247" stroke-width="{sw:.2}" stroke-linecap="round" stroke-linejoin="round">"##).unwrap();
    for i in 0..m.len() {
        if !visible[i] {
            continue;
        }
        for b in &m.atom_bonds()[i] {
            let j = b.target();
            if j <= i || !visible[j] {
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
            let gap = scale * 0.13;
            let ring = rings.iter().find(|r| {
                r.windows(2)
                    .any(|w| (w[0] == i && w[1] == j) || (w[0] == j && w[1] == i))
                    || (r.first() == Some(&i) && r.last() == Some(&j))
                    || (r.first() == Some(&j) && r.last() == Some(&i))
            });
            let side = ring.map_or(1.0, |r| {
                let center = r.iter().fold((0.0, 0.0), |(x, y), &k| {
                    (
                        x + points[k].0 / r.len() as f64,
                        y + points[k].1 / r.len() as f64,
                    )
                });
                if -uy * (center.0 - x) + ux * (center.1 - y) < 0.0 {
                    -1.0
                } else {
                    1.0
                }
            });
            let offsets: &[f64] = match b.bond_order() {
                BondOrder::Double if ring.is_some() => &[0.0],
                BondOrder::Double => &[-0.5, 0.5],
                BondOrder::Triple => &[-1.0, 0.0, 1.0],
                BondOrder::Quadruple => &[-1.5, -0.5, 0.5, 1.5],
                _ => &[0.0],
            };
            write!(svg, "<g data-bond=\"{i}-{j}\">").unwrap();
            if let Some(wedge) = wedges.get(&(i, j)) {
                let (tip, end) = if wedge.center == i { (a, c) } else { (c, a) };
                let d = (end.0 - tip.0, end.1 - tip.1);
                let len = d.0.hypot_portable(d.1);
                let normal = (-d.1 / len * scale * 0.105, d.0 / len * scale * 0.105);
                write!(
                    svg,
                    "<g data-stereo=\"{}\" data-center=\"{}\" data-target=\"{}\">",
                    if wedge.solid { "wedge" } else { "hash" },
                    wedge.center,
                    wedge.target
                )
                .unwrap();
                if wedge.solid {
                    write!(svg,r##"<path d="M {:.2} {:.2} L {:.2} {:.2} L {:.2} {:.2} Z" fill="#243247" stroke="none"/>"##,tip.0,tip.1,end.0+normal.0,end.1+normal.1,end.0-normal.0,end.1-normal.1).unwrap();
                } else {
                    for k in 1..=7 {
                        let t = k as f64 / 7.0;
                        let q = (tip.0 + d.0 * t, tip.1 + d.1 * t);
                        line(
                            &mut svg,
                            (q.0 - normal.0 * t, q.1 - normal.1 * t),
                            (q.0 + normal.0 * t, q.1 + normal.1 * t),
                            "",
                        );
                    }
                }
                svg.push_str("</g></g>");
                continue;
            }
            for &off in offsets {
                line(
                    &mut svg,
                    (a.0 - uy * gap * off, a.1 + ux * gap * off),
                    (c.0 - uy * gap * off, c.1 + ux * gap * off),
                    if b.bond_order().is_dative() {
                        " stroke-dasharray=\"3 3\""
                    } else {
                        ""
                    },
                );
            }
            if (b.bond_order() == BondOrder::Aromatic && !aromatic_edges.contains(&(i, j)))
                || (b.bond_order() == BondOrder::Double && ring.is_some())
            {
                // A second dashed line preserves aromatic bond identity without kekulization.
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
                    if b.bond_order() == BondOrder::Aromatic {
                        " stroke-dasharray=\"2.5 3\""
                    } else {
                        ""
                    },
                );
            }
            svg.push_str("</g>");
        }
    }
    for ring in aromatic_rings {
        let center = ring.iter().fold((0.0, 0.0), |(x, y), &i| {
            (
                x + points[i].0 / ring.len() as f64,
                y + points[i].1 / ring.len() as f64,
            )
        });
        let mut inner = Vec::with_capacity(ring.len());
        let inset = if ring.iter().any(|&i| !labels[i].is_empty()) {
            (scale * 0.13).max(fs * 0.65)
        } else {
            scale * 0.13
        };
        // Intersect neighboring parallel offsets: one closed inset polygon,
        // with a continuous dash phase even at corners and fused-ring edges.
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
            "<path data-aromatic-ring=\"true\" stroke-dasharray=\"{dash:.3} {dash:.3}\" d=\""
        )
        .unwrap();
        for (k, &(x, y)) in inner.iter().enumerate() {
            write!(svg, "{} {x:.2} {y:.2} ", if k == 0 { "M" } else { "L" }).unwrap();
        }
        svg.push_str("Z\"/>");
    }
    write!(svg,"</g><g font-family=\"Arial, Helvetica, sans-serif\" font-size=\"{fs:.2}\" font-weight=\"500\" text-anchor=\"middle\" dominant-baseline=\"central\">").unwrap();
    for (i, label) in labels.iter().enumerate() {
        if label.is_empty() {
            continue;
        }
        let (x, y) = points[i];
        let x = x + shift[i] * fs;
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
        &mut svg,
        m,
        h,
        &visible,
        &points,
        &labels,
        &label_widths,
        fs,
    );
    svg.push_str("</svg>");
    (svg, points)
}
pub(super) fn highlight_layer<M: Molecule>(
    svg: &mut String,
    m: &M,
    h: &Highlights,
    visible: &[bool],
    points: &[(f64, f64)],
    scale: f64,
) {
    let shown = |i: usize| i < m.len() && visible[i];
    let mut atoms: rustc_hash::FxHashMap<usize, Rgb> = Default::default();
    for &(i, c) in &h.atoms {
        if shown(i) {
            atoms.insert(i, c);
        }
    }
    let mut bonds: Vec<((usize, usize), Rgb)> = Vec::new();
    let bonded = |i: usize, j: usize| m.atom_bonds()[i].iter().any(|b| b.target() == j);
    match &h.bonds {
        Some(list) => {
            for &((i, j), c) in list {
                if shown(i) && shown(j) && i != j && bonded(i, j) {
                    bonds.push(((i.min(j), i.max(j)), c));
                }
            }
        }
        None => {
            for (&i, &c) in &atoms {
                for b in &m.atom_bonds()[i] {
                    let j = b.target();
                    if i < j && atoms.get(&j) == Some(&c) {
                        bonds.push(((i, j), c));
                    }
                }
            }
        }
    }
    if atoms.is_empty() && bonds.is_empty() {
        return;
    }
    bonds.sort_unstable_by_key(|&(e, _)| e);
    bonds.dedup_by_key(|&mut (e, _)| e);
    let radius = positive(h.radius, 0.3) * scale;
    svg.push_str("<g data-highlights=\"true\" stroke-linecap=\"round\">");
    for ((i, j), c) in bonds {
        let (a, b) = (points[i], points[j]);
        write!(
            svg,
            r#"<path data-highlight-bond="{i}-{j}" d="M {:.2} {:.2} L {:.2} {:.2}" stroke="{}" stroke-width="{:.2}" fill="none"/>"#,
            a.0,
            a.1,
            b.0,
            b.1,
            c.hex(),
            radius * 1.6
        )
        .unwrap();
    }
    let mut order: Vec<_> = atoms.into_iter().collect();
    order.sort_unstable_by_key(|&(i, _)| i);
    for (i, c) in order {
        let (x, y) = points[i];
        write!(
            svg,
            r#"<circle data-highlight-atom="{i}" cx="{x:.2}" cy="{y:.2}" r="{radius:.2}" fill="{}" stroke="none"/>"#,
            c.hex()
        )
        .unwrap();
    }
    svg.push_str("</g>");
}
/// Escape a custom atom label, keeping `<sub>`/`<sup>` as sub- and superscripts.
pub(super) fn label_markup(text: &str) -> String {
    escape(text)
        .replace(
            "&lt;sub&gt;",
            "<tspan baseline-shift=\"sub\" font-size=\"70%\">",
        )
        .replace(
            "&lt;sup&gt;",
            "<tspan baseline-shift=\"super\" font-size=\"70%\">",
        )
        .replace("&lt;/sub&gt;", "</tspan>")
        .replace("&lt;/sup&gt;", "</tspan>")
}

pub(super) fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}
#[allow(clippy::too_many_arguments)]
pub(super) fn note_layer<M: Molecule>(
    svg: &mut String,
    m: &M,
    h: &Highlights,
    visible: &[bool],
    points: &[(f64, f64)],
    labels: &[String],
    label_widths: &[f64],
    fs: f64,
) {
    let notes: Vec<_> = h
        .atom_notes
        .iter()
        .filter(|(i, text)| *i < m.len() && visible[*i] && !text.is_empty())
        .collect();
    if notes.is_empty() {
        return;
    }
    let note_size = fs
        * if h.note_scale.is_finite() && h.note_scale > 0.0 {
            h.note_scale
        } else {
            0.6
        };
    write!(svg, "<g font-family=\"Arial, Helvetica, sans-serif\" font-size=\"{note_size:.2}\" fill=\"#5b6474\" text-anchor=\"middle\" dominant-baseline=\"central\">").unwrap();
    for (i, text) in notes {
        let i = *i;
        let (x, y) = points[i];
        // Bisect the widest gap between bonds; isolated atoms take the upper right.
        let mut angles: Vec<f64> = m.atom_bonds()[i]
            .iter()
            .map(|b| b.target())
            .filter(|&j| visible[j])
            .map(|j| (points[j].1 - y).atan2_portable(points[j].0 - x))
            .filter(|a| a.is_finite())
            .collect();
        angles.sort_by(f64::total_cmp);
        let tau = std::f64::consts::TAU;
        let angle = match angles.len() {
            0 => -std::f64::consts::FRAC_PI_4,
            1 => angles[0] + std::f64::consts::PI,
            n => (0..n)
                .map(|k| {
                    let next = if k + 1 == n {
                        angles[0] + tau
                    } else {
                        angles[k + 1]
                    };
                    (next - angles[k], angles[k])
                })
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(gap, start)| start + gap / 2.0)
                .unwrap(),
        };
        let d = (angle.cos_portable(), angle.sin_portable());
        let half = text.chars().count() as f64 * note_size * 0.3;
        let clearance = if labels[i].is_empty() {
            fs * 0.45
        } else {
            (fs * label_widths[i] * 0.5).max(fs * 0.5)
        };
        let reach = clearance + half.max(note_size * 0.5) + note_size * 0.15;
        write!(
            svg,
            r#"<text data-atom-note="{i}" x="{:.2}" y="{:.2}">{}</text>"#,
            x + d.0 * reach,
            y + d.1 * reach,
            escape(text)
        )
        .unwrap();
    }
    svg.push_str("</g>");
}
pub(super) fn line(svg: &mut String, a: (f64, f64), b: (f64, f64), extra: &str) {
    write!(
        svg,
        r#"<path d="M {:.2} {:.2} L {:.2} {:.2}"{extra}/>"#,
        a.0, a.1, b.0, b.1
    )
    .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prelude::*;
    fn mol(s: &str) -> MolecularGraph {
        let fragments = MolecularGraph::from_smiles(s).unwrap();
        MolecularGraph::combine(&fragments.iter().collect::<Vec<_>>())
    }

    #[test]
    fn deterministic_finite_and_complete() {
        for s in [
            "",
            "C",
            "[Na+]",
            "CCO",
            "C#N",
            "c1ccccc1",
            "c1ccc2ccccc2c1",
            "C1CCC2(CC1)CCCC2",
            "C1CC2CCC1C2",
            "[13CH3][O-]",
            "[H][H]",
            "CC.O",
        ] {
            let m = mol(s);
            let p = m.get_2d_coordinates();
            assert_eq!(p.len(), m.len(), "{s}");
            assert!(
                p.iter().all(|&(x, y)| x.is_finite() && y.is_finite()),
                "{s}"
            );
            assert_eq!(p, m.get_2d_coordinates(), "{s}");
            let svg = m.to_svg();
            assert_eq!(svg, m.to_svg());
            assert!(!svg.contains("NaN") && !svg.contains("inf"));
            let visible = visibility(&m);
            let bonds = (0..m.len())
                .filter(|&i| visible[i])
                .map(|i| {
                    m.atom_bonds()[i]
                        .iter()
                        .filter(|b| b.target() > i && visible[b.target()])
                        .count()
                })
                .sum::<usize>();
            assert_eq!(svg.matches("data-bond=").count(), bonds, "{s}");
        }
    }

    #[test]
    fn ring_and_chain_geometry() {
        for s in ["CCCCCC", "C1CCCCC1", "c1ccc2ccccc2c1", "C1CCC2(CC1)CCCC2"] {
            let m = mol(s);
            let p = m.get_2d_coordinates();
            let visible = visibility(&m);
            for i in 0..m.len() {
                if !visible[i] {
                    continue;
                }
                for b in &m.atom_bonds()[i] {
                    let j = b.target();
                    if !visible[j] {
                        continue;
                    }
                    let d = (p[i].0 - p[j].0).hypot_portable(p[i].1 - p[j].1);
                    assert!((d - 1.0).abs() < 1e-6, "{s}: bond {i}-{j} length {d}");
                }
            }
            for i in 0..m.len() {
                for j in i + 1..m.len() {
                    if visible[i] && visible[j] {
                        assert!(
                            (p[i].0 - p[j].0).hypot_portable(p[i].1 - p[j].1) > 0.5,
                            "{s}: overlap {i}-{j}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn chemical_labels_and_bonds() {
        let svg = mol("[13CH3][O-]").to_svg();
        assert!(svg.contains(">13</tspan>C"));
        assert!(svg.contains("−"));
        assert!(!svg.contains("<circle"));
        assert_eq!(mol("C#N").to_svg().matches("<path").count(), 3);
        assert_eq!(mol("C=C").to_svg().matches("<path").count(), 2);
        assert_eq!(
            mol("c1ccccc1").to_svg().matches("stroke-dasharray").count(),
            1
        );
        assert!(mol("O").to_svg().contains("OH<tspan"));
        assert!(mol("[2H]O").to_svg().contains(">2</tspan>H"));
    }

    #[test]
    fn fragments_remain_separate() {
        let m = mol("[Na+].[O-]C(=O)c1ccccc1");
        let svg = m.to_svg();
        assert!(svg.contains("Na<tspan") && svg.contains("−"));
        assert!(svg.matches("data-bond=").count() > 6);
        let p = m.get_2d_coordinates();
        assert!(p.iter().skip(1).all(|q| q.0 - p[0].0 >= 2.5 - 1e-8));
    }

    #[test]
    fn aromatic_interiors_are_closed_paths() {
        for (smiles, count) in [
            ("c1ccccc1", 1),
            ("c1ccc2ccccc2c1", 2),
            ("Cn1c(=O)c2c(ncn2C)n(C)c1=O", 2),
        ] {
            let svg = mol(smiles).to_svg();
            assert_eq!(svg.matches("data-aromatic-ring=").count(), count);
            assert_eq!(svg.matches("stroke-dasharray=").count(), count);
            for path in svg
                .split("<path")
                .filter(|p| p.contains("data-aromatic-ring="))
            {
                let element = path.split("/>").next().unwrap();
                assert!(element.ends_with("Z\""));
            }
        }
    }

    #[test]
    fn long_structures_are_horizontal() {
        for s in ["CCCCCCCC", "c1ccc2ccccc2c1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1"] {
            let m = mol(s);
            let p = m.get_2d_coordinates();
            let visible = visibility(&m);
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
            assert!(max.0 - min.0 > max.1 - min.1, "{s}");
        }
    }

    #[test]
    fn highlights_atoms_bonds_and_notes() {
        let m = mol("CCO");
        let plain = m.to_svg();
        assert_eq!(
            plain,
            m.to_svg_with_highlights(&DrawOptions::default(), &Highlights::default())
        );
        let green = Rgb(0, 160, 80);
        let h = Highlights {
            atoms: vec![(0, green), (1, green), (2, Rgb(0, 0, 255))],
            ..Default::default()
        };
        let svg = m.to_svg_with_highlights(&DrawOptions::default(), &h);
        assert_eq!(svg.matches("data-highlight-atom=").count(), 3);
        // Only the equal-coloured pair gets an implied bond band.
        assert!(svg.contains("data-highlight-bond=\"0-1\""));
        assert!(!svg.contains("data-highlight-bond=\"1-2\""));
        assert!(svg.contains("#00a050") && svg.contains("#0000ff"));
        // The layer is under the skeleton.
        assert!(svg.find("data-highlights").unwrap() < svg.find("data-bond=").unwrap());

        let none = Highlights {
            bonds: Some(vec![]),
            ..h.clone()
        };
        let svg = m.to_svg_with_highlights(&DrawOptions::default(), &none);
        assert!(!svg.contains("data-highlight-bond="));
        let explicit = Highlights {
            atoms: vec![],
            bonds: Some(vec![((2, 1), green), ((0, 2), green)]),
            ..Default::default()
        };
        let svg = m.to_svg_with_highlights(&DrawOptions::default(), &explicit);
        assert!(svg.contains("data-highlight-bond=\"1-2\""));
        assert_eq!(
            svg.matches("data-highlight-bond=").count(),
            1,
            "0-2 is not a bond"
        );

        // Folded hydrogens and out-of-range atoms are skipped, not panicking.
        let hidden = Highlights {
            atoms: vec![(5, green), (99, green)],
            atom_notes: vec![(99, "x".into())],
            ..Default::default()
        };
        assert_eq!(
            m.to_svg_with_highlights(&DrawOptions::default(), &hidden),
            plain
        );
    }

    #[test]
    fn atom_index_notes_are_escaped_and_finite() {
        let m = mol("c1ccccc1O");
        let h = Highlights::default().with_atom_indices(&m);
        let svg = m.to_svg_with_highlights(&DrawOptions::default(), &h);
        assert_eq!(svg.matches("data-atom-note=").count(), 7);
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
        let h = Highlights {
            atom_notes: vec![(0, "<R1&>".into())],
            ..Default::default()
        };
        let svg = mol("C").to_svg_with_highlights(&DrawOptions::default(), &h);
        assert!(svg.contains(">&lt;R1&amp;&gt;</text>"));
    }

    #[test]
    fn options_and_empty_viewport() {
        let o = DrawOptions {
            width: 0,
            height: 0,
            bond_length: f64::NAN,
            font_size: f64::INFINITY,
            stroke_width: -1.0,
            padding: f64::NAN,
            atom_colors: false,
            cleanup: false,
            coordinates: None,
            fold_stereo_hydrogens: false,
            avoid_wedge_targets: Vec::new(),
        };
        let svg = mol("CCO").to_svg_with_options(&o);
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
        assert!(svg.contains("viewBox=\"0 0 1 1\""));
        assert!(!svg.contains("#dc2626"));
    }
    #[test]
    fn supplied_coordinates_and_labels() {
        let m = mol("*CC(=O)O");
        let mut points = m.get_2d_coordinates();
        for p in &mut points {
            p.0 = -p.0;
        }
        let o = DrawOptions {
            coordinates: Some(points.clone()),
            ..Default::default()
        };
        let h = Highlights {
            atom_labels: vec![(0, "R".into()), (1, "<C>".into())],
            ..Default::default()
        };
        let (svg, drawn) = m.to_svg_with_positions(&o, &h);
        assert!(
            svg.contains(">R</text>") && svg.contains("&lt;C&gt;") && !svg.contains(">*</text>")
        );
        let h = Highlights {
            atom_labels: vec![(0, "R<sub>1</sub>".into())],
            ..Default::default()
        };
        let svg = m.to_svg_with_highlights(&DrawOptions::default(), &h);
        assert!(svg.contains("R<tspan baseline-shift=\"sub\" font-size=\"70%\">1</tspan>"));
        // Mirrored input stays mirrored: atom 0 now lies right of atom 1.
        assert!(drawn[0].0 > drawn[1].0);
        // A wrong-length list falls back to the generated layout.
        let bad = DrawOptions {
            coordinates: Some(vec![(0.0, 0.0)]),
            ..Default::default()
        };
        assert_eq!(m.to_svg_with_options(&bad), m.to_svg());
    }

    #[test]
    fn mirrored_coordinates_keep_configuration() {
        let m = mol("C[C@H](N)O");
        let mut points = m.get_2d_coordinates();
        let plain = m
            .to_svg_with_positions(&DrawOptions::default(), &Highlights::default())
            .0;
        for p in &mut points {
            p.0 = -p.0;
        }
        let o = DrawOptions {
            coordinates: Some(points),
            ..Default::default()
        };
        let mirrored = m.to_svg_with_options(&o);
        // The same bond is wedged and its kind flips with the mirror, so the
        // depicted configuration is unchanged.
        let wedges = |s: &str| -> Vec<(String, String)> {
            s.match_indices("<g data-stereo=\"")
                .map(|(k, _)| {
                    let rest = &s[k + 17..];
                    let kind = rest[..rest.find('"').unwrap()].to_string();
                    let target = rest.split("data-target=\"").nth(1).unwrap();
                    (target[..target.find('"').unwrap()].to_string(), kind)
                })
                .collect()
        };
        let (a, b) = (wedges(&plain), wedges(&mirrored));
        assert_eq!(a.len(), 1);
        assert_eq!(a.len(), b.len());
        assert_eq!(a[0].0, b[0].0);
        assert_ne!(a[0].1, b[0].1);
    }

    #[test]
    fn folded_stereo_hydrogens() {
        // C12-like centre: two ring bonds and an exocyclic OH; C9-like ring
        // fusion centre: three ring bonds. Only the first loses its hydrogen.
        let m = mol("O[C@@H]1CC[C@H]2CCCC[C@@H]2C1");
        let o = DrawOptions {
            fold_stereo_hydrogens: true,
            ..Default::default()
        };
        let plain = m.to_svg();
        let folded = m.to_svg_with_options(&o);
        let hs = |s: &str| s.matches(">H</text>").count();
        assert_eq!(hs(&plain), 3);
        assert_eq!(hs(&folded), 2);
        // Every stereocentre still carries a wedge.
        assert_eq!(folded.matches("<g data-stereo=").count(), 3);
        // The wedge on the carbinol centre now sits on the C-O bond.
        assert!(folded.contains("data-center=\"1\" data-target=\"0\""));
    }

    #[test]
    fn wedges_avoid_listed_targets() {
        // Atom 1 is assigned; atom 3 is stereogenic but unassigned. Without
        // guidance the wedge on 1 may end at 3; listing 3 moves it elsewhere.
        let m = mol("C[C@H](N)C(O)CC");
        let o = DrawOptions {
            avoid_wedge_targets: vec![3],
            ..Default::default()
        };
        let svg = m.to_svg_with_options(&o);
        assert_eq!(svg.matches("<g data-stereo=").count(), 1);
        assert!(!svg.contains("data-center=\"1\" data-target=\"3\""));
    }

    #[test]
    fn long_terminal_labels_run_away_from_the_bond() {
        let m = mol("CC(=O)[O-]");
        let h = Highlights {
            atom_labels: vec![(3, "OH/O<sup>-</sup>".into())],
            ..Default::default()
        };
        let (svg, p) = m.to_svg_with_positions(&DrawOptions::default(), &h);
        let k = svg.find("data-atom=\"3\" x=\"").unwrap() + 17;
        let x: f64 = svg[k..k + svg[k..].find('"').unwrap()].parse().unwrap();
        // The text centre moves away from the carbonyl carbon.
        assert!((x - p[3].0).abs() > 5.0);
        assert_eq!((x - p[3].0).signum(), (p[3].0 - p[1].0).signum());
    }
}
