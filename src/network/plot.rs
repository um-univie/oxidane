//! Reaction networks drawn as layered bipartite graphs.
//!
//! Species are cards (skeletal structure from oxidane, SMILES underneath) and
//! reactions are small dots between them; edges run reactant -> reaction ->
//! product. Species sit in columns by generation: the start species first,
//! then everything one reaction away, and so on, with each reaction between
//! the columns of its reactants and products. Within a column, barycentre
//! sweeps order the nodes to cut crossings, and a few relaxation passes pull
//! each node towards its neighbours so most edges run nearly straight.
//!
//! The spec is plain data (serde), built in Rust or read from JSON; the
//! output is one self-contained SVG with hover titles on every node.

use crate::molecule::canonical::CanonicalMolecule;
use crate::molecule::draw::DrawOptions;
use crate::network::NetworkError;
use crate::xml::escape;
use serde::Deserialize;
use std::fmt::Write;

/// Light or dark surface.
#[derive(Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum Theme {
    #[default]
    Light,
    Dark,
}

/// Categorical slots, light surface. The order is the colour-blind-safety
/// mechanism (adjacent pairs separate under CVD simulation); never cycle it.
pub const SERIES_LIGHT: [&str; 8] = [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
];
/// The same eight hues stepped for the dark surface.
pub const SERIES_DARK: [&str; 8] = [
    "#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767",
];

#[derive(Deserialize, Debug, Default)]
#[serde(default)]
pub struct NetworkSpec {
    pub title: Option<String>,
    pub subtitle: Option<String>,
    pub species: Vec<SpeciesNode>,
    pub reactions: Vec<ReactionNode>,
    /// Names of the colour groups, indexed by `ReactionNode::group`.
    pub groups: Vec<String>,
    /// Draw skeletal structures (otherwise SMILES chips).
    pub structures: bool,
    pub theme: Theme,
}

#[derive(Deserialize, Debug, Default, Clone)]
#[serde(default)]
pub struct SpeciesNode {
    pub smiles: String,
    pub label: Option<String>,
    pub start: bool,
    /// Side species (formaldehyde, water, ...): no card and no edges; each
    /// reaction names them at its dot instead.
    pub side: bool,
    /// Optional amount, finite and not negative, drawn as a bar under the
    /// card.
    pub abundance: Option<f64>,
}

#[derive(Deserialize, Debug, Default, Clone)]
#[serde(default)]
pub struct ReactionNode {
    pub reactants: Vec<usize>,
    pub products: Vec<usize>,
    /// Shown on hover.
    pub label: Option<String>,
    /// Colour group (rule or reaction class), in legend order.
    pub group: Option<usize>,
    /// Optional edge weight (flux), finite and not negative; widths scale
    /// with it.
    pub weight: Option<f64>,
}

const CARD_W: f64 = 132.0;
const CARD_H: f64 = 104.0;
const CHIP_H: f64 = 26.0;
const DOT_R: f64 = 5.5;
const COL_GAP: f64 = 46.0;
const ROW_GAP: f64 = 16.0;
const MARGIN: f64 = 24.0;

struct Palette {
    surface: &'static str,
    card: &'static str,
    border: &'static str,
    start_border: &'static str,
    primary: &'static str,
    secondary: &'static str,
    muted: &'static str,
    series: [&'static str; 8],
}

fn palette(theme: Theme) -> Palette {
    match theme {
        Theme::Light => Palette {
            surface: "#fcfcfb",
            card: "#ffffff",
            border: "#e1e0d9",
            start_border: "#52514e",
            primary: "#0b0b0b",
            secondary: "#52514e",
            muted: "#898781",
            series: SERIES_LIGHT,
        },
        // Cards stay light so structures keep their ink; the page goes dark.
        Theme::Dark => Palette {
            surface: "#1a1a19",
            card: "#f0efec",
            border: "#383835",
            start_border: "#c3c2b7",
            primary: "#f0efec",
            secondary: "#c3c2b7",
            muted: "#898781",
            series: SERIES_DARK,
        },
    }
}

/// Generation of every species: start species are 0, and a product is one
/// more than the latest-made reactant of the earliest reaction forming it.
fn species_ranks(spec: &NetworkSpec) -> Vec<usize> {
    let n = spec.species.len();
    let mut rank: Vec<Option<usize>> = spec
        .species
        .iter()
        .map(|s| (s.start || s.side).then_some(0))
        .collect();
    if spec.species.iter().all(|s| !s.start) {
        // No start given: species no reaction makes are the sources.
        let made: std::collections::HashSet<usize> = spec
            .reactions
            .iter()
            .flat_map(|r| r.products.iter().copied())
            .collect();
        for (i, r) in rank.iter_mut().enumerate() {
            if !made.contains(&i) {
                *r = Some(0);
            }
        }
        if rank.iter().all(Option::is_none) && n > 0 {
            rank[0] = Some(0);
        }
    }
    loop {
        let mut changed = false;
        for r in &spec.reactions {
            let Some(level) = r
                .reactants
                .iter()
                .map(|&i| rank.get(i).copied().flatten())
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let level = level.into_iter().max().unwrap_or(0) + 1;
            for &p in &r.products {
                if p < n && rank[p].is_none_or(|old| level < old) {
                    rank[p] = Some(level);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    // Species no ranked reaction reaches go first.
    rank.into_iter().map(|r| r.unwrap_or(0)).collect()
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Species(usize),
    Reaction(usize),
}

struct Node {
    kind: Kind,
    col: usize,
    w: f64,
    h: f64,
    x: f64,
    y: f64,
    order: f64,
}

/// Renders the network to a standalone SVG string.
///
/// # Errors
/// If a reaction names a species index out of range, an amount or weight is
/// negative or not finite, or `structures` is set and a SMILES does not parse.
pub fn render_network(spec: &NetworkSpec) -> Result<String, NetworkError> {
    let ns = spec.species.len();
    let amounts = spec.species.iter().filter_map(|s| s.abundance);
    let weights = spec.reactions.iter().filter_map(|r| r.weight);
    if let Some(bad) = amounts
        .chain(weights)
        .find(|v| !v.is_finite() || v.is_sign_negative() && *v != 0.0)
    {
        return Err(NetworkError::Invalid(format!(
            "an amount or weight is {bad}, not a finite number from 0 up"
        )));
    }
    for (k, r) in spec.reactions.iter().enumerate() {
        if r.reactants.iter().chain(&r.products).any(|&i| i >= ns) {
            return Err(NetworkError::Invalid(format!(
                "reaction {k} refers to a species index out of range"
            )));
        }
    }
    let pal = palette(spec.theme);
    let ranks = species_ranks(spec);
    let side = |i: usize| spec.species[i].side;
    let (card_w, card_h) = if spec.structures {
        (CARD_W, CARD_H)
    } else {
        (0.0, CHIP_H)
    };

    // Nodes: species in even columns, reactions in odd ones.
    let mut nodes: Vec<Node> = Vec::new();
    for (i, s) in spec.species.iter().enumerate() {
        let w = if spec.structures {
            card_w
        } else {
            (s.label.as_deref().unwrap_or(&s.smiles).chars().count() as f64 * 7.4 + 22.0).max(44.0)
        };
        nodes.push(Node {
            kind: Kind::Species(i),
            col: 2 * ranks[i],
            w,
            h: card_h,
            x: 0.0,
            y: 0.0,
            order: i as f64,
        });
    }
    for (k, r) in spec.reactions.iter().enumerate() {
        let level = r
            .reactants
            .iter()
            .filter(|&&i| !side(i))
            .map(|&i| ranks[i])
            .max()
            .unwrap_or(0);
        let made = r
            .products
            .iter()
            .filter(|&&i| !side(i))
            .map(|&i| ranks[i])
            .max()
            .unwrap_or(0);
        // Forward reactions sit right of their reactants; a reaction back to
        // older species (retro-aldol, reverse isomerisation) sits just left
        // of them, so its edges stay short.
        let col = if made < level {
            2 * level - 1
        } else {
            2 * level + 1
        };
        // The column also has to hold the side-species tags of the dot.
        let tag_chars = [&r.reactants, &r.products]
            .iter()
            .map(|list| {
                list.iter()
                    .filter(|&&i| side(i))
                    .map(|&i| {
                        let s = &spec.species[i];
                        s.label.as_deref().unwrap_or(&s.smiles).chars().count() + 4
                    })
                    .sum::<usize>()
            })
            .max()
            .unwrap_or(0);
        nodes.push(Node {
            kind: Kind::Reaction(k),
            col,
            w: (2.0 * DOT_R).max(tag_chars as f64 * 5.6),
            // Tags sit above and below the dot; keep them clear of the
            // neighbours' tags.
            h: if tag_chars > 0 {
                2.0 * DOT_R + 26.0
            } else {
                2.0 * DOT_R
            },
            x: 0.0,
            y: 0.0,
            order: k as f64,
        });
    }
    let node_of_species = |i: usize| i;
    let node_of_reaction = |k: usize| ns + k;
    // Undirected adjacency for ordering and placement.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
    for (k, r) in spec.reactions.iter().enumerate() {
        for &i in r.reactants.iter().chain(&r.products).filter(|&&i| !side(i)) {
            adj[node_of_reaction(k)].push(node_of_species(i));
            adj[node_of_species(i)].push(node_of_reaction(k));
        }
    }
    let shown = |i: usize| i >= ns || !side(i);
    let ncols = nodes
        .iter()
        .enumerate()
        .filter(|(i, _)| shown(*i))
        .map(|(_, n)| n.col)
        .max()
        .map_or(0, |c| c + 1);
    let mut columns: Vec<Vec<usize>> = vec![Vec::new(); ncols];
    for (i, n) in nodes.iter().enumerate() {
        if shown(i) {
            columns[n.col].push(i);
        }
    }

    // Barycentre sweeps, alternating direction.
    for sweep in 0..16 {
        let forward = sweep % 2 == 0;
        let cols: Vec<usize> = if forward {
            (0..ncols).collect()
        } else {
            (0..ncols).rev().collect()
        };
        for c in cols {
            let mut keyed: Vec<(f64, usize)> = columns[c]
                .iter()
                .map(|&i| {
                    let nb: Vec<f64> = adj[i]
                        .iter()
                        .filter(|&&j| {
                            if forward {
                                nodes[j].col < c
                            } else {
                                nodes[j].col > c
                            }
                        })
                        .map(|&j| nodes[j].order)
                        .collect();
                    let key = if nb.is_empty() {
                        nodes[i].order
                    } else {
                        nb.iter().sum::<f64>() / nb.len() as f64
                    };
                    (key, i)
                })
                .collect();
            keyed.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
            for (pos, &(_, i)) in keyed.iter().enumerate() {
                nodes[i].order = pos as f64;
            }
            columns[c] = keyed.into_iter().map(|(_, i)| i).collect();
        }
    }

    // x: column by column; columns without species are narrow.
    let mut x = MARGIN;
    let mut col_x = vec![0.0; ncols];
    for c in 0..ncols {
        let width = columns[c]
            .iter()
            .map(|&i| nodes[i].w)
            .fold(2.0 * DOT_R, f64::max);
        col_x[c] = x + width / 2.0;
        x += width + COL_GAP;
    }
    let total_w = x - COL_GAP + MARGIN;

    // y: stack each column, then relax towards neighbours keeping the order.
    let gap = if spec.structures { ROW_GAP } else { 10.0 };
    for c in 0..ncols {
        let mut y = 0.0;
        for &i in &columns[c] {
            nodes[i].x = col_x[c];
            nodes[i].y = y + nodes[i].h / 2.0;
            y += nodes[i].h + gap;
        }
    }
    for _ in 0..40 {
        for ids in columns.iter().take(ncols) {
            let targets: Vec<f64> = ids
                .iter()
                .map(|&i| {
                    if adj[i].is_empty() {
                        nodes[i].y
                    } else {
                        adj[i].iter().map(|&j| nodes[j].y).sum::<f64>() / adj[i].len() as f64
                    }
                })
                .collect();
            // Keep the order, push overlapping nodes apart, then recentre the
            // column on its targets so the pushing does not drift it down.
            let mut ys = targets.clone();
            for k in 1..ids.len() {
                let min = ys[k - 1] + (nodes[ids[k - 1]].h + nodes[ids[k]].h) / 2.0 + gap;
                ys[k] = ys[k].max(min);
            }
            let shift =
                (targets.iter().sum::<f64>() - ys.iter().sum::<f64>()) / ids.len().max(1) as f64;
            for (k, &i) in ids.iter().enumerate() {
                nodes[i].y = ys[k] + shift;
            }
        }
    }
    let visible: Vec<&Node> = nodes
        .iter()
        .enumerate()
        .filter(|(i, _)| shown(*i))
        .map(|(_, n)| n)
        .collect();
    let top = visible
        .iter()
        .map(|n| n.y - n.h / 2.0 - 14.0)
        .fold(f64::INFINITY, f64::min);
    let bottom = visible
        .iter()
        .map(|n| {
            n.y + n.h / 2.0
                + if matches!(n.kind, Kind::Species(_)) {
                    18.0
                } else {
                    14.0
                }
        })
        .fold(f64::NEG_INFINITY, f64::max);
    let (top, bottom) = if visible.is_empty() {
        (0.0, 0.0)
    } else {
        (top, bottom)
    };

    // Header and legend.
    let groups: Vec<(usize, &String)> = spec.groups.iter().enumerate().collect();
    let mut header = MARGIN;
    let mut head = String::new();
    if let Some(t) = &spec.title {
        writeln!(
            head,
            r#"<text x="{MARGIN}" y="{}" font-size="17" font-weight="600" fill="{}">{}</text>"#,
            header + 14.0,
            pal.primary,
            escape(t)
        )
        .unwrap();
        header += 26.0;
    }
    if let Some(t) = &spec.subtitle {
        writeln!(
            head,
            r#"<text x="{MARGIN}" y="{}" font-size="13" fill="{}">{}</text>"#,
            header + 12.0,
            pal.secondary,
            escape(t)
        )
        .unwrap();
        header += 22.0;
    }
    let color = |g: Option<usize>| match g {
        Some(i) if i < 8 => pal.series[i],
        _ => pal.muted,
    };
    if groups.len() > 1 {
        let mut lx = MARGIN;
        let mut ly = header + 12.0;
        for &(id, name) in &groups {
            let w = name.chars().count() as f64 * 7.0 + 34.0;
            if lx + w > total_w.max(560.0) - MARGIN && lx > MARGIN {
                lx = MARGIN;
                ly += 20.0;
            }
            writeln!(
                head,
                r#"<circle cx="{}" cy="{}" r="{DOT_R}" fill="{}"/><text x="{}" y="{}" font-size="12" fill="{}" dominant-baseline="central">{}</text>"#,
                lx + DOT_R,
                ly,
                color(Some(id)),
                lx + 2.0 * DOT_R + 6.0,
                ly,
                pal.secondary,
                escape(name)
            )
            .unwrap();
            lx += w;
        }
        header = ly + 18.0;
    }
    if header > MARGIN {
        header += 8.0;
    }
    let dy = header - top;
    for n in nodes.iter_mut() {
        n.y += dy;
    }
    let total_h = bottom + dy + MARGIN;
    let width = total_w.max(560.0);

    let mut svg = String::new();
    writeln!(
        svg,
        r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w:.0}" height="{h:.0}" viewBox="0 0 {w:.0} {h:.0}" role="img" aria-label="{t}" style="max-width:100%;height:auto" font-family="Inter, system-ui, -apple-system, &quot;Segoe UI&quot;, Helvetica, Arial, sans-serif"><title>{t}</title>"#,
        w = width,
        h = total_h,
        t = escape(spec.title.as_deref().unwrap_or("Reaction network"))
    )
    .unwrap();
    writeln!(
        svg,
        r#"<rect width="100%" height="100%" fill="{}"/>"#,
        pal.surface
    )
    .unwrap();
    svg.push_str(&head);

    // Edge widths scale with weights when given.
    let wmax = spec
        .reactions
        .iter()
        .filter_map(|r| r.weight)
        .fold(0.0, f64::max);
    let width_of = |r: &ReactionNode| match (r.weight, wmax > 0.0) {
        (Some(w), true) => 1.0 + 4.0 * (w / wmax).sqrt(),
        _ => 1.4,
    };
    writeln!(
        svg,
        r#"<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse" markerUnits="userSpaceOnUse"><path d="M0,1 L9,5 L0,9 z" fill="context-stroke"/></marker></defs>"#
    )
    .unwrap();
    svg.push_str("<g fill=\"none\" stroke-linecap=\"round\">\n");
    // Every edge joins a species card to a reaction dot, at the sides that
    // face each other, and leaves both horizontally towards the other end.
    struct Edge {
        species: usize,
        reaction: usize,
        product: bool,
        /// Which side of the card: true for the right one.
        right: bool,
    }
    let mut edges: Vec<Edge> = Vec::new();
    for (k, r) in spec.reactions.iter().enumerate() {
        let rn = &nodes[node_of_reaction(k)];
        for (list, product) in [(&r.reactants, false), (&r.products, true)] {
            for &i in list.iter().filter(|&&i| !side(i)) {
                let s = &nodes[node_of_species(i)];
                edges.push(Edge {
                    species: i,
                    reaction: k,
                    product,
                    right: rn.x > s.x,
                });
            }
        }
    }
    // Spread the edges at each side of a card over part of its height, in
    // the order of the reactions they lead to, so they leave without
    // crossing.
    let mut port_y = vec![0.0; edges.len()];
    let mut by_side: std::collections::BTreeMap<(usize, bool), Vec<usize>> = Default::default();
    for (e, edge) in edges.iter().enumerate() {
        by_side
            .entry((edge.species, edge.right))
            .or_default()
            .push(e);
    }
    for ((i, _), mut ids) in by_side {
        let s = &nodes[node_of_species(i)];
        ids.sort_by(|&a, &b| {
            let ya = nodes[node_of_reaction(edges[a].reaction)].y;
            let yb = nodes[node_of_reaction(edges[b].reaction)].y;
            ya.partial_cmp(&yb).unwrap().then(a.cmp(&b))
        });
        let span = (s.h - 20.0).max(0.0).min(7.0 * (ids.len() as f64 - 1.0));
        for (pos, &e) in ids.iter().enumerate() {
            port_y[e] = if ids.len() > 1 {
                s.y - span / 2.0 + span * pos as f64 / (ids.len() - 1) as f64
            } else {
                s.y
            };
        }
    }
    for (e, edge) in edges.iter().enumerate() {
        let r = &spec.reactions[edge.reaction];
        let rn = &nodes[node_of_reaction(edge.reaction)];
        let s = &nodes[node_of_species(edge.species)];
        let card_x = if edge.right {
            s.x + s.w / 2.0
        } else {
            s.x - s.w / 2.0
        };
        let dot_x = if edge.right {
            rn.x - DOT_R
        } else {
            rn.x + DOT_R
        };
        // Products end at the card, one unit short so the arrow head shows.
        let ((x1, y1), (x2, y2)) = if edge.product {
            let end = card_x + if edge.right { 1.0 } else { -1.0 };
            ((dot_x, rn.y), (end, port_y[e]))
        } else {
            ((card_x, port_y[e]), (dot_x, rn.y))
        };
        let direction = (x2 - x1).signum();
        let reach = (x2 - x1).abs() / 2.0;
        let (c1, c2) = (x1 + direction * reach, x2 - direction * reach);
        writeln!(
            svg,
            r#"<path d="M{x1:.1},{y1:.1} C{c1:.1},{y1:.1} {c2:.1},{y2:.1} {x2:.1},{y2:.1}" stroke="{}" stroke-width="{:.2}" stroke-opacity="0.75"{}/>"#,
            color(r.group),
            width_of(r),
            if edge.product {
                r#" marker-end="url(#arrow)""#
            } else {
                ""
            }
        )
        .unwrap();
    }
    svg.push_str("</g>\n");

    // Reaction dots with hover text.
    for (k, r) in spec.reactions.iter().enumerate() {
        let n = &nodes[node_of_reaction(k)];
        let text = r.label.clone().unwrap_or_else(|| {
            let side = |ix: &[usize]| {
                ix.iter()
                    .map(|&i| spec.species[i].smiles.as_str())
                    .collect::<Vec<_>>()
                    .join(" + ")
            };
            format!("{} → {}", side(&r.reactants), side(&r.products))
        });
        writeln!(
            svg,
            r#"<g><title>{}</title><circle cx="{:.1}" cy="{:.1}" r="{}" fill="{}" stroke="{}" stroke-width="2"/></g>"#,
            escape(&text),
            n.x,
            n.y,
            DOT_R,
            color(r.group),
            pal.surface
        )
        .unwrap();
        // Side species as small tags: consumed above the dot, released below.
        let tag = |ix: &[usize], prefix: &str| {
            let mut names: Vec<(String, usize)> = Vec::new();
            for &i in ix.iter().filter(|&&i| side(i)) {
                let name = spec.species[i]
                    .label
                    .clone()
                    .unwrap_or_else(|| spec.species[i].smiles.clone());
                match names.iter_mut().find(|(n, _)| *n == name) {
                    Some((_, count)) => *count += 1,
                    None => names.push((name, 1)),
                }
            }
            let parts: Vec<String> = names
                .into_iter()
                .map(|(n, c)| if c > 1 { format!("{c} {n}") } else { n })
                .collect();
            (!parts.is_empty()).then(|| format!("{prefix}{}", parts.join(" + ")))
        };
        for (text, dy) in [
            (tag(&r.reactants, "+ "), -DOT_R - 4.0),
            (tag(&r.products, "→ "), DOT_R + 11.0),
        ] {
            if let Some(t) = text {
                writeln!(
                    svg,
                    r#"<text x="{:.1}" y="{:.1}" font-size="10" text-anchor="middle" fill="{}" stroke="{}" stroke-width="3" paint-order="stroke">{}</text>"#,
                    n.x,
                    n.y + dy,
                    pal.secondary,
                    pal.surface,
                    escape(&t)
                )
                .unwrap();
            }
        }
    }

    // Species cards.
    let amax = spec
        .species
        .iter()
        .filter_map(|s| s.abundance)
        .fold(0.0, f64::max);
    // Drawn at twice the card size, so every structure shares one bond length
    // (oxidane shrinks only what does not fit) and scales down crisply.
    // oxidane reserves 2.2 font sizes on every side for labels, so the
    // canvas is large and the font modest: up to C4-C5 sugars keep the full
    // bond length, and all cards share one scale.
    let draw = DrawOptions {
        width: (1.9 * (CARD_W - 8.0)) as u32,
        height: (1.9 * (CARD_H - 24.0)) as u32,
        bond_length: 40.0,
        font_size: 14.0,
        stroke_width: 2.0,
        padding: 10.0,
        cleanup: true,
        ..Default::default()
    };
    for (i, s) in spec.species.iter().enumerate() {
        if s.side {
            continue;
        }
        let n = &nodes[node_of_species(i)];
        let (x0, y0) = (n.x - n.w / 2.0, n.y - n.h / 2.0);
        let label = s.label.clone().unwrap_or_else(|| s.smiles.clone());
        let hover = match s.abundance {
            Some(a) => format!(
                "{} ({}: {a:.4})",
                s.smiles,
                if s.start { "start" } else { "amount" }
            ),
            None => s.smiles.clone(),
        };
        let border = if s.start {
            pal.start_border
        } else {
            pal.border
        };
        let bw = if s.start { 1.6 } else { 1.0 };
        writeln!(svg, r#"<g><title>{}</title>"#, escape(&hover)).unwrap();
        writeln!(
            svg,
            r#"<rect x="{x0:.1}" y="{y0:.1}" width="{:.1}" height="{:.1}" rx="8" fill="{}" stroke="{border}" stroke-width="{bw}"/>"#,
            n.w, n.h, pal.card
        )
        .unwrap();
        if spec.structures {
            let mol = CanonicalMolecule::from_smiles(&s.smiles)
                .map_err(|e| NetworkError::Smiles(format!("{}: {e}", s.smiles)))?;
            let inner = mol.to_svg_with_options(&draw);
            // Nest the depiction, scaled into the upper part of the card.
            let inner = inner.replacen(
                "<svg ",
                &format!(
                    r#"<svg x="{:.1}" y="{:.1}" width="{:.1}" height="{:.1}" "#,
                    x0 + 4.0,
                    y0 + 2.0,
                    n.w - 8.0,
                    n.h - 24.0
                ),
                1,
            );
            let inner = strip_size(&inner);
            svg.push_str(&inner);
            let shown: String = if label.chars().count() > 20 {
                label.chars().take(19).chain(['…']).collect()
            } else {
                label.clone()
            };
            writeln!(
                svg,
                r#"<text x="{:.1}" y="{:.1}" font-size="10.5" text-anchor="middle" fill="{}">{}</text>"#,
                n.x,
                y0 + n.h - 8.0,
                if spec.theme == Theme::Dark { "#52514e" } else { pal.secondary },
                escape(&shown)
            )
            .unwrap();
        } else {
            writeln!(
                svg,
                r##"<text x="{:.1}" y="{:.1}" font-size="12" text-anchor="middle" dominant-baseline="central" fill="#0b0b0b">{}</text>"##,
                n.x,
                n.y,
                escape(&label)
            )
            .unwrap();
        }
        if let Some(a) = s.abundance.filter(|_| amax > 0.0) {
            let frac = (a / amax).clamp(0.0, 1.0);
            writeln!(
                svg,
                r#"<rect x="{x0:.1}" y="{:.1}" width="{:.1}" height="4" rx="2" fill="{}" opacity="0.25"/><rect x="{x0:.1}" y="{:.1}" width="{:.1}" height="4" rx="2" fill="{}"/>"#,
                y0 + n.h + 5.0,
                n.w,
                pal.series[0],
                y0 + n.h + 5.0,
                (n.w * frac).max(if a > 0.0 { 3.0 } else { 0.0 }),
                pal.series[0]
            )
            .unwrap();
        }
        svg.push_str("</g>\n");
    }
    svg.push_str("</svg>\n");
    Ok(svg)
}

/// The nested depiction keeps its viewBox but takes the size set on it: drop
/// its own (second) width/height attributes.
fn strip_size(svg: &str) -> String {
    let Some(end) = svg.find('>') else {
        return svg.to_string();
    };
    let (head, rest) = svg.split_at(end);
    let mut seen = std::collections::HashMap::new();
    let mut out = String::new();
    for part in head.split(' ') {
        let key = part.split('=').next().unwrap_or("");
        if key == "width" || key == "height" {
            let count = seen.entry(key.to_string()).or_insert(0);
            *count += 1;
            if *count > 1 {
                continue;
            }
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(part);
    }
    out + rest
}

impl NetworkSpec {
    /// Reads a spec from JSON; every field may be left out.
    ///
    /// # Errors
    /// If the text is not JSON or a field has the wrong type.
    pub fn from_json(spec: &str) -> Result<Self, NetworkError> {
        Ok(serde_json::from_str(spec)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(structures: bool) -> NetworkSpec {
        let sp = |s: &str, start: bool| SpeciesNode {
            smiles: s.into(),
            start,
            ..Default::default()
        };
        NetworkSpec {
            title: Some("Aldol".into()),
            structures,
            species: vec![
                sp("C=O", true),
                sp("OCC=O", true),
                sp("OCC(O)C=O", false),
                sp("OCC(=O)CO", false),
            ],
            groups: vec!["aldol".into(), "isom".into()],
            reactions: vec![
                ReactionNode {
                    reactants: vec![0, 1],
                    products: vec![2],
                    group: Some(0),
                    ..Default::default()
                },
                ReactionNode {
                    reactants: vec![2],
                    products: vec![3],
                    group: Some(1),
                    ..Default::default()
                },
                ReactionNode {
                    reactants: vec![3],
                    products: vec![2],
                    group: Some(1),
                    ..Default::default()
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn ranks_follow_generations() {
        assert_eq!(species_ranks(&spec(true)), vec![0, 0, 1, 2]);
    }

    #[test]
    fn renders_cards_dots_and_legend() {
        for structures in [true, false] {
            let svg = render_network(&spec(structures)).unwrap();
            assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
            assert_eq!(
                svg.matches("<circle").count(),
                3 + 2,
                "three reaction dots, two legend dots"
            );
            assert!(svg.contains("aldol") && svg.contains("isom"));
            assert_eq!(svg.matches("Molecular structure").count() > 0, structures);
        }
    }

    #[test]
    fn side_species_become_tags() {
        let mut s = spec(true);
        s.species[0].side = true;
        s.species[0].label = Some("HCHO".into());
        let svg = render_network(&s).unwrap();
        assert!(svg.contains("+ HCHO"));
        assert_eq!(species_ranks(&s), vec![0, 0, 1, 2]);
    }

    #[test]
    fn nothing_to_draw_is_an_empty_page() {
        let mut hidden = spec(false);
        hidden.reactions.clear();
        hidden.species.iter_mut().for_each(|s| s.side = true);
        for spec in [NetworkSpec::default(), hidden] {
            let svg = render_network(&spec).unwrap();
            assert!(!svg.contains("inf") && !svg.contains("NaN"), "{svg}");
        }
    }

    #[test]
    fn negative_and_unbounded_numbers_are_errors() {
        for bad in [-1.0, f64::NAN, f64::INFINITY] {
            let mut s = spec(false);
            s.reactions[0].weight = Some(bad);
            assert!(render_network(&s).is_err());
            let mut s = spec(false);
            s.species[0].abundance = Some(bad);
            assert!(render_network(&s).is_err());
        }
    }

    #[test]
    fn bad_index_is_an_error() {
        let mut s = spec(false);
        s.reactions[0].products = vec![9];
        assert!(render_network(&s).is_err());
    }
}
