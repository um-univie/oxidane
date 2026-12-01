//! Ring completeness as a search constraint.
//!
//! Under [`super::McsOptions::complete_rings_only`] a ring bond is kept only
//! while some whole ring through it is kept. The searches apply that rule
//! to finished mappings, but their bound counts every bond still available,
//! so it stays loose: a ring with a bond that can no longer be matched
//! still counts in full. Cholesterol against cholestanone is the clear case:
//! the C=C ring of cholesterol has no partner, yet without this every bond
//! of that ring keeps the bound up and the search proves nothing until it
//! has tried them all.
//!
//! [`RingSets::settle`] drops such bonds while searching. A bond is *alive*
//! while it is mapped or still a candidate; a ring with a bond that is not
//! alive can never be whole, and a ring bond all of whose rings are dead can
//! never be kept, so it is not alive either. Repeating until nothing changes
//! leaves exactly the bonds that can still count.

use super::graph::Graph;
use super::line_graph::LineGraph;
use rustc_hash::FxHashMap;

/// One graph searched, its line graph, and its rings as bonds in the source
/// molecule's atom indices (as `smallest_rings` gives them).
pub(super) type RingSource<'a> = (&'a Graph, &'a LineGraph, &'a [Vec<(usize, usize)>]);

/// The rings of each graph searched, as line-graph vertices (bonds).
pub(super) struct RingSets {
    /// `rings[g][r]`: the bonds of ring `r` of graph `g`, or `None` when a
    /// bond of that ring is missing from the graph (a core that lost it).
    rings: Vec<Vec<Option<Vec<usize>>>>,
    /// `of[g][x]`: the rings of graph `g` through bond `x`.
    of: Vec<Vec<Vec<usize>>>,
}

impl RingSets {
    /// The rings of every graph in `graphs`.
    pub fn new(graphs: &[RingSource<'_>]) -> Self {
        let mut rings = Vec::with_capacity(graphs.len());
        let mut of = Vec::with_capacity(graphs.len());
        for &(graph, line, ring_edges) in graphs {
            let index: FxHashMap<(usize, usize), usize> = line
                .endpoints
                .iter()
                .enumerate()
                .map(|(i, &(a, b))| {
                    let (a, b) = (graph.original_index[a], graph.original_index[b]);
                    ((a.min(b), a.max(b)), i)
                })
                .collect();
            let mut through = vec![Vec::new(); line.endpoints.len()];
            let mut these = Vec::with_capacity(ring_edges.len());
            for (r, edges) in ring_edges.iter().enumerate() {
                // Every bond of the ring that the graph has belongs to it,
                // even if the ring as a whole is gone.
                let bonds: Vec<Option<usize>> =
                    edges.iter().map(|edge| index.get(edge).copied()).collect();
                for &bond in bonds.iter().flatten() {
                    through[bond].push(r);
                }
                these.push(bonds.into_iter().collect::<Option<Vec<usize>>>());
            }
            rings.push(these);
            of.push(through);
        }
        Self { rings, of }
    }

    /// Clears `alive[g][x]` for every bond that can no longer be kept, given
    /// which bonds are alive now.
    pub fn settle(&self, alive: &mut [Vec<bool>]) {
        for (g, alive) in alive.iter_mut().enumerate() {
            let rings = &self.rings[g];
            let mut dead: Vec<bool> = vec![false; rings.len()];
            loop {
                let mut changed = false;
                for (r, ring) in rings.iter().enumerate() {
                    if !dead[r]
                        && ring
                            .as_ref()
                            .is_none_or(|bonds| bonds.iter().any(|&b| !alive[b]))
                    {
                        dead[r] = true;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
                let mut killed = false;
                for (x, through) in self.of[g].iter().enumerate() {
                    if alive[x] && !through.is_empty() && through.iter().all(|&r| dead[r]) {
                        alive[x] = false;
                        killed = true;
                    }
                }
                if !killed {
                    break;
                }
            }
        }
    }
}
