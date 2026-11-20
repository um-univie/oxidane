//! A small undirected graph with weighted nodes and edges, for the algorithms
//! that build graphs of their own -- line graphs, modular products -- rather
//! than walk a molecule.
//!
//! Neighbours come back newest edge first, and a depth-first walk visits them
//! in the order that implies. Clique search and reconstruction break ties by
//! that order, so it is part of what makes their answers reproducible.

use std::fmt;

/// A node of an [`UnGraph`], by insertion order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct NodeIndex(u32);

impl NodeIndex {
    pub(crate) fn new(index: usize) -> Self {
        NodeIndex(u32::try_from(index).expect("graph has more than u32::MAX nodes"))
    }

    pub(crate) fn index(self) -> usize {
        self.0 as usize
    }
}

/// An edge of an [`UnGraph`], by insertion order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct EdgeIndex(u32);

impl EdgeIndex {
    pub(crate) fn index(self) -> usize {
        self.0 as usize
    }
}

struct Edge<E> {
    source: NodeIndex,
    target: NodeIndex,
    weight: E,
}

/// An undirected multigraph. Nodes and edges are never removed, so indices
/// stay valid for the graph's life.
pub(crate) struct UnGraph<N, E> {
    nodes: Vec<N>,
    edges: Vec<Edge<E>>,
    /// Per node, the edges it is the source of, oldest first.
    outgoing: Vec<Vec<EdgeIndex>>,
    /// Per node, the edges it is the target of, oldest first.
    incoming: Vec<Vec<EdgeIndex>>,
}

impl<N, E> Default for UnGraph<N, E> {
    fn default() -> Self {
        UnGraph {
            nodes: Vec::new(),
            edges: Vec::new(),
            outgoing: Vec::new(),
            incoming: Vec::new(),
        }
    }
}

impl<N: Clone, E: Clone> Clone for UnGraph<N, E> {
    fn clone(&self) -> Self {
        UnGraph {
            nodes: self.nodes.clone(),
            edges: self
                .edges
                .iter()
                .map(|edge| Edge {
                    source: edge.source,
                    target: edge.target,
                    weight: edge.weight.clone(),
                })
                .collect(),
            outgoing: self.outgoing.clone(),
            incoming: self.incoming.clone(),
        }
    }
}

impl<N: fmt::Debug, E: fmt::Debug> fmt::Debug for UnGraph<N, E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("UnGraph")
            .field("nodes", &self.nodes)
            .field(
                "edges",
                &self
                    .edges
                    .iter()
                    .map(|edge| (edge.source.0, edge.target.0, &edge.weight))
                    .collect::<Vec<_>>(),
            )
            .finish()
    }
}

impl<N, E> UnGraph<N, E> {
    pub(crate) fn add_node(&mut self, weight: N) -> NodeIndex {
        let index = NodeIndex::new(self.nodes.len());
        self.nodes.push(weight);
        self.outgoing.push(Vec::new());
        self.incoming.push(Vec::new());
        index
    }

    /// # Panics
    ///
    /// If either end is not a node of this graph.
    pub(crate) fn add_edge(
        &mut self,
        source: NodeIndex,
        target: NodeIndex,
        weight: E,
    ) -> EdgeIndex {
        assert!(
            source.index() < self.nodes.len() && target.index() < self.nodes.len(),
            "edge end is not a node of this graph"
        );
        let index =
            EdgeIndex(u32::try_from(self.edges.len()).expect("graph has more than u32::MAX edges"));
        self.edges.push(Edge {
            source,
            target,
            weight,
        });
        self.outgoing[source.index()].push(index);
        self.incoming[target.index()].push(index);
        index
    }

    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub(crate) fn node_indices(&self) -> impl Iterator<Item = NodeIndex> + use<N, E> {
        (0..self.nodes.len()).map(NodeIndex::new)
    }

    pub(crate) fn edge_indices(&self) -> impl Iterator<Item = EdgeIndex> + use<N, E> {
        (0..self.edges.len() as u32).map(EdgeIndex)
    }

    pub(crate) fn node_weight(&self, node: NodeIndex) -> Option<&N> {
        self.nodes.get(node.index())
    }

    pub(crate) fn edge_weight(&self, edge: EdgeIndex) -> Option<&E> {
        self.edges.get(edge.index()).map(|edge| &edge.weight)
    }

    /// The two ends of `edge`, in the order it was added.
    pub(crate) fn edge_endpoints(&self, edge: EdgeIndex) -> Option<(NodeIndex, NodeIndex)> {
        self.edges
            .get(edge.index())
            .map(|edge| (edge.source, edge.target))
    }

    /// The nodes sharing an edge with `node`: those it is the source of,
    /// newest first, then those it is the target of, newest first. A loop
    /// counts once.
    pub(crate) fn neighbors(&self, node: NodeIndex) -> impl Iterator<Item = NodeIndex> + '_ {
        let index = node.index();
        let outgoing = self.outgoing.get(index).map_or(&[][..], Vec::as_slice);
        let incoming = self.incoming.get(index).map_or(&[][..], Vec::as_slice);
        outgoing
            .iter()
            .rev()
            .map(|&edge| self.edges[edge.index()].target)
            .chain(incoming.iter().rev().filter_map(move |&edge| {
                let source = self.edges[edge.index()].source;
                (source != node).then_some(source)
            }))
    }

    /// An edge between `a` and `b`, if there is one: the newest of those `a`
    /// is the source of, else the newest of those it is the target of.
    pub(crate) fn find_edge(&self, a: NodeIndex, b: NodeIndex) -> Option<EdgeIndex> {
        let index = a.index();
        let outgoing = self.outgoing.get(index)?;
        let incoming = &self.incoming[index];
        outgoing
            .iter()
            .rev()
            .find(|&&edge| self.edges[edge.index()].target == b)
            .or_else(|| {
                incoming
                    .iter()
                    .rev()
                    .find(|&&edge| self.edges[edge.index()].source == b)
            })
            .copied()
    }

    /// The nodes reachable from `start`, in depth-first preorder, each
    /// node's neighbours taken last-listed first.
    pub(crate) fn depth_first(&self, start: NodeIndex) -> Vec<NodeIndex> {
        let mut discovered = vec![false; self.nodes.len()];
        let mut stack = vec![start];
        let mut order = Vec::new();
        while let Some(node) = stack.pop() {
            if std::mem::replace(&mut discovered[node.index()], true) {
                continue;
            }
            stack.extend(
                self.neighbors(node)
                    .filter(|next| !discovered[next.index()]),
            );
            order.push(node);
        }
        order
    }

    /// The graph in Graphviz DOT, each node and edge labelled with its
    /// weight's `Debug` form.
    pub(crate) fn to_dot(&self) -> String
    where
        N: fmt::Debug,
        E: fmt::Debug,
    {
        let escape = |text: String| text.replace('\\', "\\\\").replace('"', "\\\"");
        let mut dot = String::from("graph {\n");
        for (index, weight) in self.nodes.iter().enumerate() {
            dot.push_str(&format!(
                "    {index} [ label = \"{}\" ]\n",
                escape(format!("{weight:?}"))
            ));
        }
        for edge in &self.edges {
            dot.push_str(&format!(
                "    {} -- {} [ label = \"{}\" ]\n",
                edge.source.0,
                edge.target.0,
                escape(format!("{:?}", edge.weight))
            ));
        }
        dot.push_str("}\n");
        dot
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A triangle 0-1-2 plus a pendant 3 on 1, built in that order.
    fn sample() -> UnGraph<char, u8> {
        let mut graph = UnGraph::default();
        let [a, b, c, d] = ['a', 'b', 'c', 'd'].map(|weight| graph.add_node(weight));
        graph.add_edge(a, b, 1);
        graph.add_edge(b, c, 2);
        graph.add_edge(c, a, 3);
        graph.add_edge(b, d, 4);
        graph
    }

    #[test]
    fn neighbours_come_newest_edge_first() {
        let graph = sample();
        let b = NodeIndex::new(1);
        // b is the source of b-c then b-d, and the target of a-b.
        assert_eq!(
            graph.neighbors(b).map(NodeIndex::index).collect::<Vec<_>>(),
            vec![3, 2, 0]
        );
        assert_eq!(
            graph.find_edge(b, NodeIndex::new(0)).map(EdgeIndex::index),
            Some(0)
        );
        assert_eq!(graph.find_edge(NodeIndex::new(0), NodeIndex::new(3)), None);
        assert_eq!(
            graph.edge_weight(
                graph
                    .find_edge(NodeIndex::new(2), NodeIndex::new(0))
                    .unwrap()
            ),
            Some(&3)
        );
    }

    #[test]
    fn depth_first_reaches_the_component_only() {
        let mut graph = sample();
        let lonely = graph.add_node('e');
        let order = graph.depth_first(NodeIndex::new(0));
        assert_eq!(order.len(), 4);
        assert_eq!(order[0], NodeIndex::new(0));
        assert!(!order.contains(&lonely));
        assert_eq!(graph.depth_first(lonely), vec![lonely]);
    }

    #[test]
    fn loops_are_listed_once() {
        let mut graph = UnGraph::<(), ()>::default();
        let a = graph.add_node(());
        graph.add_edge(a, a, ());
        assert_eq!(graph.neighbors(a).count(), 1);
    }
}
