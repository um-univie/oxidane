use crate::molecule::bond::BondOrder;

/// The spanning tree a SMILES string is written from: one fragment's atoms,
/// each under the atom it was reached from.
///
/// The nodes sit in one vector in the order they were reached and the
/// children in another, so the tree is two allocations however large it is,
/// and dropping it never recurses -- a tree of nested nodes is as deep as the
/// longest chain, and dropping one deep enough runs off the thread's stack.
#[derive(Debug, Clone)]
pub(crate) struct SmilesTree {
    entries: Vec<Entry>,
    /// Children of entry `i` are `children[offsets[i]..offsets[i + 1]]`,
    /// in the order they were reached.
    offsets: Vec<u32>,
    children: Vec<u32>,
}

#[derive(Debug, Clone)]
struct Entry {
    /// The atom this one was reached from, as an atom index.
    parent: Option<usize>,
    /// The entry this one hangs under; `u32::MAX` for the root.
    parent_entry: u32,
    index: usize,
    bond_type: BondOrder,
}

impl SmilesTree {
    /// Starts a tree at its root.
    pub(crate) fn new(parent: Option<usize>, index: usize, bond_type: BondOrder) -> Self {
        SmilesTree {
            entries: vec![Entry {
                parent,
                parent_entry: u32::MAX,
                index,
                bond_type,
            }],
            offsets: Vec::new(),
            children: Vec::new(),
        }
    }

    /// Adds a child under entry `under`, after its existing children, and
    /// returns the new entry. [`Self::finish`] must run before the tree is
    /// read.
    pub(crate) fn push(&mut self, under: u32, index: usize, bond_type: BondOrder) -> u32 {
        let id = u32::try_from(self.entries.len()).expect("tree has more than u32::MAX nodes");
        let parent = self.entries[under as usize].index;
        self.entries.push(Entry {
            parent: Some(parent),
            parent_entry: under,
            index,
            bond_type,
        });
        id
    }

    /// The atom of entry `id`.
    pub(crate) fn atom(&self, id: u32) -> usize {
        self.entries[id as usize].index
    }

    /// The atom entry `id` was reached from.
    pub(crate) fn parent_atom(&self, id: u32) -> Option<usize> {
        self.entries[id as usize].parent
    }

    /// Lays out the children lists. Entries were added in the order they
    /// were reached, so sorting them by parent, stably, keeps each list in
    /// that order.
    pub(crate) fn finish(&mut self) {
        let count = self.entries.len();
        let mut offsets = vec![0u32; count + 1];
        for entry in &self.entries[1..] {
            offsets[entry.parent_entry as usize + 1] += 1;
        }
        for position in 0..count {
            offsets[position + 1] += offsets[position];
        }
        let mut fill = offsets.clone();
        let mut children = vec![0u32; count - 1];
        for (id, entry) in self.entries.iter().enumerate().skip(1) {
            let slot = &mut fill[entry.parent_entry as usize];
            children[*slot as usize] = id as u32;
            *slot += 1;
        }
        self.offsets = offsets;
        self.children = children;
    }

    pub(crate) fn root(&self) -> Node<'_> {
        Node { tree: self, id: 0 }
    }
}

/// One node of a [`SmilesTree`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Node<'a> {
    tree: &'a SmilesTree,
    id: u32,
}

impl<'a> Node<'a> {
    fn entry(self) -> &'a Entry {
        &self.tree.entries[self.id as usize]
    }

    pub(crate) fn bond_type(self) -> BondOrder {
        self.entry().bond_type
    }

    pub(crate) fn index(self) -> usize {
        self.entry().index
    }

    pub(crate) fn parent(self) -> Option<usize> {
        self.entry().parent
    }

    pub(crate) fn children(self) -> Children<'a> {
        let start = self.tree.offsets[self.id as usize] as usize;
        let end = self.tree.offsets[self.id as usize + 1] as usize;
        Children {
            tree: self.tree,
            ids: &self.tree.children[start..end],
        }
    }
}

/// The children of a [`Node`], in the order they were reached.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Children<'a> {
    tree: &'a SmilesTree,
    ids: &'a [u32],
}

impl<'a> Children<'a> {
    pub(crate) fn len(self) -> usize {
        self.ids.len()
    }

    pub(crate) fn get(self, position: usize) -> Option<Node<'a>> {
        self.ids.get(position).map(|&id| Node {
            tree: self.tree,
            id,
        })
    }

    pub(crate) fn first(self) -> Option<Node<'a>> {
        self.get(0)
    }

    /// The last child and the ones before it.
    pub(crate) fn split_last(self) -> Option<(Node<'a>, Children<'a>)> {
        let (&last, rest) = self.ids.split_last()?;
        Some((
            Node {
                tree: self.tree,
                id: last,
            },
            Children {
                tree: self.tree,
                ids: rest,
            },
        ))
    }

    pub(crate) fn iter(self) -> ChildIter<'a> {
        ChildIter {
            tree: self.tree,
            ids: self.ids.iter(),
        }
    }
}

impl<'a> IntoIterator for Children<'a> {
    type Item = Node<'a>;
    type IntoIter = ChildIter<'a>;

    fn into_iter(self) -> ChildIter<'a> {
        self.iter()
    }
}

/// The nodes of a [`Children`], in either direction.
#[derive(Debug, Clone)]
pub(crate) struct ChildIter<'a> {
    tree: &'a SmilesTree,
    ids: std::slice::Iter<'a, u32>,
}

impl<'a> Iterator for ChildIter<'a> {
    type Item = Node<'a>;

    fn next(&mut self) -> Option<Node<'a>> {
        let tree = self.tree;
        self.ids.next().map(|&id| Node { tree, id })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.ids.size_hint()
    }
}

impl DoubleEndedIterator for ChildIter<'_> {
    fn next_back(&mut self) -> Option<Self::Item> {
        let tree = self.tree;
        self.ids.next_back().map(|&id| Node { tree, id })
    }
}

impl ExactSizeIterator for ChildIter<'_> {}
