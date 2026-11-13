use crate::molecule::bond::BondOrder;

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    parent: Option<usize>,
    index: usize,
    bond_type: BondOrder,
    children: Vec<Node>,
}

impl Node {
    pub fn new(parent: Option<usize>, index: usize, bond_type: BondOrder) -> Self {
        Node {
            parent,
            index,
            bond_type,
            children: Vec::new(),
        }
    }

    pub fn add_child(&mut self, child: Node) {
        self.children.push(child);
    }

    pub fn bond_type(&self) -> BondOrder {
        self.bond_type
    }

    pub fn index(&self) -> usize {
        self.index
    }

    pub fn children(&self) -> &Vec<Node> {
        &self.children
    }

    pub fn parent(&self) -> Option<usize> {
        self.parent
    }
}

/// Drops the tree with a stack of its own: the derived drop recurses once per
/// level, and a SMILES tree of a long chain is as deep as the chain is long.
impl Drop for Node {
    fn drop(&mut self) {
        let mut pending = std::mem::take(&mut self.children);
        while let Some(mut node) = pending.pop() {
            pending.append(&mut node.children);
        }
    }
}
