//! Reading MØD's GML rules into reaction SMARTS.
//!
//! oxidane parses the GML and writes the rule as an exact SMARTS in which
//! every atom is its own `.`-part and every bond a ring closure. That form
//! does not show which atoms belong to one reactant, which both the arity
//! of a rule and the network-free engine's per-component counts depend on,
//! so each side is rewritten here with one `.`-part per connected component.
//!
//! MØD labels an aromatic bond `:`, and its `-` and `=` match only bonds
//! labelled so. oxidane's double pushout also lets `-` and `=` match an
//! aromatic bond that some Kekulé structure agrees with, so the left side's
//! single and double bonds are written `-&!:` and `=&!:` here, which keeps
//! them off aromatic bonds as in MØD.

use crate::io::GmlRuleError;
use crate::molecule::rule_algebra::ExactRule;

/// One side of a rule: atom labels as oxidane writes them (`[#6+0:1]`) and
/// bonds between atom positions, with their SMARTS symbol.
struct Side {
    labels: Vec<String>,
    bonds: Vec<(usize, usize, char)>,
    /// Whether `-` and `=` are written so they do not match aromatic bonds.
    /// Only a pattern needs this, so only the left side sets it.
    non_aromatic: bool,
}

impl Side {
    /// Reads the closure-only form `[#6+0:1]-%01.[#8+0:2]-%01`.
    fn parse(text: &str) -> Option<Side> {
        let mut side = Side {
            labels: Vec::new(),
            bonds: Vec::new(),
            non_aromatic: false,
        };
        if text.is_empty() {
            return Some(side);
        }
        let mut open: Vec<Option<usize>> = vec![None; 100];
        for part in text.split('.') {
            let end = part.find(']')? + 1;
            let atom = side.labels.len();
            side.labels.push(part[..end].to_string());
            let mut rest = &part[end..];
            while !rest.is_empty() {
                let symbol = rest.chars().next()?;
                let digits = rest.get(2..4)?;
                if !"-=#:".contains(symbol) || rest.as_bytes()[1] != b'%' {
                    return None;
                }
                let number: usize = digits.parse().ok()?;
                match open.get_mut(number)?.take() {
                    Some(other) => side.bonds.push((other, atom, symbol)),
                    None => open[number] = Some(atom),
                }
                rest = &rest[4..];
            }
        }
        open.iter().all(Option::is_none).then_some(side)
    }

    fn push_bond(&self, symbol: char, out: &mut String) {
        out.push(symbol);
        if self.non_aromatic && matches!(symbol, '-' | '=') {
            out.push_str("&!:");
        }
    }

    fn neighbours(&self, atom: usize) -> impl Iterator<Item = (usize, usize, char)> + '_ {
        self.bonds
            .iter()
            .enumerate()
            .filter_map(move |(bond, &(a, b, symbol))| {
                if a == atom {
                    Some((bond, b, symbol))
                } else if b == atom {
                    Some((bond, a, symbol))
                } else {
                    None
                }
            })
    }

    /// The side as SMARTS, one depth-first walk per connected component, and
    /// the number of components.
    fn write(&self) -> (String, usize) {
        let count = self.labels.len();
        // First pass: the spanning forest. A bond outside it is a ring closure.
        let mut seen = vec![false; count];
        let mut children: Vec<Vec<(usize, char)>> = vec![Vec::new(); count];
        let mut tree_bond = vec![false; self.bonds.len()];
        let mut roots = Vec::new();
        for root in 0..count {
            if seen[root] {
                continue;
            }
            roots.push(root);
            seen[root] = true;
            let mut stack = vec![root];
            while let Some(atom) = stack.pop() {
                for (bond, next, symbol) in self.neighbours(atom) {
                    if !seen[next] {
                        seen[next] = true;
                        tree_bond[bond] = true;
                        children[atom].push((next, symbol));
                        stack.push(next);
                    }
                }
            }
        }

        // Second pass: write each tree, opening a closure at the first of its
        // atoms written and closing it at the second.
        let mut written = vec![false; count];
        let mut numbers: Vec<Option<usize>> = vec![None; self.bonds.len()];
        let mut free: std::collections::BTreeSet<usize> = (1..100).collect();
        let mut parts = Vec::with_capacity(roots.len());
        for &root in &roots {
            let mut out = String::new();
            self.write_atom(
                root,
                &children,
                &tree_bond,
                &mut written,
                &mut numbers,
                &mut free,
                &mut out,
            );
            parts.push(out);
        }
        (parts.join("."), roots.len())
    }

    #[allow(clippy::too_many_arguments, reason = "state of one recursive walk")]
    fn write_atom(
        &self,
        atom: usize,
        children: &[Vec<(usize, char)>],
        tree_bond: &[bool],
        written: &mut [bool],
        numbers: &mut [Option<usize>],
        free: &mut std::collections::BTreeSet<usize>,
        out: &mut String,
    ) {
        written[atom] = true;
        out.push_str(&self.labels[atom]);
        let mut closed = Vec::new();
        for (bond, _, symbol) in self.neighbours(atom) {
            if tree_bond[bond] {
                continue;
            }
            let number = match numbers[bond] {
                Some(number) => {
                    closed.push(number);
                    number
                }
                None => {
                    let number = free.pop_first().expect("fewer than 99 ring closures");
                    numbers[bond] = Some(number);
                    number
                }
            };
            self.push_bond(symbol, out);
            out.push_str(&format!("%{number:02}"));
        }
        free.extend(closed);
        let kids = &children[atom];
        for (position, &(child, symbol)) in kids.iter().enumerate() {
            let branch = position + 1 < kids.len();
            if branch {
                out.push('(');
            }
            self.push_bond(symbol, out);
            self.write_atom(child, children, tree_bond, written, numbers, free, out);
            if branch {
                out.push(')');
            }
        }
    }
}

/// The rule's `ruleID`, if it gives one.
pub(crate) fn rule_id(gml: &str) -> Option<String> {
    let rest = gml.split_once("ruleID")?.1.trim_start();
    let rest = rest.strip_prefix('"')?;
    Some(rest[..rest.find('"')?].to_string())
}

/// A GML rule as a reaction SMARTS with one `.`-part per reactant and
/// product component, and the number of reactant components. The left
/// side's `-` and `=` do not match aromatic bonds.
pub(crate) fn to_smarts(gml: &str) -> Result<(String, usize), GmlRuleError> {
    let exact = ExactRule::from_gml(gml)?.to_smarts();
    let unexpected = || GmlRuleError::Syntax(format!("unexpected SMARTS from oxidane: {exact}"));
    let (left, right) = exact.split_once(">>").ok_or_else(unexpected)?;
    let mut left = Side::parse(left).ok_or_else(unexpected)?;
    left.non_aromatic = true;
    let (left, components) = left.write();
    let (right, _) = Side::parse(right).ok_or_else(unexpected)?.write();
    Ok((format!("{left}>>{right}"), components))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn closure_form_is_rewritten_by_component() {
        let side = Side::parse("[#6+0:1]-%01.[#8+0:2]-%01=%02.[#6+0:3]=%02.[#7+0:4]").unwrap();
        assert_eq!(
            side.write(),
            ("[#6+0:1]-[#8+0:2]=[#6+0:3].[#7+0:4]".to_string(), 2)
        );
    }

    #[test]
    fn rings_keep_a_closure() {
        let side = Side::parse("[#6+0:1]-%01:%02.[#6+0:2]-%01-%03.[#6+0:3]-%03:%02").unwrap();
        let (smarts, components) = side.write();
        assert_eq!(components, 1);
        assert_eq!(smarts.matches('%').count(), 2);
        assert!(crate::io::parse_cxsmarts(&smarts).is_ok(), "{smarts}");
    }

    #[test]
    fn left_side_keeps_single_and_double_off_aromatic_bonds() {
        let mut side =
            Side::parse("[#6+0:1]-%01.[#8+0:2]-%01=%02.[#6+0:3]=%02:%03.[#6+0:4]:%03").unwrap();
        side.non_aromatic = true;
        assert_eq!(side.write().0, "[#6+0:1]-&!:[#8+0:2]=&!:[#6+0:3]:[#6+0:4]");
    }

    #[test]
    fn rule_id_is_read() {
        assert_eq!(
            rule_id("rule [\n ruleID \"keto-enol\" left [ ] ]").as_deref(),
            Some("keto-enol")
        );
        assert_eq!(rule_id("rule [ left [ ] ]"), None);
    }
}
