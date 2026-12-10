//! Index-preserving graph inspection for clients that fold ordinary hydrogens.
use oxidane::io::{AtomExpression, BondExpression, ElementProperties, LogicalOperator};

pub type AtomProperties = (Option<u16>, bool, Option<i8>, Option<u8>, Option<u16>);

/// These are display hints, never a replacement for the original query.
/// In particular an OR/NOT/recursive query does not imply a concrete element.
pub fn atom_properties(expr: &AtomExpression) -> AtomProperties {
    use AtomExpression::*;
    match expr {
        AtomicNumber(z) => (Some(*z as u16), false, None, None, None),
        Element(s) => {
            let mut symbol = s.clone();
            if let Some(first) = symbol.get_mut(..1) {
                first.make_ascii_uppercase();
            }
            (
                symbol.as_str().atomic_number().map(u16::from),
                s.as_bytes().first().is_some_and(u8::is_ascii_lowercase),
                None,
                None,
                None,
            )
        }
        Aromatic => (None, true, None, None, None),
        Charge(q) => (None, false, Some(*q), None, None),
        TotalHydrogens(h) => (None, false, None, Some(*h), None),
        Isotope(i) => (None, false, None, None, Some(*i)),
        Logical {
            operator: LogicalOperator::HighAnd | LogicalOperator::LowAnd,
            operands,
        } => {
            let mut result = (None, false, None, None, None);
            for operand in operands {
                let p = atom_properties(operand);
                result = (
                    p.0.or(result.0),
                    p.1 || result.1,
                    p.2.or(result.2),
                    p.3.or(result.3),
                    p.4.or(result.4),
                );
            }
            result
        }
        _ => (None, false, None, None, None),
    }
}

pub fn bond_symbol(expr: &BondExpression) -> &'static str {
    use BondExpression::*;
    match expr {
        Single | DirectionalUp | DirectionalDown => "-",
        Double => "=",
        Triple => "#",
        Aromatic => ":",
        Quadruple => "$",
        Coordinate => "->",
        CoordinateIn => "<-",
        SingleOrAromatic => "-,:",
        Logical {
            operator: LogicalOperator::HighAnd | LogicalOperator::LowAnd,
            operands,
        } => operands
            .iter()
            .map(bond_symbol)
            .find(|s| !matches!(*s, "~" | "-,:"))
            .unwrap_or("~"),
        _ => "~",
    }
}
