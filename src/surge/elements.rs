// SPDX-License-Identifier: Apache-2.0
//
// Rust port of the element table and formula decoding of surge 2.0
// (surge.c: element[], addelement, processEswitch, decode_formula).
// surge is by Brendan McKay and Christoph Steinbeck, copyright Brendan McKay;
// this translation into Rust was modified from it. See src/surge/NOTICE.

//! The element table and molecular formula decoding.

use super::IsomerError;

/// An element as surge sees it: one valence and a coordination limit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Element {
    /// Name in formulas: `X` or `Xx`, e.g. `Nx` for five-valent nitrogen.
    pub input_name: String,
    /// Name written in output: `X` or `Xx`.
    pub name: String,
    /// In the SMILES organic subset, so it may be written without brackets.
    pub organic: bool,
    pub valence: u8,
    /// The next lower valence, or 0 if none; only used in SMILES output.
    pub lower_valence: u8,
    /// Maximum number of distinct neighbours, hydrogens included.
    pub max_coordination: u8,
    /// Element number in the `-O` development output formats.
    pub index: u32,
}

impl Element {
    fn builtin(
        input_name: &str,
        name: &str,
        organic: bool,
        valence: u8,
        lower_valence: u8,
        max_coordination: u8,
        index: u32,
    ) -> Self {
        Self {
            input_name: input_name.into(),
            name: name.into(),
            organic,
            valence,
            lower_valence,
            max_coordination,
            index,
        }
    }
    fn is_hydrogen(&self) -> bool {
        self.name == "H"
    }
}

/// surge's built-in elements at their lowest valences, plus the higher
/// valences `Nx` (N/5), `Px` (P/5), `Sx` (S/4) and `Sy` (S/6). The order
/// matches surge.c, which fixes the colour order of the generated molecules.
pub fn builtin_elements() -> Vec<Element> {
    vec![
        Element::builtin("C", "C", true, 4, 0, 4, 0),
        Element::builtin("N", "N", true, 3, 0, 3, 1),
        Element::builtin("Nx", "N", true, 5, 3, 4, 10),
        Element::builtin("P", "P", true, 3, 0, 3, 3),
        Element::builtin("Px", "P", true, 5, 3, 5, 13),
        Element::builtin("B", "B", true, 3, 0, 3, 9),
        Element::builtin("O", "O", true, 2, 0, 2, 2),
        Element::builtin("S", "S", true, 2, 0, 2, 4),
        Element::builtin("Sx", "S", true, 4, 2, 4, 11),
        Element::builtin("Sy", "S", true, 6, 4, 6, 12),
        Element::builtin("H", "H", false, 1, 0, 1, 99),
        Element::builtin("F", "F", true, 1, 0, 1, 5),
        Element::builtin("Cl", "Cl", true, 1, 0, 1, 6),
        Element::builtin("Br", "Br", true, 1, 0, 1, 7),
        Element::builtin("I", "I", true, 1, 0, 1, 8),
        Element::builtin("Si", "Si", false, 4, 0, 4, 14),
    ]
}

fn valid_name(name: &str) -> bool {
    let b = name.as_bytes();
    match b {
        [u] => u.is_ascii_uppercase(),
        [u, l] => u.is_ascii_uppercase() && l.is_ascii_lowercase(),
        _ => false,
    }
}

/// A user-defined element, as given to surge's `-E` switch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElementDefinition {
    pub input_name: String,
    /// Output name; the input name if `None`.
    pub name: Option<String>,
    pub valence: u8,
    /// Coordination limit; the valence if `None`, 0, or above the valence.
    pub max_coordination: Option<u8>,
}

impl ElementDefinition {
    /// Parse surge's `-E` value: `<inputname>[<name>]<valence>[<maxcoord>]`,
    /// names `A` or `Aa`, valence and coordination single digits, e.g.
    /// `Cq4` or `XxSi43`. Returns the definition and the unparsed rest.
    pub fn parse_prefix(text: &str) -> Result<(Self, &str), IsomerError> {
        let b = text.as_bytes();
        let mut i = 0;
        let name_at = |i: usize| -> Option<usize> {
            let first = *b.get(i)?;
            if !first.is_ascii_uppercase() {
                return None;
            }
            Some(if b.get(i + 1).is_some_and(u8::is_ascii_lowercase) {
                2
            } else {
                1
            })
        };
        let Some(len) = name_at(i) else {
            return Err(IsomerError::InvalidElement(format!(
                "{text}: bad element name"
            )));
        };
        let input_name = text[i..i + len].to_string();
        i += len;
        let name = name_at(i).map(|len| {
            let name = text[i..i + len].to_string();
            i += len;
            name
        });
        let Some(valence) = b.get(i).filter(|c| c.is_ascii_digit()) else {
            return Err(IsomerError::InvalidElement(format!(
                "{text}: bad valence or maxcoord"
            )));
        };
        let valence = valence - b'0';
        i += 1;
        let max_coordination = b.get(i).filter(|c| c.is_ascii_digit()).map(|c| {
            i += 1;
            c - b'0'
        });
        Ok((
            Self {
                input_name,
                name,
                valence,
                max_coordination,
            },
            &text[i..],
        ))
    }
}

/// Append a user element to `table` (surge's `addelement`). surge numbers
/// user elements 1, 2, ... in the `-O` formats; `index` is that number.
pub(crate) fn add_element(
    table: &mut Vec<Element>,
    def: &ElementDefinition,
    index: u32,
) -> Result<(), IsomerError> {
    let name = def.name.clone().unwrap_or_else(|| def.input_name.clone());
    let valence = def.valence;
    let mut max_coordination = def.max_coordination.unwrap_or(valence);
    if max_coordination == 0 || max_coordination > valence {
        max_coordination = valence;
    }
    if valence == 0 {
        return Err(IsomerError::InvalidElement(format!(
            "{}: valence must be positive",
            def.input_name
        )));
    }
    if table.iter().any(|e| e.input_name == def.input_name) {
        return Err(IsomerError::InvalidElement(format!(
            "element {name} is already present"
        )));
    }
    if !valid_name(&def.input_name) || !valid_name(&name) {
        return Err(IsomerError::InvalidElement(
            "element names must have form A or Aa".into(),
        ));
    }
    if 3 * max_coordination < valence {
        return Err(IsomerError::InvalidElement(
            "impossible maxcoord/valence".into(),
        ));
    }
    table.push(Element {
        input_name: def.input_name.clone(),
        name,
        organic: false,
        valence,
        lower_valence: 0,
        max_coordination,
        index,
    });
    Ok(())
}

pub(crate) const MAX_FORMULA_TYPES: usize = 50;

/// The decoded formula and the bounds it implies (surge's globals set by
/// `decode_formula`).
#[derive(Clone, Debug)]
pub(crate) struct Formula {
    pub hydrogens: usize,
    /// Non-hydrogen atom count.
    pub atoms: usize,
    /// Element-table indices of the non-hydrogen elements present, in
    /// decreasing maximum coordination (stable on table order).
    pub types: Vec<usize>,
    pub counts: Vec<usize>,
    pub valence_sum: usize,
    pub canonical_form: String,
    pub min_edges: usize,
    pub max_edges: usize,
    pub max_degree: usize,
    pub max_coordination: usize,
    pub dbe: usize,
    /// Bounds on the degree counts of the enumerated graphs.
    pub min1: usize,
    pub min12: usize,
    pub max34: usize,
    pub max4: usize,
    /// `max_type[d]`: largest index into `types` usable at simple degree d.
    pub max_type: [usize; 10],
}

impl Formula {
    pub(crate) fn summary(&self, elements: &[Element]) -> String {
        let mut s = format!("{}  H={}", self.canonical_form, self.hydrogens);
        for (&t, &c) in self.types.iter().zip(&self.counts) {
            s += &format!(" {}={}", elements[t].input_name, c);
        }
        s += &format!(
            "  nv={} edges={}-{} DBE={} maxd={} maxc={}",
            self.atoms,
            self.min_edges,
            self.max_edges,
            self.dbe,
            self.max_degree,
            self.max_coordination
        );
        s
    }
}

/// Counts per element-table entry from surge's formula syntax, where names
/// are table input names such as `C`, `Cl` or `Nx` (e.g. `CH3NxO2`).
pub(crate) fn parse_surge_formula(
    formula: &str,
    elements: &[Element],
) -> Result<Vec<usize>, IsomerError> {
    let mut count = vec![0usize; elements.len()];
    let b = formula.as_bytes();
    let mut s1 = 0;
    while s1 < b.len() {
        if !b[s1].is_ascii_uppercase() {
            return Err(IsomerError::UnknownElement(formula[s1..].into()));
        }
        let mut s2 = s1 + 1;
        while s2 < b.len() && b[s2].is_ascii_lowercase() {
            s2 += 1;
        }
        let name = &formula[s1..s2];
        let Some(i) = elements.iter().position(|e| e.input_name == name) else {
            return Err(IsomerError::UnknownElement(name.into()));
        };
        let digits = b[s2..].iter().take_while(|c| c.is_ascii_digit()).count();
        let n = if digits == 0 {
            1
        } else {
            formula[s2..s2 + digits]
                .parse()
                .map_err(|_| IsomerError::UnknownElement(formula.into()))?
        };
        count[i] = count[i].saturating_add(n);
        s1 = s2 + digits;
    }
    Ok(count)
}

/// surge's `decode_formula`, from counts per table entry. `elements` is
/// updated in place: coordination limits above `max_coordination` are
/// lowered to it.
pub(crate) fn resolve_formula(
    count: &[usize],
    elements: &mut [Element],
    edges: (usize, usize),
    mut max_degree: usize,
    mut max_coordination: usize,
    max_atoms: usize,
) -> Result<Formula, IsomerError> {
    if elements.len() > MAX_FORMULA_TYPES {
        return Err(IsomerError::InvalidElement(
            "too many elements defined".into(),
        ));
    }
    let mut hydrogens = 0;
    let mut types = Vec::new();
    let mut counts = Vec::new();
    for (i, &c) in count.iter().enumerate() {
        if c > 0 {
            if elements[i].is_hydrogen() {
                hydrogens = c;
            } else {
                types.push(i);
                counts.push(c);
            }
        }
    }

    let max_vcoord = types
        .iter()
        .map(|&t| elements[t].max_coordination as usize)
        .max()
        .unwrap_or(0);
    if max_vcoord < max_coordination {
        max_coordination = max_vcoord;
    } else if max_vcoord > max_coordination {
        for &t in &types {
            if elements[t].max_coordination as usize > max_coordination {
                elements[t].max_coordination = max_coordination as u8;
            }
        }
    }
    if max_degree > max_coordination {
        max_degree = max_coordination;
    }

    let (mut min1, mut min12, mut max34, mut max4) = (0, 0, 0, 0);
    for (i, e) in elements.iter().enumerate() {
        if !e.is_hydrogen() {
            let c = count[i];
            let val = e.max_coordination;
            if val <= 1 {
                min1 += c;
            }
            if val <= 2 {
                min12 += c;
            }
            if val >= 3 {
                max34 += c;
            }
            if val >= 4 {
                max4 += c;
            }
        }
    }

    // Stable insertion sort by decreasing maximum coordination.
    for i in 1..types.len() {
        let (xi, yi) = (types[i], counts[i]);
        let mut j = i;
        while j >= 1 && elements[types[j - 1]].max_coordination < elements[xi].max_coordination {
            types[j] = types[j - 1];
            counts[j] = counts[j - 1];
            j -= 1;
        }
        types[j] = xi;
        counts[j] = yi;
    }

    let mut canonical_form = String::new();
    for (&t, &c) in types.iter().zip(&counts) {
        canonical_form += &elements[t].input_name;
        if c > 1 {
            canonical_form += &c.to_string();
        }
    }
    if hydrogens > 0 {
        canonical_form.push('H');
    }
    if hydrogens > 1 {
        canonical_form += &hydrogens.to_string();
    }

    let mut atoms = 0usize;
    let mut forced = 0usize;
    let mut total_valence = hydrogens;
    for (&t, &c) in types.iter().zip(&counts) {
        let e = &elements[t];
        atoms += c;
        total_valence += c * e.valence as usize;
        if e.valence > e.max_coordination {
            forced += (e.valence - e.max_coordination) as usize;
        }
    }
    let forced = forced.div_ceil(2);
    if !total_valence.is_multiple_of(2) {
        return Err(IsomerError::ImpossibleParity);
    }
    // dbe = totval/2 - (nv + hydrogens - 1) - forced, which may be negative.
    let dbe = (total_valence / 2) as i64 - (atoms + hydrogens) as i64 + 1 - forced as i64;
    if dbe < 0 {
        return Err(IsomerError::NegativeDbe);
    }
    let dbe = dbe as usize;
    if atoms > max_atoms {
        return Err(IsomerError::TooManyAtoms(atoms));
    }
    if atoms == 0 {
        return Err(IsomerError::OnlyHydrogen);
    }
    let valence_sum = total_valence - hydrogens;

    let local_min = atoms - 1;
    let local_max = (local_min + dbe).min(atoms * (atoms - 1) / 2);
    let min_edges = edges.0.max(local_min);
    let max_edges = edges.1.min(local_max);
    if min_edges > max_edges {
        return Err(IsomerError::EmptyEdgeRange);
    }
    if max_edges > 2 * max_atoms {
        return Err(IsomerError::TooManyEdges);
    }

    // Coordination limits are single digits, so degrees stay below 10.
    let mut max_type = [0; 10];
    for (d, slot) in max_type
        .iter_mut()
        .enumerate()
        .take(max_degree.min(9) + 1)
        .skip(1)
    {
        for (i, &t) in types.iter().enumerate() {
            if d <= elements[t].max_coordination as usize {
                *slot = i;
            }
        }
    }
    Ok(Formula {
        hydrogens,
        atoms,
        types,
        counts,
        valence_sum,
        canonical_form,
        min_edges,
        max_edges,
        max_degree,
        max_coordination,
        dbe,
        min1,
        min12,
        max34,
        max4,
        max_type,
    })
}
