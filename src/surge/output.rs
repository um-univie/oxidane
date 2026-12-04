// SPDX-License-Identifier: Apache-2.0
//
// Rust port of the output formats of surge 2.0 (surge.c: smilesdfs,
// makesmilesskeleton, SMILESoutput, SDFformat, alphabeticoutput).
// surge is by Brendan McKay and Christoph Steinbeck, copyright Brendan McKay;
// this translation into Rust was modified from it. See src/surge/NOTICE.

//! Generated molecules and their text formats.

use super::bits::{Set, bit, first, popcount, take};
use super::colour::Phase;
use super::elements::Element;
use crate::molecule::MolecularGraph;
use std::io::Write;

/// A bond of the simple graph; `x < y`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Edge {
    pub x: usize,
    pub y: usize,
    /// The bond may have order 1..=max_mult+1.
    pub max_mult: i32,
    /// Earlier bonds that cannot be multiple at the same time as this one.
    pub allene_mate1: i32,
    pub allene_mate2: i32,
    pub xy: Set,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum SmilesItem {
    Atom(usize),
    Bond(usize, usize),
    Open,
    Close,
    /// Opens ring closure `r` with the bond `x`-`y`.
    RingOpen(usize, usize, usize),
    /// Closes ring `r`.
    RingClose(usize),
}

fn smiles_dfs(
    g: &[Set],
    seen: &mut Set,
    v: usize,
    parent: Option<usize>,
    back: &mut [Set],
    out: &mut Vec<SmilesItem>,
) {
    let mut gv = g[v];
    let mut is_first = true;
    *seen |= bit(v);
    while gv != 0 {
        let mut k = take(&mut gv);
        if *seen & bit(k) != 0 {
            if Some(k) != parent {
                back[v] |= bit(k);
                back[k] |= bit(v);
            }
        } else if is_first {
            // Prefer a non-pendant neighbour as the main chain.
            if popcount(g[k]) == 1 {
                let w = gv & !*seen;
                if w != 0 {
                    gv |= bit(k);
                    k = first(w);
                    gv &= !bit(k);
                }
            }
            smiles_dfs(g, seen, k, Some(v), back, out);
            is_first = false;
        } else {
            out.push(SmilesItem::Close);
            smiles_dfs(g, seen, k, Some(v), back, out);
            out.push(SmilesItem::Open);
        }
    }
    out.push(SmilesItem::Atom(v));
    if let Some(p) = parent {
        out.push(SmilesItem::Bond(p, v));
    }
}

/// surge's `makesmilesskeleton`: the SMILES layout of the simple graph,
/// shared by every molecule built on it.
pub(crate) fn smiles_skeleton(g: &[Set]) -> Vec<SmilesItem> {
    let n = g.len();
    let start = (0..n).rev().find(|&v| popcount(g[v]) == 1).unwrap_or(n - 1);
    let mut back = vec![0; n];
    let mut seen = 0;
    let mut reversed = Vec::with_capacity(4 * n);
    smiles_dfs(g, &mut seen, start, None, &mut back, &mut reversed);
    let mut rings: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut skeleton = Vec::with_capacity(reversed.len() + 2 * n);
    let mut ring_number = 0;
    for &item in reversed.iter().rev() {
        skeleton.push(item);
        if let SmilesItem::Atom(v) = item {
            for &r in &rings[v] {
                skeleton.push(SmilesItem::RingClose(r));
            }
            let mut w = back[v];
            while w != 0 {
                let j = take(&mut w);
                ring_number += 1;
                skeleton.push(SmilesItem::RingOpen(v, j, ring_number));
                rings[j].push(ring_number);
                back[j] &= !bit(v);
            }
        }
    }
    skeleton
}

/// One generated isomer: a view of the generator's state, valid for the
/// duration of the visitor call.
pub struct Isomer<'a> {
    pub(crate) phase: &'a Phase<'a>,
}

impl Isomer<'_> {
    /// Number of non-hydrogen atoms.
    pub fn atom_count(&self) -> usize {
        self.phase.n
    }
    /// Element of atom `i`.
    pub fn element(&self, i: usize) -> &Element {
        &self.phase.elements[self.phase.vcol[i]]
    }
    /// Implicit hydrogens on atom `i`.
    pub fn hydrogens(&self, i: usize) -> usize {
        self.phase.hyd[i] as usize
    }
    /// Bonds between non-hydrogen atoms as `(x, y, order)`, `x < y`, order
    /// 1 to 3.
    pub fn bonds(&self) -> impl Iterator<Item = (usize, usize, u8)> + '_ {
        let p = self.phase;
        p.edges
            .iter()
            .zip(&p.mult)
            .map(|(e, &m)| (e.x, e.y, m as u8 + 1))
    }

    /// Append surge's SMILES for this molecule, without a newline.
    pub fn write_smiles(&self, out: &mut Vec<u8>) {
        let p = self.phase;
        let skeleton = p.skeleton.get_or_init(|| smiles_skeleton(&p.g[..p.n]));
        // Every item writes at most 8 bytes and advances by at most 6, so a
        // region of 8 bytes per item (plus slack) holds the whole string.
        let start = out.len();
        out.resize(start + 8 * skeleton.len() + 8, 0);
        let buf = &mut out[start..];
        let mut pos = 0;
        let bond = |x: usize, y: usize| match p.mult[p.edge_number[x][y] as usize] {
            1 => Some(b'='),
            2 => Some(b'#'),
            _ => None,
        };
        let ring = |buf: &mut [u8], pos: usize, r: usize| -> usize {
            if r < 10 {
                buf[pos] = b'0' + r as u8;
                1
            } else {
                // surge writes two digits; larger ring numbers do not occur
                // below its 64-atom limit in practice.
                buf[pos..pos + 3].copy_from_slice(&[
                    b'%',
                    b'0' + (r / 10 % 10) as u8,
                    b'0' + (r % 10) as u8,
                ]);
                3
            }
        };
        for &item in skeleton {
            match item {
                SmilesItem::Atom(x) => {
                    let (bytes, len) = p.atom_tokens[p.vcol[x]][p.hyd[x] as usize & 15];
                    buf[pos..pos + 8].copy_from_slice(&bytes);
                    pos += len as usize;
                }
                SmilesItem::Bond(x, y) => {
                    if let Some(b) = bond(x, y) {
                        buf[pos] = b;
                        pos += 1;
                    }
                }
                SmilesItem::Open => {
                    buf[pos] = b'(';
                    pos += 1;
                }
                SmilesItem::Close => {
                    buf[pos] = b')';
                    pos += 1;
                }
                SmilesItem::RingOpen(x, y, r) => {
                    if let Some(b) = bond(x, y) {
                        buf[pos] = b;
                        pos += 1;
                    }
                    pos += ring(buf, pos, r);
                }
                SmilesItem::RingClose(r) => pos += ring(buf, pos, r),
            }
        }
        out.truncate(start + pos);
    }
    /// The atoms in the order [`write_smiles`](Self::write_smiles) writes
    /// them, which is the order a SMILES reader numbers them.
    pub(crate) fn smiles_atom_order(&self) -> impl Iterator<Item = usize> + '_ {
        let p = self.phase;
        let skeleton = p.skeleton.get_or_init(|| smiles_skeleton(&p.g[..p.n]));
        skeleton.iter().filter_map(|item| match *item {
            SmilesItem::Atom(v) => Some(v),
            _ => None,
        })
    }
    /// surge's SMILES for this molecule.
    pub fn smiles(&self) -> String {
        let mut s = Vec::new();
        self.write_smiles(&mut s);
        String::from_utf8(s).expect("SMILES is ASCII")
    }
    /// This isomer as an oxidane molecule, by way of its SMILES.
    pub fn to_molecular_graph(&self) -> MolecularGraph {
        let smiles = self.smiles();
        MolecularGraph::from_smiles(&smiles)
            .ok()
            .and_then(|mut graphs| graphs.pop())
            .unwrap_or_else(|| panic!("surge wrote unparsable SMILES {smiles}"))
    }

    /// Append surge's SDfile record, including the trailing `$$$$` line.
    /// Coordinates are zero.
    pub fn write_sdf(&self, out: &mut Vec<u8>) {
        let p = self.phase;
        let _ = write!(
            out,
            "\nSurge 2.0\n\n{:3}{:3}  0  0  0  0            999 V2000\n",
            p.n,
            p.ne_count()
        );
        for &a in &p.vcol[..p.n] {
            let e = &p.elements[a];
            let _ = writeln!(
                out,
                "    0.0000    0.0000    0.0000 {:<2}  0  0  0  0  0{:3}  0  0  0  0  0  0",
                e.name, e.valence
            );
        }
        for (e, &m) in p.edges.iter().zip(&p.mult) {
            let _ = writeln!(out, "{:3}{:3}{:3}  0  0  0  0", e.x + 1, e.y + 1, m + 1);
        }
        out.extend_from_slice(b"M  END\n$$$$\n");
    }

    /// Append surge's alphabetic format (`-A`), without a newline: atom and
    /// bond counts, the formula, then each bond as `i-j`, `i=j` or `i#j`,
    /// with atoms numbered by element in formula order.
    pub fn write_alphabetic(&self, out: &mut Vec<u8>) {
        let p = self.phase;
        // Atom i becomes the next unused number of its element's block.
        let mut next = p.type_start;
        let mut labels = [0u8; 64];
        for i in 0..p.n {
            let k = p.colindex[i];
            labels[i] = next[k] as u8;
            next[k] += 1;
        }
        push_small(out, p.n);
        out.push(b' ');
        push_small(out, p.ne_count());
        out.push(b' ');
        out.extend_from_slice(p.f.canonical_form.as_bytes());
        for (e, &m) in p.edges.iter().zip(&p.mult) {
            let (a, b) = (labels[e.x], labels[e.y]);
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            out.push(b' ');
            push_small(out, a as usize);
            out.push(match m {
                0 => b'-',
                1 => b'=',
                _ => b'#',
            });
            push_small(out, b as usize);
        }
    }
}

/// SMILES text of an atom of `e` with `h` hydrogens, padded to 8 bytes.
pub(crate) fn atom_token(e: &Element, h: usize) -> ([u8; 8], u8) {
    let mut text = String::new();
    if !e.organic || (e.lower_valence > 0 && h > 0) {
        text.push('[');
        text.push_str(&e.name);
        if h > 0 {
            text.push('H');
        }
        if h > 1 {
            text += &h.to_string();
        }
        text.push(']');
    } else {
        text.push_str(&e.name);
    }
    let mut bytes = [0; 8];
    let len = text.len().min(8);
    bytes[..len].copy_from_slice(&text.as_bytes()[..len]);
    (bytes, len as u8)
}

/// Decimal digits of `v`, which is below 1000 here (atom and bond counts).
fn push_small(out: &mut Vec<u8>, v: usize) {
    if v >= 100 {
        out.push(b'0' + (v / 100 % 10) as u8);
    }
    if v >= 10 {
        out.push(b'0' + (v / 10 % 10) as u8);
    }
    out.push(b'0' + (v % 10) as u8);
}
