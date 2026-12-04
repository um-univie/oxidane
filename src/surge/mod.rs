// SPDX-License-Identifier: Apache-2.0
//
// This module, src/surge/, is a Rust port of surge 2.0, the chemical
// structure generator of Brendan McKay and Christoph Steinbeck
// (https://github.com/StructureGenerator/surge). Unlike the rest of oxidane,
// which is MIT licensed, it is licensed under the Apache License, Version 2.0;
// see src/surge/LICENSE and src/surge/NOTICE.
//
// surge is copyright Brendan McKay; this file and the rest of src/surge/ are a
// modified translation of it into Rust.

//! Enumeration of constitutional isomers from a molecular formula: a port of
//! [surge](https://github.com/StructureGenerator/surge) 2.0 (McKay, Yirik and
//! Steinbeck, *J. Cheminform.* 14, 24 (2022)).
//!
//! **Licence:** this module is under the Apache License 2.0, not the MIT
//! licence of the rest of oxidane. It is compiled only with the `surge`
//! feature.
//!
//! Generation runs in three stages, as in surge: canonaut's graph enumeration
//! produces the connected simple graphs on the non-hydrogen atoms, pruned by
//! ring counts and forbidden substructures; each graph is coloured by elements,
//! one colouring per orbit of its automorphism group; each coloured graph
//! gets bond multiplicities, again one per orbit, and the remaining valences
//! are filled with hydrogens. Every constitutional isomer is produced exactly
//! once.
//!
//! The usual entry points are methods on
//! [`MolecularFormula`]: [`isomer_count`](MolecularFormula::isomer_count),
//! [`isomers`](MolecularFormula::isomers) and
//! [`for_each_isomer`](MolecularFormula::for_each_isomer), each with a
//! `_with` variant taking [`IsomerOptions`].
//!
//! ```
//! use oxidane::molecular_formula::MolecularFormula;
//! use oxidane::surge::IsomerOptions;
//! use std::ops::ControlFlow;
//! let benzene: MolecularFormula = "C6H6".parse().unwrap();
//! assert_eq!(benzene.isomer_count().unwrap(), 217);
//! let no_triangles = IsomerOptions { three_cycles: Some((0, Some(0))), ..Default::default() };
//! assert_eq!(benzene.isomer_count_with(&no_triangles).unwrap(), 68);
//!
//! let mut smiles = Vec::new();
//! let butyne: MolecularFormula = "C4H6".parse().unwrap();
//! butyne.for_each_isomer(|isomer| {
//!     smiles.push(isomer.smiles());
//!     ControlFlow::Continue(())
//! }).unwrap();
//! assert_eq!(smiles.len(), 9);
//! assert!(smiles.contains(&"C1C2C1C2".to_string()));
//! ```
//!
//! Generation can run on several threads with the output in the same
//! order: [`IsomerOptions::threads`] for the `MolecularFormula` methods, or
//! [`IsomerGenerator::generate_parallel`] for a visitor of your own.
//!
//! A [`MolecularFormula`] holds elements, not valences, so its elements are
//! taken at surge's lowest valence. For surge's higher valences (`Nx`, `Px`,
//! `Sx`, `Sy`) or `-E` elements in a formula, use
//! [`IsomerGenerator::from_surge_formula`].
//!
//! Aromatic rings come out once per Kekulé structure unless
//! [`IsomerOptions::aromatic_dedup`] says otherwise: surge's carbon-ring
//! test, or oxidane's own aromaticity perception ([`AromaticDedup`]).
//!
//! Not ported: res/mod splitting (`-m`), extra graph-generator
//! arguments (`-G`), gzip output and the `-O` development formats.

// Index loops and argument lists follow surge.c so the two can be read side
// by side.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

mod bits;
mod colour;
mod elements;
mod output;
mod parallel;
mod planarity;
mod prune;
mod rings;

pub use elements::{Element, ElementDefinition, builtin_elements};

use crate::molecular_formula::MolecularFormula;
use crate::molecule::MolecularGraph;
use chemistry_consts::ElementProperties;
pub use output::Isomer;

use canonaut::enumerate::{EnumerateError, EnumerateOptions, GraphEnumerator, MAX_ORDER};
use std::fmt;
use std::ops::ControlFlow;

/// An inclusive range of counts; `None` bounds are unlimited.
pub type CountRange = (usize, Option<usize>);

/// Generation options, named after surge's command-line switches.
#[derive(Clone, Debug)]
pub struct IsomerOptions {
    /// `-e`: bounds on the number of distinct non-hydrogen bonds.
    pub edges: Option<CountRange>,
    /// `-d`: maximum degree, not counting multiplicity or hydrogens.
    pub max_degree: usize,
    /// `-c`: maximum coordination number, hydrogens included. Above 4 only
    /// for atoms without hydrogen neighbours.
    pub max_coordination: usize,
    /// `-T`: no triple bonds.
    pub no_triple_bonds: bool,
    /// `-t`: number of cycles of length 3.
    pub three_cycles: Option<CountRange>,
    /// `-f`: number of cycles of length 4.
    pub four_cycles: Option<CountRange>,
    /// `-p`: number of cycles of length 5.
    pub five_cycles: Option<CountRange>,
    /// `-h`: number of cycles of length 6.
    pub six_cycles: Option<CountRange>,
    /// `-C`: number of chord-free cycles of six carbon atoms.
    pub carbon_six_rings: Option<CountRange>,
    /// `-b`: only rings (equivalently cycles) of even length.
    pub even_cycles_only: bool,
    /// `-P`: require a planar graph.
    pub planar: bool,
    /// `-B`: substructure sets to avoid, numbered 1 to 9 as in the surge
    /// manual.
    pub forbidden: Vec<u8>,
    /// Keep one molecule of each set of Kekulé structures of the same
    /// aromatic molecule; see [`AromaticDedup`].
    pub aromatic_dedup: AromaticDedup,
    /// `-E`: additional elements, appended to [`builtin_elements`].
    pub extra_elements: Vec<ElementDefinition>,
    /// Worker threads for [`MolecularFormula::isomer_count_with`] and
    /// [`MolecularFormula::isomers_with`]; 1 (the default) runs on the
    /// calling thread, 0 uses one per core. Results are the same, in the same
    /// order, for any value.
    pub threads: usize,
}

impl Default for IsomerOptions {
    fn default() -> Self {
        Self {
            edges: None,
            max_degree: 4,
            max_coordination: 4,
            no_triple_bonds: false,
            three_cycles: None,
            four_cycles: None,
            five_cycles: None,
            six_cycles: None,
            carbon_six_rings: None,
            even_cycles_only: false,
            planar: false,
            forbidden: Vec::new(),
            aromatic_dedup: AromaticDedup::Off,
            extra_elements: Vec::new(),
            threads: 1,
        }
    }
}

/// Which Kekulé structures count as the same molecule.
///
/// The generator emits each molecule once per bond assignment, so an aromatic
/// ring with two Kekulé structures (that its symmetry does not already
/// identify) is emitted twice. Both filters keep one of each such set; they
/// differ in which sets they recognize.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AromaticDedup {
    /// Every bond assignment is a separate molecule.
    #[default]
    Off,
    /// surge's `-R`: rings of 6, 10, 14, ... carbon atoms with alternating
    /// single and double bonds may be flipped; the largest assignment is
    /// kept. Heteroatoms, electron counts and exocyclic bonds play no part.
    CarbonRings,
    /// oxidane's aromaticity perception, under the process-wide model of
    /// [`default_aromaticity_model`](crate::molecule::aromaticity::default_aromaticity_model):
    /// two molecules are the same when their canonical SMILES are. The first
    /// in generation order is kept, so every canonical SMILES of the
    /// unfiltered output occurs exactly once. This recognizes every set
    /// `CarbonRings` does and more (heteroaromatic rings, rings with exocyclic
    /// double bonds, fused systems). Only molecules with an alternative bond
    /// assignment are perceived, and none is canonicalized: Kekulé partners
    /// share a coloured graph, so its automorphisms identify them. It costs
    /// several times `CarbonRings`, and is the same for any number of threads.
    Perceived,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IsomerError {
    UnknownElement(String),
    InvalidElement(String),
    InvalidOption(String),
    ImpossibleParity,
    NegativeDbe,
    TooManyAtoms(usize),
    OnlyHydrogen,
    EmptyEdgeRange,
    TooManyEdges,
    /// A graph has more than 64 bonds, the limit for ring-based options.
    TooManyEdgesForRings,
    /// A vertex automorphism group above surge's limit of 10^7 elements.
    GroupTooLarge,
    /// The underlying graph enumeration failed.
    Enumeration(EnumerateError),
}
impl fmt::Display for IsomerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownElement(e) => write!(f, "unknown element name {e}"),
            Self::InvalidElement(e) => write!(f, "{e}"),
            Self::InvalidOption(e) => write!(f, "{e}"),
            Self::ImpossibleParity => write!(f, "impossible parity"),
            Self::NegativeDbe => write!(f, "negative DBE"),
            Self::TooManyAtoms(n) => write!(f, "too many non-hydrogen atoms ({n})"),
            Self::OnlyHydrogen => write!(f, "only hydrogen"),
            Self::EmptyEdgeRange => write!(f, "edge range is empty"),
            Self::TooManyEdges => write!(f, "too many edges"),
            Self::TooManyEdgesForRings => write!(f, "too many edges for badlists or -R"),
            Self::GroupTooLarge => write!(f, "vgroup size greater than 10^7 encountered"),
            Self::Enumeration(e) => write!(f, "graph enumeration: {e}"),
        }
    }
}
impl std::error::Error for IsomerError {}
impl From<EnumerateError> for IsomerError {
    fn from(e: EnumerateError) -> Self {
        Self::Enumeration(e)
    }
}

/// Counts of the three stages; surge's `>Z` line.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IsomerStats {
    /// Simple graphs produced by the graph enumeration.
    pub graphs: u64,
    /// Graphs passing the degree-count filter.
    pub graphs_accepted: u64,
    /// Element-coloured graphs.
    pub coloured_graphs: u64,
    /// Molecules before the aromatic duplicate filter.
    pub molecules_before_aromatic: u64,
    /// Molecules produced.
    pub molecules: u64,
    /// False if the visitor stopped generation early.
    pub completed: bool,
}

type Range64 = (i64, i64);

fn range(r: Option<CountRange>) -> Option<Range64> {
    r.map(|(lo, hi)| {
        (
            lo as i64,
            hi.map_or(i64::MAX, |h| h.min(i64::MAX as usize) as i64),
        )
    })
}

/// Resolved switches, after surge's implications between them.
#[derive(Clone, Debug)]
pub(crate) struct Settings {
    pub triangles: Option<Range64>,
    pub squares: Option<Range64>,
    pub pentagons: Option<Range64>,
    pub hexagons: Option<Range64>,
    pub carbon_rings: Option<Range64>,
    pub triangle_free: bool,
    pub square_free: bool,
    pub bipartite: bool,
    pub bad1: bool,
    pub bad2: bool,
    pub bad3: bool,
    pub bad4: bool,
    pub bad5: bool,
    pub bad6: bool,
    pub bad7: bool,
    pub bad8: bool,
    pub bad9: bool,
    pub need_rings: bool,
    pub aromatic: bool,
    pub perceived: bool,
    pub planar: bool,
    /// Maximum multiplicity minus one: 1 with `-T`, else 2.
    pub max_bond: i32,
}

/// A generator for one formula. Reusable: each `generate` call starts over.
pub struct IsomerGenerator {
    elements: Vec<Element>,
    formula: elements::Formula,
    settings: Settings,
    carbon: Option<usize>,
    min_degree: usize,
}

impl IsomerGenerator {
    /// A generator for `formula`, each element at surge's lowest valence
    /// (or as defined in `options.extra_elements` under its symbol).
    pub fn new(formula: &MolecularFormula, options: &IsomerOptions) -> Result<Self, IsomerError> {
        Self::build(options, |elements| {
            let mut count = vec![0; elements.len()];
            for (&z, &c) in formula.elements() {
                let symbol = z
                    .atomic_symbol()
                    .ok_or_else(|| IsomerError::UnknownElement(format!("Z={z}")))?;
                let i = elements
                    .iter()
                    .position(|e| e.input_name == symbol)
                    .ok_or_else(|| IsomerError::UnknownElement(symbol.to_string()))?;
                count[i] += c;
            }
            Ok(count)
        })
    }

    /// A generator for a formula in surge's own syntax, where element names
    /// may select valences: `CH3NxO2` has a five-valent nitrogen.
    pub fn from_surge_formula(formula: &str, options: &IsomerOptions) -> Result<Self, IsomerError> {
        Self::build(options, |elements| {
            elements::parse_surge_formula(formula, elements)
        })
    }

    fn build(
        options: &IsomerOptions,
        counts: impl FnOnce(&[Element]) -> Result<Vec<usize>, IsomerError>,
    ) -> Result<Self, IsomerError> {
        let mut elements = builtin_elements();
        for (k, def) in options.extra_elements.iter().enumerate() {
            elements::add_element(&mut elements, def, k as u32 + 1)?;
        }
        let mut forbidden = [false; 10];
        for &b in &options.forbidden {
            if !(1..=9).contains(&b) {
                return Err(IsomerError::InvalidOption(format!(
                    "invalid bad list number {b}"
                )));
            }
            forbidden[b as usize] = true;
        }
        let edges = options
            .edges
            .map_or((0, usize::MAX), |(lo, hi)| (lo, hi.unwrap_or(usize::MAX)));
        let count = counts(&elements)?;
        let formula = elements::resolve_formula(
            &count,
            &mut elements,
            edges,
            options.max_degree,
            options.max_coordination,
            MAX_ORDER,
        )?;

        let mut s = Settings {
            triangles: range(options.three_cycles),
            squares: range(options.four_cycles),
            pentagons: range(options.five_cycles),
            hexagons: range(options.six_cycles),
            carbon_rings: range(options.carbon_six_rings),
            triangle_free: false,
            square_free: false,
            bipartite: options.even_cycles_only,
            bad1: forbidden[1],
            bad2: forbidden[2],
            bad3: forbidden[3],
            bad4: forbidden[4],
            bad5: forbidden[5],
            bad6: forbidden[6],
            bad7: forbidden[7],
            bad8: forbidden[8],
            bad9: forbidden[9],
            need_rings: false,
            aromatic: options.aromatic_dedup == AromaticDedup::CarbonRings,
            perceived: options.aromatic_dedup == AromaticDedup::Perceived,
            planar: options.planar,
            max_bond: if options.no_triple_bonds { 1 } else { 2 },
        };
        // surge's main(): implications between switches.
        let max_of = |r: Option<Range64>| r.map_or(i64::MAX, |r| r.1);
        if s.bad5 {
            s.bad6 = false;
        }
        if options.no_triple_bonds {
            s.bad1 = false;
        }
        if s.triangles.is_some()
            && s.squares.is_some()
            && max_of(s.triangles).saturating_add(max_of(s.squares)) <= 1
        {
            s.bad9 = false;
        }
        s.need_rings = s.bad1 || s.bad2 || s.bad3 || s.bad4 || s.bad6 || s.carbon_rings.is_some();
        if s.squares.is_some() && max_of(s.squares) < 6 {
            s.bad7 = false;
        }
        if s.triangles.is_some() && max_of(s.triangles) < 3 {
            s.bad8 = false;
        }
        if s.squares.is_some() && max_of(s.squares) < 2 {
            s.bad8 = false;
        }
        if s.pentagons.is_some() && max_of(s.pentagons) == 0 {
            s.bad8 = false;
        }
        if s.hexagons.is_some() && max_of(s.hexagons) < 3 {
            s.bad4 = false;
        }
        // As in surge, a zero bound restricts the enumeration to triangle-free
        // or square-free graphs.
        if s.triangles.is_some() && max_of(s.triangles) == 0 {
            s.triangle_free = true;
            s.triangles = None;
        }
        if s.squares.is_some() && max_of(s.squares) == 0 {
            s.square_free = true;
            s.squares = None;
        }
        let n = formula.atoms;
        let mut min_degree = 1;
        if formula.hydrogens == 0 && formula.types.iter().all(|&t| elements[t].valence >= 4) {
            min_degree = 2;
        }
        if n == 1 {
            min_degree = 0;
        }
        let carbon = elements.iter().position(|e| e.input_name == "C");
        Ok(Self {
            elements,
            formula,
            settings: s,
            carbon,
            min_degree,
        })
    }

    /// surge's summary of the decoded formula, e.g.
    /// `C6H6  H=6 C=6  nv=6 edges=5-9 DBE=4 maxd=4 maxc=4`.
    pub fn summary(&self) -> String {
        self.formula.summary(&self.elements)
    }
    /// The element table in use, including `-E` additions.
    pub fn elements(&self) -> &[Element] {
        &self.elements
    }

    /// Call `visitor` on every molecule, until it returns `Break`.
    pub fn generate(
        &mut self,
        mut visitor: impl FnMut(&Isomer<'_>) -> ControlFlow<()>,
    ) -> Result<IsomerStats, IsomerError> {
        let f = &self.formula;
        let mut enumerator = self.enumerator()?;
        let mut phase = colour::Phase::new(&self.elements, f, &self.settings, self.carbon);
        let mut error = None;
        let pruner = prune::SurgePrune::new(&self.settings);
        let enumeration_stats = enumerator.generate_pruned(pruner, |graph| {
            match phase.process(graph.adjacency(), &mut visitor) {
                Ok(flow) => flow,
                Err(e) => {
                    error = Some(e);
                    ControlFlow::Break(())
                }
            }
        })?;
        if let Some(e) = error {
            return Err(e);
        }
        let mut stats = phase.stats;
        stats.completed = enumeration_stats.completed;
        Ok(stats)
    }

    /// The graph enumerator, configured as surge configures its graph
    /// generation.
    fn enumerator(&self) -> Result<GraphEnumerator, IsomerError> {
        let f = &self.formula;
        let mut options = EnumerateOptions::new(f.atoms);
        options.min_edges = f.min_edges;
        options.max_edges = Some(f.max_edges);
        options.min_degree = self.min_degree;
        options.max_degree = Some(f.max_degree);
        options.connected = true;
        Ok(GraphEnumerator::new(options)?)
    }

    /// Count without producing output.
    pub fn count(&mut self) -> Result<IsomerStats, IsomerError> {
        self.generate(|_| ControlFlow::Continue(()))
    }
}

/// Constitutional isomer generation (the `surge` feature).
impl MolecularFormula {
    /// The number of constitutional isomers with this formula, with default
    /// [`IsomerOptions`].
    pub fn isomer_count(&self) -> Result<u64, IsomerError> {
        self.isomer_count_with(&IsomerOptions::default())
    }
    /// The number of constitutional isomers satisfying `options`.
    pub fn isomer_count_with(&self, options: &IsomerOptions) -> Result<u64, IsomerError> {
        let mut generator = IsomerGenerator::new(self, options)?;
        let stats = if options.threads == 1 {
            generator.count()?
        } else {
            generator.count_parallel(options.threads)?
        };
        Ok(stats.molecules)
    }
    /// Call `visitor` on every constitutional isomer, until it returns
    /// `Break`. Isomers are borrowed views; this is the fast path.
    pub fn for_each_isomer(
        &self,
        visitor: impl FnMut(&Isomer<'_>) -> ControlFlow<()>,
    ) -> Result<IsomerStats, IsomerError> {
        self.for_each_isomer_with(&IsomerOptions::default(), visitor)
    }
    /// [`for_each_isomer`](Self::for_each_isomer) with `options`.
    pub fn for_each_isomer_with(
        &self,
        options: &IsomerOptions,
        visitor: impl FnMut(&Isomer<'_>) -> ControlFlow<()>,
    ) -> Result<IsomerStats, IsomerError> {
        IsomerGenerator::new(self, options)?.generate(visitor)
    }
    /// Every constitutional isomer as a molecule.
    pub fn isomers(&self) -> Result<Vec<MolecularGraph>, IsomerError> {
        self.isomers_with(&IsomerOptions::default())
    }
    /// [`isomers`](Self::isomers) with `options`.
    pub fn isomers_with(
        &self,
        options: &IsomerOptions,
    ) -> Result<Vec<MolecularGraph>, IsomerError> {
        let mut out = Vec::new();
        if options.threads == 1 {
            self.for_each_isomer_with(options, |isomer| {
                out.push(isomer.to_molecular_graph());
                ControlFlow::Continue(())
            })?;
        } else {
            IsomerGenerator::new(self, options)?.generate_parallel(
                options.threads,
                |isomer, batch: &mut Vec<MolecularGraph>| batch.push(isomer.to_molecular_graph()),
                |batch| {
                    out.extend(batch);
                    ControlFlow::Continue(())
                },
            )?;
        }
        Ok(out)
    }
}
