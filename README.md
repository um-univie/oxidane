<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/um-univie/oxidane/main/assets/logo-dark.svg">
    <img src="https://raw.githubusercontent.com/um-univie/oxidane/main/assets/logo.svg" alt="oxidane" width="320">
  </picture>
</p>

# oxidane

[![crates.io](https://img.shields.io/crates/v/oxidane.svg)](https://crates.io/crates/oxidane)
[![docs.rs](https://img.shields.io/docsrs/oxidane)](https://docs.rs/oxidane)
[![PyPI](https://img.shields.io/pypi/v/oxidane.svg)](https://pypi.org/project/oxidane/)
[![Python versions](https://img.shields.io/pypi/pyversions/oxidane.svg)](https://pypi.org/project/oxidane/)
[![npm](https://img.shields.io/npm/v/oxidane.svg)](https://www.npmjs.com/package/oxidane)
[![Try it in the browser](https://img.shields.io/badge/try_it-in_the_browser-2f6f9f)](https://um-univie.github.io/oxidane/)
[![Tests](https://github.com/um-univie/oxidane/actions/workflows/release.yml/badge.svg?branch=main)](https://github.com/um-univie/oxidane/actions/workflows/release.yml)
[![crates.io downloads](https://img.shields.io/crates/d/oxidane.svg?label=crates.io%20downloads)](https://crates.io/crates/oxidane)
[![PyPI downloads](https://img.shields.io/pypi/dm/oxidane.svg?label=PyPI%20downloads)](https://pypi.org/project/oxidane/)
[![MSRV](https://img.shields.io/crates/msrv/oxidane.svg)](https://crates.io/crates/oxidane)
[![License](https://img.shields.io/crates/l/oxidane.svg)](https://github.com/um-univie/oxidane/blob/main/LICENSE)

oxidane is a cheminformatics toolkit for Rust, Python and JavaScript. It covers the
everyday work of handling small molecules: reading SMILES, SMARTS and SDF,
writing canonical SMILES, resolving tautomers and stereochemistry,
substructure search, reactions, fingerprints and descriptors, and 3D
conformer generation.

The library is pure Rust with no C or C++ dependencies, which keeps builds
simple and wheels portable. Its name is the IUPAC name for water.

## Installation

### Rust

```toml
[dependencies]
oxidane = "0.6"
```

Neural-network support is gated behind the optional `ml` feature and is only
needed to train or run models. Parsing, descriptors and featurization are
available without it.

The optional `surge` feature adds `oxidane::surge`, a port of the surge 2.0
structure generator: every constitutional isomer of a molecular formula, with
surge's ring, bond and substructure restrictions, on one or many threads. It
also builds a `surge` executable with surge's command line
(`cargo install oxidane --features surge`).

The optional `network` feature adds `oxidane::network`: reaction networks
grown from rules, saved in a compact binary format, as JSON or as SBML, and
analysed without simulating them, for integer hyperflows to a target and
every autocatalytic core, and drawn as SVG (cookbook recipe 15).

### Python

```sh
uv pip install oxidane          # or: pip install oxidane
```

### JavaScript

```sh
npm install oxidane
```

The same library compiled to WebAssembly, for Node.js, browsers and bundlers,
with TypeScript types; see [`bindings/js`](bindings/js/README.md).

**Coding with an AI assistant?** [`llms.txt`](https://github.com/um-univie/oxidane/blob/main/llms.txt)
gives an agent oxidane's mental model and core idioms in one page, and
[`AGENTS.md`](https://github.com/um-univie/oxidane/blob/main/AGENTS.md) adds the
conventions for working on this repository. To make your own project's agent
use the real API instead of borrowing RDKit names, copy
[`.claude/skills/oxidane/`](https://github.com/um-univie/oxidane/tree/main/.claude/skills/oxidane)
into your project's `.claude/skills/` (Claude Code) or
[`.cursor/rules/oxidane.mdc`](https://github.com/um-univie/oxidane/blob/main/.cursor/rules/oxidane.mdc)
into `.cursor/rules/` (Cursor).

Prebuilt wheels are available on PyPI for Linux (x86-64 and ARM64, glibc and
musl), macOS (Intel and Apple silicon) and Windows (x64 and ARM64), covering
Python 3.9 and later. The development version can be built from source with a
Rust toolchain:

```sh
uv pip install "oxidane @ git+https://github.com/um-univie/oxidane#subdirectory=bindings/python"
```

The core functions accept either a single SMILES string or an entire column:

```python
import oxidane as ox

df["canonical_smiles"] = ox.canonical_smiles(df["smiles"])
df["tautomer_key"] = ox.tautomer_key(df["smiles"])
df["parent"] = ox.parent_compound(df["smiles"])
```

The package also ships a command-line tool, `oxidane-normalize`, which adds
these columns to CSV, TSV and SMILES files. The
[Python README](https://github.com/um-univie/oxidane/blob/main/bindings/python/README.md)
documents the full Python API, including molecule objects, SMARTS, reactions
and inline rendering in Jupyter.

## Quick start

The [cookbook](https://github.com/um-univie/oxidane/blob/main/docs/COOKBOOK.md)
(on docs.rs as `oxidane::cookbook`) has tested recipes for common tasks, from
drug-likeness filters to common cores and isomer generation, and the
practices that keep results reproducible. The Python package has its own
[cookbook](https://github.com/um-univie/oxidane/blob/main/bindings/python/COOKBOOK.md).

```rust
use oxidane::prelude::*;

// Parse. A SMILES can hold several disconnected molecules, so you get a Vec.
let aspirin = MolecularGraph::from_smiles_single("CC(=O)Oc1ccccc1C(=O)O").unwrap();

assert_eq!(aspirin.molecular_formula().to_string(), "C9H8O4");

// Substructure search. This is a carboxylic acid.
assert!(matches_cxsmarts(&aspirin, "[CX3](=O)[OX2H1]").unwrap());

// Two writings of the same molecule canonicalise to one string.
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;

assert_eq!(
    canonicalize_and_sort_smiles("CC(=O)Oc1ccccc1C(=O)O", false).unwrap(),
    canonicalize_and_sort_smiles("O=C(C)Oc1ccccc1C(O)=O", false).unwrap(),
);
```

## Features

- **File formats:** SMILES, SDF/MOL (V2000), XYZ, GML and DOT, with SVG
  output for depictions. Wedge bonds in 2D molfiles are interpreted as
  stereocentres. Conformers are written as XYZ frames, molfiles or SDF.
- **Lewis structures from geometry:** bond orders, formal charges and unpaired
  electrons for XYZ input by an exact search over Lewis structures, also
  frame by frame along a trajectory.
- **Perception:** aromaticity, implicit hydrogens, ring systems and every
  stereo class defined by the SMILES specification. CIP labels (R/S, E/Z) are
  assigned by a port of RDKit's CIPLabeler.
- **Canonical SMILES** with full stereochemistry.
- **Tautomers:** a tautomer-invariant key, under which 2-pyridone and
  2-hydroxypyridine compare equal, and a canonical tautomer.
- **Parent compounds** for mass spectrometry libraries: salts and counterions
  are stripped, metal-bound sodium is disconnected, and the protonation state
  is adjusted to the neutral molecule.
- **Substructure search** with CxSMARTS, including recursive SMARTS and
  chirality.
- **Maximum common substructure** via clique search or McSplit.
- **Reactions** defined as reaction SMARTS or MØD GML rules, applicable to
  single molecules or to molecule sets, and drawn as schemes or as one graph
  with the changed bonds marked.
- **Reaction networks** (`network` feature): expansion by rules, binary, JSON
  and SBML files, hyperflows, autocatalytic cores and network drawings.
- **Fingerprints:** Morgan/ECFP, atom pairs, topological torsions, MACCS keys,
  MHFP and MAP4.
- **Descriptors:** Crippen logP and molar refractivity, TPSA, hydrogen-bond
  donors and acceptors, rotatable bonds, Bemis-Murcko scaffolds, and USR/USRCAT
  shape descriptors for 3D structures.
- **Conformer generation** with an ETKDG-style distance-geometry embedder.
- **Force fields:** MMFF94 and UFF, with energies, gradients and minimisation.
- **Machine learning:** atom and bond featurisation, scaffold splits and
  batching for graph neural networks, plus an optional encoder built on
  `candle`.
- **Neural-network potential:** the published AIMNet2 and AIMNet2-NSE
  models give energies, forces and partial charges, for ions and radicals
  too, and AIMNet2-rxn covers transition states and reaction paths of
  neutral H, C, N, O molecules. They run in plain Rust, with no tensor
  library. The weights are not in the repository: `Aimnet2::load_or_fetch`
  and the Python `ox.Aimnet2("aimnet2-rxn")` download them on first use and
  check their SHA-256 digests.

Molecules can be rendered as SVG:

<p align="center">
  <img src="https://raw.githubusercontent.com/um-univie/oxidane/main/assets/readme/molecules.svg" alt="Caffeine, aspirin, (S)-ibuprofen and serotonin, drawn by oxidane" width="100%">
</p>

## Molecular representations

oxidane has two molecule types. `MolecularGraph` holds connectivity only and
is what SMILES parsing produces. `MolecularGeometry` adds atomic coordinates, as read
from XYZ or 3D SDF files or produced by the embedder. Most functionality is
defined on shared traits and behaves identically for both.

```rust
use oxidane::prelude::*;
use oxidane::molecule::descriptors::MolecularDescriptors;

let caffeine =
    MolecularGraph::from_smiles_single("Cn1cnc2c1c(=O)n(C)c(=O)n2C").unwrap();

assert_eq!(caffeine.molecular_formula().to_string(), "C8H10N4O2");
assert!((caffeine.molecular_weight() - 194.19).abs() < 0.01);
```

## Reading SDF files

```rust
use oxidane::prelude::*;
use oxidane::io::SdfParseOptions;

// Hydrogens, stereochemistry and aromaticity are all perceived by default.
let molecules = MolecularGeometry::from_sdf("tests/pentene.sdf").unwrap();
assert_eq!(molecules.len(), 1);

// Or ask for exactly the atoms the file listed, and nothing else.
let literal = MolecularGeometry::from_sdf_with(
    "tests/pentene.sdf",
    SdfParseOptions { hydrogens: false, stereochemistry: false, aromaticity: None },
).unwrap();
assert!(literal[0].atomic_numbers().len() <= molecules[0].atomic_numbers().len());
```

## Substructures and reactions

<p align="center">
  <img src="https://raw.githubusercontent.com/um-univie/oxidane/main/assets/readme/reaction.svg" alt="Acetic acid and ethanol giving ethyl acetate and water, as applied by oxidane" width="90%">
</p>

```rust
use oxidane::prelude::*;
use oxidane::molecule::reaction::ReactionSmarts;

let ester = MolecularGraph::from_smiles_single("CC(=O)OCC").unwrap();

// Every match, as atom indices into the molecule.
let matches = find_cxsmarts_matches(&ester, "[CX3](=O)[OX2][CX4]").unwrap();
assert_eq!(matches.len(), 1);

// Hydrolysis, written as a mapped transformation.
let hydrolysis =
    ReactionSmarts::parse("[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[O:3].[C:4]")
        .unwrap();
let products = hydrolysis.apply(&ester);
assert!(!products.is_empty());
```

## Rule-based molecule generation

Reaction rules can be applied iteratively to expand a set of molecules. The
example below starts from acetic acid, ethanol and glycine and applies ester
and amide formation to every pair of molecules for two rounds. The products
include the glycine oligopeptides:

<p align="center">
  <img src="https://raw.githubusercontent.com/um-univie/oxidane/main/assets/readme/peptides.svg" alt="Glycine growing into diglycine and tetraglycine over two rounds" width="100%">
</p>

```rust
use std::collections::BTreeSet;
use oxidane::prelude::*;
use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
use oxidane::molecule::reaction::ReactionSmarts;

let canonical = |smiles: &str| canonicalize_and_sort_smiles(smiles, false).unwrap();
let rules = [
    // carboxylic acid + alcohol -> ester + water
    "[C:1](=[O:2])[OX2H1:3].[OX2H1:4][CX4:5]>>[C:1](=[O:2])[O:4][C:5].[O:3]",
    // carboxylic acid + amine -> amide + water
    "[C:1](=[O:2])[OX2H1:3].[NX3H2:4][CX4:5]>>[C:1](=[O:2])[N:4][C:5].[O:3]",
]
.map(|rule| ReactionSmarts::parse(rule).unwrap());

let mut molecules: BTreeSet<String> =
    ["CC(=O)O", "CCO", "NCC(=O)O"].into_iter().map(canonical).collect();

for _ in 0..2 {
    let current: Vec<MolecularGraph> = molecules
        .iter()
        .map(|smiles| MolecularGraph::from_smiles_single(smiles).unwrap())
        .collect();
    for rule in &rules {
        for first in &current {
            for second in &current {
                for product in rule.apply_to(&[first, second]) {
                    let written = canonical(&product.to_smiles());
                    molecules.extend(written.split('.').map(String::from));
                }
            }
        }
    }
}

// 3 starting molecules, 5 new ones after the first round and 8 after the
// second, among them the glycine peptides up to tetraglycine.
assert_eq!(molecules.len(), 16);
assert!(molecules.contains(&canonical("NCC(=O)NCC(=O)NCC(=O)NCC(=O)O")));
assert!(molecules.contains(&canonical("CCOC(=O)C")));
```

`oxidane::molecule::rule::ReactionRule` does this bookkeeping for one rule:
its applications give canonical products, how many matching sites give each
product set, and the heavy-atom map of every site. With the `network` feature,
`oxidane::network::expansion::expand` grows the whole network from such rules,
in parallel, with the same result on any number of threads.

## 3D structures

```rust
use oxidane::prelude::*;

let molecule = MolecularGraph::from_smiles_single("C[C@H](N)C(=O)O").unwrap();
let embedded = molecule.embed_3d().unwrap();

// Coordinates for every atom, with the stereocentre the SMILES asked for.
assert_eq!(embedded.positions.len(), embedded.atomic_numbers().len());

// Score or relax a structure with MMFF94, or UFF where MMFF94 has no types.
use oxidane::molecule::forcefield::Field;

let field = Field::best_for(&embedded).unwrap();
let mut positions = embedded.positions.clone();
let energy = field.minimize(&mut positions, 500);
assert_eq!(field.name(), "MMFF94");
assert!(energy <= field.energy(&embedded.positions) + 1e-9);
```

## Related projects

[`chemistry_consts`](https://crates.io/crates/chemistry_consts) provides the
periodic table data used by oxidane: atomic masses, isotopes, radii, valences
and electronegativities.

## Figures

Every figure in this README is rendered by oxidane. The molecule, reaction
and peptide figures are generated by `cargo run --example readme_figures`,
which applies the same rules as the example above.

The logo depicts a water molecule at the H-O-H angle produced by oxidane's
embedder and is generated by `cargo run --example logo`.

## License

MIT, except the isomer generator in `src/surge/` (with `src/bin/surge.rs` and
`tests/surge.rs`), a port of [surge](https://github.com/StructureGenerator/surge)
by Brendan McKay and Christoph Steinbeck, which is under the Apache License
2.0 (`src/surge/LICENSE`, `src/surge/NOTICE`). It is compiled only with the
`surge` feature. The crate as a whole is therefore `MIT AND Apache-2.0`. See
`THIRD_PARTY.md` for other third-party material.
