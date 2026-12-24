# oxidane for JavaScript

oxidane is a cheminformatics toolkit written in Rust. This package is the
same library compiled to WebAssembly, for Node.js, browsers and bundlers, with
TypeScript types. The Rust crate and the Python package are on
[crates.io](https://crates.io/crates/oxidane) and
[PyPI](https://pypi.org/project/oxidane/).

```sh
npm install oxidane
```

## Node.js

```js
const ox = require('oxidane');

const mol = new ox.Molecule('CC(=O)Nc1ccc(O)cc1');
mol.toCanonicalSmiles();            // one string per molecule, whatever the writing
mol.tautomerKey();                  // shared by every tautomer
mol.molecularFormula();             // 'C8H9NO2'
mol.contains('c[OH]');              // SMARTS search
const fp = mol.morganFingerprint(); // Uint8Array, 2048 bits packed
ox.tanimoto(fp, new ox.Molecule('CC(=O)Nc1ccc(OC)cc1').morganFingerprint());

const conformer = mol.embed(1);    // 3D: distance geometry + MMFF94
conformer.energy();                 // kcal/mol
conformer.toXyz();
```

## Browsers and bundlers

The web build is an ES module that loads its WebAssembly once:

```js
import init, { Molecule } from 'oxidane/web';

await init();
document.body.innerHTML = new Molecule('c1ccccc1O').toSvg();
```

With a bundler, `import { Molecule } from 'oxidane'` resolves to the same
build; call `init()` before the first use.

## What is included

- **Reading:** SMILES, InChI, MOL blocks (`Molecule.fromMolblock`), SDF and
  multi-frame XYZ text (`MolecularGeometry.fromSdf`, `MolecularGeometry.fromXyz`, which
  assigns bond orders and charges from the geometry, bonds to metals as
  dative).
- **Identity:** canonical SMILES, tautomer keys, normalized tautomers, parent
  compounds.
- **Search and properties:** SMARTS substructure search, Morgan fingerprints,
  MACCS keys, Tanimoto, formula and masses, logP, TPSA, hydrogen-bond donors
  and acceptors, rotatable bonds, rings, Bemis-Murcko scaffolds.
- **Depiction:** 2D SVG.
- **3D:** conformers (`embed`, `conformers`), MMFF94 and UFF energies and
  minimization, XYZ and MOL output.

Molecules are read from strings, since WebAssembly has no file system, and
work runs on the calling thread. Coordinates and energies are the same bits as
in the native Rust and Python builds.

Licence: MIT; parts under Apache-2.0, listed in `THIRD_PARTY.md`.
