---
name: oxidane
description: Use when writing Python or Rust code with the oxidane cheminformatics library (import oxidane as ox) - SMILES/SMARTS, canonical SMILES, tautomers, parent compounds, fingerprints, descriptors, common substructures, isomers, reactions, SVG depiction. Gives the real API so code does not borrow RDKit names.
---

# Oxidane

Oxidane is a cheminformatics library written in Rust with a Python package
(`pip install oxidane`, import as `ox`). It reads and writes SMILES and SMARTS,
normalizes compound records (canonical SMILES, tautomer keys, canonical
tautomers, parent compounds), computes Morgan/ECFP and MACCS fingerprints and
Lipinski descriptors, finds maximum common substructures, enumerates isomers
of a formula (a port of surge 2.0), applies reaction SMARTS and draws SVG.
Batch functions take a list or pandas column of SMILES and run on every core
with the GIL released. Version 0.6.1.

## Mental model

- Everything is on the top-level module: `import oxidane as ox`. There is no
  `Chem` submodule and no RDKit-style CamelCase API.
- Two ways in. Module-level batch functions (`canonical_smiles`,
  `tautomer_key`, `canonical_tautomer`, `parent_compound`,
  `morgan_fingerprint`, `maccs_keys`, `descriptors`) take one SMILES or a
  sequence and return one result per input. `ox.Molecule(smiles)` is a parsed
  graph for per-molecule work.
- A `Molecule` stores every hydrogen as an explicit atom after the heavy atoms.
  Atom indices never change on edits; edits return a new molecule.
- Functions that compare molecules (`find_common_core`, the MCS functions,
  `ReactionSmarts.apply`) accept SMILES strings or `Molecule`s.
- Fingerprints are `bytes`; keys and fingerprints are comparable only within
  one oxidane version and one set of options.
- Results never depend on the number of threads.

## Core idioms (Python)

```python
import oxidane as ox  # everything is on the top-level module

# 1. Batch functions take one SMILES or a list/pandas column and use every core.
ox.canonical_smiles(["OCC", "C(O)C"])                 # ['OCC', 'OCC']
ox.tautomer_key(["O=c1[nH]cccc1", "Oc1ncccc1"])        # two equal keys
ox.canonical_tautomer("Oc1ccccn1")                    # 'O=c1[nH]cccc1'
ox.parent_compound("CC(=O)O[Na]")                     # 'OC(=O)C', salts stripped

# 2. Unreadable SMILES: errors="keep" (default for normalization), "none" or "raise".
assert ox.canonical_smiles(["CCO", "C1CC"], errors="none") == ["OCC", None]

# 3. Fingerprints are packed bytes; compare with tanimoto / bulk_tanimoto.
fps = ox.morgan_fingerprint(["CCO", "CCN", "c1ccccc1O"])  # radius 2 (ECFP4), 2048 bits
scores = ox.bulk_tanimoto(fps[0], fps)                    # [1.0, 0.33..., 0.07...]
keys = ox.maccs_keys("c1ccccc1O")                         # 21 bytes, 167 bits

# 4. Descriptors: one dict per molecule (None if unreadable); pandas.DataFrame([r or {} for r in rows]).
d = ox.descriptors("CC(=O)Nc1ccc(O)cc1")
assert (d["num_h_donors"], d["num_h_acceptors"], round(d["tpsa"], 2)) == (2, 2, 49.33)

# 5. A Molecule for per-molecule work. Hydrogens are explicit atoms after the heavy ones.
mol = ox.Molecule("CC(=O)Nc1ccc(O)cc1")
assert (mol.num_atoms(), mol.num_heavy_atoms()) == (20, 11)
assert mol.molecular_formula() == "C8H9NO2"

# 6. Substructure search: SMARTS strings, or a compiled ox.Smarts reused across molecules.
amide = ox.Smarts("[CX3](=O)[NX3]")
assert mol.contains(amide) and mol.find_matches(amide) == [[1, 2, 3]]  # query-ordered atoms

# 7. Common cores: SMILES strings or Molecules; always give a timeout.
core = ox.find_common_core(["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1"],
                           bonds="aromatic_as_single", ring_matches_ring_only=True,
                           complete_rings_only=True, timeout=10)
assert core.num_bonds == 11 and not core.timed_out

# 8. Edits return new molecules; indices are stable.
ring = ox.Molecule("CCCC").with_bond(0, 3, adjust_hydrogens=True)
assert ring.to_canonical_smiles() == "C1CCC1"

# 9. Stereo: CIP labels, '?' for centres the input left open.
assert ox.Molecule("C[C@@H](C(=O)O)N").stereocentres() == [(1, "S")]

# 10. Masses: monoisotopic_mass for neutral molecules, ion_mass for m/z of charged species.
assert round(ox.Molecule("C[NH3+]").ion_mass(), 4) == 32.0495

# 11. Reactions: mapped reaction SMARTS; each result is one molecule holding all products.
rxn = ox.ReactionSmarts("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]")
assert [p.to_canonical_smiles() for p in rxn.apply("CC(=O)O")] == ["O=C([O-])C"]

# 12. Drawing: SVG text, highlights from find_matches; mol.plot() in Jupyter.
svg = mol.to_svg(highlight_atoms=[1, 2, 3])
scheme = rxn.to_svg()  # style="its" draws one graph with the changed bonds marked

# 13. Isomers of a formula (surge 2.0 port): count first, then generate.
assert ox.count_isomers("C6H6") == 217
assert ox.generate_isomers("C4H6", limit=3) == ["C=C=CC", "C=CC=C", "C#CCC"]

# 14. Whole files, streamed in bounded memory: ox.process_file("in.csv", "out.csv", smiles_column="smiles")
```

## Do not

- Do not use RDKit names: there is no `Chem`, `MolFromSmiles`, `GetNumAtoms` or
  `GetMorganFingerprintAsBitVect`. The error message names the oxidane spelling.
- Do not loop over SMILES calling `ox.Molecule` when a batch function exists; the
  batch functions are many times faster and release the GIL.
- Do not compare oxidane fingerprints with RDKit fingerprints, or keys from
  different oxidane versions or options.
- Do not expect `num_atoms()` to count heavy atoms only; use `num_heavy_atoms()`.
- Do not treat a tautomer key as a SMILES; use `canonical_tautomer` for a structure.
- Do not run `find_common_core` on large or symmetric molecules without `timeout`,
  and check `core.timed_out`.

## Docs

- [Python README](https://github.com/um-univie/oxidane/blob/main/bindings/python/README.md): every Python function with examples
- [Python cookbook](https://github.com/um-univie/oxidane/blob/main/bindings/python/COOKBOOK.md): tested recipes and good practice
- [Type stubs](https://github.com/um-univie/oxidane/blob/main/bindings/python/python/oxidane/_oxidane.pyi): signatures and docstrings of the whole Python API
- [Morgan fingerprints for millions of SMILES](https://github.com/um-univie/oxidane/blob/main/bindings/python/docs/morgan-fingerprints-for-millions-of-smiles.md): timings against RDKit
- [Multithreaded SMILES standardization](https://github.com/um-univie/oxidane/blob/main/bindings/python/docs/multithreaded-smiles-standardization.md)
- [Lipinski descriptors for a compound library](https://github.com/um-univie/oxidane/blob/main/bindings/python/docs/lipinski-descriptors-for-a-compound-library.md): agreement with RDKit
- [Rust cookbook](https://github.com/um-univie/oxidane/blob/main/docs/COOKBOOK.md) and [API on docs.rs](https://docs.rs/oxidane)
- [AGENTS.md](https://github.com/um-univie/oxidane/blob/main/AGENTS.md): conventions for working on the repository

## Optional

- [llms-full.txt](https://github.com/um-univie/oxidane/blob/main/llms-full.txt): this file plus the full Python API reference and both cookbooks
