# Oxidane Python Cookbook

Recipes for common tasks with the `oxidane` Python package. `pytest` runs
every code block in this file (`tests/test_cookbook.py`), so the code and the
numbers in it match the current release. Each block stands alone.

The Rust crate has its own cookbook in `docs/COOKBOOK.md` of the repository,
with recipes for scaffolds, 3D conformers and machine-learning data, which
the Python package does not expose yet. Task pages with timings against RDKit
are in `docs/`.

## Contents

1. [Canonical SMILES, tautomer keys and parents for many records](#1-canonical-smiles-tautomer-keys-and-parents-for-many-records)
2. [Normalizing a file](#2-normalizing-a-file)
3. [Formulas and ion masses](#3-formulas-and-ion-masses)
4. [Substructure queries](#4-substructure-queries)
5. [Common cores of a compound series](#5-common-cores-of-a-compound-series)
6. [Queries written from molecules](#6-queries-written-from-molecules)
7. [Stereocentres and stereo editing](#7-stereocentres-and-stereo-editing)
8. [Building and editing graphs](#8-building-and-editing-graphs)
9. [Reaction templates](#9-reaction-templates)
10. [Depictions and highlights](#10-depictions-and-highlights)
11. [Isomers from a molecular formula](#11-isomers-from-a-molecular-formula)
12. [Fingerprints, similarity and descriptors](#12-fingerprints-similarity-and-descriptors)

## Good practice

**Pass lists, not loops.** `canonical_smiles`, `tautomer_key`,
`canonical_tautomer` and `parent_compound` accept one SMILES or a whole
sequence, such as a list or a pandas column. Given a sequence they release the
GIL and spread the work over every core, which is many times faster than a
Python loop over single strings. `threads` caps the number of cores.

**Decide what a bad record should become.** The batch functions never stop on
a SMILES they cannot read. With `errors="keep"`, the default, the input comes
back unchanged and a warning names it. `errors="none"` returns `None`, which
pandas shows as missing, and `errors="raise"` stops at the first one. Missing
inputs (`None`, `NaN`, `pandas.NA`) always come back as `None`.

**Compile a query you reuse.** `molecule.contains("...")` parses the SMARTS on
every call. For a query run over many molecules, build `Smarts("...")` once
and pass that.

**Compare like with like.** Canonical SMILES and tautomer keys are only
comparable when both sides come from the same options and the same oxidane
version. Store `oxidane.__version__` next to any key you persist.

**Give long searches a time budget.** A maximum common substructure search
over large or symmetric molecules can take minutes. Pass `timeout` and check
`core.timed_out`: a timed-out core is common to every molecule, but a larger
one may exist.

**Expect identical output on any number of threads.** The batch functions and
the isomer generator return the same results in the same order on one thread
or many.

---

## 1. Canonical SMILES, tautomer keys and parents for many records

Canonical SMILES removes differences in atom order and Kekulé structure.
Tautomer keys also erase where mobile protons sit, so 2-pyridone and
2-hydroxypyridine share one key. The key is an opaque string for grouping, not
a SMILES. `canonical_tautomer` instead writes one representative tautomer as
SMILES. `parent_compound` reduces salts, metal salts drawn with bonds and
protonated forms to the neutral parent compound, the form spectral libraries
record.

```python
import oxidane as ox

smiles = ["OCC", "C(O)C", "not a smiles", None]
assert ox.canonical_smiles(smiles) == ["OCC", "OCC", "not a smiles", None]
assert ox.canonical_smiles(smiles, errors="none") == ["OCC", "OCC", None, None]

pyridone, hydroxypyridine = ox.tautomer_key(["O=c1[nH]cccc1", "Oc1ncccc1"])
assert pyridone == hydroxypyridine
assert ox.canonical_tautomer("Oc1ncccc1") == "O=c1[nH]cccc1"

# Propranolol hydrochloride and sodium acetate drawn with an O-Na bond.
assert ox.parent_compound(["CC(C)NCC(O)COc1cccc2ccccc12.Cl", "CC(=O)O[Na]"]) == [
    "OC(COc1cccc2ccccc12)CNC(C)C",
    "OC(=O)C",
]
```

With pandas, pass the column and assign the result:
`frame["key"] = ox.tautomer_key(frame["smiles"], errors="none")`.

---

## 2. Normalizing a file

`process_file` reads a CSV, TSV or SMILES file, optionally gzipped, and writes
it back with `canonical_smiles`, `tautomer_key` and `canonical_tautomer`
columns appended. Unreadable records are kept as they were, named on stderr
and counted in the returned summary. `parent=True` computes the columns from
each record's parent compound. The `oxidane-normalize` command does the same
from a shell.

```python
import os
import tempfile

import oxidane as ox

folder = tempfile.mkdtemp()
source = os.path.join(folder, "compounds.csv")
target = os.path.join(folder, "normalized.csv")
with open(source, "w") as handle:
    handle.write("id,smiles\n1,Oc1ccccn1\n2,CC(=O)O[Na]\n3,nonsense\n")

summary = ox.process_file(source, target, smiles_column="smiles", parent=True)
assert summary == {"rows": 3, "unparsed": 1}

lines = open(target).read().splitlines()
assert lines[0] == "id,smiles,canonical_smiles,tautomer_key,canonical_tautomer"
assert lines[1].startswith("1,Oc1ccccn1,O=c1[nH]cccc1,")
assert lines[2].startswith("2,CC(=O)O[Na],OC(=O)C,")
```

---

## 3. Formulas and ion masses

`monoisotopic_mass` sums neutral atoms, which is right for a neutral molecule.
For an ion, `ion_mass` also subtracts one electron per positive charge. At
m/z 195 the difference is 0.55 mDa, or 2.8 ppm, enough to matter at the
tolerances of high-resolution instruments.

```python
import oxidane as ox

protonated_caffeine = ox.Molecule("Cn1c[nH+]c2c1c(=O)n(C)c(=O)n2C")
assert protonated_caffeine.molecular_formula() == "C8H11N4O2"
assert protonated_caffeine.molecular_formula(charge=True) == "C8H11N4O2+"
assert protonated_caffeine.formal_charge() == 1
assert abs(protonated_caffeine.ion_mass() - 195.087652) < 1e-6
assert abs(protonated_caffeine.monoisotopic_mass() - 195.088201) < 1e-6
```

---

## 4. Substructure queries

A match is a monomorphism: every query atom and bond maps onto a distinct
molecule atom and bond. `find_matches` lists molecule atoms in query order, so
the first entry is the atom matched by the query's first atom. By default it
drops mappings onto the same set of atoms, so a phenyl ring appears once.
`uniquify=False` keeps all twelve symmetric mappings of benzene onto itself.

```python
import oxidane as ox

penicillin = ox.Molecule("CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O")

assert penicillin.contains_smarts("[C&r4](=O)[N&r4]")  # the beta-lactam

acid = ox.Smarts("[CX3](=O)[OX2H1]")  # compiled once, reused below
assert penicillin.contains(acid)
assert penicillin.find_matches(acid) == [[20, 21, 22]]

assert len(penicillin.find_matches("c1ccccc1")) == 1
assert len(penicillin.find_matches("c1ccccc1", uniquify=False)) == 12
```

---

## 5. Common cores of a compound series

`find_common_core` returns the largest substructure shared by every molecule,
in the first molecule's atom indices, together with a SMARTS that matches each
input. The options decide what counts as the same. The defaults compare
elements, require equal bond orders and ask for one connected piece. For a
chemist's core, also let aromatic bonds match single ones, keep ring atoms on
rings and keep rings whole.

```python
import oxidane as ox

series = [ox.Molecule(s) for s in
          ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1", "CC(=O)Nc1ccc(OC(C)=O)cc1"]]

core = ox.find_common_core(
    series,
    bonds="aromatic_as_single",
    ring_matches_ring_only=True,
    complete_rings_only=True,
    timeout=10,
)
assert not core.timed_out
assert (core.num_atoms, core.num_bonds) == (11, 11)  # the 4-acetamidophenol skeleton
assert all(molecule.contains(core.smarts) for molecule in series)

# Two molecules: the maximum common edge subgraph.
pair = ox.find_maximum_common_edge_subgraph(series[0], series[1], timeout=10)
assert pair.num_bonds == 11
```

---

## 6. Queries written from molecules

`to_smarts` writes a query whose atom `i` is the molecule's atom `i`, explicit
hydrogens and stereo included, so match mappings refer to positions you
already know. `to_query_smarts` writes a shorter, readable query over the
heavy atoms, with hydrogens and charges left open, and returns which molecule
atom each query atom came from.

```python
import oxidane as ox

alanine = ox.Molecule("C[C@@H](C(=O)O)N")  # L-alanine
exact = alanine.to_smarts()
assert "@" in exact and "@" not in alanine.to_smarts(drop_stereo=True)

d_alanine = ox.Molecule("C[C@H](C(=O)O)N")
assert alanine.contains(exact)
assert not d_alanine.contains(exact)

readable, atoms = alanine.to_query_smarts()
assert readable == "[#6]-[#6](-[#6](=[#8])-[#8])-[#7]"
assert atoms == [0, 1, 2, 3, 4, 5]
assert d_alanine.contains(readable)
```

---

## 7. Stereocentres and stereo editing

`stereocentres` lists tetrahedral centres with their CIP labels. With
`include_unassigned=True` it also lists centres the input left open, marked
`?`, which flags records with incomplete stereochemistry. Stored tags are 1 or
2, relative to the atom's neighbours in index order, and 0 for none.

```python
import oxidane as ox

alanine = ox.Molecule("C[C@@H](C(=O)O)N")
assert alanine.stereocentres() == [(1, "S")]

racemic_ibuprofen = ox.Molecule("CC(C)Cc1ccc(cc1)C(C)C(=O)O")
assert racemic_ibuprofen.stereocentres() == []
assert racemic_ibuprofen.stereocentres(include_unassigned=True) == [(10, "?")]

flat = alanine.without_stereochemistry()
assert flat.to_smiles() == "CC(C(=O)O)N"
assert flat.with_tetrahedral_tag(1, 1).stereocentres() == [(1, "R")]
```

---

## 8. Building and editing graphs

Every edit returns a new molecule and leaves the original as it was. `with_bond` and
`without_bond` add and remove bonds, and `adjust_hydrogens=True` takes or
gives back the hydrogens the new valences need. `subgraph` extracts atoms by
index. Without `include_hydrogens=True` it leaves the hydrogens behind and
the extracted atoms become radicals. `from_graph` builds a molecule from
element numbers and a bond list exactly as given, and fills `None` entries of
`hydrogens` from the valence model. Parsing adds explicit hydrogens after the
heavy atoms, so ethanol has nine atoms and three of them are heavy.

```python
import oxidane as ox

ethanol = ox.Molecule("CCO")
assert (ethanol.num_atoms(), ethanol.num_heavy_atoms()) == (9, 3)
assert ethanol.bonds()[0] == (0, 1, "-")

butane = ox.Molecule("CCCC")
assert butane.with_bond(0, 3, adjust_hydrogens=True).to_canonical_smiles() == "C1CCC1"
assert butane.without_bond(1, 2, adjust_hydrogens=True).to_canonical_smiles() == "CC.CC"

heavy = [i for i, z in enumerate(ethanol.atomic_numbers()) if z != 1]
assert ethanol.subgraph(heavy, include_hydrogens=True).to_canonical_smiles() == "OCC"
assert ethanol.subgraph(heavy).to_canonical_smiles() == "[O][C][C]"

formaldehyde = ox.Molecule.from_graph([6, 8], [(0, 1, "=")], hydrogens=[None, None])
assert formaldehyde.to_canonical_smiles() == "O=C"
```

---

## 9. Reaction templates

A reaction SMARTS rewrites mapped atoms. Every template atom needs its own map
number, because unmapped reagents and byproducts are not inferred. Each result
of `apply_to` holds the whole rewritten graph, so the amide and the water come
back as two components of one molecule. A template is a graph rewrite and
predicts neither feasibility nor yield.

```python
import oxidane as ox

amide_coupling = ox.ReactionSmarts(
    "[C:1](=[O:2])[O;H1:3].[N;H2:4]>>[C:1](=[O:2])[N:4].[O:3]"
)
products = amide_coupling.apply_to([ox.Molecule("c1ccccc1C(=O)O"), ox.Molecule("CN")])
assert [p.to_canonical_smiles() for p in products] == ["O.O=C(NC)c1ccccc1"]
```

`to_svg` draws the template as a scheme, or with `style="its"` as one graph, the
imaginary transition state, with the formed, broken and changed bonds marked.
Given `reactants`, it draws every outcome. In a notebook, `plot` takes the same
arguments.

```python
import oxidane as ox

ester_cleavage = ox.ReactionSmarts("[C:1](=[O:2])[O:3][C:4]>>[C:1](=[O:2])[O:3].[C:4]")
assert ester_cleavage.to_svg().startswith("<svg")
assert ester_cleavage.to_svg(style="its").startswith("<svg")
assert ester_cleavage.to_svg(reactants=[ox.Molecule("CC(=O)OC")]).startswith("<svg")
```

---

## 10. Depictions and highlights

`to_svg` returns a self-contained SVG, and `plot` shows it in a notebook.
`highlight_atoms` takes atom indices or a mapping from index to colour, which
makes it a natural partner of `find_matches`. Bonds between two highlighted
atoms of one colour are highlighted with them. `atom_notes` writes text beside
an atom. Crowded bridged systems get a best-effort layout, so look at complex
structures before publishing a drawing.

```python
import oxidane as ox

aspirin = ox.Molecule("CC(=O)Oc1ccccc1C(=O)O")
ester = aspirin.find_matches("[CX3](=O)[OX2][c]")[0]
assert ester == [1, 2, 3, 4]

svg = aspirin.to_svg(width=500, height=350, highlight_atoms=ester,
                     atom_notes={ester[0]: "ester"})
assert svg.startswith("<svg") and "ester" in svg

coloured = aspirin.to_svg(highlight_atoms={i: "#78beff" for i in ester})
assert "#78beff" in coloured
```

---

## 11. Isomers from a molecular formula

`count_isomers` and `generate_isomers` run oxidane's port of the surge 2.0
structure generator (McKay, Yirik and Steinbeck, *J. Cheminform.* 14, 24
(2022)). They return every constitutional isomer of a formula, the same
molecules in the same order as the C program. Counts grow steeply: C6H6 has
217 isomers, C9H9NO2 has 467 million. Count first, and use `limit` when you
only need a sample. The generator is under the Apache License 2.0, unlike the
rest of oxidane.

```python
import oxidane as ox

assert ox.count_isomers("C6H6") == 217
# No three-membered rings, no triple bonds.
assert ox.count_isomers("C6H6", three_cycles=0, no_triple_bonds=True) == 40

assert ox.generate_isomers("C4H6", limit=3) == ["C=C=CC", "C=CC=C", "C#CCC"]
assert ox.generate_isomers("C7H8O", threads=4) == ox.generate_isomers("C7H8O")

# Every isomer is a readable SMILES, and no two are the same molecule.
isomers = ox.generate_isomers("C4H6")
assert len(set(ox.canonical_smiles(isomers))) == len(isomers) == 9
```

---

## 12. Fingerprints, similarity and descriptors

`morgan_fingerprint` and `maccs_keys` return packed `bytes` per SMILES,
computed on every core for a list. `bulk_tanimoto` scores one query against
a whole library. `descriptors` returns the Lipinski and Veber properties as a
dict per molecule. The fingerprint bits are oxidane's own, so compare them
only with oxidane fingerprints of the same radius, length and version.
`docs/morgan-fingerprints-for-millions-of-smiles.md` has timings against
RDKit.

```python
import oxidane as ox

library = ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1", "CCCCCC", "not a smiles"]
fingerprints = ox.morgan_fingerprint(library)  # radius 2 (ECFP4), 2048 bits
assert len(fingerprints[0]) == 256 and fingerprints[3] is None

scores = ox.bulk_tanimoto(ox.morgan_fingerprint("CC(=O)Nc1ccc(O)cc1"), fingerprints)
assert scores[0] == 1.0 and scores[1] > 0.5 > scores[2] and scores[3] is None

properties = ox.descriptors("CC(=O)Nc1ccc(O)cc1")
assert (properties["num_h_donors"], properties["num_h_acceptors"]) == (2, 2)
assert round(properties["tpsa"], 2) == 49.33
```
