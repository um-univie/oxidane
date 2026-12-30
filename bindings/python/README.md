# Oxidane Python bindings

The `oxidane` package brings the Rust library to Python. It computes
canonical SMILES, tautomer keys and canonical tautomers at the scale of
millions of molecules, and provides molecule objects, SMARTS queries,
reactions and SVG rendering in Jupyter. The only requirement is Python 3.9 or
later.

[COOKBOOK.md](COOKBOOK.md) has tested recipes for common tasks and the
practices that keep results reproducible.

For AI coding assistants, the repository root has
[`llms.txt`](https://github.com/um-univie/oxidane/blob/main/llms.txt) (the API
in one page) and ready-made rule files for Claude Code
([`.claude/skills/oxidane/`](https://github.com/um-univie/oxidane/tree/main/.claude/skills/oxidane))
and Cursor ([`.cursor/rules/oxidane.mdc`](https://github.com/um-univie/oxidane/blob/main/.cursor/rules/oxidane.mdc)).
Copy one into your project so its agent uses oxidane's API.

## Installation

Prebuilt wheels are published on PyPI for Linux x86-64 and ARM64 (glibc and
musl), macOS (Intel and Apple silicon) and Windows (x64 and ARM64):

```sh
uv venv && source .venv/bin/activate
uv pip install oxidane                       # or: pip install oxidane
```

Each `v*` tag builds the wheels and the source distribution in CI and
uploads them to PyPI. Wheels for an untagged commit can be produced by the
same workflow: on the repository's Actions tab, run "Build the Python wheels",
download the `oxidane-python-wheels` artifact, and install it with
`uv pip install --no-index --find-links <unpacked folder> oxidane`.

Installing from the repository compiles the native module and therefore
requires a Rust toolchain (`curl https://sh.rustup.rs -sSf | sh`); the build
takes a few minutes:

```sh
uv pip install "oxidane @ git+https://github.com/um-univie/oxidane#subdirectory=bindings/python"
uv pip install ./bindings/python             # or from a clone, at its root
uv tool install ./bindings/python            # only the oxidane-normalize command, on PATH
```

The `notebook` extra (`./bindings/python[notebook]`) installs IPython and
ipykernel for Jupyter rendering. Building redistributable wheels is described
under [Build and verification](#build-and-verification).

## Normalizing files and databases

The `oxidane-normalize` command (equivalently `python -m oxidane`) appends
three columns to every row of a CSV, TSV or SMILES file. Input is streamed and
processed on all cores, so memory use stays constant regardless of file size:

```sh
oxidane-normalize molecules.smi molecules.tsv                 # SMILES in the first column
oxidane-normalize data.csv data_out.csv --smiles-column smiles   # by header name
oxidane-normalize CID-SMILES.gz keys.tsv.gz -s 1 -c tautomer_key # 2nd column, gzip, one result
sqlite3 -tabs compounds.db "SELECT id, smiles FROM compounds" | oxidane-normalize - out.tsv -s 1
oxidane-normalize --help
```

The three output columns are:

| column | content | intended use |
|---|---|---|
| `canonical_smiles` | the input as canonical SMILES | exact deduplication |
| `tautomer_key` | an identifier shared by all tautomers and protonation arrangements (zwitterions, salts) of a compound | grouping and joining; not a structure |
| `canonical_tautomer` | the single tautomer to which every member of the class normalizes, as canonical SMILES | storage and downstream computation |

No other changes are made. Counterions, charges that no tautomer removes,
isotopes and stereochemistry are preserved, and the components of a salt are
sorted, so `[Na+].CC([O-])=O` and `CC(=O)[O-].[Na+]` give identical output. To
store parent compounds instead, add `--parent` (see below).

### Parent compounds

In a spectral library, the structure of interest is the neutral molecule M
whose ion was measured (the M of `[M+H]+` or `[M+Na]+`), not the salt,
zwitterion or cation that happened to be deposited. With `--parent`, every
column is computed on this parent compound rather than on the SMILES as
written, and an additional `parent` column contains the parent itself:

```sh
oxidane-normalize library.csv out.csv -s smiles --parent -c parent,canonical_tautomer
```

The Python equivalent is `ox.parent_compound`, which, like the other
functions, accepts a single SMILES or a column:

```python
ox.parent_compound("CC[NH3+].[Cl-]")             # 'NCC'
ox.parent_compound("CC(=O)O[Na]")                # 'OC(=O)C', covalently bound sodium
ox.parent_compound("[NH3+]CC([O-])=O")           # 'OC(=O)CN', glycine
ox.parent_compound("C[N+](C)(C)CC(=O)O")         # 'O=C([O-])C[N+](C)(C)C', betaine
ox.parent_compound("C[S+](C)[O-]")               # 'S(=O)(C)C'
ox.parent_compound("[O-]c1cccc[n+]1C")           # 'O=c1n(cccc1)C', the pyridone
ox.parent_compound("CCCO.c1ccccc1N")             # 'Nc1ccccc1.OCCC', nothing guessed
```

The parent is derived in four steps:

1. **Metal disconnection.** Bonds from Li, Na, K, Rb, Cs, Be, Mg, Ca, Sr or Ba
   to N, O, S, Se or a halogen are broken, and the metal is released as its
   cation. Disable with `disconnect_metals=False`.
2. **Tautomer normalization.** Each component is replaced by its canonical
   tautomer, so `[S+][O-]` becomes `S=O` and a pyridone drawn as its betaine
   becomes the pyridone. Inputs that share a tautomer key yield the same
   parent.
3. **Neutralization.** Charges that can be removed by a proton are removed:
   protonated amines and pyridines, carboxylates, protonated N-oxides and
   nitro groups. A charge that no proton can remove, such as that of a
   quaternary ammonium or a flavylium, is balanced by the strongest acid in the
   molecule (sulfonic, then phosphoric, then carboxylic). Carnitine and the
   betaines are therefore zwitterions, observed as `[M+H]+`, while choline,
   which has no acid, remains a cation, observed as `[M]+`. Phenols, alcohols
   and NH groups are never treated as acids, so anthocyanins and cationic dyes
   remain cations, and zwitterions that are already neutral, such as phenolate
   betaines or resazurin, are never charged. Charge-separated notations of
   groups (nitro, N-oxide, azide) are left unchanged. Disable with
   `neutralize=False`.
4. **Salt stripping.** Repeated components are written once, and components
   without carbon as well as common counterions and solvents (acetate,
   trifluoroacetate, citrate, tartrate, mesylate, tosylate, pamoate, stearate,
   meglumine, ethanol, DMSO, ...) are removed as long as another component
   remains. Nothing beyond this is inferred: if two components remain and
   neither is a known counterion, both are kept, so a parent containing `.`
   flags a record for manual review. Disable with `strip_salts=False`.

A transition-metal ion written as a separate component (for example heme as a
porphyrin dianion with `[Fe+2]`) is the centre of a complex rather than a
counterion. Such records, like those without any carbon, receive only step 1.
Stereochemistry and isotopes are preserved throughout. The parent is
independent of how the input was written, and the operation is idempotent.

SMILES that fail to parse are copied unchanged into the result columns and
reported on stderr (the first ten individually, then as a count).
`--errors none` leaves the fields empty instead, and `--errors raise` aborts.
By default the reader accepts any valence written in the SMILES, so a typo such
as `FF=F` is processed; `--check-valence` rejects atoms bonded beyond their
element's allowed valences, matching RDKit's behaviour. On 24 cores, files are
processed at about 25,000 rows per second with all three columns, and faster
when fewer columns are requested.

The same three functions are available in Python and accept a single SMILES or
an entire column:

```python
import oxidane as ox
import pandas

df = pandas.read_parquet("compounds.parquet")      # or read_csv, read_sql, ...
df["canonical_smiles"] = ox.canonical_smiles(df["smiles"])
df["tautomer_key"] = ox.tautomer_key(df["smiles"])
df["canonical_tautomer"] = ox.canonical_tautomer(df["smiles"], errors="none")
duplicates = df[df.duplicated("tautomer_key", keep=False)]  # same compound, other tautomer
```

With polars, pass the column to the function inside `map_batches`, which
also works in lazy queries:

```python
import polars as pl

df = pl.read_parquet("compounds.parquet").with_columns(
    pl.col("smiles").map_batches(lambda s: pl.Series(ox.canonical_tautomer(s)),
                                 return_dtype=pl.String).alias("canonical_tautomer"))
```

Each call distributes the whole column across all cores. Calling the
functions row by row, through pandas' `apply` or polars' `map_elements`, runs
on a single core and is considerably slower. Missing values are returned as
`None` (pandas) or `null` (polars), and `threads=8` limits the number of cores.
Because the column is first copied into memory, this approach suits tables of
up to several million rows; larger tables are better streamed through
`oxidane-normalize`. Timings for 100,000 PubChem SMILES, identical for pandas
and polars:

| function | one core | 24 cores |
|---|---|---|
| `canonical_smiles` | 7.7 s (77 µs each) | 0.55 s (180,000 a second) |
| `tautomer_key` | 9.8 s (98 µs each) | 0.7 s (140,000 a second) |
| `canonical_tautomer` | 26 s (0.26 ms each) | 2.1 s (47,000 a second) |

Database tables are best processed in batches: read row ids and SMILES,
compute, and write the results back.
[examples/normalize_sqlite.py](examples/normalize_sqlite.py) implements this
for SQLite in 40 lines (`python normalize_sqlite.py compounds.db compounds
smiles`); the same loop applies to any other database driver.

## Canonical SMILES and tautomer keys

```python
import oxidane as ox
import pandas

ox.canonical_smiles("OCC")             # one canonical SMILES
ox.tautomer_key("O=c1cccc[nH]1") == ox.tautomer_key("Oc1ccccn1")  # True
ox.canonical_tautomer("CC(O)=N")       # 'O=C(N)C', the form stored for the class

df = pandas.read_csv("data.csv")
smiles = df["smiles"]                                  # any iterable of strings
df["canonical"] = ox.canonical_smiles(smiles)          # list, input order; gaps stay None
df["key"] = ox.tautomer_key(smiles)
df["tautomer"] = ox.canonical_tautomer(smiles, threads=8)   # cap the threads used

# Whole files, streamed: every row gets the three columns appended.
ox.process_file("molecules.smi", "molecules.tsv")
ox.process_file("CID-SMILES.gz", "keys.tsv.gz", smiles_column=1, columns=["tautomer_key"])
ox.process_file("data.csv", "data_out.csv", smiles_column="smiles")  # header row
```

Each function accepts either a single SMILES string, returning a string, or
any iterable of strings (list, tuple, generator, pandas Series), returning a
list in input order. Missing entries (`None`, NaN or `pandas.NA`) yield
`None`, so columns with gaps can be passed unchanged; surrounding whitespace
is ignored. Lists are processed on all cores with the GIL released;
`threads=n` limits parallelism, and `RAYON_NUM_THREADS` sets the default.

SMILES that fail to parse are returned unchanged and reported on stderr with
their index (the first ten per call, then as a count). `errors="none"` returns
`None` instead, and `errors="raise"` raises `ValueError`. With
`check_valence=True`, atoms bonded beyond their element's valences
(`C(C)(C)(C)(C)C`, `FF=F`) are treated as parse failures; `ox.Molecule`
accepts the same flag. Dot-separated components are processed individually and
sorted, so a salt gives the same output regardless of component order. On a
single core, a canonical tautomer takes about 0.25 ms, compared with about
20 ms for RDKit's `TautomerEnumerator.Canonicalize`.

`process_file(input, output)` writes each input row followed by one field per
entry of `columns` (default: `canonical_smiles`, `tautomer_key`,
`canonical_tautomer`). It reads `chunk_size` rows (default 100,000) at a time
and processes each chunk on all cores, keeping memory bounded regardless of
file size; throughput is about 25,000 rows per second with all three columns on
24 cores. The delimiter is inferred from the extension (`,` for `.csv`, tab
for `.tsv`, whitespace for `.smi` and other extensions, written back as tabs)
and can be set with `delimiter=`. CSV quoting is honoured, a `.gz` suffix on
either path enables compression for that side, and `-` denotes standard input
or output. `smiles_column` is a 0-based index or, if the file has a header
row, a column name; `header=True` preserves a header when an index is used.
The `errors` modes apply as above, with failures reported by input line
number, and `carbon_endpoints`, `ionizable_endpoints`, `threads` and
`check_valence` are passed through. The function returns
`{"rows": ..., "unparsed": ...}`.

- `canonical_smiles` is invariant under atom order.
- `tautomer_key` is identical for all tautomers of a compound. It consists of
  the canonical SMILES of the skeleton with mobile hydrogens and bond orders
  removed, followed by `|`-separated fields describing where they may be
  placed. A molecule without mobile hydrogens keys to its canonical SMILES.
  The key is an identifier and is not meant to be parsed back into a
  structure. For densely charged structures with a double bond between two
  positively charged atoms it can depend on the atom order; no record of
  PubChem is known to be affected.
- `canonical_tautomer` is a concrete structure: the tautomer to which every
  member of the class normalizes, written as canonical SMILES, with the same
  key as the input. Among the forms of a class it selects the one with the
  fewest charges, then the most aromatic bonds, then the keto over the enol
  form. Nitro groups and nitriles are preserved, and cationic charges remain
  on nitrogen rather than moving to ether or ester oxygens.

`tautomer_key` only relocates hydrogens, so the molecular formula and net
charge are preserved, but it relocates them wherever a proton can move:
between heteroatoms (N, O, S, Se, Te) as in classical tautomerism, from an
acid to a base within a molecule, and between the components of a salt.
Consequently, a zwitterion and its neutral form share a key, as do `CN.Cl` and
`C[NH3+].[Cl-]`, whereas acetate and acetic acid do not (this would require
adding a proton), nor do `[CH3-]` and methane. The following options adjust
this behaviour:

- `charge_reduced=True` additionally treats the gain or loss of protons at the
  same sites as equivalent, so acetic acid and acetate, or an amine and its
  ammonium ion, share a key, much like comparing InChIKeys without
  the protonation flag. Charges that no proton can change, such as those of
  quaternary ammonium ions or `[Na+]`, are still distinguished.
- `ionizable_endpoints=False` restores the narrower key, limited to heteroatom
  tautomerism within each component.
- `carbon_endpoints=True` additionally merges keto and enol forms. This option
  is experimental: it allows every carbon, including those of alkyl groups, to
  exchange hydrogens, which merges compounds that are not tautomers and
  dearomatizes an aromatic ring in about a third of a PubChem sample.

Keys computed with non-default options carry a prefix (`p|`, `h|`, `c|`, ...)
and therefore cannot be confused with default keys. `canonical_tautomer`
normalizes heteroatom tautomers by default; with `ionizable_endpoints=True` it
also neutralizes zwitterions by moving the proton. For an existing molecule,
`Molecule.tautomer_key()`, `Molecule.canonical_tautomer()` and
`Molecule.to_canonical_smiles()` return the same results as the corresponding
functions.

## Molecules and SMARTS

```python
from oxidane import Molecule, Smarts

ethanol = Molecule("CCO")
assert ethanol.contains_smarts("[OX2H1]")
alcohol = Smarts("[OX2H1][CX4]")
assert ethanol.contains(alcohol)
assert not Molecule("CC(=O)C").contains(alcohol)
```

`contains` accepts either a SMARTS string or a precompiled `Smarts` object.
Invalid SMARTS raises `ValueError`, whereas a valid pattern that does not match
returns `False`. Dot-separated SMILES retain all components, including
counterions.

### Descriptors, graph indices and match mappings

```python
mol = Molecule("CCO")
assert mol.molecular_formula() == "C2H6O"
assert abs(mol.monoisotopic_mass() - 46.04186481295) < 1e-8
assert mol.formal_charge() == 0
assert mol.find_matches("OC") == [[2, 1]]
assert mol.atomic_numbers()[:3] == [6, 6, 8]
assert (1, 2, "-") in mol.bonds()

benzene = Molecule("c1ccccc1")
assert len(benzene.find_matches("c1ccccc1", uniquify=False)) == 12
```

`find_matches(query, uniquify=True, max_matches=1000)` accepts a string or
compiled `Smarts`. Each returned list is indexed by **query atom**, and its
values are molecule atom indices. In particular, the first entry identifies
the query's root; the list is never sorted by molecule index. By default,
mappings onto the same set of molecule atoms are deduplicated. Overlapping
occurrences on different atom sets remain distinct. Set `uniquify=False`
to keep symmetry-equivalent mappings for positional constraints. Which
representative is returned when deduplicating is unspecified.

Enumeration stops after `max_matches` accepted results; zero returns an empty
list and negative values are rejected. This is a result limit, not a timeout.
Stereo specified in the query is enforced, as with `contains`; reaction SMARTS
is rejected. Invalid queries raise rather than returning an empty result.

`atomic_numbers()`, `charges()` and `isotopes()` return copies of parallel
atom arrays. Unlabelled isotopes are `None`. `bonds()` returns each stored
bond once as `(begin, end, symbol)`, sorted by indices with `begin < end`.
The symbols are `-`, `=`, `#`, `:`, `$`, `->`, `/` and `\`, retaining stored
directional markers. These arrays and match mappings use the **same native
Oxidane indices**, including hydrogens added during parsing and every
disconnected component. `num_atoms()` includes those hydrogens;
`num_heavy_atoms()` counts atomic numbers greater than one. The indices are
not RDKit indices and may change after `canonize()`; obtain new mappings
after canonization. A `MolecularGeometry` can use these methods through `to_graph()`.

`molecular_formula()` uses Hill notation, preserves explicit isotope labels
(for example `C[13C]H6O`), and omits charge; use `formal_charge()` separately.
`monoisotopic_mass()` sums neutral atomic isotope masses, **without correcting
for missing or added electrons**. It is not an ion m/z calculator. For
example `[H+]` gives the hydrogen atom mass, not the proton mass.
`molecular_weight()` uses standard atomic weights for unlabelled atoms and
exact masses for labelled isotopes. Americium and heavier elements have no
standard atomic weight and count at the mass of their longest-lived nuclide. Both mass methods return NaN when an
isotope's mass is unavailable, and wildcard atoms contribute zero. Applications
replacing another chemistry backend must account for these conventions.

### Exporting fragment queries with stable atom positions

`Molecule.to_smarts(*, drop_stereo=False)` writes a molecular query with the
**same atom order as the graph**. After parsing the string as `Smarts`, query
position `i` still refers to graph atom `i`. This lets a saved core or rooted
fragment keep its attachment positions, including when aromatic rings are cut.

```python
from oxidane import Molecule, Smarts

parent = Molecule("CCOc1ccc(C)cc1")
fragment = parent.subgraph([6, 7])  # Aromatic root first, then its methyl carbon.
pattern = fragment.to_smarts()
assert [6, 7] in parent.find_matches(Smarts(pattern), uniquify=False)
# Saving pattern together with attachment=0 preserves the root's position.
```

All graph atoms are exported, including explicit hydrogens. Extract the desired
atoms first for a heavy-atom query; hydrogen completion is unnecessary. Element,
formal charge (including neutral charge), stated isotope and bond order are
constrained. Unlabelled isotopes, radical states, total hydrogen counts, degree,
ring membership and atom aromaticity are not constrained. Aromatic **bonds**
remain aromatic; an isolated aromatic carbon becomes an element query. Atomic
number zero becomes a wildcard, still constrained by its charge and bonds.

The text uses ring-closure bonds across dot-separated atoms; these dots do not
require separate target components. The output is deterministic for a fixed
graph order, but is not canonical or intended as display SMILES. Bond labels
are reused; more than 99 simultaneously open labels use the extended `%(n)`
syntax without changing atom positions.

Tetrahedral, allene, square-planar, trigonal-bipyramidal, octahedral and alkene
stereo are retained by default, including after atom reordering. Use
`drop_stereo=True` for a query without stereo predicates. Neither mode mutates
the molecule. An incomplete or unrepresentable stereo annotation raises
`ValueError` instead of silently dropping it.

Quadruple (`$`) and coordinate (`->`, `<-`) bonds are supported. Coordinate
queries constrain bond order only: Oxidane's native graph stores coordinate
bonds without donor/acceptor direction, so either arrow matches either
orientation. Export uses the lower atom index as the arrow's source. This
convention must be accounted for when sharing coordinate queries with a
toolkit that models donor/acceptor direction.

### Building and editing graphs

Graph operations return new molecules and leave their inputs unchanged:

```python
graph = Molecule.from_graph([6, 6, 8], [(0, 1, "-"), (1, 2, "-")])
assert graph.molecular_formula() == "C2O"       # a literal graph, no inferred H
ethanol = graph.with_hydrogens()
assert ethanol.molecular_formula() == "C2H6O"

# Attach chlorine to atom 2 of a benzene scaffold. Existing atoms stay put.
core = Molecule("c1ccccc1").subgraph([0, 1, 2, 3, 4, 5])
fragment = Molecule.from_graph([17], [])
product = core.combine(fragment).with_bond(2, 6).with_hydrogens()
assert product.molecular_formula() == "C6H5Cl"
```

- `from_graph(atomic_numbers, bonds, charges=None, isotopes=None)` takes literal
  atoms and `(begin, end, order)` bonds. Optional atom arrays are keyword-only
  and must have one entry per atom. Isotopes are positive mass numbers or
  `None`. Atomic number zero denotes a wildcard. There is no hydrogen addition,
  aromaticity perception, stereo assignment or radical inference.
- `subgraph(atoms, bonds=None)` keeps atoms in the supplied order. New atom
  `i` corresponds to `atoms[i]` in the source. With `bonds=None`, all bonds
  between selected atoms survive; with an explicit list, only those bonds
  survive. Bond endpoints use **source** indices. An empty bond list keeps
  the selected atoms disconnected. Empty/duplicate atom selections and
  nonexistent/duplicate bond selections raise errors.
- `combine(other)` appends every atom of `other` after this molecule's atoms,
  preserving existing indices and offsetting the other's indices by
  `self.num_atoms()`. It does not join the components with a bond.
- `with_bond(begin, end, order="-")` adds or changes a bond without renumbering
  atoms. `without_bond(begin, end)` removes an existing bond without removing
  atoms. Supported input orders are `-`, `=`, `#`, `:`, `$` and `->`.
- `with_hydrogens()` appends hydrogens according to the Rust valence model.
  Existing atom indices survive. It does not remove existing hydrogens, so
  use a deliberately selected scaffold when replacing H with a substituent.

`from_graph` and `with_bond` check valence by default; advanced callers can
pass `check_valence=False` for intermediate graphs. Range, duplicate-edge,
self-edge and storage-capacity checks always apply. Valence checking is an
upper-bound check, not full chemical sanitization: cutting an aromatic ring
can leave aromatic bonds that do not describe a standalone molecule. Extracted
graphs do not automatically cap broken bonds, infer radicals or re-perceive
aromaticity. Their formulas and masses count exactly the atoms retained;
serializing such a graph as SMILES need not produce a reparsable molecule.

Extraction, bond edits and hydrogen addition preserve stereo by default. Atom
reordering updates tetrahedral parity, allene winding and coordination classes;
alkene geometry is carried by its substituent sides. A centre retains its local
geometry when its defining atoms and bonds survive, even if a remote edit
changes its CIP priority. When a defining neighbour or bond is removed, added
or changed, only that affected stereo frame loses its annotation. Editing does
not invent a configuration for newly created centres or assign a removed
ligand's position to a later replacement. In particular, removing and then
reattaching a ligand is not a stereo-retaining substitution reaction.

`drop_stereo=True` explicitly discards all stereo annotations before editing,
including directional marks while preserving their underlying bond orders.
`combine` preserves stereo because it only offsets indices and does not change
local connectivity. These operations track local stereo frames; they are not
a full stereocentre-perception, RDKit sanitization or reaction API.

### Common-subgraph searches

```python
import oxidane as ox

ring, chain = ox.Molecule("C1CCCCC1"), ox.Molecule("CCCCCC")
match = ox.find_maximum_common_edge_subgraph(ring, chain, timeout=5.0)
assert match.num_atoms == 6 and match.num_bonds == 5

# Use BOTH atom and bond selections: the MCES omits the ring-closing bond.
core = ring.subgraph(
    [a for a, b in match.atom_mapping],
    bonds=[left for left, right in match.bond_mapping],
)
assert len(core.bonds()) == 5

result = ox.find_common_edge_subgraph_multi(
    [ox.Molecule(s) for s in ["CCCC", "CCC", "CC"]]
)
assert result.num_bonds == 1 and result.heuristic
```

`find_maximum_common_edge_subgraph(a, b)` uses McSplit to maximize matched
heavy-atom bonds. `find_maximum_common_induced_subgraph(a, b)` instead
maximizes matched heavy atoms subject to induced adjacency; the Rust API
reports only the bonded portion of that solution. Both return a read-only
`CommonSubgraphMatch` with `num_atoms`, `num_bonds`, `atom_mapping` (pairs of
input atom indices), and `bond_mapping` (pairs of input edges). Endpoint
orientation within each edge is not a correspondence; use `atom_mapping`
for that. Either returns `None` when no common bond is found, including
single-atom inputs. Accessors return copies of the mapping lists.

`find_common_edge_subgraph_multi(molecules)` requires at least two molecules
and returns a read-only `CommonSubgraph` with `num_atoms`, `num_bonds`,
`reference_atoms` and `reference_bonds` in the **first input's** indices.
Its `heuristic` flag is always true: repeated pairwise reduction is
order-dependent and is not a globally maximum n-ary search. `None` means
that this reduction found no shared bond; it does not prove the inputs have
no common bond under a different sequence of pairwise choices.

All three functions accept a keyword-only `timeout` in seconds (`None` means
unlimited). Zero expires immediately. Negative, non-finite or unrepresentable
durations raise `ValueError`. The budget covers native preprocessing and
search; multi-molecule reduction shares **one budget across all pairs**.
Expiry raises `TimeoutError` rather than returning a partial optimum, a core
validated only against a prefix of the inputs, or `None` (no result).
The Rust recursion and line-graph construction check the deadline internally
and unwind on expiry; there is no background search left running. Checks
between chemistry preprocessing and reconstruction stages are cooperative:
those individual operations are not preemptible, so a timeout is not a hard
real-time bound on the function's total latency.

All three functions accept `Molecule` objects, release the GIL during search,
and use native atom indices, including offsets from stored hydrogens and
disconnected components. They expose McSplit's existing policies: exact
element/charge/isotope/aromaticity labels, bond orders, and stereo labels
including CIP configurations. CIP priorities can differ because of substituents
outside the common region. Searches may return disconnected cores. They do
not expose ring-completeness, relaxed bond-order, or stereo-ignore
options and do not reproduce RDKit `FindMCS` or Rascal semantics. Multi-molecule
results remain heuristic even when the search finishes within its budget.

The bindings originated as the standalone package
[`um-univie/molecules-py`](https://github.com/um-univie/molecules-py) (commit
`0f1eaed5e592d00b131da387600146d733628262`, 2026-02-06, including its SDF/XYZ
fixtures) and are now built against the Rust library in this repository. The
original imports remain supported:

```python
from molecules import PyMolecule, PyMolecularGeometry, MolParser

mol = PyMolecule("CCO")
canonical_copy = mol.canonize_mol()
mol.canonize()
print(mol.to_canonical_smiles())
```

`Molecule` and `MolecularGeometry` are aliases for `PyMolecule` and `PyMolecularGeometry`.
`MolParser().parse_file(path)` reads SDF and XYZ files and returns a list of
`MolecularGeometry` objects; paths may be strings or `pathlib.Path` objects. I/O
errors raise `OSError`, and malformed XYZ frames raise `ValueError` instead of
being skipped silently. Multiple XYZ frames are returned separately, including
the blank-line-separated atom blocks accepted by the original bindings.

## Isomers from a formula

`generate_isomers` and `count_isomers` run oxidane's port of the surge 2.0
structure generator: every constitutional isomer of a molecular formula,
written as surge writes it.

```python
import oxidane as ox

assert ox.count_isomers("C6H6") == 217
assert ox.count_isomers("C6H6", three_cycles=0, no_triple_bonds=True) < 217
smiles = ox.generate_isomers("C4H6")
assert len(smiles) == 9
assert len(ox.generate_isomers("C8H18", limit=5)) == 5
assert ox.generate_isomers("C7H8O", threads=4) == ox.generate_isomers("C7H8O")
```

Ring counts (`three_cycles` to `six_cycles`, `carbon_six_rings`) and `edges`
take an exact count or a `(low, high)` pair, with `high` None for no limit.
`forbidden` lists surge's `-B` substructure sets, `planar` and
`even_cycles_only` restrict the graphs, and `elements` adds surge `-E`
element definitions. `aromatic_dedup=True` (or `"carbon"`) is surge's `-R`;
`"perceived"` keeps one Kekulé structure per molecule under oxidane's own
aromaticity model. `format` is `"smiles"`, `"sdf"` or `"alphabetic"`.
`threads=0` uses every core, and the output is the same on any number of
threads.

The generator is under the Apache License 2.0, unlike the rest of oxidane
(see `LICENSE-APACHE` and `NOTICE`). Please cite B. D. McKay, M. A. Yirik and
C. Steinbeck, *J. Cheminform.* **14**, 24 (2022) when you use it.

## Fingerprints, similarity and descriptors

```python
import oxidane as ox

fps = ox.morgan_fingerprint(["CCO", "CCN", "c1ccccc1O"], radius=2, n_bits=2048)
assert ox.bulk_tanimoto(fps[0], fps)[0] == 1.0
assert ox.descriptors("CC(=O)Nc1ccc(O)cc1")["num_h_donors"] == 2
```

`morgan_fingerprint` and `maccs_keys` return one packed `bytes` per SMILES
(bit *i* in bit `i % 8` of byte `i // 8`), `tanimoto` and `bulk_tanimoto`
compare them, and `descriptors` returns ten Lipinski and Veber properties as
a dict. All take a list or pandas column and use every core. Fingerprint bits
are oxidane's own and are not comparable with RDKit's. The task pages in
[docs/](docs/) have timings against RDKit and descriptor agreement rates.

A `Molecule` also gives atom-pair and topological-torsion fingerprints in
the same packed form, MHFP and MAP4 as lists of minhash values, and its
Bemis-Murcko scaffold (`murcko_scaffold`, `murcko_framework`,
`scaffold_key`).

## Conformers and force fields

```python
import oxidane as ox

conformer = ox.Molecule("CC(=O)Nc1ccc(O)cc1").embed(seed=1)  # MolecularGeometry
ensemble = ox.Molecule("CC(=O)Nc1ccc(O)cc1").conformers(50, seed=1)  # [MolecularGeometry]
conformer.force_field()          # 'MMFF94' (UFF where MMFF94 cannot type an atom)
energy = conformer.minimize()    # kcal/mol, coordinates updated in place
sdf = conformer.to_sdf("paracetamol", {"energy": energy})
frames = ox.MolecularGeometry.read_xyz("trajectory.xyz")  # [(comment, MolecularGeometry), ...]
```

`embed` runs distance geometry and minimizes the result; `seed` makes it
reproducible. It returns one low-energy conformer; `conformers` returns `n`
independent ones, embedded in parallel, for covering the conformational
space. `read_xyz` assigns bond orders, formal charges and unpaired
electrons to every frame by an exact search over Lewis structures (leaving
out a long contact across a strained ring when no structure fits otherwise), and
`perceive_bond_orders` does the same for a `MolecularGeometry` read otherwise.
`to_xyz`, `to_molblock` and `to_sdf` write conformers; `usr`, `usrcat` and
`shape_descriptors` describe their shape.

## Jupyter rendering

```python
from oxidane import Molecule, Reaction, ReactionSmarts

mol = Molecule("CC(=O)Oc1ccccc1C(=O)O")
mol.plot()  # Displays immediately, including inside loops
mol         # Displays automatically as the last expression of a cell

reaction = Reaction(["CCO"], ["CC=O"], name="Oxidation")
reaction.plot(width=800, height=260)

rule = ReactionSmarts("[C:1]-[O:2]>>[C:1]=[O:2]")
rule.plot()                            # Reactant and product patterns of the rule
rule.plot(style="its")                 # One graph with the changed bonds marked
rule.plot(reactants=[Molecule("CCO")])  # Draw every concrete outcome
products = rule.apply(Molecule("CCO"))
```

`Reaction` only depicts the given participants and does not check mass
balance or chemical validity. `ReactionSmarts` runs the Rust rewriting engine
and requires explicit atom maps. Each returned product graph corresponds to
one match and may contain several disconnected components; as in the Rust API,
symmetric matches can produce duplicate products.

Molecules, 3D molecules, reactions and rules provide `to_svg()`, `plot()` and
IPython's [`_repr_svg_` protocol](https://ipython.readthedocs.io/en/stable/api/generated/IPython.display.html).
`plot()` displays the image once and returns `None`; `to_svg()` returns the SVG
text and does not require IPython. Width and height are given in pixels as
positive integers; for rule outcomes, the height applies to each row. 3D
molecules are drawn in 2D from their stored topology, without modifying
coordinates or inferring bonds. For repeated queries on a 3D molecule, convert
it once with `to_graph()` to avoid repeated copies.

A [runnable notebook](examples/notebook_display.ipynb) demonstrates these
features.

## Build and verification

The bindings have their own Cargo manifest and lockfile, so Rust builds at
the repository root do not pull in Python dependencies. For an editable
development install, run the following inside `bindings/python`:

```sh
uv sync --extra notebook
uv run --with maturin maturin develop --uv --release
uv run pytest
```

Docstrings live in the doc comments of `src/*.rs`, and every public item has
a `>>>` example that `tests/test_api_docs.py` runs. Editors and coding agents
read docstrings from the `.pyi` stubs, so after changing a doc comment run
`uv run python tools/stub_docs.py --write`; the same test fails while a stub
is out of date.

Wheels target Python's stable ABI, so a single wheel serves Python 3.9 and
later. The following command, run from the repository root, builds a wheel for
any x86-64 Linux system with glibc 2.17 or newer, using zig in place of a legacy
toolchain:

```sh
uv run --no-project --with 'maturin>=1.9,<2' --with ziglang maturin build --release \
    --zig --compatibility manylinux2014 --manifest-path bindings/python/Cargo.toml --out dist
```

Without `--zig --compatibility manylinux2014`, the wheel targets the build
machine's platform, including macOS and Windows.
[`.github/workflows/wheels.yml`](../../.github/workflows/wheels.yml) builds and
smoke-tests wheels for all platforms when triggered manually, on tags, and on
pull requests labelled `full-ci`; `scripts/ci-local.sh wheels` cross-builds
them locally (see [docs/CHECKS.md](../../docs/CHECKS.md)). Restart any running
Jupyter kernel after reinstalling the native module.

The test suite covers the legacy imports and canonicalization methods, batch
canonical SMILES, tautomer keys and file processing, file parsing, SMARTS
error handling and matching semantics, SVG export, immediate and automatic
notebook rendering, and execution in a real Jupyter kernel.
