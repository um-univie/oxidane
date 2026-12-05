# Multithreaded SMILES standardization without the GIL

`oxidane.canonical_smiles`, `tautomer_key`, `canonical_tautomer` and
`parent_compound` take a whole list or pandas column of SMILES, release the
GIL and use every core. On 100,000 PubChem compounds, canonical SMILES take
5.9 s on one thread and 1.1 s on eight, against 12.0 s for RDKit's
`MolFromSmiles` and `MolToSmiles` in a Python loop.

```sh
pip install oxidane
```

```python
import oxidane as ox

records = ["OCC", "C(O)C", "Oc1ccccn1", "O=c1[nH]cccc1", "CC(=O)O[Na]", None, "C1CC"]

canonical = ox.canonical_smiles(records, errors="none")
assert canonical[:2] == ["OCC", "OCC"] and canonical[5:] == [None, None]

# Tautomers share a key: 2-hydroxypyridine and 2-pyridone are one compound.
keys = ox.tautomer_key(records, errors="none")
assert keys[2] == keys[3]

# One representative structure per tautomer set, as a valid SMILES.
assert ox.canonical_tautomer(records[2]) == ox.canonical_tautomer(records[3]) == "O=c1[nH]cccc1"

# Salts and metal salts drawn with bonds become the neutral parent compound.
assert ox.parent_compound("CC(=O)O[Na]") == "OC(=O)C"
```

With pandas, assign the result of one call per column:

```py
frame["canonical"] = ox.canonical_smiles(frame["smiles"], errors="none")
frame["tautomer_key"] = ox.tautomer_key(frame["smiles"], errors="none")
```

For files, `ox.process_file("in.csv.gz", "out.csv.gz", smiles_column="smiles")`
streams any size in bounded memory, and the `oxidane-normalize` command does
the same from a shell.

## Timings

100,000 random PubChem compounds, best of three runs, on an Intel Core
i7-13700 restricted to eight logical cores. Python 3.12, RDKit 2026.09.3,
oxidane 0.5 development build.

| Task | RDKit, 1 thread | oxidane, 1 thread | oxidane, 8 threads |
|---|---|---|---|
| Canonical SMILES | 12.0 s | 5.9 s | 1.1 s |

## What to know

- **Choose what a bad record becomes.** `errors="keep"` (the default) returns
  an unreadable SMILES unchanged and names it on stderr, `errors="none"`
  returns `None`, and `errors="raise"` stops. Missing entries (`None`, `NaN`,
  `pandas.NA`) always give `None`.
- **Keys are versioned.** Canonical SMILES and tautomer keys are comparable
  only when both come from the same options and oxidane version. Store
  `oxidane.__version__` with a key you persist.
- **A tautomer key is not a SMILES.** Use it to group and join; use
  `canonical_tautomer` when you need a structure.
- **The output does not depend on the number of threads.**
