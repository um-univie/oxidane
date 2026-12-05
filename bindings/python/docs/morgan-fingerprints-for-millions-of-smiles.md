# Morgan fingerprints for millions of SMILES in Python

`oxidane.morgan_fingerprint` turns a list of SMILES into Morgan (ECFP)
fingerprints on every core, parsing included, with the GIL released. On
100,000 PubChem compounds it takes 3.6 s on one thread and 0.66 s on eight,
against 9.6 s for RDKit's `MolFromSmiles` plus `GetMorganGenerator` in a
Python loop.

```sh
pip install oxidane
```

```python
import oxidane as ox

library = ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1", "CC(=O)Oc1ccccc1C(=O)O", "not a smiles"]
fingerprints = ox.morgan_fingerprint(library, radius=2, n_bits=2048)  # one bytes per SMILES
assert fingerprints[3] is None  # unreadable input gives None

query = ox.morgan_fingerprint("CC(=O)Nc1ccc(O)cc1")
scores = ox.bulk_tanimoto(query, fingerprints)
assert scores[0] == 1.0 and scores[3] is None
nearest = max([1, 2], key=lambda i: scores[i])  # most similar other compound
assert library[nearest] == "CCOc1ccc(NC(C)=O)cc1"
```

`radius=2` corresponds to ECFP4 and `radius=3` to ECFP6. Each fingerprint is
a `bytes` of `n_bits / 8` bytes, bit *i* in bit `i % 8` of byte `i // 8`. To
get a NumPy bit matrix for a model:

```py
import numpy as np
packed = np.frombuffer(b"".join(fp for fp in fingerprints if fp is not None), np.uint8)
X = np.unpackbits(packed.reshape(-1, 2048 // 8), axis=1, bitorder="little")  # shape (n, 2048)
```

For files larger than memory, read the SMILES in chunks of a few hundred
thousand and call `morgan_fingerprint` once per chunk.

## Timings

100,000 random PubChem compounds, from SMILES to fingerprint, best of three
runs, on an Intel Core i7-13700 restricted to eight logical cores. Python
3.12, RDKit 2026.09.3, oxidane 0.5 development build.

| Task | RDKit, 1 thread | oxidane, 1 thread | oxidane, 8 threads |
|---|---|---|---|
| Morgan, radius 2, 2048 bits | 9.6 s | 3.6 s | 0.66 s |
| MACCS keys | 52.2 s | 45.2 s | 9.9 s |

RDKit's parsing alone takes 7.1 s of the 9.6 s. Its multithreaded
`GetFingerprints(mols, numThreads=8)` brings the whole task to 7.6 s, because
`MolFromSmiles` still runs in the Python loop. The script is
`benchmarks/rdkit_comparison.py` in the package source.

## What to know

- **The bits are oxidane's own.** The environments follow ECFP, but the
  hashing differs from RDKit's, so the same bit does not mean the same thing
  in both. Compare oxidane fingerprints with oxidane fingerprints of the same
  radius, length and version, and recalibrate similarity thresholds tuned on
  RDKit fingerprints.
- **Valences are not checked by default.** RDKit rejected 31 of the 100,000
  PubChem SMILES, all for atoms bonded past their valence (a three-bonded
  bromine, for example). oxidane reads them unless you pass
  `check_valence=True`, which rejects all 31.
- **The output does not depend on the number of threads.** `threads=1` and
  the default give identical lists in identical order.
