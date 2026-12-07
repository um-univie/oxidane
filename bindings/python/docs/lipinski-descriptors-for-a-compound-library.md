# Lipinski descriptors for a whole compound library

`oxidane.descriptors` computes molecular weight, Wildman-Crippen logP,
topological polar surface area, hydrogen-bond donors and acceptors,
rotatable bonds, ring count, heavy atoms, fraction Csp3 and formal charge for
a list of SMILES, on every core. On 100,000 PubChem compounds that takes
2.9 s on one thread and 0.60 s on eight, against 34.5 s for the same ten
RDKit descriptor calls in a Python loop.

```sh
pip install oxidane
```

```python
import oxidane as ox

library = ["CC(=O)Nc1ccc(O)cc1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O", "CCCCCCCCCCCCCCCCCCCCCCCCCCCCCC(=O)O"]
rows = ox.descriptors(library)


def rule_of_five(d):
    return (d["molecular_weight"] <= 500 and d["crippen_log_p"] <= 5
            and d["num_h_donors"] <= 5 and d["num_h_acceptors"] <= 10)


assert [rule_of_five(d) for d in rows] == [True, True, False]
assert round(rows[0]["tpsa"], 2) == 49.33
```

An unreadable SMILES gives `None` instead of a dict. For pandas, replace it
with an empty dict so it becomes a row of NaN:

```py
rows = ox.descriptors(frame["smiles"])
properties = pandas.DataFrame([row or {} for row in rows], index=frame.index)
```

## Agreement with RDKit

On the same 100,000 compounds, comparing with RDKit 2026.09.3:

| Descriptor | Same value as RDKit |
|---|---|
| Hydrogen-bond donors, heavy atoms, fraction Csp3, formal charge | 100% |
| Rotatable bonds | 99.96% |
| Hydrogen-bond acceptors | 99.75% |
| TPSA (within 0.01 Å²) | 99.51% |
| Crippen logP (within 0.01) | 99.47% |
| Molecular weight (within 0.01%) | 99.93% |
| Ring count | 98.82% |

Molecular weights differ in the last digits because the two use different
tables of standard atomic weights (carbon 12.0106 against 12.011). Ring
counts differ for cages such as DABCO, where oxidane counts the smallest set
of smallest rings (two) and RDKit's symmetrized set has three. Americium and
heavier elements have no standard atomic weight. Oxidane counts them at the
exact mass of their longest-lived nuclide and RDKit at its mass number, so the
10 compounds containing one differ by about 0.1 Da.

## Timings

Best of three runs, from SMILES to descriptors, on an Intel Core i7-13700
restricted to eight logical cores; RDKit called `MolWt`, `MolLogP`,
`CalcTPSA`, `NumHDonors`, `NumHAcceptors`, `CalcNumRotatableBonds`,
`CalcNumRings`, `GetNumHeavyAtoms`, `CalcFractionCSP3` and `GetFormalCharge`.

| Task | RDKit, 1 thread | oxidane, 1 thread | oxidane, 8 threads |
|---|---|---|---|
| Ten descriptors | 34.5 s | 2.9 s | 0.60 s |

The descriptors are heuristics for triaging a library. They say nothing about
the efficacy, safety or bioavailability of an individual compound.
