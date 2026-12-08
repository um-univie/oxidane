#!/usr/bin/env python3
"""Adds AIMNet2-rxn results to the parity reference in `tests/aimnet2_reference.json`.

Every case the rxn model can take (neutral closed shells of H, C, N and O) gets
an `rxn` entry with the energy (eV), forces (eV/Å) and charges the `aimnet`
calculator computes at the stored geometry; the other cases get `null`. The
geometries and the other models' results are left as they are. Run it with the
`aimnet` package installed (version 0.2.0 made the committed file), from a
directory that holds no folder named after a model, since the calculator would
take such a folder for a local Hugging Face checkout:

    python scripts/aimnet2_rxn_reference.py tests/aimnet2_reference.json
"""
import json
import sys

import torch
from aimnet.calculators import AIMNet2Calculator

RXN_SPECIES = {1, 6, 7, 8}


def main():
    path = sys.argv[1]
    with open(path) as handle:
        cases = json.load(handle)
    calculator = AIMNet2Calculator("aimnet2-rxn", device="cpu")
    for case in cases:
        if case["charge"] != 0 or case["mult"] != 1 or not set(case["numbers"]) <= RXN_SPECIES:
            case["rxn"] = None
            continue
        data = {
            "coord": torch.tensor(case["coord"], dtype=torch.float64),
            "numbers": torch.tensor(case["numbers"]),
            "charge": torch.tensor(0.0),
        }
        out = calculator(data, forces=True)
        case["rxn"] = {
            "energy": out["energy"].item(),
            "forces": out["forces"].detach().reshape(-1).tolist(),
            "charges": out["charges"].detach().reshape(-1).tolist(),
        }
        print(case["name"], case["rxn"]["energy"])
    with open(path, "w") as handle:
        json.dump(cases, handle)


if __name__ == "__main__":
    main()
