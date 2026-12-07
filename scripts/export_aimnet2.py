#!/usr/bin/env python3
"""Converts the published AIMNet2 checkpoints to the files `oxidane::ml::aimnet2` loads.

The checkpoints are PyTorch pickles; this writes plain safetensors (one per
model, plus the DFT-D3 tables the `aimnet` package carries) so the Rust side
needs neither torch nor a pickle reader. Run it in an environment with the
`aimnet` package installed, after the package has downloaded the models:

    python -c "from aimnet.calculators import AIMNet2Calculator as C; C('aimnet2'); C('aimnet2-nse')"
    python scripts/export_aimnet2.py ~/.cache/oxidane/aimnet2

The per-model metadata the loader needs (D3 damping parameters, the element
list, the Coulomb envelope) travels inside the same file as small tensors.

The parity reference in `tests/aimnet2_reference.json` was made with the
`aimnet` package at version 0.2.0 from the geometries `examples/embed_xyz`
produces for the SMILES listed there.
"""
import json
import os
import struct
import sys

import torch


def save_safetensors(tensors, path):
    header, blobs, offset = {}, [], 0
    for name, tensor in tensors.items():
        data = tensor.contiguous().numpy().astype("<f4").tobytes()
        header[name] = {"dtype": "F32", "shape": list(tensor.shape), "data_offsets": [offset, offset + len(data)]}
        blobs.append(data)
        offset += len(data)
    encoded = json.dumps(header).encode()
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        for blob in blobs:
            handle.write(blob)


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/.cache/oxidane/aimnet2")
    os.makedirs(out, exist_ok=True)
    cache = os.environ.get("AIMNET_CACHE_DIR", os.path.expanduser("~/.cache/aimnet"))
    for name in ["aimnet2nse_wb97m_0", "aimnet2_wb97m_d3_0"]:
        checkpoint = torch.load(os.path.join(cache, f"{name}.pt"), map_location="cpu", weights_only=False)
        tensors = {k: v.detach().float() for k, v in checkpoint["state_dict"].items()}
        d3 = checkpoint["d3_params"]
        tensors["meta.d3"] = torch.tensor([d3.get("s6", 1.0), d3["s8"], d3["a1"], d3["a2"]])
        tensors["meta.implemented_species"] = torch.tensor(checkpoint["implemented_species"], dtype=torch.float32)
        tensors["meta.coulomb_sr_envelope_exp"] = torch.tensor([1.0 if checkpoint["coulomb_sr_envelope"] == "exp" else 0.0])
        assert checkpoint["coulomb_mode"] == "sr_embedded" and checkpoint["needs_coulomb"] and checkpoint["needs_dispersion"]
        save_safetensors(tensors, os.path.join(out, f"{name}.safetensors"))
        print(name, len(tensors), "tensors")

    import aimnet

    tables = torch.load(os.path.join(os.path.dirname(aimnet.__file__), "dftd3_data.pt"), weights_only=True)
    packed = tables["c6ab"]
    save_safetensors(
        {
            "rcov": tables["rcov"].float(),
            "r4r2": tables["r4r2"].float(),
            "c6ab": packed[..., 0].float(),
            "cn_ref": packed[..., 1].float(),
        },
        os.path.join(out, "dftd3.safetensors"),
    )
    print("dftd3 tables", tuple(packed.shape))


if __name__ == "__main__":
    main()
