"""Reaction networks drawn from a JSON spec."""

import json

import pytest

import oxidane as ox


def spec(**extra):
    base = {
        "title": "Aldol",
        "species": [{"smiles": "C=O", "start": True}, {"smiles": "OCC=O", "start": True},
                    {"smiles": "OCC(O)C=O"}],
        "reactions": [{"reactants": [0, 1], "products": [2], "group": 0},
                      {"reactants": [2], "products": [0, 1], "group": 1}],
        "groups": ["aldol", "retro-aldol"],
    }
    base.update(extra)
    return json.dumps(base)


def test_draws_one_svg_with_a_legend():
    svg = ox.render_network_svg(spec(structures=True, theme="dark"))
    assert svg.startswith("<svg") and svg.rstrip().endswith("</svg>")
    assert "aldol" in svg and "retro-aldol" in svg


def test_bad_specs_are_value_errors():
    with pytest.raises(ValueError):
        ox.render_network_svg("not json")
    with pytest.raises(ValueError):
        ox.render_network_svg(spec(reactions=[{"reactants": [0], "products": [9]}]))
