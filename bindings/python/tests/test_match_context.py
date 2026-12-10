"""Substructure searches reuse one ring and aromaticity analysis per molecule."""

import oxidane as ox

QUERIES = ["c1ccccc1", "[OX2H]", "C(=O)N", "[R2]", "[nH]", "c[OH,O]", "[r5]", "[$(C=O)]N"]
MOLECULES = [
    "CC(=O)Nc1ccc(O)cc1",
    "c1ccc2[nH]ccc2c1",
    "C1CC2CCC1C2",
    "O=C1NC(=O)C=C1",
    "C[N+]1=CC=CC=C1.F[P-](F)(F)(F)(F)F",
]


def test_repeated_searches_agree_with_fresh_molecules():
    for smiles in MOLECULES:
        molecule = ox.Molecule(smiles)
        for query in QUERIES:
            compiled = ox.Smarts(query)
            fresh = ox.Molecule(smiles).contains(compiled)
            # The second call on the same object uses the cached analysis.
            assert molecule.contains(compiled) == fresh
            assert molecule.contains(compiled) == fresh
            assert molecule.contains(query) == fresh
            assert molecule.contains_smarts(query) == fresh
            assert bool(molecule.find_matches(compiled)) == fresh


def test_canonize_resets_the_cached_analysis():
    molecule = ox.Molecule("OCc1ccccc1")
    before = molecule.find_matches(ox.Smarts("[OX2H]"))
    molecule.canonize()
    after = molecule.find_matches(ox.Smarts("[OX2H]"))
    assert after == ox.Molecule(molecule.to_smiles()).find_matches(ox.Smarts("[OX2H]"))
    assert len(before) == len(after) == 1
