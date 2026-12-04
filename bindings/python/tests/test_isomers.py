import pytest
import oxidane as ox


def test_counts_match_surge():
    # Reference counts from C surge 2.0.
    assert ox.count_isomers("C6H6") == 217
    assert ox.count_isomers("C5H8O") == 205
    assert ox.count_isomers("C6H6", three_cycles=0) == 68
    assert ox.count_isomers("C6H6", three_cycles=(0, 2)) == 195
    assert ox.count_isomers("C6H6", three_cycles=2) == 52


def test_generate_formats_and_limit():
    smiles = ox.generate_isomers("C4H6")
    assert len(smiles) == 9 and "C1C2C1C2" in smiles
    assert len(ox.generate_isomers("C8H18", limit=5)) == 5
    assert ox.generate_isomers("C2H6O", format="alphabetic") == [
        "3 2 C2OH6 0-2 0-1",
        "3 2 C2OH6 0-2 1-2",
    ]
    record = ox.generate_isomers("CH4", format="sdf")[0]
    assert record.startswith("\nSurge 2.0\n") and record.endswith("M  END\n$$$$\n")
    # Every SMILES parses, and the isomers are distinct molecules.
    canonical = ox.canonical_smiles(smiles)
    assert len(set(canonical)) == len(smiles)


def test_options_and_errors():
    assert ox.count_isomers("C4H6", no_triple_bonds=True) == 7
    assert ox.count_isomers("C6H6", planar=True) == 216
    assert ox.count_isomers("C2H6O2", elements=["Xx2"]) == ox.count_isomers("C2H6O2")
    with pytest.raises(ValueError):
        ox.count_isomers("C2Xy")
    with pytest.raises(ValueError):
        ox.generate_isomers("C2H6", format="xyz")
    with pytest.raises(TypeError):
        ox.count_isomers("C6H6", three_cycles="two")


def test_threads_give_identical_output():
    one = ox.generate_isomers("C7H8O")
    assert ox.generate_isomers("C7H8O", threads=4) == one
    assert ox.generate_isomers("C7H8O", threads=0) == one
    assert ox.generate_isomers("C7H8O", threads=4, limit=50) == one[:50]
    assert ox.count_isomers("C8H9NO", threads=0) == ox.count_isomers("C8H9NO")


def test_aromatic_dedup_modes():
    assert ox.count_isomers("C4H4N2") == 1005
    assert ox.count_isomers("C4H4N2", aromatic_dedup=True) == 1005
    assert ox.count_isomers("C4H4N2", aromatic_dedup="carbon") == 1005
    perceived = ox.generate_isomers("C4H4N2", aromatic_dedup="perceived")
    assert len(perceived) == 1004
    assert set(ox.canonical_smiles(perceived)) == set(ox.canonical_smiles(ox.generate_isomers("C4H4N2")))
    assert ox.count_isomers("C8H8", aromatic_dedup="perceived", threads=4) == 7426
    with pytest.raises(ValueError):
        ox.count_isomers("C6H6", aromatic_dedup="huckel")
