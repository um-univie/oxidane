"""Persisted fragment queries keep attachment positions in graph order."""
import json
import random

import pytest
import oxidane as ox


def heavy_atoms(molecule):
    return [i for i, z in enumerate(molecule.atomic_numbers()) if z > 1]


@pytest.mark.parametrize("smiles", [
    "CC(O)C(=O)N", "c1ccc2ccccc2c1", "[13CH3][NH2+]CC[O-]",
    "CC#N", "O.CCO.[Na+]", "C1CC2CCC1C2",
])
def test_export_reordered_fragments_roundtrips_query_positions(smiles):
    molecule = ox.Molecule(smiles)
    order = heavy_atoms(molecule)
    rng = random.Random(42)
    for _ in range(10):
        rng.shuffle(order)
        fragment = molecule.subgraph(order)
        query = ox.Smarts(fragment.to_smarts())
        matches = molecule.find_matches(query, uniquify=False, max_matches=1000)
        assert order in matches
        assert all(len(match) == len(order) for match in matches)


def test_rooted_cut_aromatic_fragment_retains_attachment_position():
    molecule = ox.Molecule("CCOc1ccc(C)cc1")
    # Root is an aromatic carbon whose ring is outside the fragment.
    root, methyl = 6, 7
    fragment = molecule.subgraph([root, methyl])
    pattern = fragment.to_smarts()
    assert [root, methyl] in molecule.find_matches(pattern, uniquify=False)
    restored = json.loads(json.dumps({"smarts": pattern, "attachment": 0}))
    matches = molecule.find_matches(restored["smarts"], uniquify=False)
    assert root in [match[restored["attachment"]] for match in matches]
    ring_edge = molecule.subgraph([5, 6])
    assert [5, 6] in molecule.find_matches(ring_edge.to_smarts(), uniquify=False)
    assert not ox.Molecule("CCC").contains(ring_edge.to_smarts())


def test_exact_selected_edges_remain_a_path_query():
    ring = ox.Molecule("C1CCCCC1")
    path = ring.subgraph(range(6), bonds=[(i, i + 1) for i in range(5)])
    assert ox.Molecule("CCCCCC").contains(path.to_smarts())
    assert not ox.Molecule("CCCCC").contains(path.to_smarts())


def test_charge_and_stated_isotope_are_enforced_without_fixing_hydrogen_count():
    labelled = ox.Molecule("[13CH3][NH3+]").subgraph([0, 1])
    pattern = labelled.to_smarts()
    assert ox.Molecule("[13CH3][NH2+]C").contains(pattern)
    assert not ox.Molecule("C[NH3+]").contains(pattern)
    assert not ox.Molecule("[13CH3]N").contains(pattern)
    neutral = ox.Molecule("CN").subgraph([0, 1]).to_smarts()
    assert ox.Molecule("[13CH3]NC").contains(neutral)
    assert not ox.Molecule("C[NH3+]").contains(neutral)


def test_all_explicit_atoms_are_exported_and_wildcards_are_queries():
    methane = ox.Molecule("C")
    assert len(methane.find_matches(methane.to_smarts())[0]) == methane.num_atoms()
    assert not ox.Molecule("C(F)(F)(F)F").contains(methane.to_smarts())
    wildcard = ox.Molecule.from_graph([0, 8], [(0, 1, "-")])
    assert ox.Molecule("CO").contains(wildcard.to_smarts())
    assert ox.Molecule("NO").contains(wildcard.to_smarts())


@pytest.mark.parametrize("smiles,other", [
    ("F/C=C/F", "F/C=C\\F"),
    ("C[C@H](F)O", "C[C@@H](F)O"),
])
def test_stereo_is_preserved_unless_explicitly_dropped(smiles, other):
    molecule = ox.Molecule(smiles)
    before = molecule.to_smiles()
    stereo_pattern = molecule.to_smarts()
    assert molecule.contains(stereo_pattern)
    assert not ox.Molecule(other).contains(stereo_pattern)
    pattern = molecule.to_smarts(drop_stereo=True)
    assert molecule.contains(pattern)
    assert ox.Molecule(other).contains(pattern)
    assert molecule.to_smiles() == before


@pytest.mark.parametrize("symbol", ["$", "->"])
def test_quadruple_and_coordinate_bonds_are_preserved(symbol):
    graph = ox.Molecule.from_graph([6, 6], [(0, 1, symbol)], check_valence=False)
    assert graph.contains(graph.to_smarts())
    assert not ox.Molecule("CC").contains(graph.to_smarts())
    other = ox.Molecule.from_graph([6, 6], [(0, 1, "->" if symbol == "$" else "$")], check_valence=False)
    assert not other.contains(graph.to_smarts())


@pytest.mark.parametrize("smiles,opposite", [
    ("N[C@@H](C)C(=O)O", "N[C@H](C)C(=O)O"),
    ("[13CH3][C@H](F)O", "[13CH3][C@@H](F)O"),
    ("F/C=C/F", "F/C=C\\F"),
    ("CC/C=C/CC/C=C\\CC", "CC/C=C/CC/C=C/CC"),
    ("FC=[C@AL1]=C(Cl)Br", "FC=[C@AL2]=C(Cl)Br"),
    ("F[Pt@SP1](Cl)(Br)I", "F[Pt@SP2](Cl)(Br)I"),
    ("F[Pt@SP1]1(Cl)CCN1", "F[Pt@SP2]1(Cl)CCN1"),
    ("S[As@TB1](F)(Cl)(Br)N", "S[As@TB2](F)(Cl)(Br)N"),
    ("S[Co@OH1](F)(I)(Cl)(C)Br", "S[Co@OH2](F)(I)(Cl)(C)Br"),
    ("F[Co@OH1]12(Cl)(Br)CCN1CCO2", "F[Co@OH2]12(Cl)(Br)CCN1CCO2"),
    ("C[C@H]1CCC[C@@H](O)C1", "C[C@H]1CCC[C@H](O)C1"),
    ("C1CCCCC/C=C\\1", "C1CCCCC/C=C/1"),
])
def test_stereo_queries_survive_atom_permutations(smiles, opposite):
    molecule = ox.Molecule(smiles)
    other = ox.Molecule(opposite)
    rng = random.Random(731)
    order = list(range(molecule.num_atoms()))
    for _ in range(8):
        rng.shuffle(order)
        fragment = molecule.subgraph(order)
        pattern = fragment.to_smarts()
        assert molecule.contains(pattern), pattern
        assert fragment.contains(pattern), pattern
        assert not other.contains(pattern), pattern
        # Existing textual queries must also match a reordered target.
        assert fragment.contains(smiles)


def test_more_than_99_open_bonds_and_extended_query_labels():
    graph = ox.Molecule.from_graph([6] * 200, [(i, i + 100, "-") for i in range(100)])
    pattern = graph.to_smarts()
    assert "%(100)" in pattern
    ox.Smarts(pattern)
    assert ox.Molecule("CC").contains("C-%(100).C-%(100)")


def test_directional_aromatic_bonds_keep_geometry_and_aromatic_order():
    molecule = ox.Molecule("[n+]1(ccnc(c\\1=C/C=C\\CC)=C)C")
    opposite = ox.Molecule("[n+]1(ccnc(c\\1=C/C=C/CC)=C)C")
    for order in [list(range(molecule.num_atoms())), list(reversed(range(molecule.num_atoms())))]:
        pattern = molecule.subgraph(order).to_smarts()
        assert molecule.contains(pattern)
        assert not opposite.contains(pattern)


def test_common_core_can_be_saved_and_rematched_without_hydrogen_completion():
    molecules = [ox.Molecule(s) for s in [
        "CCOc1ccccc1", "CCOc1ccc(C)cc1", "CCOc1ccc(Cl)cc1",
    ]]
    result = ox.find_common_edge_subgraph_multi(molecules)
    core = molecules[0].subgraph(result.reference_atoms, bonds=result.reference_bonds)
    pattern = json.loads(json.dumps(core.to_smarts()))
    for molecule in molecules:
        assert molecule.contains(ox.Smarts(pattern))
        assert len(molecule.find_matches(pattern)[0]) == result.num_atoms
    assert result.reference_atoms in molecules[0].find_matches(pattern, uniquify=False)
