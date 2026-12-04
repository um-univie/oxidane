import pytest
import oxidane as ox


def test_literal_graph_and_explicit_hydrogen_completion():
    graph = ox.Molecule.from_graph([6, 6, 8], [(0, 1, "-"), (1, 2, "-")])
    assert graph.atomic_numbers() == [6, 6, 8]
    assert graph.molecular_formula() == "C2O"
    molecule = graph.with_hydrogens()
    assert molecule.molecular_formula() == "C2H6O"
    assert molecule.atomic_numbers()[:3] == graph.atomic_numbers()
    assert molecule.to_canonical_smiles() == ox.canonical_smiles("CCO")
    assert molecule.with_hydrogens().num_atoms() == molecule.num_atoms()
    assert graph.num_atoms() == 3


def test_subgraph_root_order_labels_and_exact_edge_selection():
    parent = ox.Molecule("[13CH3]C[O-]")
    fragment = parent.subgraph([2, 1, 0])
    assert fragment.atomic_numbers() == [8, 6, 6]
    assert fragment.charges() == [-1, 0, 0]
    assert fragment.isotopes() == [None, None, 13]
    assert fragment.find_matches("[O-]C[13C]") == [[0, 1, 2]]
    assert fragment.molecular_formula() == "C[13C]O"  # No automatic H addition.
    ring = ox.Molecule("C1CC1")
    path = ring.subgraph([2, 1, 0], bonds=[(2, 1), (1, 0)])
    assert path.bonds() == [(0, 1, "-"), (1, 2, "-")]
    assert len(ring.subgraph([2, 1, 0]).bonds()) == 3
    assert ring.subgraph([2, 1, 0], bonds=[]).bonds() == []
    assert path.with_hydrogens().molecular_formula() == "C3H8"


def test_fragment_attachment_preserves_core_positions():
    benzene = ox.Molecule("c1ccccc1").subgraph(list(range(6)))
    chlorine = ox.Molecule.from_graph([17], [])
    joined = benzene.combine(chlorine)
    assert joined.atomic_numbers() == [6] * 6 + [17]
    product = joined.with_bond(2, 6).with_hydrogens()
    assert product.molecular_formula() == "C6H5Cl"
    assert (2, 6, "-") in product.bonds()
    assert product.to_canonical_smiles() == ox.canonical_smiles("Clc1ccccc1")
    assert not any(6 in (a, b) for a, b, _ in joined.bonds())
    assert benzene.num_atoms() == 6


def test_bond_changes_deletion_and_immutability():
    original = ox.Molecule.from_graph([6, 8], [(0, 1, "-")])
    carbonyl = original.with_bond(1, 0, "=")
    assert carbonyl.bonds() == [(0, 1, "=")]
    assert carbonyl.with_hydrogens().molecular_formula() == "CH2O"
    split = carbonyl.without_bond(0, 1)
    assert split.atomic_numbers() == [6, 8]
    assert split.bonds() == []
    assert split.with_hydrogens().molecular_formula() == "CH6O"
    assert original.bonds() == [(0, 1, "-")]


def test_graph_charge_and_isotope_arguments():
    salt = ox.Molecule.from_graph([11, 17], [], charges=[1, -1])
    assert salt.formal_charge() == 0
    assert salt.charges() == [1, -1]
    carbon = ox.Molecule.from_graph([6], [], isotopes=[13]).with_hydrogens()
    assert carbon.molecular_formula() == "[13C]H4"
    assert carbon.isotopes() == [13, None, None, None, None]


@pytest.mark.parametrize("kwargs", [
    {"atomic_numbers": []}, {"atomic_numbers": [119]},
    {"charges": []}, {"isotopes": []}, {"isotopes": [0]},
    {"atomic_numbers": [0], "isotopes": [13]},
    {"bonds": [(0, 0, "-")]}, {"bonds": [(0, 1, "?")], "atomic_numbers": [6, 6]},
    {"bonds": [(0, 1, "-"), (1, 0, "=")], "atomic_numbers": [6, 6]},
])
def test_invalid_graph_input(kwargs):
    arguments = {"atomic_numbers": [6], "bonds": []}
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        ox.Molecule.from_graph(**arguments)


def test_bad_indices_and_selections():
    molecule = ox.Molecule("CCO")
    for operation in [lambda: molecule.subgraph([99]), lambda: molecule.with_bond(0, 99),
                      lambda: molecule.without_bond(0, 99),
                      lambda: ox.Molecule.from_graph([6], [(0, 1, "-")])]:
        with pytest.raises(IndexError):
            operation()
    for operation in [lambda: molecule.subgraph([]), lambda: molecule.subgraph([0, 0]),
                      lambda: molecule.subgraph([0, 1], bonds=[(1, 2)]),
                      lambda: molecule.subgraph([0, 2], bonds=[(0, 2)]),
                      lambda: molecule.subgraph([0, 1], bonds=[(0, 1), (1, 0)]),
                      lambda: molecule.with_bond(0, 0), lambda: molecule.with_bond(0, 1, "?"),
                      lambda: molecule.without_bond(0, 2)]:
        with pytest.raises(ValueError):
            operation()


def test_valence_checks_include_existing_explicit_hydrogens():
    ethane = ox.Molecule("CC")
    with pytest.raises(ValueError, match="valence"):
        ethane.with_bond(0, 1, "=")
    assert ethane.bonds() == ox.Molecule("CC").bonds()
    invalid = ethane.with_bond(0, 1, "=", check_valence=False)
    with pytest.raises(ValueError, match="valence"):
        invalid.with_hydrogens()
    with pytest.raises(ValueError, match="valence"):
        ox.Molecule.from_graph([9, 9], [(0, 1, "=")])
    assert ox.Molecule.from_graph([9, 9], [(0, 1, "=")], check_valence=False).bonds() == [(0, 1, "=")]


def test_bond_capacity_never_panics_even_without_valence_checks():
    edges = [(0, i, "-") for i in range(1, 12)]
    with pytest.raises(ValueError, match="capacity"):
        ox.Molecule.from_graph([26] + [9] * 11, edges, check_valence=False)
    graph = ox.Molecule.from_graph([26] + [9] * 11, edges[:-1], check_valence=False)
    with pytest.raises(ValueError, match="capacity"):
        graph.with_bond(0, 11, check_valence=False)
    assert len(graph.bonds()) == 10


@pytest.mark.parametrize("smiles", ["C[C@H](F)O", "F/C=C/F"])
def test_stereo_survives_noop_edits_and_can_be_explicitly_dropped(smiles):
    molecule = ox.Molecule(smiles)
    original = molecule.to_canonical_smiles()
    for operation in [lambda: molecule.subgraph(list(range(molecule.num_atoms()))),
                      lambda: molecule.with_hydrogens()]:
        assert operation().to_canonical_smiles() == original
    edited = molecule.subgraph(list(range(molecule.num_atoms())), drop_stereo=True)
    assert not any(mark in edited.to_smiles() for mark in ("@", "/", "\\"))
    assert edited.molecular_formula() == molecule.molecular_formula()
    assert molecule.to_canonical_smiles() == original
    combined = molecule.combine(ox.Molecule("[Na+]"))
    assert combined.to_canonical_smiles() == ox.canonical_smiles(smiles + ".[Na+]")


def test_directional_aromatic_bonds_keep_underlying_aromatic_order():
    molecule = ox.Molecule("c1/ccccc1")
    copy = molecule.subgraph(list(range(molecule.num_atoms())), drop_stereo=True)
    assert copy.to_canonical_smiles() == ox.canonical_smiles("c1ccccc1")
    assert copy.molecular_formula() == "C6H6"
