import pytest
import oxidane as ox


@pytest.mark.parametrize("smiles", [
    "N[C@@H](C)C(=O)O", "[13CH3][C@H](F)O", "N[C@H](F)C[C@@H](Cl)O",
    "F/C=C/F", "F/C=C\\F", "CC/C=C/CC/C=C\\CC",
    "FC=[C@AL1]=C(Cl)Br", "F[Pt@SP1](Cl)(Br)I",
    "S[As@TB1](F)(Cl)(Br)N", "S[Co@OH1](F)(I)(Cl)(C)Br",
    "C[C@H]1CCC[C@@H](O)C1",
])
def test_reordered_subgraphs_keep_stereo(smiles):
    molecule = ox.Molecule(smiles)
    expected = molecule.to_canonical_smiles()
    atoms = list(range(molecule.num_atoms()))
    for order in [atoms[::-1], atoms[1:] + atoms[:1], atoms[::2] + atoms[1::2]]:
        result = molecule.subgraph(order)
        assert result.to_canonical_smiles() == expected
        assert result.atomic_numbers() == [molecule.atomic_numbers()[i] for i in order]
    assert molecule.to_canonical_smiles() == expected


@pytest.mark.parametrize("smiles", ["N[C@H](F)CO", "CC/C=C/CO", "FC=[C@AL1]=C(Cl)CO"])
def test_remote_hydrogen_removal_and_completion_preserve_geometry(smiles):
    molecule = ox.Molecule(smiles)
    hydroxyl = molecule.find_matches("[O][H]")[0]
    hydrogen = hydroxyl[1]
    selected = [i for i in range(molecule.num_atoms()) if i != hydrogen]
    fragment = molecule.subgraph(selected[::-1])
    assert fragment.with_hydrogens().to_canonical_smiles() == molecule.to_canonical_smiles()


def test_only_changed_stereocentre_is_cleared():
    molecule = ox.Molecule("N[C@H](F)C[C@@H](Cl)O")
    changed = molecule.without_bond(1, 2)
    assert not changed.find_matches("N[C@H]C")
    assert changed.find_matches("C[C@@H](Cl)O")
    assert not changed.find_matches("C[C@H](Cl)O")
    assert changed.to_smiles().count("@") in (1, 2)  # One surviving @ or @@ tag.
    assert molecule.find_matches("N[C@H](F)C")


def test_alkene_geometry_is_cleared_when_its_defining_bond_changes():
    molecule = ox.Molecule("F/C=C/F")
    edited = molecule.with_bond(1, 2, "-")
    assert not any(mark in edited.to_smiles() for mark in ("/", "\\"))
    assert edited.with_hydrogens().to_canonical_smiles() == ox.canonical_smiles("FCCF")


def test_removed_allene_carrier_clears_only_that_frame():
    molecule = ox.Molecule("FC=[C@AL1]=C(Cl)Br")
    changed = molecule.without_bond(3, 4)
    assert "@" not in changed.to_smiles()


def test_removing_a_disconnected_component_preserves_stereo_and_reindexes():
    molecule = ox.Molecule("O.N[C@@H](C)C(=O)O")
    first_component = set(molecule.find_matches("[O]([H])[H]")[0])
    selected = [i for i in range(molecule.num_atoms()) if i not in first_component]
    result = molecule.subgraph(selected[::-1])
    assert result.to_canonical_smiles() == ox.canonical_smiles("N[C@@H](C)C(=O)O")


def test_remote_bond_order_change_preserves_local_handedness():
    molecule = ox.Molecule("N[C@H](F)CO")
    edited = molecule.with_bond(3, 4, "=", check_valence=False)
    assert edited.find_matches("N[C@H](F)C")
    assert not edited.find_matches("N[C@@H](F)C")
