"""Graph and matching contracts needed by positional structure constraints."""

import math

import pytest
import oxidane as ox


def test_query_order_and_atom_identity():
    molecule = ox.Molecule("CCO")
    for query in ["OC", ox.Smarts("OC")]:
        assert molecule.find_matches(query) == [[2, 1]]
    numbers = molecule.atomic_numbers()
    assert [numbers[i] for i in molecule.find_matches("OC")[0]] == [8, 6]
    assert molecule.find_matches("N") == []


def test_symmetric_core_mappings_and_count_limits():
    benzene = ox.Molecule("c1ccccc1")
    assert len(benzene.find_matches("c1ccccc1")) == 1
    mappings = benzene.find_matches("c1ccccc1", uniquify=False)
    assert len(mappings) == len({tuple(m) for m in mappings}) == 12
    assert len(benzene.find_matches("c1ccccc1", uniquify=False, max_matches=5)) == 5
    assert benzene.find_matches("c1ccccc1", max_matches=0) == []
    propane = ox.Molecule("CCC")
    assert len(propane.find_matches("CC")) == 2  # Overlapping occurrences survive.
    assert len(propane.find_matches("CC", uniquify=False)) == 4
    carbons = ox.Molecule("C" * 12)
    assert len(carbons.find_matches(".".join(["[#6]"] * 12), uniquify=False, max_matches=2)) == 2


def test_matching_stereo_recursive_queries_and_errors():
    molecule = ox.Molecule("C[C@H](F)O")
    assert molecule.find_matches("C[C@H](F)O")
    assert not molecule.find_matches("C[C@@H](F)O")
    assert molecule.find_matches("[$([OX2H1])]") == [[3]]
    for query in ["", "[", "C1CC"]:
        with pytest.raises(ValueError):
            molecule.find_matches(query)
    with pytest.raises(TypeError):
        molecule.find_matches(42)
    with pytest.raises(OverflowError):
        molecule.find_matches("C", max_matches=-1)
    for query in ["[C:1]>>[C:1]", ox.Smarts("[C:1]>>[C:1]")]:
        with pytest.raises(ValueError, match="reaction"):
            molecule.find_matches(query)


def test_graph_snapshots_include_hydrogens_and_cannot_mutate_molecule():
    molecule = ox.Molecule("CCO")
    assert molecule.num_atoms() == 9
    assert molecule.num_heavy_atoms() == 3
    numbers = molecule.atomic_numbers()
    assert numbers[:3] == [6, 6, 8]
    assert numbers.count(1) == 6
    assert molecule.charges() == [0] * 9
    assert molecule.isotopes() == [None] * 9
    bonds = molecule.bonds()
    assert len(bonds) == 8
    assert (0, 1, "-") in bonds and (1, 2, "-") in bonds
    assert all(0 <= a < b < molecule.num_atoms() for a, b, _ in bonds)
    numbers[0] = 99
    bonds.clear()
    assert molecule.atomic_numbers()[0] == 6
    assert len(molecule.bonds()) == 8


@pytest.mark.parametrize("smiles,symbol", [("C=C", "="), ("C#N", "#"), ("c1ccccc1", ":")])
def test_bond_orders(smiles, symbol):
    assert symbol in {order for _, _, order in ox.Molecule(smiles).bonds()}


def test_descriptors_isotopes_charge_and_disconnected_components():
    ethanol = ox.Molecule("CCO")
    assert ethanol.molecular_formula() == "C2H6O"
    assert ethanol.monoisotopic_mass() == pytest.approx(46.04186481295, abs=1e-8)
    assert ethanol.molecular_weight() == pytest.approx(46.069, abs=0.01)
    assert ethanol.formal_charge() == 0
    labelled = ox.Molecule("[13CH3]CO")
    assert labelled.molecular_formula() == "C[13C]H6O"
    assert labelled.isotopes()[:3] == [13, None, None]
    assert labelled.monoisotopic_mass() - ethanol.monoisotopic_mass() == pytest.approx(1.00335483507, abs=1e-8)
    salt = ox.Molecule("[NH4+].[Cl-]")
    assert salt.molecular_formula() == "ClH4N"
    assert salt.formal_charge() == 0
    assert salt.num_heavy_atoms() == 2
    match = salt.find_matches("[Cl-].[N+]")[0]
    assert [salt.atomic_numbers()[i] for i in match] == [17, 7]
    assert [salt.charges()[i] for i in match] == [-1, 1]
    proton = ox.Molecule("[H+]")
    assert proton.formal_charge() == 1
    assert proton.molecular_formula() == "H"  # Charge has its own accessor.
    assert proton.monoisotopic_mass() == pytest.approx(1.00782503223, abs=1e-10)
    assert math.isnan(ox.Molecule("[999C]").monoisotopic_mass())


def test_charge_sum_does_not_overflow_at_128_components():
    molecule = ox.Molecule(".".join(["[Na+]"] * 130))
    assert molecule.formal_charge() == 130
    assert molecule.num_heavy_atoms() == 130


def test_canonization_keeps_new_mappings_consistent_with_graph_indices():
    molecule = ox.Molecule("CCO")
    before = molecule.to_smiles()
    molecule.find_matches("OC")
    molecule.bonds()
    assert molecule.to_smiles() == before
    molecule.canonize()
    mapping = molecule.find_matches("OC")[0]
    assert [molecule.atomic_numbers()[i] for i in mapping] == [8, 6]
    assert (min(mapping), max(mapping), "-") in molecule.bonds()
