from concurrent.futures import ThreadPoolExecutor

import pytest
import oxidane as ox


def check_mapping(result, a, b):
    mapping = dict(result.atom_mapping)
    assert result.num_atoms == len(mapping) == len(set(mapping.values()))
    assert result.num_bonds == len(result.bond_mapping)
    for i, j in mapping.items():
        assert a.atomic_numbers()[i] == b.atomic_numbers()[j] > 1
    a_edges = {frozenset((i, j)) for i, j, _ in a.bonds()}
    b_edges = {frozenset((i, j)) for i, j, _ in b.bonds()}
    for left, right in result.bond_mapping:
        assert frozenset(left) in a_edges
        assert frozenset(right) in b_edges
        assert {mapping[i] for i in left} == set(right)


@pytest.mark.parametrize("search", [ox.find_maximum_common_edge_subgraph,
                                    ox.find_maximum_common_induced_subgraph])
def test_pairwise_correspondence_and_immutable_result(search):
    a, b = ox.Molecule("CCO"), ox.Molecule("CCCO")
    before = (a.to_smiles(), b.to_smiles())
    result = search(a, b)
    assert isinstance(result, ox.CommonSubgraphMatch)
    assert (result.num_atoms, result.num_bonds) == (3, 2)
    check_mapping(result, a, b)
    assert (a.to_smiles(), b.to_smiles()) == before
    result.atom_mapping.clear()
    assert len(result.atom_mapping) == 3
    with pytest.raises(AttributeError):
        result.num_atoms = 99


def test_edge_search_does_not_restore_an_unmatched_ring_bond():
    ring, chain = ox.Molecule("C1CCCCC1"), ox.Molecule("CCCCCC")
    edge = ox.find_maximum_common_edge_subgraph(ring, chain)
    induced = ox.find_maximum_common_induced_subgraph(ring, chain)
    assert (edge.num_atoms, edge.num_bonds) == (6, 5)
    assert (induced.num_atoms, induced.num_bonds) == (5, 4)
    check_mapping(edge, ring, chain)
    check_mapping(induced, ring, chain)
    atoms = [a for a, _ in edge.atom_mapping]
    fragment = ring.subgraph(atoms, bonds=[a for a, _ in edge.bond_mapping])
    assert len(fragment.bonds()) == 5
    assert fragment.with_hydrogens().to_canonical_smiles() == ox.canonical_smiles("CCCCCC")
    assert len(ring.subgraph(atoms).bonds()) == 6


@pytest.mark.parametrize("search", [ox.find_maximum_common_edge_subgraph,
                                    ox.find_maximum_common_induced_subgraph])
def test_no_shared_bond_is_none(search):
    assert search(ox.Molecule("C"), ox.Molecule("C")) is None
    assert search(ox.Molecule("CC"), ox.Molecule("NN")) is None
    # A SMILES string is parsed as Molecule(smiles) would parse it.
    assert search("CC", ox.Molecule("CC")).num_bonds == 1
    with pytest.raises(TypeError, match="must be an oxidane.Molecule or a SMILES string"):
        search(42, ox.Molecule("CC"))


def test_native_charge_isotope_and_stereo_matching_policy():
    for a, b in [("[13CH3]C", "CC"), ("[NH3+]C", "NC")]:
        assert ox.find_maximum_common_edge_subgraph(ox.Molecule(a), ox.Molecule(b)) is None
    a = ox.Molecule("N[C@@H](C)C(=O)O")
    same = ox.Molecule("C[C@H](N)C(=O)O")
    opposite = ox.Molecule("N[C@H](C)C(=O)O")
    full = ox.find_maximum_common_edge_subgraph(a, same)
    partial = ox.find_maximum_common_edge_subgraph(a, opposite)
    assert full.num_atoms == a.num_heavy_atoms()
    assert partial.num_atoms < full.num_atoms
    check_mapping(full, a, same)


def test_multiple_molecules_return_reference_edges_and_heuristic_flag():
    molecules = [ox.Molecule(s) for s in ["CCCC", "CCC", "CC"]]
    result = ox.find_common_edge_subgraph_multi(molecules)
    assert isinstance(result, ox.CommonSubgraph)
    assert result.heuristic is True
    assert (result.num_atoms, result.num_bonds) == (2, 1)
    assert len(result.reference_atoms) == 2
    assert len(result.reference_bonds) == 1
    fragment = molecules[0].subgraph(result.reference_atoms, bonds=result.reference_bonds)
    assert fragment.with_hydrogens().to_canonical_smiles() == ox.canonical_smiles("CC")
    result.reference_atoms.clear()
    assert len(result.reference_atoms) == 2
    assert ox.find_common_edge_subgraph_multi([ox.Molecule("CC"), ox.Molecule("NN")]) is None
    for molecules in [[], [ox.Molecule("CC")]]:
        with pytest.raises(ValueError, match="at least two"):
            ox.find_common_edge_subgraph_multi(molecules)
    assert ox.find_common_edge_subgraph_multi(["CC", "CCC"]).num_bonds == 1
    with pytest.raises(TypeError, match="not a single string"):
        ox.find_common_edge_subgraph_multi("CC")


def test_mappings_use_native_indices_for_disconnected_components():
    a, b = ox.Molecule("O.CCO"), ox.Molecule("CCCO.N")
    result = ox.find_maximum_common_edge_subgraph(a, b)
    check_mapping(result, a, b)
    assert result.num_atoms == 3
    assert all(a.atomic_numbers()[i] > 1 for i, _ in result.atom_mapping)


def test_pairwise_search_can_be_called_from_threads():
    a, b = ox.Molecule("CCO"), ox.Molecule("CCCO")
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: ox.find_maximum_common_edge_subgraph(a, b), range(8)))
    assert all((r.num_atoms, r.num_bonds) == (3, 2) for r in results)


def test_ambispec_example_can_extract_and_rematch_its_shared_scaffold():
    molecules = [ox.Molecule(s) for s in
                 ["CCOc1ccccc1", "CCOc1ccc(C)cc1", "CCOc1ccc(Cl)cc1"]]
    result = ox.find_common_edge_subgraph_multi(molecules)
    assert (result.num_atoms, result.num_bonds) == (9, 9)
    core = molecules[0].subgraph(result.reference_atoms, bonds=result.reference_bonds)
    realised = core.with_hydrogens()
    assert realised.molecular_formula() == "C8H10O"
    assert realised.to_canonical_smiles() == ox.canonical_smiles("CCOc1ccccc1")
    assert all(mol.find_matches(realised.to_smiles()) for mol in molecules)


@pytest.mark.parametrize("search", [ox.find_maximum_common_edge_subgraph,
                                    ox.find_maximum_common_induced_subgraph])
def test_pairwise_timeout_is_distinct_from_no_match(search):
    a, b = ox.Molecule("CCO"), ox.Molecule("CCCO")
    with pytest.raises(TimeoutError):
        search(a, b, timeout=0)
    with pytest.raises(TimeoutError):
        search(a, b, timeout=1e-12)
    assert search(a, b, timeout=5).num_bonds == search(a, b).num_bonds
    assert search(ox.Molecule("CC"), ox.Molecule("NN"), timeout=5) is None
    for invalid in [-1, float("nan"), float("inf"), 1e100]:
        with pytest.raises(ValueError, match="timeout"):
            search(a, b, timeout=invalid)


def test_multi_timeout_does_not_return_an_unvalidated_prefix():
    molecules = [ox.Molecule(s) for s in ["CCCC", "CCC", "NN"]]
    with pytest.raises(TimeoutError):
        ox.find_common_edge_subgraph_multi(molecules, timeout=0)
    assert ox.find_common_edge_subgraph_multi(molecules, timeout=5) is None
    for invalid in [-1, float("nan"), float("inf")]:
        with pytest.raises(ValueError, match="timeout"):
            ox.find_common_edge_subgraph_multi(molecules, timeout=invalid)
