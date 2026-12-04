import oxidane as ox
import pytest

LIBRARY = "OC(=O)c(c1)nc(c(O)2)c(ccc2)c(O)1"  # as deposited in GNPS


def test_ring_closure_after_branch_is_refused_by_default():
    with pytest.raises(ValueError, match="ring-closure"):
        ox.Molecule(LIBRARY)


def test_opt_in_reads_it_as_rdkit_does():
    lenient = ox.Molecule(LIBRARY, ring_closure_after_branch=True)
    assert lenient.to_canonical_smiles() == ox.Molecule("O=C(O)c1cc(O)c2cccc(O)c2n1").to_canonical_smiles()


def test_opt_in_works_with_valence_check():
    m = ox.Molecule("C(C)(O)1CCC1", ring_closure_after_branch=True, check_valence=True)
    assert m.molecular_formula() == "C5H10O"


def test_ion_mass_counts_electrons():
    assert ox.Molecule("[NH4+]").ion_mass() == pytest.approx(18.03382554809, abs=1e-8)
    assert ox.Molecule("CC(=O)[O-]").ion_mass() == pytest.approx(59.01385291591, abs=1e-8)
    assert ox.Molecule("CCO").ion_mass() == ox.Molecule("CCO").monoisotopic_mass()


def test_formula_charge_suffix():
    assert ox.Molecule("[NH4+]").molecular_formula(charge=True) == "H4N+"
    assert ox.Molecule("CC(=O)[O-]").molecular_formula(charge=True) == "C2H3O2-"
    assert ox.Molecule("[Ca+2]").molecular_formula(charge=True) == "Ca+2"
    assert ox.Molecule("[NH4+]").molecular_formula() == "H4N"


def test_matching_can_ignore_stereo():
    m = ox.Molecule("N[C@@H](C)C(=O)O")
    q = ox.Smarts("N[C@H](C)C(=O)O")
    assert m.find_matches(q) == []
    assert len(m.find_matches(q, use_chirality=False)) == 1
    assert len(m.find_matches(ox.Smarts("N[C@@H](C)C(=O)O"))) == 1
