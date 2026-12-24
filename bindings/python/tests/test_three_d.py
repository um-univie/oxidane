"""Conformers, force fields, conformer files and shape from Python."""
import os
import tempfile

import oxidane as ox


def test_embed_minimize_and_write():
    conformer = ox.Molecule("CC(=O)O").embed(seed=3)
    assert conformer.num_atoms() == 8
    assert conformer.force_field() == "MMFF94"
    before = conformer.energy()
    after = conformer.minimize(500)
    assert after <= before + 1e-9
    assert abs(conformer.energy() - after) < 1e-6
    assert ox.Molecule.from_molblock(conformer.to_molblock()).to_canonical_smiles() == \
        ox.Molecule("CC(=O)O").to_canonical_smiles()
    path = os.path.join(tempfile.mkdtemp(), "acid.xyz")
    with open(path, "w") as handle:
        handle.write(conformer.to_xyz("acetic acid"))
    [(comment, read)] = ox.MolecularGeometry.read_xyz(path)
    assert comment == "acetic acid"
    assert read.to_canonical_smiles() == conformer.to_canonical_smiles()
    assert len(conformer.usr()) == 12 and len(conformer.usrcat()) == 60
    assert conformer.shape_descriptors()["radius_of_gyration"] > 0


def test_same_seed_same_conformer():
    first = ox.Molecule("CCN").embed(seed=11).coordinates()
    assert first == ox.Molecule("CCN").embed(seed=11).coordinates()


def test_scaffolds_and_fingerprints():
    mol = ox.Molecule("CC(=O)Nc1ccc(O)cc1")
    assert mol.murcko_scaffold().to_canonical_smiles() == "c1ccccc1"
    assert mol.scaffold_key() == ox.Molecule("c1ccccc1N").scaffold_key()
    assert ox.Molecule("CCO").scaffold_key() == ""
    assert len(mol.atom_pair_fingerprint(n_bits=256)) == 32
    assert len(mol.topological_torsion_fingerprint(n_bits=256)) == 32
    assert mol.mhfp_fingerprint(permutations=64) == ox.Molecule("Oc1ccc(NC(C)=O)cc1").mhfp_fingerprint(permutations=64)
    assert len(mol.map4_fingerprint(permutations=32)) == 32


def test_former_names_of_molecular_geometry_resolve():
    import pytest

    for name in ("Molecule3D", "PyMolecule3D"):
        assert getattr(ox, name) is ox.MolecularGeometry
    namespace = {}
    exec("from oxidane import *", namespace)
    assert namespace["Molecule3D"] is ox.MolecularGeometry
    with pytest.raises(AttributeError):
        ox.NoSuchClass
    geometry = ox.Molecule("CCO").embed(seed=1)
    assert isinstance(geometry, ox.MolecularGeometry)
    assert repr(geometry).startswith("MolecularGeometry(")
