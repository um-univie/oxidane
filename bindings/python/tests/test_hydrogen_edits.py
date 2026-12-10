import oxidane as ox
import pytest


def canon(m):
    return m.to_canonical_smiles()


def test_from_graph_fills_hydrogens_or_takes_counts():
    ring = [(i, (i + 1) % 6, ":") for i in range(6)]
    benzene = ox.Molecule.from_graph([6] * 6, ring, hydrogens=[None] * 6)
    assert benzene.molecular_formula() == "C6H6"
    assert benzene.atomic_numbers()[:6] == [6] * 6
    pyrrole = ox.Molecule.from_graph([7, 6, 6, 6, 6], [(i, (i + 1) % 5, ":") for i in range(5)],
                                     hydrogens=[1, None, None, None, None])
    assert canon(pyrrole) == canon(ox.Molecule("c1cc[nH]c1"))
    with pytest.raises(ValueError):
        ox.Molecule.from_graph([6], [], hydrogens=[])
    with pytest.raises(ValueError, match="Kekule"):
        ox.Molecule.from_graph([7, 6, 6, 6, 6], [(i, (i + 1) % 5, ":") for i in range(5)],
                               hydrogens=[0, None, None, None, None])


def test_hydrogens_last_keeps_heavy_order_and_stereo():
    m = ox.Molecule("[H]C([H])([H])O")
    assert m.with_hydrogens_last().atomic_numbers() == [6, 8, 1, 1, 1, 1]
    steroid = ox.Molecule("C[C@@H]([C@H]1CC[C@]2([H])[C@]1(C)CC[C@@]3([H])[C@@]2([H])CC[C@@]4([H])[C@]3(C)CC[C@H](O)C4)CCC(O)=O")
    moved = steroid.with_hydrogens_last()
    assert canon(moved) == canon(steroid)
    assert moved.plain_hydrogens() == sorted(moved.plain_hydrogens())
    heavy = moved.num_heavy_atoms()
    assert moved.atomic_numbers()[:heavy] == [z for z in steroid.atomic_numbers() if z != 1]


def test_combine_then_hydrogens_last_matches_hydrogen_suppressed_offsets():
    combined = ox.Molecule("CCC").combine(ox.Molecule("OC")).with_hydrogens_last()
    assert combined.atomic_numbers()[:5] == [6, 6, 6, 8, 6]


def test_with_bond_trades_hydrogens():
    m = ox.Molecule("CCC").combine(ox.Molecule("O")).with_hydrogens_last()
    product = m.with_bond(1, 3, "-", adjust_hydrogens=True)
    assert product.molecular_formula() == "C3H8O"
    assert canon(product) == canon(ox.Molecule("CC(C)O"))
    assert product.atomic_numbers()[:4] == [6, 6, 6, 8]
    ethene = ox.Molecule("CC").with_bond(0, 1, "=", adjust_hydrogens=True)
    assert ethene.molecular_formula() == "C2H4"
    back = ethene.with_bond(0, 1, "-", adjust_hydrogens=True)
    assert back.molecular_formula() == "C2H6"
    with pytest.raises(ValueError, match="hydrogen"):
        ox.Molecule("C(C)(C)(C)C").combine(ox.Molecule("O")).with_bond(0, 5, adjust_hydrogens=True)


def test_without_bond_restores_hydrogens():
    m = ox.Molecule("CO").without_bond(0, 1, adjust_hydrogens=True)
    assert m.molecular_formula() == "CH6O"
    assert canon(m) == canon(ox.Molecule("C.O"))


def test_substituting_a_stereocentre_hydrogen_keeps_its_place():
    m = ox.Molecule("N[C@@H](C)C(=O)O").combine(ox.Molecule("Cl")).with_hydrogens_last()
    chlorine = m.num_heavy_atoms() - 1
    product = m.with_bond(1, chlorine, adjust_hydrogens=True)
    assert canon(product) == canon(ox.Molecule("N[C@@](Cl)(C)C(=O)O"))
    assert canon(product) != canon(ox.Molecule("N[C@](Cl)(C)C(=O)O"))


def test_subgraph_with_hydrogens_keeps_counts():
    m = ox.Molecule("CCO")
    fragment = m.subgraph([1, 2], include_hydrogens=True)
    assert fragment.atomic_numbers()[:2] == [6, 8]
    assert canon(fragment) == canon(ox.Molecule("[CH2]O"))
    bare = m.subgraph([1, 2])
    assert bare.num_atoms() == 2


def test_with_hydrogens_keeps_hypervalent_centres():
    # The reader accepts these valences; adding hydrogens must not refuse them.
    for smiles, formula in [
        ("F[P-](F)(F)(F)(F)F", "F6P"),
        ("[O-]Cl(=O)(=O)=O", "ClO4"),
        ("OCl(=O)(=O)=O", "ClHO4"),
        ("C[N+]1=CC=CC=C1.F[P-](F)(F)(F)(F)F", "C6H8F6NP"),
    ]:
        molecule = ox.Molecule(smiles)
        with_h = molecule.with_hydrogens()
        assert with_h.molecular_formula() == formula
        assert with_h.to_canonical_smiles() == molecule.to_canonical_smiles()
