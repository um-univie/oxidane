"""Atom maps, MOL blocks and the standardization steps a reaction database needs."""

import random
import re

import oxidane as ox


def test_atom_classes_read_written_and_set():
    mol = ox.Molecule("[CH3:1][CH2:2][OH:3]")
    assert mol.atom_classes()[:3] == [1, 2, 3]
    assert all(c is None for c in mol.atom_classes()[3:])
    assert mol.to_smiles(atom_classes=True) == "[CH3:1][CH2:2][OH:3]"
    assert mol.to_smiles() == "CCO"
    assert mol.to_canonical_smiles() == ox.canonical_smiles("CCO")

    plain = ox.Molecule("CCO")
    assert plain.atom_classes()[:3] == [None, None, None]
    assert plain.with_atom_classes([5, None, 7]).to_smiles(atom_classes=True) == "[CH3:5]C[OH:7]"
    assert mol.with_atom_classes([]).atom_classes()[:3] == [None, None, None]


def test_too_many_atom_classes_is_an_error():
    try:
        ox.Molecule("C").with_atom_classes([1] * 6)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def writings(smiles, count=20, seed=7):
    """Other writings of one molecule: the atoms of each component renumbered."""
    mol = ox.Molecule(smiles)
    heavy = [i for i, z in enumerate(mol.atomic_numbers()) if z != 1]
    classes = mol.atom_classes()
    rng = random.Random(seed)
    out = []
    for _ in range(count):
        order = heavy[:]
        rng.shuffle(order)
        sub = mol.subgraph(order, include_hydrogens=True)
        out.append(sub.with_atom_classes([classes[i] for i in order]))
    return out


def test_mapped_canonical_smiles_is_the_same_for_every_writing():
    for smiles in [
        "[CH3:1]C([CH3:2])O",
        "[cH:1]1[cH:2]cccc1",
        "[CH3:3][C:1](=[O:2])[OH:4]",
        "O[CH2:5]C[CH2:6]O",
        "[NH2:1][CH:2]([CH3:3])[C:4](=[O:5])[OH:6]",
        "OC(=O)[CH2:9]C([CH2:8]C(=O)O)(O)C(=O)O",
    ]:
        expected = ox.Molecule(smiles).to_canonical_smiles(atom_classes=True)
        for other in writings(smiles):
            assert other.to_canonical_smiles(atom_classes=True) == expected, smiles
        # Reading the canonical string back gives it again.
        assert ox.Molecule(expected).to_canonical_smiles(atom_classes=True) == expected
        # And it is the plain canonical SMILES once the classes are dropped.
        unmapped = re.sub(r":\d+\]", "]", expected)
        assert ox.canonical_smiles(unmapped) == ox.Molecule(smiles).to_canonical_smiles()


def test_mapped_canonical_smiles_of_several_components():
    one = ox.Molecule("[CH3:1][C:2](=[O:3])[O-:4].[Na+:5]")
    two = ox.Molecule("[Na+:5].[O-:4][C:2](=[O:3])[CH3:1]")
    assert one.to_canonical_smiles(atom_classes=True) == two.to_canonical_smiles(atom_classes=True)


def test_canonical_smiles_atom_order():
    for smiles in [
        "C(O)C",
        "OCC(=O)N",
        "c1ccc(cc1)C(=O)O",
        "[Na+].CC(=O)[O-]",
        "C[C@H](N)C(=O)O",
        "[2H]C([2H])O",
        "c1ccc2ccccc2c1",
    ]:
        mol = ox.Molecule(smiles)
        canonical = mol.to_canonical_smiles()
        order = mol.canonical_smiles_atom_order()
        assert len(order) == len(set(order))
        # Labelling each atom by its own index shows where it was written.
        labelled = mol.with_atom_classes([i + 1 for i in range(mol.num_atoms())])
        written = labelled.to_smiles(atom_classes=True)
        assert sorted(order) == sorted(int(c) - 1 for c in re.findall(r":(\d+)\]", written))
        # The element of each listed atom is the element written there.
        symbols = mol.atomic_symbols()
        canonical_mol = ox.Molecule(canonical)
        written_symbols = [
            s for s, h in zip(canonical_mol.atomic_symbols(), canonical_mol.foldable_hydrogens()) if not h
        ]
        assert [symbols[i] for i in order] == written_symbols, smiles


def test_canonical_smiles_atom_order_carries_an_atom_map():
    mol = ox.Molecule("[OH:7][CH2:3][CH3:9]")
    order = mol.canonical_smiles_atom_order()
    classes = mol.atom_classes()
    assert [classes[i] for i in order] == [7, 3, 9]
    assert mol.to_canonical_smiles() == "OCC"


MOLBLOCK = """\
mapped acetate


  4  3  0  0  0  0  0  0  0  0999 V2000
    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  1  0  0
    1.2990    0.7500    0.0000 C   0  0  0  0  0  0  0  0  0  2  0  0
    2.5981    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  3  0  0
    1.2990    2.2500    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
  1  2  1  0
  2  3  1  0
  2  4  2  0
M  CHG  1   3  -1
M  END
"""


def test_from_molblock_reads_atom_maps_and_charges():
    mol = ox.Molecule.from_molblock(MOLBLOCK)
    assert mol.to_canonical_smiles() == ox.canonical_smiles("CC(=O)[O-]")
    assert mol.atom_classes()[:4] == [1, 2, 3, None]
    assert mol.formal_charge() == -1
    assert mol.to_smiles(atom_classes=True).count(":") == 3


def test_from_molblock_refuses_two_blocks():
    try:
        ox.Molecule.from_molblock(MOLBLOCK + "$$$$\n" + MOLBLOCK)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_without_isotopes():
    assert ox.Molecule("[13CH3]C([2H])O").without_isotopes().to_canonical_smiles() == "OCC"
    assert ox.Molecule("CCO").without_isotopes().to_canonical_smiles() == "OCC"


def test_parent_compound_without_tautomer():
    assert ox.parent_compound("Oc1ccccn1") == ox.parent_compound("O=c1cccc[nH]1")
    assert ox.parent_compound("Oc1ccccn1", tautomer=False) == ox.canonical_smiles("Oc1ccccn1")
    assert ox.parent_compound("O=c1cccc[nH]1", tautomer=False) == ox.canonical_smiles("O=c1cccc[nH]1")
    assert ox.parent_compound("CC[NH3+].[Cl-]", tautomer=False) == ox.canonical_smiles("CCN")
    assert ox.parent_compound(["CC(=O)[O-].[Na+]"], tautomer=False) == [ox.canonical_smiles("CC(=O)O")]


def indexed(mol):
    return mol.with_atom_classes([i + 1 for i in range(mol.num_atoms())])


def test_parent_keeps_atom_classes_on_their_atoms():
    for smiles in ["CC(=O)[O-].[Na+]", "CC[NH3+].[Cl-]", "Oc1ccccn1", "C[N+](C)(C)CC(=O)O", "[13CH3]C(=O)O"]:
        source = ox.Molecule(smiles)
        for tautomer in (True, False):
            parent = indexed(source).parent(tautomer=tautomer)
            assert parent.to_canonical_smiles() == ox.parent_compound(smiles, tautomer=tautomer)
            symbols = source.atomic_symbols()
            for atom, (symbol, cls) in enumerate(zip(parent.atomic_symbols(), parent.atom_classes())):
                if symbol == "H":
                    continue
                assert cls is not None, (smiles, atom)
                assert symbols[cls - 1] == symbol


def test_parent_features_one_at_a_time():
    salt = ox.Molecule("Oc1ccccn1.[Na+].[Cl-]")
    fragments = salt.parent(neutralize=False, tautomer=False)
    assert fragments.to_canonical_smiles() == ox.canonical_smiles("Oc1ccccn1")
    tautomer = ox.Molecule("Oc1ccccn1").parent(neutralize=False, strip_salts=False, disconnect_metals=False)
    assert tautomer.to_canonical_smiles() == ox.canonical_smiles("O=c1cccc[nH]1")
    charge = ox.Molecule("C[NH3+]").parent(strip_salts=False, disconnect_metals=False, tautomer=False)
    assert charge.to_canonical_smiles() == ox.canonical_smiles("CN")


def test_atom_correspondence_into_the_canonical_parent():
    # The standardisation map chemrecon stores: source SMILES position to
    # target SMILES position.
    source = ox.Molecule("[O-]C(=O)C.[Na+]")
    parent = indexed(source).parent(tautomer=False)
    order = parent.canonical_smiles_atom_order()
    classes = parent.atom_classes()
    mapping = {classes[atom] - 1: position for position, atom in enumerate(order)}
    target = ox.Molecule(parent.to_canonical_smiles())
    symbols = target.atomic_symbols()
    assert {source.atomic_symbols()[s] for s in mapping} == {"O", "C"}
    for s, t in mapping.items():
        assert source.atomic_symbols()[s] == symbols[t]
    # The carboxylate oxygen, atom 0, became the hydroxyl.
    assert target.num_atoms() > 0 and target.charges()[mapping[0]] == 0
    assert 4 not in mapping  # the sodium was dropped


ESTER = "[CH3:1][C:2](=[O:3])[OH:4].[CH3:5][OH:6]>[H+]>[CH3:1][C:2](=[O:3])[O:6][CH3:5].[OH2:4]"


def test_reaction_record_from_smiles():
    r = ox.ReactionRecord.from_smiles(ESTER)
    assert [len(r.reactants), len(r.agents), len(r.products)] == [2, 1, 2]
    assert r.to_smiles(atom_classes=True) == ESTER
    assert ((1, 1), (0, 3)) in r.atom_map()
    other = ox.ReactionRecord.from_smiles(
        "[OH:6][CH3:5].[OH:4][C:2]([CH3:1])=[O:3]>[H+]>[OH2:4].[CH3:5][O:6][C:2](=[O:3])[CH3:1]"
    )
    assert r.to_canonical_smiles(atom_classes=True) == other.to_canonical_smiles(atom_classes=True)
    assert ox.Reaction(r.reactants, r.products).to_svg().startswith("<svg")
    assert "ReactionRecord(" in repr(r)


def test_reaction_record_errors():
    for bad in ["CCO", "C(C>>C"]:
        try:
            ox.ReactionRecord.from_smiles(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    try:
        ox.ReactionRecord.from_rxn("not a reaction")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_reaction_record_from_rxn():
    mol = MOLBLOCK.split("\n", 1)[1]  # the acetate block without its name
    rxn = "$RXN\n\n\n\n  1  1\n$MOL\nacetate\n" + mol + "$MOL\nacetate\n" + mol
    r = ox.ReactionRecord.from_rxn(rxn)
    assert r.reactants[0].atom_classes()[:4] == [1, 2, 3, None]
    assert len(r.atom_map()) == 3
