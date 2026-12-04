import oxidane as ox
import pytest

FMCS = dict(ring_matches_ring_only=True, complete_rings_only=True, connected=True)


def test_benzene_core_with_smarts_order():
    mols = [ox.Molecule("Oc1ccccc1CC"), ox.Molecule("Nc1ccccc1")]
    core = ox.find_common_core(mols, **FMCS)
    assert core.reference_atoms == [1, 2, 3, 4, 5, 6]
    assert sorted(core.smarts_atoms) == core.reference_atoms
    assert core.smarts.startswith("[#6;r6,!R1]1:&@") and not core.timed_out
    q = ox.Smarts(core.smarts)
    assert all(m.find_matches(q, max_matches=1) for m in mols)


def test_epimers_share_their_whole_skeleton_by_element():
    a = ox.Molecule("C[C@H](O)CC")
    b = ox.Molecule("C[C@@H](O)CC")
    assert ox.find_common_core([a, b], **FMCS).num_atoms == 5
    assert ox.find_common_core([a, b], atoms="exact", **FMCS).num_atoms < 5


def test_timeout_answers_with_flag():
    mols = [ox.Molecule(s) for s in ("CC(CCC(=O)O)C1CCC2C1(CCC3C2CCC4C3(CCC(C4)O)C)C",
                                    "CC(CCC(=O)O)C1CCC2C1(CCC3C2C(CC4C3(CCC(C4)O)C)O)C")]
    core = ox.find_common_core(mols, timeout=0.0, **FMCS)
    assert core.timed_out and core.num_bonds > 0


def test_nothing_common_and_bad_options():
    assert ox.find_common_core([ox.Molecule("C1CCCCC1"), ox.Molecule("CCCCCC")], **FMCS) is None
    with pytest.raises(ValueError):
        ox.find_common_core([ox.Molecule("CC")], atoms="isotopes")
    with pytest.raises(ValueError):
        ox.find_common_core([])


def test_aromatic_matches_single_when_asked():
    mols = [ox.Molecule("c1ccccc1"), ox.Molecule("C1CCCCC1")]
    assert ox.find_common_core(mols, **FMCS) is None
    core = ox.find_common_core(mols, bonds="aromatic_as_single", **FMCS)
    assert core.num_bonds == 6 and ":,-;@" in core.smarts
    assert all(m.find_matches(ox.Smarts(core.smarts), max_matches=1) for m in mols)


def test_a_whole_ring_beats_a_longer_chain_with_half_a_ring():
    prostaglandin = ox.Molecule("CC(C)OC(=O)CCC/C=C\\C[C@@H]1[C@@H](CC[C@@H](O)CCc2ccccc2)[C@H](O)C[C@@H]1O")
    bile = ox.Molecule("[H][C@@]12CC[C@H]([C@H](C)CCC(O)=O)[C@@]1(C)[C@@H](O)C[C@@]1([H])[C@@]2([H])CC[C@]2([H])C[C@H](O)CC[C@]12C")
    core = ox.find_common_core([prostaglandin, bile], bonds="aromatic_as_single", **FMCS)
    assert "1" in core.smarts, core.smarts  # keeps a ring
    assert core.num_atoms >= 10


def test_bond_lists_the_orders_seen_like_rdkit():
    # RDKit FMCS writes these cores for the same inputs and options.
    cases = {
        ("CCOc1ccccc1", "CCOc1ccc(C)cc1"):
            "[#6&!R]-&!@[#6&!R]-&!@[#8&!R]-&!@[#6;r6,!R1]1:&@[#6;r6,!R1]:&@[#6;r6,!R1]:&@[#6;r6,!R1]:&@[#6;r6,!R1]:&@[#6;r6,!R1]:&@1",
        ("CC=CC", "CC=CCC"): "[#6&!R]-&!@[#6&!R]=&!@[#6&!R]-&!@[#6&!R]",
    }
    for smiles, expected in cases.items():
        core = ox.find_common_core([ox.Molecule(s) for s in smiles], bonds="aromatic_as_single", **FMCS)
        assert ox.Smarts(core.smarts).num_atoms() == ox.Smarts(expected).num_atoms()
        assert sorted(core.smarts.replace("(", "").replace(")", "")) == sorted(expected.replace("(", "").replace(")", "")) or core.smarts == expected, core.smarts


def test_query_smarts_states_elements_and_bonds_only():
    smarts, atoms = ox.Molecule("OC1C(O)C(O)C(O)C(CO)O1").to_query_smarts()
    assert "+0" not in smarts and "H" not in smarts and len(atoms) == 12
    glycoside = ox.Molecule("COC1OC(CO)C(O)C(O)C1O")
    assert glycoside.find_matches(ox.Smarts(smarts), max_matches=1)
    assert ox.Molecule("[Na+]").to_query_smarts()[0] == "[#11]"
    assert ox.Molecule("*C").to_query_smarts()[0] in ("[#0]-[#6]", "[#6]-[#0]")
