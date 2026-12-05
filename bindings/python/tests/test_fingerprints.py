import pytest

import oxidane as ox

PARACETAMOL = "CC(=O)Nc1ccc(O)cc1"


def bits(fingerprint):
    return {8 * i + j for i, byte in enumerate(fingerprint) for j in range(8) if byte >> j & 1}


def test_morgan_is_packed_little_endian_and_order_free():
    fp = ox.morgan_fingerprint(PARACETAMOL, n_bits=1024)
    assert isinstance(fp, bytes) and len(fp) == 128
    assert fp == ox.morgan_fingerprint("Oc1ccc(NC(C)=O)cc1", n_bits=1024)
    assert fp == ox.Molecule(PARACETAMOL).morgan_fingerprint(n_bits=1024)
    assert 0 < len(bits(fp)) < 1024
    assert len(ox.morgan_fingerprint("CCO", n_bits=12)) == 2  # rounded up to whole bytes
    with pytest.raises(ValueError, match="n_bits must be positive"):
        ox.morgan_fingerprint("CCO", n_bits=0)


def test_radius_changes_the_environments():
    small = bits(ox.morgan_fingerprint(PARACETAMOL, radius=1))
    large = bits(ox.morgan_fingerprint(PARACETAMOL, radius=3))
    assert small < large


def test_batches_match_single_calls_on_any_number_of_threads():
    smiles = ["CCO", PARACETAMOL, None, "not a smiles", "c1ccccc1"] * 20
    one = ox.morgan_fingerprint(smiles, threads=1)
    assert ox.morgan_fingerprint(smiles, threads=4) == one == ox.morgan_fingerprint(smiles)
    assert one[0] == ox.morgan_fingerprint("CCO")
    assert one[2] is None and one[3] is None
    assert ox.maccs_keys(smiles, threads=3) == ox.maccs_keys(smiles, threads=1)


def test_unreadable_smiles_give_none_or_raise():
    assert ox.morgan_fingerprint("C1CC") is None
    with pytest.raises(ValueError, match="ring label"):
        ox.morgan_fingerprint(["CCO", "C1CC"], errors="raise")
    with pytest.raises(ValueError, match='"none" or "raise"'):
        ox.maccs_keys("CCO", errors="keep")


def test_tanimoto_and_bulk_tanimoto():
    a, b, c = ox.morgan_fingerprint([PARACETAMOL, "CCOc1ccc(NC(C)=O)cc1", "CCCCCC"])
    assert ox.tanimoto(a, a) == 1.0
    assert 0.4 < ox.tanimoto(a, b) < 0.7
    assert ox.tanimoto(a, c) < 0.1
    assert ox.bulk_tanimoto(a, [a, b, None, c]) == [1.0, ox.tanimoto(a, b), None, ox.tanimoto(a, c)]
    assert ox.tanimoto(bytes(4), bytes(4)) == 1.0
    with pytest.raises(ValueError, match="same n_bits"):
        ox.tanimoto(a, ox.morgan_fingerprint("CCO", n_bits=1024))


def test_maccs_has_167_bits_with_bit_zero_unused():
    keys = ox.maccs_keys("c1ccccc1O")
    assert len(keys) == 21
    assert 0 not in bits(keys) and max(bits(keys)) < 167


def test_descriptors_match_the_lipinski_rules_of_rdkit():
    d = ox.descriptors(PARACETAMOL)
    assert set(d) == {"molecular_weight", "crippen_log_p", "tpsa", "num_h_donors", "num_h_acceptors",
                      "rotatable_bond_count", "ring_count", "num_heavy_atoms", "fraction_csp3",
                      "formal_charge"}
    # RDKit 2024.09: MolWt 151.165, MolLogP 1.3506, TPSA 49.33, NumHDonors 2, NumHAcceptors 2.
    assert abs(d["molecular_weight"] - 151.165) < 0.01
    assert abs(d["crippen_log_p"] - 1.3506) < 0.001
    assert abs(d["tpsa"] - 49.33) < 0.01
    assert (d["num_h_donors"], d["num_h_acceptors"], d["rotatable_bond_count"]) == (2, 2, 1)
    assert (d["ring_count"], d["num_heavy_atoms"], d["formal_charge"]) == (1, 11, 0)
    assert d == ox.Molecule(PARACETAMOL).descriptors()
    assert ox.descriptors(["CC(=O)[O-]", None])[0]["formal_charge"] == -1


def test_descriptor_rows_with_unreadable_smiles_build_a_dataframe():
    pandas = pytest.importorskip("pandas")
    smiles = pandas.Series(["CCO", "not a smiles", "c1ccccc1"])
    rows = ox.descriptors(smiles)
    assert rows[1] is None
    frame = pandas.DataFrame([row or {} for row in rows], index=smiles.index)
    assert frame.shape == (3, 10)
    assert frame["molecular_weight"].isna().tolist() == [False, True, False]
