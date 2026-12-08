"""AIMNet2 from Python: the weights table, the download and an evaluation.

The evaluation tests need the weights in ``$OXIDANE_AIMNET2_DIR`` or
``~/.cache/oxidane/aimnet2`` and skip without them; nothing here touches the
network.
"""
import hashlib
import os

import pytest

import oxidane as ox
from oxidane import _aimnet2

WATER = [(0.0, 0.0, 0.117), (0.0, 0.757, -0.469), (0.0, -0.757, -0.469)]


def have_weights(name):
    return all(
        (_aimnet2.weights_dir() / file).is_file() for file, _, _ in ox.Aimnet2.weight_files(name)
    )


def test_weight_table():
    assert ox.Aimnet2.models() == ["aimnet2", "aimnet2-nse", "aimnet2-rxn"]
    for name in ox.Aimnet2.models():
        (model, sha, size), (d3, _, _) = ox.Aimnet2.weight_files(name)
        assert model.endswith(".safetensors") and d3 == "dftd3.safetensors"
        assert len(sha) == 64 and size > 1_000_000
    with pytest.raises(ValueError, match="unknown AIMNet2 model"):
        ox.Aimnet2.weight_files("aimnet3")


def test_missing_weights_without_download(tmp_path, monkeypatch):
    monkeypatch.setenv("OXIDANE_AIMNET2_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="unless download=False"):
        ox.Aimnet2("aimnet2-rxn", download=False)


def test_download_rejects_a_file_that_is_not_published(tmp_path, monkeypatch):
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    for file, _, size in ox.Aimnet2.weight_files("aimnet2"):
        (mirror / file).write_bytes(b"\0" * size)
    target = tmp_path / "weights"
    monkeypatch.setenv("OXIDANE_AIMNET2_DIR", str(target))
    monkeypatch.setenv("OXIDANE_AIMNET2_URL", mirror.as_uri())
    with pytest.raises(OSError, match="SHA-256"):
        ox.Aimnet2("aimnet2")
    assert list(target.iterdir()) == []


def test_download_failure_names_the_url(tmp_path, monkeypatch):
    monkeypatch.setenv("OXIDANE_AIMNET2_DIR", str(tmp_path / "weights"))
    monkeypatch.setenv("OXIDANE_AIMNET2_URL", (tmp_path / "absent").as_uri())
    with pytest.raises(OSError, match="could not download"):
        ox.Aimnet2("aimnet2")


def test_download_from_a_mirror(tmp_path, monkeypatch):
    source = _aimnet2.weights_dir()
    files = ox.Aimnet2.weight_files("aimnet2-rxn")
    published = all(
        (source / file).is_file()
        and hashlib.sha256((source / file).read_bytes()).hexdigest() == sha
        for file, sha, _ in files
    )
    if not published:
        pytest.skip(f"no published weights in {source}")
    monkeypatch.setenv("OXIDANE_AIMNET2_DIR", str(tmp_path))
    monkeypatch.setenv("OXIDANE_AIMNET2_URL", source.as_uri())
    model = ox.Aimnet2("aimnet2-rxn")
    assert model.species == [1, 6, 7, 8]
    assert sorted(os.listdir(tmp_path)) == sorted(file for file, _, _ in files)


@pytest.mark.skipif(not have_weights("aimnet2-nse"), reason="no AIMNet2-NSE weights")
def test_evaluate_water_and_a_radical():
    model = ox.Aimnet2("aimnet2-nse", download=False)
    assert model.has_spin and model.supports_charged_systems
    out = model.evaluate([8, 1, 1], WATER)
    assert out["energy"] == pytest.approx(
        out["network_energy"] + out["coulomb_energy"] + out["dispersion_energy"]
    )
    assert sum(out["charges"]) == pytest.approx(0.0, abs=1e-3)
    assert len(out["forces"]) == 3
    methyl = [(0, 0, 0), (1.08, 0, 0), (-0.54, 0.935, 0), (-0.54, -0.935, 0)]
    spins = model.evaluate([6, 1, 1, 1], methyl, multiplicity=2)["spin_charges"]
    assert sum(spins) == pytest.approx(1.0, abs=1e-3)
    double = ox.Aimnet2("aimnet2-nse", download=False, double_precision=True)
    assert double.evaluate([8, 1, 1], WATER)["energy"] == pytest.approx(out["energy"], abs=1e-3)


@pytest.mark.skipif(not have_weights("aimnet2-rxn"), reason="no AIMNet2-rxn weights")
def test_rxn_takes_neutral_molecules_only():
    model = ox.Aimnet2("aimnet2-rxn", download=False)
    conformer = ox.Molecule("CCO").embed(seed=1)
    assert model.evaluate_molecule(conformer)["spin_charges"] is None
    with pytest.raises(ValueError, match="neutral molecules only"):
        model.evaluate_molecule(conformer, charge=1.0)
    with pytest.raises(ValueError, match="not among the model's species"):
        model.evaluate([17, 1], [(0, 0, 0), (1.3, 0, 0)])
