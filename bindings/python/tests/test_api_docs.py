"""Every public item is documented with a runnable example, the examples
run, the stubs carry the same docstrings, and errors name their fix."""

import doctest
import importlib.util
import inspect
from pathlib import Path

import pytest

import oxidane as ox

ROOT = Path(__file__).resolve().parents[1]


def public_items():
    seen = set()
    for name in sorted(ox.__all__):
        obj = getattr(ox, name)
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        yield name, obj
        if inspect.isclass(obj):
            for member in sorted(vars(obj)):
                if not member.startswith("_"):
                    yield f"{name}.{member}", getattr(obj, member)


ITEMS = list(public_items())


@pytest.mark.parametrize("name,obj", ITEMS, ids=[name for name, _ in ITEMS])
def test_documented_with_a_runnable_example(name, obj):
    doc = inspect.cleandoc(obj.__doc__ or "")
    assert doc, f"{name} has no docstring"
    test = doctest.DocTestParser().get_doctest(doc, {}, name, None, 0)
    assert test.examples, f"{name} has no >>> example"
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    runner.run(test)
    assert runner.failures == 0, f"the example of {name} fails"


def test_stub_docstrings_match_the_module():
    spec = importlib.util.spec_from_file_location("stub_docs", ROOT / "tools" / "stub_docs.py")
    stub_docs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stub_docs)
    for path, module in stub_docs.STUBS.items():
        assert stub_docs.render(path, module) == path.read_text(encoding="utf-8"), (
            f"{path.name} is stale; run tools/stub_docs.py --write"
        )


@pytest.mark.parametrize("smiles,words", [
    ("C1CC", "ring label appears exactly twice"),
    ("CC(C", "unclosed branch"),
    ("C&C", "unexpected character '&'"),
    ("[Xx]", 'unknown element symbol "Xx"'),
])
def test_smiles_errors_say_what_is_wrong(smiles, words):
    with pytest.raises(ValueError) as error:
        ox.Molecule(smiles)
    assert f"cannot parse SMILES {smiles!r}".replace("'", '"') in str(error.value)
    assert words in str(error.value)


def test_smiles_strings_are_accepted_where_molecules_are():
    assert ox.find_common_core(["CCO", "CCN"]).smarts == "[#6]-[#6]"
    assert ox.find_maximum_common_edge_subgraph("CCO", ox.Molecule("CCN")).num_bonds == 1
    assert ox.find_common_edge_subgraph_multi(["CCCO", "CCCN"]).num_bonds == 2
    deprotonate = ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]")
    assert [p.to_canonical_smiles() for p in deprotonate.apply("CCO")] == ["[O-]CC"]


def test_wrong_types_name_the_fix():
    with pytest.raises(TypeError, match=r'not a single string'):
        ox.find_common_core("CCO")
    with pytest.raises(TypeError, match=r'molecules\[1\] must be an oxidane.Molecule or a SMILES string, not int'):
        ox.find_common_core(["CCO", 5])
    with pytest.raises(TypeError, match=r"to_smarts\(\)"):
        ox.Molecule("CCO").contains(ox.Molecule("C"))


def test_rdkit_names_and_typos_get_hints():
    with pytest.raises(AttributeError, match=r"num_atoms\(\)"):
        ox.Molecule("CCO").GetNumAtoms()
    with pytest.raises(AttributeError, match=r"did you mean to_smiles"):
        ox.Molecule("CCO").to_smile()
    with pytest.raises(AttributeError, match=r'oxidane.Molecule\("CCO"\)'):
        ox.MolFromSmiles("CCO")
    with pytest.raises(AttributeError, match=r"did you mean canonical_smiles"):
        ox.canonical_smile("CCO")
    # Protocol probes still see a plain AttributeError.
    assert not hasattr(ox.Molecule("CCO"), "_repr_html_")
    assert hasattr(ox.Molecule("CCO"), "_repr_svg_")
