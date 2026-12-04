import oxidane as ox
import pytest


def test_query_graph_keeps_atom_order_and_elements():
    q = ox.Smarts("[OX2H]C(=O)c1cc[nH]c1[#6,#7]~*")
    g = q.as_graph()
    assert g.num_atoms() == q.num_atoms()
    assert g.atomic_numbers() == [8, 6, 8, 6, 6, 6, 7, 6, 0, 0]
    orders = {(a, b): o for a, b, o in g.bonds()}
    assert orders[(1, 2)] == "=" and orders[(3, 4)] == ":"
    assert orders[(8, 9)] == "-"
    coords = g.coordinates_2d()
    assert len(coords) == q.num_atoms()
    assert all(map(lambda p: all(abs(v) < 1e6 for v in p), coords))


def test_open_bonds_between_aromatic_atoms_draw_aromatic():
    g = ox.Smarts("c1ccccc1").as_graph()
    assert {o for _, _, o in g.bonds()} == {":"}
    g = ox.Smarts("c1~c~c~c~c~c1").as_graph()
    assert {o for _, _, o in g.bonds()} == {":"}
    assert g.kekulized().bonds() != g.bonds()


def test_query_svg_takes_highlights():
    svg = ox.Smarts("c1ccccc1[OH]").to_svg(highlight_atoms=[6], atom_indices=True, width=200, height=150)
    assert 'data-highlight-atom="6"' in svg and 'width="200"' in svg
    assert svg.count("data-atom-note=") == 7


def test_empty_query_is_refused():
    with pytest.raises(ValueError):
        ox.Smarts("").as_graph()
