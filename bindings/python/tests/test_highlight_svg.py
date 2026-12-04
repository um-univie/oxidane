import oxidane as ox
import pytest


def test_highlight_atoms_imply_bonds_of_one_colour():
    svg = ox.Molecule("CCO").to_svg(highlight_atoms={0: "#00a050", 1: (0.0, 0.627, 0.314), 2: "#00f"})
    assert svg.count("data-highlight-atom=") == 3
    assert 'data-highlight-bond="0-1"' in svg
    assert 'data-highlight-bond="1-2"' not in svg
    assert "#0000ff" in svg


def test_list_uses_default_colour_and_explicit_bonds_override():
    svg = ox.Molecule("CCO").to_svg(highlight_atoms=[0, 1, 2], highlight_bonds=[])
    assert "#ff8080" in svg and "data-highlight-bond=" not in svg
    svg = ox.Molecule("CCO").to_svg(highlight_bonds={(2, 1): "#123456"})
    assert 'data-highlight-bond="1-2"' in svg and "#123456" in svg


def test_atom_indices_and_notes():
    svg = ox.Molecule("c1ccccc1O").to_svg(atom_indices=True, atom_notes={6: "R1"})
    assert svg.count("data-atom-note=") == 7
    assert ">R1</text>" in svg and ">6</text>" not in svg


def test_plain_drawing_unchanged_and_size_respected():
    m = ox.Molecule("CCO")
    assert m.to_svg() == m.to_svg(highlight_atoms=[], highlight_bonds=None)
    assert 'width="200" height="120"' in m.to_svg(width=200, height=120)


@pytest.mark.parametrize("bad", ["red", "#12345", (1.5, 0, 0), (0, 0)])
def test_invalid_colours_are_rejected(bad):
    with pytest.raises(ValueError):
        ox.Molecule("CC").to_svg(highlight_atoms={0: bad})


def test_depict_reports_where_atoms_were_drawn():
    m = ox.Molecule("c1ccccc1O")
    svg, points = m.depict(width=300, height=200)
    assert svg == m.to_svg(width=300, height=200)
    assert len(points) == m.num_atoms()
    assert all(0 <= x <= 300 and 0 <= y <= 200 for x, y in points)
    # the hydroxyl O is drawn where its label is
    assert f'x="{points[6][0]:.2f}" y="{points[6][1]:.2f}"' in svg


def test_coordinates_labels_and_style():
    m = ox.Molecule("*CC(=O)O")
    points = [(-x, y) for x, y in m.coordinates_2d()]
    svg, drawn = m.depict(coordinates=points, atom_labels={0: "R"}, atom_colors=False,
                          background=False, font_size=12, stroke_width=1.0)
    assert ">R</text>" in svg and ">*</text>" not in svg
    assert 'fill="white"' not in svg and "#dc2626" not in svg
    assert drawn[0][0] > drawn[1][0]  # the mirrored input is kept
    assert 'fill="white"' in m.to_svg()
    with pytest.raises(ValueError, match="coordinates has 1 points"):
        m.to_svg(coordinates=[(0.0, 0.0)])
