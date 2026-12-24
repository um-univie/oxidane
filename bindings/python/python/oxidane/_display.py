"""SVG notebook display with no mandatory IPython dependency."""
import operator
import textwrap
import xml.etree.ElementTree as ET

from ._oxidane import PyMolecule, PyMolecularGeometry, _reaction_to_svg

_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", _NS)


def _dimensions(width, height):
    values = tuple(operator.index(value) for value in (width, height))
    if any(value < 0 or value >= 2**32 for value in values):
        raise OverflowError("dimensions must fit an unsigned 32-bit integer")
    if 0 in values:
        raise ValueError("width and height must be positive")
    return values


def _element(parent, tag, text=None, **attributes):
    element = ET.SubElement(parent, f"{{{_NS}}}{tag}", {
        key.replace("_", "-"): str(value) for key, value in attributes.items()
    })
    element.text = text
    return element


def _root(width, height, title):
    root = ET.Element(f"{{{_NS}}}svg", {
        "width": str(width), "height": str(height),
        "viewBox": f"0 0 {width} {height}", "role": "img", "aria-label": title,
    })
    _element(root, "title", title)
    _element(root, "rect", width="100%", height="100%", fill="white")
    return root


def resize_svg(raw, width, height, background=True):
    width, height = _dimensions(width, height)
    root = ET.fromstring(raw)
    if "viewBox" not in root.attrib:
        root.set("viewBox", f"0 0 {root.get('width', '400')} {root.get('height', '400')}")
    root.set("width", str(width))
    root.set("height", str(height))
    # A white background keeps chemical labels legible in dark notebooks too.
    if background:
        root.insert(0, ET.Element(f"{{{_NS}}}rect", {
            "width": "100%", "height": "100%", "fill": "white",
        }))
    return ET.tostring(root, encoding="unicode")


def plot_svg(svg):
    try:
        from IPython.display import SVG, display
    except ModuleNotFoundError as error:
        if error.name and error.name.split('.')[0] == 'IPython':
            raise ImportError(
                "plot() requires IPython. Install `oxidane[notebook]` with uv, "
                "or use to_svg() without notebook dependencies."
            ) from error
        raise
    display(SVG(data=svg))


def _molecule(value):
    if isinstance(value, PyMolecule):
        return value
    if isinstance(value, PyMolecularGeometry):
        return value.to_graph()
    if isinstance(value, str):
        return PyMolecule(value)
    raise TypeError("reaction participants must be molecules or SMILES strings")


class Reaction:
    r"""A reaction scheme for drawing: sequences of reactants and products, and a
    ``name`` for the SVG title.

    Participants are molecules or SMILES strings. Repeated participants are
    kept, and an empty side stands for a source or sink. Nothing is checked
    for balance or chemical validity.

    >>> import oxidane as ox
    >>> ox.Reaction(["CCO"], ["CC=O"]).to_svg().startswith("<svg")
    True
    """

    def __init__(self, reactants, products, *, name="Reaction"):
        if isinstance(reactants, str) or isinstance(products, str):
            raise TypeError("reactants and products must be sequences, e.g. ['CCO']")
        if not isinstance(name, str):
            raise TypeError("name must be a string")
        self.reactants = tuple(_molecule(value) for value in reactants)
        self.products = tuple(_molecule(value) for value in products)
        self.name = name

    def to_svg(
        self,
        *,
        style="scheme",
        width=None,
        height=None,
        atom_maps=None,
        highlight=True,
        bond_labels=False,
        legend=None,
        cleanup=False,
    ):
        r"""The reaction as SVG text, without displaying it or importing IPython.

        ``style`` is ``"scheme"`` (side-by-side ``L → R``, default) or ``"its"``
        (unified Imaginary Transition State graph, using stored atom map
        numbers when present).

        >>> import oxidane as ox
        >>> ox.Reaction(["CCO"], ["CC=O"]).to_svg().startswith("<svg")
        True
        """
        if width is not None:
            width = _dimensions(width, 1)[0]
        if height is not None:
            height = _dimensions(1, height)[1]
        return _reaction_to_svg(
            list(self.reactants),
            list(self.products),
            style=style,
            width=width,
            height=height,
            title=self.name,
            atom_maps=atom_maps,
            highlight=highlight,
            bond_labels=bond_labels,
            legend=legend,
            cleanup=cleanup,
        )

    def plot(
        self,
        *,
        style="scheme",
        width=None,
        height=None,
        atom_maps=None,
        highlight=True,
        bond_labels=False,
        legend=None,
        cleanup=False,
    ):
        r"""Show the reaction in a Jupyter notebook right away. Returns ``None``.

        >>> import oxidane as ox
        >>> ox.Reaction(["CCO"], ["CC=O"]).plot()  # doctest: +SKIP
        """
        plot_svg(
            self.to_svg(
                style=style,
                width=width,
                height=height,
                atom_maps=atom_maps,
                highlight=highlight,
                bond_labels=bond_labels,
                legend=legend,
                cleanup=cleanup,
            )
        )

    def _repr_svg_(self):
        return self.to_svg()


def rule_svg(rule, reactants, width, height):
    width, height = _dimensions(width, height)
    if reactants is not None:
        outcomes = rule.apply_to(reactants)
        root = _root(width, height * max(1, len(outcomes)), "Reaction SMARTS outcomes")
        if not outcomes:
            _element(root, "text", "No matching reaction outcomes", x=12, y=24,
                     font_family="sans-serif", font_size=14)
        for index, product in enumerate(outcomes):
            row = ET.fromstring(Reaction(reactants, [product], name=f"Outcome {index + 1}")
                                .to_svg(width=width, height=height))
            row.set("x", "0")
            row.set("y", str(index * height))
            root.append(row)
        return ET.tostring(root, encoding="unicode")

    left, right = rule.smarts.split(">>", 1)
    sections = [(label, textwrap.wrap(query, 88, break_on_hyphens=False) or [""])
                for label, query in [("Reactant SMARTS", left), ("Product SMARTS", right)]]
    root = _root(width, height, "Reaction SMARTS query")
    logical_height = 80 + sum(24 + 18 * len(lines) for _, lines in sections)
    root.set("viewBox", f"0 0 800 {logical_height}")
    y = 30
    for label, lines in sections:
        _element(root, "text", label, x=12, y=y, font_family="sans-serif", font_size=14)
        y += 22
        for line in lines:
            _element(root, "text", line, x=12, y=y, font_family="monospace", font_size=13)
            y += 18
        y += 12
    return ET.tostring(root, encoding="unicode")
