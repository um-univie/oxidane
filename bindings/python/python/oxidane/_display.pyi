from typing import Literal, Optional, Sequence, Union
from ._oxidane import PyMolecule, PyMolecularGeometry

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
    reactants: tuple[PyMolecule, ...]
    products: tuple[PyMolecule, ...]
    name: str
    def __init__(self, reactants: Sequence[Union[str, PyMolecule, PyMolecularGeometry]],
                 products: Sequence[Union[str, PyMolecule, PyMolecularGeometry]], *, name: str = "Reaction") -> None:
        r"""A reaction scheme for drawing: sequences of reactants and products, and a
        ``name`` for the SVG title.

        Participants are molecules or SMILES strings. Repeated participants are
        kept, and an empty side stands for a source or sink. Nothing is checked
        for balance or chemical validity.

        >>> import oxidane as ox
        >>> ox.Reaction(["CCO"], ["CC=O"]).to_svg().startswith("<svg")
        True
        """
    def to_svg(
        self,
        *,
        style: Literal["scheme", "its"] = "scheme",
        width: Optional[int] = None,
        height: Optional[int] = None,
        atom_maps: Optional[bool] = None,
        highlight: bool = True,
        bond_labels: bool = False,
        legend: Optional[bool] = None,
        cleanup: bool = False,
    ) -> str:
        r"""The reaction as SVG text, without displaying it or importing IPython.

        ``style`` is ``"scheme"`` (side-by-side ``L → R``, default) or ``"its"``
        (unified Imaginary Transition State graph, using stored atom map
        numbers when present).

        >>> import oxidane as ox
        >>> ox.Reaction(["CCO"], ["CC=O"]).to_svg().startswith("<svg")
        True
        """
    def plot(
        self,
        *,
        style: Literal["scheme", "its"] = "scheme",
        width: Optional[int] = None,
        height: Optional[int] = None,
        atom_maps: Optional[bool] = None,
        highlight: bool = True,
        bond_labels: bool = False,
        legend: Optional[bool] = None,
        cleanup: bool = False,
    ) -> None:
        r"""Show the reaction in a Jupyter notebook right away. Returns ``None``.

        >>> import oxidane as ox
        >>> ox.Reaction(["CCO"], ["CC=O"]).plot()  # doctest: +SKIP
        """
    def _repr_svg_(self) -> str: ...
