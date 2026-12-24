from typing import Sequence, Union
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
    def to_svg(self, *, width: int = 800, height: int = 260) -> str:
        r"""The scheme as SVG text, without displaying it or importing IPython.

        >>> import oxidane as ox
        >>> ox.Reaction(["CCO"], ["CC=O"]).to_svg().startswith("<svg")
        True
        """
    def plot(self, *, width: int = 800, height: int = 260) -> None:
        r"""Show the scheme in a Jupyter notebook right away. Returns ``None``.

        >>> import oxidane as ox
        >>> ox.Reaction(["CCO"], ["CC=O"]).plot()  # doctest: +SKIP
        """
    def _repr_svg_(self) -> str: ...
