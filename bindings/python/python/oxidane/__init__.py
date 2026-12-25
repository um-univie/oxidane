"""Oxidane molecules, SMARTS queries, reactions, and notebook display."""

from ._oxidane import (
    Aimnet2,
    CommonCore,
    CommonSubgraph,
    CommonSubgraphMatch,
    MolParser,
    PyMolecule,
    PyMolecularGeometry,
    ReactionRecord,
    ReactionSmarts,
    Smarts,
    canonical_smiles,
    bulk_tanimoto,
    canonical_tautomer,
    descriptors,
    find_common_core,
    find_common_edge_subgraph_multi,
    find_maximum_common_edge_subgraph,
    find_maximum_common_induced_subgraph,
    maccs_keys,
    morgan_fingerprint,
    parent_compound,
    render_network_svg,
    tanimoto,
    tautomer_key,
)
try:  # absent when the bindings are built without the "surge" feature
    from ._oxidane import count_isomers, generate_isomers
except ImportError:  # pragma: no cover
    pass
from ._display import Reaction
from ._files import process_file

Molecule = PyMolecule
MolecularGeometry = PyMolecularGeometry
__version__ = "0.6.1"

# Former names of the geometry class, deprecated. They are plain aliases, since
# `from oxidane import *` would raise a warning on names nobody asked for.
Molecule3D = MolecularGeometry
PyMolecule3D = PyMolecularGeometry

__all__ = [
    "Molecule", "MolecularGeometry", "PyMolecule", "PyMolecularGeometry", "MolParser",
    "Smarts", "Reaction", "ReactionRecord", "ReactionSmarts",
    "canonical_smiles", "canonical_tautomer", "tautomer_key", "parent_compound",
    "process_file",
    "CommonCore", "find_common_core",
    "CommonSubgraph", "CommonSubgraphMatch", "find_common_edge_subgraph_multi",
    "find_maximum_common_edge_subgraph", "find_maximum_common_induced_subgraph",
    "morgan_fingerprint", "maccs_keys", "tanimoto", "bulk_tanimoto", "descriptors",
    "Aimnet2", "render_network_svg", "Molecule3D", "PyMolecule3D",
]
if "generate_isomers" in globals():
    __all__ += ["generate_isomers", "count_isomers"]

from typing import TYPE_CHECKING

if not TYPE_CHECKING:  # type checkers should still flag unknown names

    def __getattr__(name):
        from ._hints import message

        raise AttributeError(message("module 'oxidane'", name, __all__))
