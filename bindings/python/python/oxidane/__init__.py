"""Oxidane molecules, SMARTS queries, reactions, and notebook display."""

from ._oxidane import (
    CommonCore,
    CommonSubgraph,
    CommonSubgraphMatch,
    MolParser,
    PyMolecule,
    PyMolecule3D,
    ReactionSmarts,
    Smarts,
    canonical_smiles,
    canonical_tautomer,
    find_common_core,
    find_common_edge_subgraph_multi,
    find_maximum_common_edge_subgraph,
    find_maximum_common_induced_subgraph,
    parent_compound,
    tautomer_key,
)
from ._display import Reaction
from ._files import process_file

Molecule = PyMolecule
Molecule3D = PyMolecule3D
__version__ = "0.4.0"
__all__ = [
    "Molecule", "Molecule3D", "PyMolecule", "PyMolecule3D", "MolParser",
    "Smarts", "Reaction", "ReactionSmarts",
    "canonical_smiles", "canonical_tautomer", "tautomer_key", "parent_compound",
    "process_file",
    "CommonCore", "find_common_core",
    "CommonSubgraph", "CommonSubgraphMatch", "find_common_edge_subgraph_multi",
    "find_maximum_common_edge_subgraph", "find_maximum_common_induced_subgraph",
]
