# A `str` is also an `Iterable[str]`, so the single-SMILES overloads overlap
# the column ones; the single ones come first and win, which is the intent.
# mypy: disable-error-code="overload-overlap"
from os import PathLike
from typing import Dict, Iterable, List, Literal, Mapping, Optional, Sequence, TypedDict, Union, overload

_Colour = Union[str, tuple[float, float, float]]

class Smarts:
    r"""A compiled SMARTS (or CxSMARTS) query. Compile once and pass it to
    :meth:`Molecule.contains` or :meth:`Molecule.find_matches` for every
    molecule. Invalid SMARTS raises ``ValueError``.

    >>> import oxidane as ox
    >>> phenol = ox.Smarts("c[OH]")
    >>> [ox.Molecule(s).contains(phenol) for s in ["c1ccccc1O", "CCO"]]
    [True, False]
    """
    def __init__(self, smarts: str) -> None:
        r"""A compiled SMARTS (or CxSMARTS) query. Compile once and pass it to
        :meth:`Molecule.contains` or :meth:`Molecule.find_matches` for every
        molecule. Invalid SMARTS raises ``ValueError``.

        >>> import oxidane as ox
        >>> phenol = ox.Smarts("c[OH]")
        >>> [ox.Molecule(s).contains(phenol) for s in ["c1ccccc1O", "CCO"]]
        [True, False]
        """
    @property
    def smarts(self) -> str:
        r"""The pattern as it was written.

        >>> import oxidane as ox
        >>> ox.Smarts("c[OH]").smarts
        'c[OH]'
        """
    def num_atoms(self) -> int:
        r"""The number of query atoms.

        >>> import oxidane as ox
        >>> ox.Smarts("c1ccccc1").num_atoms()
        6
        """
    def atom_properties(self) -> List[tuple[Optional[int], bool, Optional[int], Optional[int], Optional[int]]]:
        r"""What the query fixes for each atom, as display hints:
        ``(atomic number, aromatic, charge, hydrogen count, isotope)`` with
        ``None`` where the query leaves it open. OR, NOT and recursive expressions
        fix nothing.

        >>> import oxidane as ox
        >>> ox.Smarts("[#6]=[O-]").atom_properties()
        [(6, False, None, None, None), (8, False, -1, None, None)]
        """
    def bonds(self) -> List[tuple[int, int, str]]:
        r"""The query's bonds as ``(begin, end, symbol)``.

        >>> import oxidane as ox
        >>> ox.Smarts("[#6]=[#8]").bonds()
        [(0, 1, '=')]
        """
    def as_graph(self) -> PyMolecule:
        r"""The query's atoms and bonds as a literal :class:`Molecule`, for drawing and
        layout.

        Atom *i* is query atom *i*: its element where the query fixes one,
        otherwise ``*``, with any charge or isotope the query fixes. A bond the
        query leaves open is aromatic between two aromatic atoms and single
        otherwise. No hydrogens are added. This is a picture of the query, not a
        substitute for it.

        >>> import oxidane as ox
        >>> ox.Smarts("[#6]=[#8]").as_graph().to_smiles()
        '[C]=O'
        """
    def to_svg(self, **kwargs: object) -> str:
        r"""A drawing of the query as :meth:`as_graph` lays it out; takes the keyword
        arguments of :meth:`Molecule.to_svg`.

        >>> import oxidane as ox
        >>> ox.Smarts("c1ccccc1[OH]").to_svg().startswith("<svg")
        True
        """
    def _repr_svg_(self) -> str: ...

class PyMolecule:
    r"""A molecule parsed from SMILES, with explicit hydrogens after the heavy atoms.

    ``Molecule(smiles)`` parses one SMILES; a dotted SMILES gives one molecule
    with several components. Parsing fails with ``ValueError`` on invalid
    SMILES. ``check_valence=True`` also rejects atoms bonded past their
    element's valences, and ``ring_closure_after_branch=True`` accepts ring
    closure digits written after a branch, as some toolkits emit.

    Indices are stable: atom *i* is the *i*-th atom of the SMILES, then the
    hydrogens. Methods that edit the graph return a new molecule. For many
    SMILES at once, the module-level batch functions (:func:`canonical_smiles`
    and friends) are much faster than a loop over ``Molecule``.
    ``PyMolecule`` is the same class under its original name.

    >>> import oxidane as ox
    >>> mol = ox.Molecule("CCO")
    >>> mol.num_atoms(), mol.num_heavy_atoms(), mol.molecular_formula()
    (9, 3, 'C2H6O')
    """
    @staticmethod
    def from_graph(atomic_numbers: Sequence[int], bonds: Sequence[tuple[int, int, str]], *,
                   charges: Optional[Sequence[int]] = None,
                   isotopes: Optional[Sequence[Optional[int]]] = None,
                   hydrogens: Optional[Sequence[Optional[int]]] = None,
                   check_valence: bool = True) -> PyMolecule:
        r"""Build a molecule from element numbers and bonds exactly as given, without
        perceiving aromaticity or adding hydrogens.

        ``bonds`` holds ``(begin, end, symbol)`` with the symbols of
        :meth:`bonds`. ``hydrogens`` gives each atom's hydrogen count; ``None``
        entries take the valence model's count, and the hydrogens are appended
        after all given atoms. ``check_valence`` rejects impossible valences.

        >>> import oxidane as ox
        >>> ox.Molecule.from_graph([6, 8], [(0, 1, "=")], hydrogens=[None, None]).to_canonical_smiles()
        'O=C'
        """
    def subgraph(self, atoms: Sequence[int], *, bonds: Optional[Sequence[tuple[int, int]]] = None,
                 drop_stereo: bool = False, include_hydrogens: bool = False) -> PyMolecule:
        r"""A new molecule made of the given atoms, in the given order.

        ``bonds`` restricts which bonds are kept (in this molecule's indices).
        Hydrogens are not filled in, so cut atoms become radicals;
        ``include_hydrogens=True`` also takes the ordinary hydrogens bonded to the
        chosen atoms. ``drop_stereo=True`` discards stereo tags.

        >>> import oxidane as ox
        >>> ethanol = ox.Molecule("CCO")
        >>> ethanol.subgraph([0, 1, 2], include_hydrogens=True).to_canonical_smiles()
        'OCC'
        """
    def with_hydrogens_last(self, *, drop_stereo: bool = False) -> PyMolecule:
        r"""A copy with the ordinary hydrogens moved after every other atom.

        The other atoms keep their relative order, so their indices become what a
        hydrogen-suppressed toolkit would assign. Stereo is kept unless
        ``drop_stereo=True``.

        >>> import oxidane as ox
        >>> ox.Molecule("[H]C([H])([H])O").with_hydrogens_last().atomic_symbols()
        ['C', 'O', 'H', 'H', 'H', 'H']
        """
    def plain_hydrogens(self) -> List[bool]:
        r"""Whether each atom is an ordinary hydrogen: no isotope or charge, one bond,
        to a non-hydrogen.

        >>> import oxidane as ox
        >>> ox.Molecule("[2H]OC").plain_hydrogens()
        [False, False, False, True, True, True]
        """
    def combine(self, other: PyMolecule) -> PyMolecule:
        r"""The disjoint union of two molecules. The other molecule's atom indices are
        shifted by ``self.num_atoms()``.

        >>> import oxidane as ox
        >>> ox.Molecule("C").combine(ox.Molecule("O")).to_canonical_smiles()
        'C.O'
        """
    def with_bond(self, begin: int, end: int, order: str = "-", *,
                  check_valence: bool = True, drop_stereo: bool = False,
                  adjust_hydrogens: bool = False) -> PyMolecule:
        r"""A copy with a bond added, or its order changed; atom indices are kept.

        ``order`` is a bond symbol from :meth:`bonds`. ``adjust_hydrogens=True``
        takes or returns the hydrogens the change in valence needs, as a
        hydrogen-suppressed toolkit would; a hydrogen that leaves a stereocentre
        hands its place to the new partner. ``check_valence`` rejects impossible
        valences, and ``drop_stereo=True`` discards stereo tags.

        >>> import oxidane as ox
        >>> ox.Molecule("CCCC").with_bond(0, 3, adjust_hydrogens=True).to_canonical_smiles()
        'C1CCC1'
        """
    def without_bond(self, begin: int, end: int, *, drop_stereo: bool = False,
                     adjust_hydrogens: bool = False) -> PyMolecule:
        r"""A copy with an existing bond removed; no atom is removed or renumbered.
        ``adjust_hydrogens=True`` gives each end the hydrogen it needs.

        >>> import oxidane as ox
        >>> ox.Molecule("CCCC").without_bond(1, 2, adjust_hydrogens=True).to_canonical_smiles()
        'CC.CC'
        """
    def with_hydrogens(self, *, drop_stereo: bool = False) -> PyMolecule:
        r"""A copy with hydrogens appended wherever the valence model expects more;
        existing atom indices are kept.

        >>> import oxidane as ox
        >>> ox.Molecule.from_graph([6], []).with_hydrogens().molecular_formula()
        'CH4'
        """
    def __init__(self, smiles: str, *, check_valence: bool = False,
                 ring_closure_after_branch: bool = False) -> None:
        r"""A molecule parsed from SMILES, with explicit hydrogens after the heavy atoms.

        ``Molecule(smiles)`` parses one SMILES; a dotted SMILES gives one molecule
        with several components. Parsing fails with ``ValueError`` on invalid
        SMILES. ``check_valence=True`` also rejects atoms bonded past their
        element's valences, and ``ring_closure_after_branch=True`` accepts ring
        closure digits written after a branch, as some toolkits emit.

        Indices are stable: atom *i* is the *i*-th atom of the SMILES, then the
        hydrogens. Methods that edit the graph return a new molecule. For many
        SMILES at once, the module-level batch functions (:func:`canonical_smiles`
        and friends) are much faster than a loop over ``Molecule``.
        ``PyMolecule`` is the same class under its original name.

        >>> import oxidane as ox
        >>> mol = ox.Molecule("CCO")
        >>> mol.num_atoms(), mol.num_heavy_atoms(), mol.molecular_formula()
        (9, 3, 'C2H6O')
        """
    @staticmethod
    def from_molblock(molblock: str) -> PyMolecule:
        r"""Read a V2000 MOL block, as a string. Hydrogens the block leaves
        implicit are added, stereochemistry is read from the wedges and the
        coordinates, and aromaticity is perceived. The atom-atom mapping column
        becomes the atom classes; see :meth:`atom_classes`.

        >>> import oxidane as ox
        >>> block = (
        ...     "ethanol\n\n\n"
        ...     "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        ...     "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  1  0  0\n"
        ...     "    1.2990    0.7500    0.0000 C   0  0  0  0  0  0  0  0  0  2  0  0\n"
        ...     "    2.5981    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  3  0  0\n"
        ...     "  1  2  1  0\n"
        ...     "  2  3  1  0\n"
        ...     "M  END\n"
        ... )
        >>> mol = ox.Molecule.from_molblock(block)
        >>> mol.to_canonical_smiles(), mol.atom_classes()[:3]
        ('OCC', [1, 2, 3])
        """
    @staticmethod
    def from_inchi(inchi: str) -> PyMolecule:
        r"""Parse a standard InChI. Fixed-hydrogen and reconnected layers are refused
        with ``ValueError``.

        >>> import oxidane as ox
        >>> ox.Molecule.from_inchi("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3").to_canonical_smiles()
        'OCC'
        """
    def foldable_hydrogens(self) -> List[bool]:
        r"""Whether each atom is an ordinary terminal hydrogen that the SMILES writer
        folds into its parent's label.

        >>> import oxidane as ox
        >>> ox.Molecule("CO").foldable_hydrogens()
        [False, False, True, True, True, True]
        """
    def atomic_symbols(self) -> List[str]:
        r"""Element symbols in atom order; ``*`` for a wildcard.

        >>> import oxidane as ox
        >>> ox.Molecule("C*O").atomic_symbols()[:3]
        ['C', '*', 'O']
        """
    def aromatic_atoms(self) -> List[bool]:
        r"""Whether each atom is aromatic, in atom order.

        >>> import oxidane as ox
        >>> ox.Molecule("c1ccccc1O").aromatic_atoms()[:7]
        [True, True, True, True, True, True, False]
        """
    def coordinates_2d(self) -> List[tuple[float, float]]:
        r"""The 2D layout used for drawing, one ``(x, y)`` per atom in bond-length
        units.

        >>> import oxidane as ox
        >>> len(ox.Molecule("CCO").coordinates_2d())
        9
        """
    def smallest_rings(self) -> List[List[int]]:
        r"""The symmetrized smallest set of smallest rings, as lists of atom indices;
        the ring set SMARTS ring predicates use.

        >>> import oxidane as ox
        >>> len(ox.Molecule("C1CC2CCC1C2").smallest_rings())
        2
        """
    def rotatable_bond_count(self) -> int:
        r"""The number of rotatable bonds: single, not in a ring, between two
        non-terminal heavy atoms, excluding amide C-N bonds.

        >>> import oxidane as ox
        >>> ox.Molecule("CCCCO").rotatable_bond_count()
        2
        """
    def kekulized(self) -> PyMolecule:
        r"""A copy with aromatic bonds written as alternating single and double bonds.
        Raises ``ValueError`` when no Kekulé structure exists.

        >>> import oxidane as ox
        >>> ox.Molecule("c1ccccc1O").kekulized().to_smiles()
        'C1=CC=CC=C1O'
        """
    def without_stereochemistry(self) -> PyMolecule:
        r"""A copy with every tetrahedral and double-bond configuration removed, for
        comparing constitutions.

        >>> import oxidane as ox
        >>> ox.Molecule("C[C@@H](O)N").without_stereochemistry().to_smiles()
        'CC(O)N'
        """
    def stereocentres(self, *, include_unassigned: bool = False) -> List[tuple[int, str]]:
        r"""Tetrahedral stereocentres as ``(atom, label)``.

        Labels are ``R``, ``S``, ``r`` or ``s`` where the CIP rules settle the
        configuration and ``?`` otherwise. Centres without a stored configuration
        are listed, as ``?``, only with ``include_unassigned=True``, which flags
        records whose stereochemistry is incomplete.

        >>> import oxidane as ox
        >>> ox.Molecule("C[C@@H](C(=O)O)N").stereocentres()
        [(1, 'S')]
        >>> ox.Molecule("CC(C)Cc1ccc(cc1)C(C)C(=O)O").stereocentres(include_unassigned=True)
        [(10, '?')]
        """
    def tetrahedral_tags(self) -> List[int]:
        r"""The stored tetrahedral tag of every atom: 1 or 2 for the two
        configurations, relative to the atom's neighbours in index order, and 0 for
        none. Use :meth:`stereocentres` for CIP labels.

        >>> import oxidane as ox
        >>> ox.Molecule("C[C@@H](O)N").tetrahedral_tags()[:3]
        [0, 2, 0]
        """
    def with_tetrahedral_tag(self, atom: int, tag: int) -> PyMolecule:
        r"""A copy with atom ``atom`` given tetrahedral tag ``tag``: 1 or 2 for the
        two configurations, relative to the neighbours in index order, or 0 to
        clear it. See :meth:`tetrahedral_tags`.

        >>> import oxidane as ox
        >>> ox.Molecule("CC(C(=O)O)N").with_tetrahedral_tag(1, 1).stereocentres()
        [(1, 'R')]
        """
    def atom_classes(self) -> List[Optional[int]]:
        r"""Each atom's class, the number after the colon in ``[CH3:1]`` that
        reaction databases use as the atom map; ``None`` for an atom without
        one. Classes are no part of the molecule: :meth:`to_canonical_smiles`
        and every comparison ignore them unless asked.

        >>> import oxidane as ox
        >>> ox.Molecule("[CH3:1]O").atom_classes()[:2]
        [1, None]
        """
    def with_atom_classes(self, classes: Sequence[Optional[int]]) -> PyMolecule:
        r"""A copy with the given atom classes, in atom order. A shorter list sets
        the first atoms and clears the rest; ``None`` or ``0`` clears an atom's
        class.

        >>> import oxidane as ox
        >>> ox.Molecule("CO").with_atom_classes([3, 4]).to_smiles(atom_classes=True)
        '[CH3:3][OH:4]'
        """
    def parent(self, *, disconnect_metals: bool = True, neutralize: bool = True,
               strip_salts: bool = True, tautomer: bool = True,
               inorganic: bool = False) -> PyMolecule:
        r"""This molecule's parent compound, as :func:`parent_compound` describes
        it, as a molecule. Atom classes stay on the atoms they were on, so a
        caller can follow each atom into the parent: give every atom its index
        plus one with :meth:`with_atom_classes` and read :meth:`atom_classes`
        back. Hydrogens added or moved carry no class, nor does an atom whose
        component was dropped as a counterion. ``inorganic=True`` standardizes
        a record without carbon too, as a structure database does.
        ``natural_isotopes=True`` removes isotope labels that name the
        element's most abundant isotope (see :meth:`without_natural_isotopes`);
        pass ``False`` to keep every label as read.

        >>> import oxidane as ox
        >>> salt = ox.Molecule("CC(=O)[O-].[Na+]")
        >>> parent = salt.with_atom_classes([1, 2, 3, 4, 5]).parent(tautomer=False)
        >>> parent.to_smiles(atom_classes=True)
        '[OH:4][C:2](=[O:3])[CH3:1]'
        """
    def largest_fragment(self) -> PyMolecule:
        r"""The largest component, as RDKit's ``LargestFragmentChooser`` picks it:
        the most atoms, hydrogens counted, then the greatest molecular weight,
        then the first canonical SMILES. Atom classes are kept.

        >>> import oxidane as ox
        >>> ox.Molecule("CC(=O)[O-].[Na+].O").largest_fragment().to_canonical_smiles()
        'O=C([O-])C'
        """
    def without_isotopes(self) -> PyMolecule:
        r"""A copy with every isotope label removed.

        >>> import oxidane as ox
        >>> ox.Molecule("[13CH3][2H]").without_isotopes().to_canonical_smiles()
        'C'
        """
    def to_smiles(self, *, atom_classes: bool = False) -> str:
        r"""SMILES in this molecule's atom order, not canonical; use
        :meth:`to_canonical_smiles` to compare molecules. ``atom_classes=True``
        writes each atom's class, the atom map of a reaction, as in ``[CH3:1]``.

        >>> import oxidane as ox
        >>> ox.Molecule("C(O)C").to_smiles()
        'C(O)C'
        >>> ox.Molecule("[CH3:1][OH:2]").to_smiles(atom_classes=True)
        '[CH3:1][OH:2]'
        """
    def to_smarts(self, *, drop_stereo: bool = False) -> str:
        r"""A SMARTS query whose atom *i* is this molecule's atom *i*, explicit
        hydrogens and stereo included, so match mappings refer to known positions.
        ``drop_stereo=True`` leaves stereo out. The text is deterministic for a
        given atom order but not canonical.

        >>> import oxidane as ox
        >>> alanine = ox.Molecule("C[C@@H](C(=O)O)N")
        >>> alanine.contains(alanine.to_smarts()), ox.Molecule("C[C@H](C(=O)O)N").contains(alanine.to_smarts())
        (True, False)
        """
    def to_query_smarts(self, *, atoms: Literal["elements", "exact"] = "elements",
                        bonds: Literal["order", "aromatic_as_single", "any"] = "order") -> tuple[str, List[int]]:
        r"""A readable SMARTS query over the heavy atoms, written as
        :func:`find_common_core` writes a core, and the molecule atom behind each
        query atom.

        ``atoms="elements"`` leaves hydrogens and charge open (``[#6]``);
        ``"exact"`` fixes them. ``bonds`` is ``"order"``,
        ``"aromatic_as_single"`` or ``"any"``.

        >>> import oxidane as ox
        >>> ox.Molecule("C[C@@H](C(=O)O)N").to_query_smarts()
        ('[#6]-[#6](-[#6](=[#8])-[#8])-[#7]', [0, 1, 2, 3, 4, 5])
        """
    def canonize_mol(self) -> PyMolecule:
        r"""A copy with the atoms in canonical order; this molecule is unchanged.

        >>> import oxidane as ox
        >>> ox.Molecule("C(O)C").canonize_mol().to_smiles()
        'OCC'
        """
    def canonize(self) -> None:
        r"""Renumber this molecule's atoms into canonical order, in place. Returns
        ``None``; use :meth:`canonize_mol` for a renumbered copy.

        >>> import oxidane as ox
        >>> mol = ox.Molecule("C(O)C")
        >>> mol.canonize()
        >>> mol.to_smiles()
        'OCC'
        """
    def morgan_fingerprint(self, *, radius: int = 2, n_bits: int = 2048) -> bytes:
        r"""This molecule's Morgan (ECFP-style) fingerprint as packed bytes; the
        same bytes :func:`morgan_fingerprint` gives for its SMILES. ``radius=2``
        corresponds to ECFP4.

        >>> import oxidane as ox
        >>> fp = ox.Molecule("CCO").morgan_fingerprint(n_bits=1024)
        >>> len(fp), fp == ox.morgan_fingerprint("CCO", n_bits=1024)
        (128, True)
        """
    def maccs_keys(self) -> bytes:
        r"""This molecule's 167 MACCS keys as 21 packed bytes; see
        :func:`maccs_keys`.

        >>> import oxidane as ox
        >>> len(ox.Molecule("c1ccccc1O").maccs_keys())
        21
        """
    def atom_pair_fingerprint(self, *, max_distance: int = 30, n_bits: int = 2048) -> bytes:
        r"""Atom-pair fingerprint, pairs of heavy atoms up to ``max_distance`` bonds
        apart, folded onto ``n_bits`` bits and packed as in
        :meth:`morgan_fingerprint`.

        >>> import oxidane as ox
        >>> len(ox.Molecule("CCO").atom_pair_fingerprint(n_bits=1024))
        128
        """
    def topological_torsion_fingerprint(self, *, n_bits: int = 2048) -> bytes:
        r"""Topological-torsion fingerprint, paths of four heavy atoms, folded and
        packed as in :meth:`morgan_fingerprint`.

        >>> import oxidane as ox
        >>> len(ox.Molecule("CCCCO").topological_torsion_fingerprint(n_bits=512))
        64
        """
    def mhfp_fingerprint(self, *, radius: int = 3, permutations: int = 2048) -> List[int]:
        r"""MHFP, the minhashed circular substructures of ``radius`` bonds, as
        ``permutations`` integers. The fraction of positions two such lists
        share estimates the Jaccard similarity of the molecules' shingles.

        >>> import oxidane as ox
        >>> a = ox.Molecule("CCO").mhfp_fingerprint(permutations=128)
        >>> len(a), a == ox.Molecule("OCC").mhfp_fingerprint(permutations=128)
        (128, True)
        """
    def map4_fingerprint(self, *, radius: int = 2, max_distance: int = 30, permutations: int = 1024) -> List[int]:
        r"""MAP4, the minhashed atom-pair shingles, as ``permutations`` integers;
        compared as :meth:`mhfp_fingerprint`.

        >>> import oxidane as ox
        >>> len(ox.Molecule("c1ccccc1O").map4_fingerprint(permutations=256))
        256
        """
    def murcko_scaffold(self) -> PyMolecule:
        r"""The Bemis-Murcko scaffold: the rings and the linkers between them,
        exocyclic double bonds kept. Empty for a molecule without rings.

        >>> import oxidane as ox
        >>> ox.Molecule("CC(=O)Nc1ccc(O)cc1").murcko_scaffold().to_canonical_smiles()
        'c1ccccc1'
        """
    def murcko_framework(self) -> PyMolecule:
        r"""The generic framework: the scaffold with every atom carbon and every
        bond single.

        >>> import oxidane as ox
        >>> ox.Molecule("c1ccncc1CC1CCOC1").murcko_framework().to_canonical_smiles()
        'C(C1CCCCC1)C2CCCC2'
        """
    def scaffold_key(self) -> str:
        r"""The canonical SMILES of the scaffold, ``""`` without rings; molecules
        with one key share a scaffold.

        >>> import oxidane as ox
        >>> ox.Molecule("Cc1ccccc1").scaffold_key() == ox.Molecule("c1ccccc1O").scaffold_key()
        True
        """
    def embed(self, *, seed: Optional[int] = None, fast: bool = False) -> PyMolecularGeometry:
        r"""One conformer by distance-geometry embedding, minimized with MMFF94
        (UFF where MMFF94 cannot type an atom), with explicit hydrogens.
        ``seed`` fixes the random start; ``fast=True`` trades quality for speed.

        >>> import oxidane as ox
        >>> conformer = ox.Molecule("CCO").embed(seed=7)
        >>> conformer.num_atoms(), len(conformer.coordinates())
        (9, 9)
        """
    def conformers(self, n: int = 10, *, seed: Optional[int] = None, fast: bool = True) -> List[PyMolecularGeometry]:
        r"""``n`` conformers, each an independent embedding with its own seed,
        derived from ``seed``; embedded in parallel outside the GIL and
        returned in a fixed order, so the same ``seed`` gives the same list.

        ``fast=True`` (the default) runs one relaxed trial per conformer
        without torsion search, which is what covers the conformational
        space. ``fast=False`` makes each conformer the best of several trials
        with every rotatable bond turned to its lowest position, and the
        conformers then converge on one minimum. Embeddings that fail are left
        out; there is no pruning by RMSD.

        >>> import oxidane as ox
        >>> conformers = ox.Molecule("CCCCCCO").conformers(5, seed=1)
        >>> len(conformers), conformers[0].num_atoms()
        (5, 21)
        """
    def descriptors(self) -> Descriptors:
        r"""The drug-likeness descriptors of :func:`descriptors` as one dict.

        >>> import oxidane as ox
        >>> ox.Molecule("c1ccccc1O").descriptors()["ring_count"]
        1
        """
    def crippen_log_p(self) -> float:
        r"""The Wildman-Crippen logP estimate.

        >>> import oxidane as ox
        >>> round(ox.Molecule("CC(=O)Nc1ccc(O)cc1").crippen_log_p(), 2)
        1.35
        """
    def tpsa(self) -> float:
        r"""The topological polar surface area in Å², from N, O, S and P
        contributions (Ertl's method).

        >>> import oxidane as ox
        >>> round(ox.Molecule("CC(=O)Nc1ccc(O)cc1").tpsa(), 2)
        49.33
        """
    def num_h_donors(self) -> int:
        r"""Hydrogen-bond donors by RDKit's NumHDonors rules.

        >>> import oxidane as ox
        >>> ox.Molecule("CC(=O)Nc1ccc(O)cc1").num_h_donors()
        2
        """
    def num_h_acceptors(self) -> int:
        r"""Hydrogen-bond acceptors by RDKit's NumHAcceptors rules: the amide
        nitrogen of paracetamol does not count.

        >>> import oxidane as ox
        >>> ox.Molecule("CC(=O)Nc1ccc(O)cc1").num_h_acceptors()
        2
        """
    def ring_count(self) -> int:
        r"""The number of rings in the smallest set of smallest rings.

        >>> import oxidane as ox
        >>> ox.Molecule("c1ccc2ccccc2c1").ring_count()
        2
        """
    def fraction_csp3(self) -> float:
        r"""The fraction of carbons that are sp3.

        >>> import oxidane as ox
        >>> ox.Molecule("CCc1ccccc1").fraction_csp3()
        0.25
        """
    def canonical_smiles_atom_order(self) -> List[int]:
        r"""The atoms in the order :meth:`to_canonical_smiles` writes them, as this
        molecule's atom indices. Hydrogens folded into an ``H`` count are not
        written and not listed.

        Position *i* of the list is the *i*-th atom of the canonical SMILES, so
        data held per atom, such as an atom map or a spectrum assignment, can be
        carried into the canonical order.

        >>> import oxidane as ox
        >>> mol = ox.Molecule("C(O)C")
        >>> mol.to_canonical_smiles(), mol.canonical_smiles_atom_order()
        ('OCC', [1, 0, 2])
        """
    def to_canonical_smiles(self, *, atom_classes: bool = False) -> str:
        r"""This molecule's canonical SMILES; the same string :func:`canonical_smiles`
        gives for its SMILES.

        ``atom_classes=True`` writes the atom classes too, the atom map of a
        reaction participant. The string is then canonical for the mapped
        molecule: atoms the graph cannot tell apart, such as the two methyls of
        ``[CH3:1]C([CH3:2])O``, are placed by their classes, so every writing
        of one mapped molecule gives one string. Without classes it is the
        plain canonical SMILES.

        >>> import oxidane as ox
        >>> ox.Molecule("C(O)C").to_canonical_smiles()
        'OCC'
        >>> ox.Molecule("[CH3:2]C([CH3:1])O").to_canonical_smiles(atom_classes=True)
        'OC([CH3:1])[CH3:2]'
        """
    def tautomer_key(self, *, carbon_endpoints: bool = False,
                     ionizable_endpoints: bool = True,
                     charge_reduced: bool = False) -> str:
        r"""This molecule's tautomer key; the same string :func:`tautomer_key` gives
        for its SMILES, with the same options.

        >>> import oxidane as ox
        >>> ox.Molecule("Oc1ccccn1").tautomer_key() == ox.tautomer_key("O=c1[nH]cccc1")
        True
        """
    def canonical_tautomer(self, *, carbon_endpoints: bool = False,
                           ionizable_endpoints: bool = False) -> str:
        r"""This molecule's canonical tautomer as SMILES; the same string
        :func:`canonical_tautomer` gives for its SMILES.

        >>> import oxidane as ox
        >>> ox.Molecule("Oc1ccccn1").canonical_tautomer()
        'O=c1[nH]cccc1'
        """
    def contains_smarts(self, smarts: str) -> bool:
        r"""Whether the molecule contains a SMARTS pattern given as a string. Invalid
        SMARTS raises ``ValueError``. Same as :meth:`contains` with a string.

        >>> import oxidane as ox
        >>> ox.Molecule("c1ccccc1O").contains_smarts("c[OH]")
        True
        """
    def contains(self, query: Union[str, Smarts]) -> bool:
        r"""Whether the molecule contains a SMARTS pattern.

        ``query`` is a SMARTS string or a compiled :class:`Smarts`; compile a query
        you run on many molecules once. Invalid SMARTS raises ``ValueError``.

        >>> import oxidane as ox
        >>> acid = ox.Smarts("[CX3](=O)[OX2H1]")
        >>> ox.Molecule("CC(=O)O").contains(acid), ox.Molecule("CCO").contains(acid)
        (True, False)
        """
    def find_matches(self, query: Union[str, Smarts], *, uniquify: bool = True,
                     max_matches: int = 1000, use_chirality: bool = True) -> List[List[int]]:
        r"""Every match of a SMARTS pattern, as lists of molecule atoms in query order.

        ``query`` is a SMARTS string or a compiled :class:`Smarts`. The first entry
        of each match is the atom the query's first atom matched. By default
        mappings onto the same set of atoms are reported once; ``uniquify=False``
        keeps symmetric mappings. ``max_matches`` caps the number of results (it is
        not a time limit), and ``use_chirality=False`` ignores stereo in the query.

        >>> import oxidane as ox
        >>> ox.Molecule("CC(=O)Nc1ccc(O)cc1").find_matches("[CX3](=O)[NX3]")
        [[1, 2, 3]]
        >>> len(ox.Molecule("c1ccccc1").find_matches("c1ccccc1", uniquify=False))
        12
        """
    def molecular_formula(self, *, charge: bool = False) -> str:
        r"""The Hill formula, with explicit isotope labels. ``charge=True`` appends the
        net charge as RDKit writes it (``C2H3O2-``, ``H4N+``, ``C6H5+2``).

        >>> import oxidane as ox
        >>> ox.Molecule("CC(=O)[O-]").molecular_formula(charge=True)
        'C2H3O2-'
        """
    def monoisotopic_mass(self) -> float:
        r"""The sum of the neutral atoms' monoisotopic masses, with exact masses for
        labelled isotopes. NaN if a written isotope has no tabulated mass;
        wildcards count zero. For a charged species use :meth:`ion_mass`.

        >>> import oxidane as ox
        >>> round(ox.Molecule("CCO").monoisotopic_mass(), 6)
        46.041865
        """
    def ion_mass(self) -> float:
        r"""The monoisotopic mass of the species as charged: :meth:`monoisotopic_mass`
        less one electron mass per positive charge, plus one per negative. Equal
        to :meth:`monoisotopic_mass` for a neutral molecule. Use it for m/z.

        >>> import oxidane as ox
        >>> round(ox.Molecule("C[NH3+]").ion_mass(), 6)
        32.049476
        """
    def molecular_weight(self) -> float:
        r"""The average molecular weight in g/mol from standard atomic weights, with
        exact masses for labelled isotopes. Americium and heavier count at the
        mass of their longest-lived nuclide. NaN if a written isotope has no
        tabulated mass.

        >>> import oxidane as ox
        >>> round(ox.Molecule("CCO").molecular_weight(), 3)
        46.068
        """
    def formal_charge(self) -> int:
        r"""The net formal charge of the molecule.

        >>> import oxidane as ox
        >>> ox.Molecule("CC(=O)[O-]").formal_charge()
        -1
        """
    def num_atoms(self) -> int:
        r"""The number of atoms, including the hydrogens added during parsing.

        >>> import oxidane as ox
        >>> ox.Molecule("CCO").num_atoms()
        9
        """
    def num_heavy_atoms(self) -> int:
        r"""The number of atoms other than hydrogen.

        >>> import oxidane as ox
        >>> ox.Molecule("CCO").num_heavy_atoms()
        3
        """
    def atomic_numbers(self) -> List[int]:
        r"""Atomic numbers in atom order, hydrogens included; 0 for a wildcard.

        >>> import oxidane as ox
        >>> ox.Molecule("CO").atomic_numbers()
        [6, 8, 1, 1, 1, 1]
        """
    def charges(self) -> List[int]:
        r"""Formal charges in atom order.

        >>> import oxidane as ox
        >>> ox.Molecule("C[NH3+]").charges()[:2]
        [0, 1]
        """
    def isotopes(self) -> List[Optional[int]]:
        r"""Explicit isotope labels in atom order; ``None`` for an unlabelled atom.

        >>> import oxidane as ox
        >>> ox.Molecule("[13CH4]").isotopes()[:2]
        [13, None]
        """
    def bonds(self) -> List[tuple[int, int, str]]:
        r"""Every bond once, as ``(begin, end, symbol)`` with ``begin < end``.

        Symbols are ``-``, ``=``, ``#``, ``:``, ``$``, the directional ``/`` and
        ``\\``, and ``->`` or ``<-`` for a dative bond, read from ``begin``:
        ``->`` when ``begin`` gives the electron pair.

        >>> import oxidane as ox
        >>> ox.Molecule("C=O").bonds()[0]
        (0, 1, '=')
        """
    def to_svg(self, *, width: int = 400, height: int = 300,
               highlight_atoms: Optional[Union[Sequence[int], Mapping[int, _Colour]]] = None,
               highlight_bonds: Optional[Union[Sequence[tuple[int, int]], Mapping[tuple[int, int], _Colour]]] = None,
               atom_notes: Optional[Mapping[int, str]] = None,
               atom_indices: bool = False,
               highlight_radius: float = 0.3,
               atom_labels: Optional[Mapping[int, str]] = None,
               coordinates: Optional[Sequence[tuple[float, float]]] = None,
               font_size: Optional[float] = None,
               stroke_width: Optional[float] = None,
               bond_length: Optional[float] = None,
               padding: Optional[float] = None,
               atom_colors: bool = True,
               background: bool = True,
               note_scale: float = 0.6,
               fold_stereo_hydrogens: bool = False) -> str:
        r"""A 2D drawing as SVG text, without importing IPython.

        ``highlight_atoms`` is a list of atom indices (default colour) or a dict
        from index to colour. ``highlight_bonds`` is ``None`` (bonds whose atoms
        share a highlight colour), a list of ``(i, j)`` pairs or a dict from pair
        to colour. Colours are ``"#rgb"``, ``"#rrggbb"`` or an RGB tuple of floats
        in [0, 1]. ``atom_notes`` maps indices to short text beside the atom,
        ``atom_labels`` to text drawn in place of the symbol, and
        ``atom_indices=True`` numbers the heavy atoms. ``coordinates`` draws given
        ``(x, y)`` positions instead of the generated layout. ``font_size``,
        ``stroke_width``, ``bond_length`` and ``padding`` are in pixels.
        ``atom_colors=False`` draws all labels in the bond colour,
        ``background=False`` leaves the background transparent, ``note_scale``
        sets the note size relative to labels, and ``fold_stereo_hydrogens=True``
        hides a stereocentre's hydrogen when another substituent can carry the
        wedge.

        >>> import oxidane as ox
        >>> aspirin = ox.Molecule("CC(=O)Oc1ccccc1C(=O)O")
        >>> svg = aspirin.to_svg(highlight_atoms=[1, 2, 3], atom_notes={1: "ester"})
        >>> svg.startswith("<svg"), "ester" in svg
        (True, True)
        """
    def depict(self, *, width: int = 400, height: int = 300,
               highlight_atoms: Optional[Union[Sequence[int], Mapping[int, _Colour]]] = None,
               highlight_bonds: Optional[Union[Sequence[tuple[int, int]], Mapping[tuple[int, int], _Colour]]] = None,
               atom_notes: Optional[Mapping[int, str]] = None,
               atom_indices: bool = False,
               highlight_radius: float = 0.3,
               atom_labels: Optional[Mapping[int, str]] = None,
               coordinates: Optional[Sequence[tuple[float, float]]] = None,
               font_size: Optional[float] = None,
               stroke_width: Optional[float] = None,
               bond_length: Optional[float] = None,
               padding: Optional[float] = None,
               atom_colors: bool = True,
               background: bool = True,
               note_scale: float = 0.6,
               fold_stereo_hydrogens: bool = False) -> tuple[str, List[tuple[float, float]]]:
        r"""The SVG of :meth:`to_svg` together with the ``(x, y)`` pixel position of
        every atom, for placing click targets over the drawing.

        Takes the same keyword arguments as :meth:`to_svg`. A hydrogen folded into
        its parent's label reports its parent's position.

        >>> import oxidane as ox
        >>> svg, positions = ox.Molecule("CO").depict()
        >>> svg.startswith("<svg"), len(positions)
        (True, 6)
        """
    def plot(self, *, width: int = 400, height: int = 300) -> None:
        r"""Show the molecule in a Jupyter notebook right away, also inside a loop.
        Returns ``None``. Takes ``width`` and ``height`` in pixels; for highlights
        build the SVG with :meth:`to_svg`.

        >>> import oxidane as ox
        >>> ox.Molecule("CCO").plot() is None  # doctest: +SKIP
        True
        """
    def _repr_svg_(self) -> str: ...

class PyMolecularGeometry:
    r"""A molecule with 3D coordinates, as :meth:`MolParser.parse_file` returns
    them. Convert with :meth:`to_graph` to use the full :class:`Molecule` API.
    ``PyMolecularGeometry`` is the same class. ``Molecule3D`` and
    ``PyMolecule3D`` are its former names, kept as deprecated aliases.

    >>> import oxidane as ox, os, tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    >>> ox.MolParser().parse_file(path)[0]
    MolecularGeometry("O")
    """
    def to_smiles(self) -> str:
        r"""SMILES of the stored topology in atom order, not canonical.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.to_smiles()
        'O'
        """
    def canonize_mol(self) -> PyMolecularGeometry:
        r"""A copy with the atoms in canonical order; this molecule is unchanged.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.canonize_mol().to_smiles()
        'O'
        """
    def canonize(self) -> None:
        r"""Renumber the atoms into canonical order, in place. Returns ``None``.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.canonize()
        >>> water.to_smiles()
        'O'
        """
    def to_canonical_smiles(self) -> str:
        r"""Canonical SMILES of the stored topology; the same string
        :func:`canonical_smiles` gives.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.to_canonical_smiles()
        'O'
        """
    def to_graph(self) -> PyMolecule:
        r"""The topology as a :class:`Molecule`, without coordinates.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.to_graph().molecular_formula()
        'H2O'
        """
    def contains_smarts(self, smarts: str) -> bool:
        r"""Whether the molecule contains a SMARTS pattern given as a string.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.contains_smarts("[OX2H2]")
        True
        """
    def contains(self, query: Union[str, Smarts]) -> bool:
        r"""Whether the molecule contains a SMARTS pattern (a string or a compiled
        :class:`Smarts`), using the stored topology. For many queries, convert once
        with :meth:`to_graph`.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.contains(ox.Smarts("[OX2H2]"))
        True
        """
    def to_svg(self, *, width: int = 400, height: int = 300) -> str:
        r"""A 2D drawing of the stored bonds as SVG text; the coordinates are not
        changed.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.to_svg().startswith("<svg")
        True
        """
    def plot(self, *, width: int = 400, height: int = 300) -> None:
        r"""Show a 2D drawing in a Jupyter notebook right away. Returns ``None``.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.plot()  # doctest: +SKIP
        """
    @staticmethod
    def read_xyz(path: str) -> List[tuple[str, PyMolecularGeometry]]:
        r"""Read every frame of an XYZ file, bonds from the distances. Bond
        orders, charges and unpaired electrons are then assigned with
        :meth:`perceive_bond_orders`; ``charge`` is the total charge of each
        frame. Returns a list of ``(comment, MolecularGeometry)``.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "co2.xyz")
        >>> _ = open(path, "w").write("3\ncarbon dioxide\nC 0 0 0\nO 1.16 0 0\nO -1.16 0 0\n")
        >>> [(comment, m.to_canonical_smiles()) for comment, m in ox.MolecularGeometry.read_xyz(path)]
        [('carbon dioxide', 'O=C=O')]
        """
    def perceive_bond_orders(self, charge: Optional[int] = None) -> None:
        r"""Assign bond orders, formal charges and unpaired electrons to the bonds
        the atoms have by an exact search over Lewis structures, for a total
        ``charge`` (default: the sum of the atoms' formal charges, zero after
        reading an XYZ file). Where no structure fits, the fewest long contacts
        that make one fit are removed first; if still none fits, nothing
        changes. Returns ``None``.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "co2.xyz")
        >>> _ = open(path, "w").write("3\n\nC 0 0 0\nO 1.16 0 0\nO -1.16 0 0\n")
        >>> co2 = ox.MolParser().parse_file(path)[0]
        >>> co2.perceive_bond_orders()
        >>> co2.to_canonical_smiles()
        'O=C=O'
        >>> _ = open(path, "w").write("4\n\nN 0 0 0.37\nH 0 0.94 0\nH 0.81 -0.47 0\nH -0.81 -0.47 0\n")
        >>> ion = ox.MolParser().parse_file(path)[0]
        >>> ion.perceive_bond_orders(charge=1)
        >>> ion.to_canonical_smiles()
        '[NH3+]'
        """
    def num_atoms(self) -> int:
        r"""The number of atoms, hydrogens included.

        >>> import oxidane as ox
        >>> ox.Molecule("O").embed(seed=1).num_atoms()
        3
        """
    def coordinates(self) -> List[tuple[float, float, float]]:
        r"""The coordinates in Ångström, one ``(x, y, z)`` per atom.

        >>> import oxidane as ox
        >>> len(ox.Molecule("O").embed(seed=1).coordinates())
        3
        """
    def force_field(self) -> str:
        r"""The force field :meth:`energy` and :meth:`minimize` use: ``"MMFF94"``,
        or ``"UFF"`` where MMFF94 cannot type an atom.

        >>> import oxidane as ox
        >>> ox.Molecule("CCO").embed(seed=1).force_field()
        'MMFF94'
        """
    def energy(self) -> float:
        r"""The force-field energy at the current coordinates, in kcal/mol.

        >>> import oxidane as ox
        >>> conformer = ox.Molecule("CCO").embed(seed=1)
        >>> conformer.energy() < 10
        True
        """
    def minimize(self, max_iterations: int = 1000) -> float:
        r"""Minimize the coordinates in place with the :meth:`force_field` for at
        most ``max_iterations`` L-BFGS steps; returns the final energy in
        kcal/mol.

        >>> import oxidane as ox
        >>> conformer = ox.Molecule("CCO").embed(seed=1, fast=True)
        >>> before = conformer.energy()
        >>> conformer.minimize() <= before + 1e-6
        True
        """
    def to_xyz(self, comment: str = "") -> str:
        r"""The molecule as one XYZ frame, the first line of ``comment`` on the
        second line.

        >>> import oxidane as ox
        >>> ox.Molecule("O").embed(seed=1).to_xyz("water").splitlines()[:2]
        ['3', 'water']
        """
    def to_molblock(self, name: str = "") -> str:
        r"""The molecule as an MDL V2000 MOL block, ``name`` on its first line.

        >>> import oxidane as ox
        >>> block = ox.Molecule("CCO").embed(seed=1).to_molblock("ethanol")
        >>> block.splitlines()[0], ox.Molecule.from_molblock(block).to_canonical_smiles()
        ('ethanol', 'OCC')
        """
    def to_sdf(self, name: str = "", data: Optional[Dict[str, object]] = None) -> str:
        r"""One SDF record: the MOL block, the ``data`` items as data fields, and
        the ``$$$$`` terminator.

        >>> import oxidane as ox
        >>> record = ox.Molecule("CCO").embed(seed=1).to_sdf("ethanol", {"source": "oxidane"})
        >>> "<source>" in record, record.endswith("$$$$\n")
        (True, True)
        """
    def usr(self) -> List[float]:
        r"""Ultrafast shape recognition: 12 moments of the atoms' distances to four
        reference points.

        >>> import oxidane as ox
        >>> len(ox.Molecule("CCO").embed(seed=1).usr())
        12
        """
    def usrcat(self) -> List[float]:
        r"""USRCAT: :meth:`usr` repeated for all atoms and four pharmacophore
        subsets, 60 numbers.

        >>> import oxidane as ox
        >>> len(ox.Molecule("CCO").embed(seed=1).usrcat())
        60
        """
    def shape_descriptors(self) -> Dict[str, float]:
        r"""Principal moments of the mass distribution and the descriptors derived
        from them, as a dict.

        >>> import oxidane as ox
        >>> sorted(ox.Molecule("CCO").embed(seed=1).shape_descriptors())[:3]
        ['asphericity', 'eccentricity', 'first_moment']
        """
    def _repr_svg_(self) -> str: ...

class Aimnet2Result(TypedDict):
    energy: float
    forces: List[tuple[float, float, float]]
    charges: List[float]
    spin_charges: Optional[List[float]]
    network_energy: float
    coulomb_energy: float
    dispersion_energy: float

class Aimnet2:
    r"""The AIMNet2 neural-network potential: energies, forces and partial charges
    at roughly ωB97M-D3 quality, run in Rust with no PyTorch.

    ``name`` is ``"aimnet2"`` (closed shells and ions of H, B, C, N, O, F, Si,
    P, S, Cl, As, Se, Br, I), ``"aimnet2-nse"`` (the same elements, and radicals
    through a spin multiplicity) or ``"aimnet2-rxn"`` (transition states and
    reaction paths of neutral H, C, N, O molecules). Energies of different
    models are on different scales and must not be compared.

    The weights, about 10 MB per model, are looked for in
    ``$OXIDANE_AIMNET2_DIR`` or ``~/.cache/oxidane/aimnet2``. With
    ``download=True`` missing files are fetched from the oxidane release and
    checked against their published SHA-256 digests; ``$OXIDANE_AIMNET2_URL``
    names a mirror. ``double_precision=True`` runs the network in double
    precision, for tight minimisations and finite differences. A missing file
    or failed download raises ``OSError``, an unknown name ``ValueError``.

    >>> import oxidane as ox
    >>> model = ox.Aimnet2("aimnet2-nse")  # doctest: +SKIP
    >>> water = [(0.0, 0.0, 0.117), (0.0, 0.757, -0.469), (0.0, -0.757, -0.469)]
    >>> [round(q, 2) for q in model.evaluate([8, 1, 1], water)["charges"]]  # doctest: +SKIP
    [-0.33, 0.16, 0.16]
    """
    def __init__(self, name: Literal["aimnet2", "aimnet2-nse", "aimnet2-rxn"] = "aimnet2", *, download: bool = True, double_precision: bool = False) -> None:
        r"""The AIMNet2 neural-network potential: energies, forces and partial charges
        at roughly ωB97M-D3 quality, run in Rust with no PyTorch.

        ``name`` is ``"aimnet2"`` (closed shells and ions of H, B, C, N, O, F, Si,
        P, S, Cl, As, Se, Br, I), ``"aimnet2-nse"`` (the same elements, and radicals
        through a spin multiplicity) or ``"aimnet2-rxn"`` (transition states and
        reaction paths of neutral H, C, N, O molecules). Energies of different
        models are on different scales and must not be compared.

        The weights, about 10 MB per model, are looked for in
        ``$OXIDANE_AIMNET2_DIR`` or ``~/.cache/oxidane/aimnet2``. With
        ``download=True`` missing files are fetched from the oxidane release and
        checked against their published SHA-256 digests; ``$OXIDANE_AIMNET2_URL``
        names a mirror. ``double_precision=True`` runs the network in double
        precision, for tight minimisations and finite differences. A missing file
        or failed download raises ``OSError``, an unknown name ``ValueError``.

        >>> import oxidane as ox
        >>> model = ox.Aimnet2("aimnet2-nse")  # doctest: +SKIP
        >>> water = [(0.0, 0.0, 0.117), (0.0, 0.757, -0.469), (0.0, -0.757, -0.469)]
        >>> [round(q, 2) for q in model.evaluate([8, 1, 1], water)["charges"]]  # doctest: +SKIP
        [-0.33, 0.16, 0.16]
        """
    @staticmethod
    def from_files(weights: Union[str, PathLike[str]], dftd3: Union[str, PathLike[str]], *, double_precision: bool = False) -> Aimnet2:
        r"""Loads a model from the files ``scripts/export_aimnet2.py`` writes:
        its weights and the shared D3 tables. Nothing is downloaded.

        >>> import oxidane as ox
        >>> ox.Aimnet2.from_files("missing.safetensors", "dftd3.safetensors")
        Traceback (most recent call last):
        ...
        OSError: could not read missing.safetensors: ...
        """
    @staticmethod
    def models() -> List[str]:
        r"""The model names the constructor takes.

        >>> import oxidane as ox
        >>> ox.Aimnet2.models()
        ['aimnet2', 'aimnet2-nse', 'aimnet2-rxn']
        """
    @staticmethod
    def weight_files(name: str) -> List[tuple[str, str, int]]:
        r"""The published files a model needs, as ``(file, sha256, bytes)``: its
        weights, then the D3 tables every model shares.

        >>> import oxidane as ox
        >>> [file for file, _, _ in ox.Aimnet2.weight_files("aimnet2-rxn")]
        ['aimnet2_rxn_0.safetensors', 'dftd3.safetensors']
        """
    @staticmethod
    def weights_url() -> str:
        r"""Where missing weights are downloaded from, unless
        ``$OXIDANE_AIMNET2_URL`` names a mirror.

        >>> import oxidane as ox
        >>> ox.Aimnet2.weights_url().startswith("https://")
        True
        """
    @property
    def species(self) -> List[int]:
        r"""The elements the model was trained on, as atomic numbers.

        >>> import oxidane as ox
        >>> ox.Aimnet2("aimnet2-rxn").species  # doctest: +SKIP
        [1, 6, 7, 8]
        """
    @property
    def has_spin(self) -> bool:
        r"""Whether the model takes a spin multiplicity (``aimnet2-nse``).

        >>> import oxidane as ox
        >>> ox.Aimnet2("aimnet2-nse").has_spin  # doctest: +SKIP
        True
        """
    @property
    def supports_charged_systems(self) -> bool:
        r"""Whether the model accepts a nonzero total charge; ``aimnet2-rxn``
        does not.

        >>> import oxidane as ox
        >>> ox.Aimnet2("aimnet2-rxn").supports_charged_systems  # doctest: +SKIP
        False
        """
    def evaluate(self, numbers: Sequence[int], positions: Sequence[Sequence[float]], charge: float = 0.0, multiplicity: float = 1.0) -> Aimnet2Result:
        r"""Energy, forces and charges at one geometry.

        ``numbers`` are atomic numbers and ``positions`` one ``(x, y, z)`` per
        atom in Å; ``multiplicity`` (2S+1) matters for ``aimnet2-nse`` only.
        Returns a dict: ``energy`` (eV), ``forces`` (eV/Å, one tuple per atom),
        ``charges``, ``spin_charges`` (``None`` unless the model has spin) and
        the ``network_energy``, ``coulomb_energy`` and ``dispersion_energy``
        parts. An element outside :attr:`species`, a charge the model does
        not take or mismatched lengths raise ``ValueError``.

        >>> import oxidane as ox
        >>> model = ox.Aimnet2("aimnet2-nse")  # doctest: +SKIP
        >>> methyl = [(0, 0, 0), (1.08, 0, 0), (-0.54, 0.935, 0), (-0.54, -0.935, 0)]
        >>> round(sum(model.evaluate([6, 1, 1, 1], methyl, multiplicity=2)["spin_charges"]), 3)  # doctest: +SKIP
        1.0
        """
    def evaluate_molecule(self, molecule: PyMolecularGeometry, charge: float = 0.0, multiplicity: float = 1.0) -> Aimnet2Result:
        r""":meth:`evaluate` for the atoms and coordinates of a ``MolecularGeometry``.

        >>> import oxidane as ox
        >>> conformer = ox.Molecule("CCO").embed(seed=1)
        >>> ox.Aimnet2("aimnet2").evaluate_molecule(conformer)["energy"] < 0  # doctest: +SKIP
        True
        """

class CommonSubgraphMatch:
    r"""Atom and bond correspondences between two molecules, as the pairwise
    searches return them, each side in its own molecule's indices.

    >>> import oxidane as ox
    >>> match = ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN"))
    >>> match.num_atoms, match.num_bonds
    (2, 1)
    """
    @property
    def num_atoms(self) -> int:
        r"""The number of matched atoms.

        >>> import oxidane as ox
        >>> ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN")).num_atoms
        2
        """
    @property
    def num_bonds(self) -> int:
        r"""The number of matched bonds.

        >>> import oxidane as ox
        >>> ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN")).num_bonds
        1
        """
    @property
    def atom_mapping(self) -> List[tuple[int, int]]:
        r"""Matched atoms as ``(atom in a, atom in b)`` pairs, ascending.

        >>> import oxidane as ox
        >>> ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN")).atom_mapping
        [(0, 0), (1, 1)]
        """
    @property
    def bond_mapping(self) -> List[tuple[tuple[int, int], tuple[int, int]]]:
        r"""Matched bonds as ``((a1, a2), (b1, b2))`` pairs, ascending.

        >>> import oxidane as ox
        >>> ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN")).bond_mapping
        [((0, 1), (0, 1))]
        """

class CommonSubgraph:
    r"""A common edge subgraph of several molecules, as
    :func:`find_common_edge_subgraph_multi` returns it, in the first molecule's
    indices.

    >>> import oxidane as ox
    >>> common = ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")])
    >>> common.num_atoms, common.num_bonds
    (3, 2)
    """
    @property
    def num_atoms(self) -> int:
        r"""The number of atoms in the common subgraph.

        >>> import oxidane as ox
        >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")]).num_atoms
        3
        """
    @property
    def num_bonds(self) -> int:
        r"""The number of bonds in the common subgraph.

        >>> import oxidane as ox
        >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")]).num_bonds
        2
        """
    @property
    def reference_atoms(self) -> List[int]:
        r"""Atoms of the first molecule in the common subgraph, ascending.

        >>> import oxidane as ox
        >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")]).reference_atoms
        [0, 1, 2]
        """
    @property
    def reference_bonds(self) -> List[tuple[int, int]]:
        r"""Bonds of the first molecule in the common subgraph, as ``(a, b)`` with
        ``a < b``, ascending.

        >>> import oxidane as ox
        >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCCO"), ox.Molecule("CCCN")]).reference_bonds
        [(0, 1), (1, 2)]
        """
    @property
    def heuristic(self) -> bool:
        r"""Always ``True``: the pairwise reduction depends on the input order and is
        not a search for the global maximum.

        >>> import oxidane as ox
        >>> ox.find_common_edge_subgraph_multi([ox.Molecule("CCO"), ox.Molecule("CCN")]).heuristic
        True
        """

class CommonCore:
    r"""A substructure common to every molecule of a search, as
    :func:`find_common_core` returns it, in the first molecule's atom indices.

    >>> import oxidane as ox
    >>> core = ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")])
    >>> core
    CommonCore("[#6]-[#6]", atoms=2, bonds=1, timed_out=False)
    """
    @property
    def reference_atoms(self) -> List[int]:
        r"""Atoms of the first molecule that belong to the core, ascending.

        >>> import oxidane as ox
        >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).reference_atoms
        [0, 1]
        """
    @property
    def reference_bonds(self) -> List[tuple[int, int]]:
        r"""Bonds of the first molecule that belong to the core, as ``(a, b)`` with
        ``a < b``, ascending.

        >>> import oxidane as ox
        >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).reference_bonds
        [(0, 1)]
        """
    @property
    def smarts(self) -> str:
        r"""The core as a SMARTS query that every input molecule matches, written
        depth-first over the first molecule.

        >>> import oxidane as ox
        >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).smarts
        '[#6]-[#6]'
        """
    @property
    def smarts_atoms(self) -> List[int]:
        r"""For each atom of :attr:`smarts`, in SMARTS order, the first molecule's atom
        it stands for.

        >>> import oxidane as ox
        >>> ox.find_common_core([ox.Molecule("OCC"), ox.Molecule("NCC")]).smarts_atoms
        [1, 2]
        """
    @property
    def timed_out(self) -> bool:
        r"""Whether the time budget ran out. A timed-out core is common to all
        molecules, but a larger one may exist.

        >>> import oxidane as ox
        >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).timed_out
        False
        """
    @property
    def num_atoms(self) -> int:
        r"""The number of atoms in the core.

        >>> import oxidane as ox
        >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).num_atoms
        2
        """
    @property
    def num_bonds(self) -> int:
        r"""The number of bonds in the core.

        >>> import oxidane as ox
        >>> ox.find_common_core([ox.Molecule("CCO"), ox.Molecule("CCN")]).num_bonds
        1
        """

def find_common_core(molecules: Sequence[Union[PyMolecule, str]], *, atoms: Literal["elements", "exact"] = "elements",
                     bonds: Literal["order", "aromatic_as_single", "any"] = "order", ring_matches_ring_only: bool = False,
                     complete_rings_only: bool = False, connected: bool = True,
                     timeout: Optional[float] = None) -> Optional[CommonCore]:
    r"""The largest substructure shared by every molecule, in the first molecule's
    atom indices, or ``None`` when no bond is shared.

    ``molecules`` is a sequence of :class:`Molecule` (parse SMILES with
    ``ox.Molecule(smiles)`` first). The search is exact: unless
    ``core.timed_out`` is set, no larger core exists, and its size does not
    depend on the order of the molecules.

    ``atoms`` is ``"elements"`` (element only) or ``"exact"`` (also charge,
    aromaticity, isotope and stereo). ``bonds`` is ``"order"``,
    ``"aromatic_as_single"`` (aromatic and single bonds match) or ``"any"``.
    ``ring_matches_ring_only`` keeps ring atoms and bonds apart from chain ones,
    ``complete_rings_only`` drops rings that are only partly shared, and
    ``connected`` (default ``True``) asks for one piece. With the two ring
    options and ``bonds="aromatic_as_single"`` this is what RDKit's FMCS
    computes with ``ringMatchesRingOnly`` and ``completeRingsOnly``.

    ``timeout`` is one budget in seconds for the whole search. When it runs out,
    the best core found so far comes back with ``timed_out`` set; it is common
    to all molecules but may be smaller than the maximum.

    >>> import oxidane as ox
    >>> series = [ox.Molecule(s) for s in ["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1"]]
    >>> core = ox.find_common_core(series, bonds="aromatic_as_single", timeout=10)
    >>> core.num_atoms, core.num_bonds, core.timed_out
    (11, 11, False)
    >>> all(m.contains(core.smarts) for m in series)
    True
    """
def find_maximum_common_edge_subgraph(a: Union[PyMolecule, str], b: Union[PyMolecule, str], *, timeout: Optional[float] = None) -> Optional[CommonSubgraphMatch]:
    r"""The maximum common edge subgraph of two molecules: the most bonds that map
    onto each other with matching elements and bond orders.

    Heavy atoms only. Returns a :class:`CommonSubgraphMatch` with atom and bond
    correspondences in each molecule's own indices, or ``None`` when no bond is
    shared. ``timeout`` is in seconds; when it expires ``TimeoutError`` is
    raised. For a core over many molecules, or with ring rules, use
    :func:`find_common_core`.

    >>> import oxidane as ox
    >>> match = ox.find_maximum_common_edge_subgraph(ox.Molecule("CCO"), ox.Molecule("CCN"))
    >>> match.num_bonds, match.atom_mapping
    (1, [(0, 0), (1, 1)])
    """
def find_maximum_common_induced_subgraph(a: Union[PyMolecule, str], b: Union[PyMolecule, str], *, timeout: Optional[float] = None) -> Optional[CommonSubgraphMatch]:
    r"""The maximum common induced subgraph of two molecules: the most atoms whose
    bonds among themselves agree exactly in both molecules.

    Heavy atoms only, and only atoms that keep at least one matched bond are
    reported. Returns a :class:`CommonSubgraphMatch` or ``None`` when no bond is
    shared. ``timeout`` is in seconds; when it expires ``TimeoutError`` is
    raised.

    >>> import oxidane as ox
    >>> match = ox.find_maximum_common_induced_subgraph(ox.Molecule("C1CC1"), ox.Molecule("CC(C)C"))
    >>> match.num_atoms, match.num_bonds
    (2, 1)
    """
def find_common_edge_subgraph_multi(molecules: Sequence[Union[PyMolecule, str]], *, timeout: Optional[float] = None) -> Optional[CommonSubgraph]:
    r"""A common edge subgraph of two or more molecules, found by reducing them
    pairwise against the first.

    Fast but heuristic: the result depends on the order of ``molecules`` and
    need not be the largest. For an exact answer use :func:`find_common_core`.
    Returns a :class:`CommonSubgraph` in the first molecule's indices, or
    ``None``. ``timeout`` is one budget in seconds for all pairs; expiry raises
    ``TimeoutError``.

    >>> import oxidane as ox
    >>> common = ox.find_common_edge_subgraph_multi([ox.Molecule(s) for s in ["CCCO", "CCCN", "CCCS"]])
    >>> common.reference_bonds
    [(0, 1), (1, 2)]
    """

class MolParser:
    r"""A reader for 3D structure files: SDF and multi-frame XYZ.

    >>> import oxidane as ox, os, tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
    >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    >>> [m.to_smiles() for m in ox.MolParser().parse_file(path)]
    ['O']
    """
    def __init__(self) -> None:
        r"""A reader for 3D structure files: SDF and multi-frame XYZ.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> [m.to_smiles() for m in ox.MolParser().parse_file(path)]
        ['O']
        """
    def parse_file(self, file_path: Union[str, PathLike[str]]) -> List[PyMolecularGeometry]:
        r"""Read every structure of an SDF or XYZ file as a list of
        :class:`MolecularGeometry`.

        XYZ files may hold several counted frames; bonds are inferred from the
        coordinates. I/O errors raise ``OSError`` and malformed input
        ``ValueError``. Other Python threads keep running while the file is read.

        >>> import oxidane as ox, os, tempfile
        >>> path = os.path.join(tempfile.mkdtemp(), "water.xyz")
        >>> _ = open(path, "w").write("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
        >>> water = ox.MolParser().parse_file(path)[0]
        >>> water.to_graph().molecular_formula()
        'H2O'
        """

class ReactionRecord:
    r"""A recorded reaction: reactants, agents and products, each a
    :class:`Molecule` whose atom classes hold the atom map, as reaction
    databases store it. Read from a reaction SMILES with
    :meth:`from_smiles` or from an MDL RXN file with :meth:`from_rxn`. A record
    is not a transformation; to apply one, see :class:`ReactionSmarts`. To
    draw it, ``ox.Reaction(record.reactants, record.products)``.

    >>> import oxidane as ox
    >>> r = ox.ReactionRecord.from_smiles("[CH3:1][OH:2].[Na+:3]>>[CH3:1][O-:2].[Na+:3]")
    >>> len(r.reactants), len(r.agents), len(r.products)
    (2, 0, 2)
    >>> r.atom_map()
    [((0, 0), (0, 0)), ((0, 1), (0, 1)), ((1, 0), (1, 0))]
    """
    @staticmethod
    def from_smiles(smiles: str) -> ReactionRecord:
        r"""Read a reaction SMILES, ``reactants>agents>products``; each component
        of a side is one participant. Text after the first space, such as a
        CXSMILES extension, is ignored.

        >>> import oxidane as ox
        >>> ox.ReactionRecord.from_smiles("CCO>[Cu]>CC=O").to_smiles()
        'CCO>[Cu]>CC=O'
        """
    @staticmethod
    def from_rxn(rxn: str) -> ReactionRecord:
        r"""Read an MDL RXN file (V2000) given as a string: one MOL block for each
        reactant, product and agent. Implicit hydrogens are added, and the
        atom-atom mapping column becomes the atom classes, as in
        :meth:`Molecule.from_molblock`.

        >>> import oxidane as ox
        >>> mol = "\n\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    0.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  1  0  0\nM  END\n"
        >>> r = ox.ReactionRecord.from_rxn("$RXN\n\n\n\n  1  1\n$MOL\n" + mol + "$MOL\n" + mol)
        >>> r.to_smiles(atom_classes=True)
        '[OH2:1]>>[OH2:1]'
        """
    @property
    def reactants(self) -> List[PyMolecule]:
        r"""The reactants, in the order written.

        >>> import oxidane as ox
        >>> [m.to_smiles() for m in ox.ReactionRecord.from_smiles("C.O>>CO").reactants]
        ['C', 'O']
        """
    @property
    def agents(self) -> List[PyMolecule]:
        r"""The agents written between the two ``>``: solvents, catalysts, reagents.

        >>> import oxidane as ox
        >>> [m.to_smiles() for m in ox.ReactionRecord.from_smiles("CCO>[Cu]>CC=O").agents]
        ['[Cu]']
        """
    @property
    def products(self) -> List[PyMolecule]:
        r"""The products, in the order written.

        >>> import oxidane as ox
        >>> [m.to_smiles() for m in ox.ReactionRecord.from_smiles("C.O>>CO").products]
        ['CO']
        """
    def to_smiles(self, *, atom_classes: bool = False) -> str:
        r"""The reaction SMILES in the order held; ``atom_classes=True`` writes the
        atom map.

        >>> import oxidane as ox
        >>> ox.ReactionRecord.from_smiles("[CH3:1][OH:2]>>[CH2:1]=[O:2]").to_smiles()
        'CO>>C=O'
        """
    def to_canonical_smiles(self, *, atom_classes: bool = False) -> str:
        r"""The canonical reaction SMILES: each participant canonical and each side
        sorted. With ``atom_classes=True`` the map is written, and atoms the
        graph cannot tell apart are placed by it, so every writing of one mapped
        reaction gives one string. Map numbers are kept as written.

        >>> import oxidane as ox
        >>> a = ox.ReactionRecord.from_smiles("O.C>>CO").to_canonical_smiles()
        >>> a == ox.ReactionRecord.from_smiles("C.O>>OC").to_canonical_smiles()
        True
        """
    def atom_map(self) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        r"""The atom map as ``((reactant, atom), (product, atom))`` pairs, one for
        each class found once on each side, in order of the class.

        >>> import oxidane as ox
        >>> ox.ReactionRecord.from_smiles("[CH3:1][OH:2]>>[OH:2][CH3:1]").atom_map()
        [((0, 0), (0, 1)), ((0, 1), (0, 0))]
        """

class ReactionSmarts:
    r"""A reaction template written as reaction SMARTS (``reactants>>products``).

    Mapped atoms carry their bonds, charges and elements from one side to the
    other, and hydrogens are recomputed where the template changes something.
    Every template atom needs its own map number. Invalid templates raise
    ``ValueError``.

    >>> import oxidane as ox
    >>> deprotonate = ox.ReactionSmarts("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]")
    >>> [p.to_canonical_smiles() for p in deprotonate.apply(ox.Molecule("CC(=O)O"))]
    ['O=C([O-])C']
    """
    def __init__(self, smarts: str) -> None:
        r"""A reaction template written as reaction SMARTS (``reactants>>products``).

        Mapped atoms carry their bonds, charges and elements from one side to the
        other, and hydrogens are recomputed where the template changes something.
        Every template atom needs its own map number. Invalid templates raise
        ``ValueError``.

        >>> import oxidane as ox
        >>> deprotonate = ox.ReactionSmarts("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]")
        >>> [p.to_canonical_smiles() for p in deprotonate.apply(ox.Molecule("CC(=O)O"))]
        ['O=C([O-])C']
        """
    @property
    def smarts(self) -> str:
        r"""The template as it was written.

        >>> import oxidane as ox
        >>> ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]").smarts
        '[C:1][OH:2]>>[C:1][O-:2]'
        """
    def apply(self, molecule: Union[PyMolecule, str]) -> List[PyMolecule]:
        r"""Apply a one-reactant template to a molecule; one product molecule per
        match.

        >>> import oxidane as ox
        >>> rxn = ox.ReactionSmarts("[C:1](=[O:2])[OH:3]>>[C:1](=[O:2])[O-:3]")
        >>> [p.to_canonical_smiles() for p in rxn.apply(ox.Molecule("CC(=O)O"))]
        ['O=C([O-])C']
        """
    def apply_to(self, reactants: Sequence[Union[PyMolecule, str]]) -> List[PyMolecule]:
        r"""Apply the template to one molecule per reactant template, in order.

        Each result holds the whole rewritten graph, so disconnected products come
        back as components of one molecule.

        >>> import oxidane as ox
        >>> coupling = ox.ReactionSmarts("[C:1](=[O:2])[O;H1:3].[N;H2:4]>>[C:1](=[O:2])[N:4].[O:3]")
        >>> [p.to_canonical_smiles() for p in coupling.apply_to([ox.Molecule("c1ccccc1C(=O)O"), ox.Molecule("CN")])]
        ['O.O=C(NC)c1ccccc1']
        """
    def to_svg(
        self,
        *,
        reactants: Optional[Sequence[PyMolecule]] = None,
        style: Literal["scheme", "its", "smarts"] = "scheme",
        width: Optional[int] = None,
        height: Optional[int] = None,
        atom_maps: Optional[bool] = None,
        highlight: bool = True,
        bond_labels: bool = False,
        legend: Optional[bool] = None,
        cleanup: bool = False,
        title: Optional[str] = None,
    ) -> str:
        r"""The reaction template (or every concrete outcome when ``reactants`` are
        given) as SVG text.

        ``style`` selects the depiction:
        - ``"scheme"`` (default): structural ``L → R`` reaction scheme with
          reaction-center highlights;
        - ``"its"``: unified Imaginary Transition State (condensed reaction)
          graph showing formed, broken, and order-changed bonds;
        - ``"smarts"``: raw reactant/product SMARTS text.

        >>> import oxidane as ox
        >>> ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]").to_svg().startswith("<svg")
        True
        >>> ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]").to_svg(style="its").startswith("<svg")
        True
        """
    def plot(
        self,
        *,
        reactants: Optional[Sequence[PyMolecule]] = None,
        style: Literal["scheme", "its", "smarts"] = "scheme",
        width: Optional[int] = None,
        height: Optional[int] = None,
        atom_maps: Optional[bool] = None,
        highlight: bool = True,
        bond_labels: bool = False,
        legend: Optional[bool] = None,
        cleanup: bool = False,
        title: Optional[str] = None,
    ) -> None:
        r"""Show the template (or concrete outcomes when ``reactants`` are given) in
        a Jupyter notebook. Returns ``None``.

        >>> import oxidane as ox
        >>> ox.ReactionSmarts("[C:1][OH:2]>>[C:1][O-:2]").plot()  # doctest: +SKIP
        """
    def _repr_svg_(self) -> str: ...

# A missing entry (None, NaN, pandas.NA) gives None; whitespace around a SMILES is ignored.
@overload
def canonical_smiles(smiles: str, *, threads: Optional[int] = None,
                     errors: Literal["keep", "raise"] = "keep",
                     check_valence: bool = False) -> str:
    r"""Canonical SMILES for one SMILES or a whole sequence of them.

    Atom order and Kekulé structure no longer matter: every way of writing a
    molecule gives the same string. Components of a dotted SMILES are
    canonicalized separately and sorted. A sequence (list, tuple, pandas Series)
    is processed on every core with the GIL released and comes back as a list in
    input order; ``threads`` caps the number of cores.

    A SMILES that does not parse is handled as ``errors`` says: ``"keep"``
    returns it unchanged and warns on stderr, ``"none"`` returns ``None``,
    ``"raise"`` raises ``ValueError``. A missing entry (``None``, ``NaN``,
    ``pandas.NA``) always gives ``None``. ``check_valence=True`` treats an atom
    bonded past its element's valences as unreadable.

    >>> import oxidane as ox
    >>> ox.canonical_smiles("C(O)C")
    'OCC'
    >>> ox.canonical_smiles(["OCC", "C(O)C", None])
    ['OCC', 'OCC', None]
    """
@overload
def canonical_smiles(smiles: str, *, threads: Optional[int] = None,
                     errors: Literal["none"],
                     check_valence: bool = False) -> Optional[str]:
    r"""Canonical SMILES for one SMILES or a whole sequence of them.

    Atom order and Kekulé structure no longer matter: every way of writing a
    molecule gives the same string. Components of a dotted SMILES are
    canonicalized separately and sorted. A sequence (list, tuple, pandas Series)
    is processed on every core with the GIL released and comes back as a list in
    input order; ``threads`` caps the number of cores.

    A SMILES that does not parse is handled as ``errors`` says: ``"keep"``
    returns it unchanged and warns on stderr, ``"none"`` returns ``None``,
    ``"raise"`` raises ``ValueError``. A missing entry (``None``, ``NaN``,
    ``pandas.NA``) always gives ``None``. ``check_valence=True`` treats an atom
    bonded past its element's valences as unreadable.

    >>> import oxidane as ox
    >>> ox.canonical_smiles("C(O)C")
    'OCC'
    >>> ox.canonical_smiles(["OCC", "C(O)C", None])
    ['OCC', 'OCC', None]
    """
@overload
def canonical_smiles(smiles: None, *, threads: Optional[int] = None,
                     errors: Literal["keep", "none", "raise"] = "keep",
                     check_valence: bool = False) -> None:
    r"""Canonical SMILES for one SMILES or a whole sequence of them.

    Atom order and Kekulé structure no longer matter: every way of writing a
    molecule gives the same string. Components of a dotted SMILES are
    canonicalized separately and sorted. A sequence (list, tuple, pandas Series)
    is processed on every core with the GIL released and comes back as a list in
    input order; ``threads`` caps the number of cores.

    A SMILES that does not parse is handled as ``errors`` says: ``"keep"``
    returns it unchanged and warns on stderr, ``"none"`` returns ``None``,
    ``"raise"`` raises ``ValueError``. A missing entry (``None``, ``NaN``,
    ``pandas.NA``) always gives ``None``. ``check_valence=True`` treats an atom
    bonded past its element's valences as unreadable.

    >>> import oxidane as ox
    >>> ox.canonical_smiles("C(O)C")
    'OCC'
    >>> ox.canonical_smiles(["OCC", "C(O)C", None])
    ['OCC', 'OCC', None]
    """
@overload
def canonical_smiles(smiles: Iterable[Optional[str]], *, threads: Optional[int] = None,
                     errors: Literal["keep", "none", "raise"] = "keep",
                     check_valence: bool = False) -> List[Optional[str]]:
    r"""Canonical SMILES for one SMILES or a whole sequence of them.

    Atom order and Kekulé structure no longer matter: every way of writing a
    molecule gives the same string. Components of a dotted SMILES are
    canonicalized separately and sorted. A sequence (list, tuple, pandas Series)
    is processed on every core with the GIL released and comes back as a list in
    input order; ``threads`` caps the number of cores.

    A SMILES that does not parse is handled as ``errors`` says: ``"keep"``
    returns it unchanged and warns on stderr, ``"none"`` returns ``None``,
    ``"raise"`` raises ``ValueError``. A missing entry (``None``, ``NaN``,
    ``pandas.NA``) always gives ``None``. ``check_valence=True`` treats an atom
    bonded past its element's valences as unreadable.

    >>> import oxidane as ox
    >>> ox.canonical_smiles("C(O)C")
    'OCC'
    >>> ox.canonical_smiles(["OCC", "C(O)C", None])
    ['OCC', 'OCC', None]
    """

@overload
def tautomer_key(smiles: str, *, carbon_endpoints: bool = False,
                 ionizable_endpoints: bool = True,
                 charge_reduced: bool = False, threads: Optional[int] = None,
                 errors: Literal["keep", "raise"] = "keep",
                 check_valence: bool = False) -> str:
    r"""A key every tautomer of a molecule shares, for one SMILES or a sequence.

    The key erases where mobile protons and the bond orders between them sit,
    so 2-pyridone and 2-hydroxypyridine get the same key. It is an opaque,
    versioned string for grouping and joining, not a SMILES. Compare keys only
    when both came from the same options and oxidane version.

    For densely charged structures with a double bond between two positively
    charged atoms, such as ``[S-][P+]=1[SeH+][P+]=1[O-]``, the key can depend on
    the atom order. No record of PubChem is known to be affected.

    ``carbon_endpoints=True`` also moves protons on and off carbon (keto-enol).
    ``ionizable_endpoints`` (default ``True``) lets charged endpoints exchange
    protons; ``charge_reduced=True`` additionally merges forms that differ only
    by a proton gained or lost. Sequences, ``threads``, ``errors`` and
    ``check_valence`` work as in :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> a, b = ox.tautomer_key(["O=c1[nH]cccc1", "Oc1ncccc1"])
    >>> a == b
    True
    """
@overload
def tautomer_key(smiles: str, *, carbon_endpoints: bool = False,
                 ionizable_endpoints: bool = True,
                 charge_reduced: bool = False, threads: Optional[int] = None,
                 errors: Literal["none"],
                 check_valence: bool = False) -> Optional[str]:
    r"""A key every tautomer of a molecule shares, for one SMILES or a sequence.

    The key erases where mobile protons and the bond orders between them sit,
    so 2-pyridone and 2-hydroxypyridine get the same key. It is an opaque,
    versioned string for grouping and joining, not a SMILES. Compare keys only
    when both came from the same options and oxidane version.

    For densely charged structures with a double bond between two positively
    charged atoms, such as ``[S-][P+]=1[SeH+][P+]=1[O-]``, the key can depend on
    the atom order. No record of PubChem is known to be affected.

    ``carbon_endpoints=True`` also moves protons on and off carbon (keto-enol).
    ``ionizable_endpoints`` (default ``True``) lets charged endpoints exchange
    protons; ``charge_reduced=True`` additionally merges forms that differ only
    by a proton gained or lost. Sequences, ``threads``, ``errors`` and
    ``check_valence`` work as in :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> a, b = ox.tautomer_key(["O=c1[nH]cccc1", "Oc1ncccc1"])
    >>> a == b
    True
    """
@overload
def tautomer_key(smiles: None, *, carbon_endpoints: bool = False,
                 ionizable_endpoints: bool = True,
                 charge_reduced: bool = False, threads: Optional[int] = None,
                 errors: Literal["keep", "none", "raise"] = "keep",
                 check_valence: bool = False) -> None:
    r"""A key every tautomer of a molecule shares, for one SMILES or a sequence.

    The key erases where mobile protons and the bond orders between them sit,
    so 2-pyridone and 2-hydroxypyridine get the same key. It is an opaque,
    versioned string for grouping and joining, not a SMILES. Compare keys only
    when both came from the same options and oxidane version.

    For densely charged structures with a double bond between two positively
    charged atoms, such as ``[S-][P+]=1[SeH+][P+]=1[O-]``, the key can depend on
    the atom order. No record of PubChem is known to be affected.

    ``carbon_endpoints=True`` also moves protons on and off carbon (keto-enol).
    ``ionizable_endpoints`` (default ``True``) lets charged endpoints exchange
    protons; ``charge_reduced=True`` additionally merges forms that differ only
    by a proton gained or lost. Sequences, ``threads``, ``errors`` and
    ``check_valence`` work as in :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> a, b = ox.tautomer_key(["O=c1[nH]cccc1", "Oc1ncccc1"])
    >>> a == b
    True
    """
@overload
def tautomer_key(smiles: Iterable[Optional[str]], *, carbon_endpoints: bool = False,
                 ionizable_endpoints: bool = True,
                 charge_reduced: bool = False, threads: Optional[int] = None,
                 errors: Literal["keep", "none", "raise"] = "keep",
                 check_valence: bool = False) -> List[Optional[str]]:
    r"""A key every tautomer of a molecule shares, for one SMILES or a sequence.

    The key erases where mobile protons and the bond orders between them sit,
    so 2-pyridone and 2-hydroxypyridine get the same key. It is an opaque,
    versioned string for grouping and joining, not a SMILES. Compare keys only
    when both came from the same options and oxidane version.

    For densely charged structures with a double bond between two positively
    charged atoms, such as ``[S-][P+]=1[SeH+][P+]=1[O-]``, the key can depend on
    the atom order. No record of PubChem is known to be affected.

    ``carbon_endpoints=True`` also moves protons on and off carbon (keto-enol).
    ``ionizable_endpoints`` (default ``True``) lets charged endpoints exchange
    protons; ``charge_reduced=True`` additionally merges forms that differ only
    by a proton gained or lost. Sequences, ``threads``, ``errors`` and
    ``check_valence`` work as in :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> a, b = ox.tautomer_key(["O=c1[nH]cccc1", "Oc1ncccc1"])
    >>> a == b
    True
    """

@overload
def canonical_tautomer(smiles: str, *, carbon_endpoints: bool = False,
                       ionizable_endpoints: bool = False, threads: Optional[int] = None,
                       errors: Literal["keep", "raise"] = "keep",
                       check_valence: bool = False) -> str:
    r"""The canonical SMILES of the one tautomer that every tautomer of the input
    normalizes to, for one SMILES or a sequence.

    Unlike :func:`tautomer_key` the result is a valid SMILES, so it can be
    parsed, drawn and stored as the record's structure. It is a fixed
    representative, not a prediction of the dominant tautomer in solution.
    Options, sequences, ``threads``, ``errors`` and ``check_valence`` work as in
    :func:`tautomer_key` and :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> ox.canonical_tautomer("Oc1ccccn1")
    'O=c1[nH]cccc1'
    >>> ox.canonical_tautomer(["Oc1ccccn1", "O=c1[nH]cccc1"])
    ['O=c1[nH]cccc1', 'O=c1[nH]cccc1']
    """
@overload
def canonical_tautomer(smiles: str, *, carbon_endpoints: bool = False,
                       ionizable_endpoints: bool = False, threads: Optional[int] = None,
                       errors: Literal["none"],
                       check_valence: bool = False) -> Optional[str]:
    r"""The canonical SMILES of the one tautomer that every tautomer of the input
    normalizes to, for one SMILES or a sequence.

    Unlike :func:`tautomer_key` the result is a valid SMILES, so it can be
    parsed, drawn and stored as the record's structure. It is a fixed
    representative, not a prediction of the dominant tautomer in solution.
    Options, sequences, ``threads``, ``errors`` and ``check_valence`` work as in
    :func:`tautomer_key` and :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> ox.canonical_tautomer("Oc1ccccn1")
    'O=c1[nH]cccc1'
    >>> ox.canonical_tautomer(["Oc1ccccn1", "O=c1[nH]cccc1"])
    ['O=c1[nH]cccc1', 'O=c1[nH]cccc1']
    """
@overload
def canonical_tautomer(smiles: None, *, carbon_endpoints: bool = False,
                       ionizable_endpoints: bool = False, threads: Optional[int] = None,
                       errors: Literal["keep", "none", "raise"] = "keep",
                       check_valence: bool = False) -> None:
    r"""The canonical SMILES of the one tautomer that every tautomer of the input
    normalizes to, for one SMILES or a sequence.

    Unlike :func:`tautomer_key` the result is a valid SMILES, so it can be
    parsed, drawn and stored as the record's structure. It is a fixed
    representative, not a prediction of the dominant tautomer in solution.
    Options, sequences, ``threads``, ``errors`` and ``check_valence`` work as in
    :func:`tautomer_key` and :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> ox.canonical_tautomer("Oc1ccccn1")
    'O=c1[nH]cccc1'
    >>> ox.canonical_tautomer(["Oc1ccccn1", "O=c1[nH]cccc1"])
    ['O=c1[nH]cccc1', 'O=c1[nH]cccc1']
    """
@overload
def canonical_tautomer(smiles: Iterable[Optional[str]], *, carbon_endpoints: bool = False,
                       ionizable_endpoints: bool = False, threads: Optional[int] = None,
                       errors: Literal["keep", "none", "raise"] = "keep",
                       check_valence: bool = False) -> List[Optional[str]]:
    r"""The canonical SMILES of the one tautomer that every tautomer of the input
    normalizes to, for one SMILES or a sequence.

    Unlike :func:`tautomer_key` the result is a valid SMILES, so it can be
    parsed, drawn and stored as the record's structure. It is a fixed
    representative, not a prediction of the dominant tautomer in solution.
    Options, sequences, ``threads``, ``errors`` and ``check_valence`` work as in
    :func:`tautomer_key` and :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> ox.canonical_tautomer("Oc1ccccn1")
    'O=c1[nH]cccc1'
    >>> ox.canonical_tautomer(["Oc1ccccn1", "O=c1[nH]cccc1"])
    ['O=c1[nH]cccc1', 'O=c1[nH]cccc1']
    """

@overload
def parent_compound(smiles: str, *, disconnect_metals: bool = True,
                    neutralize: bool = True, strip_salts: bool = True,
                    tautomer: bool = True,
                    threads: Optional[int] = None,
                    errors: Literal["keep", "raise"] = "keep",
                    check_valence: bool = False) -> str:
    r"""The parent compound M that a spectral library records, as canonical SMILES.

    Bonds from alkali and alkaline-earth metals to heteroatoms are broken
    (``disconnect_metals``), each component becomes its canonical tautomer,
    protons move until the net charge is as close to zero as the fixed charges
    allow (``neutralize``), and known counterions are dropped
    (``strip_salts``). Two unrelated organic components are both kept.
    ``tautomer=False`` keeps each component in the tautomer it was drawn as,
    for a database that standardizes charges and tautomers as separate steps.
    Sequences, ``threads``, ``errors`` and ``check_valence`` work as in
    :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> ox.parent_compound("CC(C)NCC(O)COc1cccc2ccccc12.Cl")
    'OC(COc1cccc2ccccc12)CNC(C)C'
    >>> ox.parent_compound(["CC(=O)O[Na]", "CC[NH3+].[Cl-]"])
    ['OC(=O)C', 'NCC']
    >>> ox.parent_compound("Oc1ccccn1.Cl", tautomer=False)
    'Oc1ncccc1'
    """
@overload
def parent_compound(smiles: str, *, disconnect_metals: bool = True,
                    neutralize: bool = True, strip_salts: bool = True,
                    tautomer: bool = True,
                    threads: Optional[int] = None,
                    errors: Literal["none"],
                    check_valence: bool = False) -> Optional[str]:
    r"""The parent compound M that a spectral library records, as canonical SMILES.

    Bonds from alkali and alkaline-earth metals to heteroatoms are broken
    (``disconnect_metals``), each component becomes its canonical tautomer,
    protons move until the net charge is as close to zero as the fixed charges
    allow (``neutralize``), and known counterions are dropped
    (``strip_salts``). Two unrelated organic components are both kept.
    ``tautomer=False`` keeps each component in the tautomer it was drawn as,
    for a database that standardizes charges and tautomers as separate steps.
    Sequences, ``threads``, ``errors`` and ``check_valence`` work as in
    :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> ox.parent_compound("CC(C)NCC(O)COc1cccc2ccccc12.Cl")
    'OC(COc1cccc2ccccc12)CNC(C)C'
    >>> ox.parent_compound(["CC(=O)O[Na]", "CC[NH3+].[Cl-]"])
    ['OC(=O)C', 'NCC']
    >>> ox.parent_compound("Oc1ccccn1.Cl", tautomer=False)
    'Oc1ncccc1'
    """
@overload
def parent_compound(smiles: None, *, disconnect_metals: bool = True,
                    neutralize: bool = True, strip_salts: bool = True,
                    tautomer: bool = True,
                    threads: Optional[int] = None,
                    errors: Literal["keep", "none", "raise"] = "keep",
                    check_valence: bool = False) -> None:
    r"""The parent compound M that a spectral library records, as canonical SMILES.

    Bonds from alkali and alkaline-earth metals to heteroatoms are broken
    (``disconnect_metals``), each component becomes its canonical tautomer,
    protons move until the net charge is as close to zero as the fixed charges
    allow (``neutralize``), and known counterions are dropped
    (``strip_salts``). Two unrelated organic components are both kept.
    ``tautomer=False`` keeps each component in the tautomer it was drawn as,
    for a database that standardizes charges and tautomers as separate steps.
    Sequences, ``threads``, ``errors`` and ``check_valence`` work as in
    :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> ox.parent_compound("CC(C)NCC(O)COc1cccc2ccccc12.Cl")
    'OC(COc1cccc2ccccc12)CNC(C)C'
    >>> ox.parent_compound(["CC(=O)O[Na]", "CC[NH3+].[Cl-]"])
    ['OC(=O)C', 'NCC']
    >>> ox.parent_compound("Oc1ccccn1.Cl", tautomer=False)
    'Oc1ncccc1'
    """
@overload
def parent_compound(smiles: Iterable[Optional[str]], *, disconnect_metals: bool = True,
                    neutralize: bool = True, strip_salts: bool = True,
                    tautomer: bool = True,
                    threads: Optional[int] = None,
                    errors: Literal["keep", "none", "raise"] = "keep",
                    check_valence: bool = False) -> List[Optional[str]]:
    r"""The parent compound M that a spectral library records, as canonical SMILES.

    Bonds from alkali and alkaline-earth metals to heteroatoms are broken
    (``disconnect_metals``), each component becomes its canonical tautomer,
    protons move until the net charge is as close to zero as the fixed charges
    allow (``neutralize``), and known counterions are dropped
    (``strip_salts``). Two unrelated organic components are both kept.
    ``tautomer=False`` keeps each component in the tautomer it was drawn as,
    for a database that standardizes charges and tautomers as separate steps.
    Sequences, ``threads``, ``errors`` and ``check_valence`` work as in
    :func:`canonical_smiles`.

    >>> import oxidane as ox
    >>> ox.parent_compound("CC(C)NCC(O)COc1cccc2ccccc12.Cl")
    'OC(COc1cccc2ccccc12)CNC(C)C'
    >>> ox.parent_compound(["CC(=O)O[Na]", "CC[NH3+].[Cl-]"])
    ['OC(=O)C', 'NCC']
    >>> ox.parent_compound("Oc1ccccn1.Cl", tautomer=False)
    'Oc1ncccc1'
    """

# Isomer generation (port of surge 2.0; Apache-2.0). A count is an exact int or
# a (low, high) pair with high None for no limit. threads: 1 runs on one
# core (the default), 0 on all; the output is identical either way.
_Count = Union[int, tuple[int, Optional[int]]]
# aromatic_dedup: True or "carbon" is surge -R (carbon rings only); "perceived"
# merges Kekulé structures oxidane canonicalizes alike (its aromaticity model).
_Aromatic = Union[bool, Literal["carbon", "perceived"], None]

def generate_isomers(formula: str, *, format: Literal["smiles", "sdf", "alphabetic"] = "smiles",
                     limit: Optional[int] = None, edges: Optional[_Count] = None,
                     three_cycles: Optional[_Count] = None, four_cycles: Optional[_Count] = None,
                     five_cycles: Optional[_Count] = None, six_cycles: Optional[_Count] = None,
                     carbon_six_rings: Optional[_Count] = None, max_degree: int = 4,
                     max_coordination: int = 4, no_triple_bonds: bool = False,
                     even_cycles_only: bool = False, planar: bool = False, forbidden: Sequence[int] = (),
                     aromatic_dedup: _Aromatic = None, elements: Sequence[str] = (),
                     threads: int = 1) -> List[str]:
    r"""Every constitutional isomer of a molecular formula, written as the surge
    2.0 structure generator writes it.

    ``formula`` uses surge's syntax: ``C6H6``, with ``Nx``, ``Px``, ``Sx``,
    ``Sy`` for higher valences and ``elements`` for surge ``-E`` definitions.
    ``format`` is ``"smiles"``, ``"sdf"`` or ``"alphabetic"``; ``limit`` stops
    after that many isomers. Ring counts (``three_cycles`` to ``six_cycles``,
    ``carbon_six_rings``) and ``edges`` take an exact count or a
    ``(low, high)`` pair with ``high=None`` for no limit. ``forbidden`` lists
    surge's ``-B`` substructure sets; ``aromatic_dedup`` is ``True`` or
    ``"carbon"`` for surge's ``-R``, or ``"perceived"`` for oxidane's own
    aromaticity. ``threads=0`` uses every core; the output is the same on any
    number of threads. Counts grow steeply with size, so call
    :func:`count_isomers` first. Invalid formulas raise ``ValueError``.

    >>> import oxidane as ox
    >>> ox.generate_isomers("C4H6", limit=3)
    ['C=C=CC', 'C=CC=C', 'C#CCC']
    """
def count_isomers(formula: str, *, edges: Optional[_Count] = None,
                  three_cycles: Optional[_Count] = None, four_cycles: Optional[_Count] = None,
                  five_cycles: Optional[_Count] = None, six_cycles: Optional[_Count] = None,
                  carbon_six_rings: Optional[_Count] = None, max_degree: int = 4,
                  max_coordination: int = 4, no_triple_bonds: bool = False,
                  even_cycles_only: bool = False, planar: bool = False, forbidden: Sequence[int] = (),
                  aromatic_dedup: _Aromatic = None, elements: Sequence[str] = (),
                  threads: int = 1) -> int:
    r"""The number of constitutional isomers :func:`generate_isomers` would return,
    without building them.

    Takes the same formula and restriction arguments as
    :func:`generate_isomers`.

    >>> import oxidane as ox
    >>> ox.count_isomers("C6H6")
    217
    >>> ox.count_isomers("C6H6", three_cycles=0, no_triple_bonds=True)
    40
    """

class Descriptors(TypedDict):
    molecular_weight: float
    crippen_log_p: float
    tpsa: float
    num_h_donors: int
    num_h_acceptors: int
    rotatable_bond_count: int
    ring_count: int
    num_heavy_atoms: int
    fraction_csp3: float
    formal_charge: int

# A missing entry (None, NaN, pandas.NA) gives None, as does an unreadable SMILES with errors="none".
@overload
def morgan_fingerprint(smiles: str, *, radius: int = 2, n_bits: int = 2048, threads: Optional[int] = None,
                       errors: Literal["none", "raise"] = "none", check_valence: bool = False) -> Optional[bytes]:
    r"""Morgan (ECFP-style) fingerprints for one SMILES or a sequence, as packed
    bytes.

    ``radius=2`` corresponds to ECFP4 and ``radius=3`` to ECFP6; the
    identifiers are folded onto ``n_bits`` bits. Each fingerprint is a
    ``bytes`` of ``ceil(n_bits / 8)`` bytes, bit *i* in bit ``i % 8`` of byte
    ``i // 8``, so ``numpy.unpackbits(numpy.frombuffer(fp, numpy.uint8),
    bitorder="little")`` gives the bit vector. The bits are oxidane's own:
    compare fingerprints only with fingerprints from oxidane, the same radius
    and length, and the same version, not with RDKit's.

    A sequence is processed on every core with the GIL released; ``threads``
    caps the number of cores. An unreadable SMILES gives ``None`` with
    ``errors="none"`` (the default) or raises ``ValueError`` with
    ``errors="raise"``; missing entries give ``None``.

    >>> import oxidane as ox
    >>> fp = ox.morgan_fingerprint("CC(=O)Nc1ccc(O)cc1")
    >>> len(fp)
    256
    >>> a, b = ox.morgan_fingerprint(["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1"])
    >>> round(ox.tanimoto(a, b), 3)
    0.516
    """
@overload
def morgan_fingerprint(smiles: Iterable[Optional[str]], *, radius: int = 2, n_bits: int = 2048,
                       threads: Optional[int] = None, errors: Literal["none", "raise"] = "none",
                       check_valence: bool = False) -> List[Optional[bytes]]:
    r"""Morgan (ECFP-style) fingerprints for one SMILES or a sequence, as packed
    bytes.

    ``radius=2`` corresponds to ECFP4 and ``radius=3`` to ECFP6; the
    identifiers are folded onto ``n_bits`` bits. Each fingerprint is a
    ``bytes`` of ``ceil(n_bits / 8)`` bytes, bit *i* in bit ``i % 8`` of byte
    ``i // 8``, so ``numpy.unpackbits(numpy.frombuffer(fp, numpy.uint8),
    bitorder="little")`` gives the bit vector. The bits are oxidane's own:
    compare fingerprints only with fingerprints from oxidane, the same radius
    and length, and the same version, not with RDKit's.

    A sequence is processed on every core with the GIL released; ``threads``
    caps the number of cores. An unreadable SMILES gives ``None`` with
    ``errors="none"`` (the default) or raises ``ValueError`` with
    ``errors="raise"``; missing entries give ``None``.

    >>> import oxidane as ox
    >>> fp = ox.morgan_fingerprint("CC(=O)Nc1ccc(O)cc1")
    >>> len(fp)
    256
    >>> a, b = ox.morgan_fingerprint(["CC(=O)Nc1ccc(O)cc1", "CCOc1ccc(NC(C)=O)cc1"])
    >>> round(ox.tanimoto(a, b), 3)
    0.516
    """
@overload
def maccs_keys(smiles: str, *, threads: Optional[int] = None, errors: Literal["none", "raise"] = "none",
               check_valence: bool = False) -> Optional[bytes]:
    r"""MACCS structural keys for one SMILES or a sequence, as packed bytes.

    167 bits with bit 0 unused, as RDKit numbers them, packed like
    :func:`morgan_fingerprint` into 21 bytes. Sequences, ``threads``,
    ``errors`` and ``check_valence`` work as in :func:`morgan_fingerprint`.

    >>> import oxidane as ox
    >>> keys = ox.maccs_keys("c1ccccc1O")
    >>> len(keys)
    21
    >>> ox.tanimoto(keys, ox.maccs_keys("Oc1ccccc1"))
    1.0
    """
@overload
def maccs_keys(smiles: Iterable[Optional[str]], *, threads: Optional[int] = None,
               errors: Literal["none", "raise"] = "none", check_valence: bool = False) -> List[Optional[bytes]]:
    r"""MACCS structural keys for one SMILES or a sequence, as packed bytes.

    167 bits with bit 0 unused, as RDKit numbers them, packed like
    :func:`morgan_fingerprint` into 21 bytes. Sequences, ``threads``,
    ``errors`` and ``check_valence`` work as in :func:`morgan_fingerprint`.

    >>> import oxidane as ox
    >>> keys = ox.maccs_keys("c1ccccc1O")
    >>> len(keys)
    21
    >>> ox.tanimoto(keys, ox.maccs_keys("Oc1ccccc1"))
    1.0
    """
@overload
def descriptors(smiles: str, *, threads: Optional[int] = None, errors: Literal["none", "raise"] = "none",
                check_valence: bool = False) -> Optional[Descriptors]:
    r"""Drug-likeness descriptors for one SMILES or a sequence, as a dict per
    molecule.

    Keys: ``molecular_weight`` (g/mol), ``crippen_log_p`` (Wildman-Crippen),
    ``tpsa`` (topological polar surface area, Å²), ``num_h_donors`` and
    ``num_h_acceptors`` (RDKit's NumHDonors and NumHAcceptors rules),
    ``rotatable_bond_count``, ``ring_count``, ``num_heavy_atoms``,
    ``fraction_csp3`` and ``formal_charge``. An unreadable SMILES gives
    ``None`` in place of its dict. For pandas, write
    ``pandas.DataFrame([row or {} for row in rows])`` so it becomes a row of NaN.
    Sequences, ``threads``, ``errors`` and
    ``check_valence`` work as in :func:`morgan_fingerprint`.

    >>> import oxidane as ox
    >>> d = ox.descriptors("CC(=O)Nc1ccc(O)cc1")
    >>> round(d["molecular_weight"], 2), d["num_h_donors"], d["num_h_acceptors"]
    (151.16, 2, 2)
    >>> [row["ring_count"] if row else None for row in ox.descriptors(["c1ccccc1", "not a smiles"])]
    [1, None]
    """
@overload
def descriptors(smiles: Iterable[Optional[str]], *, threads: Optional[int] = None,
                errors: Literal["none", "raise"] = "none", check_valence: bool = False) -> List[Optional[Descriptors]]:
    r"""Drug-likeness descriptors for one SMILES or a sequence, as a dict per
    molecule.

    Keys: ``molecular_weight`` (g/mol), ``crippen_log_p`` (Wildman-Crippen),
    ``tpsa`` (topological polar surface area, Å²), ``num_h_donors`` and
    ``num_h_acceptors`` (RDKit's NumHDonors and NumHAcceptors rules),
    ``rotatable_bond_count``, ``ring_count``, ``num_heavy_atoms``,
    ``fraction_csp3`` and ``formal_charge``. An unreadable SMILES gives
    ``None`` in place of its dict. For pandas, write
    ``pandas.DataFrame([row or {} for row in rows])`` so it becomes a row of NaN.
    Sequences, ``threads``, ``errors`` and
    ``check_valence`` work as in :func:`morgan_fingerprint`.

    >>> import oxidane as ox
    >>> d = ox.descriptors("CC(=O)Nc1ccc(O)cc1")
    >>> round(d["molecular_weight"], 2), d["num_h_donors"], d["num_h_acceptors"]
    (151.16, 2, 2)
    >>> [row["ring_count"] if row else None for row in ox.descriptors(["c1ccccc1", "not a smiles"])]
    [1, None]
    """
def tanimoto(a: bytes, b: bytes) -> float:
    r"""The Tanimoto similarity of two fingerprints from :func:`morgan_fingerprint`
    or :func:`maccs_keys`: shared bits over bits set in either. Two empty
    fingerprints count as identical (1.0). Fingerprints of different lengths
    raise ``ValueError``.

    >>> import oxidane as ox
    >>> ox.tanimoto(ox.morgan_fingerprint("CCO"), ox.morgan_fingerprint("OCC"))
    1.0
    """
def bulk_tanimoto(query: bytes, fingerprints: Sequence[Optional[bytes]], *,
                  threads: Optional[int] = None) -> List[Optional[float]]:
    r"""The Tanimoto similarity of ``query`` to every fingerprint in
    ``fingerprints``, in order, computed on every core with the GIL released.
    ``None`` entries (unreadable SMILES) give ``None``.

    >>> import oxidane as ox
    >>> library = ox.morgan_fingerprint(["CCO", "CCN", "c1ccccc1", "bad smiles"])
    >>> [round(s, 2) if s is not None else None for s in ox.bulk_tanimoto(ox.morgan_fingerprint("CCO"), library)]
    [1.0, 0.33, 0.0, None]
    """

def render_network_svg(spec: str) -> str:
    r"""Draw a reaction network as one SVG from a JSON spec.

    The spec holds ``species`` (``smiles``, optional ``label``, ``start``,
    ``side`` and ``abundance``), ``reactions`` (``reactants`` and
    ``products`` as species indices, optional ``label``, colour ``group``
    and ``weight``), ``groups`` (names of the colour groups), ``title``,
    ``subtitle``, ``structures`` (draw skeletal structures, otherwise SMILES)
    and ``theme`` (``"light"`` or ``"dark"``). Species sit in columns by
    generation. Raises ``ValueError`` on an invalid spec or a species index
    out of range.

    >>> import json, oxidane as ox
    >>> spec = {"species": [{"smiles": "C=O", "start": True}, {"smiles": "OCC=O"}],
    ...         "reactions": [{"reactants": [0, 0], "products": [1]}]}
    >>> ox.render_network_svg(json.dumps(spec)).startswith("<svg")
    True
    """
