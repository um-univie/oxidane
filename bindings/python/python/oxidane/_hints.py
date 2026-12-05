"""Error messages that name the fix when a name does not exist.

Coding agents and people coming from RDKit often reach for RDKit's names.
The messages here say what oxidane calls the same thing, or suggest the
closest existing name, so the next attempt works.
"""

import difflib

# RDKit names and the oxidane spelling of the same operation.
RDKIT = {
    # rdkit.Chem and friends, at module level
    "MolFromSmiles": 'oxidane.Molecule("CCO")',
    "MolToSmiles": "oxidane.canonical_smiles(smiles) or molecule.to_canonical_smiles()",
    "CanonSmiles": "oxidane.canonical_smiles(smiles)",
    "MolFromSmarts": 'oxidane.Smarts("[OX2H]")',
    "MolFromInchi": "oxidane.Molecule.from_inchi(inchi)",
    "ReactionFromSmarts": "oxidane.ReactionSmarts(smarts)",
    "FindMCS": "oxidane.find_common_core(molecules)",
    "MolToImage": "molecule.to_svg() or molecule.plot()",
    "MolToFile": "molecule.to_svg(), written to a .svg file",
    "SDMolSupplier": "oxidane.MolParser().parse_file(path)",
    "Chem": "the functions directly on the oxidane module (import oxidane as ox)",
    "AllChem": "the functions directly on the oxidane module (import oxidane as ox)",
    "Descriptors": "the methods of oxidane.Molecule",
    # rdkit.Chem.Mol methods
    "GetNumAtoms": "molecule.num_atoms() (hydrogens are explicit atoms in oxidane)",
    "GetNumHeavyAtoms": "molecule.num_heavy_atoms()",
    "GetAtoms": "molecule.atomic_symbols() or molecule.atomic_numbers()",
    "GetBonds": "molecule.bonds()",
    "HasSubstructMatch": "molecule.contains(query)",
    "GetSubstructMatch": "molecule.find_matches(query)[0]",
    "GetSubstructMatches": "molecule.find_matches(query)",
    "GetRingInfo": "molecule.smallest_rings()",
    "GetNumBonds": "len(molecule.bonds())",
    "AddHs": "molecule.with_hydrogens() (parsing already adds explicit hydrogens)",
    "RemoveHs": "molecule.with_hydrogens_last() and molecule.num_heavy_atoms()",
    "Kekulize": "molecule.kekulized()",
    "GetFormalCharge": "molecule.formal_charge()",
    "CalcMolFormula": "molecule.molecular_formula()",
    "ExactMolWt": "molecule.monoisotopic_mass()",
    "MolWt": "molecule.molecular_weight()",
    "RemoveStereochemistry": "molecule.without_stereochemistry()",
    "FindMolChiralCenters": "molecule.stereocentres(include_unassigned=True)",
    "RunReactants": "reaction.apply_to([molecules...])",
}


def message(owner, name, names):
    """The text of an AttributeError for ``owner.name``."""
    text = f"{owner} has no attribute {name!r}"
    if name in RDKIT:
        return f"{text}; in oxidane use {RDKIT[name]}"
    public = [n for n in names if not n.startswith("_")]
    close = difflib.get_close_matches(name, public, n=3, cutoff=0.6)
    if not close:
        lowered = {n.lower().replace("_", ""): n for n in public}
        key = name.lower().replace("_", "")
        close = [lowered[key]] if key in lowered else []
    if close:
        return f"{text}; did you mean {', '.join(close)}?"
    return text
