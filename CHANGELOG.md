# Changelog

## 0.7.0

### Stored results change

Canonical SMILES and tautomer keys differ from 0.6.1 for about 0.5 % of
PubChem each (200,000 random records). Programs that store them should compute
them again; `oxidane::VERSION` and `oxidane.__version__` tell which version
wrote them.

- **Canonical SMILES** no longer depend on which Kekulé structure the input was
  written in. Most of the changed SMILES are another spelling of the same
  molecule, often with ring stereocentres written differently.
- **Semipolar bonds stay as written.** `CS(=O)C` and `C[S+]([O-])C` now have
  different canonical SMILES, where 0.6.1 rewrote the second as the first. To
  find duplicates across such spellings, compare tautomer keys, which are the
  same for both.
- **Tautomer keys** are the same for all three ways of writing a nitroxide.

### New

- **Reaction networks** (feature `network`): networks grown from start
  molecules and rules, saved in a binary format or as JSON, exported as SBML,
  searched for integer hyperflows and autocatalytic cores, and drawn as SVG.
  Python has the drawing as `render_network_svg`.
- **Rules on canonical molecules:** `CanonicalMolecule`, and reaction rules from
  reaction SMARTS or MØD GML with predicates, multiplicities and atom maps.
- **Reaction drawings:** reactions and rules as a scheme or as one imaginary
  transition state graph, in Rust and Python.
- **Tautomer keys can be read back** with `structure_from_tautomer_key`. The
  work per key is bounded, and a key that needs more returns
  `KeyReadError::WorkLimit`.

### Changes to existing code

- `Molecule3D` is now `MolecularGeometry`, and the Rust module `molecule3d` is
  now `molecular_geometry`. The former names still work in Rust, Python and
  JavaScript, and are deprecated.
- Rust: `NormalizationError::DidNotConverge` is removed, because normalization
  now always ends. This is the only removal from the Rust API.
- Python: `ReactionSmarts.to_svg` and `plot` draw a structural scheme by
  default. `style="smarts"` gives the former text.
- The licence field of every package names BSD-3-Clause, which covers the parts
  derived from RDKit, and the Python package includes its text.

### Known limitation

The normalized tautomer of about one in 50,000 random cages of charged,
hypervalent P, S, Se, Si and Sn atoms has another key than its input or depends
on the atom order.
