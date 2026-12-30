# Changelog

## 0.7.0

### Stored results change

Programs that store canonical SMILES or tautomer keys should compute them
again. On 200,000 random PubChem records, about 0.5 % of the canonical SMILES
and 99 % of the tautomer keys differ from 0.6.1. `oxidane::VERSION` and
`oxidane.__version__` tell which version wrote them.

- **Tautomer keys have a new format.** Their fields are separated by `|`
  instead of `/`, which SMILES uses for bond directions. A key now splits into
  its fields in one way. Apart from the separator, about 0.5 % of the keys
  differ. Keys of 0.6.1 and 0.7.0 cannot be compared with each other.
- **Canonical SMILES** no longer depend on which Kekulé structure the input was
  written in. Most of the changed SMILES are another spelling of the same
  molecule, often with ring stereocentres written differently.
- **Semipolar bonds stay as written.** `CS(=O)C` and `C[S+]([O-])C` now have
  different canonical SMILES, where 0.6.1 rewrote the second as the first. To
  find duplicates across such spellings, compare tautomer keys, which are the
  same for both.
- **Nitroxides** have the same tautomer key in all three ways of writing them.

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

### Known limitations

No record of PubChem is known to be affected by these. They were found with
random molecules.

- The canonical SMILES of some rings with a hypervalent sulfur depends on the
  written Kekulé structure: 2 of 31,000 random molecules that were compared in
  two of them.
- Tautomer keys and normalized tautomers merge semipolar bonds by local rules,
  not by an exact search. The key can depend on the atom order where two
  positively charged atoms share a double bond, as in
  `[S-][P+]=1[SeH+][P+]=1[O-]`. This affects about 3 in 100,000 random, densely
  charged molecules.
- The normalized tautomer can have another key than its input or depend on the
  atom order. This affects a few in 100,000 of such molecules, and about one in
  1,000 where doubly charged sulfur is common.
