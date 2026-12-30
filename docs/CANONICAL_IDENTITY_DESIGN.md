# Canonical identity: what depends on what

This note explains why the canonical SMILES of a molecule does not depend on
how the molecule was written: which data the input fixes, which it leaves free,
and what each step of the canonicalizer may therefore read.

## 1. The property and the rule behind it

A canonicalizer builds a coloured graph `G(w)` from an input string `w`, labels
it canonically, and writes it. Two properties are required:

* `c(w) = c(w')` for any two strings `w`, `w'` of one molecule, and
* `c(c(w)) = c(w)`.

The labelling computed by canonaut is a complete invariant of coloured graphs
(McKay and Piperno, *J. Symb. Comput.* 60, 94 (2014)). Both properties
therefore follow from one condition: `G(w)` is the same coloured graph, up to
isomorphism, for every string of the molecule, and the writer reads nothing but
the canonically labelled graph.

This gives a rule for every step before the labelling. **It may not make a
choice.** What it computes must be a function of the isomorphism class of its
input, with no tie broken by atom order, by a search budget or by an earlier,
partial labelling. A choice that cannot be avoided, such as which Kekulé
structure to write, is made once, after the labelling, from canonical positions.

An earlier labelling is no way out, because it is canonical only for the data it
saw. The porphyrin CID 91125637 shows this: without stereochemistry its graph
has a symmetry that the configurations of its sugars break. A Kekulé structure
chosen in a stereo-free order falls on different sides of that symmetry for
different atom orders.

## 2. What the input fixes and what it leaves free

| Data | Fixed by the molecule | Free in the notation |
|---|---|---|
| atoms: element, isotope | yes | order |
| hydrogens per atom | yes | implicit or explicit |
| σ connectivity | yes | branch and ring-closure order |
| charges at semipolar centres | yes for canonical SMILES | merged by the tautomer key, the normalized tautomer and the parent compound: `CS(C)=O`, `C[S+](C)[O-]` |
| π bonds inside aromatic systems | no | aromatic or Kekulé, and which Kekulé structure |
| π bonds elsewhere | yes | none |
| tetrahedral configuration | yes | descriptor relative to the written neighbour order |
| double-bond geometry | where stated | marks relative to the written neighbours |

## 3. The steps

Each step is a function of the isomorphism class of what it reads, and none runs
an earlier one again.

### 3.1 Semipolar bonds

`CS(C)=O` and `C[S+](C)[O-]` are different graphs, and canonical SMILES keep
them apart. The readers repair only a nitrogen written with more bonds than it
can have (`CN(=O)=O` is a nitro group, `CN(C)=O` a nitroxide radical), which is
no choice because nitrogen has no valence of four or five.

The tautomer key, the normalized tautomer and the parent compound merge the
spellings (`tautomer::semipolar_normal_form`). The rule is applied until the
charges stay; if they come back to an earlier state, the member of that cycle
with the smallest canonical SMILES is taken.

### 3.2 Which bonds alternate

The π demand of an atom is its valence less its σ bonds and hydrogens. The
Kekulé structures of a molecule are the ways to meet every demand, the f-factors
of its graph. `pi_system::kekule_classes` decides for each bond whether its
order is the same in all of them or alternates, by matching theory and without
enumerating them (Lovász and Plummer, *Matching Theory*, 1986). The answer is a
property of the set of all Kekulé structures, so it is the same for every
writing and needs no labelling. A double bond with a stated geometry is part of
the molecule and is kept double. The connected sets of alternating bonds are the
resonance components.

### 3.3 Aromaticity

Each atom of a resonance component takes part with every electron count it has
in some Kekulé structure. A cycle of at most 24 bonds whose atoms can add up to
`4n + 2` in this way is aromatic. The definition is per atom and does not ask
for one structure that serves the whole cycle. The search is exact; the cycle
length is its only bound, and that is a constant of the model.

An atom that needs two π bonds inside a ring, as in a cyclic cumulene, is not
aromatic: written in lower case it would be read back as another atom.

A resonance component without an aromatic cycle, as in cyclooctatetraene, keeps
its written bond orders, so bond-shift isomers stay different molecules. One
with an aromatic cycle is notation and is delocalized as a whole.

### 3.4 The labelling

Atoms are coloured by element, isotope, charge, hydrogen count, radical and
aromaticity; bonds by order, with all alternating bonds of an aromatic component
alike. The stereochemistry is settled on the symmetries of this graph, as
[CANONICAL_STEREO.md](CANONICAL_STEREO.md) describes.

### 3.5 The writer

The Kekulé structure needed for delocalized bonds that are not aromatic is
chosen in canonical order. Stereo descriptors are read against the neighbour
order in which the writer emits the atoms, and branches, ring-closure digits and
the starting atom follow from canonical positions.

## 4. How it is checked

* `pi_system::kekule_classes` agrees with brute-force enumeration of all Kekulé
  structures on every graph with six vertices and on random molecules.
* Every record of PubChem is canonicalized, renumbered at random, written in
  other Kekulé structures and canonicalized again
  (`scripts/pubchem_sweep.slurm`).
* Random molecules, including charged and hypervalent ones that no database
  holds, are fuzzed for the same properties.

## 5. Known limitations

No record of PubChem is known to be affected by any of these. They were found by
fuzzing with random molecules.

* **Canonical SMILES.** Whether some rings with a hypervalent sulfur are read as
  aromatic depends on the written Kekulé structure, as for
  `C1=2C=3C(C1)=[SH]C=3[O+]=S=2` and `C1=2C3=C(C1)[SH]=C3[O+]=S=2`. This was
  2 of 31,000 random molecules that were compared in two Kekulé structures.

The merge of semipolar spellings uses local rules, not an exact search, which
affects the other two:

* **Tautomer key.** Where two positively charged atoms share a double bond and
  compete for the same anions, as in `[S-][P+]=1[SeH+][P+]=1[O-]`, the key can
  depend on the atom order: about 3 in 100,000 random molecules that are densely
  charged.
* **Normalized tautomer.** It can have another key than its input or depend on
  the atom order: for a few in 100,000 random cages of charged, hypervalent P,
  S, Se, Si and Sn atoms, and about one in 1,000 where doubly charged sulfur is
  common.
