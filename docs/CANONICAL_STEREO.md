# Stereochemistry in the canonical labelling

This note describes how `Canonizer::canonize_perceived`
(`src/graph_algorithms/mol_canonization.rs`) treats stereo descriptors as of
commit e78c16a, what each step guarantees, where it fails, what it costs, and
the design that replaces it (§7).

## 1. Goal

For a perceived molecule *M*, compute a canonical form *C(M)* such that

1. **Invariance.** *C(M) = C(M')* whenever *M'* is *M* renumbered, written
   with another Kekulé structure, with explicit instead of implicit hydrogens,
   or with any equivalent spelling of its stereo descriptors.
2. **Faithfulness.** *C(M) = C(N)* only if *M* and *N* are the same
   stereoisomer.
3. **Clean descriptors.** *C(M)* carries a descriptor only where removing it
   would lose information: the partially specified molecule *C(M)* denotes
   exactly the one stereoisomer *M*.

Descriptors are parities relative to an ordering of neighbours, so they cannot
be vertex colours. The vertex colours carry only the descriptor *type*
(`ChiralType`: none, cis/trans, tetrahedral, allene, square-planar,
trigonal-bipyramidal, octahedral).

## 2. Notation

*G* is the coloured graph that canonaut labels: the skeleton atoms (hydrogens
are not vertices) and one virtual vertex per bond order, coloured by the atom
invariants (element, charge, aromaticity, isotope, descriptor type, hydrogen
count and isotopes, heavy degree, radical). Aut(*G*) is its automorphism
group; canonaut returns generators of all of it.

A **stereo element** is a tetrahedral centre, an allene axis, a
square-planar, trigonal-bipyramidal or octahedral centre, or a double bond
with a stated geometry. A **configuration** *d* assigns each element one of its
values (2 for tetrahedral, allene and cis/trans; 3, 20 and 30 for SP, TB and
OH), read against the neighbour order of the current numbering. An
automorphism σ of *G* acts on configurations: renumbering *M* by σ gives the
same graph with the configuration σ·*d*. *M* and *M* with configuration *d'*
are the same stereoisomer iff *d'* = σ·*d* for some σ in Aut(*G*).

## 3. Pipeline (e78c16a)

`canonize_perceived(M)`:

1. `clear_tags_on_centres_with_two_hydrogens`: removes the tetrahedral
   descriptor of an atom with two hydrogens of the same isotope, and the
   geometry of a double bond with an end whose substituents are two hydrogens
   of the same isotope or a single unlabelled hydrogen (both ends lose it).
2. `settle_cis_trans_before_resonance` (only if a cis/trans descriptor is
   present). Loop: on a copy *T* of *M*, run `mark_delocalized_resonance(T)`
   and `clear_tags_that_are_not_stereogenic(T)` (§4). If every cis/trans
   descriptor of *M* survives in *T*, stop. Otherwise remove the dropped ones
   from *M*; if *M* can be localized, perceive its aromaticity again; repeat.
   Ends because descriptors are only removed. The result on *T* is discarded,
   so step 4 repeats the last trial exactly.
3. `mark_delocalized_resonance`: only resonance components (from
   `kekule_classes`) that contain an aromatic atom. Their alternating bonds get
   the aromatic bond order, so the input's Kekulé structure is invisible to the
   labelling; each atom's π count is returned separately. When any bond was
   marked, the atom classes are set to the original atom indices so that the
   π counts can be carried through the relabelling.
4. `clear_tags_that_are_not_stereogenic(M)` (§4). It returns the canonical
   form computed in its last round, or `None` when no element needed an
   inversion test; then `canonize_settled(M)` is called once.
5. If bonds were marked: `localize_in_canonical_order` chooses the Kekulé
   structure in canonical order and aromaticity is perceived on it again.

`canonize_settled(M)` = `canonize_in_the_order_given(M)`. A molecule of several
components is split; each component is canonized alone and the components are
sorted by their invariants, ties by SMILES. Each component goes through
`run_canonization` (§5).

## 4. Stereogenicity test: `clear_tags_that_are_not_stereogenic`

Definition: element *e* is non-stereogenic iff
*C(M with e inverted) = C(M)*, compared as canonical graphs with descriptors
(`same_canonical_graph`), not as strings. Only tetrahedral centres
(`TH`, `Clockwise`, `Counterclockwise`) and cis/trans double bonds are
tested. Allene, square-planar, trigonal-bipyramidal and octahedral descriptors
are never tested and never removed.

Before the loop: cis/trans descriptors on an atom without a double-bonded
partner that also carries one are removed; double bonds in rings of fewer than
8 atoms lose their geometry (InChI convention).

Loop (one round):

1. Collect centres *S* and stereo double bonds *B*. If both are empty, return
   `None`.
2. **Cheap sufficient test.** `refinement_classes` computes colour-refinement
   classes on all atoms, hydrogens included (initial colour = element, charge,
   isotope; neighbour multiset with bond order; until the number of classes
   stops growing). An element is *clearly stereogenic* if each of its atoms is
   alone in its class and its other neighbours lie in pairwise distinct
   classes: every automorphism fixes the atom and each neighbour, so none can
   undo an inversion. Descriptors and descriptor types are not used.
3. If no element is left, return `None`.
4. Reference *R = canonize_settled(M)*.
5. For each remaining element *e*: *I_e = canonize_settled(M with e inverted)*;
   if `same_canonical_graph(I_e, R)`, mark *e* for removal.
6. If nothing is marked, return *R*. Otherwise remove all marked descriptors
   at once and start the next round.

**Cost per round:** 1 + (number of tested elements) calls of
`canonize_settled`, each a full labelling including §5.3.

## 5. One labelling: `run_canonization`

1. `prepare_canonization`: dense adjacency bit matrix (*n²* bits) of the
   skeleton atoms plus bond-order vertices; vertex colouring from the atom
   invariants.
2. canonaut labels the coloured graph and reports generators of Aut(*G*).
3. **Stereo gadgets**, if the molecule carries any descriptor and Aut(*G*) is
   non-trivial. `stereo_gadgets` adds the descriptors as coloured structure,
   so that isomorphisms of the extended graph are exactly the
   stereo-preserving ones, and canonaut labels the extended graph again:
   - tetrahedral centre or allene axis: for each of the 4 ligands as
     viewpoint, one oriented triangle (1 face, 3 arc-tail and 3 arc-head
     vertices), plus one vertex for an implicit hydrogen or lone pair:
     28 or 29 vertices;
   - square-planar centre: 4 slot and 4 square-edge vertices (8);
   - trigonal-bipyramidal centre: 5 slots and 6 oriented faces (47);
   - octahedral centre: 6 slots and 8 oriented faces (62);
   - double bond: one cis or trans vertex per pair of heavy substituents
     across it (1 to 4).
   Gadgets are built for every element, including those that every
   automorphism fixes together with their ligands. The extended matrix is
   filled by copying the old one bit by bit.
4. Reorder the molecule by the labelling restricted to skeleton atoms; report
   the generators in canonical order.

## 6. Defects and costs

### 6.1 Joint removal loses stereo (faithfulness)

Removing all individually non-stereogenic descriptors of a round at once is
wrong when two of them are each removable alone but not together. In the
cis,cis,trans isomer of 1,3,5-trimethylcyclohexane (InChI `/t7-,8-,9-`), the
two centres of the cis pair are each non-stereogenic: inverting one of them
gives the same isomer, undone by the rotation that swaps the other two
centres. Inverting both gives the all-cis isomer. Round 1 removes both; in
round 2 the third centre is non-stereogenic relative to two unspecified
centres and goes too. Six of the eight spellings of this isomer canonicalize
to `CC1CC(C)CC(C)C1`, the unspecified compound. 1,3,5-Cyclohexanetriol and
1,2,3-trimethylcyclopropane fail the same way. Release 0.6.0 has the same
defect. The invariance sweep cannot detect it, because every spelling of the
isomer gives the same (wrong) string.

### 6.2 Higher-order descriptors are never cleaned

A square-planar, trigonal-bipyramidal or octahedral descriptor that no
arrangement can change, such as `[Pt@SP1](Cl)(Cl)(Cl)Cl`, is kept and comes
out as one of the equivalent values (`@SP2`).

### 6.3 Cost

Measured on the Python wheel of e78c16a against release 0.6.0 (i7-13700, one
core, 5,000 ChEMBL and 5,000 PubChem records of the frozen evaluation sets):

| | 0.6.0 | e78c16a |
|---|---|---|
| ChEMBL, all records | 8,061/s | 3,855/s |
| ChEMBL, median record | 76 µs | 84 µs |
| share of time in the slowest 10 records | 23 % | 55 % |
| PubChem, all records | 12,245/s | 10,392/s |

Over 3,249 ChEMBL records with stereo, the gadget runs of §5.3 take 73 % of
the time, and 76 % of these records trigger them (a phenyl or isopropyl group
suffices). In CHEMBL6102466 (three-fold symmetric, 39 centres tested, 300 ms)
the gadget graph has 1,353 vertices against 234, and a gadget run costs 33
plain runs. The trial in §3.2 doubles the cost of every record with a
cis/trans descriptor. Skipping gadgets for elements fixed with their ligands
by every generator brought CHEMBL1162367 from 17 to 1.8 ms with no change in
output over 6 renumberings of 3,261 records.

## 7. Revised design

### 7.1 Action on configurations

After the plain labelling (§5.1-2), compute for each generator σ of Aut(*G*)
its action on the points (*e*, value). An element whose centre and ligand
atoms (both ends and their neighbours for a double bond; the centre, both
ends and the four carriers for an allene) σ fixes is mapped to itself with
the same value. For the other elements, the copy of *M* renumbered by σ is
compared atom by atom with *M*; this uses the same `reorder_molecule` that
writes the canonical form, so no parity formula is restated. Hydrogens travel
with their atom, matched by isotope.

*F* = elements every generator fixes with every value. *U* = the rest.
*H* = the group generated by the generators' actions on the points of *U*.
Elements of *F* are stereogenic, and their descriptors are invariant under
Aut(*G*); they need neither a test nor a gadget.

### 7.2 Removal rule

Let *D* be the current configuration on *U*. Element *e* is a **candidate**
if for every other value *c* of *e* some *h* in *H* maps *D* to
*D[e := c]*. A candidate is **removed** if for every *c* such an *h* exists
that also maps every other candidate to itself.

*Soundness.* If *R* is the set removed, every configuration that differs
from *D* only on *R* is in the orbit of *D*: for *e* in *R* and the
witness *h* for *c*, *h* fixes each other element *f* of *R*, so
*h·D[f := v] = D[e := c][f := v']* with *v ↦ v'* a bijection of the values
of *f*; induction on the number of changed elements gives the claim. Hence
removing *R* loses no information, and the result denotes one stereoisomer.

*Stability.* After the removal, a non-candidate stays stereogenic: if some
*g* mapped the partial configuration to itself with *e* changed, then,
because every change on *R* stays in the orbit, *D[e := c]* would be in the
orbit of *D*. Rounds repeat until nothing is removed; descriptors only go,
so the loop ends.

*Examples.* In the cis,cis,trans 1,3,5-trimethylcyclohexane, the witness for
each centre of the cis pair swaps the other two centres, one of which is a
candidate, so nothing is removed and all three descriptors stay (as in InChI
and RDKit). In the chiral 2,3,4-trihydroxyglutaric acid, the pseudo-asymmetric
centre is the only candidate and is removed; in the meso forms it is not a
candidate and stays. In `[Pt@SP1](Cl)(Cl)(Cl)Cl`, every value is in one orbit
and the descriptor goes.

The rule is the same for every element type, so allene, square-planar,
trigonal-bipyramidal and octahedral descriptors are cleaned as well.

### 7.3 Canonical choice

With the plain canonical numbering fixed, two spellings of one stereoisomer
give configurations in one *H*-orbit. The canonical configuration is the
lexicographically smallest image of *D* under *H* (elements in canonical
order, values by index), and the canonical numbering is the plain one
followed by an automorphism that realizes it.

- *U* empty: the plain labelling is already canonical. No gadget, no
  test. This covers most molecules with stereo.
- |*H*| at most `LARGEST_ENUMERATED_STEREO_GROUP`: *H* is enumerated
  (Schreier-Sims order from canonaut's `PermutationGroup`, then a closure
  that keeps one automorphism per element of *H*). Candidates, removals and
  the smallest image all come from this one enumeration.
- Larger *H*: gadgets (§5.3) are built for the elements of *U* only, and
  the tests of §7.2 are run as canonical-form comparisons: a candidate by
  comparing *M* and *M[e := c]*; a removal by the same comparison with every
  other candidate given its own vertex colour, so that only isomorphisms
  fixing each of them count.

Both branches are exact; which one runs depends on |*H*|, an invariant of
the molecule.

### 7.4 Other changes

- The settle loop of §3.2 keeps the trial's canonical form when no cis/trans
  descriptor was dropped, instead of recomputing it.
- No per-element labelling runs remain in the common case; the cheap test of
  §4.2 is replaced by the exact *F*/*U* split.
