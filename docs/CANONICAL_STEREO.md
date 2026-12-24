# Stereochemistry in the canonical labelling

This note describes how `Canonizer::canonize_perceived`
(`src/graph_algorithms/mol_canonization.rs`) treats stereo descriptors, what
each step guarantees and what it costs. §7 records the defects of the
previous design (inversion tests per element, release 0.6.0 to commit e78c16a)
and the measurements that led to this one.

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

## 3. Pipeline

`canonize_perceived(M)`:

1. `clear_tags_on_centres_with_two_hydrogens`: removes the tetrahedral
   descriptor of an atom with two hydrogens of the same isotope, and the
   geometry of a double bond with an end whose substituents are two hydrogens
   of the same isotope or a single unlabelled hydrogen (both ends lose it).
2. The atom classes are set to the original atom indices, so that the π
   counts and the dropped descriptors can be traced through the relabelling;
   the caller's classes are restored on the result.
3. `settle_cis_trans_before_resonance`, a loop: on a copy *T* of *M*,
   `mark_delocalized_resonance(T)` gives the alternating bonds of every
   resonance component that contains an aromatic atom the aromatic bond
   order, so the input's Kekulé structure is invisible to the labelling;
   `clear_geometry_without_a_partner_or_in_a_small_ring(T)` removes cis/trans
   descriptors without a double-bonded partner that carries one, and the
   geometry of double bonds in rings of fewer than 8 atoms (InChI
   convention); then *C = canonize_settled(T)*. If every cis/trans descriptor
   of *M* survives in *C*, *C* is the result. Otherwise the dropped ones are
   removed from *M*, *M* is perceived again if it can be localized, and the
   loop repeats. Descriptors are only removed, so it ends.
4. If bonds were marked, `localize_in_canonical_order` chooses the Kekulé
   structure in canonical order and aromaticity is perceived on it again.

`canonize_settled(M)` = `canonize_in_the_order_given(M)`. A molecule of several
components is split; each component is canonized alone and the components are
sorted by their invariants, ties by SMILES. A component's stereo is
independent of the others: two records are the same exactly when their
components are the same up to order, so a descriptor that can go in a
component alone can go in the record. Each component goes through
`run_canonization`:

1. `label_plain`: dense adjacency bit matrix of the skeleton atoms plus
   bond-order vertices, vertex colours from the atom invariants; canonaut
   returns the canonical labelling and generators of Aut(*G*). The molecule is
   put in this order.
2. If the molecule has no descriptor or Aut(*G*) is trivial, done.
3. Otherwise `choose_configuration` (§4) either renumbers the molecule by an
   automorphism, which settles the configuration, or names descriptors to
   remove. After a removal the descriptor types, and with them the vertex
   colours, have changed, so the loop starts again at step 1. Descriptors only
   go, so it ends.

The automorphisms reported are generators of the subgroup of Aut(*G*) that
keeps the final configuration, in canonical order.

## 4. Configuration symmetries

### 4.1 Action on configurations

After the plain labelling (`run_canonization`, step 1), compute for each generator σ of Aut(*G*)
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
Aut(*G*); they need neither a test nor a gadget. If the action cannot be read
consistently (an image that is not a stereo element, or a map that is not a
permutation of the points), or a generator of Aut(*G*) cannot be written on
the atoms alone, every element takes the gadget path of §4.3, which does not
depend on the action.

### 4.2 Removal rule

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

### 4.3 Canonical choice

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
- Larger *H*: gadgets (§5) are built for the elements of *U* only, and
  the tests of §4.2 are run as canonical-form comparisons: a candidate by
  comparing *M* and *M[e := c]*; a removal by the same comparison with every
  other candidate given its own vertex colour, so that only isomorphisms
  fixing each of them count.

Both branches are exact; which one runs depends on |*H*|, an invariant of
the molecule.

## 5. Gadgets

`stereo_gadgets` adds descriptors as coloured structure, so that isomorphisms
of the extended graph are exactly the stereo-preserving ones:

- tetrahedral centre or allene axis: for each of the 4 ligands as viewpoint,
  one oriented triangle (1 face, 3 arc-tail and 3 arc-head vertices), plus
  one vertex for an implicit hydrogen or lone pair: 28 or 29 vertices;
- square-planar centre: 4 slot and 4 square-edge vertices (8);
- trigonal-bipyramidal centre: 5 slots and 6 oriented faces (47);
- octahedral centre: 6 slots and 8 oriented faces (62);
- double bond: one cis or trans vertex per pair of heavy substituents across
  it (1 to 4).

They are built only on the large-group path of §4.3 and only for the
elements of *U*. Elements of *F* need none: every automorphism fixes them
with their ligands, so every isomorphism of the gadget graphs of two
spellings already preserves their descriptors.

## 6. Checks

- Unit tests: the joint-removal cases (1,3,5-trimethylcyclohexane,
  1,3,5-cyclohexanetriol, 1,2,3-trimethylcyclopropane), the pseudo-asymmetric
  centre of 2,3,4-trihydroxyglutaric acid, square-planar platinum, and a
  chain whose 2^11 branch swaps force the gadget path.
- 3,261 stereo records of the frozen ChEMBL and PubChem sets, 4 random
  writings each: the writings fall into the same groups as before the
  change; only the trimethylcyclohexane record changed its descriptors.
- 10,912 random tetrahedral configurations of the same records against
  RDKit's standard InChI: no two InChIs share a canonical SMILES. One
  record (CHEMBL bridgehead nitrogen, `[N@]` against `[N@@]`) gives two
  strings for one InChI, because InChI ignores nitrogen stereo; the previous
  design gives the same.
- The gadget path on 120 configurations of the 2^11 chain with a
  3,5-dimethylcyclohexyl end: 93 InChIs, 93 canonical SMILES, the same
  grouping.
- Every changed canonical SMILES of the 10,000 frozen records has the same
  InChI as before; canonical SMILES of canonical SMILES is unchanged.

Timing (Rust `canon_stdin`, one core of the i7-13700, best of three, parse
included):

| | e78c16a | this design |
|---|---|---|
| 5,000 ChEMBL records | 1.30 s | 0.44 s |
| 5,000 PubChem records | 0.47 s | 0.38 s |
| the 8 slowest ChEMBL/PubChem records of §7.3 | 0.71 s | < 0.01 s |

## 7. The previous design

The previous design tested each tetrahedral centre and double bond by
labelling the molecule with that descriptor inverted, removed every
descriptor whose inversion gave the same canonical form, all of one round
at once, and repeated. Each labelling ran canonaut twice when Aut(*G*) was
non-trivial, the second time on the gadget graph of all descriptors.

### 7.1 Joint removal loses stereo (faithfulness)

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

### 7.2 Higher-order descriptors are never cleaned

A square-planar, trigonal-bipyramidal or octahedral descriptor that no
arrangement can change, such as `[Pt@SP1](Cl)(Cl)(Cl)Cl`, is kept and comes
out as one of the equivalent values (`@SP2`).

### 7.3 Cost

Measured on the Python wheel of e78c16a against release 0.6.0 (i7-13700, one
core, 5,000 ChEMBL and 5,000 PubChem records of the frozen evaluation sets):

| | 0.6.0 | e78c16a |
|---|---|---|
| ChEMBL, all records | 8,061/s | 3,855/s |
| ChEMBL, median record | 76 µs | 84 µs |
| share of time in the slowest 10 records | 23 % | 55 % |
| PubChem, all records | 12,245/s | 10,392/s |

Over 3,249 ChEMBL records with stereo, the gadget runs of §5 take 73 % of
the time, and 76 % of these records trigger them (a phenyl or isopropyl group
suffices). In CHEMBL6102466 (three-fold symmetric, 39 centres tested, 300 ms)
the gadget graph has 1,353 vertices against 234, and a gadget run costs 33
plain runs. The trial in §3, step 3 doubles the cost of every record with a
cis/trans descriptor. Skipping gadgets for elements fixed with their ligands
by every generator brought CHEMBL1162367 from 17 to 1.8 ms with no change in
output over 6 renumberings of 3,261 records.

