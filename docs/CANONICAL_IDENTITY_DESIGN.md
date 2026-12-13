# Canonical identity: what depends on what

Status: implemented on branch `canonical-identity` (2026-12-13), see §9. Written after the
canonical-Kekulé work showed that patching individual steps keeps exposing new
order dependence.

## 1. The property and the one rule that guarantees it

A canonicalizer is `c(w) = ω(λ(G(w)))`: build a coloured graph `G` from the input
string `w`, label it canonically (`λ`), write it (`ω`). We require

* `c(w) = c(w')` for any two strings `w, w'` of one molecule, and
* `c(c(w)) = c(w)`.

canonaut's labeling is a complete invariant of coloured graphs (McKay and
Piperno 2014). So **the whole problem reduces to one condition**:

> `G(w)` must be the same coloured graph, up to isomorphism, for every string
> `w` of the molecule, and `ω` must be a function of the canonically labeled
> graph alone.

From this follows the design rule that every step before `λ` has to obey:

> **No step before the canonical labeling may make a choice.** Every property it
> computes must be a function of the isomorphism class of what it reads, with no
> tie broken by atom order, by a search budget, or by a partial labeling. Every
> choice that is unavoidable (which Kekulé structure to write, which way to
> write a stereo descriptor) is made once, *after* `λ`, from canonical positions.

A labeling computed before `λ` (for example to break a tie in perception) is
not allowed. It can only be canonical with respect to the data it saw. If it did not see
everything `λ` sees (stereochemistry, for example), its choice is not
equivariant under the automorphisms that remain. The porphyrin CID 91125637 is
exactly this case. Its graph without stereochemistry has a symmetry that the
sugar configurations break, and a Kekulé choice made in a stereo-free order lands
on different sides of it for different atom orders.

## 2. What the input fixes and what it leaves free

| Data | Fixed by the molecule | Free in the notation |
|---|---|---|
| atoms: element, isotope | yes | order (N1) |
| hydrogens per atom | yes | implicit/explicit (N2) |
| σ-connectivity | yes | branch and ring-closure order (N1) |
| charges at semipolar centres | no, convention | `S(=O)=O` vs `[S+2]([O-])[O-]` (N5) |
| π placement inside aromatic systems | no | Kekulé vs aromatic, which Kekulé (N3) |
| π placement elsewhere | yes (strict SMILES semantics) | none |
| tetrahedral configuration | yes | descriptor relative to written neighbour order (N4) |
| double-bond geometry | yes, where stated | marks relative to written neighbours (N4) |

The difficulty is the π row. "Inside aromatic systems" is decided by
aromaticity perception, and perception in the current code reads the written π
placement. That circularity is the root of every Kekulé-related failure so far.

## 3. Dependency order

```
parse ──► semipolar/charge normal form ──► π-demand graph D
                                              │
          stated double-bond geometry ────────┤ (forces those bonds double)
                                              ▼
                  allowed/forced edges of all Kekulé structures (matching theory)
                                              │
                                              ▼
                  aromatic systems A  (choice-free, from D and the edge classes)
                                              │
                                              ▼
       coloured graph G: σ, fixed bond orders, delocalized bonds, stereo gadgets
                                              │
                                              ▼
                         ONE canonical labeling λ (canonaut)
                                              │
                                              ▼
     writer ω: representative Kekulé structure and stereo descriptors chosen
               in canonical order, then written
```

Each arrow is a function of the isomorphism class of its input. Nothing
flows backwards, and no step re-runs an earlier one.

## 4. The steps and their algorithms

### 4.1 Semipolar and charge normal form (N5)

*Reads:* element, σ-degree, hydrogen count, and the total valence units each
centre uses (charge plus bond units), which is the same in every semipolar
spelling. *Must not read:* where π bonds were written.

Today the period rule runs on the written bonds and then again on the Kekulé
structure (thiophene oxide). That second run makes it depend on the π placement.
**Requirement:** state the rule on (element, σ, H, total units) only, so it
runs once, before π perception. Where the rule cannot decide without π placement,
that centre's alternatives become part of the π problem (4.3) instead of being
decided here.

### 4.2 π-demand graph

Each atom's π demand is `valence(element, charge) − σ − H`. That depends only
on 4.1 and on σ, and `pi_system::pi_demand` already computes it this way. Triple
bonds and cumulenes are demand-2 atoms, so in general this is a degree-constrained
subgraph (b-matching) problem, not a matching.

A double bond with a stated geometry is a fact about the molecule. It is
**forced** double before anything else (generalizing commit c6a4a18).

### 4.3 Which bonds are fixed and which alternate (matching theory, choice-free)

Given the written structure `M` (one solution), classify every π-capable bond:

* **fixed single**: in no solution,
* **fixed double**: in every solution,
* **alternating**: in some but not all solutions.

An edge of a perfect matching graph alternates if and only if it lies on an
`M`-alternating cycle. Whether such a cycle exists can be decided for all edges
at once with the Edmonds–Gallai decomposition, or more simply, since a perfect
matching is at hand, by finding the "allowed" edges through alternating-path
reachability (Lovász and Plummer, *Matching Theory*, 1986, ch. 3; for the
bipartite case Dulmage–Mendelsohn). Cost O(VE) with the blossom algorithm
already in `matching.rs`. This replaces the current `canonical_kekule_structure`
entirely. **It makes no choice and needs no labeling**: the classification is a
property of the set of all Kekulé structures, which is the same for every
writing.

The connected components of alternating bonds are the **resonance components**
`Q₁, Q₂, …`.

### 4.4 Aromaticity (choice-free)

Aromaticity must be a function of `D` and the components, not of `M`. Proposed
definition:

> A cycle `C` of at most `L = 24` bonds is aromatic if **some** Kekulé structure
> makes it alternate and its π count under that structure is `4n+2`. A component
> `Q` is aromatic if it contains an aromatic cycle. The aromatic bonds `A` are the
> bonds of aromatic cycles.

"Some structure makes `C` alternate and counts `4n+2`" is decided by one
feasibility question per candidate cycle: force the cycle's internal π bonds as
required and ask whether the rest of `D` still has a solution. That is the
lexicographic f-factor machinery `normalize` already uses. The candidate cycles
come from the existing order-independent path search, which already bounds the
cycle length by a constant defined by the graph.

**Open problem, to be decided:** the long-path search still has a step budget
(`LONG_PATH_BUDGET`, 2·10⁹ steps), which is an order-dependent stop. A step budget
is not allowed by the rule in §1. Options: (a) accept a length bound only and
document the worst case, (b) count cycles by a method whose cost depends on the
graph alone (colour coding for bounded-length cycles, Alon, Yuster and Zwick 1995,
randomized, so derandomize or use a fixed seed), (c) restrict candidate
cycles to those of the relevant-cycle family (Vismara 1997), which is
polynomial in size for molecular graphs and is the ring model's family already.
(c) is the most robust: relevant cycles are defined by the graph and computable
in polynomial time.

**Strict semantics** then follows without a further rule. An alternating
component with no aromatic cycle (cyclooctatetraene, azete, pentalene)
keeps its written bond orders, so bond-shift isomers stay different molecules. A
component with an aromatic cycle is notation and is delocalized as a whole.

### 4.5 The coloured graph G

Vertices: heavy atoms coloured by (element, isotope, charge, hydrogen count,
aromatic flag). Bonds: fixed bonds coloured by order; **every bond of an
aromatic component coloured "delocalized"**, including its exocyclic alternating
bonds; bonds of non-aromatic components coloured by their written order. Bond
colours enter as subdivision vertices, as now.

Stereochemistry enters **as graph structure, not as a later refinement pass**.
A tetrahedral centre with neighbours in parity order `(a, b, c, d)` gets
auxiliary vertices for the oriented faces of its tetrahedron, joined by directed
edges in cyclic order. An even permutation of the neighbours preserves the set
of oriented faces and an odd one reverses it, so graph automorphisms of the
gadget graph are exactly the stereo-preserving symmetries. Double-bond geometry
on a fixed double bond gets the analogous cis/trans gadget. canonaut
canonicalizes directed, coloured graphs, so **one labeling of this graph is
canonical including stereochemistry by construction**. This replaces
`split_orbits_by_stereo` (pass-bounded refinement) and
`canonicalize_chirality_under_automorphisms` (group walk bounded at 4,096). Both
are heuristics with order-dependent failure modes.

Which tags are stereogenic follows from the same graph. A tag is stereogenic
iff its inversion gives a non-isomorphic gadget graph, decided by comparing
canonical forms, as the current inversion test does. With gadgets, centres
that depend on each other (meso compounds, pseudo-asymmetric r/s) are handled by
the isomorphism test itself and need no separate orbit reasoning.

### 4.6 The writer ω

After `λ`, the remaining choices are made in canonical order and are therefore
functions of the canonical graph:

* **Kekulé representative of each aromatic component**: the lexicographically
  first structure under the order "bonds of six-membered rings first, then by
  ring size distance from six, then canonical position" (Clar-like; commit
  9bba395 already implements the order). Aromatic bonds are written lower case.
  Exocyclic delocalized bonds take the representative's order.
* **Stereo descriptors** are read off the gadgets relative to the neighbour order
  in which the writer emits the atoms.
* **Ring-closure digits, branch order, start atom**: as now, from canonical
  positions.

Reading `ω`'s output back gives the same `D`, the same edge classes, the same
`A`, the same `G` and hence the same string, so idempotence holds by
construction.

## 5. Where the current code breaks the rule

| Current step | Problem | Replaced by |
|---|---|---|
| perception reads the written π placement (`aromatize_with`) | output depends on N3 | 4.3 + 4.4 |
| `canonical_kekule_structure` (this branch) | chooses before λ, with a partial labeling | 4.3 (no choice) and 4.6 (choice after λ) |
| `restore_written_outside` | needs the aromatic set of a chosen structure | strict semantics from 4.4 (per component) |
| `canonize_settled` re-perception "in σ-skeleton order" | second perception pass with another order | removed; perception runs once |
| `perception_had_a_choice_to_make` | detects choice after the fact | removed |
| `split_orbits_by_stereo` (pass bound, now removed) | refinement outside the labeling | stereo gadgets in G |
| `canonicalize_chirality_under_automorphisms` (MAX_GROUP 4,096) | truncated group walk | stereo gadgets in G |
| `LONG_PATH_BUDGET` in the aromatic search | step budget stops where the order leads | relevant-cycle candidates (4.4 c) |
| semipolar rule re-run after localization | reads π placement | rule on total units (4.1) |

## 6. Cost

* Matching classification: O(VE), once per molecule.
* Aromaticity: one feasibility check per relevant cycle that passes the cheap
  electron-count pruning. Relevant cycles are few for molecules; fullerenes are
  the stress case and must be measured.
* Labeling: one canonaut run on a graph with up to four extra vertices per
  stereocentre. Most PubChem graphs need ≤ 3 search nodes today; the gadgets add
  vertices but not symmetry.
* No second perception pass, no inversion-based re-canonicalization loop
  beyond the stereogenicity test.

Expected to be no slower than v0.6.1 for ordinary molecules, because it removes
the repeated passes; to be measured.

## 7. How correctness is shown

1. **Proof obligations, stated per step:** each step is a function of the
   isomorphism class of its input (§3). These are short arguments, to go in the
   module docs.
2. **Exhaustive tests of the free parameters** on the 996,786-record sample:
   every Kekulé structure (as `kekule_enumeration` does), 40 random renumberings
   (as `canon_renumber_probe` does), every semipolar spelling, and every
   permutation of descriptors that keeps the configuration.
3. **The full PubChem sweep** with the existing checks, which must stay at zero.
4. **Property tests** on generated molecules (the random-molecule generator) and
   continued fuzzing.

## 8. Order of work

1. 4.3 matching classification, with tests against brute-force enumeration of
   Kekulé structures on small molecules.
2. 4.4 aromaticity on relevant cycles, compared with the current model on the
   sample (report every record whose aromatic set changes).
3. 4.5 stereo gadgets, compared with the current canonical SMILES on PubChem
   (should change only records with symmetric stereo).
4. 4.6 writer.
5. Remove the replaced code (§5) and rerun all checks in §7.
6. 4.1 semipolar rule on total units.

## 9. What is implemented, and where it differs from the plan

* **4.1 Semipolar normal form** — the rules keep their chemistry and are made
  choice-free: an atom with a bond that alternates between Kekulé structures is
  left as written (`pi_system::atoms_with_alternating_bonds`); a fold whose cut
  runs through anions of one rank that are not interchangeable terminal leaves
  is not made, and such a fold already written is undone, so every spelling ends
  in the charge-separated form; a negative centre with several
  non-interchangeable partners is left as written. The pass loop runs to its
  fixed point without a cap: the N(V) rule fires at most once per nitrogen, and
  every other step lowers the potential (total |charge|; positive charge on N
  and O; negative charge on hypervalent centres) lexicographically, except
  isotope ordering, which is idempotent between such steps, and the undoing of
  an ambiguous fold, which happens at most once per bond.
* **4.3 Kekulé classification** — `pi_system::kekule_classes`, one augmenting
  path search per single bond; agrees with brute-force enumeration on every
  sample record checked (about 21,000).
* **4.4 Aromaticity** — each atom of a resonance component takes part with every
  electron count it has in some Kekulé structure, and the exact cycle search
  looks for a 4n+2 cycle over these per-atom options. This is the definition:
  per atom, not one structure for the whole cycle. It is a function of the
  molecule alone, and on the 996,786-record sample it gives v0.6.1's aromatic
  set for every record. The search has no step budget; its only bound is the
  constant cycle length of 24 bonds.
* **4.5 Coloured graph** — delocalized bonds are marked aromatic for the
  labeling. Stereochemistry enters as gadgets for every class (tetrahedral,
  allene, square-planar, trigonal-bipyramidal, octahedral, cis/trans) whenever
  the stereo-free graph has a non-trivial automorphism; the face sets are tested
  against the rotation tables. The orbit refinement and the bounded group walk
  are removed.
* **4.6 Writer** — the structure written for delocalized non-aromatic bonds is
  chosen by perceiving the canonical molecule once more: localization runs in
  atom order, which is canonical order at that point.
* **Removed:** `canonical_kekule_structure`, `restore_written_outside`, the
  re-perception in `canonize_settled`, `order_of_the_sigma_skeleton`,
  `split_orbits_by_stereo`, `canonicalize_chirality_under_automorphisms` and
  their helpers, the semipolar pass cap.
