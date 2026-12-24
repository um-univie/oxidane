use crate::io::SMILESParseError;
use crate::io::SmilesInternals;
use crate::molecule::aromaticity::{Aromatizer, default_aromaticity_model};
use crate::molecule::chirality::*;
use crate::molecule::graph::AdjacencyMatrix;
use crate::molecule::graph::AtomInvariant;
use crate::prelude::*;
use std::cell::RefCell;

/// Takes the tetrahedral tag off every atom with two identical hydrogens, and
/// the geometry off every double bond with such an end.
///
/// Such an atom is not a stereocentre -- swapping the hydrogens is no change
/// -- so its tag means nothing, and kept it was read against whichever
/// hydrogen the input listed first: `CC[C@H](F)[C@@H3]` came out with `@` or
/// `@@` on its methyl depending on the order of the atoms. GNPS deposits such
/// tags on methyl groups.
fn clear_tags_on_centres_with_two_hydrogens<T: Molecule>(molecule: &mut T) {
    let doomed: Vec<usize> = (0..molecule.len())
        .filter(|&atom| {
            matches!(
                molecule.get_chiral_class(atom),
                ChiralClass::TH(_) | ChiralClass::Clockwise | ChiralClass::Counterclockwise
            )
        })
        .filter(|&atom| {
            let mut hydrogens: Vec<u16> = molecule.atom_bonds()[atom]
                .iter()
                .map(|bond| bond.target())
                .filter(|&neighbour| {
                    molecule.atomic_numbers()[neighbour] == 1
                        && molecule.atom_bonds()[neighbour].len() == 1
                })
                .map(|hydrogen| {
                    molecule
                        .isotopes()
                        .and_then(|isotopes| isotopes.get(hydrogen).copied())
                        .unwrap_or(0)
                })
                .collect();
            let count = hydrogens.len();
            hydrogens.sort_unstable();
            hydrogens.dedup();
            hydrogens.len() < count
        })
        .collect();
    // The same of a double bond: an end whose substituents are two identical
    // hydrogens, or one hydrogen that no mark can be written on (below), `C=C([H])[H]`, has no geometry, and a mark on it -- GNPS
    // writes `O/C(C)=C([H])\[H]` -- was read against whichever came first.
    // Both ends go, since a geometry is written on both.
    let mut doomed = doomed;
    for atom in 0..molecule.len() {
        if !matches!(
            molecule.get_chiral_class(atom),
            ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
        ) {
            continue;
        }
        let bonds = &molecule.atom_bonds()[atom];
        let Some(partner) = cis_trans_partner(molecule, atom) else {
            continue;
        };
        let substituents: Vec<usize> = bonds
            .iter()
            .map(|bond| bond.target())
            .filter(|&other| other != partner)
            .collect();
        let two_identical = matches!(substituents[..], [first, second]
            if hydrogen_isotope(molecule, first).is_some()
                && hydrogen_isotope(molecule, first) == hydrogen_isotope(molecule, second));
        // An end whose one substituent is a plain hydrogen, the `N-H` of an
        // imine or the `O-H` of `[OH+]=C`, has its geometry read and then
        // folded into the bracket or the organic-subset atom, where no bond is
        // left to carry a mark: `[H]/[O+]=C(/C)CC` came out `[OH+]=C(C)CC`.
        // The tag stayed on the molecule all the same, and steered which of
        // the symmetric tag assignments was kept elsewhere, so the string
        // written read back as another. PubChem's `[H]/[O+]=C1/[C@H]2...`,
        // RDKit issue 7759.
        let one_plain =
            matches!(substituents[..], [only] if hydrogen_isotope(molecule, only) == Some(0));
        if two_identical || one_plain {
            doomed.push(atom);
            doomed.push(partner);
        }
    }
    if doomed.is_empty() {
        return;
    }
    if let Some(classes) = molecule.chiral_classes_mut() {
        for atom in doomed {
            classes[atom] = ChiralClass::None;
        }
    }
}

/// Whether two canonical molecules are the same labeled graph.
///
/// The canonical labeling numbers the skeleton atoms; a hydrogen that hangs
/// off one atom is not a vertex of the labeled graph, and its index follows the
/// input. So a hydrogen is compared through the atom it is bonded to: each
/// skeleton atom's neighbours are compared as a set, with every terminal
/// hydrogen replaced by its isotope.
fn same_canonical_graph<T: Molecule>(left: &T, right: &T) -> bool {
    if left.len() != right.len() {
        return false;
    }
    let is_terminal_hydrogen = |molecule: &T, atom: usize| {
        molecule.atomic_numbers()[atom] == 1
            && molecule.atom_bonds()[atom].len() == 1
            && molecule.atomic_numbers()[molecule.atom_bonds()[atom][0].target()] != 1
    };
    let isotope = |molecule: &T, atom: usize| {
        molecule
            .isotopes()
            .and_then(|isotopes| isotopes.get(atom).copied())
            .unwrap_or(0)
    };
    // Neighbour of an atom: a skeleton atom by index, a terminal hydrogen by
    // isotope only.
    let signature = |molecule: &T, atom: usize| -> Vec<(bool, usize, u8)> {
        let mut list: Vec<(bool, usize, u8)> = molecule.atom_bonds()[atom]
            .iter()
            .map(|bond| {
                let target = bond.target();
                if is_terminal_hydrogen(molecule, target) {
                    (
                        true,
                        isotope(molecule, target) as usize,
                        bond.bond_order() as u8,
                    )
                } else {
                    (false, target, bond.bond_order() as u8)
                }
            })
            .collect();
        list.sort_unstable();
        list
    };
    (0..left.len()).all(|atom| {
        let (l_h, r_h) = (
            is_terminal_hydrogen(left, atom),
            is_terminal_hydrogen(right, atom),
        );
        if l_h || r_h {
            // Hydrogens are compared from their atoms.
            return l_h && r_h;
        }
        left.atomic_numbers()[atom] == right.atomic_numbers()[atom]
            && left.charges()[atom] == right.charges()[atom]
            && isotope(left, atom) == isotope(right, atom)
            && left.radical_states().get(atom) == right.radical_states().get(atom)
            && left.get_chiral_class(atom) == right.get_chiral_class(atom)
            && signature(left, atom) == signature(right, atom)
    })
}

/// The smallest ring in which a double bond keeps a stated geometry; in a
/// smaller ring only one geometry fits (InChI Technical Manual, stereo
/// perception of double bonds in rings).
const SMALLEST_RING_WITH_DOUBLE_BOND_GEOMETRY: usize = 8;

/// Takes off the cis/trans descriptors that describe no geometry.
///
/// A cis/trans class whose double-bond partner has none describes no bond.
/// Nothing writes it, but left in place it still coloured the labeling:
/// `=[C@H]` on a five-bonded carbon gave one, and the canonical SMILES of the
/// canonical SMILES came out numbered apart. And a double bond in a ring of
/// fewer than eight atoms has no geometry (the ring fixes it), as in InChI.
fn clear_geometry_without_a_partner_or_in_a_small_ring<T: Molecule>(molecule: &mut T) {
    let geometry_ends = |molecule: &T| -> Vec<(usize, usize)> {
        let mut pairs = Vec::new();
        for atom in 0..molecule.len() {
            if !is_cis_trans(molecule.get_chiral_class(atom)) {
                continue;
            }
            for bond in &molecule.atom_bonds()[atom] {
                let partner = bond.target();
                if bond.bond_order() == BondOrder::Double
                    && atom < partner
                    && is_cis_trans(molecule.get_chiral_class(partner))
                {
                    pairs.push((atom, partner));
                }
            }
        }
        pairs
    };
    let ends = geometry_ends(molecule);
    let paired: Vec<usize> = ends
        .iter()
        .flat_map(|&(left, right)| [left, right])
        .collect();
    let small_ring: Vec<usize> = ends
        .into_iter()
        .filter(|&(left, right)| {
            smallest_ring_through_bond(molecule, left, right)
                .is_some_and(|size| size < SMALLEST_RING_WITH_DOUBLE_BOND_GEOMETRY)
        })
        .flat_map(|(left, right)| [left, right])
        .collect();
    if let Some(classes) = molecule.chiral_classes_mut() {
        for (atom, class) in classes.iter_mut().enumerate() {
            if is_cis_trans(*class) && (!paired.contains(&atom) || small_ring.contains(&atom)) {
                *class = ChiralClass::None;
            }
        }
    }
}

/// The size of the smallest ring through the bond `left`-`right`, or `None`
/// when the bond is in no ring: the shortest path between its ends that does
/// not use it, plus one. A breadth-first search, so it depends on the graph
/// alone.
fn smallest_ring_through_bond<T: Molecule>(
    molecule: &T,
    left: usize,
    right: usize,
) -> Option<usize> {
    let mut distance = vec![usize::MAX; molecule.len()];
    let mut queue = std::collections::VecDeque::new();
    distance[left] = 0;
    queue.push_back(left);
    while let Some(atom) = queue.pop_front() {
        for bond in &molecule.atom_bonds()[atom] {
            let next = bond.target();
            if (atom == left && next == right) || distance[next] != usize::MAX {
                continue;
            }
            distance[next] = distance[atom] + 1;
            if next == right {
                return Some(distance[next] + 1);
            }
            queue.push_back(next);
        }
    }
    None
}

/// A terminal hydrogen's isotope (0 for none), or `None` for any other atom.
fn hydrogen_isotope<T: Molecule>(molecule: &T, atom: usize) -> Option<u16> {
    (molecule.atomic_numbers()[atom] == 1 && molecule.atom_bonds()[atom].len() == 1).then(|| {
        molecule
            .isotopes()
            .and_then(|isotopes| isotopes.get(atom).copied())
            .unwrap_or(0)
    })
}

thread_local! {
    /// Automorphism generators collected from the most recent nauty run, each a
    /// permutation over the nauty vertices (heavy atoms + bond vertices).
    static AUTOMORPHISM_GENERATORS: RefCell<Vec<Vec<u32>>> = const { RefCell::new(Vec::new()) };
}

/// nauty `userautomproc` callback: records each automorphism generator.
fn collect_automorphism_generator(
    _count: u32,
    permutation: &[u32],
    _orbits: &[u32],
    _number_of_orbits: u32,
    _stabilized_vertex: u32,
    _number_of_vertices: u32,
) {
    AUTOMORPHISM_GENERATORS.with(|generators| {
        generators.borrow_mut().push(permutation.to_vec());
    });
}
// use canonizer::{
//     canonization::{first_non_trivial, graph_canon, smallest_first_non_trivial},
//     edge_labeled_canonization::{
//         create_canonical_adjacency_matrix_edge_labeled, graph_canon_labeled,
//     },
// };
//use nauty_pet::autom::AutomGroup;
use rustc_hash::FxHashMap;

use canonaut::structs::CanonautManager;

pub type BitMatrix = Vec<usize>;

/// The working buffers one canonization needs, beside the aromaticity ones.
///
/// Scratch, not state: every field is cleared and resized from the molecule
/// before use.
pub struct CanonizationScratch {
    sorted_labels: Vec<AtomInvariant>,
    heavy_labeling: Vec<usize>,
    colors: Vec<u32>,
    /// Whether the last labeling was computed with stereochemistry encoded in
    /// the graph (`stereo_gadgets`), so that it is already canonical with
    /// respect to stereochemistry and needs no further stereo pass.
    stereo_in_graph: bool,
    /// canonaut's own buffers -- labelling, orbits, partition, workspace and
    /// search tree -- which it grows to each graph and reuses across calls.
    manager: CanonautManager,
}

impl Default for CanonizationScratch {
    fn default() -> Self {
        Self {
            sorted_labels: Vec::new(),
            stereo_in_graph: false,
            heavy_labeling: Vec::new(),
            colors: Vec::new(),
            // Sized from the first molecule: `canonize_with_colors` grows every
            // buffer to the graph it is handed.
            manager: CanonautManager::new(0)
                .with_canonization()
                .with_automorphism_callback(collect_automorphism_generator),
        }
    }
}

impl Clone for CanonizationScratch {
    /// Nothing here is state, so a clone gets a fresh manager rather than a
    /// copy of buffers the next canonization resizes anyway.
    fn clone(&self) -> Self {
        Self {
            sorted_labels: self.sorted_labels.clone(),
            heavy_labeling: self.heavy_labeling.clone(),
            colors: self.colors.clone(),
            ..Self::default()
        }
    }
}

impl std::fmt::Debug for CanonizationScratch {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CanonizationScratch")
            .field("sorted_labels", &self.sorted_labels)
            .field("heavy_labeling", &self.heavy_labeling)
            .field("colors", &self.colors)
            .finish_non_exhaustive()
    }
}

/// Canonizes molecules, keeping its working buffers between them.
///
/// [`canonize_mol`] and [`canonicalize_and_sort_smiles`] allocate everything
/// they need per call -- the colouring, nauty's labelling, orbit and workspace
/// arrays, and a full aromaticity perception on top. Canonizing a stream of
/// molecules through a `Canonizer` pays for those once.
///
/// ```
/// use oxidane::graph_algorithms::mol_canonization::Canonizer;
///
/// let mut canonizer = Canonizer::new();
/// let first = canonizer.canonical_smiles("CC(=O)Oc1ccccc1C(=O)O", false).unwrap();
/// let second = canonizer.canonical_smiles("O=C(C)Oc1ccccc1C(O)=O", false).unwrap();
/// assert_eq!(first, second);
/// ```
///
/// The answer is exactly what the free functions give; only the allocation
/// traffic differs. It holds no state between molecules, but it is not `Sync`
/// in spirit either -- give each thread its own, e.g. with rayon's
/// `map_init(Canonizer::new, ..)`.
#[derive(Debug, Default, Clone)]
pub struct Canonizer {
    aromatizer: Aromatizer,
    scratch: CanonizationScratch,
    automorphisms: Vec<Vec<usize>>,
    graph_automorphisms: Vec<Vec<usize>>,
}

impl Canonizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// [`canonize_mol`], reusing this canonizer's buffers.
    pub fn canonize<T: Molecule + Clone + ToSMILES>(&mut self, mol: &T) -> T {
        let mut molecule = mol.clone();
        let _ = self
            .aromatizer
            .aromatize(&mut molecule, default_aromaticity_model(), None, false);
        self.canonize_perceived(molecule)
    }

    /// [`Canonizer::canonize`] for a molecule whose atom classes are part of
    /// what it says, such as an atom-mapped reaction participant.
    ///
    /// The ordinary canonical form ignores atom classes, so atoms the graph
    /// cannot tell apart, the two methyls of `[CH3:1]C([CH3:2])O`, keep
    /// whatever order the input gave their classes. Here a further pass on the
    /// canonical form colours each heavy atom by its class, which settles that
    /// order, and [`ToSMILES::to_smiles_with_atom_classes`] then writes the
    /// same string for every writing of the mapped molecule. The atom order is
    /// canonical for the molecule with its classes; without classes, or
    /// without symmetry, it is the order of [`Canonizer::canonize`]. Classes
    /// on hydrogens take no part.
    ///
    /// ```
    /// use oxidane::graph_algorithms::mol_canonization::Canonizer;
    /// use oxidane::prelude::*;
    ///
    /// let mut canonizer = Canonizer::new();
    /// let mut write = |smiles| {
    ///     let molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
    ///     canonizer.canonize_with_atom_classes(&molecule).to_smiles_with_atom_classes()
    /// };
    /// assert_eq!(write("[CH3:1]C([CH3:2])O"), write("[CH3:2]C([CH3:1])O"));
    /// ```
    pub fn canonize_with_atom_classes<T: Molecule + Clone + ToSMILES>(&mut self, mol: &T) -> T {
        let mut molecule = self.canonize(mol);
        let classed = molecule.atom_classes().as_ref().is_some_and(|classes| {
            classes
                .iter()
                .zip(molecule.atomic_numbers())
                .any(|(&class, &atomic_number)| class > 0 && atomic_number != 1)
        });
        if self.automorphisms.is_empty() || !classed {
            return molecule;
        }
        let (indices, labels) = prepare_and_sort_indices_and_labels(&molecule, &[], true);
        self.automorphisms.clear();
        let _ = run_canonization(
            &mut molecule,
            &indices,
            &labels,
            &mut self.scratch,
            Some(&mut self.automorphisms),
            false,
            true,
        );
        self.graph_automorphisms.clone_from(&self.automorphisms);
        molecule
    }

    /// Perceive a candidate for aromatic scoring. Only ambiguous perception
    /// needs canonical ordering before scoring; ordinary rejected candidates
    /// need never pay for graph labeling or stereo canonicalization.
    pub(crate) fn perceive_for_scoring<T: Molecule + Clone + ToSMILES>(
        &mut self,
        mut molecule: T,
    ) -> (T, bool) {
        let _ = self
            .aromatizer
            .aromatize(&mut molecule, default_aromaticity_model(), None, false);
        if perception_had_a_choice_to_make(&molecule) {
            (self.canonize_perceived(molecule), true)
        } else {
            (molecule, false)
        }
    }

    /// [`Canonizer::canonize`] for a molecule whose aromaticity has already
    /// been perceived under the same model.
    ///
    /// Perception is over a third of what canonizing a parsed molecule costs,
    /// and parsing has already done it: `MolecularGraph::from_smiles` and
    /// `from_sdf` both perceive by default. Canonizing what they return with
    /// [`Canonizer::canonize`] pays for it a second time.
    ///
    /// Only call this on a molecule that really has been perceived. On one that
    /// has not, the Kekule and the aromatic way of writing the same structure
    /// canonicalize to different strings -- which is a silent wrong answer, not
    /// an error. When in doubt use [`Canonizer::canonize`].
    pub fn canonize_perceived<T: Molecule + Clone + ToSMILES>(&mut self, mut molecule: T) -> T {
        clear_tags_on_centres_with_two_hydrogens(&mut molecule);
        // Each atom carries its original index through the labeling: the π
        // counts are looked up by it, because the delocalized bonds no longer
        // show them and an atom can hold two (a cumulated `=C=` in a ring), and
        // the descriptors the labeling dropped are found by it.
        let atom_count = molecule.atomic_numbers().len();
        let classes = molecule
            .atom_classes_mut()
            .replace((0..atom_count).collect());
        let (mut canonical, units) = self.settle_cis_trans_before_resonance(&mut molecule);
        let origins = canonical.atom_classes().clone().unwrap_or_default();
        *canonical.atom_classes_mut() =
            classes.map(|classes| origins.iter().map(|&origin| classes[origin]).collect());
        if let Some(units) = units {
            let required: Vec<u8> = origins.iter().map(|&origin| units[origin]).collect();
            // The one choice left is which Kekulé structure to write for the
            // bonds marked delocalized. It is made here, in canonical order,
            // and perception then marks the aromatic rings of that structure.
            localize_in_canonical_order(&mut canonical, &required);
            let kekule = canonical.clone();
            let _ =
                self.aromatizer
                    .aromatize(&mut canonical, default_aromaticity_model(), None, false);
            // An aromatic system holding an element with no aromatic symbol,
            // such as a hypervalent iodine, is written in Kekulé form, and the
            // Kekulé structure is the one just chosen: a structure found again
            // from default valences would miss the hypervalent atom's π bond.
            let unwritable = (0..canonical.len()).any(|atom| {
                !crate::io::has_aromatic_symbol(canonical.atomic_numbers()[atom])
                    && canonical.atom_bonds()[atom]
                        .iter()
                        .any(|bond| bond.bond_order() == BondOrder::Aromatic)
            });
            if unwritable {
                canonical = kekule;
            }
        }
        canonical
    }

    /// Marks the delocalized resonance and labels the molecule, until no
    /// cis/trans descriptor is dropped; returns the canonical form (atom
    /// classes holding the original indices, which `molecule` must carry)
    /// and the π counts if any bond was marked.
    ///
    /// A stated geometry holds its bond double in every Kekulé structure, so
    /// it shapes the resonance components, which bonds are marked delocalized
    /// and which rings are aromatic. A descriptor that the labeling then
    /// drops, because it carries no information, would have decided those for
    /// a molecule that no longer states it, and the canonical form, read back
    /// without it, would come out with other bonds. So the dropped geometries
    /// are taken off the molecule, which is perceived again without them, and
    /// it is labeled again, until none is dropped. Descriptors only ever go,
    /// so this ends.
    fn settle_cis_trans_before_resonance<T: Molecule + Clone + ToSMILES>(
        &mut self,
        molecule: &mut T,
    ) -> (T, Option<Vec<u8>>) {
        loop {
            let mut trial = molecule.clone();
            let units = mark_delocalized_resonance(&mut trial);
            clear_geometry_without_a_partner_or_in_a_small_ring(&mut trial);
            let canonical = self.canonize_settled(trial);
            let origins = canonical.atom_classes().clone().unwrap_or_default();
            let mut place = vec![usize::MAX; molecule.len()];
            for (position, &origin) in origins.iter().enumerate() {
                if let Some(slot) = place.get_mut(origin) {
                    *slot = position;
                }
            }
            let dropped: Vec<usize> = (0..molecule.len())
                .filter(|&atom| is_cis_trans(molecule.get_chiral_class(atom)))
                .filter(|&atom| {
                    place[atom] == usize::MAX
                        || !is_cis_trans(canonical.get_chiral_class(place[atom]))
                })
                .collect();
            if dropped.is_empty() {
                return (canonical, units);
            }
            if let Some(classes) = molecule.chiral_classes_mut() {
                for atom in dropped {
                    classes[atom] = ChiralClass::None;
                }
            }
            if molecule.localize_aromatic_bonds().is_ok() {
                let _ =
                    self.aromatizer
                        .aromatize(molecule, default_aromaticity_model(), None, false);
            }
        }
    }

    /// The canonical form of a perceived molecule whose stereo tags are all
    /// stereogenic.
    fn canonize_settled<T: Molecule + Clone + ToSMILES>(&mut self, molecule: T) -> T {
        self.canonize_in_the_order_given(molecule)
    }

    /// One canonization pass: the labelling, then the stereo colouring that
    /// refines it. [`Canonizer::canonize_perceived`] is this and the
    /// perception it settles with.
    fn canonize_in_the_order_given<T: Molecule + Clone + ToSMILES>(
        &mut self,
        mut molecule: T,
    ) -> T {
        let components = molecule.get_components();
        if components.len() > 1 {
            return self.canonize_each_component(molecule, &components);
        }
        let (indices, labels) = prepare_and_sort_indices_and_labels(&molecule, &[], false);
        self.automorphisms.clear();
        let _ = run_canonization(
            &mut molecule,
            &indices,
            &labels,
            &mut self.scratch,
            Some(&mut self.automorphisms),
            true,
            false,
        );
        // Kept before the stereo colouring refines them away, and carried into
        // each later pass's order. See `last_graph_automorphisms`.
        self.graph_automorphisms.clone_from(&self.automorphisms);
        molecule
    }

    /// [`Canonizer::canonize_in_the_order_given`] for a molecule of several
    /// components.
    ///
    /// A record is a set of molecules, and its canonical form is theirs: each
    /// component is canonized on its own, exactly as it would be alone, and the
    /// record lists them in the order of their canonical forms. The atom
    /// invariants decide first, the component holding the highest-ranked atom
    /// leading as it did when nauty labelled the record whole (`Cl.CC`,
    /// `O.O=C(NC)C`), and the canonical SMILES decide between components no
    /// invariant tells apart, such as two diastereomers.
    ///
    /// Labelled whole, the record asked more of nauty than any of its parts do.
    /// Colour refinement cannot tell a cyclopropane carbon from a cyclohexane
    /// one -- each has two ring neighbours and two hydrogens -- so with rings
    /// of several sizes side by side the search had to try which ring each atom
    /// it individualized sat in, and every further set of four sizes multiplied
    /// the time by ten. PubChem's CID 157779877, 57 small rings and
    /// heterocycles, ran for hours. And a component's labelling, and with it
    /// its SMILES, depended on what else the record held.
    ///
    /// The automorphisms reported are each component's, moved to where the
    /// component now sits, and a swap of each neighbouring pair of components
    /// that are the same compound, which together give every permutation of
    /// them.
    fn canonize_each_component<T: Molecule + Clone + ToSMILES>(
        &mut self,
        molecule: T,
        components: &[Vec<usize>],
    ) -> T {
        struct Part<T> {
            canonical: T,
            origins: Vec<usize>,
            heavy: usize,
            labels: Vec<AtomInvariant>,
            smiles: Option<String>,
            automorphisms: Vec<Vec<usize>>,
            graph_automorphisms: Vec<Vec<usize>>,
        }
        let count = molecule.len();
        let mut empty = molecule.clone();
        while empty.len() > 0 {
            empty.pop_atom();
        }
        let mut place = vec![0; count];
        let mut parts: Vec<Part<T>> = Vec::with_capacity(components.len());
        for component in components {
            let alone = component_alone(&molecule, &empty, component, &mut place);
            let canonical = self.canonize_in_the_order_given(alone);
            let origins = canonical.atom_classes().clone().unwrap_or_default();
            let heavy = (0..canonical.len())
                .filter(|&atom| canonical.is_skeleton_atom(atom))
                .count();
            let labels = (0..heavy)
                .map(|atom| canonical.get_atom_invariant(atom))
                .collect();
            parts.push(Part {
                canonical,
                origins,
                heavy,
                labels,
                smiles: None,
                automorphisms: std::mem::take(&mut self.automorphisms),
                graph_automorphisms: std::mem::take(&mut self.graph_automorphisms),
            });
        }

        // Invariants along each canonical order, highest first; the SMILES only
        // where those tie, without the atom classes, which are no part of the
        // canonical form.
        let mut order: Vec<usize> = (0..parts.len()).collect();
        order.sort_by(|&left, &right| parts[right].labels.cmp(&parts[left].labels));
        let mut start = 0;
        while start < order.len() {
            let end = start
                + order[start..]
                    .iter()
                    .take_while(|&&part| parts[part].labels == parts[order[start]].labels)
                    .count();
            if end - start > 1 {
                for &part in &order[start..end] {
                    let mut written = parts[part].canonical.clone();
                    *written.atom_classes_mut() = None;
                    parts[part].smiles = Some(written.to_smiles());
                }
                order[start..end]
                    .sort_by(|&left, &right| parts[left].smiles.cmp(&parts[right].smiles));
            }
            start = end;
        }

        // Heavy atoms first, component by component, then the hydrogens the
        // same way, as a single molecule's canonical order has them.
        let mut final_order = Vec::with_capacity(count);
        let mut heavy_at = Vec::with_capacity(order.len());
        for &part in &order {
            heavy_at.push(final_order.len());
            final_order.extend_from_slice(&parts[part].origins[..parts[part].heavy]);
        }
        let heavy_total = final_order.len();
        let mut light_at = Vec::with_capacity(order.len());
        for &part in &order {
            light_at.push(final_order.len());
            final_order.extend_from_slice(&parts[part].origins[parts[part].heavy..]);
        }
        let mut record = molecule;
        reorder_molecule(&mut record, &final_order);
        // Each atom's neighbours keep their order, so a tag reads the same in
        // the record as in its component -- and the component's is the one to
        // keep, since canonizing it may have settled a tag the reordering
        // alone does not reproduce, such as a free centre written `@`.
        if let Some(classes) = record.chiral_classes_mut() {
            for (slot, &part) in order.iter().enumerate() {
                let part = &parts[part];
                let Some(own) = part.canonical.chiral_classes() else {
                    continue;
                };
                for (atom, &class) in own.iter().enumerate() {
                    let at = if atom < part.heavy {
                        heavy_at[slot] + atom
                    } else {
                        light_at[slot] + atom - part.heavy
                    };
                    classes[at] = class;
                }
            }
        }

        let identity: Vec<usize> = (0..heavy_total).collect();
        let shifted = |permutations: &[Vec<usize>], at: usize| -> Vec<Vec<usize>> {
            permutations
                .iter()
                .map(|permutation| {
                    let mut full = identity.clone();
                    for (atom, &image) in permutation.iter().enumerate() {
                        full[at + atom] = at + image;
                    }
                    full
                })
                .collect()
        };
        self.automorphisms.clear();
        self.graph_automorphisms.clear();
        for (slot, &part) in order.iter().enumerate() {
            let automorphisms = shifted(&parts[part].automorphisms, heavy_at[slot]);
            let graph_automorphisms = shifted(&parts[part].graph_automorphisms, heavy_at[slot]);
            self.automorphisms.extend(automorphisms);
            self.graph_automorphisms.extend(graph_automorphisms);
        }
        for slot in 1..order.len() {
            let (left, right) = (&parts[order[slot - 1]], &parts[order[slot]]);
            if left.heavy == 0 || left.labels != right.labels || left.smiles != right.smiles {
                continue;
            }
            let mut swap = identity.clone();
            for atom in 0..left.heavy {
                swap[heavy_at[slot - 1] + atom] = heavy_at[slot] + atom;
                swap[heavy_at[slot] + atom] = heavy_at[slot - 1] + atom;
            }
            self.automorphisms.push(swap.clone());
            self.graph_automorphisms.push(swap);
        }
        record
    }

    /// The automorphisms of the molecule this canonizer last canonized, as
    /// permutations of its *canonical* heavy-atom positions.
    ///
    /// A canonical labelling is unique as a labelling, but a symmetric graph
    /// has several equally canonical ways to attach data that the labelling
    /// cannot see. Hydrogen tartrate is the case that made this necessary: its
    /// erased skeleton is symmetric, so nothing in the graph says which of the
    /// two carboxyls carries the mobile hydrogen and which the charge, and the
    /// answer fell to the order the atoms happened to arrive in. A caller
    /// holding such data can use these to choose among the possibilities
    /// deterministically -- the same use
    /// `canonicalize_chirality_under_automorphisms` already makes of them for
    /// stereocentre tags.
    ///
    /// Empty when the molecule is asymmetric, which is the usual case.
    pub fn last_automorphisms(&self) -> &[Vec<usize>] {
        &self.automorphisms
    }

    /// The symmetries of the *graph* the canonizer last saw, in the canonical
    /// order it settled on.
    ///
    /// [`Canonizer::last_automorphisms`] reports what survives the stereo
    /// colouring, which is what a labelling is unique up to. That is the wrong
    /// group for data the graph does not carry -- which of two carboxyls holds
    /// a mobile hydrogen, say. Erasure took the hydrogen out of the graph, so
    /// the freedom in putting it back is the freedom the *graph* has, and
    /// colouring by a stereocentre's tag narrows the labelling without
    /// narrowing that. Reading the smaller group is how a hexaric acid's
    /// hydrogen came to move from one end of the chain to the other on every
    /// pass: the symmetry that made the two ends interchangeable had been
    /// coloured away, so nothing was left to choose between them but the order
    /// the atoms arrived in.
    pub fn last_graph_automorphisms(&self) -> &[Vec<usize>] {
        &self.graph_automorphisms
    }

    /// [`tautomer_key`](crate::molecule::tautomer::tautomer_key), reusing this
    /// canonizer's buffers.
    ///
    /// The key every tautomer of `mol` shares, for deduplicating a registry or
    /// splitting a dataset without counting one compound twice. See
    /// [`crate::molecule::tautomer`] for what the string means and what it does
    /// not promise.
    ///
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::graph_algorithms::mol_canonization::Canonizer;
    /// use oxidane::molecule::tautomer::TautomerRules;
    ///
    /// let mut canonizer = Canonizer::new();
    /// let rules = TautomerRules::new();
    /// let keto = MolecularGraph::from_smiles_single("O=c1cccc[nH]1").unwrap();
    /// let enol = MolecularGraph::from_smiles_single("Oc1ccccn1").unwrap();
    /// assert_eq!(
    ///     canonizer.tautomer_key(&keto, &rules),
    ///     canonizer.tautomer_key(&enol, &rules)
    /// );
    /// ```
    pub fn tautomer_key<T: Molecule + Clone + ToSMILES>(
        &mut self,
        mol: &T,
        rules: &crate::molecule::tautomer::TautomerRules,
    ) -> String {
        crate::molecule::tautomer::tautomer_key_with(self, mol, rules)
    }

    /// [`canonicalize_and_sort_smiles`], reusing this canonizer's buffers.
    pub fn canonical_smiles(
        &mut self,
        smiles: &str,
        with_sorting: bool,
    ) -> Result<String, SMILESParseError> {
        let mut mols = MolecularGraph::from_smiles(smiles)?;
        if mols.len() == 1 {
            return Ok(self.canonize_perceived(mols.remove(0)).to_smiles());
        }
        let mut canonical_smiles: Vec<String> = mols
            .into_iter()
            .map(|mol| self.canonize_perceived(mol).to_smiles())
            .collect();
        canonical_smiles.sort();
        let _ = with_sorting;
        Ok(canonical_smiles.join("."))
    }
}

/// `component` of `molecule` as a molecule of its own, built on `empty` (the
/// molecule with its atoms popped), its atoms in the order given, and the atom
/// classes holding each atom's place in `molecule`. `place` is scratch, one
/// slot per atom of `molecule`.
///
/// Built field by field rather than with [`reorder_molecule`], which carries
/// every atom of the record along and works out every stereo tag across all
/// of it -- once per component, so a record of many small molecules cost the
/// square of their number: twenty-four ethanes and ten salts beside them took
/// 3.5 ms for a key their parts take 0.5 ms for. No tag needs working out
/// here. `component` is sorted and nothing outside it is bonded to it, so each
/// atom's neighbours come in the same order alone as in the record, and that
/// order is what the tags are read against.
fn component_alone<T: Molecule + Clone>(
    molecule: &T,
    empty: &T,
    component: &[usize],
    place: &mut [usize],
) -> T {
    for (index, &atom) in component.iter().enumerate() {
        place[atom] = index;
    }
    let mut alone = empty.clone();
    *alone.atomic_numbers_mut() = component
        .iter()
        .map(|&atom| molecule.atomic_numbers()[atom])
        .collect();
    *alone.charges_mut() = component
        .iter()
        .map(|&atom| molecule.charges()[atom])
        .collect();
    *alone.radical_states_mut() = component
        .iter()
        .map(|&atom| molecule.radical_states()[atom])
        .collect();
    *alone.atom_bonds_mut() = component
        .iter()
        .map(|&atom| {
            let mut bonds = molecule.atom_bonds()[atom];
            for bond in &mut bonds {
                bond.target = place[bond.target()];
            }
            bonds
        })
        .collect();
    if let Some(isotopes) = molecule.isotopes() {
        *alone.isotopes_mut() = Some(component.iter().map(|&atom| isotopes[atom]).collect());
    }
    if let (Some(classes), Some(own)) = (molecule.chiral_classes(), alone.chiral_classes_mut()) {
        own.extend(component.iter().map(|&atom| classes[atom]));
    }
    *alone.atom_classes_mut() = Some(component.to_vec());
    alone
}

thread_local! {
    /// The canonizer the free functions borrow, so existing callers get the
    /// buffer reuse without threading a handle through their signatures.
    static CANONIZER: std::cell::Cell<Canonizer> = std::cell::Cell::new(Canonizer::new());
}

/// Runs `f` against the thread's canonizer, taken out and put back so that
/// anything reachable from `f` which itself canonizes gets its own rather than
/// a double-borrow panic.
pub(crate) fn with_canonizer<R>(f: impl FnOnce(&mut Canonizer) -> R) -> R {
    let mut canonizer = CANONIZER.take();
    let result = f(&mut canonizer);
    CANONIZER.set(canonizer);
    result
}

/// Canonizes a molecule, returning a new instance with canonical atom ordering.
///
/// # Examples
///
/// ```
/// use oxidane::graph_algorithms::mol_canonization::canonize_mol;
/// use oxidane::io::{SMILESParser, ToSMILES};
///
/// let mol = SMILESParser::parse_smiles_single("[N+]([O-])([O-])=O.C(CC(c1ccc(Cl)cc1Cl)(C#N)C[n+]1cn[nH]c1)CC").unwrap();
/// let canonical_mol = canonize_mol(&mol);
/// // Canonization is deterministic: canonizing again gives the same SMILES
/// assert_eq!(
///     canonize_mol(&canonical_mol).to_smiles(),
///     canonical_mol.to_smiles()
/// );
/// ```
pub fn canonize_mol<T: Molecule + Clone + ToSMILES>(mol: &T) -> T {
    with_canonizer(|canonizer| canonizer.canonize(mol))
}

/// [`canonize_mol`] with the atom classes counted; see
/// [`Canonizer::canonize_with_atom_classes`].
pub fn canonize_mol_with_atom_classes<T: Molecule + Clone + ToSMILES>(mol: &T) -> T {
    with_canonizer(|canonizer| canonizer.canonize_with_atom_classes(mol))
}

/// [`canonize_mol`] for a molecule whose aromaticity has already been
/// perceived under the same model.
///
/// Perception is the single most expensive step in canonizing a molecule --
/// over a third of the time, and more than three times what the canonical
/// labelling itself costs -- and it is idempotent, so running it again on a
/// molecule that has just been through it is pure waste. Callers that parsed
/// the molecule themselves with the default options already have it done.
///
/// Not public: outside this module there is no way to know whether a molecule
/// has been perceived, and getting it wrong means canonizing the Kekule form
/// and the aromatic form to different strings. [`canonize_mol`] is the safe
/// entry point and stays that way.
fn canonize_perceived<T: Molecule + Clone + ToSMILES>(molecule: T) -> T {
    with_canonizer(|canonizer| canonizer.canonize_perceived(molecule))
}

/// [`canonize_mol`] for a molecule whose aromaticity has already been
/// perceived under the same model -- see [`Canonizer::canonize_perceived`] for
/// when that is true and what it costs to be wrong about it.
///
/// ```
/// use oxidane::prelude::*;
/// use oxidane::graph_algorithms::mol_canonization::{canonize_mol, canonize_mol_perceived};
///
/// // `from_smiles` perceives aromaticity, so this molecule is already done.
/// let molecule = MolecularGraph::from_smiles_single("C1=CC=CC=C1").unwrap();
/// assert_eq!(
///     canonize_mol_perceived(&molecule).to_smiles(),
///     canonize_mol(&molecule).to_smiles()
/// );
/// ```
pub fn canonize_mol_perceived<T: Molecule + Clone + ToSMILES>(mol: &T) -> T {
    canonize_perceived(mol.clone())
}

/// Canonizes a molecule in place, reordering its atoms according to canonical ranking.
///
/// # Examples
///
/// ```
/// use oxidane::graph_algorithms::mol_canonization::{canonize_mol, canonize_mol_inplace};
/// use oxidane::io::{SMILESParser, ToSMILES};
///
/// let mut mol = SMILESParser::parse_smiles_single("[N+]([O-])([O-])=O.C(CC(c1ccc(Cl)cc1Cl)(C#N)C[n+]1cn[nH]c1)CC").unwrap();
/// let canonical_mol = canonize_mol(&mol);
/// canonize_mol_inplace(&mut mol);
/// assert_eq!(mol.to_smiles(), canonical_mol.to_smiles());
/// ```
pub fn canonize_mol_inplace<T: Molecule + Clone + ToSMILES>(molecule: &mut T) {
    *molecule = with_canonizer(|canonizer| canonizer.canonize(molecule));
}

/// Each atom's chirality class as it reads in the molecule's *canonical* atom
/// ordering, returned in the molecule's own atom ordering.
///
/// A raw [`ChiralClass`] is a statement about one particular listing of an
/// atom's neighbours, so the same molecule written two ways gives different
/// tags for the same 3-D arrangement. Canonizing first removes that: the
/// canonical ordering depends only on the molecule, so the tags read off it
/// are a property of the structure. For instance these four SMILES all denote
/// the same octahedral cobalt and all come back as `OH(19)`:
///
/// ```rust
/// # use oxidane::prelude::*;
/// use oxidane::graph_algorithms::mol_canonization::canonical_chiral_classes;
/// use oxidane::molecule::chirality::ChiralClass;
///
/// for smiles in [
///     "[Co@OH18]([SH])([Br])([I])([CH3])([F])[Cl]",
///     "[I][Co@OH28]([Cl])([Br])([F])([CH3])[SH]",
///     "[Br][Co@OH2]([CH3])([I])([SH])([Cl])[F]",
/// ] {
///     let mol = MolecularGraph::from_smiles_single(smiles).unwrap();
///     let classes = canonical_chiral_classes(&mol);
///     assert!(classes.iter().any(|&c| c == ChiralClass::OH(19)), "{smiles}");
/// }
/// ```
///
/// This is what lets stereochemistry that CIP does not describe — octahedral,
/// trigonal-bipyramidal, square-planar and allene centres — still be compared
/// between molecules.
///
/// Canonization is not cheap, so callers that only need this for the rare
/// higher-order classes should check whether the molecule has any first.
/// The molecule in its canonical form, paired with `original_of[canonical] =
/// the atom it came from`.
///
/// Same tracer trick as [`canonical_chiral_classes`]: atom classes are not
/// part of `get_atom_invariant`, so numbering each atom with its own index
/// cannot influence which canonical ordering is chosen, and
/// [`reorder_molecule`] carries the tags along with their atoms.
///
/// Useful where a stereo tag has to be *read* rather than merely compared:
/// the canonical form is one fixed ordering per structure, so a tag has a
/// definite meaning there even when it has none against the atom's own bond
/// list.
pub fn canonical_form_with_origins<T: Molecule + Clone + ToSMILES>(
    mol: &T,
) -> Option<(T, Vec<usize>)> {
    let atom_count = mol.atomic_numbers().len();
    let mut tagged = mol.clone();
    *tagged.atom_classes_mut() = Some((0..atom_count).collect());
    let canonical = canonize_mol(&tagged);
    let origins = canonical.atom_classes().clone()?;
    if origins.len() != atom_count {
        return None;
    }
    Some((canonical, origins))
}

pub fn canonical_chiral_classes<T: Molecule + Clone + ToSMILES>(mol: &T) -> Vec<ChiralClass> {
    let atom_count = mol.atomic_numbers().len();
    let mut result = vec![ChiralClass::None; atom_count];
    if mol.chiral_classes().is_none() {
        return result;
    }

    // Tag every atom with its own index so the canonical ordering can be
    // mapped back. Atom classes are not part of `get_atom_invariant`, so
    // tagging cannot influence which ordering canonization picks, and
    // `reorder_molecule` carries them along with their atoms.
    let mut tagged = mol.clone();
    *tagged.atom_classes_mut() = Some((0..atom_count).collect());
    let canonical = canonize_mol(&tagged);

    let (Some(tags), Some(classes)) =
        (canonical.atom_classes().clone(), canonical.chiral_classes())
    else {
        return result;
    };
    for (canonical_index, &original_index) in tags.iter().enumerate() {
        if let (Some(slot), Some(&class)) =
            (result.get_mut(original_index), classes.get(canonical_index))
        {
            *slot = class;
        }
    }
    result
}

#[derive(Debug, PartialEq, Eq)]
enum CanonizationError {
    InvalidInput,
}

/// The largest group of configuration symmetries that is listed element by
/// element. Listing costs the group order times the number of moving stereo
/// elements; above this the configuration is labelled with gadgets
/// ([`stereo_gadgets`]), whose cost does not grow with the group order. A
/// gadget labelling of a drug-sized molecule costs about as much as listing a
/// thousand group elements (ChEMBL timings, `docs/CANONICAL_STEREO.md` §6.3).
const LARGEST_ENUMERATED_STEREO_GROUP: u128 = 1 << 10;

/// A stereo element: a centre (tetrahedral, allene, square-planar,
/// trigonal-bipyramidal or octahedral, by the class on the atom) or a double
/// bond with a stated geometry, its ends in ascending order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum StereoElement {
    Centre(usize),
    Bond(usize, usize),
}

impl StereoElement {
    /// The atoms that carry the element's class.
    fn atoms(self) -> impl Iterator<Item = usize> {
        let (first, second) = match self {
            StereoElement::Centre(centre) => (centre, None),
            StereoElement::Bond(left, right) => (left, Some(right)),
        };
        std::iter::once(first).chain(second)
    }
}

fn is_cis_trans(class: ChiralClass) -> bool {
    matches!(
        class,
        ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
    )
}

/// The stereo elements among the first `heavy` atoms, centres before bonds.
fn stereo_elements<T: Molecule>(molecule: &T, heavy: usize) -> Vec<StereoElement> {
    let mut elements = Vec::new();
    for atom in 0..heavy {
        match molecule.get_chiral_class(atom) {
            ChiralClass::None => {}
            class if is_cis_trans(class) => {
                for bond in &molecule.atom_bonds()[atom] {
                    let partner = bond.target();
                    if bond.bond_order() == BondOrder::Double
                        && atom < partner
                        && partner < heavy
                        && is_cis_trans(molecule.get_chiral_class(partner))
                    {
                        elements.push(StereoElement::Bond(atom, partner));
                    }
                }
            }
            _ => elements.push(StereoElement::Centre(atom)),
        }
    }
    elements
}

/// How many configurations the element has: two for a tetrahedral centre, an
/// allene and a double bond, and one per SMILES class number for the
/// polyhedral centres.
fn configuration_count<T: Molecule>(molecule: &T, element: StereoElement) -> u8 {
    match element {
        StereoElement::Bond(..) => 2,
        StereoElement::Centre(centre) => match molecule.get_chiral_class(centre) {
            ChiralClass::SP(_) => SP_VERTEX_TABLE.len() as u8,
            ChiralClass::TB(_) => TB_VERTEX_TABLE.len() as u8,
            ChiralClass::OH(_) => OH_VERTEX_TABLE.len() as u8,
            _ => 2,
        },
    }
}

/// The element's configuration as a number below [`configuration_count`],
/// read against the current numbering. A double bond's is the parity of its
/// two ends' classes, since inverting either end inverts the geometry.
fn read_configuration<T: Molecule>(molecule: &T, element: StereoElement) -> u8 {
    match element {
        StereoElement::Bond(left, right) => {
            let clockwise =
                |atom| molecule.get_chiral_class(atom) == ChiralClass::CisTransClockwise;
            u8::from(clockwise(left) != clockwise(right))
        }
        StereoElement::Centre(centre) => match molecule.get_chiral_class(centre) {
            ChiralClass::TH(n)
            | ChiralClass::AL(n)
            | ChiralClass::SP(n)
            | ChiralClass::TB(n)
            | ChiralClass::OH(n) => n.saturating_sub(1),
            ChiralClass::Clockwise => 1,
            _ => 0,
        },
    }
}

/// Sets the element's configuration, keeping the kind of class it has.
fn write_configuration<T: Molecule>(molecule: &mut T, element: StereoElement, value: u8) {
    let current = |atom| molecule.get_chiral_class(atom);
    let (atom, class) = match element {
        StereoElement::Bond(left, right) => {
            let right_clockwise = current(right) == ChiralClass::CisTransClockwise;
            let left_clockwise = (value == 1) != right_clockwise;
            let class = if left_clockwise {
                ChiralClass::CisTransClockwise
            } else {
                ChiralClass::CisTransCounterclockwise
            };
            (left, class)
        }
        StereoElement::Centre(centre) => {
            let class = match current(centre) {
                ChiralClass::TH(_) => ChiralClass::TH(value + 1),
                ChiralClass::AL(_) => ChiralClass::AL(value + 1),
                ChiralClass::SP(_) => ChiralClass::SP(value + 1),
                ChiralClass::TB(_) => ChiralClass::TB(value + 1),
                ChiralClass::OH(_) => ChiralClass::OH(value + 1),
                _ if value == 1 => ChiralClass::Clockwise,
                _ => ChiralClass::Counterclockwise,
            };
            (centre, class)
        }
    };
    if let Some(classes) = molecule.chiral_classes_mut() {
        classes[atom] = class;
    }
}

/// The skeleton atoms whose places decide the element's configuration: the
/// centre and its neighbours; for an allene also the four atoms on its ends;
/// for a double bond both ends and their neighbours.
fn configuration_support<T: Molecule>(
    molecule: &T,
    element: StereoElement,
    heavy: usize,
) -> Vec<usize> {
    let neighbours = |atom: usize| molecule.atom_bonds()[atom].iter().map(|bond| bond.target());
    let mut support: Vec<usize> = element.atoms().collect();
    for atom in element.atoms() {
        support.extend(neighbours(atom));
    }
    if let StereoElement::Centre(centre) = element
        && matches!(molecule.get_chiral_class(centre), ChiralClass::AL(_))
    {
        for end in neighbours(centre).collect::<Vec<_>>() {
            support.extend(neighbours(end));
        }
    }
    support.retain(|&atom| atom < heavy);
    support.sort_unstable();
    support.dedup();
    support
}

/// `a · b`: apply `a`, then `b`.
fn compose(first: &[usize], then: &[usize]) -> Vec<usize> {
    first.iter().map(|&x| then[x]).collect()
}

fn invert_permutation(permutation: &[usize]) -> Vec<usize> {
    let mut inverse = vec![0; permutation.len()];
    for (x, &y) in permutation.iter().enumerate() {
        inverse[y] = x;
    }
    inverse
}

/// Extends a permutation of the skeleton atoms that is a symmetry of the
/// labelled graph to all atoms: the hydrogens of an atom go to those of its
/// image, matched in order of isotope and index. `None` if an atom and its
/// image differ in their hydrogens, which a symmetry of the coloured graph
/// rules out.
fn extend_to_hydrogens<T: Molecule>(
    molecule: &T,
    skeleton: &[usize],
    hydrogens: &[Vec<usize>],
) -> Option<Vec<usize>> {
    let mut full: Vec<usize> = (0..molecule.len()).collect();
    full[..skeleton.len()].copy_from_slice(skeleton);
    for (atom, own) in hydrogens.iter().enumerate() {
        let image = &hydrogens[skeleton[atom]];
        if own.len() != image.len() {
            return None;
        }
        for (&from, &to) in own.iter().zip(image) {
            full[from] = to;
        }
    }
    Some(full)
}

/// The terminal hydrogens of each skeleton atom, by isotope and then index.
fn hydrogens_by_atom<T: Molecule>(molecule: &T, heavy: usize) -> Vec<Vec<usize>> {
    let isotope = |atom: usize| {
        molecule
            .isotopes()
            .and_then(|isotopes| isotopes.get(atom).copied())
            .unwrap_or(0)
    };
    (0..heavy)
        .map(|atom| {
            let mut own: Vec<usize> = molecule.atom_bonds()[atom]
                .iter()
                .map(|bond| bond.target())
                .filter(|&neighbour| neighbour >= heavy)
                .collect();
            own.sort_unstable_by_key(|&hydrogen| (isotope(hydrogen), hydrogen));
            own
        })
        .collect()
}

/// The molecule renumbered by `full`: atom `x` moves to `full[x]`.
fn renumbered<T: Molecule + Clone + ToSMILES>(molecule: &T, full: &[usize]) -> T {
    let mut copy = molecule.clone();
    reorder_molecule(&mut copy, &invert_permutation(full));
    copy
}

/// How the symmetries of the labelled graph act on the configurations of the
/// stereo elements they move.
///
/// A point is an element with one of its configurations. Renumbering the
/// molecule by a symmetry σ leaves the graph as it is and gives each element
/// σ(e) the configuration that e had, read against the new numbering; that
/// maps the points of e onto those of σ(e). It is computed by renumbering
/// with [`reorder_molecule`], the routine that writes the canonical form, so no
/// parity rule is stated twice.
struct ConfigurationAction {
    /// The elements some symmetry moves or changes, in canonical order.
    elements: Vec<StereoElement>,
    /// The first point of each element, and the number of points after the
    /// last.
    offsets: Vec<usize>,
    /// Each symmetry on all atoms, and on the points.
    generators: Vec<(Vec<usize>, Vec<u32>)>,
}

impl ConfigurationAction {
    fn degree(&self) -> usize {
        self.offsets[self.elements.len()]
    }

    /// The element and configuration of a point.
    fn element_of(&self, point: usize) -> (usize, u8) {
        let element = self.offsets.partition_point(|&offset| offset <= point) - 1;
        (element, (point - self.offsets[element]) as u8)
    }

    /// The configuration vector that a group element, as a point permutation,
    /// makes of `current`.
    fn image(&self, permutation: &[u32], current: &[u8]) -> Vec<u8> {
        let mut image = vec![0; current.len()];
        for (element, &value) in current.iter().enumerate() {
            let (target, configuration) =
                self.element_of(permutation[self.offsets[element] + value as usize] as usize);
            image[target] = configuration;
        }
        image
    }

    fn fixes(&self, permutation: &[u32], element: usize) -> bool {
        let point = permutation[self.offsets[element]] as usize;
        (self.offsets[element]..self.offsets[element + 1]).contains(&point)
    }
}

/// The action of `symmetries` (permutations of the skeleton atoms of a
/// molecule in canonical order) on its stereo configurations, or `None` when
/// it cannot be read off consistently, in which case the caller falls back to
/// gadgets.
fn configuration_action<T: Molecule + Clone + ToSMILES>(
    molecule: &T,
    symmetries: &[Vec<usize>],
    heavy: usize,
) -> Option<ConfigurationAction> {
    let all = stereo_elements(molecule, heavy);
    let hydrogens = hydrogens_by_atom(molecule, heavy);
    let supports: Vec<Vec<usize>> = all
        .iter()
        .map(|&element| configuration_support(molecule, element, heavy))
        .collect();
    let counts: Vec<u8> = all
        .iter()
        .map(|&element| configuration_count(molecule, element))
        .collect();
    let index: FxHashMap<StereoElement, usize> =
        all.iter().enumerate().map(|(i, &e)| (e, i)).collect();
    let map_element = |element: StereoElement, permutation: &[usize]| match element {
        StereoElement::Centre(centre) => StereoElement::Centre(permutation[centre]),
        StereoElement::Bond(left, right) => {
            let (a, b) = (permutation[left], permutation[right]);
            StereoElement::Bond(a.min(b), a.max(b))
        }
    };
    // For each symmetry: the point map of every element whose support it
    // moves, as (element, configuration) -> (element, configuration).
    let mut actions = Vec::with_capacity(symmetries.len());
    let mut moving = vec![false; all.len()];
    for symmetry in symmetries {
        let full = extend_to_hydrogens(molecule, symmetry, &hydrogens)?;
        let touched: Vec<usize> = (0..all.len())
            .filter(|&i| supports[i].iter().any(|&atom| symmetry[atom] != atom))
            .collect();
        let mut map: FxHashMap<(usize, u8), (usize, u8)> = FxHashMap::default();
        let widest = touched.iter().map(|&i| counts[i]).max().unwrap_or(0);
        for round in 0..widest {
            let mut configured = molecule.clone();
            for &i in &touched {
                write_configuration(&mut configured, all[i], round % counts[i]);
            }
            let moved = renumbered(&configured, &full);
            for &i in &touched {
                let target = *index.get(&map_element(all[i], symmetry))?;
                let value = read_configuration(&moved, all[target]);
                let from = (i, round % counts[i]);
                if from != (target, value) {
                    moving[i] = true;
                }
                map.insert(from, (target, value));
            }
        }
        actions.push((full, map));
    }
    let elements: Vec<usize> = (0..all.len()).filter(|&i| moving[i]).collect();
    let mut position = vec![usize::MAX; all.len()];
    let mut offsets = Vec::with_capacity(elements.len() + 1);
    let mut degree = 0;
    for (place, &i) in elements.iter().enumerate() {
        position[i] = place;
        offsets.push(degree);
        degree += counts[i] as usize;
    }
    offsets.push(degree);
    let mut generators = Vec::with_capacity(actions.len());
    for (full, map) in actions {
        let mut points: Vec<u32> = (0..degree as u32).collect();
        let mut hit = vec![false; degree];
        for (place, &i) in elements.iter().enumerate() {
            for value in 0..counts[i] {
                let (target, image) = map.get(&(i, value)).copied().unwrap_or((i, value));
                if position[target] == usize::MAX || image >= counts[target] {
                    return None;
                }
                let point = offsets[position[target]] + image as usize;
                if std::mem::replace(&mut hit[point], true) {
                    return None;
                }
                points[offsets[place] + value as usize] = point as u32;
            }
        }
        generators.push((full, points));
    }
    Some(ConfigurationAction {
        elements: elements.iter().map(|&i| all[i]).collect(),
        offsets,
        generators,
    })
}

/// What the configuration symmetries decide for a molecule in plain canonical
/// order.
enum StereoChoice {
    /// The configuration is settled and the molecule is in canonical order;
    /// these are the symmetries that keep the configuration, on skeleton
    /// atoms.
    Chosen(Vec<Vec<usize>>),
    /// These descriptors carry no information and go; label again.
    Remove(Vec<StereoElement>),
}

/// The elements whose descriptors can go together without losing
/// information, given which configurations of each element are reached from
/// the current one by group elements, and which elements those fix.
///
/// An element is a candidate when every other configuration of it is reached
/// with the rest unchanged; a candidate goes when each such configuration is
/// reached by a group element that maps every other candidate to itself
/// (`docs/CANONICAL_STEREO.md` §7.2).
fn removable(
    counts: &[u8],
    current: &[u8],
    mut reaches: impl FnMut(usize, u8, &dyn Fn(usize) -> bool) -> bool,
) -> Vec<usize> {
    let elements = current.len();
    let others = |element: usize| (0..counts[element]).filter(move |&c| c != current[element]);
    let candidates: Vec<usize> = (0..elements)
        .filter(|&element| others(element).all(|c| reaches(element, c, &|_| false)))
        .collect();
    candidates
        .iter()
        .copied()
        .filter(|&element| {
            others(element).all(|c| {
                reaches(element, c, &|other| {
                    other != element && candidates.contains(&other)
                })
            })
        })
        .collect()
}

/// Settles the stereo configuration of a molecule in plain canonical order
/// whose graph has the symmetries `symmetries`; see
/// `docs/CANONICAL_STEREO.md` §7.
///
/// The canonical configuration is the lexicographically smallest image of
/// the current one under the group, elements in canonical order. When
/// `settle` is set, descriptors whose removal loses no information are
/// reported first.
fn choose_configuration<T: Molecule + Clone + ToSMILES>(
    molecule: &mut T,
    symmetries: &[Vec<usize>],
    heavy: usize,
    scratch: &mut CanonizationScratch,
    settle: bool,
    atom_classes: bool,
) -> Result<StereoChoice, CanonizationError> {
    let Some(action) = configuration_action(molecule, symmetries, heavy) else {
        let elements = stereo_elements(molecule, heavy);
        return choose_configuration_with_gadgets(
            molecule,
            &elements,
            scratch,
            settle,
            atom_classes,
        );
    };
    if action.elements.is_empty() {
        return Ok(StereoChoice::Chosen(symmetries.to_vec()));
    }
    let degree = action.degree();
    let point_generators: Vec<Vec<u32>> = action
        .generators
        .iter()
        .map(|(_, points)| points.clone())
        .collect();
    let order = canonaut::group::PermutationGroup::from_generators(degree, &point_generators)
        .order()
        .unwrap_or(u128::MAX);
    if order > LARGEST_ENUMERATED_STEREO_GROUP {
        return choose_configuration_with_gadgets(
            molecule,
            &action.elements,
            scratch,
            settle,
            atom_classes,
        );
    }

    // Every element of the group on the points, each with one symmetry of
    // the graph that induces it.
    let identity_points: Vec<u32> = (0..degree as u32).collect();
    let identity_atoms: Vec<usize> = (0..molecule.len()).collect();
    let mut group: Vec<(Vec<u32>, Vec<usize>)> = vec![(identity_points.clone(), identity_atoms)];
    let mut seen: FxHashMap<Vec<u32>, usize> = FxHashMap::default();
    seen.insert(identity_points, 0);
    let mut next = 0;
    while next < group.len() {
        for (full, points) in &action.generators {
            let composed: Vec<u32> = group[next].0.iter().map(|&x| points[x as usize]).collect();
            if !seen.contains_key(&composed) {
                let atoms = compose(&group[next].1, full);
                seen.insert(composed.clone(), group.len());
                group.push((composed, atoms));
            }
        }
        next += 1;
    }

    let current: Vec<u8> = action
        .elements
        .iter()
        .map(|&element| read_configuration(molecule, element))
        .collect();
    let images: Vec<Vec<u8>> = group
        .iter()
        .map(|(points, _)| action.image(points, &current))
        .collect();

    if settle {
        let counts: Vec<u8> = action
            .elements
            .iter()
            .map(|&element| configuration_count(molecule, element))
            .collect();
        // The group elements that change exactly one element, by element and
        // the configuration they give it.
        let mut changing: FxHashMap<(usize, u8), Vec<usize>> = FxHashMap::default();
        for (member, image) in images.iter().enumerate() {
            let mut changed = (0..current.len()).filter(|&e| image[e] != current[e]);
            if let (Some(element), None) = (changed.next(), changed.next()) {
                changing
                    .entry((element, image[element]))
                    .or_default()
                    .push(member);
            }
        }
        let removed = removable(&counts, &current, |element, value, must_fix| {
            changing.get(&(element, value)).is_some_and(|members| {
                members.iter().any(|&member| {
                    (0..current.len())
                        .all(|other| !must_fix(other) || action.fixes(&group[member].0, other))
                })
            })
        });
        if !removed.is_empty() {
            return Ok(StereoChoice::Remove(
                removed.iter().map(|&e| action.elements[e]).collect(),
            ));
        }
    }

    let best = (0..group.len())
        .min_by(|&a, &b| images[a].cmp(&images[b]).then(a.cmp(&b)))
        .unwrap_or(0);

    // The symmetries of the graph that keep the chosen configuration
    // (Schreier's lemma over the orbit of the current configuration), moved
    // into the order the renumbering gives.
    let mut transversal: FxHashMap<&[u8], usize> = FxHashMap::default();
    let mut representatives = Vec::new();
    for (member, image) in images.iter().enumerate() {
        transversal.entry(image.as_slice()).or_insert_with(|| {
            representatives.push(member);
            member
        });
    }
    let into_chosen = &group[best].1;
    let back = invert_permutation(into_chosen);
    let mut stabilizer: Vec<Vec<u32>> = Vec::new();
    let mut held = canonaut::group::PermutationGroup::from_generators(heavy, &[]);
    for &member in &representatives {
        let (points, atoms) = &group[member];
        for (full, generator_points) in &action.generators {
            let composed: Vec<u32> = points
                .iter()
                .map(|&x| generator_points[x as usize])
                .collect();
            let landing = action.image(&composed, &current);
            let Some(&representative) = transversal.get(landing.as_slice()) else {
                continue;
            };
            let keeps_current = compose(
                &compose(atoms, full),
                &invert_permutation(&group[representative].1),
            );
            let keeps_chosen = compose(&compose(&back, &keeps_current), into_chosen);
            let skeleton: Vec<u32> = keeps_chosen[..heavy].iter().map(|&x| x as u32).collect();
            if held.contains(&skeleton) {
                continue;
            }
            stabilizer.push(skeleton);
            held = canonaut::group::PermutationGroup::from_generators(heavy, &stabilizer);
        }
    }
    let stabilizer = stabilizer
        .into_iter()
        .map(|p| p.into_iter().map(|x| x as usize).collect())
        .collect();
    if best != 0 {
        reorder_molecule(molecule, &back);
    }
    Ok(StereoChoice::Chosen(stabilizer))
}

/// Takes the descriptors of `elements` off the molecule.
fn clear_descriptors<T: Molecule>(molecule: &mut T, elements: &[StereoElement]) {
    if let Some(classes) = molecule.chiral_classes_mut() {
        for element in elements {
            for atom in element.atoms() {
                classes[atom] = ChiralClass::None;
            }
        }
    }
}

/// The plain labelling: the molecule is put in the order `indices` and
/// canonaut labels its coloured graph. The labelling (skeleton atoms only) is
/// left in `scratch.heavy_labeling`, the colouring in `scratch.colors`.
struct PlainLabelling {
    matrix: Vec<usize>,
    words_per_vertex: usize,
    number_of_vertices: usize,
    number_of_heavy_atoms: usize,
    /// Generators of the automorphism group, on the vertices in the order
    /// `indices` gave.
    generators: Vec<Vec<u32>>,
}

fn label_plain<T: Molecule + ToSMILES + Clone>(
    molecule: &mut T,
    indices: &[usize],
    labels: &[AtomInvariant],
    scratch: &mut CanonizationScratch,
) -> Result<PlainLabelling, CanonizationError> {
    reorder_molecule(molecule, indices);

    // `labels` is in the original atom order, but the molecule has just been
    // reordered by `indices`; reorder the labels to match so the colouring
    // partition lines up with the graph's vertex order.
    let sorted_labels = &mut scratch.sorted_labels;
    sorted_labels.clear();
    sorted_labels.extend(indices.iter().map(|&i| labels[i].clone()));

    let Some((adjacency_matrix, partition, number_of_heavy_atoms)) =
        molecule.prepare_canonization(sorted_labels)
    else {
        return Err(CanonizationError::InvalidInput);
    };

    let number_of_vertices = adjacency_matrix.number_of_vertices;
    let words_per_vertex = adjacency_matrix.words_per_vertex;
    let matrix = adjacency_matrix.matrix;

    // canonaut takes a colouring as one colour per vertex and derives the cell
    // boundaries itself; `prepare_canonization` hands back nauty's `ptn` form
    // -- a 0 after the last vertex of each cell -- over a vertex order that is
    // already grouped by colour. Numbering the cells along that order is the
    // same partition, and because the colours then rise with the vertex index,
    // canonaut's sort of the vertices by (colour, vertex) leaves the order
    // untouched.
    //
    // The colouring has to be passed: canonizing the uncoloured graph would
    // leave atom order undetermined for graph-symmetric molecules whose
    // symmetry is broken only by atom identity (e.g. a palindromic chain with
    // N on one end and O on the other).
    let colors = &mut scratch.colors;
    colors.clear();
    colors.reserve(number_of_vertices);
    let mut cell = 0u32;
    for &is_cell_end in partition.iter() {
        colors.push(cell);
        if is_cell_end == 0 {
            cell += 1;
        }
    }

    AUTOMORPHISM_GENERATORS.with(|generators| generators.borrow_mut().clear());
    scratch.manager.canonize_with_colors(&matrix, colors);

    // Nauty's output labeling is a permutation over all vertices, including the
    // virtual bond-order vertices appended after the heavy atoms in
    // `prepare_canonization`. Those virtual vertices are not guaranteed to occupy
    // only the tail positions of the canonical order, so we filter them out
    // instead of assuming the first `number_of_heavy_atoms` entries are all real atoms.
    let mut heavy_labeling = std::mem::take(&mut scratch.heavy_labeling);
    heavy_labeling.clear();
    heavy_labeling.extend(
        scratch
            .manager
            .labeling()
            .iter()
            .map(|x| *x as usize)
            .filter(|&x| x < number_of_heavy_atoms),
    );
    scratch.heavy_labeling = heavy_labeling;

    let generators = AUTOMORPHISM_GENERATORS.with(|g| std::mem::take(&mut *g.borrow_mut()));
    Ok(PlainLabelling {
        matrix,
        words_per_vertex,
        number_of_vertices,
        number_of_heavy_atoms,
        generators,
    })
}

/// Labels the molecule with the descriptors of `elements` built into the
/// graph ([`stereo_gadgets`]), and the atoms of the `k`-th element of
/// `individual` given a colour of their own, so that only isomorphisms that
/// map each of those elements to itself count. Elements are given in the
/// molecule's numbering on entry; the molecule is left in canonical order and
/// the symmetries of the extended graph are returned in that order.
fn label_with_gadgets<T: Molecule + ToSMILES + Clone>(
    molecule: &mut T,
    elements: &[StereoElement],
    individual: &[StereoElement],
    scratch: &mut CanonizationScratch,
    atom_classes: bool,
) -> Result<Vec<Vec<usize>>, CanonizationError> {
    let (indices, labels) = prepare_and_sort_indices_and_labels(molecule, &[], atom_classes);
    let place = invert_permutation(&indices);
    let plain = label_plain(molecule, &indices, &labels, scratch)?;
    let heavy = plain.number_of_heavy_atoms;
    let mut generators = plain.generators;
    if !generators.is_empty() {
        let mut encoded = molecule.clone();
        if let Some(classes) = encoded.chiral_classes_mut() {
            let mut keep = vec![false; classes.len()];
            for element in elements {
                for atom in element.atoms() {
                    keep[place[atom]] = true;
                }
            }
            for (class, keep) in classes.iter_mut().zip(keep) {
                if !keep {
                    *class = ChiralClass::None;
                }
            }
        }
        if let Some(gadgets) = stereo_gadgets(&encoded, heavy, plain.number_of_vertices) {
            let number_of_vertices = plain.number_of_vertices;
            let extended_count = number_of_vertices + gadgets.colours.len();
            let bits = usize::BITS as usize;
            let old_words = plain.words_per_vertex;
            let words = extended_count.div_ceil(bits);
            let mut extended =
                AdjacencyMatrix::new(vec![0; words * extended_count], words, extended_count);
            for row in 0..number_of_vertices {
                extended.matrix[row * words..row * words + old_words]
                    .copy_from_slice(&plain.matrix[row * old_words..(row + 1) * old_words]);
            }
            for &(a, b) in &gadgets.edges {
                extended.set(a, b);
                extended.set(b, a);
            }
            let colors = &scratch.colors;
            let first_gadget_cell = colors.iter().copied().max().unwrap_or(0) + 1;
            let mut kinds: Vec<(u8, u16)> = gadgets
                .colours
                .iter()
                .map(|&(kind, isotope)| (kind as u8, isotope))
                .collect();
            kinds.sort_unstable();
            kinds.dedup();
            let mut extended_colours = colors.clone();
            extended_colours.extend(gadgets.colours.iter().map(|&(kind, isotope)| {
                first_gadget_cell + kinds.binary_search(&(kind as u8, isotope)).unwrap_or(0) as u32
            }));
            let first_individual_cell = first_gadget_cell + kinds.len() as u32;
            for (k, element) in individual.iter().enumerate() {
                for atom in element.atoms() {
                    extended_colours[place[atom]] = first_individual_cell + k as u32;
                }
            }
            AUTOMORPHISM_GENERATORS.with(|g| g.borrow_mut().clear());
            scratch
                .manager
                .canonize_with_colors(&extended.matrix, &extended_colours);
            scratch.heavy_labeling = scratch
                .manager
                .labeling()
                .iter()
                .map(|x| *x as usize)
                .filter(|&x| x < heavy)
                .collect();
            generators = AUTOMORPHISM_GENERATORS.with(|g| std::mem::take(&mut *g.borrow_mut()));
            scratch.stereo_in_graph = true;
        }
    }
    let labeling = std::mem::take(&mut scratch.heavy_labeling);
    reorder_molecule(molecule, &labeling);
    let symmetries = conjugate_into_canonical_order(&generators, &labeling, heavy);
    scratch.heavy_labeling = labeling;
    Ok(symmetries)
}

/// [`choose_configuration`] for a group too large to list: the canonical
/// form comes from a gadget labelling of the moving elements, and each test
/// of the removal rule is a comparison of two such labellings, with the
/// elements that must stay in place coloured apart. Leaves the molecule in
/// canonical order unless descriptors are to go.
fn choose_configuration_with_gadgets<T: Molecule + ToSMILES + Clone>(
    molecule: &mut T,
    elements: &[StereoElement],
    scratch: &mut CanonizationScratch,
    settle: bool,
    atom_classes: bool,
) -> Result<StereoChoice, CanonizationError> {
    let mut reference = molecule.clone();
    let symmetries = label_with_gadgets(&mut reference, elements, &[], scratch, atom_classes)?;
    if settle {
        let counts: Vec<u8> = elements
            .iter()
            .map(|&element| configuration_count(molecule, element))
            .collect();
        let current: Vec<u8> = elements
            .iter()
            .map(|&element| read_configuration(molecule, element))
            .collect();
        let mut base: Option<(Vec<StereoElement>, T)> = None;
        let removed = removable(&counts, &current, |element, value, must_fix| {
            let individual: Vec<StereoElement> = (0..elements.len())
                .filter(|&other| must_fix(other))
                .map(|other| elements[other])
                .collect();
            let unchanged = match &base {
                Some((fixed, form)) if *fixed == individual => form.clone(),
                _ if individual.is_empty() => reference.clone(),
                _ => {
                    let mut form = molecule.clone();
                    if label_with_gadgets(&mut form, elements, &individual, scratch, atom_classes)
                        .is_err()
                    {
                        return false;
                    }
                    base = Some((individual.clone(), form.clone()));
                    form
                }
            };
            let mut changed = molecule.clone();
            write_configuration(&mut changed, elements[element], value);
            label_with_gadgets(&mut changed, elements, &individual, scratch, atom_classes).is_ok()
                && same_canonical_graph(&changed, &unchanged)
        });
        if !removed.is_empty() {
            return Ok(StereoChoice::Remove(
                removed.iter().map(|&e| elements[e]).collect(),
            ));
        }
    }
    *molecule = reference;
    Ok(StereoChoice::Chosen(symmetries))
}

/// One labelling of a molecule: the plain canonical numbering of its graph,
/// then its stereo configuration settled on that numbering
/// (`docs/CANONICAL_STEREO.md` §7). With `settle`, descriptors whose removal
/// loses no information are taken off first; each removal is followed by a
/// new plain labelling, since descriptor types colour the graph. Descriptors
/// only go, so this ends.
///
/// The symmetries reported are those of the graph that keep the
/// configuration, on the skeleton atoms in canonical order.
fn run_canonization<T: Molecule + ToSMILES + Clone>(
    molecule: &mut T,
    indices: &[usize],
    labels: &[AtomInvariant],
    scratch: &mut CanonizationScratch,
    report_automorphisms: Option<&mut Vec<Vec<usize>>>,
    settle: bool,
    atom_classes: bool,
) -> Result<(), CanonizationError> {
    let mut indices = indices.to_vec();
    let mut labels = labels.to_vec();
    scratch.stereo_in_graph = false;
    let kept = loop {
        let plain = label_plain(molecule, &indices, &labels, scratch)?;
        let heavy = plain.number_of_heavy_atoms;
        let labeling = std::mem::take(&mut scratch.heavy_labeling);
        reorder_molecule(molecule, &labeling);
        let symmetries = conjugate_into_canonical_order(&plain.generators, &labeling, heavy);
        scratch.heavy_labeling = labeling;
        let choice = if !molecule.is_chiral() || plain.generators.is_empty() {
            StereoChoice::Chosen(symmetries)
        } else if symmetries.len() != plain.generators.len() {
            // A symmetry that could not be written on the atoms alone: the
            // group read off the atoms would be incomplete.
            let elements = stereo_elements(molecule, heavy);
            choose_configuration_with_gadgets(molecule, &elements, scratch, settle, atom_classes)?
        } else {
            choose_configuration(molecule, &symmetries, heavy, scratch, settle, atom_classes)?
        };
        match choice {
            StereoChoice::Chosen(kept) => break kept,
            StereoChoice::Remove(elements) => {
                clear_descriptors(molecule, &elements);
                (indices, labels) =
                    prepare_and_sort_indices_and_labels(molecule, &[], atom_classes);
            }
        }
    };
    if let Some(report) = report_automorphisms {
        report.extend(kept);
    }
    Ok(())
}

/// Rewrites nauty's generators, which permute the pre-canonical vertices, as
/// permutations of the canonical heavy-atom positions.
///
/// A generator that moves a heavy atom onto one of the virtual bond-order
/// vertices is dropped: it says nothing about where an atom's data may go.
/// Whether perception left an atom out of an aromatic system it borders.
///
/// Asking whether perception is stable means perceiving a second time, and that
/// is a third of what canonizing costs -- worth paying only where the answer
/// can be no. It can be no where perception had a choice to make: an atom with
/// no aromatic bond of its own, bonded to two that have them, is a ring atom
/// left out of a system it borders, and whether it belongs is the kind of
/// question a fused polycyclic answers differently depending on where the walk
/// started. A graphene flake's carbonyl ring is such an atom; a peptide's
/// tryptophans, whose aromatic systems border `sp3` carbon and nothing else,
/// are not.
fn perception_had_a_choice_to_make<T: Molecule>(molecule: &T) -> bool {
    let aromatic: Vec<bool> = molecule
        .atom_bonds()
        .iter()
        .map(|bonds| {
            bonds
                .iter()
                .any(|bond| bond.bond_order() == BondOrder::Aromatic)
        })
        .collect();
    // A non-aromatic atom between two aromatic neighbours ...
    let atom_candidate = |atom: usize, bonds: &[crate::molecule::bond::BondTarget]| {
        !aromatic[atom]
            && bonds
                .iter()
                .filter(|bond| aromatic.get(bond.target()).copied().unwrap_or(false))
                .count()
                >= 2
    };
    // ... or a bond perception left out of a system it lies *inside*. A
    // fullerene has no atom outside to be noticed by the test above -- every
    // carbon of the cage is aromatic -- and yet the same cage comes back with
    // twenty-four of its bonds written `=` from the deposited Kekule form and
    // none of them from its own canonical SMILES. The atoms agreed; the bonds
    // did not.
    let bond_candidate = |atom: usize, bond: &crate::molecule::bond::BondTarget| {
        aromatic[atom]
            && bond.bond_order() != BondOrder::Aromatic
            && aromatic.get(bond.target()).copied().unwrap_or(false)
    };
    let any_candidate = molecule
        .atom_bonds()
        .iter()
        .enumerate()
        .any(|(atom, bonds)| {
            atom_candidate(atom, bonds) || bonds.iter().any(|bond| bond_candidate(atom, bond))
        });
    if !any_candidate {
        return false;
    }
    // Both only count on a *ring*. A plain bond between two aromatic atoms is
    // biphenyl, and a chain atom between two aromatic atoms is the CH2 of
    // diphenylmethane or the N of a diarylamine: nothing was left out, the
    // rings are simply not one system, and perception had no choice to make
    // about an atom or bond that lies on no ring. Inside a ring the same atom
    // or bond means the opposite -- perception took the ring's other atoms and
    // left this one behind -- as a fullerene shows with twenty-four bonds
    // written `=` from the deposited Kekule form and none from its own
    // canonical SMILES, and a porphyrazine with a handful written `-`.
    //
    // Ring membership is only asked for once a candidate exists, which keeps
    // it off the hot path.
    let (_, cyclic) = molecule.find_cyclic_bonds_and_atoms();
    let ring_bond =
        |a: usize, b: usize| cyclic.contains(&crate::molecule::utils::order_tuple(a, b));
    molecule
        .atom_bonds()
        .iter()
        .enumerate()
        .any(|(atom, bonds)| {
            let left_between_rings = !aromatic[atom]
                && bonds
                    .iter()
                    .filter(|bond| {
                        aromatic.get(bond.target()).copied().unwrap_or(false)
                            && ring_bond(atom, bond.target())
                    })
                    .count()
                    >= 2;
            left_between_rings
                || bonds
                    .iter()
                    .any(|bond| bond_candidate(atom, bond) && ring_bond(atom, bond.target()))
        })
}

fn conjugate_into_canonical_order(
    generators: &[Vec<u32>],
    labeling: &[usize],
    number_of_heavy_atoms: usize,
) -> Vec<Vec<usize>> {
    let mut inverse = vec![0usize; number_of_heavy_atoms];
    for (canonical_position, &precanonical) in labeling.iter().enumerate() {
        if precanonical < number_of_heavy_atoms {
            inverse[precanonical] = canonical_position;
        }
    }
    let mut conjugated = Vec::new();
    for generator in generators {
        let mut permutation = vec![0usize; number_of_heavy_atoms];
        let mut usable = true;
        for canonical_position in 0..number_of_heavy_atoms {
            let pre = labeling[canonical_position];
            let image = generator.get(pre).copied().unwrap_or(u32::MAX) as usize;
            if image >= number_of_heavy_atoms {
                usable = false;
                break;
            }
            permutation[canonical_position] = inverse[image];
        }
        if usable {
            conjugated.push(permutation);
        }
    }
    conjugated
}

/// The atom invariants, and the order they put the atoms in.
///
/// `stereo_parities` is empty on the first pass, and on a later one holds the
/// orbit-relative tag of every atom, which joins the invariant as a colour.
fn prepare_and_sort_indices_and_labels<T: Molecule>(
    mol: &T,
    stereo_parities: &[u8],
    atom_classes: bool,
) -> (Vec<usize>, Vec<AtomInvariant>) {
    let mut labels = (0..mol.len())
        .map(|atom_index| mol.get_atom_invariant(atom_index))
        .collect::<Vec<_>>();
    for (label, &parity) in labels.iter_mut().zip(stereo_parities) {
        label.set_stereo_parity(parity);
    }
    if atom_classes && let Some(classes) = mol.atom_classes() {
        // Colours are ranked highest first, so a class is stored reversed:
        // among atoms the graph cannot tell apart the lower class is written
        // first, `OC([CH3:1])[CH3:2]`. No class stays zero.
        for (label, &class) in labels.iter_mut().zip(classes) {
            if class > 0 {
                let class = u32::try_from(class).unwrap_or(u32::MAX - 1);
                label.set_atom_class(u32::MAX - class);
            }
        }
    }
    let labels = labels;
    let indices = (0..mol.len()).collect::<Vec<usize>>();

    // Hydrogens last, and everything else -- the `*` wildcard, atomic number
    // zero, included -- ahead of them by descending invariant: the graph
    // `prepare_canonization` builds numbers the non-hydrogen atoms first.
    let mut label_indices = indices.iter().zip(labels.iter()).collect::<Vec<_>>();
    label_indices.sort_by(|(index1, label1), (index2, label2)| {
        let heavy = |index: usize| mol.is_skeleton_atom(index);
        heavy(**index2)
            .cmp(&heavy(**index1))
            .then_with(|| label2.cmp(label1))
    });

    let indices = label_indices
        .iter()
        .map(|(index, _)| **index)
        .collect::<Vec<usize>>();

    (indices, labels)
}

/// Reorders the atoms in a molecule according to a given labeling
pub fn reorder_molecule<T: Molecule + ToSMILES>(mol: &mut T, labeling: &[usize]) {
    // Nothing to permute, and the bond-table rebuild below seeds itself from
    // `atom_bonds()[0]`, which does not exist for an empty molecule.
    if mol.len() == 0 {
        return;
    }

    let mut inverse_mapping = (0..mol.len()).collect::<Vec<usize>>();
    let mut new_labeling = vec![0; mol.len()];

    for index in 0..mol.len() {
        new_labeling[index] = labeling.get(index).copied().unwrap_or(index);
    }

    for index in 0..mol.len() {
        inverse_mapping[new_labeling[index]] = index;
    }

    let labeling = &new_labeling;

    // Capture the SMILES neighbor emission order of every atom BEFORE the atoms
    // are relabeled; chirality tags are defined relative to this order.
    let is_chiral = mol.is_chiral();
    let emission_old = if is_chiral {
        mol.smiles_emission_orders()
    } else {
        Vec::new()
    };

    // Capture cis/trans geometry as an absolute side (up/down) for every
    // single-bond neighbor of a stereogenic double bond, in the OLD indexing.
    // The per-atom parity update cannot maintain the invariant, so these classes
    // are recomputed from the sides after relabeling instead.
    // An allene's tag is stored against its four carriers, which live one atom
    // further out than the centre's own neighbours, so they have to be read
    // before the relabeling moves everything.
    let allene_carriers_old: FxHashMap<usize, [usize; 4]> = if is_chiral {
        mol.chiral_classes()
            .map(|classes| {
                classes
                    .iter()
                    .enumerate()
                    .filter(|(_, class)| matches!(class, ChiralClass::AL(_)))
                    .filter_map(|(centre, _)| {
                        index_sorted_allene_carriers(mol, centre).map(|c| (centre, c))
                    })
                    .collect()
            })
            .unwrap_or_default()
    } else {
        FxHashMap::default()
    };

    let (cistrans_sides, cistrans_bonds) = if is_chiral {
        compute_cistrans_sides(mol)
    } else {
        (FxHashMap::default(), Vec::new())
    };

    // Reorder atomic numbers
    let mut new_atomic_numbers = vec![0; mol.atomic_numbers().len()];
    for (new_idx, &old_idx) in labeling.iter().enumerate() {
        new_atomic_numbers[new_idx] = mol.atomic_numbers()[old_idx];
    }
    *mol.atomic_numbers_mut() = new_atomic_numbers;

    // Reorder charges
    let mut new_charges = vec![0; mol.atomic_numbers().len()];
    for (new_idx, &old_idx) in labeling.iter().enumerate() {
        new_charges[new_idx] = mol.charges().get(old_idx).copied().unwrap_or(0);
    }
    *mol.charges_mut() = new_charges;

    // Reorder radical states. Missing this moved the unpaired electron onto
    // whichever atom inherited the index, so `C[Si](C)CC` and `CC[Si](C)C` --
    // the same molecule -- canonicalized to `[Si]([CH3])(C)CC` and
    // `[Si](C)([CH3])CC`: the radical stayed at the silicon's *old* index and
    // was written out as a methyl radical, on a different methyl each time.
    let mut new_radical_states = vec![0; mol.atomic_numbers().len()];
    for (new_idx, &old_idx) in labeling.iter().enumerate() {
        new_radical_states[new_idx] = mol.radical_states().get(old_idx).copied().unwrap_or(0);
    }
    *mol.radical_states_mut() = new_radical_states;

    // Reorder isotopes and atom classes. Both are per-atom labels, so leaving
    // them in place would silently move a `[13C]` or a `[C:1]` onto whichever
    // atom happened to land at that index — which, for isotopes, changes the
    // molecule's CIP descriptors.
    if let Some(old_isotopes) = mol.isotopes().cloned() {
        let new_isotopes = labeling
            .iter()
            .map(|&old_idx| old_isotopes.get(old_idx).copied().unwrap_or(0))
            .collect();
        *mol.isotopes_mut() = Some(new_isotopes);
    }
    if let Some(old_classes) = mol.atom_classes().clone() {
        let new_classes = labeling
            .iter()
            .map(|&old_idx| old_classes.get(old_idx).copied().unwrap_or(0))
            .collect();
        *mol.atom_classes_mut() = Some(new_classes);
    }

    // Reorder bonds and update bond targets
    let mut new_bonds = vec![mol.atom_bonds()[0]; mol.atom_bonds().len()];
    for (new_idx, &old_idx) in labeling.iter().enumerate() {
        let atom_bonds = mol.atom_bonds();
        let mut bonds = atom_bonds[old_idx];
        for bond in &mut bonds {
            bond.target = inverse_mapping[bond.target()];
        }
        new_bonds[new_idx] = bonds;
    }

    *mol.atom_bonds_mut() = new_bonds;
    mol.atom_bonds_mut()
        .iter_mut()
        .for_each(|bonds| bonds.sort_by_key(|bond| bond.target));

    // Update chirality tags so they stay consistent with the new SMILES
    // emission neighbor order. A tetrahedral/cis-trans/allene tag flips when the
    // neighbor listing order changes by an odd permutation; an octahedral tag is
    // remapped through its full permutation.
    if is_chiral {
        let old_classes = mol.chiral_classes().unwrap().to_vec();
        let emission_new = mol.smiles_emission_orders();
        let mut new_chiral_classes = vec![ChiralClass::None; old_classes.len()];

        for (old_idx, &old_class) in old_classes.iter().enumerate() {
            if old_class == ChiralClass::None {
                continue;
            }
            // Cis/trans is recomputed per double bond from the captured sides.
            if matches!(
                old_class,
                ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
            ) {
                continue;
            }
            let new_idx = inverse_mapping[old_idx];

            // Old emission order of this centre, translated into new indices.
            let old_order_mapped: Vec<usize> = if old_idx < emission_old.len() {
                emission_old[old_idx]
                    .iter()
                    .map(|&t| inverse_mapping[t])
                    .collect()
            } else {
                Vec::new()
            };

            let updated = if let ChiralClass::TH(reference) = old_class {
                // The tetrahedral tag is stored against the centre's index-sorted
                // neighbor ordering. Relabeling only permutes those indices, so
                // the tag flips iff sorting the relabeled neighbors is an odd
                // permutation of the old index-sorted order carried through the
                // relabeling.
                // Read actual bonds, not the SMILES traversal: a folded
                // hydrogen is still one neighbor, regardless of the root used
                // to write the molecule. The new bond table already carries
                // the relabeling; sorting by each neighbor's old index recovers
                // the old reference order translated into the new indices.
                let new_sorted = index_sorted_neighbors(mol, new_idx);
                let mut old_sorted_mapped = new_sorted.clone();
                old_sorted_mapped.sort_unstable_by_key(|&neighbor| labeling[neighbor]);
                let tag = tetrahedral_tag_for_order(reference, &old_sorted_mapped, &new_sorted);
                ChiralClass::TH(tag)
            } else if let ChiralClass::AL(reference) = old_class {
                // Same idea as the tetrahedral branch, one atom further out:
                // carry the old carrier order through the relabeling and ask
                // whether re-sorting it is an odd permutation. The centre's
                // own neighbour order compares two atoms where four are
                // needed, so it cannot encode the winding.
                match (
                    allene_carriers_old.get(&old_idx),
                    index_sorted_allene_carriers(mol, new_idx),
                ) {
                    (Some(old_carriers), Some(new_carriers)) => {
                        let mapped: Vec<usize> =
                            old_carriers.iter().map(|&t| inverse_mapping[t]).collect();
                        ChiralClass::AL(tetrahedral_tag_for_order(
                            reference,
                            &mapped,
                            &new_carriers,
                        ))
                    }
                    _ => old_class,
                }
            } else {
                let new_order = emission_new.get(new_idx).cloned().unwrap_or_default();
                update_chirality_for_reorder(old_class, &old_order_mapped, &new_order)
            };
            new_chiral_classes[new_idx] = updated;
        }

        // Recompute cis/trans classes for each double bond from the captured
        // sides, so `class(a) != class(b)` still means the new reference
        // substituents are trans.
        for &(old_a, old_b) in &cistrans_bonds {
            let a = inverse_mapping[old_a];
            let b = inverse_mapping[old_b];
            let side_of_first = |carbon: usize, partner: usize| -> Option<bool> {
                let sub0 = cis_trans_reference(mol.get_atom_bonds(carbon)?, partner)?;
                // The side was captured per (carbon, sub) under the old indexing,
                // because a linker atom is a substituent of two double bonds.
                cistrans_sides
                    .get(&(labeling[carbon], labeling[sub0]))
                    .copied()
            };
            let (Some(side_a), Some(side_b)) = (side_of_first(a, b), side_of_first(b, a)) else {
                continue;
            };
            // The reference end is the *lower new index*, not whichever end
            // happened to be lower before the relabeling. Only the pair
            // `class(a) != class(b)` carries the geometry, so a trans bond can
            // be written either way round, and writing it by where its atoms
            // came from left the tag vector a record of history rather than of
            // the molecule. `canonicalize_chirality_under_automorphisms` picks
            // the lexicographically smallest vector the automorphism group can
            // produce, and two spellings of one geometry compare as different
            // vectors, so it picked whichever the input happened to hand it:
            // `CCC/C=C/CC/C=C\CCC` and `CCC/C=C\CC/C=C/CCC` -- the same
            // compound, symmetric about its middle -- canonicalized apart.
            let (low, high) = (a.min(b), a.max(b));
            new_chiral_classes[low] = ChiralClass::CisTransCounterclockwise;
            new_chiral_classes[high] = if side_a != side_b {
                ChiralClass::CisTransClockwise
            } else {
                ChiralClass::CisTransCounterclockwise
            };
        }

        *mol.chiral_classes_mut().unwrap() = new_chiral_classes;
    }
}

/// Captures cis/trans geometry as an absolute side bit for each single-bond
/// neighbor of a stereogenic double bond, plus the list of double bonds.
///
/// The two atoms of a bond, as atom indices.
type AtomPair = (usize, usize);

/// For a double bond `a=b`, the reference substituent of `a`
/// ([`cis_trans_reference`]) defines the down side; that of `b` is on the same
/// side iff the classes are
/// equal (cis). The second neighbor on each carbon takes the opposite side. These
/// sides are invariant under relabeling, so classes can be rebuilt from them.
pub(crate) fn compute_cistrans_sides<T: Molecule>(
    mol: &T,
) -> (FxHashMap<AtomPair, bool>, Vec<AtomPair>) {
    let mut sides: FxHashMap<(usize, usize), bool> = FxHashMap::default();
    let mut bonds: Vec<(usize, usize)> = Vec::new();
    let Some(classes) = mol.chiral_classes() else {
        return (sides, bonds);
    };
    let is_cis_trans = |c: ChiralClass| {
        matches!(
            c,
            ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
        )
    };

    for a in 0..mol.len() {
        if !is_cis_trans(classes[a]) {
            continue;
        }
        let Some(bonds_a) = mol.get_atom_bonds(a) else {
            continue;
        };
        // The double bond the class is *about*, which is not always the first
        // one the atom lists. An atom with two double bonds has only one class
        // to describe them with, and taking the first left a phosphaalkene's
        // phosphorus paired with its unclassed partner: the bond was dropped
        // from `bonds`, its sides were never captured, and the rebuild after
        // relabelling had nothing to restore, so the geometry the reader *had*
        // read was thrown away by canonization alone.
        let Some(b) = bonds_a
            .iter()
            .filter(|bo| bo.bond_order() == BondOrder::Double)
            .map(|bo| bo.target())
            .find(|&target| is_cis_trans(classes[target]))
        else {
            continue;
        };
        if b <= a {
            continue;
        }

        let subs_a: Vec<usize> = cis_trans_substituents(bonds_a, b).collect();
        let subs_b: Vec<usize> =
            cis_trans_substituents(mol.get_atom_bonds(b).unwrap_or_default(), a).collect();
        if subs_a.is_empty() || subs_b.is_empty() {
            continue;
        }

        let trans = classes[a] != classes[b];
        // Keyed by (carbon, sub): subs_a[0] = down (reference); subs_b[0] same
        // side iff cis. A linker atom belongs to two double bonds, so its side is
        // stored separately for each carbon it neighbors.
        sides.insert((a, subs_a[0]), true);
        if let Some(&s) = subs_a.get(1) {
            sides.insert((a, s), false);
        }
        let b0_down = !trans;
        sides.insert((b, subs_b[0]), b0_down);
        if let Some(&s) = subs_b.get(1) {
            sides.insert((b, s), !b0_down);
        }
        bonds.push((a, b));
    }
    (sides, bonds)
}

/// Recomputes a chirality class after the SMILES neighbor emission order of its
/// centre changed from `old_order` to `new_order` (both expressed in the new
/// atom indexing, same neighbor multiset). Tetrahedral, cis/trans and allene
/// tags flip on an odd permutation; octahedral tags are remapped in full; any
/// other class is passed through unchanged.
pub(crate) fn update_chirality_for_reorder(
    class: ChiralClass,
    old_order: &[usize],
    new_order: &[usize],
) -> ChiralClass {
    match class {
        ChiralClass::OH(config) => update_oh_chirality(config, old_order, new_order),
        ChiralClass::TB(config) => remap_tb_number(config, old_order, new_order)
            .map(ChiralClass::TB)
            .unwrap_or(class),
        ChiralClass::SP(config) => remap_sp_number(config, old_order, new_order)
            .map(ChiralClass::SP)
            .unwrap_or(class),
        ChiralClass::TH(_)
        | ChiralClass::AL(_)
        | ChiralClass::CisTransClockwise
        | ChiralClass::CisTransCounterclockwise
        | ChiralClass::Clockwise
        | ChiralClass::Counterclockwise => {
            if neighbor_orders_comparable(old_order, new_order)
                && has_inversion(old_order, new_order)
            {
                class.invert()
            } else {
                class
            }
        }
        other => other,
    }
}

/// True when both listings hold the same neighbor set with matching length, so a
/// permutation parity between them is well defined.
fn neighbor_orders_comparable(old_order: &[usize], new_order: &[usize]) -> bool {
    if old_order.len() != new_order.len() || old_order.is_empty() {
        return false;
    }
    old_order.iter().all(|a| new_order.contains(a))
}

/// Determines if there is an inversion in the ordering of neighbors between two permutations
/// by counting the number of inversions (pairs of elements out of order).
///
/// # Arguments
/// * `old_neighbors` - Original ordering of neighbors
/// * `new_neighbors` - New ordering of neighbors
///
/// # Returns
/// `true` if there is an odd number of inversions (indicating a parity change),
/// `false` otherwise
fn has_inversion(old_neighbors: &[usize], new_neighbors: &[usize]) -> bool {
    let mut position_map = vec![0; old_neighbors.len()];
    for (new_pos, &value) in new_neighbors.iter().enumerate() {
        let old_pos = old_neighbors.iter().position(|&x| x == value).unwrap();
        position_map[old_pos] = new_pos;
    }

    let mut inversions = 0;
    for i in 0..position_map.len() {
        for j in i + 1..position_map.len() {
            if position_map[i] > position_map[j] {
                inversions += 1;
            }
        }
    }

    // Odd number of inversions indicates a parity change
    inversions % 2 == 1
}

/// Compares two strings and returns a formatted comparison using ANSI color codes.
/// Matching characters are shown in green, differences in red.
///
/// # Arguments
/// * `s1` - First string to compare
/// * `s2` - Second string to compare
///
/// # Returns
/// String containing a formatted comparison with colored differences
///
/// # Example
/// ```
/// use oxidane::graph_algorithms::mol_canonization::compare_strings_formatted;
/// let comparison = compare_strings_formatted("hello", "hallo");
/// // Both strings, one per line, with the differing characters in red and the
/// // matching ones in green.
/// assert_eq!(comparison.lines().count(), 2);
/// assert!(comparison.contains("\u{1b}[31m"), "no red for the differing characters");
/// assert!(comparison.contains("\u{1b}[32m"), "no green for the matching ones");
/// ```
pub fn compare_strings_formatted(s1: &str, s2: &str) -> String {
    const GREEN: &str = "\x1b[32m";
    const RED: &str = "\x1b[31m";
    const RESET: &str = "\x1b[0m";

    let mut result = String::new();
    let s1_chars: Vec<char> = s1.chars().collect();
    let s2_chars: Vec<char> = s2.chars().collect();
    let max_len = s1.len().max(s2.len());

    // Format first string with colors
    for i in 0..max_len {
        match (s1_chars.get(i), s2_chars.get(i)) {
            (Some(&c1), Some(&c2)) if c1 == c2 => {
                result.push_str(GREEN);
                result.push(c1);
                result.push_str(RESET);
            }
            (Some(&c1), _) => {
                result.push_str(RED);
                result.push(c1);
                result.push_str(RESET);
            }
            (None, _) => break,
        }
    }
    result.push('\n');

    // Format second string with colors
    for i in 0..max_len {
        match (s1_chars.get(i), s2_chars.get(i)) {
            (Some(&c1), Some(&c2)) if c1 == c2 => {
                result.push_str(GREEN);
                result.push(c2);
                result.push_str(RESET);
            }
            (_, Some(&c2)) => {
                result.push_str(RED);
                result.push(c2);
                result.push_str(RESET);
            }
            (_, None) => break,
        }
    }

    result
}

/// Canonicalizes and sorts a SMILES string that may contain multiple molecules separated by dots.
///
/// # Arguments
/// * `smiles` - A SMILES string potentially containing multiple molecules separated by dots
///
/// # Returns
/// A canonical SMILES string with the individual molecules sorted and recombined
///
/// # Example
/// ```
/// use oxidane::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;
/// let smiles = "CC=CC.C(C=CC)";
/// let canonical_smiles = canonicalize_and_sort_smiles(smiles, false).unwrap();
/// assert_eq!(canonical_smiles, "CC=CC.CC=CC");
/// ```
pub fn canonicalize_and_sort_smiles(
    smiles: &str,
    _with_sorting: bool,
) -> Result<String, SMILESParseError> {
    // Parsed with the default options, so aromaticity is already perceived;
    // `canonize_mol` would do it a second time.
    let mut mols = MolecularGraph::from_smiles(smiles)?;

    // Almost every SMILES is a single fragment, and for those the sort has
    // nothing to order and the join nothing to join -- both of which would
    // otherwise allocate a Vec and a second copy of the whole string.
    if mols.len() == 1 {
        return Ok(canonize_perceived(mols.remove(0)).to_smiles());
    }

    let mut canonical_smiles: Vec<String> = mols
        .into_iter()
        .map(|mol| canonize_perceived(mol).to_smiles())
        .collect();

    canonical_smiles.sort();

    // Recombine the sorted canonical SMILES strings
    Ok(canonical_smiles.join("."))
}

/// Updates chirality for an octahedral center whose SMILES neighbor listing
/// order changed from `old_neighbors` to `new_neighbors`.
fn update_oh_chirality(
    config: u8,
    old_neighbors: &[usize],
    new_neighbors: &[usize],
) -> ChiralClass {
    match remap_oh_number(config, old_neighbors, new_neighbors) {
        Some(new_config) => ChiralClass::OH(new_config),
        None => ChiralClass::OH(config),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph_algorithms::mol_canonization::canonicalize_and_sort_smiles;

    use rayon::prelude::*;
    use std::fs::File;

    use std::io::Write;
    use std::io::{BufRead, BufReader};
    use std::sync::Mutex;
    use std::time::Instant;

    // #[test]
    // fn test_mol_canonization() {
    //     let mol = MolecularGeometry::from_sdf("tests/cis_2_butene.sdf").unwrap()[0].clone();
    //     let labeling = mol_canonization(&mol);
    //     println!("{:?}", labeling);
    // }

    #[test]
    fn test_canonical_smiles() {
        for (a, b) in [
            ("c1c(C)cccc1", "c1ccc(C)cc1"),
            ("CC(=O)O", "OC(=O)C"),
            ("C1=CC=CC=C1", "c1ccccc1"),
            ("CCO", "OCC"),
        ] {
            let canon_a = canonicalize_and_sort_smiles(a, false).unwrap();
            let canon_b = canonicalize_and_sort_smiles(b, false).unwrap();
            assert_eq!(
                canon_a, canon_b,
                "Writings {a} and {b} must produce identical canonical SMILES"
            );
        }
    }

    #[test]
    fn test_oh_chirality_equivalence() {
        let equivalent_smiles = [
            // "C[Co@](F)(Cl)(Br)(I)S",
            // "F[Co@@](S)(I)(C)(Cl)Br",
            "S[Co@OH5](F)(I)(Cl)(C)Br",
            "Br[Co@OH9](C)(S)(Cl)(F)I",
            "Br[Co@OH12](Cl)(I)(F)(S)C",
            "Cl[Co@OH15](C)(Br)(F)(I)S",
            "Cl[Co@OH19](C)(I)(F)(S)Br",
            "I[Co@OH27](Cl)(Br)(F)(S)C",
        ];

        let first_canonical = canonicalize_and_sort_smiles(equivalent_smiles[0], false).unwrap();

        for smiles in equivalent_smiles.iter().skip(1) {
            let canonical = canonicalize_and_sort_smiles(smiles, false).unwrap();
            assert_eq!(
                first_canonical, canonical,
                "Canonicalization failed for SMILES:\n{}\nExpected: {}\nGot: {}",
                smiles, first_canonical, canonical
            );
        }

        // Test specific OH number transformations (expected values verified
        // against RDKit canonical SMILES equivalence)
        let test_cases = vec![
            // (old_neighbors, new_neighbors, old_oh, expected_oh)
            (
                vec![0, 1, 2, 3, 4, 5], // C,F,Cl,Br,I,S
                vec![1, 5, 3, 0, 2, 4], // F,S,Br,C,Cl,I
                1,                      // Original OH number
                21,                     // Expected OH number after permutation
            ),
            (
                vec![1, 5, 4, 2, 0, 3], // F,S,I,Cl,C,Br
                vec![4, 0, 3, 5, 2, 1], // I,C,Br,S,Cl,F
                9,                      // Original OH number
                7,                      // Expected OH number after permutation
            ),
        ];

        for (old_neighbors, new_neighbors, old_oh, expected_oh) in test_cases {
            let result = update_oh_chirality(old_oh, &old_neighbors, &new_neighbors);
            assert_eq!(
                result,
                ChiralClass::OH(expected_oh),
                "OH transformation failed for {:?} -> {:?}",
                old_neighbors,
                new_neighbors
            );
        }
    }

    #[test]
    fn test_oh_chirality_permutations() {
        // Test all possible permutations of 6 neighbors for a specific OH class
        let original_neighbors = vec![0, 1, 2, 3, 4, 5]; // C,F,Cl,Br,I,S
        let original_oh = 1; // Starting with OH1

        // Expected values verified against RDKit canonical SMILES equivalence.
        // Note that reordering the neighbor listing generally changes the OH
        // number even though the molecule (and thus its stereochemistry) is
        // unchanged; only the identity listing keeps OH1.
        let expected = vec![
            (vec![0, 1, 2, 3, 4, 5], 1),  // Identity
            (vec![0, 2, 3, 4, 5, 1], 3),  // Cyclic shift of positions 1-5
            (vec![0, 3, 4, 5, 1, 2], 6),  // Double cyclic shift
            (vec![0, 4, 3, 2, 1, 5], 2),  // Equatorial reversal = mirror
            (vec![0, 5, 4, 3, 2, 1], 30), // Reversal of positions 1-5
        ];

        for (new_neighbors, expected_oh) in expected {
            let result = update_oh_chirality(original_oh, &original_neighbors, &new_neighbors);
            assert_eq!(
                result,
                ChiralClass::OH(expected_oh),
                "Wrong OH number for permutation {:?}",
                new_neighbors
            );
        }
    }

    #[test]
    fn test_oh_axis_changes() {
        // Test axis direction changes
        let original_neighbors = vec![0, 1, 2, 3, 4, 5]; // Starting with AtoF axis
        let original_oh = 1;

        // The listed atom opposite the head (atom 5, the original tail) sits at
        // position 4 in all four cases, so the axis becomes AtoE; the shape and
        // winding differ. Expected values verified against RDKit.
        let axis_changes = vec![
            (vec![0, 1, 2, 3, 5, 4], 3),  // U shape (OH3 = U, AtoE, @)
            (vec![0, 1, 2, 4, 5, 3], 5),  // Z shape (OH5 = Z, AtoE, @)
            (vec![0, 1, 3, 4, 5, 2], 11), // 4 shape (OH11 = 4, AtoE, @)
            (vec![0, 2, 3, 4, 5, 1], 3),  // U shape again
        ];

        for (new_neighbors, expected_oh) in axis_changes {
            let result = update_oh_chirality(original_oh, &original_neighbors, &new_neighbors);
            assert_eq!(
                result,
                ChiralClass::OH(expected_oh),
                "Incorrect OH number for axis change {:?}",
                new_neighbors
            );
        }
    }

    #[test]
    fn test_oh_chirality_unchanged_axis() {
        // Test case where the axis direction doesn't change
        // We'll use a permutation that keeps the same axis but changes the shape

        // Original neighbors: 0,1,2,3,4,5 with axis 0-5 (AtoF)
        let original_neighbors = vec![0, 1, 2, 3, 4, 5];
        let original_oh = 1; // U shape, AtoF axis, Counterclockwise

        // New neighbors with same axis (0-5) but two equatorial atoms swapped:
        // this mirrors the equatorial winding, giving OH2 (U, AtoF, clockwise).
        // Verified against RDKit.
        let new_neighbors = vec![0, 3, 2, 1, 4, 5];

        let result = update_oh_chirality(original_oh, &original_neighbors, &new_neighbors);

        assert_eq!(
            result,
            ChiralClass::OH(2),
            "Swapping two equatorial atoms should invert the winding"
        );
    }

    #[test]
    fn test_oh_chirality_no_changes() {
        // Test case where neither axis, shape, nor winding changes

        // Original neighbors: 0,1,2,3,4,5 with axis 0-5 (AtoF)
        let original_neighbors = vec![0, 1, 2, 3, 4, 5];
        let original_oh = 1; // U shape, AtoF axis, Counterclockwise

        // New neighbors with same configuration (identity permutation)
        let new_neighbors = vec![0, 1, 2, 3, 4, 5];

        let result = update_oh_chirality(original_oh, &original_neighbors, &new_neighbors);

        // The result should be the same as the original
        assert_eq!(
            result,
            ChiralClass::OH(original_oh),
            "Chirality should not change with identity permutation"
        );
    }

    // #[test]
    // fn test_canonization_without_sorting() {
    //     // Test with simple molecules
    //     let test_smiles = vec![
    //         "C1=CC=CC=C1",
    //         "CC",
    //         "CCC",
    //         "CC(C)C",
    //         "c1ccccc1",
    //         "C1CC1",
    //         "C(=O)O",
    //         "C1CCCCC1",
    //         "C1CCNCC1",
    //         "CC(=O)OC",
    //         "c1ccccc1C(=O)O",
    //     ];

    //     for smiles in test_smiles {
    //         let mol = MolecularGraph::from_smiles_single(smiles).unwrap();

    //         // Get canonical forms using both methods
    //         let canonical_with_sorting = mol_canonization(&mol);
    //         let canonical_without_sorting = mol_canonization_without_sorting(&mol);

    //         // Convert both to SMILES for comparison
    //         let smiles_with_sorting = canonical_with_sorting.to_smiles();
    //         let smiles_without_sorting = canonical_without_sorting.to_smiles();

    //         // They should produce the same canonical SMILES
    //         assert_eq!(
    //             smiles_with_sorting, smiles_without_sorting,
    //             "Canonization mismatch for {}: with sorting '{}', without sorting '{}'",
    //             smiles, smiles_with_sorting, smiles_without_sorting
    //         );
    //     }
    // }

    #[test]
    fn test_oh_chirality_head_same_tail_moved() {
        // Test case where the head atom stays the same but the tail atom moves

        // Original neighbors: 0,1,2,3,4,5 with axis 0-5 (AtoF)
        let original_neighbors = vec![0, 1, 2, 3, 4, 5];
        let original_oh = 1; // U shape, AtoF axis, Counterclockwise

        // Same head atom (0) but tail atom (5) moved to position 3, so the
        // axis becomes AtoD; the equatorial listing order becomes Z-shaped.
        // OH7 = Z, AtoD, anticlockwise. Verified against RDKit.
        let new_neighbors = vec![0, 1, 2, 5, 4, 3];

        let result = update_oh_chirality(original_oh, &original_neighbors, &new_neighbors);
        assert_eq!(
            result,
            ChiralClass::OH(7),
            "Tail moving to position 3 should give OH7"
        );

        let (_, axis_dir, _) = oh_config_from_number(7);
        assert_eq!(
            axis_dir,
            AxisDirection::AtoD,
            "Axis direction should change to AtoD"
        );

        // Tail atom (5) moved to position 1: axis becomes AtoB and the
        // equatorial listing stays U-shaped anticlockwise. OH25 = U, AtoB, @.
        // Verified against RDKit.
        let new_neighbors2 = vec![0, 5, 2, 3, 4, 1];

        let result2 = update_oh_chirality(original_oh, &original_neighbors, &new_neighbors2);
        assert_eq!(
            result2,
            ChiralClass::OH(25),
            "Tail moving to position 1 should give OH25"
        );

        let (_, axis_dir2, _) = oh_config_from_number(25);
        assert_eq!(
            axis_dir2,
            AxisDirection::AtoB,
            "Axis direction should change to AtoB"
        );
    }

    #[test]
    fn test_oh_chirality_tail_becomes_head() {
        // Test case where the tail atom becomes the new head

        // Original neighbors: 0,1,2,3,4,5 with axis 0-5 (AtoF)
        let original_neighbors = vec![0, 1, 2, 3, 4, 5];
        let original_oh = 1; // U shape, AtoF axis, Counterclockwise

        // Tail atom (5) becomes the head: viewing direction flips, so the
        // equatorial winding appears reversed. OH2 = U, AtoF, clockwise.
        // Verified against RDKit.
        let new_neighbors = vec![5, 1, 2, 3, 4, 0];

        let result = update_oh_chirality(original_oh, &original_neighbors, &new_neighbors);
        assert_eq!(
            result,
            ChiralClass::OH(2),
            "Winding should be inverted when tail becomes head"
        );

        // Complete reversal of the neighbor listing is a 180-degree rotation of
        // the octahedron: the stereo descriptor is unchanged. Verified against
        // RDKit.
        let new_neighbors2 = vec![5, 4, 3, 2, 1, 0];

        let result2 = update_oh_chirality(original_oh, &original_neighbors, &new_neighbors2);
        assert_eq!(
            result2,
            ChiralClass::OH(1),
            "Complete reversal should preserve the OH class"
        );
    }
    //
    /// Stress test over `tests/smiles_tree_permutations.txt`: one molecule per
    /// line, each with ~85 RDKit-verified-equivalent SMILES writings. Every
    /// writing on a line must canonicalize identically to the line's first.
    ///
    /// The checked-in corpus is 1000 molecules (4MB, ~85k comparisons), a
    /// sample of the full 100k-molecule corpus (425MB, too large for GitHub or
    /// crates.io). Drop a larger file in at the same path to run against it.
    ///
    /// `#[ignore]`d even at 1000 molecules, since it is a benchmark rather
    /// than a regression test; run it with
    /// `cargo test --release benchmark_canonization_from_file -- --ignored --nocapture`.
    ///
    /// As of 2026-07-13 the full 100k corpus has exactly 2 known-failing writings out
    /// of ~8.4M comparisons (down from 10: the fused polycyclic aromatic
    /// sulfonium mismatches were fixed - see `handle_sulfur_aromaticity`'s
    /// tricoordinate-sulfonium electron count and `find_aromatic_cycles`'s
    /// ring-growth `visited` reset). The remaining 2 are an aromatic ring
    /// containing an explicit triple bond (`c#c`), which is likely bad
    /// ground truth rather than a real defect - RDKit itself reports those
    /// ring atoms as both `SP`-hybridized and aromatic, which is
    /// self-contradictory; see `known_gap_aromatic_ring_with_triple_bond` in
    /// `src/tests/canonization_stress_tests.rs`. The threshold below allows
    /// that documented debt but fails on any new regression.
    #[test]
    #[ignore]
    fn benchmark_canonization_from_file() {
        const KNOWN_ACCEPTABLE_FAILURES: u32 = 2;

        let smiles_file_path = "tests/smiles_tree_permutations.txt";

        let limit = 100000;

        let file = File::open(smiles_file_path)
            .unwrap_or_else(|_| panic!("Failed to open SMILES file: {}", smiles_file_path));
        let reader = BufReader::new(file);
        let lines = reader
            .lines()
            .map_while(Result::ok)
            .take(limit)
            .collect::<Vec<_>>();
        let wrong_smiles_file = Mutex::new(File::create("tests/wrong_smiles.txt").unwrap());

        // Record the start time
        let start_time = Instant::now();
        let _pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap();

        let (total_smiles, correct_smiles) = lines
          .par_iter()
          .map(|line| {
              let mut iterator = line.split_whitespace();

              let comparison_smiles = match iterator.next() {
                  Some(smiles) => smiles,
                  None => return (0, 0),
              };

              let canonical_comparison_smiles = canonicalize_and_sort_smiles(comparison_smiles, true).unwrap();

              let mut local_total = 0;
              let mut local_correct = 0;

              for smiles in iterator//.take(limit)
              {
                  local_total += 1;
                  //println!("Canonizing {:?}\n", smiles);

                  let canonical_smiles = canonicalize_and_sort_smiles(smiles, true).unwrap();

                  if canonical_comparison_smiles == canonical_smiles {
                      local_correct += 1;
                  }
                   else {
                      wrong_smiles_file
                          .lock()
                          .unwrap()
                          .write_all(
                              format!(
                                  "COMPARISON,CanonicalComparison, SMILES, Canonical\n{}\n{}\n{}\n{}",
                                  comparison_smiles, canonical_comparison_smiles, smiles, canonical_smiles
                              )
                              .as_bytes(),
                          )
                          .unwrap();
                   }
               }
            //    println!("Canonized {} smiles in {:?}", local_total, start_time.elapsed());

              (local_total, local_correct)
          })
          .fold(
              || (0, 0),
              |acc, counts| (acc.0 + counts.0, acc.1 + counts.1),
          )
          .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1));

        // Record the end time
        let duration = start_time.elapsed();

        let success_rate = if total_smiles > 0 {
            (correct_smiles as f64 / total_smiles as f64) * 100.0
        } else {
            0.0
        };

        println!(
            "=== Benchmark Results ===\n
                              Total SMILES processed: {}\n
                              Correct SMILES: {}\n
                              Success rate: {:.2}%\n
                              Total time for canonization: {:?}\n
                              Time per smile (Thread adjusted): {:?}",
            total_smiles,
            correct_smiles,
            success_rate,
            duration,
            8 * duration / (total_smiles)
        );

        let wrong = total_smiles - correct_smiles;
        assert!(
            wrong <= KNOWN_ACCEPTABLE_FAILURES,
            "{} canonization mismatches found, only {} are known/accepted \
             (see tests/wrong_smiles.txt for details); this is a regression",
            wrong,
            KNOWN_ACCEPTABLE_FAILURES
        );
    }
}

/// Marks every bond of a resonance component that holds an aromatic atom as
/// aromatic, for the canonical labeling, and says whether any bond outside the
/// aromatic rings was marked.
///
/// Such a component's Kekulé structures are one molecule written different
/// ways, and the bonds of it that lie outside the aromatic rings (the bridges
/// of a [2.2]paracyclophane-diene, the exocyclic bonds of a quinoid writing)
/// change between them. Giving all of them one colour makes the labeled graph
/// the same for every structure; the structure to write is chosen after the
/// labeling (`Canonizer::canonize_perceived`). The components come from
/// [`crate::molecule::pi_system::kekule_classes`], which depends on the set of
/// Kekulé structures only.
///
/// Returns each atom's π count ([`crate::molecule::pi_system::pi_units`]) when
/// any bond was marked, and `None` otherwise.
pub(crate) fn mark_delocalized_resonance<T: Molecule + Clone>(molecule: &mut T) -> Option<Vec<u8>> {
    let n = molecule.atomic_numbers().len();
    let aromatic: Vec<bool> = (0..n)
        .map(|atom| {
            molecule
                .get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .any(|bond| bond.bond_order() == BondOrder::Aromatic)
        })
        .collect();
    if !aromatic.iter().any(|&a| a) {
        return None;
    }
    let mut kekule = molecule.clone();
    if kekule.kekulize().is_err() {
        return None;
    }
    let classes = crate::molecule::pi_system::kekule_classes(&kekule);
    let mut holds_aromatic = rustc_hash::FxHashSet::default();
    for atom in 0..n {
        let component = classes.component[atom];
        if component != usize::MAX && aromatic[atom] {
            holds_aromatic.insert(component);
        }
    }
    let mut marked = false;
    for &(a, b) in &classes.alternating {
        if !holds_aromatic.contains(&classes.component[a]) {
            continue;
        }
        for (from, to) in [(a, b), (b, a)] {
            if let Some(bonds) = molecule.get_atom_bonds_mut(from) {
                for bond in bonds.iter_mut() {
                    if bond.target() == to && bond.bond_order() != BondOrder::Aromatic {
                        bond.bond_order = BondOrder::Aromatic;
                        marked = true;
                    }
                }
            }
        }
    }
    marked.then(|| crate::molecule::pi_system::pi_units(&kekule))
}

/// Gives the aromatic bonds of a canonically ordered molecule the Kekulé
/// structure that is lexicographically first in canonical bond order: each
/// bond, lowest atoms first, takes as many π units as the rest still allows.
///
/// Each atom needs the π bonds it had before marking (`units`, in canonical
/// order), less those on its other bonds. The structure is an
/// exact-degree subgraph ([`crate::molecule::matching::lexicographic_degree_constrained_subgraph`]),
/// so atoms with two π bonds and triple bonds are placed too. Where no
/// structure exists the bonds stay aromatic for perception to localize.
fn localize_in_canonical_order<T: Molecule>(molecule: &mut T, units: &[u8]) {
    let n = molecule.atomic_numbers().len();
    if units.len() != n {
        return;
    }
    let mut required: Vec<usize> = units.iter().map(|&u| usize::from(u)).collect();
    let mut bonds: Vec<(usize, usize)> = Vec::new();
    for atom in 0..n {
        for bond in molecule.get_atom_bonds(atom).unwrap_or_default() {
            match bond.bond_order() {
                BondOrder::Aromatic => {
                    if atom < bond.target() {
                        bonds.push((atom, bond.target()));
                    }
                }
                BondOrder::Double => required[atom] = required[atom].saturating_sub(1),
                BondOrder::Triple => required[atom] = required[atom].saturating_sub(2),
                _ => (),
            }
        }
    }
    if bonds.is_empty() {
        return;
    }
    bonds.sort_unstable();
    let mut edges = Vec::new();
    let mut owner = Vec::new();
    for (index, &(a, b)) in bonds.iter().enumerate() {
        let capacity = 2.min(required[a]).min(required[b]);
        for _ in 0..capacity {
            edges.push((a, b));
            owner.push(index);
        }
    }
    let priority: Vec<(usize, bool)> = (0..edges.len()).map(|edge| (edge, true)).collect();
    let Some(selection) = crate::molecule::matching::lexicographic_degree_constrained_subgraph(
        n, &edges, &required, &priority,
    ) else {
        return;
    };
    let mut order = vec![0usize; bonds.len()];
    for (edge, &taken) in selection.iter().enumerate() {
        if taken {
            order[owner[edge]] += 1;
        }
    }
    for (index, &(a, b)) in bonds.iter().enumerate() {
        let bond_order = match order[index] {
            0 => BondOrder::Single,
            1 => BondOrder::Double,
            _ => BondOrder::Triple,
        };
        for (from, to) in [(a, b), (b, a)] {
            if let Some(atom_bonds) = molecule.get_atom_bonds_mut(from) {
                for bond in atom_bonds.iter_mut().filter(|bond| bond.target() == to) {
                    bond.bond_order = bond_order;
                }
            }
        }
    }
}

/// Vertex kinds of the stereo gadgets, in the order their colours follow the
/// molecule's own colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GadgetKind {
    Hydrogen = 0,
    LonePair = 1,
    Face = 2,
    ArcTail = 3,
    ArcHead = 4,
    Cis = 5,
    Trans = 6,
    Slot = 7,
    SquareEdge = 8,
}

/// Vertices and edges that build a molecule's stereochemistry into the graph
/// that is labeled.
struct StereoGadgets {
    first_free_vertex: usize,
    /// The kind of each new vertex, numbered from the first free vertex, with
    /// the isotope for a hydrogen (0 where none is stated).
    colours: Vec<(GadgetKind, u16)>,
    /// Undirected edges, by vertex number.
    edges: Vec<(usize, usize)>,
}

impl StereoGadgets {
    fn add(&mut self, kind: GadgetKind) -> usize {
        self.add_with_isotope(kind, 0)
    }

    fn add_with_isotope(&mut self, kind: GadgetKind, isotope: u16) -> usize {
        self.colours.push((kind, isotope));
        self.first_free_vertex + self.colours.len() - 1
    }

    /// The vertex of a ligand: a skeleton atom is its own vertex; a hydrogen,
    /// which is not a vertex of the labeled graph, and a lone pair get one of
    /// their own joined to the centre.
    fn ligand(
        &mut self,
        ligand: usize,
        centre: usize,
        number_of_heavy_atoms: usize,
        isotope: u16,
    ) -> usize {
        if ligand == LONE_PAIR || ligand >= number_of_heavy_atoms {
            // A hydrogen keeps its isotope, so that protium, deuterium and
            // tritium on one centre are told apart.
            let v = if ligand == LONE_PAIR {
                self.add(GadgetKind::LonePair)
            } else {
                self.add_with_isotope(GadgetKind::Hydrogen, isotope)
            };
            self.edges.push((v, centre));
            v
        } else {
            ligand
        }
    }

    /// A face vertex joined to `anchors` carrying the cyclic order
    /// `cycle[0] -> cycle[1] -> cycle[2]` of three vertices, each arc a tail
    /// vertex joined to its first vertex and a head vertex joined to its second.
    fn oriented_triangle(&mut self, anchors: &[usize], cycle: [usize; 3]) {
        let face = self.add(GadgetKind::Face);
        for &anchor in anchors {
            self.edges.push((face, anchor));
        }
        for step in 0..3 {
            let (from, to) = (cycle[step], cycle[(step + 1) % 3]);
            let tail = self.add(GadgetKind::ArcTail);
            let head = self.add(GadgetKind::ArcHead);
            self.edges.extend([
                (tail, from),
                (head, to),
                (tail, head),
                (tail, face),
                (head, face),
            ]);
        }
    }

    /// A tetrahedral arrangement of four ligand vertices, listed in the order
    /// `stored` is kept against: for each ligand as viewpoint, the cyclic order
    /// of the other three seen from it. A permutation of the ligands preserves
    /// this set of oriented faces exactly when it is even.
    fn tetrahedron(
        &mut self,
        centre: usize,
        ligands: &[usize; 4],
        vertices: &[usize; 4],
        stored: u8,
    ) {
        for viewpoint in 0..4 {
            let rest: Vec<usize> = (0..4).filter(|&i| i != viewpoint).collect();
            let order: Vec<usize> = std::iter::once(viewpoint)
                .chain(rest.iter().copied())
                .map(|i| ligands[i])
                .collect();
            // `@` (1): seen from the viewpoint, the others in this order turn
            // counterclockwise.
            let tag = tetrahedral_tag_for_order(stored, ligands, &order);
            let cycle = if tag == 1 {
                [rest[0], rest[1], rest[2]]
            } else {
                [rest[0], rest[2], rest[1]]
            };
            self.oriented_triangle(
                &[centre, vertices[viewpoint]],
                [vertices[cycle[0]], vertices[cycle[1]], vertices[cycle[2]]],
            );
        }
    }

    /// A polyhedral arrangement: one slot vertex per position, joined to the
    /// centre and to the ligand there, and the shape's structure on the slots.
    fn polyhedron(&mut self, centre: usize, shape: Shape, positions: &[u8], vertices: &[usize]) {
        let slots: Vec<usize> = (0..positions.len())
            .map(|_| self.add(GadgetKind::Slot))
            .collect();
        for (index, &position) in positions.iter().enumerate() {
            self.edges.push((slots[position as usize], centre));
            self.edges.push((slots[position as usize], vertices[index]));
        }
        match shape {
            Shape::Square => {
                for corner in 0..4 {
                    let edge = self.add(GadgetKind::SquareEdge);
                    self.edges.extend([
                        (edge, slots[corner]),
                        (edge, slots[(corner + 1) % 4]),
                        (edge, centre),
                    ]);
                }
            }
            Shape::Bipyramid | Shape::Octahedron => {
                for face in oriented_faces(shape) {
                    self.oriented_triangle(
                        &[centre],
                        [slots[face[0]], slots[face[1]], slots[face[2]]],
                    );
                }
            }
        }
    }
}

/// The ligand of a three-coordinate centre that is its lone pair.
const LONE_PAIR: usize = usize::MAX;

/// The polyhedra of the higher stereo classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    Square,
    Bipyramid,
    Octahedron,
}

/// Vertex coordinates of a shape, in the vertex labels of the chirality tables:
/// octahedron 0 = +z, 1 = +x, 2 = +y, 3 = -x, 4 = -y, 5 = -z; bipyramid axial
/// 0 = +z and 4 = -z, equatorial 1, 2, 3 at 0, 120 and 240 degrees.
fn shape_coordinates(shape: Shape) -> Vec<[f64; 3]> {
    let (c, s) = (-0.5, 3f64.sqrt() / 2.0);
    match shape {
        Shape::Octahedron => vec![
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, -1.0],
        ],
        Shape::Bipyramid => vec![
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [c, s, 0.0],
            [c, -s, 0.0],
            [0.0, 0.0, -1.0],
        ],
        Shape::Square => vec![
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
    }
}

/// The triangular faces of a bipyramid or octahedron, each listed so that it
/// turns counterclockwise seen from outside. A face is a triple of vertices no
/// two of which are opposite (octahedron), or an axial vertex with two
/// equatorial ones (bipyramid); the outward orientation is the one whose normal
/// points away from the centre.
fn oriented_faces(shape: Shape) -> Vec<[usize; 3]> {
    let points = shape_coordinates(shape);
    let n = points.len();
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    // Two vertices are opposite when they point in opposite directions.
    let opposite = |i: usize, j: usize| dot(points[i], points[j]) < -0.99;
    let mut faces = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                if opposite(i, j) || opposite(i, k) || opposite(j, k) {
                    continue;
                }
                let normal = cross(sub(points[j], points[i]), sub(points[k], points[i]));
                let centroid = [
                    points[i][0] + points[j][0] + points[k][0],
                    points[i][1] + points[j][1] + points[k][1],
                    points[i][2] + points[j][2] + points[k][2],
                ];
                // A triple through the centre (three equatorial bipyramid
                // vertices) is no face.
                if dot(normal, centroid).abs() < 1e-9 {
                    continue;
                }
                faces.push(if dot(normal, centroid) > 0.0 {
                    [i, j, k]
                } else {
                    [i, k, j]
                });
            }
        }
    }
    faces
}

/// The stereochemistry of a molecule as coloured graph structure, so that graph
/// isomorphisms of the extended graph are exactly the stereo-preserving ones.
///
/// *Tetrahedral centre and allene axis.* The four ligands (a tetrahedral
/// centre's index-sorted neighbours, the lone pair of a three-coordinate centre
/// last; an allene's index-sorted end substituents) get the oriented faces of
/// their tetrahedron, see [`StereoGadgets::tetrahedron`].
///
/// *Square-planar, trigonal-bipyramidal and octahedral centres.* The tag places
/// each index-sorted neighbour at a vertex of the shape (the chirality tables);
/// a slot vertex per position is joined to the centre and to its ligand, and
/// the slots carry the shape's structure: the 4-cycle of the square, whose
/// automorphisms are the dihedral group D4 of the square-planar descriptor; the
/// outward-oriented faces of the bipyramid and the octahedron, whose
/// orientation-preserving symmetries are the rotation groups D3 and O of those
/// descriptors. So an isomorphism of the extended graph maps a centre onto one
/// with an equivalent arrangement, and only then.
///
/// *Double bond with a stated geometry.* For every pair of heavy substituents
/// across it, a vertex coloured cis or trans is joined to both substituents and
/// to both atoms of the bond.
///
/// Returns `None` when there is no stereochemistry to encode.
fn stereo_gadgets<T: Molecule>(
    molecule: &T,
    number_of_heavy_atoms: usize,
    first_free_vertex: usize,
) -> Option<StereoGadgets> {
    let classes = molecule.chiral_classes()?;
    let mut gadgets = StereoGadgets {
        first_free_vertex,
        colours: Vec::new(),
        edges: Vec::new(),
    };
    for (centre, &class) in classes.iter().enumerate() {
        if centre >= number_of_heavy_atoms {
            continue;
        }
        match class {
            ChiralClass::TH(stored) => {
                let mut ligands = index_sorted_neighbors(molecule, centre);
                if ligands.len() == 3 {
                    ligands.push(LONE_PAIR);
                }
                let Ok(ligands) = <[usize; 4]>::try_from(ligands) else {
                    continue;
                };
                let vertices = ligands.map(|ligand| {
                    let isotope = if ligand == LONE_PAIR {
                        0
                    } else {
                        molecule
                            .isotopes()
                            .and_then(|isotopes| isotopes.get(ligand).copied())
                            .unwrap_or(0)
                    };
                    gadgets.ligand(ligand, centre, number_of_heavy_atoms, isotope)
                });
                gadgets.tetrahedron(centre, &ligands, &vertices, stored);
            }
            ChiralClass::AL(stored) => {
                let Some(ligands) = index_sorted_allene_carriers(molecule, centre) else {
                    continue;
                };
                let vertices = ligands.map(|ligand| {
                    if ligand >= number_of_heavy_atoms {
                        // A hydrogen on an end of the allene: its vertex hangs
                        // off that end, not off the centre.
                        let end = molecule.atom_bonds()[ligand][0].target();
                        gadgets.ligand(
                            ligand,
                            end,
                            number_of_heavy_atoms,
                            molecule
                                .isotopes()
                                .and_then(|isotopes| isotopes.get(ligand).copied())
                                .unwrap_or(0),
                        )
                    } else {
                        ligand
                    }
                });
                gadgets.tetrahedron(centre, &ligands, &vertices, stored);
            }
            ChiralClass::SP(config) | ChiralClass::TB(config) | ChiralClass::OH(config) => {
                let ligands = index_sorted_neighbors(molecule, centre);
                let (shape, positions): (Shape, &[u8]) = match class {
                    ChiralClass::SP(_) if ligands.len() == 4 => (
                        Shape::Square,
                        SP_VERTEX_TABLE.get(config as usize - 1)?.as_slice(),
                    ),
                    ChiralClass::TB(_) if ligands.len() == 5 => (
                        Shape::Bipyramid,
                        TB_VERTEX_TABLE.get(config as usize - 1)?.as_slice(),
                    ),
                    ChiralClass::OH(_) if ligands.len() == 6 => (
                        Shape::Octahedron,
                        OH_VERTEX_TABLE.get(config as usize - 1)?.as_slice(),
                    ),
                    _ => continue,
                };
                let vertices: Vec<usize> = ligands
                    .iter()
                    .map(|&ligand| {
                        let isotope = molecule
                            .isotopes()
                            .and_then(|isotopes| isotopes.get(ligand).copied())
                            .unwrap_or(0);
                        gadgets.ligand(ligand, centre, number_of_heavy_atoms, isotope)
                    })
                    .collect();
                gadgets.polyhedron(centre, shape, positions, &vertices);
            }
            _ => {}
        }
    }
    let (sides, bonds) = compute_cistrans_sides(molecule);
    for (a, b) in bonds {
        let heavy_sides = |end: usize| -> Vec<(usize, bool)> {
            let mut list: Vec<(usize, bool)> = sides
                .iter()
                .filter(|&(&(atom, substituent), _)| {
                    atom == end && substituent < number_of_heavy_atoms
                })
                .map(|(&(_, substituent), &side)| (substituent, side))
                .collect();
            list.sort_unstable();
            list
        };
        let (on_a, on_b) = (heavy_sides(a), heavy_sides(b));
        for &(x, side_x) in &on_a {
            for &(y, side_y) in &on_b {
                let kind = if side_x == side_y {
                    GadgetKind::Cis
                } else {
                    GadgetKind::Trans
                };
                let v = gadgets.add(kind);
                gadgets.edges.extend([(v, x), (v, y), (v, a), (v, b)]);
            }
        }
    }
    if gadgets.colours.is_empty() {
        return None;
    }
    Some(gadgets)
}

#[cfg(test)]
mod gadget_tests {
    use super::*;

    /// Applies a vertex permutation to oriented faces and normalizes each face
    /// to start at its smallest vertex, keeping its orientation.
    fn mapped(faces: &[[usize; 3]], permutation: &[u8]) -> Vec<[usize; 3]> {
        let mut out: Vec<[usize; 3]> = faces
            .iter()
            .map(|f| {
                let g = [
                    permutation[f[0]] as usize,
                    permutation[f[1]] as usize,
                    permutation[f[2]] as usize,
                ];
                let start = (0..3).min_by_key(|&i| g[i]).unwrap();
                [g[start], g[(start + 1) % 3], g[(start + 2) % 3]]
            })
            .collect();
        out.sort_unstable();
        out
    }

    #[test]
    fn rotation_tables_preserve_the_oriented_faces_and_a_reflection_does_not() {
        for (shape, rotations, reflection, count) in [
            (
                Shape::Octahedron,
                OCT_ROTATIONS.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
                vec![5u8, 1, 2, 3, 4, 0],
                8,
            ),
            (
                Shape::Bipyramid,
                TB_ROTATIONS.iter().map(|r| r.to_vec()).collect::<Vec<_>>(),
                vec![4u8, 1, 2, 3, 0],
                6,
            ),
        ] {
            let faces = oriented_faces(shape);
            assert_eq!(faces.len(), count);
            let identity = mapped(&faces, &(0..faces.len().max(6) as u8).collect::<Vec<_>>());
            for rotation in rotations {
                assert_eq!(
                    mapped(&faces, &rotation),
                    identity,
                    "{shape:?} {rotation:?}"
                );
            }
            assert_ne!(mapped(&faces, &reflection), identity, "{shape:?}");
        }
    }

    #[test]
    fn square_rotation_table_is_the_symmetry_group_of_the_cycle() {
        let edges = |p: &[u8]| {
            let mut e: Vec<(u8, u8)> = (0..4)
                .map(|i| {
                    let (a, b) = (p[i], p[(i + 1) % 4]);
                    (a.min(b), a.max(b))
                })
                .collect();
            e.sort_unstable();
            e
        };
        let identity = edges(&[0, 1, 2, 3]);
        for rotation in SP_ROTATIONS {
            let image: Vec<u8> = (0..4).map(|i| rotation[i]).collect();
            assert_eq!(edges(&image), identity);
        }
    }
}
