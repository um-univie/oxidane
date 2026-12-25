use crate::bitset::BitSet;
use crate::molecule::base::CoreInternals;
use crate::molecule::bond::BondSet;
use crate::{
    molecule::base::MoleculeCore, molecule::bond::BondOrder, molecule::chirality::ChiralClass,
    molecule::graph::MoleculeGraph, molecule::utils::order_tuple,
};

#[derive(Debug, PartialEq, Eq)]
pub enum AromaticityType {
    Aromatic,
    MoebiusAromatic,
    AntiAromatic,
    Metallocenic,
    NonAromatic,
}

#[derive(PartialEq, Clone, Copy, Debug)]
pub enum AromaticityFlag {
    PotentiallyAromaticZeroElectrons = 0,
    PotentiallyAromaticOneElectron = 1,
    PotentiallyAromaticTwoElectrons = 2,
    NotAromatic = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AromaticityModel {
    Daylight = 0,
    OpenSMILES = 1,
    /// The OpenSMILES electron rules, decided over the molecule's ring family
    /// rather than over paths out of each bond -- see
    /// [`crate::molecule::ring_aromaticity`].
    ///
    /// The two differ only in *what is scored*: the per-atom electron counts,
    /// the exocyclic rule and the Kekule check are the ones the path search
    /// uses. What the ring model buys is that its search is polynomial and its
    /// answer is a union rather than whichever witness was found first, so no
    /// bound on the work can move the answer.
    Rings = 2,
}

const AROMATICITY_MODEL_DAYLIGHT: [AromaticityFlag; 34] = [
    AromaticityFlag::NotAromatic, // 0: Default/invalid atom
    AromaticityFlag::NotAromatic, // 1: Boron with 0 charge, valency=3, bond_count=3
    AromaticityFlag::NotAromatic, // 2: Boron with 0 charge, valency=3, bond_count=2 or -1 charge, valency=4, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 3: Carbon with 0 charge, standard aromatic (temp_lookup_index=3)
    AromaticityFlag::PotentiallyAromaticOneElectron, // 4: Carbon with 0 charge, multiple aromatic bonds or exocyclic double bond
    AromaticityFlag::PotentiallyAromaticZeroElectrons, // 5: Carbon with 0 charge, exocyclic double bond to non-carbon
    AromaticityFlag::PotentiallyAromaticOneElectron, // 6: Carbon with -1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 7: Carbon with -1 charge, valency=3, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 8: Carbon with +1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticZeroElectrons, // 9: Carbon with +1 charge, valency=3, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 10: Nitrogen with 0 charge, valency=3/4, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 11: Nitrogen with 0 charge, valency=3/4, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 12: Nitrogen with 0 charge, valency=5, bond_count=3, N-oxide
    AromaticityFlag::PotentiallyAromaticOneElectron, // 13: Nitrogen with +1 charge, valency=4, bond_count=3, exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 14: Nitrogen with -1 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 15: Nitrogen with +1 charge, valency=4, bond_count=3, no exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 16: Oxygen with 0 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 17: Oxygen with +1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 18: Sulfur with 0 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 19: Sulfur with +1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 20: Sulfur with 0 charge, valency=4, bond_count=3, exocyclic double bond to oxygen
    AromaticityFlag::NotAromatic, // 21: Sulfur with +1 charge, valency=3, bond_count=3, exocyclic bond to oxygen
    AromaticityFlag::PotentiallyAromaticOneElectron, // 22: Phosphorus with 0 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 23: Phosphorus with 0 charge, valency=3, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 24: Phosphorus with 0 charge, valency=5, bond_count=3, exocyclic bond to oxygen
    AromaticityFlag::PotentiallyAromaticOneElectron, // 25: Phosphorus with +1 charge, valency=4, bond_count=3, exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 26: Phosphorus with -1 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 27: Phosphorus with +1 charge, valency=4, bond_count=3, no exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 28: Selenium with 0 charge, valency=2, or a selenoxide [Se](=O) / [Se+]([O-])
    AromaticityFlag::PotentiallyAromaticOneElectron, // 29: Selenium with +1 charge, valency=4, bond_count=2
    AromaticityFlag::NotAromatic,                    // 30: Tellurium with 0 charge, valency=2
    AromaticityFlag::NotAromatic, // 31: Tellurium with +1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 32: Arsenic with 0 charge, valency=3, bond_count=3
    AromaticityFlag::NotAromatic, // 33: Arsenic with +1 charge, valency=4, bond_count=3
];

const AROMATICITY_MODEL_OPENSMILES: [AromaticityFlag; 34] = [
    AromaticityFlag::NotAromatic, // 0: Default/invalid atom
    AromaticityFlag::PotentiallyAromaticZeroElectrons, // 1: Boron with 0 charge, valency=3, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 2: Boron with 0 charge, valency=3, bond_count=2 or -1 charge, valency=4, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 3: Carbon with 0 charge, standard aromatic (temp_lookup_index=3)
    AromaticityFlag::PotentiallyAromaticOneElectron, // 4: Carbon with 0 charge, multiple aromatic bonds or exocyclic double bond
    AromaticityFlag::PotentiallyAromaticZeroElectrons, // 5: Carbon with 0 charge, exocyclic double bond to non-carbon
    AromaticityFlag::PotentiallyAromaticOneElectron, // 6: Carbon with -1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 7: Carbon with -1 charge, valency=3, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 8: Carbon with +1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticZeroElectrons, // 9: Carbon with +1 charge, valency=3, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 10: Nitrogen with 0 charge, valency=3/4, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 11: Nitrogen with 0 charge, valency=3/4, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 12: Nitrogen with 0 charge, valency=5, bond_count=3, N-oxide
    AromaticityFlag::PotentiallyAromaticZeroElectrons, // 13: Nitrogen with +1 charge, valency=4, bond_count=3, exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons,  // 14: Nitrogen with -1 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 15: Nitrogen with +1 charge, valency=4, bond_count=3, no exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 16: Oxygen with 0 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 17: Oxygen with +1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 18: Sulfur with 0 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 19: Sulfur with +1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 20: Sulfur with 0 charge, valency=4, bond_count=3, exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 21: Sulfur with +1 charge, valency=3, bond_count=3, exocyclic bond to oxygen
    AromaticityFlag::PotentiallyAromaticOneElectron, // 22: Phosphorus with 0 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 23: Phosphorus with 0 charge, valency=3, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 24: Phosphorus with 0 charge, valency=5, bond_count=3, exocyclic bond to oxygen
    AromaticityFlag::PotentiallyAromaticZeroElectrons, // 25: Phosphorus with +1 charge, valency=4, bond_count=3, exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons,  // 26: Phosphorus with -1 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 27: Phosphorus with +1 charge, valency=4, bond_count=3, no exocyclic double bond to oxygen
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 28: Selenium with 0 charge, valency=2, or a selenoxide [Se](=O) / [Se+]([O-])
    AromaticityFlag::PotentiallyAromaticOneElectron, // 29: Selenium with +1 charge, valency=4, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 30: Tellurium with 0 charge, valency=2
    AromaticityFlag::PotentiallyAromaticOneElectron, // 31: Tellurium with +1 charge, valency=3, bond_count=2
    AromaticityFlag::PotentiallyAromaticTwoElectrons, // 32: Arsenic with 0 charge, valency=3, bond_count=3
    AromaticityFlag::PotentiallyAromaticOneElectron, // 33: Arsenic with +1 charge, valency=4, bond_count=3
];

/// The model perception uses when a caller does not name one.
///
/// Parsing and canonization both perceive, and both have to perceive under the
/// *same* model or a molecule read one way and canonized the other is compared
/// against itself under two different chemistries. Rather than thread a model
/// through every entry point, they ask here.
///
/// It answers [`AromaticityModel::OpenSMILES`] unless it has been told
/// otherwise, by [`set_default_aromaticity_model`] or by the environment
/// variable `OXIDANE_AROMATICITY` (`daylight`, `opensmiles` or `rings`), which
/// is read once. The environment is what lets one binary sweep a corpus under
/// both models without being rebuilt -- which is how the ring model is
/// measured against the path search.
pub fn default_aromaticity_model() -> AromaticityModel {
    match DEFAULT_MODEL.load(std::sync::atomic::Ordering::Relaxed) {
        UNSET => {
            let model = match std::env::var("OXIDANE_AROMATICITY")
                .map(|value| value.trim().to_ascii_lowercase())
                .as_deref()
            {
                Ok("daylight") => AromaticityModel::Daylight,
                Ok("rings") | Ok("ring") => AromaticityModel::Rings,
                _ => AromaticityModel::OpenSMILES,
            };
            DEFAULT_MODEL.store(model as u8, std::sync::atomic::Ordering::Relaxed);
            model
        }
        0 => AromaticityModel::Daylight,
        2 => AromaticityModel::Rings,
        _ => AromaticityModel::OpenSMILES,
    }
}

/// Sets what [`default_aromaticity_model`] answers, for the whole process.
///
/// Perception decides what a canonical form *is*, so two molecules compared
/// across a change of this setting are not comparable. Set it once, before
/// anything is parsed.
pub fn set_default_aromaticity_model(model: AromaticityModel) {
    DEFAULT_MODEL.store(model as u8, std::sync::atomic::Ordering::Relaxed);
}

const UNSET: u8 = u8::MAX;
static DEFAULT_MODEL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(UNSET);

/// The working buffers one aromaticity perception needs.
///
/// Every field is sized by the molecule and cleared before use, never read
/// across calls: this is scratch space, not state. Keeping it lets a caller
/// that perceives many molecules pay for the allocations once.
#[derive(Debug, Default, Clone)]
pub struct AromaticityScratch {
    /// The ring model's buffers, kept for the same reason as the rest: it
    /// perceives a ring family per molecule and would otherwise allocate one.
    pub(crate) ring_finder: crate::molecule::ring_aromaticity::RingFinder,
    /// Which atoms could put an orbital into a ring, worked out before the
    /// rings are and used again when the π-capable bonds are taken.
    pub(crate) pi_capable: Vec<bool>,
    pub(crate) atoms_in_rings_placeholder: BitSet,
    pub(crate) bonds_in_rings_placeholder: BondSet,
    pub(crate) aromaticity_flags: Vec<AromaticityFlag>,
    pub(crate) aromatic_atoms: Vec<bool>,
    pub(crate) aromatic_bonds: BondSet,
    pub(crate) visited: Vec<u8>,
}

/// Perceives aromaticity, keeping its working buffers between molecules.
///
/// [`MoleculeAromaticity::aromatize`] allocates a fresh set of buffers on every
/// call, which is most of what the allocator is asked to do when parsing a
/// stream of SMILES. An `Aromatizer` holds them:
///
/// ```
/// use oxidane::prelude::*;
/// use oxidane::molecule::aromaticity::{AromaticityModel, Aromatizer};
///
/// let mut aromatizer = Aromatizer::new();
/// for smiles in ["C1=CC=CC=C1", "C1=CC=NC=C1"] {
///     let mut molecule = MolecularGraph::from_smiles_single(smiles).unwrap();
///     aromatizer
///         .aromatize(&mut molecule, AromaticityModel::OpenSMILES, None, false)
///         .unwrap();
///     assert_eq!(molecule.get_aromatic_atoms().len(), 6);
/// }
/// ```
///
/// The result is identical to calling the trait method; only the allocation
/// traffic differs. Hold one per thread -- it is not shared, and it is cheap to
/// create if a thread only ever does one molecule.
#[derive(Debug, Default, Clone)]
pub struct Aromatizer {
    scratch: AromaticityScratch,
}

impl Aromatizer {
    pub fn new() -> Self {
        Self::default()
    }

    /// Perceives aromaticity in `molecule`, reusing this aromatizer's buffers.
    pub fn aromatize<M: MoleculeAromaticity + ?Sized>(
        &mut self,
        molecule: &mut M,
        aromaticity_model: AromaticityModel,
        path_length_limit: Option<usize>,
        strict_flag: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        molecule.aromatize_with(
            &mut self.scratch,
            aromaticity_model,
            path_length_limit,
            strict_flag,
        )
    }
}

thread_local! {
    /// The aromatizer [`MoleculeAromaticity::aromatize`] borrows, so that
    /// existing callers get the buffer reuse without threading a handle
    /// through every signature.
    static AROMATIZER: std::cell::Cell<Aromatizer> = std::cell::Cell::new(Aromatizer::new());
}

/// A molecule whose aromatic bonds state more π demand than any assignment of
/// double bonds can satisfy, and which therefore has no Kekulé structure.
///
/// `O=c1ccccc1` is the shortest example: the carbonyl carbon has spent its π
/// bond outside the ring, and the five carbons left each want one double bond
/// among themselves, which an odd number of atoms cannot share out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KekulizationError {
    /// The atoms left wanting a π bond, in index order.
    pub atoms: Vec<usize>,
}

impl std::fmt::Display for KekulizationError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "the aromatic bonds cannot be written as alternating single and \
             double ones: no double bond is left for atom"
        )?;
        if self.atoms.len() > 1 {
            write!(formatter, "s")?;
        }
        for (position, atom) in self.atoms.iter().enumerate() {
            write!(formatter, "{} {atom}", if position == 0 { "" } else { "," })?;
        }
        Ok(())
    }
}

impl std::error::Error for KekulizationError {}

/// How far the aromatic path search may walk from the bond it is asking about.
///
/// The bound has to be a constant rather than a budget: a search that stops
/// when it runs out of work stops in a place the atom numbering chose, and
/// aromaticity that depends on the numbering is a canonical form that does
/// too. A constant depth stops in the same place for every writing of the
/// molecule.
///
/// The cost is then at most `bonds * branching^depth`, cut far below that by
/// the pruning in [`CycleSearch`], rather than exponential in the
/// atom count, and what it buys is paid for in cycles longer than the depth,
/// which are never perceived as cycles. Open Babel, which this search is a port
/// of, uses 14 (`OBAromaticTyperMolState::CheckAromaticity`); RDKit's
/// ring-combination search caps candidate rings at 24, "a bit bigger than the
/// outer ring in a porphyrin".
///
/// Twenty-four is measured rather than chosen. Against the unbounded search
/// over PubChem's first 200,000 records, and against the 70-heavy-atom
/// fullerene ester that the unbounded search cannot canonize consistently:
///
/// | depth | records whose canonical SMILES moves | that fullerene |
/// |---|---|---|
/// | 14 | 382 / 200,000 | 0.001 s |
/// | 18 | 24 | 0.01 s |
/// | 20 | 16 | 0.02 s |
/// | 24 | 2 | 0.06 s |
/// | 30 | 1 | 2.8 s |
///
/// At 14 the porphyrins go: a depth shorter than the macrocycle loses the
/// pyrroles with it. At 24 what still moves is two vat dyes whose conjugated
/// circuit is longer than any ring anyone would draw.
///
/// The search has no other limit: no step budget, no time limit. Its worst case
/// is therefore set by the graph alone, and it is small in practice: the
/// 270-atom fused-thiophene macrocycle CID 122232324 and C60 each take under
/// 0.01 s.
const AROMATIC_PATH_DEPTH: usize = 24;

pub trait MoleculeAromaticity: MoleculeCore + MoleculeGraph {
    /// Detects and marks aromatic systems in a molecule according to a specified aromaticity model.
    ///
    /// This implementation follows the approach described in [reference to paper/algorithm],
    /// which involves:
    /// 1. Identifying cyclic structures in the molecule
    /// 2. Determining potential aromatic atoms based on element type and bonding
    /// 3. Finding aromatic cycles that satisfy Hückel's rule (4n+2 π electrons)
    /// 4. Marking bonds in aromatic systems as aromatic
    ///
    /// # Arguments
    /// * `aromaticity_model` - The model to use for determining aromaticity (e.g., Daylight, OpenSMILES)
    /// * `path_length_limit` - Optional limit on path length for cycle detection
    /// * `strict_flag` - Whether to use stricter criteria for aromaticity
    ///
    /// # Returns
    /// `Ok(())` if aromatization was successful, or an error if something went wrong
    ///
    /// # Examples
    /// ```
    /// use oxidane::prelude::*;
    /// use oxidane::molecule::aromaticity::AromaticityModel;
    ///
    ///
    /// let mut mol = MolecularGraph::from_smiles("C=1C=CC=CC=1").unwrap();
    /// let mut mol = mol.first().unwrap().clone();
    /// mol.aromatize(AromaticityModel::Daylight, None, false).unwrap();
    /// assert!(mol.get_aromatic_atoms().len() == 6);
    /// ```
    fn aromatize(
        &mut self,
        aromaticity_model: AromaticityModel,
        path_length_limit: Option<usize>,
        strict_flag: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        // Borrowed from the thread's own [`Aromatizer`] so that perceiving one
        // molecule after another reuses the buffers instead of allocating a
        // fresh set for each. Taken out and put back rather than held borrowed,
        // so that anything reachable from here which itself perceives
        // aromaticity gets its own scratch instead of a panic.
        let mut aromatizer = AROMATIZER.take();
        let result = aromatizer.aromatize(self, aromaticity_model, path_length_limit, strict_flag);
        AROMATIZER.set(aromatizer);
        result
    }

    /// [`MoleculeAromaticity::aromatize`] against buffers the caller owns.
    ///
    /// Perception allocates a vector per atom, two hash sets of bonds and a
    /// ring-membership set every time it runs, and it runs once per molecule
    /// parsed. Handing it a scratch that outlives the molecule turns that into
    /// a `clear` and a `resize`.
    fn aromatize_with(
        &mut self,
        scratch: &mut AromaticityScratch,
        aromaticity_model: AromaticityModel,
        path_length_limit: Option<usize>,
        strict_flag: bool,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let model = aromaticity_model;
        // A dative bond is a lone pair lent to a metal, not one of the donor's
        // σ bonds, and the electron counts below read an atom's σ bonds as the
        // length of its bond list. Perceiving with the dative bonds set aside
        // keeps `c1cc[n](->[Ag+])cc1` a pyridine. They go back where they were:
        // the order of a bond list is what a stereo tag is read against.
        if self
            .atom_bonds()
            .iter()
            .any(|bonds| bonds.iter().any(|bond| bond.bond_order().is_dative()))
        {
            let mut set_aside = Vec::new();
            for (atom, bonds) in self.atom_bonds_mut().iter_mut().enumerate() {
                for position in (0..bonds.len()).rev() {
                    if bonds.as_slice()[position].bond_order().is_dative() {
                        set_aside.push((atom, position, bonds.remove(position)));
                    }
                }
            }
            let result =
                self.aromatize_with(scratch, aromaticity_model, path_length_limit, strict_flag);
            for (atom, position, bond) in set_aside.into_iter().rev() {
                self.atom_bonds_mut()[atom].insert(position, bond);
            }
            return result;
        }
        let num_atoms = self.len();

        let AromaticityScratch {
            ring_finder,
            pi_capable,
            atoms_in_rings_placeholder,
            bonds_in_rings_placeholder,
            aromaticity_flags,
            aromatic_atoms,
            aromatic_bonds,
            visited,
        } = &mut *scratch;
        // Before any ring is looked for: an aromatic ring is three or more
        // atoms that can each put an orbital into it, and each of them needs
        // two neighbours to have a ring at all. Counting those is one pass over
        // the atoms and no ring perception, so a molecule whose rings are all
        // saturated -- a sugar, a piperidine, a steroid's aliphatic half --
        // never pays for the walk that would find them.
        //
        // The test is the one `pi_system::is_pi_capable` applies, so it can
        // only exclude atoms that perception would have excluded later: a
        // neutral CH2 with four sigma bonds and no π demand, a quaternary
        // ammonium, an sp3 oxygen. It is skipped when the input wrote aromatic
        // bonds, because those still have to be localized below whatever the
        // atoms turn out to be.
        pi_capable.clear();
        pi_capable.resize(num_atoms, false);
        for atom in 0..num_atoms {
            let demand = crate::molecule::pi_system::pi_demand(self, atom).unwrap_or(0);
            pi_capable[atom] = crate::molecule::pi_system::is_pi_capable(self, atom, demand);
        }

        let wrote_aromatic_bonds = (0..num_atoms).any(|atom| {
            self.get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .any(|bond| bond.bond_order() == BondOrder::Aromatic)
        });
        if !wrote_aromatic_bonds {
            // An atom of an aromatic ring has two neighbours on that ring, and
            // they are π-capable too, so what has to exist is three atoms that
            // are π-capable and have two π-capable neighbours. Fewer than that
            // and no ring can be aromatic, whatever the rings turn out to be.
            let mut capable = 0;
            for atom in 0..num_atoms {
                if !pi_capable[atom] {
                    continue;
                }
                let neighbours = self
                    .get_atom_bonds(atom)
                    .unwrap_or_default()
                    .iter()
                    .filter(|bond| pi_capable.get(bond.target()).copied().unwrap_or(false))
                    .count();
                if neighbours >= 2 {
                    capable += 1;
                    if capable == 3 {
                        break;
                    }
                }
            }
            if capable < 3 {
                return Ok(());
            }
        }

        self.find_cyclic_bonds_and_atoms_into(
            atoms_in_rings_placeholder,
            bonds_in_rings_placeholder,
        );

        // If there are no cycles, we can return early
        if atoms_in_rings_placeholder.is_empty() {
            return Ok(());
        }

        // Perceive from a Kekulé structure, always.
        //
        // Everything below reads bond orders -- how many double bonds an atom
        // has, how many aromatic ones -- so it answers differently for the two
        // ways of writing one compound. What hid that was the write-back at the
        // end only ever *adding* aromatic bonds: a bond the input wrote
        // aromatic and perception rejected kept its order, so a lower-case
        // input silently retained rings perception had just refused, and the
        // two writings agreed by repair rather than by agreement. That repair
        // held only while perception was permissive enough to accept whatever
        // the input asserted. Localizing first removes the difference instead
        // of patching it.
        // Perception itself stays tolerant of a molecule that cannot be
        // localized: the offending bonds keep the order they were written with,
        // and everything around them is perceived as usual. Rejecting such a
        // molecule is the reader's job, not perception's -- see
        // `SmilesParseOptions`.
        let _ = self.localize_aromatic_bonds();
        // Which bonds change between the Kekulé structures of the molecule. The
        // electron count of an atom whose double bond can lie in a ring or leave
        // it depends on the structure, so such an atom is given the counts of
        // every structure (`alternative_flags` below) instead of the count of
        // the one that happened to be written.
        let kekule = crate::molecule::pi_system::kekule_classes(self);

        let atoms_in_cycles =
            (0..num_atoms).filter(|index| atoms_in_rings_placeholder.contains(*index));
        aromaticity_flags.clear();
        aromaticity_flags.resize(num_atoms, AromaticityFlag::NotAromatic);

        let model_kind = aromaticity_model;
        let aromaticity_model = match aromaticity_model {
            AromaticityModel::Daylight => &AROMATICITY_MODEL_DAYLIGHT,
            AromaticityModel::OpenSMILES | AromaticityModel::Rings => &AROMATICITY_MODEL_OPENSMILES,
        };

        aromatic_atoms.clear();
        aromatic_atoms.resize(self.len(), false);
        aromatic_bonds.clear();

        // Classification asks whether an atom's double bond leaves the ring,
        // and for that "ring" has to mean a ring that could carry a π system
        // rather than any cycle at all -- see [`conjugated_ring_bonds`], whose
        // documentation carries the pair of molecules that separates the two.
        let conjugated_bonds = crate::molecule::pi_system::conjugated_ring_bonds_with(
            self,
            bonds_in_rings_placeholder,
            pi_capable,
        );

        for index in atoms_in_cycles {
            if self.is_atom_aromatic(index) {
                aromatic_atoms[index] = true;
            }
            let aromaticity_flag =
                self.handle_aromatic_atom(index, aromaticity_model, &conjugated_bonds);

            aromaticity_flags[index] = aromaticity_flag;
        }

        // For an atom of a resonance component, the electron count under every
        // Kekulé structure: its double bond is moved to each alternating bond
        // whose kind (in a conjugated ring or leaving it, and to which element
        // and charge) differs from the written one, the count is read, and the
        // bonds are put back. The set depends on the molecule alone.
        let mut alternatives: Vec<Vec<AromaticityFlag>> = vec![Vec::new(); num_atoms];
        for atom in 0..num_atoms {
            if kekule.component.get(atom).copied().unwrap_or(usize::MAX) == usize::MAX
                || !atoms_in_rings_placeholder.contains(atom)
            {
                continue;
            }
            let neighbours: Vec<(usize, BondOrder)> = self
                .get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .map(|bond| (bond.target(), bond.bond_order()))
                .collect();
            let Some(&(written, _)) = neighbours
                .iter()
                .find(|&&(b, order)| order == BondOrder::Double && kekule.is_alternating(atom, b))
            else {
                continue;
            };
            let kinds: Vec<(bool, u8, i8)> = neighbours
                .iter()
                .map(|&(b, _)| {
                    (
                        conjugated_bonds.contains(&order_tuple(atom, b)),
                        self.get_atomic_number(b),
                        self.get_atom_charge(b),
                    )
                })
                .collect();
            let written_kind = neighbours
                .iter()
                .position(|&(b, _)| b == written)
                .map(|index| kinds[index]);
            let mut seen: Vec<(bool, u8, i8)> = written_kind.into_iter().collect();
            for (index, &(b, order)) in neighbours.iter().enumerate() {
                // Only a single bond can take the moved π bond; an atom that
                // already holds two (a cumulated `=C=`) keeps both where they are.
                if b == written
                    || order != BondOrder::Single
                    || !kekule.is_alternating(atom, b)
                    || seen.contains(&kinds[index])
                {
                    continue;
                }
                seen.push(kinds[index]);
                set_bond_order_both(self, atom, written, BondOrder::Single);
                set_bond_order_both(self, atom, b, BondOrder::Double);
                let flag = self.handle_aromatic_atom(atom, aromaticity_model, &conjugated_bonds);
                set_bond_order_both(self, atom, b, BondOrder::Single);
                set_bond_order_both(self, atom, written, BondOrder::Double);
                if !alternatives[atom].contains(&flag) {
                    alternatives[atom].push(flag);
                }
            }
            if aromaticity_flags[atom] == AromaticityFlag::NotAromatic
                && let Some(&flag) = alternatives[atom]
                    .iter()
                    .find(|&&flag| flag != AromaticityFlag::NotAromatic)
            {
                aromaticity_flags[atom] = flag;
            }
        }

        // A halogen holds a π bond only when hypervalent, which no aromatic
        // writing can express and no reader restores from default valences. A
        // resonance component holding such a halogen is therefore never
        // aromatic, under any of its Kekulé structures, so that the answer does
        // not depend on which one was written (PubChem `C1=CCl=C2C(=Cl1)OO2`,
        // whose dioxete is a six-electron ring only in the structures where
        // its carbons do not bond to the chlorines).
        let mut excluded_components = Vec::new();
        for atom in 0..num_atoms {
            let component = kekule.component.get(atom).copied().unwrap_or(usize::MAX);
            if component != usize::MAX
                && crate::molecule::utils::is_halogen(self.get_atomic_number(atom))
                && !excluded_components.contains(&component)
            {
                excluded_components.push(component);
            }
        }
        if !excluded_components.is_empty() {
            for atom in 0..num_atoms {
                let component = kekule.component.get(atom).copied().unwrap_or(usize::MAX);
                if component != usize::MAX && excluded_components.contains(&component) {
                    aromaticity_flags[atom] = AromaticityFlag::NotAromatic;
                    alternatives[atom].clear();
                }
            }
        }

        // Reading an aromatic atom back gives it the π bonds of its default
        // valence inside the ring, and never more than one. An atom that holds
        // more there keeps its place in the ring only if it can do without
        // them: each π bond it loses hands it back one electron, so the number
        // lost has to be even, and the pairs are lone pairs of its element, as
        // the sulfur of a benzothiadiazole `N=S=N` has one. The tin of a
        // distannene whose Sn=Sn bond lies in a ring and the phosphorus of
        // `C1=P(=O)...` lose one π bond and would be read back with an unpaired
        // electron, and each phosphorus of `C1=[P+]=[P+]=CO1` needs two π bonds
        // in the ring, so none of them is aromatic. An exocyclic S=O, as in a
        // thiophene oxide, is kept by the reader and does not count. The π
        // bonds an atom may hold in rings are all of its π bonds less those on
        // exocyclic bonds of one order in every Kekulé structure, the same for
        // every writing.
        let units = crate::molecule::pi_system::pi_units(self);
        for (atom, flag) in aromaticity_flags.iter_mut().enumerate() {
            if *flag == AromaticityFlag::NotAromatic {
                continue;
            }
            let demand = crate::molecule::pi_system::pi_demand(self, atom).unwrap_or(0);
            let fixed_outside: u8 = self
                .get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .filter(|bond| {
                    !bonds_in_rings_placeholder.contains(&order_tuple(atom, bond.target()))
                        && !kekule.is_alternating(atom, bond.target())
                })
                .map(|bond| match bond.bond_order() {
                    BondOrder::Double => 1,
                    BondOrder::Triple => 2,
                    _ => 0,
                })
                .sum();
            let inside = units[atom].saturating_sub(fixed_outside);
            let cumulated = inside > 1 && demand > 1;
            let lost = inside.saturating_sub(demand);
            if cumulated
                || lost % 2 == 1
                || lost > 0 && !crate::molecule::pi_system::is_pi_capable(self, atom, 0)
            {
                *flag = AromaticityFlag::NotAromatic;
            }
        }

        // This has to be checked
        if aromaticity_flags
            .iter()
            .all(|flag| *flag == AromaticityFlag::NotAromatic)
        {
            return Ok(());
        }

        self.remove_potential_aromatics(aromaticity_flags, bonds_in_rings_placeholder);

        // This has to be checked
        if aromaticity_flags
            .iter()
            .all(|flag| *flag == AromaticityFlag::NotAromatic)
        {
            return Ok(());
        }

        // Basically we want to be able to limit how far we can travel
        let path_length = path_length_limit.unwrap_or(AROMATIC_PATH_DEPTH);

        self.find_the_aromatic_system(
            model_kind,
            ring_finder,
            atoms_in_rings_placeholder,
            bonds_in_rings_placeholder,
            &conjugated_bonds,
            path_length,
            aromaticity_flags,
            &alternatives,
            aromatic_atoms,
            aromatic_bonds,
            visited,
        );

        if strict_flag {
            for atom_index in 0..self.len() {
                let mut has_double_bond = false;
                if !aromatic_atoms[atom_index] {
                    aromaticity_flags[atom_index] = AromaticityFlag::NotAromatic;
                } else {
                    let bonds = self.get_atom_bonds(atom_index).unwrap_or_default();
                    for bond in bonds {
                        let neighbor_atom_index = bond.target();
                        let atom_order = order_tuple(atom_index, neighbor_atom_index);
                        if aromatic_bonds.contains(&atom_order)
                            || bond.bond_order() == BondOrder::Double
                        {
                            aromaticity_flags[atom_index] = AromaticityFlag::NotAromatic;
                            has_double_bond = true;
                            break;
                        }
                    }
                }

                if has_double_bond {
                    self.remove_potential_aromatics(aromaticity_flags, bonds_in_rings_placeholder);
                    self.find_the_aromatic_system(
                        model_kind,
                        ring_finder,
                        atoms_in_rings_placeholder,
                        bonds_in_rings_placeholder,
                        &conjugated_bonds,
                        path_length,
                        aromaticity_flags,
                        &alternatives,
                        aromatic_atoms,
                        aromatic_bonds,
                        visited,
                    )
                }
            }
        }

        // Only write aromatic what can be read back. Perception counts π
        // electrons ring by ring and can land on a ring no assignment of double
        // bonds reproduces -- `C1(=O)SN=S=C1` counts six over its five atoms,
        // but the two demands it leaves sit either side of a sulfur that has
        // none, so nothing can pair them. Written all in lower case such a ring
        // is a string this crate's own reader refuses, and refuses rightly.
        // Perception has to decline it instead.
        // The molecule reaching here is in Kekulé form, so the double bonds it
        // already carries are a candidate answer: when they leave nobody short,
        // they are a Kekulé structure for the set and the matching would only
        // confirm it. That witness holds for all but a handful of molecules in
        // a hundred thousand, and testing it is one pass over the set.
        if !crate::molecule::pi_system::aromatic_set_is_satisfied(self, aromatic_bonds) {
            let kekulization = crate::molecule::pi_system::kekulize(self, aromatic_bonds);
            if !kekulization.unsatisfied.is_empty() {
                aromatic_bonds.retain(|&(first, _)| !kekulization.is_atom_deficient(first));
            }
        }

        // A stated geometry holds its bond double in every Kekulé structure
        // (`pi_system::kekule_classes`), and so shapes which rings above came
        // out aromatic. If such a bond is itself aromatic now, the geometry is
        // one the aromatic writing cannot state, and keeping the rings it
        // shaped while dropping it made the answer depend on whether the
        // input stated it (PubChem CIDs 88564979, 136447222). Its geometry goes,
        // on both ends, and perception runs again without it. Geometries only
        // go, so this ends.
        // Both ends being tagged is not enough: in an ortho-quinodimethane the
        // ring bond between the two exocyclic carbons has a tagged atom at each
        // end, but the tags describe the exocyclic double bonds (PubChem CID
        // 163817866). The bond carries a stated geometry only when it is itself
        // double here, in the Kekulé form.
        let is_cis_trans = |class: Option<&ChiralClass>| {
            matches!(
                class,
                Some(ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise)
            )
        };
        let pinned_aromatic: Vec<usize> = aromatic_bonds
            .iter()
            .filter(|&&(first, second)| {
                self.chiral_classes().is_some_and(|classes| {
                    is_cis_trans(classes.get(first)) && is_cis_trans(classes.get(second))
                }) && self.get_atom_bonds(first).is_some_and(|bonds| {
                    bonds.iter().any(|bond| {
                        bond.target() == second && bond.bond_order() == BondOrder::Double
                    })
                })
            })
            .flat_map(|&(first, second)| [first, second])
            .collect();
        if !pinned_aromatic.is_empty() {
            if let Some(classes) = self.chiral_classes_mut() {
                for atom in pinned_aromatic {
                    classes[atom] = ChiralClass::None;
                }
            }
            return self.aromatize_with(scratch, model, path_length_limit, strict_flag);
        }

        for atom_index in 0..self.len() {
            let bonds = self.get_atom_bonds_mut(atom_index).unwrap_or_default();
            for bond in bonds.iter_mut() {
                let neighbor_atom_index = bond.target();
                let atom_order = order_tuple(atom_index, neighbor_atom_index);
                if aromatic_bonds.contains(&atom_order) {
                    bond.bond_order = BondOrder::Aromatic;
                }
            }
        }

        // A cis/trans tag left on an atom that no longer has a double bond
        // asserts a geometry about a bond perception has just read as aromatic,
        // and whether it is there at all depends on how the input was written.
        // `C1=CC=C(C=C1)/C=C/C` marks the ring carbon, because in the Kekule
        // form it carries a double bond next to a directional one; the same
        // compound written `c1ccccc1/C=C/C` does not. The tag is part of the
        // atom's canonization invariant, so the two writings were coloured
        // differently and canonicalized to different strings.
        let stale: Vec<usize> = (0..self.len())
            .filter(|&atom_index| {
                self.chiral_classes().is_some_and(|classes| {
                    matches!(
                        classes.get(atom_index),
                        Some(
                            ChiralClass::CisTransClockwise | ChiralClass::CisTransCounterclockwise
                        )
                    )
                }) && !self
                    .get_atom_bonds(atom_index)
                    .unwrap_or_default()
                    .iter()
                    .any(|bond| bond.bond_order() == BondOrder::Double)
            })
            .collect();
        if !stale.is_empty()
            && let Some(classes) = self.chiral_classes_mut()
        {
            for atom_index in stale {
                classes[atom_index] = ChiralClass::None;
            }
        }

        Ok(())
    }

    /// Rewrites every bond the input wrote aromatic as a single or a double
    /// one, so that perception is handed a Kekulé structure whatever it was
    /// given.
    ///
    /// Which bonds become double is decided by counting rather than by reading:
    /// each atom's π demand is what its element, charge and σ-connectivity
    /// require, less the π bonds already committed on the bonds that were *not*
    /// written aromatic. Satisfying as many of the remaining demands as
    /// possible over the aromatic bonds is a maximum matching, and it has to be
    /// an exact one -- a greedy pairing leaves atoms unpaired that could have
    /// been paired, and an unpaired demand is an unpaired electron, so a greedy
    /// answer invents radicals. Matched bonds become double, the rest single.
    ///
    /// A molecule handed over already in Kekulé form has no aromatic bond to
    /// rewrite and passes through untouched.
    ///
    /// # Errors
    ///
    /// [`KekulizationError`] when a connected run of aromatic bonds states more
    /// π demand than it can satisfy -- `O=c1ccccc1` is five carbons each wanting
    /// a double bond, and one of them must go without. Such a molecule has no
    /// Kekulé structure and is not a molecule; the bonds are left as they were
    /// found rather than localized, since which atom ends up short would
    /// otherwise depend on the order the atoms happen to be numbered in.
    fn localize_aromatic_bonds(&mut self) -> Result<(), KekulizationError> {
        let atom_count = self.len();

        // Perception calls this on every molecule and the parser has usually
        // localized it already, so the common case is that there is nothing to
        // do. Finding that out must not cost a hash set.
        let has_aromatic_bond = (0..atom_count).any(|atom| {
            self.get_atom_bonds(atom)
                .unwrap_or_default()
                .iter()
                .any(|bond| bond.bond_order() == BondOrder::Aromatic)
        });
        if !has_aromatic_bond {
            return Ok(());
        }

        let mut aromatic = BondSet::new();
        for atom in 0..atom_count {
            let Some(bonds) = self.get_atom_bonds(atom) else {
                continue;
            };
            for bond in bonds {
                let target = bond.target();
                if atom < target && bond.bond_order() == BondOrder::Aromatic {
                    aromatic.insert((atom, target));
                }
            }
        }

        let kekulization = crate::molecule::pi_system::kekulize(self, &aromatic);

        for atom_index in 0..atom_count {
            // A component with no Kekulé structure is left exactly as it was
            // found, and the rest of the molecule is localized around it.
            if kekulization.is_atom_deficient(atom_index) {
                continue;
            }
            let bonds = self.get_atom_bonds_mut(atom_index).unwrap_or_default();
            for bond in bonds.iter_mut() {
                let atom_order = order_tuple(atom_index, bond.target());
                if !aromatic.contains(&atom_order) {
                    continue;
                }
                let paired = kekulization
                    .matched
                    .get(atom_order.0)
                    .and_then(|partner| *partner)
                    .is_some_and(|partner| partner == atom_order.1);
                bond.bond_order = if paired {
                    BondOrder::Double
                } else {
                    BondOrder::Single
                };
            }
        }

        if kekulization.unsatisfied.is_empty() {
            Ok(())
        } else {
            Err(KekulizationError {
                atoms: kekulization.unsatisfied,
            })
        }
    }

    fn aromatize_opensmiles(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        self.aromatize(AromaticityModel::OpenSMILES, None, false)
    }
}

/// The helpers behind [`MoleculeAromaticity`], kept out of the public API.
pub(crate) trait AromaticityInternals: MoleculeAromaticity {
    // This could fail but the way we use it, it won't
    fn lookup_model(index: usize, aromaticity_model: &[AromaticityFlag]) -> AromaticityFlag {
        aromaticity_model[index]
    }

    fn handle_aromatic_atom(
        &self,
        atom_index: usize,
        aromaticity_model: &[AromaticityFlag],
        bonds_in_ring: &BondSet,
    ) -> AromaticityFlag {
        let atomic_number = self.get_atomic_number(atom_index);
        // An atom bonded past every valence its element has -- which the
        // lenient reader accepts -- has no π electrons to count. Counting it
        // made a ring with a five-bonded carbon aromatic when perceived from
        // one writing and not from another, so perception was not idempotent.
        let bonded = self.actual_valency(atom_index);
        if crate::molecule::base::saturating_valency(
            atomic_number,
            self.get_atom_charge(atom_index),
            bonded,
        )
        .is_none()
        {
            return Self::lookup_model(0, aromaticity_model);
        }
        // Heavier members of a group count their π electrons as the lightest
        // member with a handler does: the count depends on the valence shell,
        // the charge and the bonds, which a group shares. Leaving them out
        // made an aluminabenzene keep whichever Kekule form it was written in,
        // so two writings canonized to two strings.
        let index = match atomic_number {
            5 | 13 | 31 | 49 =>
            // Boron, aluminium, gallium, indium
            {
                self.handle_boron_aromaticity(atom_index)
            }
            // Silicon contributes as carbon does, as RDKit reads it: a
            // silabenzene is aromatic. Leaving it out made `[si]` rings
            // localize, and the Kekule form the reader happened to pick for
            // a fused system leaked into the canonical form.
            6 | 14 | 32 | 50 =>
            // Carbon, silicon, germanium, tin
            {
                self.handle_carbon_aromaticity(atom_index, bonds_in_ring)
            }
            7 =>
            // Nitrogen
            {
                self.handle_nitrogen_aromaticity(atom_index, bonds_in_ring)
            }
            8 =>
            // Oxygen
            {
                self.handle_oxygen_aromaticity(atom_index)
            }
            15 =>
            // Phosphorus
            {
                self.handle_phosphorus_aromaticity(atom_index, bonds_in_ring)
            }
            16 =>
            // Sulfur
            {
                self.handle_sulfur_aromaticity(atom_index, bonds_in_ring)
            }
            33 | 51 | 83 =>
            // Arsenic, antimony, bismuth
            {
                self.handle_arsenic_aromaticity(atom_index)
            }
            34 =>
            // Selenium
            {
                self.handle_selenium_aromaticity(atom_index, bonds_in_ring)
            }
            // Tellurium
            52 | 84 => self.handle_tellurium_aromaticity(atom_index),
            _ => 0,
        };
        Self::lookup_model(index as usize, aromaticity_model)
    }

    fn handle_boron_aromaticity(&self, atom_index: usize) -> u8 {
        let lookup_index = 0;
        let formal_charge = self.get_atom_charge(atom_index);

        let valency = self.actual_valency(atom_index);
        match formal_charge {
            0 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 {
                    if bond_count == 3 {
                        return 1;
                    }
                    if bond_count == 2 {
                        return 2;
                    }
                }
                if valency == 3 && bond_count == 3 {
                    return 1;
                }
                if valency == 3 && bond_count == 2 {
                    return 2;
                }
            }
            -1 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;
                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 3 {
                    return 2;
                }

                if valency == 4 && bond_count == 3 {
                    return 2;
                }
            }
            _ => (),
        }
        lookup_index
    }

    fn handle_carbon_aromaticity(&self, atom_index: usize, bonds_in_ring: &BondSet) -> u8 {
        let mut lookup_index = 0;
        let formal_charge = self.get_atom_charge(atom_index);
        match formal_charge {
            0 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let mut number_of_double_bonds = 0;
                let mut number_of_aromatic_bonds = 0;
                let mut is_exocyclic_double_bond = false;
                let mut is_any_non_carbon_neighbor = false;

                for bond in bonds.iter() {
                    let neighbor_atom_index = bond.target();
                    if bond.bond_order() == BondOrder::Double {
                        number_of_double_bonds += 1;

                        let atom_order = order_tuple(atom_index, neighbor_atom_index);
                        if !bonds_in_ring.contains(&atom_order) {
                            is_exocyclic_double_bond = true;
                            let neighbor_atomic_number =
                                self.get_atomic_number(neighbor_atom_index);
                            is_any_non_carbon_neighbor |= neighbor_atomic_number != 6;
                        }
                    }
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                let mut temp_lookup_index = 3;

                if number_of_aromatic_bonds > 1 {
                    temp_lookup_index = 4;
                }
                if is_exocyclic_double_bond {
                    temp_lookup_index = 4;
                }
                lookup_index = 5;
                if !is_any_non_carbon_neighbor {
                    lookup_index = temp_lookup_index
                }

                if number_of_double_bonds == 1 {
                    return lookup_index;
                } else {
                    if number_of_aromatic_bonds > 1 {
                        return 3;
                    }
                    return 0;
                }
            }
            -1 => {
                let valence = self.actual_valency(atom_index);
                let mut number_of_aromatic_bonds = 0;
                let mut number_of_single_bonds = 0;

                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                    if bond.bond_order() == BondOrder::Single {
                        number_of_single_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 {
                    if number_of_single_bonds == 1 {
                        return 7;
                    }
                    return 6;
                }

                if valence == 3 {
                    let bond_count = self.get_atom_bonds(atom_index).unwrap_or_default().len();

                    lookup_index = match bond_count {
                        2 => 6,
                        3 => 7,
                        _ => 0,
                    };
                }
            }
            1 => {
                let valence = self.actual_valency(atom_index);

                let mut number_of_aromatic_bonds = 0;
                let mut number_of_single_bonds = 0;

                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                    if bond.bond_order() == BondOrder::Single {
                        number_of_single_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 {
                    if number_of_single_bonds == 1 {
                        return 9;
                    }
                    return 8;
                }
                if valence == 3 {
                    let bond_count = self.get_atom_bonds(atom_index).unwrap_or_default().len();
                    lookup_index = match bond_count {
                        2 => 8,
                        3 => 9,
                        _ => 0,
                    };
                }
            }
            _ => (),
        }

        lookup_index
    }

    fn handle_nitrogen_aromaticity(&self, atom_index: usize, bonds_in_rings: &BondSet) -> u8 {
        let formal_charge = self.get_atom_charge(atom_index);
        let mut lookup_index = 0;
        let valency = self.actual_valency(atom_index);
        match formal_charge {
            0 => {
                let bonds = self.get_atom_bonds(atom_index).unwrap_or_default();
                let bond_count = bonds.len();

                let mut number_of_aromatic_bonds = 0;
                let mut number_of_single_bonds = 0;

                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                    if bond.bond_order() == BondOrder::Single {
                        number_of_single_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 {
                    if number_of_single_bonds == 1 {
                        return 11;
                    }
                    return 10;
                }

                if valency == 3 {
                    lookup_index = match bond_count {
                        2 => 10,
                        3 => 11,
                        _ => 0,
                    };
                }

                // N-Oxide stuff
                if valency == 5 && bond_count == 3 {
                    for bond in bonds {
                        let neighbor_index = bond.target();
                        let atom_order = order_tuple(atom_index, neighbor_index);
                        let bond_in_ring = bonds_in_rings.contains(&atom_order);
                        if !bond_in_ring && self.get_atomic_number(bond.target()) == 8 {
                            lookup_index = 12;
                            break;
                        }
                    }
                }
            }
            -1 => {
                let mut number_of_aromatic_bonds = 0;
                let mut number_of_single_bonds = 0;

                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                    if bond.bond_order() == BondOrder::Single {
                        number_of_single_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 {
                    if number_of_single_bonds == 0 {
                        return 14;
                    } else {
                        return 0;
                    }
                }
                if valency == 2 {
                    lookup_index = 14;
                }
            }
            1 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };

                let bond_count = bonds.len();
                if bond_count != 3 {
                    // The 4 is a hack for aromatic nitrogen
                    return 0;
                }

                let mut number_of_aromatic_bonds = 0;
                let mut number_of_single_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                    if bond.bond_order() == BondOrder::Single {
                        number_of_single_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && number_of_single_bonds == 1 {
                    return 15;
                }

                for bond in bonds {
                    let neighbor_index = bond.target();
                    let atom_order = order_tuple(atom_index, neighbor_index);
                    let bond_in_ring = bonds_in_rings.contains(&atom_order);
                    if !bond_in_ring
                        && self.get_atomic_number(bond.target()) == 8
                        && bond.bond_order() == BondOrder::Double
                    {
                        return 13;
                    }
                }
                if lookup_index == 0 {
                    return 15;
                }
            }
            _ => (),
        }
        lookup_index
    }

    fn handle_oxygen_aromaticity(&self, atom_index: usize) -> u8 {
        let formal_charge = self.get_atom_charge(atom_index);
        let valency = self.actual_valency(atom_index);
        let mut lookup_index = 0;
        match formal_charge {
            0 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 2 {
                    return 16;
                }

                if valency == 2 {
                    lookup_index = 16
                }
            }
            1 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 2 {
                    return 17;
                }
                if valency == 3 && bond_count == 2 {
                    return 17;
                }
            }
            _ => (),
        }

        lookup_index
    }

    fn handle_phosphorus_aromaticity(&self, atom_index: usize, bonds_in_rings: &BondSet) -> u8 {
        let formal_charge = self.get_atom_charge(atom_index);
        let valency = self.actual_valency(atom_index);
        let lookup_index = 0;

        match formal_charge {
            0 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;
                let mut number_of_single_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                    if bond.bond_order() == BondOrder::Single {
                        number_of_single_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 {
                    match number_of_single_bonds {
                        0 => {
                            // Check for O-oxide
                            for bond in bonds {
                                let neighbor_index = bond.target();
                                let bond_in_ring = if atom_index < neighbor_index {
                                    bonds_in_rings.contains(&(atom_index, neighbor_index))
                                } else {
                                    bonds_in_rings.contains(&(neighbor_index, atom_index))
                                };
                                if !bond_in_ring && self.get_atomic_number(bond.target()) == 8 {
                                    return 24;
                                }
                            }
                            return 23;
                        }
                        1 => return 23,
                        _ => (),
                    }
                }

                if valency == 3 {
                    match bond_count {
                        2 => return 22,
                        3 => return 23,
                        _ => (),
                    }
                }
                if valency == 5 && bond_count == 3 {
                    for bond in bonds {
                        let neighbor_index = bond.target();
                        let bond_in_ring = if atom_index < neighbor_index {
                            bonds_in_rings.contains(&(atom_index, neighbor_index))
                        } else {
                            bonds_in_rings.contains(&(neighbor_index, atom_index))
                        };
                        if !bond_in_ring && self.get_atomic_number(bond.target()) == 8 {
                            return 24;
                        }
                    }
                }
            }
            -1 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 2 {
                    return 26;
                }

                if valency == 2 {
                    return 26;
                }
            }
            1 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 3 {
                    return 27;
                }

                // A phosphonium with four σ bonds has no orbital left for a
                // ring, as a quaternary ammonium has none
                // (`pi_system::is_pi_capable`); counting one made the
                // charge-separated spelling of a ring phosphine oxide,
                // `[P+](C)(C)(C)[O-]`, aromatic where `P(=O)` is not.
                if bond_count > 3 || (valency != 4 && bond_count != 3) {
                    return 0;
                }

                for bond in bonds {
                    let neighbor_index = bond.target();
                    let bond_in_ring = if atom_index < neighbor_index {
                        bonds_in_rings.contains(&(atom_index, neighbor_index))
                    } else {
                        bonds_in_rings.contains(&(neighbor_index, atom_index))
                    };
                    if !bond_in_ring
                        && self.get_atomic_number(bond.target()) == 8
                        && bond.bond_order() == BondOrder::Double
                    {
                        return 25;
                    }
                }
                return 27;
            }
            _ => (),
        }

        lookup_index
    }

    fn handle_sulfur_aromaticity(&self, atom_index: usize, bonds_in_rings: &BondSet) -> u8 {
        let formal_charge = self.get_atom_charge(atom_index);
        let valency = self.actual_valency(atom_index);
        let mut lookup_index = 0;

        let bonds = self.get_atom_bonds(atom_index).unwrap_or_default();
        let _bond_count = bonds.len();

        match formal_charge {
            0 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 2 {
                    return 18;
                }

                if valency != 2
                    && ((bond_count == 3 && valency == 4)
                        || (bond_count == 3 && number_of_aromatic_bonds == 2))
                {
                    for bond in bonds {
                        let bond_in_ring =
                            Self::bond_hashset_contains(bonds_in_rings, atom_index, bond.target());
                        if bond.bond_order() == BondOrder::Double
                            && !bond_in_ring
                            && self.get_atomic_number(bond.target()) == 8
                        {
                            return 20;
                        }
                    }
                }
                // Everything a neutral sulfur can offer a ring is now spoken
                // for: two neighbours leave it a lone pair to donate, and the
                // sulfoxide above donates the pair its exocyclic `=O` has not
                // taken. This used to fall through to the thiophene answer for
                // any sulfur at all, which made a ring sulfone aromatic -- the
                // sulfur of a sultam has four σ bonds, no lone pair and no
                // p orbital, and is exactly what breaks such a ring's
                // conjugation. A three-coordinate neutral sulfur has likewise
                // spent one pair on its third bond, and giving up the second
                // would leave it positive, which is the case the `+1` arm below
                // handles and why that arm exists at all.
                //
                // Two neighbours is the test, not two bonds' worth of valence:
                // the sulfur of 1,2,5-thiadiazole is written `N=S=N` as often
                // as `n-s-n`, and both are the same aromatic ring.
                if bond_count == 2 {
                    lookup_index = 18;
                }
            }
            1 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 2 {
                    return 19;
                }

                if valency == 3 && bond_count == 2 {
                    return 19;
                }

                if (valency == 3 && bond_count == 3)
                    || (number_of_aromatic_bonds == 2 && bond_count == 3)
                {
                    for bond in bonds {
                        let atom_order = order_tuple(atom_index, bond.target());
                        let bond_in_ring = bonds_in_rings.contains(&atom_order);
                        if !bond_in_ring
                            && self.get_atomic_number(bond.target()) == 8
                            && self.get_atom_charge(bond.target()) == -1
                        {
                            return 21;
                        }
                    }
                    // Tricoordinate sulfonium (e.g. a fused-ring S+ with an
                    // exocyclic substituent) with no exocyclic S-O(-): S+
                    // still has one lone pair left after its three sigma
                    // bonds, which donates 2 electrons to the ring
                    // pi-system (like the S-O(-) case above, and like
                    // pyrrole-type nitrogen) regardless of whether the
                    // third substituent happens to be oxygen.
                    lookup_index = 21;
                }
            }
            -1 => {
                // `[S-](#[O+])` is the sulfoxide again, with its S=O drawn as
                // the oxygen's lone pair given over: three neighbours and the
                // sulfur's one lone pair, which the ring gets as it does from
                // `S(=O)` and `[S+][O-]`. Left without electrons, the writing
                // decided aromaticity in rings the sulfur is not even on:
                // PubChem CID 145463699 writes one sulfoxide of eight that way,
                // which cut every 4n + 2 cycle through it, and a geometry on a
                // ring double bond survived the read that `S(=O)` drops.
                let bonds = self.get_atom_bonds(atom_index).unwrap_or_default();
                if bonds.len() == 3
                    && bonds.iter().any(|bond| {
                        bond.bond_order() == BondOrder::Triple
                            && !Self::bond_hashset_contains(
                                bonds_in_rings,
                                atom_index,
                                bond.target(),
                            )
                            && self.get_atomic_number(bond.target()) == 8
                            && self.get_atom_charge(bond.target()) == 1
                    })
                {
                    return 20;
                }
            }

            _ => (),
        }
        lookup_index
    }

    fn handle_arsenic_aromaticity(&self, atom_index: usize) -> u8 {
        let formal_charge = self.get_atom_charge(atom_index);
        let lookup_index = 0;
        let valency = self.actual_valency(atom_index);

        match formal_charge {
            0 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let _bond_count = bonds.len();

                let mut number_of_aromatic_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }
                let bonds = self.get_atom_bonds(atom_index).unwrap_or_default();
                let bond_count = bonds.len();
                if number_of_aromatic_bonds == 2 && bond_count == 3 {
                    return 32;
                }

                if valency == 3 && bond_count == 3 {
                    return 32;
                }
            }
            1 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();

                let mut number_of_aromatic_bonds = 0;
                let mut number_of_single_bonds = 0;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                    if bond.bond_order() == BondOrder::Single {
                        number_of_single_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 3 && number_of_single_bonds == 1 {
                    return 33;
                }

                if valency == 4 && bond_count == 3 {
                    return 33;
                }
            }
            _ => {
                return 0;
            }
        }
        lookup_index
    }

    fn handle_selenium_aromaticity(&self, atom_index: usize, bonds_in_rings: &BondSet) -> u8 {
        let formal_charge = self.get_atom_charge(atom_index);
        let valency = self.actual_valency(atom_index);
        let lookup_index = 0;

        match formal_charge {
            0 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;
                let _number_of_single_bonds = 0;
                let mut has_oxygen_double_bond = false;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                    if bond.bond_order() == BondOrder::Double
                        && self.get_atomic_number(bond.target()) == 8
                    {
                        has_oxygen_double_bond = true;
                    }
                }

                if (number_of_aromatic_bonds == 2 && bond_count == 2)
                    || (number_of_aromatic_bonds == 2 && has_oxygen_double_bond)
                {
                    return 28;
                }
                if valency == 2 && bond_count == 2 {
                    return 28;
                }
                // A selenoxide written in Kekule form: three neighbours, one
                // of them an exocyclic `=O`. Daylight gives `[Se](=O)` the
                // two electrons it gives the sulfoxide `S(=O)` -- the lone
                // pair the oxygen has not taken -- and the sulfur handler has
                // always followed that; this one only recognised the oxide
                // when its ring bonds already arrived aromatic, so
                // selenophene oxide was the one Daylight entry this model
                // did not reproduce.
                if bond_count == 3
                    && valency == 4
                    && self.has_exocyclic_oxygen(atom_index, bonds_in_rings, BondOrder::Double, 0)
                {
                    return 28;
                }
            }
            1 => {
                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    return 0;
                };
                let bond_count = bonds.len();
                let mut number_of_aromatic_bonds = 0;
                let _number_of_single_bonds = 0;
                let _has_oxygen_double_bond = false;

                for bond in bonds.iter() {
                    if bond.bond_order() == BondOrder::Aromatic {
                        number_of_aromatic_bonds += 1;
                    }
                }

                if number_of_aromatic_bonds == 2 && bond_count == 2 {
                    return 29;
                }

                // Not 100% sure about this one
                if valency == 3 && bond_count == 2 {
                    return 29;
                }
                // The same selenoxide charge-separated, `[Se+]([O-])`, which
                // Daylight also counts as two electrons.
                if bond_count == 3
                    && valency == 3
                    && self.has_exocyclic_oxygen(atom_index, bonds_in_rings, BondOrder::Single, -1)
                {
                    return 28;
                }
            }
            _ => (),
        }
        lookup_index
    }

    fn handle_tellurium_aromaticity(&self, atom_index: usize) -> u8 {
        let formal_charge = self.get_atom_charge(atom_index);
        let valency = self.actual_valency(atom_index);
        let Some(bonds) = self.get_atom_bonds(atom_index) else {
            return 0;
        };
        let bond_count = bonds.len();

        let mut number_of_aromatic_bonds = 0;
        for bond in bonds.iter() {
            if bond.bond_order() == BondOrder::Aromatic {
                number_of_aromatic_bonds += 1;
            }
        }

        if formal_charge == 0 {
            if number_of_aromatic_bonds == 2 && bond_count == 2 {
                return 30;
            }
            if valency == 2 && bond_count == 2 {
                return 30;
            }
        }
        if formal_charge == 1 {
            if number_of_aromatic_bonds == 2 && bond_count == 2 {
                return 31;
            }
            if valency == 3 && bond_count == 2 {
                return 31;
            }
        }
        0
    }

    /// Whether `atom_index` carries an oxygen outside every ring, by a bond of
    /// `order`, with `charge` on the oxygen.
    fn has_exocyclic_oxygen(
        &self,
        atom_index: usize,
        bonds_in_rings: &BondSet,
        order: BondOrder,
        charge: i8,
    ) -> bool {
        self.get_atom_bonds(atom_index)
            .unwrap_or_default()
            .iter()
            .any(|bond| {
                bond.bond_order() == order
                    && self.get_atomic_number(bond.target()) == 8
                    && self.get_atom_charge(bond.target()) == charge
                    && !Self::bond_hashset_contains(bonds_in_rings, atom_index, bond.target())
            })
    }

    fn bond_hashset_contains(
        bonds_in_rings: &BondSet,
        atom1_index: usize,
        atom2_index: usize,
    ) -> bool {
        if atom1_index < atom2_index {
            bonds_in_rings.contains(&(atom1_index, atom2_index))
        } else {
            bonds_in_rings.contains(&(atom2_index, atom1_index))
        }
    }

    /// Marks the aromatic atoms and bonds, by whichever search the model asks
    /// for.
    ///
    /// The two searches are handed the same flags, the same π-capable bond set
    /// and the same output buffers, and differ only in the question they ask of
    /// them -- which is what makes them comparable over a corpus.
    #[allow(clippy::too_many_arguments)]
    fn find_the_aromatic_system(
        &self,
        model: AromaticityModel,
        ring_finder: &mut crate::molecule::ring_aromaticity::RingFinder,
        atoms_in_rings: &BitSet,
        bonds_in_rings: &BondSet,
        conjugated_bonds: &BondSet,
        max_path_length: usize,
        aromaticity_flags: &mut [AromaticityFlag],
        alternatives: &[Vec<AromaticityFlag>],
        aromatic_atoms: &mut [bool],
        aromatic_bonds: &mut BondSet,
        visited: &mut Vec<u8>,
    ) {
        match model {
            AromaticityModel::Rings => ring_finder.find_aromatic_rings(
                self,
                aromaticity_flags,
                bonds_in_rings,
                conjugated_bonds,
                aromatic_atoms,
                aromatic_bonds,
            ),
            AromaticityModel::Daylight | AromaticityModel::OpenSMILES => self.find_aromatic_cycles(
                atoms_in_rings,
                bonds_in_rings,
                max_path_length,
                aromaticity_flags,
                alternatives,
                aromatic_atoms,
                aromatic_bonds,
                visited,
            ),
        }
    }

    /// Marks every ring bond that lies on an aromatic cycle: a simple cycle of
    /// at most `max_path_length` potentially aromatic atoms whose π electrons
    /// sum to 4n + 2 and that carries at least one π bond.
    ///
    /// The answer is a property of the graph, not of the order its atoms are
    /// stored in: every ring bond is asked, with no seed atoms and no budget.
    /// An atom whose electron count differs between Kekulé structures takes
    /// part with each of its counts (`alternatives`).
    ///
    /// Each ring bond not yet marked is asked directly whether such a cycle
    /// runs through it, with the limit raised in steps so that the common
    /// six-membered answers come first, and a cycle found marks all of its
    /// bonds. A bond is marked exactly when a cycle exists, whichever bond is
    /// asked first. Two prunings keep the exact search cheap: the remaining
    /// length must reach back to the start, and a table of the electron sums
    /// that walks (a superset of simple paths) can still add on the way back
    /// must contain one that completes 4n + 2.
    #[allow(clippy::too_many_arguments)]
    fn find_aromatic_cycles(
        &self,
        _atoms_in_rings: &BitSet,
        bonds_in_rings: &BondSet,
        max_path_length: usize,
        aromaticity_flags: &mut [AromaticityFlag],
        alternatives: &[Vec<AromaticityFlag>],
        aromatic_atoms: &mut [bool],
        aromatic_bonds: &mut BondSet,
        _visited: &mut Vec<u8>,
    ) {
        let n = self.len();
        let candidate = |a: usize| aromaticity_flags[a] != AromaticityFlag::NotAromatic;
        let mut adjacency: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut edges: Vec<(usize, usize)> = Vec::new();
        for a in 0..n {
            if !candidate(a) {
                continue;
            }
            for bond in self.get_atom_bonds(a).unwrap_or_default() {
                let b = bond.target();
                if b == a || !candidate(b) || !bonds_in_rings.contains(&order_tuple(a, b)) {
                    continue;
                }
                if !adjacency[a].contains(&b) {
                    adjacency[a].push(b);
                    if a < b {
                        edges.push((a, b));
                    }
                }
            }
        }
        if edges.is_empty() {
            return;
        }
        // Each atom's electron counts: its own, and those it has in the Kekulé
        // structures where its double bond lies elsewhere (see
        // `alternative_flags` in `aromatize_with`).
        let options: Vec<Vec<(usize, bool)>> = (0..n)
            .map(|a| {
                let mut list: Vec<(usize, bool)> = std::iter::once(aromaticity_flags[a])
                    .chain(alternatives.get(a).into_iter().flatten().copied())
                    .filter(|&flag| flag != AromaticityFlag::NotAromatic)
                    .map(|flag| {
                        (
                            flag as usize,
                            flag == AromaticityFlag::PotentiallyAromaticOneElectron,
                        )
                    })
                    .collect();
                list.sort_unstable();
                list.dedup();
                list
            })
            .collect();
        let limit_max = max_path_length.max(3);
        let mut limits: Vec<usize> = [6usize, 10, 14, 18, limit_max]
            .into_iter()
            .filter(|&l| l <= limit_max)
            .collect();
        limits.dedup();

        let mut search = CycleSearch {
            adjacency: &adjacency,
            options: &options,
            reach: vec![0u8; n * (limit_max + 1)],
            reach_start: usize::MAX,
            reach_rows: 0,
            component: Vec::new(),
            distance: vec![usize::MAX; n],
            on_path: vec![false; n],
            path: Vec::with_capacity(limit_max + 1),
        };
        for &(u, v) in &edges {
            if aromatic_bonds.contains(&(u, v)) {
                continue;
            }
            if !search.prepare(u, v) {
                continue;
            }
            for &limit in &limits {
                if search.distance[v] + 1 > limit {
                    continue;
                }
                search.fill_rows(limit);
                if search.find(u, v, limit) {
                    let cycle = &search.path;
                    for (i, &a) in cycle.iter().enumerate() {
                        let b = cycle[(i + 1) % cycle.len()];
                        aromatic_bonds.insert(order_tuple(a, b));
                        aromatic_atoms[a] = true;
                    }
                    break;
                }
            }
        }
    }

    /// Filters candidate aromatic atoms, retaining only those with at least two
    /// aromatic neighbors in the same ring system.
    ///
    /// # Arguments
    ///
    /// * `aromaticity_flags` - Mutable slice of flags indicating the aromaticity status of each atom
    /// * `bonds_in_rings` - FxHashSet containing pairs of atom indices representing bonds that are part of rings
    ///
    /// # Behaviour
    ///
    /// In benzene every atom stays potentially aromatic; where a double bond
    /// is isolated rather than part of a ring, its atoms are removed.
    fn remove_potential_aromatics(
        &self,
        aromaticity_flags: &mut [AromaticityFlag],
        bonds_in_rings: &BondSet,
    ) {
        let mut aromatic_atoms = aromaticity_flags
            .iter()
            .enumerate()
            .filter(|&(_, &flag)| flag != AromaticityFlag::NotAromatic)
            .map(|(index, _)| index)
            .collect::<BitSet>();
        let mut last_aromatic_atoms_length = aromatic_atoms.len();

        loop {
            let mut aromatic_atoms_to_remove = BitSet::new();
            'atoms: for atom_index in aromatic_atoms.iter() {
                if aromaticity_flags[atom_index] == AromaticityFlag::NotAromatic {
                    continue;
                }

                let Some(bonds) = self.get_atom_bonds(atom_index) else {
                    aromaticity_flags[atom_index] = AromaticityFlag::NotAromatic;
                    continue;
                };

                // Count potentially aromatic neighbors that are connected via ring bonds
                let mut aromatic_ring_neighbors = 0;

                for bond in bonds {
                    let neighbor_index = bond.target();
                    let atom_order = order_tuple(atom_index, neighbor_index);

                    if !bonds_in_rings.contains(&atom_order) {
                        continue;
                    }

                    if aromaticity_flags[neighbor_index] != AromaticityFlag::NotAromatic {
                        aromatic_ring_neighbors += 1;
                    }

                    // An atom in an aromatic system must have at least two aromatic neighbors
                    // connected via ring bonds
                    if aromatic_ring_neighbors > 1 {
                        continue 'atoms;
                    }
                }
                aromaticity_flags[atom_index] = AromaticityFlag::NotAromatic;
                aromatic_atoms_to_remove.insert(atom_index);
            }
            for aromatic_atom in aromatic_atoms_to_remove.iter() {
                aromatic_atoms.remove(aromatic_atom);
            }
            if aromatic_atoms.len() == last_aromatic_atoms_length {
                break;
            }
            last_aromatic_atoms_length = aromatic_atoms.len();
        }
    }
}

impl<M: MoleculeAromaticity + ?Sized> AromaticityInternals for M {}

/// The exact cycle search behind [`find_aromatic_cycles`]: one simple cycle
/// through a given bond, of at most a given number of atoms, whose weights sum
/// to 4n + 2 and that contains a π atom.
struct CycleSearch<'a> {
    adjacency: &'a [Vec<usize>],
    /// The electron counts an atom can contribute, each with whether it is a
    /// π atom: one entry for most atoms, several for an atom whose double bond
    /// can lie in the ring or leave it in different Kekulé structures.
    options: &'a [Vec<(usize, bool)>],
    /// `reach[k * n + x]`: bit `m + 4 * p` is set when some walk from `x` to
    /// the start, visiting at most `k` atoms before the start, adds weights
    /// summing to `m` (mod 4) and passes a π atom exactly when `p` is 1.
    reach: Vec<u8>,
    /// The start atom the rows of `reach` belong to. The table does not
    /// depend on the bond's other end, so bonds sharing a start reuse it.
    reach_start: usize,
    /// Rows `0..=reach_rows` of `reach` are filled for `reach_start`.
    reach_rows: usize,
    /// The atoms of the start's connected component other than the start:
    /// no walk to the start leaves it, so the table is zero elsewhere.
    component: Vec<usize>,
    distance: Vec<usize>,
    on_path: Vec<bool>,
    path: Vec<usize>,
}

impl CycleSearch<'_> {
    /// Distances to `u` without the bond `u`-`v`, and the first row of the walk
    /// table. `false` when no cycle through the bond exists at all. Further
    /// rows are filled on demand by [`Self::fill_rows`].
    fn prepare(&mut self, u: usize, v: usize) -> bool {
        let n = self.adjacency.len();
        self.distance.iter_mut().for_each(|d| *d = usize::MAX);
        self.distance[u] = 0;
        let mut queue = std::collections::VecDeque::from([u]);
        while let Some(x) = queue.pop_front() {
            for &y in &self.adjacency[x] {
                if (x == u && y == v) || (x == v && y == u) {
                    continue;
                }
                if self.distance[y] == usize::MAX {
                    self.distance[y] = self.distance[x] + 1;
                    queue.push_back(y);
                }
            }
        }
        if self.distance[v] == usize::MAX {
            return false;
        }
        if self.reach_start != u {
            let used = (self.reach_rows + 1) * n;
            self.reach[..used].iter_mut().for_each(|r| *r = 0);
            // The component of `u` over all its bonds, `u` itself left out.
            self.component.clear();
            let mut seen = vec![false; n];
            seen[u] = true;
            let mut stack = vec![u];
            while let Some(x) = stack.pop() {
                for &y in &self.adjacency[x] {
                    if !seen[y] {
                        seen[y] = true;
                        self.component.push(y);
                        stack.push(y);
                    }
                }
            }
            // reach[1][x]: x is a neighbour of u (one atom, x itself, before u).
            for &x in &self.adjacency[u] {
                let mut mask = 0u8;
                for &(w, p) in &self.options[x] {
                    mask |= 1 << ((w & 3) + 4 * usize::from(p));
                }
                self.reach[n + x] = mask;
            }
            self.reach_start = u;
            self.reach_rows = 1;
        }
        true
    }

    /// Fills the rows of the walk table up to `rows` for the current start.
    /// A search with limit `l` reads rows up to `l` only, so most bonds, whose
    /// cycle is found at the smallest limit, never pay for the deeper rows.
    fn fill_rows(&mut self, rows: usize) {
        let n = self.adjacency.len();
        let u = self.reach_start;
        for k in self.reach_rows + 1..=rows {
            for &x in &self.component {
                let mut mask = self.reach[(k - 1) * n + x];
                for &y in &self.adjacency[x] {
                    if y == u {
                        continue;
                    }
                    let previous = self.reach[(k - 1) * n + y];
                    if previous == 0 {
                        continue;
                    }
                    for &(w, p) in &self.options[x] {
                        let (w, p) = (w & 3, usize::from(p));
                        for bit in 0..8 {
                            if previous >> bit & 1 == 1 {
                                let (m, q) = (bit & 3, bit >> 2);
                                mask |= 1 << (((m + w) & 3) + 4 * (q | p));
                            }
                        }
                    }
                }
                self.reach[k * n + x] = mask;
            }
        }
        self.reach_rows = self.reach_rows.max(rows);
    }

    /// Whether some state in `mask` completes `sum` (mod 4) and `seen_pi` to
    /// an aromatic count.
    fn completes(mask: u8, sum: usize, seen_pi: bool) -> bool {
        (0..8)
            .any(|bit| mask >> bit & 1 == 1 && (sum + (bit & 3)) & 3 == 2 && (seen_pi || bit >= 4))
    }

    fn find(&mut self, u: usize, v: usize, limit: usize) -> bool {
        self.path.clear();
        self.path.push(u);
        self.on_path[u] = true;
        let mut found = false;
        for index in 0..self.options[u].len() {
            let (w, p) = self.options[u][index];
            if self.extend(u, v, limit, w, p) {
                found = true;
                break;
            }
        }
        if !found {
            for &a in &self.path {
                self.on_path[a] = false;
            }
            self.path.clear();
        } else {
            for &a in &self.path {
                self.on_path[a] = false;
            }
        }
        found
    }

    /// Adds `y` to the path ending at the start `u` and searches on.
    fn extend(&mut self, u: usize, y: usize, limit: usize, sum: usize, seen_pi: bool) -> bool {
        let n = self.adjacency.len();
        let atoms = self.path.len() + 1;
        if atoms > limit || atoms + self.distance[y] - 1 > limit {
            return false;
        }
        let remaining = limit - self.path.len();
        if !Self::completes(self.reach[remaining * n + y], sum, seen_pi) {
            return false;
        }
        self.path.push(y);
        self.on_path[y] = true;
        let first_step = self.path.len() == 2;
        for option in 0..self.options[y].len() {
            let (w, p) = self.options[y][option];
            let sum = sum + w;
            let seen_pi = seen_pi || p;
            for index in 0..self.adjacency[y].len() {
                let z = self.adjacency[y][index];
                if z == u {
                    if !first_step && self.path.len() >= 3 && sum & 3 == 2 && seen_pi {
                        return true;
                    }
                    continue;
                }
                if self.on_path[z] || self.distance[z] == usize::MAX {
                    continue;
                }
                if self.extend(u, z, limit, sum, seen_pi) {
                    return true;
                }
            }
        }
        self.path.pop();
        self.on_path[y] = false;
        false
    }
}

/// Sets the order of the bond `a`--`b` from both ends.
fn set_bond_order_both<M: MoleculeCore + ?Sized>(
    molecule: &mut M,
    a: usize,
    b: usize,
    order: BondOrder,
) {
    for (from, to) in [(a, b), (b, a)] {
        if let Some(bonds) = molecule.get_atom_bonds_mut(from) {
            for bond in bonds.iter_mut() {
                if bond.target() == to {
                    bond.bond_order = order;
                }
            }
        }
    }
}
