//! JavaScript and TypeScript bindings for oxidane, through WebAssembly.
//!
//! The same library as the Rust crate and the Python package, compiled to
//! `wasm32-unknown-unknown` and wrapped with `wasm-bindgen`. Molecules are
//! read from strings (SMILES, InChI, MOL blocks, XYZ text): WebAssembly has
//! no file system. Work runs on the calling thread. Numerical results are the
//! same bits as the native builds, since oxidane takes its elementary
//! functions from `libm` rather than from the platform.
//!
//! Errors come back as JavaScript exceptions (`Error`) with oxidane's reason.

use oxidane::io::{CxSMARTSPattern, SMARTSMatcher, parse_cxsmarts};
use oxidane::molecule::draw::Draw;
use oxidane::molecule::embed::{Embed3D, EmbedConfig};
use oxidane::molecule::fingerprint::{BitFingerprint, circular_fingerprint, maccs_keys};
use oxidane::molecule::mass_spec::{ParentOptions, parent_components};
use oxidane::molecule::methods::MoleculeIdentity;
use oxidane::molecule::tautomer::TautomerRules;
use oxidane::prelude::*;
use wasm_bindgen::prelude::*;

fn error(reason: impl std::fmt::Debug) -> JsError {
    JsError::new(&format!("{reason:?}"))
}

fn combined(parts: Vec<MolecularGraph>) -> Result<MolecularGraph, JsError> {
    if parts.is_empty() {
        return Err(JsError::new("no molecule in the input"));
    }
    Ok(MolecularGraph::combine(&parts.iter().collect::<Vec<_>>()))
}

fn packed(bits: &BitFingerprint) -> Vec<u8> {
    let mut bytes = vec![0u8; bits.len().div_ceil(8)];
    for bit in bits.set_bits() {
        bytes[bit / 8] |= 1 << (bit % 8);
    }
    bytes
}

fn rules(carbon_endpoints: Option<bool>) -> TautomerRules {
    TautomerRules { carbon_endpoints: carbon_endpoints.unwrap_or(false), ..TautomerRules::new() }
}

fn smarts(pattern: &str) -> Result<CxSMARTSPattern, JsError> {
    let compiled = parse_cxsmarts(pattern).map_err(error)?;
    if compiled.is_reaction {
        return Err(JsError::new("expected a molecular SMARTS, not a reaction"));
    }
    Ok(compiled)
}

/// A molecule as a graph: atoms, bonds, charges, stereochemistry; no
/// coordinates.
#[wasm_bindgen]
pub struct Molecule {
    inner: MolecularGraph,
}

#[wasm_bindgen]
impl Molecule {
    /// Read a SMILES string; several components (`.`) make one molecule.
    #[wasm_bindgen(constructor)]
    pub fn new(smiles: &str) -> Result<Molecule, JsError> {
        Ok(Self { inner: combined(MolecularGraph::from_smiles(smiles).map_err(error)?)? })
    }

    /// Read a standard InChI.
    #[wasm_bindgen(js_name = fromInchi)]
    pub fn from_inchi(inchi: &str) -> Result<Molecule, JsError> {
        if inchi.split('/').any(|s| s.starts_with('f') || s.starts_with('r')) {
            return Err(JsError::new("fixed-H and reconnected InChI layers are not supported"));
        }
        Ok(Self { inner: combined(MolecularGraph::from_inchi(inchi).map_err(error)?)? })
    }

    /// Read one V2000 MOL block given as text.
    #[wasm_bindgen(js_name = fromMolblock)]
    pub fn from_molblock(molblock: &str) -> Result<Molecule, JsError> {
        let entries = oxidane::io::parse_sdf_file(std::io::Cursor::new(molblock.as_bytes())).map_err(error)?;
        if entries.len() != 1 {
            return Err(JsError::new(&format!("expected one MOL block, found {}", entries.len())));
        }
        let mut molecules = oxidane::molecule::MolecularGeometry::from_sdf_entries(entries).map_err(error)?;
        Ok(Self { inner: molecules.remove(0).to_graph() })
    }

    /// SMILES in input order.
    #[wasm_bindgen(js_name = toSmiles)]
    pub fn to_smiles(&self) -> String {
        self.inner.to_smiles()
    }

    /// The canonical SMILES: one string per molecule, whatever the writing.
    #[wasm_bindgen(js_name = toCanonicalSmiles)]
    pub fn to_canonical_smiles(&self) -> String {
        self.inner.to_canonical_smiles()
    }

    /// A key every tautomer of the molecule shares. Opaque; compare keys only
    /// from the same options and oxidane version.
    #[wasm_bindgen(js_name = tautomerKey)]
    pub fn tautomer_key(&self, carbon_endpoints: Option<bool>) -> String {
        self.inner.tautomer_key(&rules(carbon_endpoints))
    }

    /// The one representative tautomer per tautomer key.
    #[wasm_bindgen(js_name = normalizedTautomer)]
    pub fn normalized_tautomer(&self, carbon_endpoints: Option<bool>) -> Result<Molecule, JsError> {
        self.inner
            .normalized_tautomer(&rules(carbon_endpoints))
            .map(|inner| Self { inner })
            .ok_or_else(|| JsError::new("no normalized tautomer for this molecule"))
    }

    /// The parent compound for spectral libraries: metals disconnected,
    /// charges neutralized where possible, common counterions stripped,
    /// tautomer normalized.
    pub fn parent(&self) -> Result<Molecule, JsError> {
        let components = self.inner.split_components().map_err(error)?;
        let parents = parent_components(components, &ParentOptions::default());
        Ok(Self { inner: combined(parents)? })
    }

    /// The Hill formula, with isotope labels.
    #[wasm_bindgen(js_name = molecularFormula)]
    pub fn molecular_formula(&self) -> String {
        self.inner.molecular_formula().to_string()
    }

    /// Monoisotopic mass of the neutral atoms, in Da.
    #[wasm_bindgen(js_name = monoisotopicMass)]
    pub fn monoisotopic_mass(&self) -> f64 {
        self.inner.monoisotopic_mass()
    }

    /// Average molecular weight, in g/mol.
    #[wasm_bindgen(js_name = molecularWeight)]
    pub fn molecular_weight(&self) -> f64 {
        self.inner.molecular_weight()
    }

    /// Net formal charge.
    #[wasm_bindgen(js_name = formalCharge)]
    pub fn formal_charge(&self) -> i32 {
        self.inner.charges().iter().map(|&q| i32::from(q)).sum()
    }

    /// Number of atoms, hydrogens included.
    #[wasm_bindgen(js_name = numAtoms)]
    pub fn num_atoms(&self) -> usize {
        self.inner.len()
    }

    /// Number of non-hydrogen atoms.
    #[wasm_bindgen(js_name = numHeavyAtoms)]
    pub fn num_heavy_atoms(&self) -> usize {
        self.inner.atomic_numbers().iter().filter(|&&z| z != 1).count()
    }

    /// Wildman-Crippen logP.
    #[wasm_bindgen(js_name = crippenLogP)]
    pub fn crippen_log_p(&self) -> f64 {
        self.inner.crippen_log_p()
    }

    /// Topological polar surface area, in Å² (Ertl).
    pub fn tpsa(&self) -> f64 {
        self.inner.topological_polar_surface_area()
    }

    /// Lipinski hydrogen-bond donors.
    #[wasm_bindgen(js_name = numHDonors)]
    pub fn num_h_donors(&self) -> usize {
        self.inner.number_of_hydrogen_bond_donors()
    }

    /// Lipinski hydrogen-bond acceptors.
    #[wasm_bindgen(js_name = numHAcceptors)]
    pub fn num_h_acceptors(&self) -> usize {
        self.inner.number_of_hydrogen_bond_acceptors()
    }

    /// Rotatable bonds.
    #[wasm_bindgen(js_name = rotatableBondCount)]
    pub fn rotatable_bond_count(&self) -> usize {
        self.inner.rotatable_bond_count()
    }

    /// Rings in the smallest set of smallest rings.
    #[wasm_bindgen(js_name = ringCount)]
    pub fn ring_count(&self) -> usize {
        self.inner.ring_count()
    }

    /// Fraction of carbons that are sp3.
    #[wasm_bindgen(js_name = fractionCsp3)]
    pub fn fraction_csp3(&self) -> f64 {
        self.inner.fraction_saturated_carbons()
    }

    /// Morgan (ECFP-like) fingerprint folded to `nBits`, packed eight bits
    /// per byte (bit i in bit i % 8 of byte i / 8). Default radius 2, 2048 bits.
    #[wasm_bindgen(js_name = morganFingerprint)]
    pub fn morgan_fingerprint(&self, radius: Option<usize>, n_bits: Option<usize>) -> Result<Vec<u8>, JsError> {
        let n_bits = n_bits.unwrap_or(2048);
        if n_bits == 0 {
            return Err(JsError::new("nBits must be positive, for example 2048"));
        }
        Ok(packed(&circular_fingerprint(&self.inner, radius.unwrap_or(2)).fingerprint.fold(n_bits)))
    }

    /// The 166 MACCS keys, packed as `morganFingerprint`.
    #[wasm_bindgen(js_name = maccsKeys)]
    pub fn maccs_keys(&self) -> Vec<u8> {
        packed(&maccs_keys(&self.inner))
    }

    /// Whether the molecule contains a SMARTS pattern.
    pub fn contains(&self, pattern: &str) -> Result<bool, JsError> {
        Ok(!SMARTSMatcher::new(&smarts(pattern)?, &self.inner).find_mappings(true, 1).is_empty())
    }

    /// Every match of a SMARTS pattern, as arrays of atom indices (at most
    /// `maxMatches`, default 1000; symmetric duplicates removed).
    #[wasm_bindgen(js_name = findMatches)]
    pub fn find_matches(&self, pattern: &str, max_matches: Option<usize>) -> Result<js_sys::Array, JsError> {
        let mappings = SMARTSMatcher::new(&smarts(pattern)?, &self.inner)
            .find_mappings(true, max_matches.unwrap_or(1000));
        Ok(mappings
            .into_iter()
            .map(|m| js_sys::Uint32Array::from(m.into_iter().map(|a| a as u32).collect::<Vec<_>>().as_slice()))
            .collect())
    }

    /// The Bemis-Murcko scaffold.
    #[wasm_bindgen(js_name = murckoScaffold)]
    pub fn murcko_scaffold(&self) -> Molecule {
        Self { inner: self.inner.murcko_scaffold() }
    }

    /// A 2D depiction as an SVG document.
    #[wasm_bindgen(js_name = toSvg)]
    pub fn to_svg(&self) -> String {
        self.inner.to_svg()
    }

    /// One low-energy conformer: distance geometry, MMFF94 relaxation (UFF
    /// where MMFF94 cannot type an atom) and torsion search, hydrogens
    /// explicit. `seed` makes it reproducible; `fast` trades quality for speed.
    pub fn embed(&self, seed: Option<u32>, fast: Option<bool>) -> Result<MolecularGeometry, JsError> {
        Ok(MolecularGeometry { inner: self.inner.embed_3d_with_config(&config(seed, fast.unwrap_or(false))).map_err(error)? })
    }

    /// `n` independent conformers (default 10) for covering the
    /// conformational space, reproducible from one `seed`.
    pub fn conformers(&self, n: Option<usize>, seed: Option<u32>, fast: Option<bool>) -> Result<Vec<MolecularGeometry>, JsError> {
        let found = self
            .inner
            .embed_conformers(n.unwrap_or(10), &config(seed, fast.unwrap_or(true)))
            .map_err(error)?;
        Ok(found.into_iter().map(|inner| MolecularGeometry { inner }).collect())
    }
}

fn config(seed: Option<u32>, fast: bool) -> EmbedConfig {
    let mut config = if fast { EmbedConfig::fast() } else { EmbedConfig::default() };
    if let Some(seed) = seed {
        config.seed = u64::from(seed);
    }
    config
}

/// A molecule with coordinates, in Å.
#[wasm_bindgen(js_name = MolecularGeometry)]
pub struct MolecularGeometry {
    inner: oxidane::molecule::MolecularGeometry,
}

#[wasm_bindgen(js_class = MolecularGeometry)]
impl MolecularGeometry {
    /// Every frame of XYZ text. Bonds come from the distances; bond orders,
    /// formal charges and unpaired electrons from an exact search over Lewis
    /// structures for the total `charge` (default 0); bonds to transition
    /// metals are dative.
    #[wasm_bindgen(js_name = fromXyz)]
    pub fn from_xyz(text: &str, charge: Option<i32>) -> Result<Vec<MolecularGeometry>, JsError> {
        let frames = oxidane::molecule::MolecularGeometry::from_xyz_frames_str(text).map_err(error)?;
        Ok(frames
            .into_iter()
            .map(|(_, mut inner)| {
                inner.identify_bond_types_with_charge(charge.unwrap_or(0));
                MolecularGeometry { inner }
            })
            .collect())
    }

    /// Every molecule of SDF text, with its 3D coordinates.
    #[wasm_bindgen(js_name = fromSdf)]
    pub fn from_sdf(text: &str) -> Result<Vec<MolecularGeometry>, JsError> {
        let entries = oxidane::io::parse_sdf_file(std::io::Cursor::new(text.as_bytes())).map_err(error)?;
        let molecules = oxidane::molecule::MolecularGeometry::from_sdf_entries(entries).map_err(error)?;
        Ok(molecules.into_iter().map(|inner| MolecularGeometry { inner }).collect())
    }

    /// The molecule without coordinates.
    #[wasm_bindgen(js_name = toGraph)]
    pub fn to_graph(&self) -> Molecule {
        Molecule { inner: self.inner.to_graph() }
    }

    /// The canonical SMILES of the molecule.
    #[wasm_bindgen(js_name = toCanonicalSmiles)]
    pub fn to_canonical_smiles(&self) -> String {
        self.inner.to_graph().to_canonical_smiles()
    }

    /// Number of atoms, hydrogens included.
    #[wasm_bindgen(js_name = numAtoms)]
    pub fn num_atoms(&self) -> usize {
        self.inner.positions.len()
    }

    /// Atomic numbers, in atom order.
    #[wasm_bindgen(js_name = atomicNumbers)]
    pub fn atomic_numbers(&self) -> Vec<u8> {
        self.inner.atomic_numbers().to_vec()
    }

    /// Coordinates as x0, y0, z0, x1, ... in Å.
    pub fn coordinates(&self) -> Vec<f64> {
        self.inner.positions.iter().flat_map(|p| [p.x, p.y, p.z]).collect()
    }

    /// `"MMFF94"`, or `"UFF"` where MMFF94 cannot type an atom.
    #[wasm_bindgen(js_name = forceField)]
    pub fn force_field(&self) -> Result<String, JsError> {
        Ok(self.inner.force_field().map_err(error)?.name().to_string())
    }

    /// Force-field energy at the current coordinates, in kcal/mol.
    pub fn energy(&self) -> Result<f64, JsError> {
        self.inner.energy().map_err(error)
    }

    /// Minimize in place for at most `maxIterations` (default 1000); returns
    /// the final energy in kcal/mol.
    pub fn minimize(&mut self, max_iterations: Option<usize>) -> Result<f64, JsError> {
        self.inner.minimize(max_iterations.unwrap_or(1000)).map_err(error)
    }

    /// One XYZ frame.
    #[wasm_bindgen(js_name = toXyz)]
    pub fn to_xyz(&self, comment: Option<String>) -> String {
        self.inner.to_xyz(comment.as_deref().unwrap_or(""))
    }

    /// A V2000 MOL block.
    #[wasm_bindgen(js_name = toMolblock)]
    pub fn to_molblock(&self, name: Option<String>) -> Result<String, JsError> {
        self.inner.to_molfile(name.as_deref().unwrap_or("")).map_err(error)
    }
}

/// Former name of `MolecularGeometry`, deprecated. Only the constructors
/// remain; they return `MolecularGeometry` objects.
#[wasm_bindgen(js_name = Molecule3D)]
pub struct Molecule3D;

#[wasm_bindgen(js_class = Molecule3D)]
impl Molecule3D {
    /// Same as `MolecularGeometry.fromXyz`.
    #[wasm_bindgen(js_name = fromXyz)]
    pub fn from_xyz(text: &str, charge: Option<i32>) -> Result<Vec<MolecularGeometry>, JsError> {
        MolecularGeometry::from_xyz(text, charge)
    }

    /// Same as `MolecularGeometry.fromSdf`.
    #[wasm_bindgen(js_name = fromSdf)]
    pub fn from_sdf(text: &str) -> Result<Vec<MolecularGeometry>, JsError> {
        MolecularGeometry::from_sdf(text)
    }
}

/// Tanimoto similarity of two packed fingerprints of the same length:
/// shared bits over bits set in either (two empty fingerprints: 1).
#[wasm_bindgen]
pub fn tanimoto(a: &[u8], b: &[u8]) -> Result<f64, JsError> {
    if a.len() != b.len() {
        return Err(JsError::new("fingerprints differ in length; compare fingerprints made with the same nBits"));
    }
    let (mut shared, mut either) = (0u32, 0u32);
    for (x, y) in a.iter().zip(b) {
        shared += (x & y).count_ones();
        either += (x | y).count_ones();
    }
    Ok(if either == 0 { 1.0 } else { f64::from(shared) / f64::from(either) })
}

/// The canonical SMILES of a SMILES string.
#[wasm_bindgen(js_name = canonicalSmiles)]
pub fn canonical_smiles(smiles: &str) -> Result<String, JsError> {
    Ok(Molecule::new(smiles)?.to_canonical_smiles())
}

/// The oxidane version these bindings were built from.
#[wasm_bindgen]
pub fn version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}
