//! Reaction networks: grown from rules ([`expansion`]), stored as data
//! (species by canonical SMILES and reactions between them), saved and
//! loaded in a compact binary format (see [`binary`]) or as JSON, exported
//! as SBML, analysed for integer pathways ([`hyperflow`]) and autocatalytic
//! cores ([`autocatalysis`]), and drawn ([`plot`]).
//!
//! The JSON format, for reading by eye and by other programs:
//!
//! ```json
//! {"format": "oxidane-network", "version": 1,
//!  "species": ["O=C", "OCC=O", ...], "start": ["O=C", "OCC=O"],
//!  "truncated": false,
//!  "reactions": [{"reactants": ["O=C", "OCC=O"], "products": ["OCC(O)C=O"],
//!                 "rule": "aldol", "rate": 0.02, "multiplicity": 1.0}, ...],
//!  "provenance": {"method": "expand", "rules": [...], ...},
//!  "canonicalized_by": {"oxidane": "0.7.0"}}
//! ```
//!
//! `rule` and `rate` may be null. `provenance` records how the network was
//! made and is never used to rebuild it. A program built on oxidane can
//! save the same layout under its own name with a [`NetworkFormat`] of its
//! own, which also records its version among those that canonicalised the
//! SMILES.

pub mod autocatalysis;
pub mod binary;
pub mod expansion;
pub mod hyperflow;
pub mod plot;

use crate::molecule::canonical::CanonicalMolecule;
use crate::xml::escape;
use expansion::Expansion;
use hyperflow::FlowNetwork;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::path::Path;

/// How SMILES are treated when a network is loaded.
///
/// Canonical forms can change between versions of oxidane (and of a program
/// whose format records its own version), and lookups canonicalise their
/// query, so a network saved by another version may no longer match. Saved
/// files record the versions ([`NetworkFormat::versions`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum Canonicalize {
    /// Keep the SMILES as saved.
    Never,
    /// Keep them if the file was written with the versions of this
    /// program; otherwise, or if the file records none, canonicalise every
    /// SMILES.
    #[default]
    IfChanged,
    /// Canonicalise every SMILES.
    Always,
}

/// A layout of saved networks under one name: the tag of its JSON files,
/// the magic bytes of its binary files, and the programs whose versions
/// decide its canonical SMILES. The layout itself is shared; only these
/// differ.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetworkFormat {
    /// The `"format"` value of JSON files.
    pub json_tag: &'static str,
    /// The first eight bytes of binary files.
    pub magic: [u8; 8],
    /// The program named in error messages.
    pub program: &'static str,
    /// Each program whose version decides the canonical SMILES, with its
    /// current version, in the order written.
    pub versions: &'static [(&'static str, &'static str)],
}

impl NetworkFormat {
    /// Networks saved by oxidane, whose canonical SMILES depend on its
    /// version alone.
    pub const OXIDANE: NetworkFormat = NetworkFormat {
        json_tag: "oxidane-network",
        magic: *b"OXIDANET",
        program: "oxidane",
        versions: &[("oxidane", crate::VERSION)],
    };

    /// The versions this program canonicalises with.
    pub fn current_versions(&self) -> CanonicalVersions {
        CanonicalVersions(
            self.versions
                .iter()
                .map(|&(p, v)| (p.to_string(), v.to_string()))
                .collect(),
        )
    }
}

/// The program versions whose canonical SMILES a saved network holds, as
/// (program, version) pairs in the order written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CanonicalVersions(pub Vec<(String, String)>);

impl CanonicalVersions {
    /// The version recorded for `program`.
    pub fn get(&self, program: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(p, _)| p == program)
            .map(|(_, v)| v.as_str())
    }

    /// Whether these are the current versions of `format`: one entry per
    /// program of the format, each with its current version, in any order,
    /// since JSON tools may reorder the keys of an object.
    pub fn is_current(&self, format: &NetworkFormat) -> bool {
        self.0.len() == format.versions.len()
            && format
                .versions
                .iter()
                .all(|&(program, version)| self.get(program) == Some(version))
    }
}

/// Written as a JSON object in the recorded order.
impl Serialize for CanonicalVersions {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (p, v) in &self.0 {
            map.serialize_entry(p, v)?;
        }
        map.end()
    }
}

/// Read from a JSON object, keeping the order of its entries.
impl<'de> Deserialize<'de> for CanonicalVersions {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = CanonicalVersions;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an object of program versions")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut access: A,
            ) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some((p, v)) = access.next_entry::<String, String>()? {
                    out.push((p, v));
                }
                Ok(CanonicalVersions(out))
            }
        }
        deserializer.deserialize_map(Visitor)
    }
}

/// The JSON format version written; files up to this version are read.
pub const NETWORK_FORMAT_VERSION: u32 = 1;

/// One reaction of a [`ReactionNetwork`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetworkReaction {
    /// Reactant SMILES, repeated for stoichiometry.
    pub reactants: Vec<String>,
    /// Product SMILES, repeated for stoichiometry.
    pub products: Vec<String>,
    /// The rule or reaction class that made it.
    pub rule: Option<String>,
    /// Its rate constant, in the units of the simulator that uses it.
    pub rate: Option<f64>,
    /// The number of distinct ways the rule gives it (reaction-path
    /// degeneracy), which multiplies the rate.
    #[serde(default = "one")]
    pub multiplicity: f64,
}

fn one() -> f64 {
    1.0
}

/// No reactants, products, rule or rate, and multiplicity 1.
impl Default for NetworkReaction {
    fn default() -> Self {
        Self {
            reactants: Vec::new(),
            products: Vec::new(),
            rule: None,
            rate: None,
            multiplicity: one(),
        }
    }
}

/// How a network was made, as a JSON value of any shape. It is kept for the
/// record and never interpreted.
///
/// ```
/// use oxidane::network::Provenance;
///
/// let provenance = Provenance::from_json(r#"{"method": "expand", "max_carbons": 5}"#).unwrap();
/// assert_eq!(provenance.to_json(), r#"{"max_carbons":5,"method":"expand"}"#);
/// assert_eq!(Provenance::default().to_json(), "null");
/// ```
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Provenance(serde_json::Value);

impl Provenance {
    /// The record `value` serializes to.
    ///
    /// # Errors
    /// If `value` cannot be written as JSON.
    pub fn new(value: &impl Serialize) -> Result<Self, NetworkError> {
        Ok(Self(serde_json::to_value(value)?))
    }

    /// The record written in `text`.
    ///
    /// # Errors
    /// If `text` is not JSON.
    pub fn from_json(text: &str) -> Result<Self, NetworkError> {
        Ok(Self(serde_json::from_str(text)?))
    }

    /// The record as compact JSON; `null` if there is none.
    pub fn to_json(&self) -> String {
        self.0.to_string()
    }

    fn is_null(&self) -> bool {
        self.0.is_null()
    }
}

/// A reaction network: species, the start species it was grown from, and
/// reactions.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct ReactionNetwork {
    /// Species SMILES, in order of discovery.
    pub species: Vec<String>,
    /// The species an expansion started from.
    pub start: Vec<String>,
    pub reactions: Vec<NetworkReaction>,
    /// Whether an expansion stopped before the network closed; see
    /// [`Expansion::truncated`].
    pub truncated: bool,
    /// How the network was made, for the record.
    pub provenance: Provenance,
}

/// The file layout, with the format tag first.
#[derive(Serialize, Deserialize)]
struct File {
    format: String,
    version: u32,
    species: Vec<String>,
    #[serde(default)]
    start: Vec<String>,
    #[serde(default)]
    truncated: bool,
    reactions: Vec<NetworkReaction>,
    #[serde(default)]
    provenance: Provenance,
    /// The versions that canonicalised the SMILES; absent in older files.
    #[serde(default)]
    canonicalized_by: Option<CanonicalVersions>,
}

/// Why a network could not be read, written, drawn or analysed.
#[derive(Debug)]
#[non_exhaustive]
pub enum NetworkError {
    Io(std::io::Error),
    /// Text that is not the JSON expected.
    Json(String),
    /// Not a saved network, or a version newer than this one reads.
    Format(String),
    /// A SMILES that does not parse.
    Smiles(String),
    /// A reaction that names a species missing from the species list.
    UnknownSpecies {
        reaction: usize,
        smiles: String,
    },
    /// A species index the network does not have.
    SpeciesIndex(usize),
    /// A query, option or drawing that makes no sense as given.
    Invalid(String),
    /// A search given up at a limit, without an answer.
    Limit(String),
    /// The integer-programming solver failed, which says nothing about
    /// whether a solution exists.
    Solver(String),
}

impl std::fmt::Display for NetworkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NetworkError::Io(e) => write!(f, "{e}"),
            NetworkError::Json(m) => write!(f, "invalid network JSON: {m}"),
            NetworkError::Format(m) => f.write_str(m),
            NetworkError::Smiles(m) => f.write_str(m),
            NetworkError::UnknownSpecies { reaction, smiles } => write!(
                f,
                "reaction {reaction} names {smiles}, which is not among the species"
            ),
            NetworkError::SpeciesIndex(s) => write!(f, "the network has no species {s}"),
            NetworkError::Invalid(m) | NetworkError::Limit(m) => f.write_str(m),
            NetworkError::Solver(m) => write!(f, "the solver failed: {m}"),
        }
    }
}

impl std::error::Error for NetworkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            NetworkError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for NetworkError {
    fn from(e: std::io::Error) -> Self {
        NetworkError::Io(e)
    }
}

impl From<serde_json::Error> for NetworkError {
    fn from(e: serde_json::Error) -> Self {
        NetworkError::Json(e.to_string())
    }
}

impl ReactionNetwork {
    /// The network an expansion found, grown from `start`. Its reactions
    /// carry their rule and multiplicity but no rates.
    pub fn from_expansion(
        expansion: &Expansion,
        start: &[CanonicalMolecule],
        provenance: Provenance,
    ) -> Self {
        ReactionNetwork {
            species: expansion
                .species
                .iter()
                .map(|m| m.smiles().to_string())
                .collect(),
            start: start.iter().map(|m| m.smiles().to_string()).collect(),
            reactions: expansion
                .reactions
                .iter()
                .map(|r| NetworkReaction {
                    reactants: r.reactants.clone(),
                    products: r.products.clone(),
                    rule: Some(r.rule.clone()),
                    rate: None,
                    multiplicity: r.multiplicity as f64,
                })
                .collect(),
            truncated: expansion.truncated,
            provenance,
        }
    }

    /// The network for hyperflows and autocatalytic cores, with species in
    /// the same order.
    pub fn flow_network(&self) -> FlowNetwork {
        FlowNetwork::new(
            self.species.iter().cloned(),
            self.reactions.iter().map(|r| {
                (
                    r.reactants.clone(),
                    r.products.clone(),
                    r.rule.clone().unwrap_or_default(),
                )
            }),
        )
    }

    /// Each species with its index, after checking that every reaction
    /// names listed species and has finite numbers.
    fn index(&self) -> Result<HashMap<&str, usize>, NetworkError> {
        let index: HashMap<&str, usize> = self
            .species
            .iter()
            .enumerate()
            .map(|(i, s)| (s.as_str(), i))
            .collect();
        for (i, r) in self.reactions.iter().enumerate() {
            if let Some(s) = r
                .reactants
                .iter()
                .chain(&r.products)
                .find(|s| !index.contains_key(s.as_str()))
            {
                return Err(NetworkError::UnknownSpecies {
                    reaction: i,
                    smiles: s.clone(),
                });
            }
            if r.rate.is_some_and(|k| !k.is_finite()) || !r.multiplicity.is_finite() {
                return Err(NetworkError::Format(format!(
                    "reaction {i} has a rate or multiplicity that is not finite"
                )));
            }
        }
        Ok(index)
    }

    /// The network as JSON in oxidane's format, indented if `pretty`.
    ///
    /// # Errors
    /// If a reaction names a species not in the list, or has a rate or
    /// multiplicity that is not finite, which JSON cannot hold.
    pub fn to_json(&self, pretty: bool) -> Result<String, NetworkError> {
        self.to_json_as(&NetworkFormat::OXIDANE, pretty)
    }

    /// The network as JSON in `format`, indented if `pretty`.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::to_json`].
    pub fn to_json_as(&self, format: &NetworkFormat, pretty: bool) -> Result<String, NetworkError> {
        self.index()?;
        let file = File {
            format: format.json_tag.to_string(),
            version: NETWORK_FORMAT_VERSION,
            species: self.species.clone(),
            start: self.start.clone(),
            truncated: self.truncated,
            reactions: self.reactions.clone(),
            provenance: self.provenance.clone(),
            canonicalized_by: Some(format.current_versions()),
        };
        Ok(if pretty {
            serde_json::to_string_pretty(&file)?
        } else {
            serde_json::to_string(&file)?
        })
    }

    /// A network from [`ReactionNetwork::to_json`], its SMILES treated as
    /// `canonicalize` says.
    ///
    /// # Errors
    /// On invalid JSON, another format or a newer version, a SMILES that
    /// does not parse, or a reaction naming a species not in the list.
    pub fn from_json(text: &str, canonicalize: Canonicalize) -> Result<Self, NetworkError> {
        Self::from_json_as(&NetworkFormat::OXIDANE, text, canonicalize)
    }

    /// A network from JSON in `format`, its SMILES treated as `canonicalize`
    /// says.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::from_json`].
    pub fn from_json_as(
        format: &NetworkFormat,
        text: &str,
        canonicalize: Canonicalize,
    ) -> Result<Self, NetworkError> {
        let value: serde_json::Value = serde_json::from_str(text)?;
        if value.get("format").and_then(|f| f.as_str()) != Some(format.json_tag) {
            return Err(NetworkError::Format(format!(
                "not a saved {} network (no \"format\": \"{}\")",
                format.program, format.json_tag
            )));
        }
        match value.get("version").and_then(|v| v.as_u64()) {
            Some(v) if v <= u64::from(NETWORK_FORMAT_VERSION) => {}
            other => {
                return Err(NetworkError::Format(format!(
                    "network format version {other:?}; this {} reads up to \
                     {NETWORK_FORMAT_VERSION}",
                    format.program
                )));
            }
        }
        let file: File = serde_json::from_value(value)?;
        let net = ReactionNetwork {
            species: file.species,
            start: file.start,
            reactions: file.reactions,
            truncated: file.truncated,
            provenance: file.provenance,
        };
        net.index()?;
        net.canonicalized(format, canonicalize, file.canonicalized_by.as_ref())
    }

    /// The network in oxidane's binary format, laid out as [`binary`]
    /// describes.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::to_json`], or if a count exceeds 2³² − 1.
    pub fn to_bytes(&self) -> Result<Vec<u8>, NetworkError> {
        binary::encode(self, &NetworkFormat::OXIDANE)
    }

    /// The network in the binary layout of `format`.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::to_bytes`].
    pub fn to_bytes_as(&self, format: &NetworkFormat) -> Result<Vec<u8>, NetworkError> {
        binary::encode(self, format)
    }

    /// A network from [`ReactionNetwork::to_bytes`], its SMILES treated as
    /// `canonicalize` says.
    ///
    /// # Errors
    /// If the bytes are not a binary network, are cut short, fail the
    /// checksum or are inconsistent, or on a SMILES that does not parse.
    pub fn from_bytes(bytes: &[u8], canonicalize: Canonicalize) -> Result<Self, NetworkError> {
        Self::from_bytes_as(&NetworkFormat::OXIDANE, bytes, canonicalize)
    }

    /// A network from bytes in the binary layout of `format`.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::from_bytes`].
    pub fn from_bytes_as(
        format: &NetworkFormat,
        bytes: &[u8],
        canonicalize: Canonicalize,
    ) -> Result<Self, NetworkError> {
        let (net, versions) = binary::decode(bytes, format)?;
        net.canonicalized(format, canonicalize, Some(&versions))
    }

    /// Writes the network to `path` in oxidane's binary format.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::to_bytes`], or if the file cannot be
    /// written.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), NetworkError> {
        self.save_as(&NetworkFormat::OXIDANE, path)
    }

    /// Writes the network to `path` in the binary layout of `format`.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::save`].
    pub fn save_as(
        &self,
        format: &NetworkFormat,
        path: impl AsRef<Path>,
    ) -> Result<(), NetworkError> {
        std::fs::write(path, self.to_bytes_as(format)?)?;
        Ok(())
    }

    /// Writes [`ReactionNetwork::to_json`], indented, to `path`.
    ///
    /// # Errors
    /// As for `to_json`, or if the file cannot be written.
    pub fn save_json(&self, path: impl AsRef<Path>) -> Result<(), NetworkError> {
        self.save_json_as(&NetworkFormat::OXIDANE, path)
    }

    /// Writes the network, indented JSON in `format`, to `path`.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::save_json`].
    pub fn save_json_as(
        &self,
        format: &NetworkFormat,
        path: impl AsRef<Path>,
    ) -> Result<(), NetworkError> {
        std::fs::write(path, self.to_json_as(format, true)?)?;
        Ok(())
    }

    /// A network from a file in either of oxidane's formats, told apart by
    /// its first bytes.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::from_bytes`] or
    /// [`ReactionNetwork::from_json`], or if the file cannot be read.
    pub fn load(path: impl AsRef<Path>, canonicalize: Canonicalize) -> Result<Self, NetworkError> {
        Self::load_as(&NetworkFormat::OXIDANE, path, canonicalize)
    }

    /// A network from a file in either layout of `format`.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::load`].
    pub fn load_as(
        format: &NetworkFormat,
        path: impl AsRef<Path>,
        canonicalize: Canonicalize,
    ) -> Result<Self, NetworkError> {
        let bytes = std::fs::read(path)?;
        Self::from_file_bytes_as(format, &bytes, canonicalize)
    }

    /// A network from the contents of a file in either layout of `format`,
    /// told apart by the first bytes.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::load`].
    pub fn from_file_bytes_as(
        format: &NetworkFormat,
        bytes: &[u8],
        canonicalize: Canonicalize,
    ) -> Result<Self, NetworkError> {
        if binary::is_binary(bytes, format) {
            Self::from_bytes_as(format, bytes, canonicalize)
        } else {
            let text = std::str::from_utf8(bytes).map_err(|_| {
                NetworkError::Format("network file is neither binary nor UTF-8 JSON".into())
            })?;
            Self::from_json_as(format, text, canonicalize)
        }
    }

    /// The network with its SMILES canonicalised as `mode` says, given the
    /// versions that wrote them; species that become equal are merged.
    fn canonicalized(
        self,
        format: &NetworkFormat,
        mode: Canonicalize,
        written_by: Option<&CanonicalVersions>,
    ) -> Result<Self, NetworkError> {
        let canon = |s: &str| -> Result<String, NetworkError> {
            CanonicalMolecule::from_smiles(s)
                .map(|m| m.smiles().to_string())
                .map_err(|e| NetworkError::Smiles(format!("{s}: {e:?}")))
        };
        match mode {
            Canonicalize::Never => return Ok(self),
            Canonicalize::IfChanged if written_by.is_some_and(|v| v.is_current(format)) => {
                return Ok(self);
            }
            Canonicalize::IfChanged => {}
            Canonicalize::Always => {}
        }
        let mut cache: HashMap<String, String> = HashMap::new();
        let mut map = |s: String| -> Result<String, NetworkError> {
            if let Some(c) = cache.get(&s) {
                return Ok(c.clone());
            }
            let c = canon(&s)?;
            cache.insert(s, c.clone());
            Ok(c)
        };
        let mut species = Vec::with_capacity(self.species.len());
        let mut known = HashSet::new();
        for s in self.species {
            let s = map(s)?;
            if known.insert(s.clone()) {
                species.push(s);
            }
        }
        let reactions = self
            .reactions
            .into_iter()
            .map(|r| {
                Ok(NetworkReaction {
                    reactants: r
                        .reactants
                        .into_iter()
                        .map(&mut map)
                        .collect::<Result<_, _>>()?,
                    products: r
                        .products
                        .into_iter()
                        .map(&mut map)
                        .collect::<Result<_, _>>()?,
                    ..r
                })
            })
            .collect::<Result<_, NetworkError>>()?;
        let start = self
            .start
            .into_iter()
            .map(&mut map)
            .collect::<Result<_, _>>()?;
        Ok(ReactionNetwork {
            species,
            start,
            reactions,
            truncated: self.truncated,
            provenance: self.provenance,
        })
    }

    /// The network as SBML Level 3 Version 1 core, for COBRA tools,
    /// COPASI, autogato and the like.
    ///
    /// Species are `M_s0_c`, `M_s1_c`, ... in one compartment `c` of size
    /// 1, named by their SMILES; reactions are `R_r0`, `R_r1`, ...,
    /// irreversible, named by their rule. The identifiers follow the BiGG
    /// convention (`M_<id>_<compartment>`, `R_<id>`) that COBRA tools and
    /// autogato expect. A reaction with a rate gets a mass-action kinetic law
    /// `k · ∏ reactants` with a local parameter `k` = rate × multiplicity;
    /// with the unit compartment, amounts and concentrations coincide.
    /// Other kinetic conventions (such as the 1/2 for identical reactants
    /// in stochastic propensities) are not translated.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::to_json`].
    pub fn to_sbml(&self) -> Result<String, NetworkError> {
        self.to_sbml_with_model_id("reaction_network")
    }

    /// [`ReactionNetwork::to_sbml`] with the SBML model given the id
    /// `model_id`, an SBML `SId` (a letter or underscore, then letters,
    /// digits and underscores).
    ///
    /// Control characters in names, which XML cannot hold, are replaced.
    ///
    /// # Errors
    /// As for [`ReactionNetwork::to_json`], or if `model_id` is not an `SId`
    /// or is one the model uses itself, or if a rate times its multiplicity
    /// is not finite.
    pub fn to_sbml_with_model_id(&self, model_id: &str) -> Result<String, NetworkError> {
        let valid = model_id
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && model_id
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_');
        if !valid {
            return Err(NetworkError::Format(format!(
                "{model_id:?} is not an SBML SId"
            )));
        }
        // One id space covers the model, its compartment, species and reactions.
        let numbered = |prefix: &str, suffix: &str, count: usize| {
            model_id
                .strip_prefix(prefix)
                .and_then(|rest| rest.strip_suffix(suffix))
                .and_then(|n| n.parse::<usize>().ok().filter(|m| m.to_string() == n))
                .is_some_and(|n| n < count)
        };
        if model_id == "c"
            || numbered("M_s", "_c", self.species.len())
            || numbered("R_r", "", self.reactions.len())
        {
            return Err(NetworkError::Format(format!(
                "{model_id:?} is already the id of a part of the model"
            )));
        }
        let id = self.index()?;
        let mut out = String::new();
        out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
        out.push_str(
            "<sbml xmlns=\"http://www.sbml.org/sbml/level3/version1/core\" level=\"3\" version=\"1\">\n",
        );
        let _ = writeln!(out, "  <model id=\"{model_id}\">");
        out.push_str("    <listOfCompartments>\n");
        out.push_str(
            "      <compartment id=\"c\" spatialDimensions=\"3\" size=\"1\" constant=\"true\"/>\n",
        );
        out.push_str("    </listOfCompartments>\n");
        // SBML has no empty lists.
        if !self.species.is_empty() {
            out.push_str("    <listOfSpecies>\n");
        }
        for (i, s) in self.species.iter().enumerate() {
            let _ = writeln!(
                out,
                "      <species id=\"M_s{i}_c\" name=\"{}\" compartment=\"c\" initialAmount=\"0\" \
                 hasOnlySubstanceUnits=\"false\" boundaryCondition=\"false\" constant=\"false\"/>",
                escape(s)
            );
        }
        if !self.species.is_empty() {
            out.push_str("    </listOfSpecies>\n");
        }
        if !self.reactions.is_empty() {
            out.push_str("    <listOfReactions>\n");
        }
        for (j, r) in self.reactions.iter().enumerate() {
            let name = r
                .rule
                .as_deref()
                .map(|n| format!(" name=\"{}\"", escape(n)))
                .unwrap_or_default();
            let _ = writeln!(
                out,
                "      <reaction id=\"R_r{j}\"{name} reversible=\"false\" fast=\"false\">"
            );
            for (tag, side) in [
                ("listOfReactants", &r.reactants),
                ("listOfProducts", &r.products),
            ] {
                if side.is_empty() {
                    continue;
                }
                let mut counts: BTreeMap<usize, u32> = BTreeMap::new();
                for s in side {
                    *counts.entry(id[s.as_str()]).or_default() += 1;
                }
                let _ = writeln!(out, "        <{tag}>");
                for (s, n) in counts {
                    let _ = writeln!(
                        out,
                        "          <speciesReference species=\"M_s{s}_c\" stoichiometry=\"{n}\" constant=\"true\"/>"
                    );
                }
                let _ = writeln!(out, "        </{tag}>");
            }
            if let Some(rate) = r.rate {
                let k = rate * r.multiplicity;
                if !k.is_finite() {
                    return Err(NetworkError::Format(format!(
                        "the rate of reaction {j} times its multiplicity is not finite"
                    )));
                }
                out.push_str("        <kineticLaw>\n");
                out.push_str("          <math xmlns=\"http://www.w3.org/1998/Math/MathML\">\n");
                out.push_str("            <apply><times/><ci>k</ci>");
                for s in &r.reactants {
                    let _ = write!(out, "<ci>M_s{}_c</ci>", id[s.as_str()]);
                }
                out.push_str("</apply>\n          </math>\n");
                let _ = writeln!(
                    out,
                    "          <listOfLocalParameters>\n            <localParameter id=\"k\" value=\"{:e}\"/>\n          </listOfLocalParameters>",
                    k
                );
                out.push_str("        </kineticLaw>\n");
            }
            out.push_str("      </reaction>\n");
        }
        if !self.reactions.is_empty() {
            out.push_str("    </listOfReactions>\n");
        }
        out.push_str("  </model>\n</sbml>\n");
        Ok(out)
    }
}
