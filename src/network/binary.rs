//! The binary network format: columnar, little-endian, checksummed.
//!
//! ```text
//! magic          8 bytes of the format ("OXIDANET" for oxidane's own)
//! version u32, flags u32 (bit 0: truncated, the others 0)
//! counts u32: species, start, reactions, rules, reactant ids, product ids,
//!             species bytes, start bytes, rule bytes, provenance bytes,
//!             version bytes, programs
//! version_ends   u32 × 2 programs    each program that canonicalised the
//! version_blob   UTF-8               SMILES, followed by its version
//! species_ends   u32 × species      end offset of each SMILES in the blob
//! species_blob   UTF-8
//! start_ends     u32 × start         start species, which need not be listed
//! start_blob     UTF-8
//! rule_ends      u32 × rules
//! rule_blob      UTF-8
//! reactant_ends  u32 × reactions     end offset of each reaction's reactants
//! reactant_ids   u32 × reactant ids  species indices
//! product_ends   u32 × reactions
//! product_ids    u32 × product ids
//! rule_of        u32 × reactions     rule index, u32::MAX for none
//! rate_present   ⌈reactions / 8⌉ bytes, bit i for reaction i
//! rates          f64 × reactions     0 where absent
//! multiplicities f64 × reactions
//! provenance     JSON, empty for null
//! crc32          u32 of everything before it
//! ```
//!
//! Version 1, which kinetane wrote before oxidane had networks, has no count
//! of programs and holds the versions alone, in the order of the format's
//! programs. It is still read.
//!
//! Each species is stored once and reactions refer to it by index, so a
//! file is a fraction of the JSON size. Reading is bounds-checked
//! slicing: fixed-width columns are decoded from `as_chunks` arrays, a
//! loop the compiler vectorises; the blobs are validated as UTF-8 in one pass (std's
//! validator has a word-at-a-time path for ASCII, which SMILES are); and
//! the checksum is CRC-32 (IEEE) by `crc32fast`, which selects a
//! hardware-accelerated kernel at run time (PCLMULQDQ on x86-64, the CRC
//! instructions on aarch64) and falls back to a table-driven one with
//! identical results.

use super::{
    CanonicalVersions, NetworkError, NetworkFormat, NetworkReaction, Provenance, ReactionNetwork,
};
use std::collections::HashMap;

const MAGIC_LEN: usize = 8;
/// The binary format version written; files up to it are read.
pub const BINARY_FORMAT_VERSION: u32 = 2;
/// The last version that does not name the programs.
const UNNAMED_PROGRAMS: u32 = 1;
const COUNTS: usize = 12;
const HEADER: usize = MAGIC_LEN + 4 + 4 + 4 * COUNTS;
const NO_RULE: u32 = u32::MAX;
/// The most text the reactions of a loaded network may repeat as species
/// names: 8 GiB, or some hundred million references to typical SMILES.
const MAX_NAME_BYTES: u64 = 1 << 33;
const TRUNCATED: u32 = 1;

/// Whether `bytes` start like a binary network in `format`.
pub fn is_binary(bytes: &[u8], format: &NetworkFormat) -> bool {
    bytes.starts_with(&format.magic)
}

fn too_large(what: &str) -> NetworkError {
    NetworkError::Format(format!(
        "too many {what} for the binary format (limit 2³² − 1)"
    ))
}

fn count(n: usize, what: &str) -> Result<u32, NetworkError> {
    u32::try_from(n).map_err(|_| too_large(what))
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Appends a string table: end offsets, then the concatenated strings.
fn put_strings<'a>(
    out: &mut Vec<u8>,
    strings: impl Iterator<Item = &'a str> + Clone,
    what: &str,
) -> Result<(), NetworkError> {
    let mut end = 0usize;
    for s in strings.clone() {
        end += s.len();
        put_u32(out, count(end, what)?);
    }
    for s in strings {
        out.extend_from_slice(s.as_bytes());
    }
    Ok(())
}

pub(super) fn encode(
    net: &ReactionNetwork,
    format: &NetworkFormat,
) -> Result<Vec<u8>, NetworkError> {
    let index = net.index()?;
    let mut rules: Vec<&str> = Vec::new();
    let mut rule_index: HashMap<&str, u32> = HashMap::new();
    let mut rule_of = Vec::with_capacity(net.reactions.len());
    for r in &net.reactions {
        rule_of.push(match r.rule.as_deref() {
            None => NO_RULE,
            Some(name) => match rule_index.get(name) {
                Some(&i) => i,
                None => {
                    let i = count(rules.len(), "rules")?;
                    rules.push(name);
                    rule_index.insert(name, i);
                    i
                }
            },
        });
    }
    let provenance = if net.provenance.is_null() {
        Vec::new()
    } else {
        serde_json::to_vec(&net.provenance)?
    };
    let n = net.reactions.len();
    let reactant_ids: usize = net.reactions.iter().map(|r| r.reactants.len()).sum();
    let product_ids: usize = net.reactions.iter().map(|r| r.products.len()).sum();
    let species_bytes: usize = net.species.iter().map(String::len).sum();
    let start_bytes: usize = net.start.iter().map(String::len).sum();
    let version_bytes: usize = format.versions.iter().map(|(p, v)| p.len() + v.len()).sum();
    let rule_bytes: usize = rules.iter().map(|s| s.len()).sum();

    let mut out = Vec::with_capacity(
        HEADER
            + 4 * (net.species.len()
                + rules.len()
                + net.start.len()
                + 3 * n
                + reactant_ids
                + product_ids)
            + 8 * format.versions.len()
            + version_bytes
            + species_bytes
            + start_bytes
            + rule_bytes
            + n.div_ceil(8)
            + 16 * n
            + provenance.len()
            + 4,
    );
    out.extend_from_slice(&format.magic);
    put_u32(&mut out, BINARY_FORMAT_VERSION);
    put_u32(&mut out, if net.truncated { TRUNCATED } else { 0 });
    for (v, what) in [
        (net.species.len(), "species"),
        (net.start.len(), "start species"),
        (n, "reactions"),
        (rules.len(), "rules"),
        (reactant_ids, "reactants"),
        (product_ids, "products"),
        (species_bytes, "species bytes"),
        (start_bytes, "start bytes"),
        (rule_bytes, "rule bytes"),
        (provenance.len(), "provenance bytes"),
        (version_bytes, "version bytes"),
        (format.versions.len(), "programs"),
    ] {
        put_u32(&mut out, count(v, what)?);
    }
    put_strings(
        &mut out,
        format.versions.iter().flat_map(|&(p, v)| [p, v]),
        "version bytes",
    )?;
    put_strings(
        &mut out,
        net.species.iter().map(String::as_str),
        "species bytes",
    )?;
    put_strings(
        &mut out,
        net.start.iter().map(String::as_str),
        "start bytes",
    )?;
    put_strings(&mut out, rules.iter().copied(), "rule bytes")?;
    for side in [0, 1] {
        fn ids(r: &NetworkReaction, side: usize) -> &[String] {
            if side == 0 { &r.reactants } else { &r.products }
        }
        let mut end = 0usize;
        for r in &net.reactions {
            end += ids(r, side).len();
            put_u32(&mut out, count(end, "reactants")?);
        }
        for r in &net.reactions {
            for s in ids(r, side) {
                put_u32(&mut out, index[s.as_str()] as u32);
            }
        }
    }
    for &r in &rule_of {
        put_u32(&mut out, r);
    }
    let mut present = vec![0u8; n.div_ceil(8)];
    for (i, r) in net.reactions.iter().enumerate() {
        if r.rate.is_some() {
            present[i / 8] |= 1 << (i % 8);
        }
    }
    out.extend_from_slice(&present);
    for r in &net.reactions {
        out.extend_from_slice(&r.rate.unwrap_or(0.0).to_le_bytes());
    }
    for r in &net.reactions {
        out.extend_from_slice(&r.multiplicity.to_le_bytes());
    }
    out.extend_from_slice(&provenance);
    let crc = crc32fast::hash(&out);
    put_u32(&mut out, crc);
    Ok(out)
}

/// Bounds-checked reading from the front of a buffer.
struct Reader<'a> {
    bytes: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], NetworkError> {
        if n > self.bytes.len() {
            return Err(NetworkError::Format("binary network is cut short".into()));
        }
        let (head, rest) = self.bytes.split_at(n);
        self.bytes = rest;
        Ok(head)
    }

    fn u32(&mut self) -> Result<u32, NetworkError> {
        Ok(u32::from_le_bytes(
            self.take(4)?.try_into().expect("four bytes"),
        ))
    }

    fn u32s(&mut self, n: usize) -> Result<Vec<u32>, NetworkError> {
        let bytes = self.take(n.checked_mul(4).ok_or_else(|| too_large("entries"))?)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect())
    }

    fn f64s(&mut self, n: usize) -> Result<Vec<f64>, NetworkError> {
        let bytes = self.take(n.checked_mul(8).ok_or_else(|| too_large("entries"))?)?;
        Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect())
    }

    /// A string table of `n` strings in `len` bytes.
    fn strings(&mut self, n: usize, len: usize, what: &str) -> Result<Vec<&'a str>, NetworkError> {
        let ends = self.u32s(n)?;
        let blob = std::str::from_utf8(self.take(len)?)
            .map_err(|_| NetworkError::Format(format!("{what} are not UTF-8")))?;
        let mut start = 0usize;
        ends.iter()
            .map(|&end| {
                let end = end as usize;
                let s = blob
                    .get(start..end)
                    .ok_or_else(|| NetworkError::Format(format!("bad {what} offsets")))?;
                start = end;
                Ok(s)
            })
            .collect::<Result<Vec<_>, _>>()
            .and_then(|v| {
                if start == len {
                    Ok(v)
                } else {
                    Err(NetworkError::Format(format!("bad {what} offsets")))
                }
            })
    }
}

/// Splits `ids` by the end offsets `ends` into species names.
fn sides(
    ends: &[u32],
    ids: &[u32],
    species: &[&str],
    what: &str,
) -> Result<Vec<Vec<String>>, NetworkError> {
    let mut start = 0usize;
    let mut out = Vec::with_capacity(ends.len());
    for &end in ends {
        let end = end as usize;
        let slice = ids
            .get(start..end)
            .ok_or_else(|| NetworkError::Format(format!("bad {what} offsets")))?;
        out.push(
            slice
                .iter()
                .map(|&i| {
                    species
                        .get(i as usize)
                        .map(|s| (*s).to_string())
                        .ok_or_else(|| {
                            NetworkError::Format(format!("{what} index {i} out of range"))
                        })
                })
                .collect::<Result<_, _>>()?,
        );
        start = end;
    }
    if start != ids.len() {
        return Err(NetworkError::Format(format!("bad {what} offsets")));
    }
    Ok(out)
}

/// The network and the versions that canonicalised its SMILES.
pub(super) fn decode(
    bytes: &[u8],
    format: &NetworkFormat,
) -> Result<(ReactionNetwork, CanonicalVersions), NetworkError> {
    if !is_binary(bytes, format) {
        return Err(NetworkError::Format(format!(
            "not a binary {} network",
            format.program
        )));
    }
    let Some((body, crc)) = bytes.split_last_chunk::<4>() else {
        return Err(NetworkError::Format("binary network is cut short".into()));
    };
    if crc32fast::hash(body) != u32::from_le_bytes(*crc) {
        return Err(NetworkError::Format(
            "binary network is corrupt (checksum mismatch)".into(),
        ));
    }
    let mut r = Reader { bytes: body };
    r.take(MAGIC_LEN)?;
    let version = r.u32()?;
    if version == 0 || version > BINARY_FORMAT_VERSION {
        return Err(NetworkError::Format(format!(
            "binary network version {version}; this {} reads 1 to {BINARY_FORMAT_VERSION}",
            format.program
        )));
    }
    let flags = r.u32()?;
    if flags & !TRUNCATED != 0 {
        return Err(NetworkError::Format(format!(
            "binary network has unknown flags {flags:#x}"
        )));
    }
    let mut c = r.u32s(if version == UNNAMED_PROGRAMS {
        COUNTS - 1
    } else {
        COUNTS
    })?;
    c.resize(COUNTS, 0);
    let [
        n_species,
        n_start,
        n,
        n_rules,
        n_reactant_ids,
        n_product_ids,
        species_bytes,
        start_bytes,
        rule_bytes,
        provenance_bytes,
        version_bytes,
        n_programs,
    ] = c.iter().map(|&v| v as usize).collect::<Vec<_>>()[..]
    else {
        unreachable!("COUNTS entries were read")
    };
    let versions = if version == UNNAMED_PROGRAMS {
        let versions = r.strings(format.versions.len(), version_bytes, "versions")?;
        let programs = format.versions.iter().map(|&(program, _)| program);
        programs
            .zip(versions)
            .map(|(p, v)| (p.to_string(), v.to_string()))
            .collect()
    } else {
        let strings = n_programs
            .checked_mul(2)
            .ok_or_else(|| too_large("programs"))?;
        r.strings(strings, version_bytes, "versions")?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[p, v]| (p.to_string(), v.to_string()))
            .collect()
    };
    let versions = CanonicalVersions(versions);
    let species = r.strings(n_species, species_bytes, "species")?;
    let start = r.strings(n_start, start_bytes, "start species")?;
    let rules = r.strings(n_rules, rule_bytes, "rule names")?;
    let reactant_ends = r.u32s(n)?;
    let reactant_ids = r.u32s(n_reactant_ids)?;
    let product_ends = r.u32s(n)?;
    let product_ids = r.u32s(n_product_ids)?;
    let rule_of = r.u32s(n)?;
    let present = r.take(n.div_ceil(8))?;
    let is_present = |i: usize| present[i / 8] >> (i % 8) & 1 == 1;
    let rates = r.f64s(n)?;
    let multiplicities = r.f64s(n)?;
    let provenance = r.take(provenance_bytes)?;
    if !r.bytes.is_empty() {
        return Err(NetworkError::Format(
            "binary network has trailing bytes".into(),
        ));
    }

    // Reactions hold their species by name, so a few references to long names
    // grow a small file into a large network.
    let names: u64 = reactant_ids
        .iter()
        .chain(&product_ids)
        .filter_map(|&i| species.get(i as usize).map(|s| s.len() as u64))
        .fold(0, u64::saturating_add);
    if names > MAX_NAME_BYTES {
        return Err(NetworkError::Limit(format!(
            "the reactions would hold {names} bytes of species names, over the limit of \
             {MAX_NAME_BYTES}"
        )));
    }
    if rates
        .iter()
        .zip(0..)
        .any(|(k, i)| is_present(i) && !k.is_finite())
        || multiplicities.iter().any(|m| !m.is_finite())
    {
        return Err(NetworkError::Format(
            "a rate or multiplicity is not finite".into(),
        ));
    }

    let reactants = sides(&reactant_ends, &reactant_ids, &species, "reactant")?;
    let products = sides(&product_ends, &product_ids, &species, "product")?;
    let reactions = reactants
        .into_iter()
        .zip(products)
        .enumerate()
        .map(|(i, (reactants, products))| {
            let rule = match rule_of[i] {
                NO_RULE => None,
                k => Some(
                    rules
                        .get(k as usize)
                        .ok_or_else(|| {
                            NetworkError::Format(format!("rule index {k} out of range"))
                        })?
                        .to_string(),
                ),
            };
            Ok(NetworkReaction {
                reactants,
                products,
                rule,
                rate: is_present(i).then_some(rates[i]),
                multiplicity: multiplicities[i],
            })
        })
        .collect::<Result<Vec<_>, NetworkError>>()?;
    let provenance = if provenance.is_empty() {
        Provenance::default()
    } else {
        serde_json::from_slice(provenance)?
    };
    let net = ReactionNetwork {
        species: species.iter().map(|s| (*s).to_string()).collect(),
        start: start.iter().map(|s| (*s).to_string()).collect(),
        reactions,
        truncated: flags & TRUNCATED != 0,
        provenance,
    };
    Ok((net, versions))
}
