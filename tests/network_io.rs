//! Reaction networks saved as JSON and loaded again, and exported as SBML.

#![cfg(feature = "network")]

mod common;

use common::{formaldehyde, formose_rules, glycolaldehyde};
use oxidane::network::autocatalysis::{CoreOptions, autocatalytic_cores};
use oxidane::network::binary::BINARY_FORMAT_VERSION;
use oxidane::network::expansion::{ExpansionLimits, expand};
use oxidane::network::{
    Canonicalize, NETWORK_FORMAT_VERSION, NetworkError, NetworkFormat, NetworkReaction, Provenance,
    ReactionNetwork,
};

const MAX_CARBONS: usize = 5;

fn formose() -> ReactionNetwork {
    let start = [formaldehyde(), glycolaldehyde()];
    let limits = ExpansionLimits {
        max_carbons: Some(MAX_CARBONS),
        ..Default::default()
    };
    let expansion = expand(&formose_rules(Some(MAX_CARBONS)), &start, limits);
    let provenance = serde_json::json!({"method": "expand", "max_carbons": MAX_CARBONS});
    let provenance = Provenance::new(&provenance).unwrap();
    ReactionNetwork::from_expansion(&expansion, &start, provenance)
}

/// The formose network with glycolaldehyde written the way an older
/// canonicaliser might have; its canonical SMILES, and the one written.
fn stale_formose() -> (ReactionNetwork, String, String) {
    let mut net = formose();
    let canonical = net.species[1].clone();
    let stale = "O=CCO".to_string();
    assert_ne!(stale, canonical);
    let sides = net
        .reactions
        .iter_mut()
        .flat_map(|r| r.reactants.iter_mut().chain(&mut r.products));
    for name in net.species.iter_mut().chain(&mut net.start).chain(sides) {
        if *name == canonical {
            name.clone_from(&stale);
        }
    }
    (net, canonical, stale)
}

#[test]
fn a_network_survives_a_round_trip() {
    let net = formose();
    assert!(!net.reactions.is_empty());
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("networks");
    std::fs::create_dir_all(&dir).unwrap();
    let binary = dir.join("formose.onet");
    let json = dir.join("formose.json");
    net.save(&binary).unwrap();
    net.save_json(&json).unwrap();
    for path in [&binary, &json] {
        for mode in [
            Canonicalize::Never,
            Canonicalize::IfChanged,
            Canonicalize::Always,
        ] {
            assert_eq!(ReactionNetwork::load(path, mode).unwrap(), net);
        }
    }
    let (b, j) = (
        std::fs::metadata(&binary).unwrap().len(),
        std::fs::metadata(&json).unwrap().len(),
    );
    assert!(b * 3 < j, "binary {b} bytes against JSON {j}");
    let compact =
        ReactionNetwork::from_json(&net.to_json(false).unwrap(), Canonicalize::Always).unwrap();
    assert_eq!(compact, net);
    // The same analyses on the loaded copy.
    let options = CoreOptions {
        exclude: vec![0],
        ..Default::default()
    };
    assert_eq!(
        autocatalytic_cores(&compact.flow_network(), &options).unwrap(),
        autocatalytic_cores(&net.flow_network(), &options).unwrap()
    );
}

#[test]
fn rates_and_odd_numbers_round_trip_exactly() {
    let net = ReactionNetwork {
        species: vec!["CO".into(), "C=O".into()],
        start: vec!["CO".into()],
        reactions: vec![NetworkReaction {
            reactants: vec!["CO".into(), "CO".into()],
            products: vec!["C=O".into(), "C=O".into()],
            rule: Some("odd \"name\" & <tags>".into()),
            rate: Some(0.1 + 0.2),
            multiplicity: 3.0,
        }],
        truncated: true,
        provenance: Provenance::default(),
    };
    let back =
        ReactionNetwork::from_json(&net.to_json(false).unwrap(), Canonicalize::Never).unwrap();
    assert_eq!(back, net);
    let back = ReactionNetwork::from_bytes(&net.to_bytes().unwrap(), Canonicalize::Never).unwrap();
    assert_eq!(back, net);
    let sbml = net.to_sbml().unwrap();
    assert!(sbml.contains("name=\"odd &quot;name&quot; &amp; &lt;tags&gt;\""));
    assert!(sbml.contains("<speciesReference species=\"M_s0_c\" stoichiometry=\"2\""));
    assert!(sbml.contains("<ci>k</ci><ci>M_s0_c</ci><ci>M_s0_c</ci>"));
    assert!(sbml.contains(&format!("value=\"{:e}\"", (0.1 + 0.2) * 3.0)));
}

#[test]
fn bad_files_are_errors() {
    let net = formose();
    let json = net.to_json(false).unwrap();
    let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
    value["version"] = serde_json::json!(NETWORK_FORMAT_VERSION + 1);
    assert!(matches!(
        ReactionNetwork::from_json(&value.to_string(), Canonicalize::Always),
        Err(NetworkError::Format(_))
    ));
    assert!(matches!(
        ReactionNetwork::from_json("{\"species\": []}", Canonicalize::Always),
        Err(NetworkError::Format(_))
    ));
    assert!(matches!(
        ReactionNetwork::from_json("not json", Canonicalize::Always),
        Err(NetworkError::Json(_))
    ));
    let mut value: serde_json::Value = serde_json::from_str(&json).unwrap();
    value["species"] = serde_json::json!(["O=C"]);
    assert!(matches!(
        ReactionNetwork::from_json(&value.to_string(), Canonicalize::Always),
        Err(NetworkError::UnknownSpecies { .. })
    ));
    let mut broken = net.clone();
    broken.reactions[0].products.push("CCCCCCCCCC".into());
    assert!(broken.to_json(false).is_err() && broken.to_sbml().is_err());
    let mut infinite = net;
    infinite.reactions[0].rate = Some(f64::INFINITY);
    assert!(infinite.to_json(false).is_err());
}

#[test]
fn sbml_lists_every_species_and_reaction() {
    let net = formose();
    let sbml = net.to_sbml().unwrap();
    assert_eq!(sbml.matches("<species ").count(), net.species.len());
    assert_eq!(sbml.matches("<reaction ").count(), net.reactions.len());
    // No rates in an expansion, so no kinetic laws.
    assert!(!sbml.contains("kineticLaw"));
}

#[test]
fn damaged_binary_files_are_errors() {
    let net = formose();
    let bytes = net.to_bytes().unwrap();
    let load = |b: &[u8]| ReactionNetwork::from_bytes(b, Canonicalize::Never);
    assert_eq!(load(&bytes).unwrap(), net);
    // Every flipped byte is caught, by the checksum or the magic.
    for i in (0..bytes.len()).step_by(bytes.len() / 97 + 1) {
        let mut damaged = bytes.clone();
        damaged[i] ^= 0x5a;
        assert!(
            matches!(load(&damaged), Err(NetworkError::Format(_))),
            "byte {i}"
        );
    }
    for cut in [0, 4, 8, 20, bytes.len() / 2, bytes.len() - 1] {
        assert!(load(&bytes[..cut]).is_err(), "cut at {cut}");
    }
    // A newer version with a valid checksum is refused by version.
    let mut newer = bytes[..bytes.len() - 4].to_vec();
    newer[8..12].copy_from_slice(&(BINARY_FORMAT_VERSION + 1).to_le_bytes());
    let crc = crc32(&newer);
    newer.extend_from_slice(&crc.to_le_bytes());
    match load(&newer) {
        Err(NetworkError::Format(m)) => assert!(m.contains("version"), "{m}"),
        other => panic!("{other:?}"),
    }
}

/// CRC-32 (IEEE), bit by bit, independent of the crate under test.
fn crc32(bytes: &[u8]) -> u32 {
    const POLYNOMIAL: u32 = 0xEDB8_8320;
    let mut crc = !0u32;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ POLYNOMIAL
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

#[test]
fn stale_smiles_are_canonicalised_when_asked() {
    let (net, _, stale) = stale_formose();
    let bytes = net.to_bytes().unwrap();
    let kept = ReactionNetwork::from_bytes(&bytes, Canonicalize::Never).unwrap();
    assert!(kept.species.contains(&stale));
    let fixed = ReactionNetwork::from_bytes(&bytes, Canonicalize::Always).unwrap();
    assert_eq!(fixed, formose());
    // The file claims this program's versions, so IfChanged trusts it.
    let trusted = ReactionNetwork::from_bytes(&bytes, Canonicalize::IfChanged).unwrap();
    assert!(trusted.species.contains(&stale));

    // A JSON file from other versions, or naming none, is canonicalised.
    let mut value: serde_json::Value = serde_json::from_str(&net.to_json(false).unwrap()).unwrap();
    assert_eq!(
        value["canonicalized_by"],
        serde_json::json!({"oxidane": oxidane::VERSION})
    );
    let trusted = ReactionNetwork::from_json(&value.to_string(), Canonicalize::IfChanged).unwrap();
    assert!(trusted.species.contains(&stale));
    value["canonicalized_by"]["oxidane"] = serde_json::json!("0.0.1");
    let older = ReactionNetwork::from_json(&value.to_string(), Canonicalize::IfChanged).unwrap();
    assert_eq!(older, formose());
    value.as_object_mut().unwrap().remove("canonicalized_by");
    let unversioned =
        ReactionNetwork::from_json(&value.to_string(), Canonicalize::IfChanged).unwrap();
    assert_eq!(unversioned, formose());
}

/// A program on oxidane saves the same layout under its own name and
/// versions, and the two formats do not read each other's files.
#[test]
fn another_format_has_its_own_tag_and_versions() {
    const OTHER: NetworkFormat = NetworkFormat {
        json_tag: "other-network",
        magic: *b"OTHERNET",
        program: "other",
        versions: &[("oxidane", oxidane::VERSION), ("other", "1.2.3")],
    };
    let net = formose();
    let bytes = net.to_bytes_as(&OTHER).unwrap();
    assert!(bytes.starts_with(b"OTHERNET"));
    assert_eq!(
        ReactionNetwork::from_bytes_as(&OTHER, &bytes, Canonicalize::IfChanged).unwrap(),
        net
    );
    match ReactionNetwork::from_bytes(&bytes, Canonicalize::Never) {
        Err(NetworkError::Format(m)) => assert!(m.contains("oxidane"), "{m}"),
        other => panic!("{other:?}"),
    }
    let json = net.to_json_as(&OTHER, false).unwrap();
    let value: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(value["format"], "other-network");
    // Versions are written in the order the format lists them.
    let versions = format!(
        "\"canonicalized_by\":{{\"oxidane\":\"{}\",\"other\":\"1.2.3\"}}",
        oxidane::VERSION
    );
    assert!(json.contains(&versions), "{json}");
    match ReactionNetwork::from_json(&json, Canonicalize::Never) {
        Err(NetworkError::Format(m)) => assert!(m.contains("not a saved oxidane network"), "{m}"),
        other => panic!("{other:?}"),
    }
    assert_eq!(
        ReactionNetwork::from_json_as(&OTHER, &json, Canonicalize::IfChanged).unwrap(),
        net
    );
}

/// Versions are matched by program, so a file whose keys a JSON tool
/// reordered is still recognised as current, and one with a program missing
/// or added is not.
#[test]
fn version_order_does_not_matter() {
    use oxidane::network::CanonicalVersions;
    const OTHER: NetworkFormat = NetworkFormat {
        json_tag: "other-network",
        magic: *b"OTHERNET",
        program: "other",
        versions: &[("oxidane", "1.0.0"), ("other", "2.0.0")],
    };
    let v = |pairs: &[(&str, &str)]| {
        CanonicalVersions(pairs.iter().map(|&(p, v)| (p.into(), v.into())).collect())
    };
    assert!(v(&[("other", "2.0.0"), ("oxidane", "1.0.0")]).is_current(&OTHER));
    assert!(!v(&[("oxidane", "1.0.0")]).is_current(&OTHER));
    assert!(!v(&[("oxidane", "1.0.0"), ("other", "2.0.0"), ("x", "1")]).is_current(&OTHER));
    assert!(!v(&[("oxidane", "1.0.0"), ("other", "2.0.1")]).is_current(&OTHER));
}

#[test]
fn sbml_model_ids_are_checked() {
    let net = formose();
    assert!(
        net.to_sbml_with_model_id("my_model")
            .unwrap()
            .contains("<model id=\"my_model\">")
    );
    assert!(net.to_sbml_with_model_id("1bad").is_err());
    assert!(net.to_sbml_with_model_id("a\"b").is_err());
    // Ids of the compartment, a species and a reaction of this model.
    for taken in ["c", "M_s0_c", "R_r0"] {
        assert!(net.to_sbml_with_model_id(taken).is_err(), "{taken}");
    }
    assert!(net.to_sbml_with_model_id("M_s999999_c").is_ok());
}

#[test]
fn sbml_has_no_empty_lists_and_no_characters_xml_cannot_hold() {
    let empty = ReactionNetwork::default().to_sbml().unwrap();
    assert!(!empty.contains("listOfSpecies") && !empty.contains("listOfReactions"));
    let mut net = ReactionNetwork {
        species: vec!["CO".into()],
        reactions: vec![NetworkReaction {
            products: vec!["CO".into()],
            rule: Some("bell\u{7} and \u{1}".into()),
            rate: Some(f64::MAX),
            multiplicity: 1.0,
            ..Default::default()
        }],
        ..Default::default()
    };
    let sbml = net.to_sbml().unwrap();
    assert!(!sbml.chars().any(|c| c.is_control() && c != '\n'));
    net.reactions[0].multiplicity = 2.0;
    assert!(net.to_sbml().is_err(), "the rate constant overflows");
}

/// Replaces the bytes at `at` and fixes the checksum.
fn patched(bytes: &[u8], at: usize, new: &[u8]) -> Vec<u8> {
    let mut bytes = bytes.to_vec();
    bytes[at..at + new.len()].copy_from_slice(new);
    let body = bytes.len() - 4;
    let crc = crc32(&bytes[..body]);
    bytes[body..].copy_from_slice(&crc.to_le_bytes());
    bytes
}

#[test]
fn binary_files_hold_only_what_can_be_saved_again() {
    const RATE: f64 = 0.123;
    let net = ReactionNetwork {
        species: vec!["CO".into()],
        reactions: vec![NetworkReaction {
            products: vec!["CO".into()],
            rate: Some(RATE),
            ..Default::default()
        }],
        ..Default::default()
    };
    let bytes = net.to_bytes().unwrap();
    let at = bytes
        .windows(8)
        .position(|w| w == RATE.to_le_bytes())
        .unwrap();
    let broken = patched(&bytes, at, &f64::NAN.to_le_bytes());
    match ReactionNetwork::from_bytes(&broken, Canonicalize::Never) {
        Err(NetworkError::Format(m)) => assert!(m.contains("not finite"), "{m}"),
        other => panic!("{other:?}"),
    }
}

/// A species list with one very long name, referred to over and over: a
/// megabyte that would become gigabytes in memory.
#[test]
fn small_files_do_not_grow_without_limit() {
    const NAME: usize = 1 << 20;
    const REFERENCES: usize = (1 << 13) + 1;
    let net = ReactionNetwork {
        species: vec!["C".repeat(NAME), "O".into()],
        reactions: vec![NetworkReaction {
            products: vec!["O".into(); REFERENCES],
            ..Default::default()
        }],
        ..Default::default()
    };
    let bytes = net.to_bytes().unwrap();
    let ones: Vec<u8> = std::iter::repeat_n(1u32.to_le_bytes(), REFERENCES)
        .flatten()
        .collect();
    let at = bytes.windows(ones.len()).position(|w| w == ones).unwrap();
    let hostile = patched(&bytes, at, &vec![0; ones.len()]);
    match ReactionNetwork::from_bytes(&hostile, Canonicalize::Never) {
        Err(NetworkError::Limit(_)) => {}
        other => panic!("{:?}", other.map(|_| "loaded")),
    }
}

/// A binary file names the programs whose versions it holds, so a format that
/// gains or renames a program still reads its older files, as not current.
#[test]
fn binary_files_name_their_programs() {
    const ONE: NetworkFormat = NetworkFormat {
        json_tag: "other-network",
        magic: *b"OTHERNET",
        program: "other",
        versions: &[("oxidane", "1.0.0")],
    };
    const TWO: NetworkFormat = NetworkFormat {
        versions: &[("oxidane", "1.0.0"), ("other", "2.0.0")],
        ..ONE
    };
    const RENAMED: NetworkFormat = NetworkFormat {
        versions: &[("renamed", "1.0.0")],
        ..ONE
    };
    let (stale, canonical, written) = stale_formose();
    let bytes = stale.to_bytes_as(&ONE).unwrap();
    let load = |format| ReactionNetwork::from_bytes_as(format, &bytes, Canonicalize::IfChanged);
    assert!(load(&ONE).unwrap().species.contains(&written));
    for format in [&TWO, &RENAMED] {
        let read = load(format).unwrap();
        assert!(read.species.contains(&canonical) && !read.species.contains(&written));
    }
}

#[test]
fn binary_headers_are_checked() {
    let good = formose().to_bytes().unwrap();
    let with = |at: usize, value: u32| {
        let mut bytes = good.clone();
        bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        let body = bytes.len() - 4;
        let crc = crc32(&bytes[..body]);
        bytes[body..].copy_from_slice(&crc.to_le_bytes());
        ReactionNetwork::from_bytes(&bytes, Canonicalize::Never)
    };
    const VERSION: usize = 8;
    const FLAGS: usize = 12;
    assert!(with(FLAGS, 1).unwrap().truncated);
    for (at, value, message) in [(VERSION, 0, "version 0"), (FLAGS, 2, "unknown flags")] {
        match with(at, value) {
            Err(NetworkError::Format(m)) => assert!(m.contains(message), "{m}"),
            other => panic!("{other:?}"),
        }
    }
}

/// Version 1 holds the versions without the programs. It is what kinetane
/// wrote, and is read with the programs the format lists.
#[test]
fn binary_version_1_is_read() {
    const FORMAT: NetworkFormat = NetworkFormat {
        json_tag: "other-network",
        magic: *b"OTHERNET",
        program: "other",
        versions: &[("oxidane", "1.0.0"), ("other", "2.0.0")],
    };
    const COUNTS_AT: usize = 16;
    const VERSION_BYTES: usize = 10;
    const PROGRAMS: usize = 11;
    let (net, canonical, stale) = stale_formose();
    let current = net.to_bytes_as(&FORMAT).unwrap();
    let count = |i: usize| {
        let at = COUNTS_AT + 4 * i;
        u32::from_le_bytes(current[at..at + 4].try_into().unwrap()) as usize
    };
    let counts_end = COUNTS_AT + 4 * (PROGRAMS + 1);
    let versions_end = counts_end + 8 * count(PROGRAMS) + count(VERSION_BYTES);
    let version_1 = |versions: [&str; 2]| {
        let mut old = current[..COUNTS_AT + 4 * VERSION_BYTES].to_vec();
        old[8..12].copy_from_slice(&1u32.to_le_bytes());
        let first = versions[0].len() as u32;
        let both = first + versions[1].len() as u32;
        for number in [both, first, both] {
            old.extend_from_slice(&number.to_le_bytes());
        }
        old.extend_from_slice(versions.concat().as_bytes());
        old.extend_from_slice(&current[versions_end..current.len() - 4]);
        let crc = crc32(&old);
        old.extend_from_slice(&crc.to_le_bytes());
        ReactionNetwork::from_bytes_as(&FORMAT, &old, Canonicalize::IfChanged).unwrap()
    };
    assert_eq!(version_1(["1.0.0", "2.0.0"]), net);
    let older = version_1(["0.9.0", "2.0.0"]);
    assert!(older.species.contains(&canonical) && !older.species.contains(&stale));
}
