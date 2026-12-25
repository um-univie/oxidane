#![doc = include_str!("../README.md")]
/// Practical recipes, compiled and run as documentation tests.
#[doc = include_str!("../docs/COOKBOOK.md")]
pub mod cookbook {}

pub mod atom;
pub mod bitset;
pub mod consts;
pub mod graph_algorithms;
pub mod inline_vec;
pub mod int_map;
pub mod io;
pub mod linalg;
pub mod ml;
pub mod molecular_formula;
pub mod molecule;
#[cfg(feature = "network")]
pub mod network;
pub mod portable_math;
pub mod prelude;
pub mod random;
#[cfg(feature = "surge")]
pub mod surge;
#[cfg(test)]
mod tests;
pub mod vector;
pub mod volume;
mod xml;

/// The version of this crate, as in its `Cargo.toml`.
///
/// Canonical SMILES can change between releases, so anything that stores
/// them (a saved reaction network, a cache keyed by SMILES) can record this
/// and canonicalise again when it differs.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod version_tests {
    #[test]
    fn version_is_the_package_version() {
        let parts: Vec<&str> = super::VERSION.split('.').collect();
        assert_eq!(parts.len(), 3, "{}", super::VERSION);
        assert!(
            parts
                .iter()
                .all(|p| p.split('-').next().unwrap().parse::<u32>().is_ok())
        );
    }
}
