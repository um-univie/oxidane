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
pub mod portable_math;
pub mod prelude;
pub mod random;
#[cfg(feature = "surge")]
pub mod surge;
#[cfg(test)]
mod tests;
pub mod vector;
pub mod volume;
