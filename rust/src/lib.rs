//! Branches: Efficiently Seeking Optimal Sparse Decision Trees with AO*. The search, in Rust.
//!
//! The Python package `branches_rs` (feature `python`) exposes it to src/branches.py.

pub mod arena;
pub mod binary;
pub mod bits;
pub mod crew;
pub mod data;
pub mod dfs;
pub mod engine;
pub mod graph;
pub mod heap;
pub mod memory;
pub mod ordinal;

#[cfg(feature = "python")]
mod python;
