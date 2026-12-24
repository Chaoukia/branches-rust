//! Branches: Efficiently Seeking Optimal Sparse Decision Trees with AO*. The search, in Rust.
//!
//! The extension module `branches._core` (feature `python`) exposes it to the Python package in python/branches.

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
