//! miniai (`miniai`) — zero-dependency Rust inference engine.

#![allow(
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::excessive_precision
)]

pub mod arena;
pub mod arch;
pub mod env;
pub mod error;
pub mod format;
pub mod generation;
pub mod kernels;
pub mod log;
pub mod mmap;
pub mod model;
pub mod model_file;
pub mod models;
pub mod processing;
pub mod tensor;
pub mod threadpool;
