#![cfg(all(target_arch = "wasm32", target_feature = "simd128"))]

pub mod attention;
pub mod gemm;
pub mod norm_act;
