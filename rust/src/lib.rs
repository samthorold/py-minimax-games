//! Compiled game engines for `star_realms_bot`, built by maturin as the
//! extension module `star_realms_bot._native` (docs/star-realms.md, "Compiled
//! engine"). The engines are plain Rust, tested by `cargo test`; the Python
//! boundary is behind the `python` feature, which maturin turns on.

pub mod star_realms;

#[cfg(feature = "python")]
mod python;
