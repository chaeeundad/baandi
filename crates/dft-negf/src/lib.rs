//! dft-negf: native two-terminal coherent transport (issue #222, Phase 1).
//!
//! `greens` holds physics-agnostic Green-function numerics (retarded energy,
//! checked resolvent, broadening, surface decimation) written so that other
//! Green-function methods can reuse them; `two_terminal` holds the Caroli
//! transmission of a fixed tight-binding device. No I/O, serde or logging here.

pub mod greens;
pub mod two_terminal;
