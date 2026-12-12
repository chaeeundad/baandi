//! dft-negf: native two-terminal coherent transport (issue #222, Phases 1 & 2a).
//!
//! `greens` holds physics-agnostic Green-function numerics (retarded energy,
//! checked resolvent, broadening, surface decimation) written so that other
//! Green-function methods can reuse them; `two_terminal` holds the Caroli
//! transmission of a fixed tight-binding device; `principal_layer` converts
//! real-space `H(R)` models into exact nearest-neighbor principal layers and
//! drives `k_perp`-averaged zero-bias bulk transmission. No I/O, serde or
//! logging here.

pub mod greens;
pub mod principal_layer;
pub mod two_terminal;
