//! dft-negf: native two-terminal coherent transport (issue #222, Phases 1, 2a & 2b).
//!
//! `greens` holds physics-agnostic Green-function numerics (retarded energy,
//! checked resolvent, broadening, surface decimation) written so that other
//! Green-function methods can reuse them; `two_terminal` holds the Caroli
//! transmission of a fixed tight-binding device; `principal_layer` converts
//! real-space `H(R)` models into exact nearest-neighbor principal layers and
//! drives `k_perp`-averaged zero-bias bulk transmission; `device_junction`
//! aligns and verifies separate-supercell two-terminal devices against bulk
//! leads (single scalar alignment, outer `H00`/`H01` matching, wrap-around
//! isolation). No I/O, serde or logging here.

pub mod device_junction;
pub mod greens;
pub mod principal_layer;
pub mod two_terminal;
