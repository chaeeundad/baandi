//! dft-negf: native two-terminal coherent transport (issue #222, Phases 1–4D-1D).
//!
//! `greens` holds physics-agnostic Green-function numerics (retarded energy,
//! checked resolvent, broadening, surface decimation) written so that other
//! Green-function methods can reuse them; `two_terminal` holds the Caroli
//! transmission of a fixed tight-binding device; `principal_layer` converts
//! real-space `H(R)` models into exact nearest-neighbor principal layers and
//! drives `k_perp`-averaged zero-bias bulk transmission; `device_junction`
//! aligns and verifies separate-supercell two-terminal devices against bulk
//! leads (single scalar alignment, outer `H00`/`H01` matching, wrap-around
//! isolation); `landauer_iv` evaluates fixed-Hamiltonian (non-self-consistent)
//! Landauer–Büttiker finite-bias current `I(V, T_L, T_R)` and differential
//! conductance `dI/dV`; `keldysh_scf` evaluates the Keldysh nonequilibrium
//! density matrix (`rho_eq` via Ozaki poles / imaginary axis + `delta_rho_neq`)
//! and couples it to a 1D discrete open-boundary Dirichlet Poisson solver
//! (`tight_binding_poisson_negf_1d_model`). No I/O, serde or logging here.

pub mod device_junction;
pub mod greens;
pub mod keldysh_scf;
pub mod landauer_iv;
pub mod principal_layer;
pub mod two_terminal;
