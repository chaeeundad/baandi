//! Native KKR-CPA Week-1 feasibility spike (Issue #221).
//!
//! Independently derived from published KKR and single-site CPA theory
//! (Korringa 1947, Kohn-Rostoker 1954, Soven 1967, Györffy 1972, Gonis & Butler).
//! Fixed-potential, nonmagnetic bulk feasibility spike only — not a release claim.

pub mod conventions;
pub mod cpa;
pub mod cpa_electrostatics;
pub mod cubic_oh;
pub mod dirac_core;
pub mod scalar_rel;
pub mod scattering;
pub mod scf_contract;
pub mod scf_control;
pub mod scf_physics;
pub mod structure;
pub mod tau_dos;
pub mod vwn;
pub mod w2_contract;

pub use conventions::{
    ComplexEnergy, HA_PER_RY, KkrConventions, KkrError, RY_PER_HA, SingleSiteScatterer,
    SiteTMatrix, SpinNormalization, TauIntegrator, complex_ry_to_ha, dos_per_ha_to_per_ry,
    ha_to_ry, index_to_lm, lm_index, lmmax_for, ry_to_ha,
};
