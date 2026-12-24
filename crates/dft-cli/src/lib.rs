//! Input parsing and plain-text P1 reports.
pub mod config;
pub mod driver_select;

use config::{Config, PreparedInput};
use std::fmt::Write;

pub fn grid_report(config: &Config, input: &PreparedInput) -> String {
    let mut text = String::new();
    writeln!(text, "System: {}", config.system.name).unwrap();
    writeln!(
        text,
        "Cell volume: {:.12} Bohr^3",
        input.cell.volume_bohr3()
    )
    .unwrap();
    writeln!(text, "Reciprocal lattice vectors (Bohr^-1):").unwrap();
    let b = input.cell.reciprocal_columns_inverse_bohr();
    for (i, ((x, y), z)) in b[0].iter().zip(&b[1]).zip(&b[2]).enumerate() {
        writeln!(text, "  b{} = [{:.12}, {:.12}, {:.12}]", i + 1, x, y, z).unwrap();
    }
    writeln!(
        text,
        "Ecut: {:.12} Ry = {:.12} Ha",
        config.basis.ecutwfc_ry,
        input.wavefunctions.cutoff().0
    )
    .unwrap();
    writeln!(
        text,
        "Plane-wave count: {}",
        input.wavefunctions.vectors().len()
    )
    .unwrap();
    writeln!(
        text,
        "Density-sphere count: {}",
        input.density.vectors().len()
    )
    .unwrap();
    let d = input.grid.dims();
    writeln!(
        text,
        "FFT dims: {} x {} x {} ({})",
        d[0],
        d[1],
        d[2],
        if input.grid.overridden() {
            "overridden"
        } else {
            "automatic"
        }
    )
    .unwrap();
    text
}

pub mod ces;
pub mod hubbard_out;
pub mod kkr;
pub mod parallel;
pub mod run;
pub mod run_config;
pub mod setup;

pub mod inspect;
/// UX1 (ADR 0053): single-entry task selection, progress stream and monitor.
pub mod monitor;
pub mod progress;
pub mod task;
pub mod telemetry;

/// Conversational multi-job UX workbench (`baandi hi`) and unified MCP bridge (Issue #146).
pub mod hi;

mod checkpoint_inspect;
pub mod checkpoint_io;
pub mod kkr_checkpoint;
pub mod kkr_deck_adapter;
pub mod kkr_jukkr_potential;
pub mod kkr_must_potential;
/// R1 `nscf_bands_v1` per-k checkpoint units (docs/checkpoint-format.md).
pub mod nscf_store;

#[cfg(test)]
#[allow(dead_code)]
#[path = "../tests/common/mod.rs"]
mod test_fixtures;

pub mod bands;
pub mod dos;
pub mod md;
pub mod negf;
pub mod negf_poisson_3d;
pub mod negf_workflow;
pub mod phonon;
pub mod relax;
pub mod workflow;
