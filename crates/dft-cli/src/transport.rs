//! `baandi transport` (Transport T1, ADR 0073): 3D bulk linearized Boltzmann
//! electronic transport in the constant relaxation time approximation (CRTA)
//! from verified serial NC pure-PW NSCF eigenstates on a uniform full-BZ k-mesh.
//!
//! Outputs:
//! - `transport.csv`: 3x3 tensors `sigma/tau` (S/(m*s)), `S` (V/K), and
//!   `kappa_e/tau` (W/(m*K*s)) per `(T, mu)` point, with documented metadata
//!   header and explicit `reason` instead of numbers when unavailable.
//! - `transport.json`: complete provenance record (mu reference, units, k-mesh,
//!   band count, UPF/input hashes, NSCF residuals, Onsager moments in a.u., SI
//!   tensors, diagnostics).
//! - `results.json`: copy of `transport.json`.

use crate::bands::{Context, err, ev};
use dft_cli::run::{RunError, sha256};
use dft_engine::{
    parallel::SharedComm,
    refscf::nscf::BandSolver,
    refstart::StartInput,
    transport::{
        DEFAULT_TRICUBIC_SUBDIVISIONS, MuReference, TransportOptions, TransportPointOutcome,
        TransportQuadrature, transport,
    },
};
use dft_geometry::kpoints::monkhorst_pack;
use dft_units::HARTREE_IN_EV;
use serde_json::{Value, json};
use std::{
    fmt::Write as _,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

mod wannier;

const OUTPUTS: [&str; 4] = [
    "transport.csv",
    "transport.json",
    "results.json",
    "transport_run_status.json",
];

fn next_run_id(t2: bool) -> String {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0u128, |d| d.as_nanos());
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let prefix = if t2 { "t2" } else { "t1" };
    format!("{prefix}-{nanos:016x}-{pid:08x}-{seq:04x}")
}

/// CLI overrides for `baandi transport`.
#[derive(Clone, Debug, Default)]
pub struct CliOverrides {
    pub temperatures_k: Vec<f64>,
    pub mu_ev: Vec<f64>,
    pub mu_reference: Option<String>,
    /// Optional path to write per-k NSCF eigenvalues and velocities as JSON
    /// (for independent external comparisons such as BoltzTraP2).
    pub export_bands: Option<std::path::PathBuf>,
    /// Optional quadrature override, including explicitly configured wannier_subspace, "tricubic_hermite" (default) or "direct" (diagnostic only).
    pub quadrature: Option<String>,
    /// Optional per-axis subgrid subdivisions for `tricubic_hermite` (default 12).
    pub subgrid: Option<usize>,
}

fn quadrature_provenance(
    quadrature_name: &str,
    subgrid: Option<usize>,
) -> Option<TransportQuadrature> {
    match quadrature_name {
        "direct" => Some(TransportQuadrature::Direct),
        "tricubic_hermite" => Some(TransportQuadrature::TricubicHermite {
            subdivisions: subgrid.unwrap_or(DEFAULT_TRICUBIC_SUBDIVISIONS),
        }),
        _ => None,
    }
}

fn mat3_json(m: &[[f64; 3]; 3]) -> Value {
    json!([
        [m[0][0], m[0][1], m[0][2]],
        [m[1][0], m[1][1], m[1][2]],
        [m[2][0], m[2][1], m[2][2]],
    ])
}

fn write_mat3_csv(out: &mut String, m: &[[f64; 3]; 3]) {
    for row in m {
        for &v in row {
            write!(out, ",{v:.16e}").unwrap();
        }
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_owned()
    }
}

pub fn execute(
    input: &Path,
    output: Option<&Path>,
    overrides: &CliOverrides,
) -> Result<(), RunError> {
    if SharedComm::active().is_some_and(|c| dft_mpi::Collective::size(&c) > 1) {
        return Err(err(
            1,
            "transport T1 supports serial execution only (MPI ranks > 1 is out of scope)",
        ));
    }
    let ctx = Context::load_finite(
        input,
        output,
        dft_cli::driver_select::Command::Bands,
        &OUTPUTS,
    )?;

    // Validate `--export-bands` destination BEFORE any SCF work or file writes,
    // refusing symlinks, hardlinks, input-file overwrites (TOML + read UPFs),
    // and collisions with `OUTPUTS` (`transport.csv`, `transport.json`,
    // `results.json`, `transport_run_status.json`).
    if let Some(export_path) = &overrides.export_bands {
        ctx.check_extra_output(export_path, &OUTPUTS)?;
    }

    let default_section = dft_cli::config::Transport::default();
    let section = ctx.config.transport.as_ref().unwrap_or(&default_section);
    let effective_temperatures_k = if !overrides.temperatures_k.is_empty() {
        overrides.temperatures_k.clone()
    } else {
        section
            .temperatures_k
            .clone()
            .unwrap_or_else(|| vec![300.0])
    };
    let effective_mu_ev = if !overrides.mu_ev.is_empty() {
        overrides.mu_ev.clone()
    } else {
        section.mu_ev.clone().unwrap_or_else(|| vec![0.0])
    };
    let effective_mu_ref_name = overrides
        .mu_reference
        .as_deref()
        .or(section.mu_reference.as_deref())
        .unwrap_or("fermi")
        .to_owned();
    let effective_solver_name = section
        .band_solver
        .as_deref()
        .or_else(|| {
            ctx.config
                .nscf
                .as_ref()
                .and_then(|n| n.band_solver.as_deref())
        })
        .unwrap_or("dense")
        .to_owned();
    let effective_quadrature_name = overrides
        .quadrature
        .as_deref()
        .or(section.quadrature.as_deref())
        .unwrap_or("tricubic_hermite")
        .to_owned();
    let requested_subgrid = overrides.subgrid.or(section.subgrid);
    let effective_applied_subgrid = if effective_quadrature_name == "tricubic_hermite" {
        Some(requested_subgrid.unwrap_or(DEFAULT_TRICUBIC_SUBDIVISIONS))
    } else {
        requested_subgrid
    };
    let prov_quad = quadrature_provenance(&effective_quadrature_name, requested_subgrid);
    let mut applied_options = json!({
        "temperatures_k": effective_temperatures_k,
        "mu_ev": effective_mu_ev,
        "mu_reference": effective_mu_ref_name,
        "quadrature": effective_quadrature_name,
        "subgrid": effective_applied_subgrid,
        "k_mesh": section
            .k_mesh
            .or_else(|| ctx.config.nscf.as_ref().and_then(|n| n.k_mesh))
            .or(ctx.config.basis.kgrid),
        "k_shift": section.k_shift.unwrap_or([0.0, 0.0, 0.0]),
        "bands": section
            .bands
            .or_else(|| ctx.config.nscf.as_ref().map(|n| n.bands)),
        "band_solver": effective_solver_name,
        "eigen_tolerance_ha": section
            .eigen_tolerance_ha
            .or_else(|| ctx.config.nscf.as_ref().and_then(|n| n.eigen_tolerance_ha))
            .unwrap_or(TransportOptions::default().eigen_tolerance_ha),
        "degeneracy_tolerance_ha": section
            .degeneracy_tolerance_ha
            .unwrap_or(TransportOptions::default().degeneracy_tolerance_ha),
        "thermal_window_kt": section
            .thermal_window_kt
            .unwrap_or(TransportOptions::default().thermal_window_kt),
        "singular_rcond": section
            .singular_rcond
            .unwrap_or(TransportOptions::default().singular_rcond),
        "export_bands": overrides
            .export_bands
            .as_ref()
            .map(|p| p.display().to_string()),
        "local_mesh": ctx.options.local_mesh.name(),
        "radial_even_rule": ctx.options.radial_even_rule.name(),
    });

    let t2 = effective_quadrature_name == "wannier_subspace";
    let run_id = next_run_id(t2);
    if t2 {
        applied_options["hr"] = json!(section.hr);
        for key in ["bands", "band_solver", "eigen_tolerance_ha"] {
            applied_options[key] = Value::Null;
        }
    }
    let run_outcome = execute_validated(
        &ctx,
        overrides,
        &run_id,
        &applied_options,
        effective_temperatures_k,
        effective_mu_ev,
        &effective_mu_ref_name,
        &effective_solver_name,
        &effective_quadrature_name,
        requested_subgrid,
    );
    match run_outcome {
        Ok(()) => {
            let status_doc = json!({
                "schema_version": 1,
                "kind": "baandi_transport_run_status_v1",
                "run_id": run_id,
                "status": "completed",
                "exit_code": 0,
                "error": Value::Null,
                "input_sha256": ctx.input_hash,
                "quadrature_qualification": if t2 {Some("wannier_subspace_mgo_o2p")} else {prov_quad.map(TransportQuadrature::qualification_label)},
                "qualified_scope": if t2 {Some(wannier::SCOPE)} else {prov_quad.map(TransportQuadrature::qualified_scope)},
                "diagnostic_only": if t2 {Some(false)} else {prov_quad.map(TransportQuadrature::is_diagnostic_only)},
                "applied_options": applied_options,
                "output_files": ["transport.csv", "transport.json", "results.json"],
            });
            ctx.json("transport_run_status.json", &status_doc)?;
            Ok(())
        }
        Err(run_err) => {
            // Never delete or overwrite prior successful transport outputs on
            // failure; record the failed run receipt so consumers distinguish
            // stale files in a reused directory by (run_id, applied_options, status).
            let status_doc = json!({
                "schema_version": 1,
                "kind": "baandi_transport_run_status_v1",
                "run_id": run_id,
                "status": "failed",
                "exit_code": run_err.code,
                "error": run_err.cause,
                "input_sha256": ctx.input_hash,
                "quadrature_qualification": if t2 {Some("wannier_subspace_mgo_o2p")} else {prov_quad.map(TransportQuadrature::qualification_label)},
                "qualified_scope": if t2 {Some(wannier::SCOPE)} else {prov_quad.map(TransportQuadrature::qualified_scope)},
                "diagnostic_only": if t2 {Some(false)} else {prov_quad.map(TransportQuadrature::is_diagnostic_only)},
                "applied_options": applied_options,
                "previous_results_preserved": true,
            });
            let _ = ctx.json("transport_run_status.json", &status_doc);
            Err(run_err)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn execute_validated(
    ctx: &Context,
    overrides: &CliOverrides,
    run_id: &str,
    applied_options: &Value,
    temperatures_k: Vec<f64>,
    mu_offsets_ev: Vec<f64>,
    mu_ref_name: &str,
    solver_name: &str,
    quadrature_name: &str,
    subgrid: Option<usize>,
) -> Result<(), RunError> {
    // Fail-closed T1 scope guards at the CLI boundary (all before SCF).
    if !ctx.selection.reference() {
        return Err(err(1, "transport requires the reference driver"));
    }
    if ctx.config.collinear() {
        return Err(err(
            1,
            "transport T1 supports non-magnetic (spin-unpolarized) calculations only",
        ));
    }
    if ctx
        .potentials
        .iter()
        .any(|(_, p)| p.class() != dft_upf::PseudopotentialClass::NormConserving)
    {
        return Err(err(
            1,
            "transport T1 supports norm-conserving (NC) pseudopotentials only (USPP/PAW out of scope)",
        ));
    }
    if ctx.config.mixed_basis.is_some() {
        return Err(err(
            1,
            "transport T1 supports pure plane-wave calculations only ([mixed_basis] out of scope)",
        ));
    }
    if ctx.config.solvation.is_some() {
        return Err(err(
            1,
            "transport T1 does not support [solvation] (bulk pure-PW only)",
        ));
    }
    if ctx.config.embedding.is_some() {
        return Err(err(
            1,
            "transport T1 does not support [embedding] (bulk pure-PW only)",
        ));
    }
    if ctx.config.hubbard.is_some() {
        return Err(err(
            1,
            "transport T1 does not support [hubbard] (DFT+U out of scope)",
        ));
    }
    if ctx.options.local_mesh != dft_engine::LocalMesh::Baandi {
        return Err(err(
            1,
            format!(
                "transport T1 supports default pseudo.local_mesh = \"baandi\" only (got {:?}; unverified radial integration rules are rejected fail-closed)",
                ctx.options.local_mesh.name()
            ),
        ));
    }
    if ctx.options.radial_even_rule != dft_engine::RadialEvenRule::Simpson3_8 {
        return Err(err(
            1,
            format!(
                "transport T1 supports default pseudo.radial_even_rule = \"simpson_3_8\" only (got {:?}; nonlocal velocity uses default radial quadrature)",
                ctx.options.radial_even_rule.name()
            ),
        ));
    }
    if ctx
        .config
        .fixed_chemical_potential_ha()
        .map_err(|e| err(1, e))?
        .is_some()
    {
        return Err(err(
            1,
            "transport T1 does not support fixed-mu grand-canonical SCF",
        ));
    }

    let default_section = dft_cli::config::Transport::default();
    let section = ctx.config.transport.as_ref().unwrap_or(&default_section);

    if quadrature_name == "wannier_subspace" {
        section.validate_wannier().map_err(|e| err(1, e))?;
        dft_cli::config::Transport::validate_wannier_points(
            &temperatures_k,
            &mu_offsets_ev,
            mu_ref_name,
        )
        .map_err(|e| err(1, e))?;
        if overrides.export_bands.is_some() || subgrid.is_some() {
            return Err(err(
                1,
                "wannier_subspace does not accept subgrid or band export",
            ));
        }
        return wannier::execute(
            ctx,
            run_id,
            applied_options,
            &mu_offsets_ev,
            section
                .hr
                .as_deref()
                .ok_or_else(|| err(1, "missing transport.hr"))?,
        );
    }
    if section.hr.is_some() {
        return Err(err(1, "cannot override transport.hr with a T1 quadrature"));
    }

    // Reject band-plot k-paths or explicit non-uniform k-lists when no explicit
    // uniform full-BZ mesh is specified.
    if ctx.config.bands.is_some() && section.k_mesh.is_none() {
        return Err(err(
            1,
            "transport rejects band-plot [bands] k-paths; specify a uniform full-BZ [transport] k_mesh = [nx, ny, nz]",
        ));
    }
    let k_mesh = if let Some(m) = section.k_mesh {
        m
    } else if let Some(m) = ctx.config.nscf.as_ref().and_then(|n| n.k_mesh) {
        m
    } else if let Some(m) = ctx.config.basis.kgrid {
        m
    } else {
        return Err(err(
            1,
            "transport requires a uniform full-BZ k_mesh (set [transport] k_mesh = [nx, ny, nz]); explicit k-point lists and k-paths are rejected",
        ));
    };
    let k_shift = section.k_shift.unwrap_or([0.0, 0.0, 0.0]);
    let points = monkhorst_pack(k_mesh, k_shift).map_err(|e| {
        err(
            1,
            format!("transport k_mesh={k_mesh:?}, k_shift={k_shift:?}: {e}"),
        )
    })?;

    if temperatures_k.is_empty() || temperatures_k.iter().any(|t| !t.is_finite() || *t <= 0.0) {
        return Err(err(
            1,
            "transport: temperatures_k must be non-empty, finite, and strictly positive (K)",
        ));
    }
    if mu_offsets_ev.is_empty() || mu_offsets_ev.iter().any(|m| !m.is_finite()) {
        return Err(err(
            1,
            "transport: mu_offsets_ev must be non-empty and finite (eV)",
        ));
    }
    let mu_reference = MuReference::parse(mu_ref_name).ok_or_else(|| {
        err(
            1,
            format!(
                "transport.mu_reference = {mu_ref_name:?}: use \"fermi\", \"absolute\", or \"vbm\""
            ),
        )
    })?;

    let solver = BandSolver::parse(solver_name).ok_or_else(|| {
        err(
            1,
            format!("transport.band_solver = {solver_name:?}: use dense, davidson, or chebyshev"),
        )
    })?;
    let quadrature = match quadrature_name {
        "direct" => {
            if subgrid.is_some() {
                return Err(err(
                    1,
                    "transport: subgrid is only supported with quadrature = \"tricubic_hermite\"",
                ));
            }
            TransportQuadrature::Direct
        }
        "tricubic_hermite" => {
            let sub = subgrid.unwrap_or(DEFAULT_TRICUBIC_SUBDIVISIONS);
            if sub == 0 {
                return Err(err(
                    1,
                    "transport: subgrid must be >= 1 for quadrature = \"tricubic_hermite\"",
                ));
            }
            if k_mesh.iter().any(|&n| n < 2) {
                return Err(err(
                    1,
                    format!(
                        "transport: quadrature = \"tricubic_hermite\" requires k_mesh dimensions >= 2 (got {k_mesh:?}); use explicit quadrature = \"direct\" only for diagnostic/same-grid checks"
                    ),
                ));
            }
            TransportQuadrature::TricubicHermite { subdivisions: sub }
        }
        other => {
            return Err(err(
                1,
                format!("transport.quadrature = {other:?}: use \"tricubic_hermite\" or \"direct\""),
            ));
        }
    };

    let defaults = TransportOptions::default();
    let eigen_tolerance_ha = section
        .eigen_tolerance_ha
        .or_else(|| ctx.config.nscf.as_ref().and_then(|n| n.eigen_tolerance_ha))
        .unwrap_or(defaults.eigen_tolerance_ha);
    let degeneracy_tolerance_ha = section
        .degeneracy_tolerance_ha
        .unwrap_or(defaults.degeneracy_tolerance_ha);
    let thermal_window_kt = section
        .thermal_window_kt
        .unwrap_or(defaults.thermal_window_kt);
    let singular_rcond = section.singular_rcond.unwrap_or(defaults.singular_rcond);
    if !eigen_tolerance_ha.is_finite() || eigen_tolerance_ha <= 0.0 {
        return Err(err(
            1,
            "transport: eigen_tolerance_ha must be finite and positive",
        ));
    }
    if !degeneracy_tolerance_ha.is_finite() || degeneracy_tolerance_ha < 0.0 {
        return Err(err(
            1,
            "transport: degeneracy_tolerance_ha must be finite and non-negative",
        ));
    }
    if !thermal_window_kt.is_finite() || thermal_window_kt <= 0.0 {
        return Err(err(
            1,
            "transport: thermal_window_kt must be finite and positive",
        ));
    }
    if !singular_rcond.is_finite() || singular_rcond <= 0.0 || singular_rcond >= 1.0 {
        return Err(err(
            1,
            "transport: singular_rcond must lie strictly in (0, 1)",
        ));
    }
    let options = TransportOptions {
        bands: section
            .bands
            .or_else(|| ctx.config.nscf.as_ref().map(|n| n.bands)),
        solver,
        eigen_tolerance_ha,
        expected_k_mesh: Some(k_mesh),
        expected_k_shift: Some(k_shift),
        temperatures_k,
        mu_offsets_ev,
        mu_reference,
        degeneracy_tolerance_ha,
        thermal_window_kt,
        singular_rcond,
        thermal_activity_rel_tol: defaults.thermal_activity_rel_tol,
        quadrature,
    };

    let scf = ctx.scf()?;
    let density_bytes: Vec<u8> = scf
        .density
        .iter()
        .flat_map(|s| s.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        .collect();
    let density_sha = sha256(&density_bytes);

    println!(
        "transport (CRTA T1): uniform full-BZ mesh {:?} (shift {:?}, {} k points), solver {}, \
         eigen_tol {:.2e} Ha, {} T x {} mu points (mu_reference={}, quadrature={}, subgrid={:?}, qualification={})",
        k_mesh,
        k_shift,
        points.len(),
        solver.name(),
        options.eigen_tolerance_ha,
        options.temperatures_k.len(),
        options.mu_offsets_ev.len(),
        mu_reference.name(),
        options.quadrature.name(),
        options.quadrature.subdivisions(),
        options.quadrature.qualification_label()
    );
    if options.quadrature.is_diagnostic_only() {
        eprintln!(
            "warning: transport quadrature=\"direct\" is diagnostic/unconverged for 300 K bulk \
             real-material transport and is NOT supported production accuracy; use default \
             quadrature=\"tricubic_hermite\" for the tested fixed-mu Na/n-type MgO route"
        );
    }

    let potentials: Vec<_> = ctx
        .potentials
        .iter()
        .map(|(label, potential)| dft_engine::SpeciesPotential { label, potential })
        .collect();
    let result = transport(
        StartInput {
            cell: &ctx.cell,
            atoms: &ctx.atoms,
            potentials: &potentials,
            options: &ctx.options,
        },
        &scf.density,
        &points,
        options,
    )
    .map_err(|e| err(4, e))?;

    // If any requested point encountered transport-significant (near-)degeneracy
    // or failed continuous Bernstein crossing certification, abort fail-closed
    // with a full diagnostic rather than silently emitting single-band values.
    if let Some(reason) = result.points.iter().find_map(|p| match &p.outcome {
        TransportPointOutcome::DegenerateStates { reason, .. }
        | TransportPointOutcome::UncertifiedBandCrossing { reason, .. } => Some(reason.as_str()),
        _ => None,
    }) {
        return Err(err(4, reason));
    }

    // Optional band/velocity dump for independent verification (e.g. BoltzTraP2).
    if let Some(export_path) = &overrides.export_bands {
        // Re-verify path safety right before writing in case of external changes.
        ctx.check_extra_output(export_path, &OUTPUTS)?;
        if let Some(parent) = export_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let band_export = json!({
            "kind": "baandi_transport_bands_v1",
            "run_id": run_id,
            "k_mesh": result.k_mesh,
            "k_shift": k_shift,
            "bands": result.bands,
            "electrons": result.electrons,
            "cell_volume_bohr3": result.cell_volume_bohr3,
            "lattice_columns_bohr": ctx.cell.lattice_columns_bohr(),
            "atoms": ctx.atoms.iter().map(|a| json!({"species": a.species, "fractional": a.fractional_position})).collect::<Vec<_>>(),
            "max_residual_hartree": result.max_residual_ha,
            "kpoints": result.k_band_data.iter().map(|kd| json!({
                "fractional": kd.fractional,
                "weight": kd.weight,
                "eigenvalues_ha": kd.eigenvalues_ha,
                "velocities_au": kd.velocities_au,
            })).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&band_export).map_err(|e| err(5, e))?;
        std::fs::write(export_path, format!("{text}\n"))?;
    }

    // Format UPF hashes for CSV header provenance.
    let upf_summary = ctx
        .pp_metadata
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|p| {
                    format!(
                        "{}:{}",
                        p["species"].as_str().unwrap_or("?"),
                        p["sha256"].as_str().unwrap_or("?")
                    )
                })
                .collect::<Vec<_>>()
                .join(";")
        })
        .unwrap_or_default();

    let mut csv = String::new();
    writeln!(
        csv,
        "# baandi transport (T1 CRTA): linearized Boltzmann electronic transport in the constant relaxation time approximation"
    )
    .unwrap();
    writeln!(
        csv,
        "# approximation: CRTA only; tau is NOT assumed; conductivity tensors are strictly sigma/tau [S/(m*s)] and kappa_e/tau [W/(m*K*s)]; Seebeck S [V/K]"
    )
    .unwrap();
    writeln!(
        csv,
        "# sign_convention: e > 0, open-circuit E = S grad(T), S = -(1/(e T)) L_0^-1 L_1 (solved via Cholesky L_0 X = L_1)"
    )
    .unwrap();
    writeln!(
        csv,
        "# mu_reference: {} ({})",
        result.mu_reference.name(),
        result.mu_reference.description()
    )
    .unwrap();
    writeln!(
        csv,
        "# k_mesh: {:?}, k_shift: {:?}, k_points: {}, k_weight_sum: {:.16}, quadrature: {}, subgrid: {:?}, quadrature_qualification: {}, diagnostic_only: {}, sampling: uniform full-BZ mesh (no symmetry reduction)",
        result.k_mesh,
        k_shift,
        result.k_points,
        result.k_weight_sum,
        result.quadrature.name(),
        result.quadrature.subdivisions(),
        result.quadrature.qualification_label(),
        result.quadrature.is_diagnostic_only()
    )
    .unwrap();
    writeln!(
        csv,
        "# qualified_scope: {}",
        result.quadrature.qualified_scope()
    )
    .unwrap();
    writeln!(
        csv,
        "# bands: {}, band_solver: {}, max_nscf_residual_ha: {:.6e}, rms_nscf_residual_ha: {:.6e}",
        result.bands,
        result.solver.name(),
        result.max_residual_ha,
        result.rms_residual_ha
    )
    .unwrap();
    writeln!(csv, "# run_id: {run_id}").unwrap();
    writeln!(
        csv,
        "# input_sha256: {}, upf_sha256: {}, scf_density_sha256: {}",
        ctx.input_hash, upf_summary, density_sha
    )
    .unwrap();
    write_header(&mut csv);
    let mut json_points = Vec::with_capacity(result.points.len());
    let mut ok_count = 0usize;
    let mut unavailable_count = 0usize;

    for pt in &result.points {
        match &pt.outcome {
            TransportPointOutcome::Ok(t) => {
                ok_count += 1;
                write!(
                    csv,
                    "{:.12e},{:.12e},{:.12e},{:.12e},ok,",
                    pt.temperature_k, pt.mu_relative_ev, pt.mu_absolute_ev, pt.reference_energy_ev
                )
                .unwrap();
                write_mat3_csv(&mut csv, &t.sigma_over_tau_s_per_m_s);
                write_mat3_csv(&mut csv, &t.seebeck_v_per_k);
                write_mat3_csv(&mut csv, &t.kappa_e_over_tau_w_per_m_k_s);
                csv.push('\n');

                json_points.push(json!({
                    "temperature_k": pt.temperature_k,
                    "mu_relative_ev": pt.mu_relative_ev,
                    "mu_absolute_ev": pt.mu_absolute_ev,
                    "mu_absolute_hartree": pt.mu_absolute_ha,
                    "reference_energy_ev": pt.reference_energy_ev,
                    "reference_energy_hartree": pt.reference_energy_ha,
                    "status": "ok",
                    "reason": Value::Null,
                    "electron_count": t.electron_count,
                    "min_top_headroom_kt": t.min_top_headroom_kt,
                    "sigma_over_tau_s_per_m_s": mat3_json(&t.sigma_over_tau_s_per_m_s),
                    "seebeck_v_per_k": mat3_json(&t.seebeck_v_per_k),
                    "kappa_e_over_tau_w_per_m_k_s": mat3_json(&t.kappa_e_over_tau_w_per_m_k_s),
                    "moments_au": {
                        "l0": mat3_json(&t.moments_au.l0),
                        "l1": mat3_json(&t.moments_au.l1),
                        "l2": mat3_json(&t.moments_au.l2),
                    },
                    "diagnostics": {
                        "l0_min_eigenvalue_au": t.l0_min_eigenvalue_au,
                        "l0_max_eigenvalue_au": t.l0_max_eigenvalue_au,
                        "l0_condition_number": t.l0_condition_number,
                        "l0_solve_rel_residual": t.l0_solve_rel_residual,
                        "schur_max_asymmetry_au": t.schur_max_asymmetry_au,
                        "schur_min_eigenvalue_au": t.schur_min_eigenvalue_au,
                    },
                }));
            }
            TransportPointOutcome::InsufficientBands { info, reason } => {
                unavailable_count += 1;
                writeln!(
                    csv,
                    "{:.12e},{:.12e},{:.12e},{:.12e},insufficient_bands,{}{}",
                    pt.temperature_k,
                    pt.mu_relative_ev,
                    pt.mu_absolute_ev,
                    pt.reference_energy_ev,
                    csv_escape(reason),
                    ",".repeat(27)
                )
                .unwrap();
                println!("transport unavailable (insufficient_bands): {reason}");
                json_points.push(json!({
                    "temperature_k": pt.temperature_k,
                    "mu_relative_ev": pt.mu_relative_ev,
                    "mu_absolute_ev": pt.mu_absolute_ev,
                    "mu_absolute_hartree": pt.mu_absolute_ha,
                    "reference_energy_ev": pt.reference_energy_ev,
                    "reference_energy_hartree": pt.reference_energy_ha,
                    "status": "insufficient_bands",
                    "reason": reason,
                    "sigma_over_tau_s_per_m_s": Value::Null,
                    "seebeck_v_per_k": Value::Null,
                    "kappa_e_over_tau_w_per_m_k_s": Value::Null,
                    "diagnostics": {
                        "k_index": info.k_index,
                        "k_fractional": info.k_fractional,
                        "top_energy_hartree": info.top_energy_ha,
                        "top_energy_ev": info.top_energy_ha * HARTREE_IN_EV,
                        "required_energy_hartree": info.required_energy_ha,
                        "required_energy_ev": info.required_energy_ha * HARTREE_IN_EV,
                        "headroom_kt": info.headroom_kt,
                        "required_window_kt": info.required_window_kt,
                    },
                }));
            }
            TransportPointOutcome::UncertifiedTopBandHeadroom { info, reason } => {
                unavailable_count += 1;
                writeln!(
                    csv,
                    "{:.12e},{:.12e},{:.12e},{:.12e},uncertified_top_band_headroom,{}{}",
                    pt.temperature_k,
                    pt.mu_relative_ev,
                    pt.mu_absolute_ev,
                    pt.reference_energy_ev,
                    csv_escape(reason),
                    ",".repeat(27)
                )
                .unwrap();
                println!("transport unavailable (uncertified_top_band_headroom): {reason}");
                json_points.push(json!({
                    "temperature_k": pt.temperature_k,
                    "mu_relative_ev": pt.mu_relative_ev,
                    "mu_absolute_ev": pt.mu_absolute_ev,
                    "mu_absolute_hartree": pt.mu_absolute_ha,
                    "reference_energy_ev": pt.reference_energy_ev,
                    "reference_energy_hartree": pt.reference_energy_ha,
                    "status": "uncertified_top_band_headroom",
                    "reason": reason,
                    "sigma_over_tau_s_per_m_s": Value::Null,
                    "seebeck_v_per_k": Value::Null,
                    "kappa_e_over_tau_w_per_m_k_s": Value::Null,
                    "diagnostics": {
                        "k_index": info.k_index,
                        "k_fractional": info.k_fractional,
                        "min_top_lower_bound_hartree": info.min_top_lower_bound_ha,
                        "min_top_lower_bound_ev": info.min_top_lower_bound_ha * HARTREE_IN_EV,
                        "min_top_upper_bound_hartree": info.min_top_upper_bound_ha,
                        "min_top_upper_bound_ev": info.min_top_upper_bound_ha * HARTREE_IN_EV,
                        "required_energy_hartree": info.required_energy_ha,
                        "required_energy_ev": info.required_energy_ha * HARTREE_IN_EV,
                        "required_window_kt": info.required_window_kt,
                        "boxes_evaluated": info.boxes_evaluated,
                        "max_depth_reached": info.max_depth_reached,
                    },
                }));
            }
            TransportPointOutcome::SingularL0 { info, reason } => {
                unavailable_count += 1;
                writeln!(
                    csv,
                    "{:.12e},{:.12e},{:.12e},{:.12e},singular_l0,{}{}",
                    pt.temperature_k,
                    pt.mu_relative_ev,
                    pt.mu_absolute_ev,
                    pt.reference_energy_ev,
                    csv_escape(reason),
                    ",".repeat(27)
                )
                .unwrap();
                println!("transport unavailable (singular_l0): {reason}");
                json_points.push(json!({
                    "temperature_k": pt.temperature_k,
                    "mu_relative_ev": pt.mu_relative_ev,
                    "mu_absolute_ev": pt.mu_absolute_ev,
                    "mu_absolute_hartree": pt.mu_absolute_ha,
                    "reference_energy_ev": pt.reference_energy_ev,
                    "reference_energy_hartree": pt.reference_energy_ha,
                    "status": "singular_l0",
                    "reason": reason,
                    "sigma_over_tau_s_per_m_s": Value::Null,
                    "seebeck_v_per_k": Value::Null,
                    "kappa_e_over_tau_w_per_m_k_s": Value::Null,
                    "diagnostics": {
                        "l0_min_eigenvalue_au": info.l0_min_eigenvalue_au,
                        "l0_max_eigenvalue_au": info.l0_max_eigenvalue_au,
                        "rcond": info.rcond,
                        "required_rcond": info.required_rcond,
                    },
                }));
            }
            TransportPointOutcome::DegenerateStates { .. }
            | TransportPointOutcome::UncertifiedBandCrossing { .. } => {
                unreachable!("aborted above")
            }
        }
    }

    let mut meta = json!({
        "schema_version": 1,
        "kind": "baandi_transport_crta_t1",
        "run_id": run_id,
        "run_status": "completed",
        "applied_options": applied_options,
        "code": "rust-dft",
        "code_version": env!("CARGO_PKG_VERSION"),
        "title": ctx.config.system.name,
        "input_sha256": ctx.input_hash,
        "pseudopotentials": ctx.pp_metadata,
        "scf_density_sha256": density_sha,
        "scf_energy_hartree": scf.energy,
        "scf_iterations": scf.iterations,
        "scf_path": scf.path,
        "functional": ctx.options.functional.name(),
        "cutoff_hartree": ctx.options.cutoff_hartree,
        "threads": ctx.options.threads,
        "ranks": 1,
        "theory": {
            "approximation": "linearized Boltzmann transport in the constant relaxation time approximation (CRTA)",
            "relaxation_time_tau": "not assumed; conductivity is reported strictly as sigma/tau and kappa_e/tau",
            "spin_factor": 2,
            "spin_polarized": false,
            "formula_moments": "L_m = (2 / Omega) sum_{k, n} w_k (v_nk outer v_nk) (e_nk - mu)^m (-df/de)",
            "sign_convention": "e > 0, open-circuit E = S grad(T); sigma/tau = e^2 L_0; L_0 X = L_1 -> S = -X/(e T); kappa_e/tau = (2/(Omega T)) sum w (-df/de) r outer r, r = (e-mu)v - X^T v (mathematically equal to (L_2 - L_1 X)/T)",
            "velocity_operator": "dft_response::velocity (kinetic k+G plus NC nonlocal commutator i[V_NL, r] via projector_k_gradient); non-degenerate diagonal elements only",
        },
        "mu_reference": {
            "mode": result.mu_reference.name(),
            "quadrature": result.quadrature.name(),
            "description": result.mu_reference.description(),
        },
        "units": {
            "temperature_k": "K",
            "mu_relative_ev": "eV",
            "mu_absolute_ev": "eV",
            "mu_absolute_hartree": "Ha",
            "reference_energy_ev": "eV",
            "reference_energy_hartree": "Ha",
            "sigma_over_tau_s_per_m_s": "S/(m*s)",
            "seebeck_v_per_k": "V/K",
            "kappa_e_over_tau_w_per_m_k_s": "W/(m*K*s)",
            "moments_au_l0": "Bohr^-1 Ha",
            "moments_au_l1": "Bohr^-1 Ha^2",
            "moments_au_l2": "Bohr^-1 Ha^3",
            "hartree_to_ev": ev(1.0),
        },
        "sampling": {
            "k_mesh": result.k_mesh,
            "k_shift": k_shift,
            "k_points": result.k_points,
            "k_weight_sum": result.k_weight_sum,
            "quadrature": result.quadrature.name(),
            "subgrid": result.quadrature.subdivisions(),
            "quadrature_qualification": result.quadrature.qualification_label(),
            "qualified_scope": result.quadrature.qualified_scope(),
            "diagnostic_only": result.quadrature.is_diagnostic_only(),
            "quadrature_qualification_note": result.quadrature.qualification_note(),
            "k_sampling": "uniform full-BZ mesh, no symmetry reduction",
            "bands": result.bands,
            "electrons": result.electrons,
            "cell_volume_bohr3": result.cell_volume_bohr3,
            "lattice_columns_bohr": ctx.cell.lattice_columns_bohr(),
            "basis_size_min": result.basis_sizes.0,
            "basis_size_max": result.basis_sizes.1,
        },
        "nscf": {
            "band_solver": result.solver.name(),
            "eigen_tolerance_hartree": result.eigen_tolerance_ha,
            "max_residual_hartree": result.max_residual_ha,
            "rms_residual_hartree": result.rms_residual_ha,
        },
        "guards": {
            "degeneracy_tolerance_hartree": result.degeneracy_tolerance_ha,
            "degeneracy_guard": "fail_closed_nodal_and_subgrid_active_window",
            "thermal_window_kt": result.thermal_window_kt,
            "singular_rcond": result.singular_rcond,
            "max_velocity_imag_diag_au": result.max_velocity_imag_diag_au,
            "local_mesh": ctx.options.local_mesh.name(),
            "radial_even_rule": ctx.options.radial_even_rule.name(),
        },
        "limitations": "Transport T1 scope: 3D bulk, non-magnetic, NC pseudopotentials, pure PW, serial only, uniform full-BZ k-mesh, CRTA only (no tau prediction, no e-ph scattering, no NEGF). Default quadrature=\"tricubic_hermite\" (subgrid=12) is the qualified route for tested fixed-mu bulk bcc Na and n-type rocksalt MgO only (not general all-material production; independent replay sign-off pending). Opt-in quadrature=\"direct\" is diagnostic/unconverged for 300 K bulk real-material transport (formula/same-grid reference only; NOT supported production accuracy). p-type MgO / thermally active degenerate states (nodal and subgrid crossings), wide-gap automatic mu_reference=\"fermi\" plateaus (use \"vbm\" or \"absolute\"), and unverified radial integration rules (pseudo.local_mesh != \"baandi\", pseudo.radial_even_rule != \"simpson_3_8\", compat.mode = \"reference\") are rejected fail-closed.",
        "points": json_points,
    });
    ctx.selection.record(&mut meta);

    ctx.write("transport.csv", &csv)?;
    ctx.json("transport.json", &meta)?;
    ctx.json("results.json", &meta)?;

    println!(
        "transport done: {} ok, {} unavailable, max NSCF residual {:.3e} Ha; outputs in {}",
        ok_count,
        unavailable_count,
        result.max_residual_ha,
        ctx.out.display()
    );
    Ok(())
}

fn write_header(csv: &mut String) {
    writeln!(
        csv,
        "temperature_k,mu_relative_ev,mu_absolute_ev,reference_energy_ev,status,reason,\
         sigma_over_tau_xx,sigma_over_tau_xy,sigma_over_tau_xz,\
         sigma_over_tau_yx,sigma_over_tau_yy,sigma_over_tau_yz,\
         sigma_over_tau_zx,sigma_over_tau_zy,sigma_over_tau_zz,\
         seebeck_xx,seebeck_xy,seebeck_xz,\
         seebeck_yx,seebeck_yy,seebeck_yz,\
         seebeck_zx,seebeck_zy,seebeck_zz,\
         kappa_e_over_tau_xx,kappa_e_over_tau_xy,kappa_e_over_tau_xz,\
         kappa_e_over_tau_yx,kappa_e_over_tau_yy,kappa_e_over_tau_yz,\
         kappa_e_over_tau_zx,kappa_e_over_tau_zy,kappa_e_over_tau_zz"
    )
    .unwrap();
}
