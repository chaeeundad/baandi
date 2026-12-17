//! Execution engine for `baandi kkr`: fixed-potential pure-metal ASA DOS,
//! fixed-potential single-site CPA DOS, and pluggable `experimental_scf` backend dispatch.

use std::fs;

use dft_physics::kkr::conventions::KkrConventions;
use dft_physics::kkr::cpa::{
    AsaCpaComponent, AsaCpaDosPoint, MuffinTinCpaComponent, compute_asa_cpa_dos,
    cpa_dos_grid_muffin_tin, integrate_asa_cpa_dos_trapezoid, integrate_cpa_dos_trapezoid,
};
use dft_physics::kkr::scalar_rel::ValenceRelativityMode;
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::scf_contract::{KkrScfCheckpointStore, KkrScfError};
use dft_physics::kkr::tau_dos::{AsaDosPoint, KkrDosCalculator};

use crate::kkr_checkpoint::FileTransactionalKkrStore;

use super::config::{KkrMode, PotentialShape, PreparedKkrInput};
use super::output::{
    ConvergenceProvenance, KkrProvenance, PostScfProvenanceOverride, PotentialProvenance,
    baseline_execution_audit, format_asa_cpa_dos_csv_with_anchor, format_cpa_dos_csv,
    format_pure_asa_dos_csv, format_pure_asa_dos_csv_with_anchor, format_scf_final_state_json,
    format_scf_summary_json, sha256_hex, write_files_transactional,
};
use super::{KkrCliError, KkrRunSummary, KkrScfBackend, KkrScfExecutionRequest};

/// Execute a fully validated [`PreparedKkrInput`] and write outputs transactionally ONLY on success.
pub fn execute_prepared(
    prepared: &PreparedKkrInput,
    scf_backend: &mut dyn KkrScfBackend,
) -> Result<KkrRunSummary, KkrCliError> {
    match prepared.mode {
        KkrMode::FixedPotentialDos => {
            if prepared.components.len() == 1 {
                execute_fixed_potential_pure_metal_dos(prepared)
            } else {
                execute_fixed_potential_cpa_dos(prepared)
            }
        }
        KkrMode::ExperimentalScf => execute_experimental_scf(prepared, scf_backend),
        KkrMode::PostScfDos => execute_post_scf_dos(prepared),
    }
}

fn execute_fixed_potential_pure_metal_dos(
    prepared: &PreparedKkrInput,
) -> Result<KkrRunSummary, KkrCliError> {
    let eg = prepared.energy_grid.as_ref().ok_or_else(|| {
        KkrCliError::InvalidInput("missing [energy_grid] for fixed_potential_dos".into())
    })?;
    let comp = &prepared.components[0];
    let common = comp.common.as_ref().ok_or_else(|| {
        KkrCliError::InvalidInput("missing potential_csv for fixed_potential_dos".into())
    })?;

    let bz_tau = super::build_bz_tau(prepared)?;
    let calc = KkrDosCalculator::new(prepared.conventions, bz_tau)?;

    let points = match prepared.week2_options.valence_relativity {
        ValenceRelativityMode::NonRelativistic => {
            calc.dos_asa_grid_muffin_tin(common.potential(), &eg.energies_ha, prepared.eta_ha)?
        }
        mode @ ValenceRelativityMode::ScalarRelativistic { .. } => {
            let z_atom = comp.atomic_number.unwrap_or_else(|| common.z_atom());
            calc.dos_asa_grid_relativistic(
                common.potential(),
                z_atom,
                mode,
                &eg.energies_ha,
                prepared.eta_ha,
            )?
        }
        ValenceRelativityMode::FullyRelativistic => {
            return Err(KkrCliError::Unsupported(
                "fully_relativistic valence DOS is not supported".into(),
            ));
        }
    };
    for pt in &points {
        if !pt.total_dos_per_ha.is_finite() || pt.dos_l_per_ha.iter().any(|v| !v.is_finite()) {
            return Err(KkrCliError::Physics(
                dft_physics::kkr::conventions::KkrError::NonFinite(format!(
                    "non-finite pure-metal ASA DOS at E={:.6e} Ha",
                    pt.energy_ha
                )),
            ));
        }
    }
    let integrated_dos = KkrDosCalculator::integrate_asa_dos_trapezoid(&points);
    if !integrated_dos.is_finite() {
        return Err(KkrCliError::Physics(
            dft_physics::kkr::conventions::KkrError::NonFinite(
                "non-finite integrated ASA DOS".into(),
            ),
        ));
    }

    let dos_csv = format_pure_asa_dos_csv(prepared, &points);
    let dos_bytes = dos_csv.into_bytes();
    let dos_sha = sha256_hex(&dos_bytes);

    let convergence = ConvergenceProvenance::PureMetalDos {
        converged: true,
        energy_points: points.len(),
        integrated_dos_states_per_cell: integrated_dos,
    };
    let exec_audit = baseline_execution_audit(prepared);
    let provenance = KkrProvenance::build(
        prepared,
        vec![("kkr_dos.csv".to_string(), dos_sha)],
        convergence,
        Some(&exec_audit),
    );
    let prov_bytes = provenance.to_json_bytes()?;

    let written_files = write_files_transactional(
        &prepared.output_dir,
        &[
            ("kkr_dos.csv", dos_bytes.as_slice()),
            ("kkr_provenance.json", prov_bytes.as_slice()),
        ],
    )?;

    Ok(KkrRunSummary {
        mode: prepared.mode,
        scope: prepared.scope_tag().to_string(),
        verification_status: prepared.verification_status_tag().to_string(),
        validated_only: false,
        output_dir: prepared.output_dir.clone(),
        written_files,
        energy_points: points.len(),
        integrated_dos: Some(integrated_dos),
        scf_iterations: None,
        total_energy_ha: None,
        e_fermi_ha: eg.e_fermi_ha,
    })
}

fn execute_fixed_potential_cpa_dos(
    prepared: &PreparedKkrInput,
) -> Result<KkrRunSummary, KkrCliError> {
    if matches!(
        prepared.week2_options.valence_relativity,
        ValenceRelativityMode::FullyRelativistic
    ) {
        return Err(KkrCliError::Unsupported(
            "fully_relativistic valence CPA DOS is not supported".into(),
        ));
    }
    let eg = prepared.energy_grid.as_ref().ok_or_else(|| {
        KkrCliError::InvalidInput("missing [energy_grid] for fixed_potential_dos".into())
    })?;
    let cpa_cfg = prepared.cpa.ok_or_else(|| {
        KkrCliError::Unsupported(
            "multi-component CPA requires validated [cpa] configuration".into(),
        )
    })?;

    let bz_tau = super::build_bz_tau(prepared)?;

    // Match the pure ASA sphere integral for explicit ASA inputs. Keep the
    // legacy Lloyd path for NR decks with omitted or muffin-tin shape.
    let mode = prepared.week2_options.valence_relativity;
    if matches!(mode, ValenceRelativityMode::ScalarRelativistic { .. })
        || prepared.potential_shape == Some(PotentialShape::Asa)
    {
        let asa_components: Vec<AsaCpaComponent<'_>> = prepared
            .components
            .iter()
            .map(|c| {
                let common = c.common.as_ref().ok_or_else(|| {
                    KkrCliError::InvalidInput(format!(
                        "component '{}' missing potential_csv for fixed_potential_dos",
                        c.label
                    ))
                })?;
                let z_atom = c.atomic_number.unwrap_or_else(|| common.z_atom());
                Ok(AsaCpaComponent::new(
                    c.label.clone(),
                    c.concentration,
                    z_atom,
                    common.potential(),
                )?)
            })
            .collect::<Result<_, KkrCliError>>()?;

        let points = compute_asa_cpa_dos(
            prepared.conventions,
            &bz_tau,
            &asa_components,
            mode,
            &eg.energies_ha,
            prepared.eta_ha,
            &cpa_cfg,
        )?;
        let (max_cpa_iterations, max_cpa_t_residual, max_cpa_tau_residual) =
            audit_asa_cpa_dos_points(&points, &cpa_cfg)?;
        let integrated_dos = integrate_asa_cpa_dos_trapezoid(&points);
        if !integrated_dos.is_finite() {
            return Err(KkrCliError::Physics(
                dft_physics::kkr::conventions::KkrError::NonFinite(
                    "non-finite integrated ASA CPA DOS".into(),
                ),
            ));
        }

        let dos_csv = format_asa_cpa_dos_csv_with_anchor(
            prepared,
            prepared.conventions.v_mtz_ha,
            &points,
            None,
        );
        let dos_bytes = dos_csv.into_bytes();
        let dos_sha = sha256_hex(&dos_bytes);

        let convergence = ConvergenceProvenance::CpaDos {
            converged: true,
            energy_points: points.len(),
            integrated_dos_states_per_cell: integrated_dos,
            max_cpa_iterations,
            max_cpa_t_residual,
            max_cpa_tau_residual,
            cpa_tolerance: cpa_cfg.tolerance,
            enforce_causality: cpa_cfg.check_causality,
        };
        let exec_audit = baseline_execution_audit(prepared);
        let provenance = KkrProvenance::build(
            prepared,
            vec![("kkr_dos.csv".to_string(), dos_sha)],
            convergence,
            Some(&exec_audit),
        );
        let prov_bytes = provenance.to_json_bytes()?;

        let written_files = write_files_transactional(
            &prepared.output_dir,
            &[
                ("kkr_dos.csv", dos_bytes.as_slice()),
                ("kkr_provenance.json", prov_bytes.as_slice()),
            ],
        )?;

        return Ok(KkrRunSummary {
            mode: prepared.mode,
            scope: prepared.scope_tag().to_string(),
            verification_status: prepared.verification_status_tag().to_string(),
            validated_only: false,
            output_dir: prepared.output_dir.clone(),
            written_files,
            energy_points: points.len(),
            integrated_dos: Some(integrated_dos),
            scf_iterations: None,
            total_energy_ha: None,
            e_fermi_ha: eg.e_fermi_ha,
        });
    }

    let cpa_components: Vec<MuffinTinCpaComponent<'_>> = prepared
        .components
        .iter()
        .map(|c| {
            let common = c.common.as_ref().ok_or_else(|| {
                KkrCliError::InvalidInput(format!(
                    "component '{}' missing potential_csv for fixed_potential_dos",
                    c.label
                ))
            })?;
            Ok(MuffinTinCpaComponent::new(
                c.label.clone(),
                c.concentration,
                common.potential(),
            )?)
        })
        .collect::<Result<_, KkrCliError>>()?;

    let points = cpa_dos_grid_muffin_tin(
        prepared.conventions,
        &bz_tau,
        &cpa_components,
        &eg.energies_ha,
        prepared.eta_ha,
        &cpa_cfg,
    )?;

    // Fail-closed audit across every energy point before touching the filesystem.
    let mut max_cpa_iterations = 0usize;
    let mut max_cpa_t_residual = 0.0_f64;
    let mut max_cpa_tau_residual = 0.0_f64;

    for pt in &points {
        let sol = &pt.solution;
        if !sol.converged
            || !sol.t_residual_inf.is_finite()
            || !sol.tau_residual_inf.is_finite()
            || sol.t_residual_inf > cpa_cfg.tolerance
            || sol.tau_residual_inf > cpa_cfg.tolerance
        {
            return Err(KkrCliError::Physics(
                dft_physics::kkr::conventions::KkrError::CpaNotConverged {
                    iterations: sol.iterations,
                    residual: sol.t_residual_inf.max(sol.tau_residual_inf),
                    tolerance: cpa_cfg.tolerance,
                },
            ));
        }
        if !pt.total_dos_per_ha.is_finite()
            || !pt.free_dos_per_ha.is_finite()
            || !pt.delta_dos_per_ha.is_finite()
            || !pt.total_spectral_weight.is_finite()
            || pt.component_spectral_weights.iter().any(|w| !w.is_finite())
        {
            return Err(KkrCliError::Physics(
                dft_physics::kkr::conventions::KkrError::NonFinite(format!(
                    "non-finite CPA DOS or spectral weight at E={:.6e} Ha",
                    pt.energy_ha
                )),
            ));
        }
        max_cpa_iterations = max_cpa_iterations.max(sol.iterations);
        max_cpa_t_residual = max_cpa_t_residual.max(sol.t_residual_inf);
        max_cpa_tau_residual = max_cpa_tau_residual.max(sol.tau_residual_inf);
    }

    let integrated_dos = integrate_cpa_dos_trapezoid(&points);
    if !integrated_dos.is_finite() {
        return Err(KkrCliError::Physics(
            dft_physics::kkr::conventions::KkrError::NonFinite(
                "non-finite integrated CPA DOS".into(),
            ),
        ));
    }

    let dos_csv = format_cpa_dos_csv(prepared, &points);
    let dos_bytes = dos_csv.into_bytes();
    let dos_sha = sha256_hex(&dos_bytes);

    let convergence = ConvergenceProvenance::CpaDos {
        converged: true,
        energy_points: points.len(),
        integrated_dos_states_per_cell: integrated_dos,
        max_cpa_iterations,
        max_cpa_t_residual,
        max_cpa_tau_residual,
        cpa_tolerance: cpa_cfg.tolerance,
        enforce_causality: cpa_cfg.check_causality,
    };
    let exec_audit = baseline_execution_audit(prepared);
    let provenance = KkrProvenance::build(
        prepared,
        vec![("kkr_dos.csv".to_string(), dos_sha)],
        convergence,
        Some(&exec_audit),
    );
    let prov_bytes = provenance.to_json_bytes()?;

    let written_files = write_files_transactional(
        &prepared.output_dir,
        &[
            ("kkr_dos.csv", dos_bytes.as_slice()),
            ("kkr_provenance.json", prov_bytes.as_slice()),
        ],
    )?;

    Ok(KkrRunSummary {
        mode: prepared.mode,
        scope: prepared.scope_tag().to_string(),
        verification_status: prepared.verification_status_tag().to_string(),
        validated_only: false,
        output_dir: prepared.output_dir.clone(),
        written_files,
        energy_points: points.len(),
        integrated_dos: Some(integrated_dos),
        scf_iterations: None,
        total_energy_ha: None,
        e_fermi_ha: eg.e_fermi_ha,
    })
}

fn execute_experimental_scf(
    prepared: &PreparedKkrInput,
    scf_backend: &mut dyn KkrScfBackend,
) -> Result<KkrRunSummary, KkrCliError> {
    let scf = prepared.scf.as_ref().ok_or_else(|| {
        KkrCliError::InvalidInput("missing [scf] section for experimental_scf".into())
    })?;
    let initial_state = prepared.build_initial_scf_state()?;

    let outcome = scf_backend.run_scf(KkrScfExecutionRequest {
        prepared,
        scf,
        initial_state,
        output_dir: &prepared.output_dir,
    })?;

    // Audit returned SCF outcome strictly before emitting ANY success artifact.
    outcome.final_state.validate()?;
    if !outcome.final_state.converged || !outcome.final_state.residuals.satisfies(&scf.tolerances) {
        return Err(KkrCliError::Scf(KkrScfError::NotConverged {
            max_iterations: scf.tolerances.max_iterations,
            last_accepted_iteration: outcome.final_state.iteration,
            energy_diff_ha: outcome.final_state.residuals.energy_diff_ha,
            charge_neutrality_err: outcome.final_state.residuals.charge_neutrality_err,
            potential_rms_ha: outcome.final_state.residuals.potential_rms_ha,
        }));
    }

    let execution_audit = scf_backend
        .last_execution_audit()
        .unwrap_or_else(|| baseline_execution_audit(prepared));
    let contour_workers_executed = scf_backend.last_contour_workers_executed();
    let continuation_prov = scf_backend.last_continuation_provenance();
    let checkpoint_sha256 = match &scf.checkpoint_file {
        Some(ckpt_path) if ckpt_path.is_file() => {
            let bytes = fs::read(ckpt_path).map_err(|e| {
                KkrCliError::Io(format!(
                    "failed to hash committed checkpoint '{}': {e}",
                    ckpt_path.display()
                ))
            })?;
            Some(sha256_hex(&bytes))
        }
        _ => None,
    };

    let scf_summary_bytes = format_scf_summary_json(
        prepared,
        &outcome,
        Some(&execution_audit),
        contour_workers_executed,
    )?;
    let scf_summary_sha = sha256_hex(&scf_summary_bytes);
    let final_state_bytes =
        format_scf_final_state_json(prepared, &outcome, &execution_audit, checkpoint_sha256)?;
    let final_state_sha = sha256_hex(&final_state_bytes);

    let convergence = ConvergenceProvenance::ExperimentalScf {
        converged: outcome.final_state.converged,
        iterations: outcome.final_state.iteration,
        resumed_from_iteration: outcome.resumed_from_iteration,
        contour_workers: scf.contour_workers,
        contour_workers_executed,
        cpa_dual_start_check: scf.cpa_dual_start_check,
        total_damping_retries: outcome.total_damping_retries,
        continued_from_checkpoint_path: continuation_prov
            .as_ref()
            .map(|c| c.checkpoint_path.clone()),
        continued_from_checkpoint_sha256: continuation_prov
            .as_ref()
            .map(|c| c.checkpoint_sha256.clone()),
        continued_from_concentrations: continuation_prov.as_ref().map(|c| c.concentrations.clone()),
        legacy_continuation_grid_metadata_bypassed: continuation_prov
            .as_ref()
            .and_then(|c| c.legacy_grid_metadata_bypassed.then_some(true)),
        e_fermi_ha: outcome.final_state.e_fermi_ha,
        total_energy_ha: outcome.final_state.total_energy_ha,
        energy_diff_ha: outcome.final_state.residuals.energy_diff_ha,
        charge_neutrality_err: outcome.final_state.residuals.charge_neutrality_err,
        density_rms: outcome.final_state.residuals.density_rms,
        potential_rms_ha: outcome.final_state.residuals.potential_rms_ha,
        max_cpa_t_residual: outcome.final_state.residuals.max_cpa_t_residual,
        max_cpa_tau_residual: outcome.final_state.residuals.max_cpa_tau_residual,
    };
    let provenance = KkrProvenance::build(
        prepared,
        vec![
            ("kkr_scf_summary.json".to_string(), scf_summary_sha),
            ("kkr_scf_final_state.json".to_string(), final_state_sha),
        ],
        convergence,
        Some(&execution_audit),
    );
    let prov_bytes = provenance.to_json_bytes()?;

    let written_files = write_files_transactional(
        &prepared.output_dir,
        &[
            ("kkr_scf_summary.json", scf_summary_bytes.as_slice()),
            ("kkr_scf_final_state.json", final_state_bytes.as_slice()),
            ("kkr_provenance.json", prov_bytes.as_slice()),
        ],
    )?;

    Ok(KkrRunSummary {
        mode: prepared.mode,
        scope: prepared.scope_tag().to_string(),
        verification_status: prepared.verification_status_tag().to_string(),
        validated_only: false,
        output_dir: prepared.output_dir.clone(),
        written_files,
        energy_points: 0,
        integrated_dos: None,
        scf_iterations: Some(outcome.final_state.iteration),
        total_energy_ha: Some(outcome.final_state.total_energy_ha),
        e_fermi_ha: Some(outcome.final_state.e_fermi_ha),
    })
}

fn execute_post_scf_dos(prepared: &PreparedKkrInput) -> Result<KkrRunSummary, KkrCliError> {
    if prepared.components.is_empty() {
        return Err(KkrCliError::InvalidInput(
            "mode = \"post_scf_dos\" requires at least one component".into(),
        ));
    }
    let post_cfg = prepared.post_scf_dos.as_ref().ok_or_else(|| {
        KkrCliError::InvalidInput("missing [post_scf_dos] section for post_scf_dos".into())
    })?;
    let eg = prepared.energy_grid.as_ref().ok_or_else(|| {
        KkrCliError::InvalidInput("missing [energy_grid] section for post_scf_dos".into())
    })?;
    let ckpt_path = &post_cfg.checkpoint_file;
    if !ckpt_path.is_file() {
        return Err(KkrCliError::InvalidInput(format!(
            "post_scf_dos checkpoint file '{}' does not exist",
            ckpt_path.display()
        )));
    }

    let raw_ckpt_bytes = fs::read(ckpt_path).map_err(|e| {
        KkrCliError::Io(format!(
            "failed to read post_scf_dos checkpoint '{}': {e}",
            ckpt_path.display()
        ))
    })?;
    let source_checkpoint_sha256 = sha256_hex(&raw_ckpt_bytes);

    let store = FileTransactionalKkrStore::with_expected_fingerprint(
        ckpt_path,
        prepared.week2_options.checkpoint_fingerprint(),
    );
    let state = store.load_last_accepted()?.ok_or_else(|| {
        KkrCliError::InvalidInput(format!(
            "post_scf_dos checkpoint '{}' could not be loaded",
            ckpt_path.display()
        ))
    })?;

    if !state.converged {
        return Err(KkrCliError::Scf(KkrScfError::CheckpointCorrupt(format!(
            "post_scf_dos requires a converged checkpoint (got converged=false at iteration {})",
            state.iteration
        ))));
    }
    if state.components.len() != prepared.components.len() {
        return Err(KkrCliError::InvalidInput(format!(
            "post_scf_dos component count {} does not match checkpoint component count {}",
            prepared.components.len(),
            state.components.len()
        )));
    }

    for (input_comp, ckpt_comp) in prepared.components.iter().zip(state.components.iter()) {
        if input_comp.label != ckpt_comp.label {
            return Err(KkrCliError::InvalidInput(format!(
                "post_scf_dos component label '{}' does not match checkpoint component label '{}'",
                input_comp.label, ckpt_comp.label
            )));
        }
        if (input_comp.concentration - ckpt_comp.concentration).abs() > 1e-12 {
            return Err(KkrCliError::InvalidInput(format!(
                "post_scf_dos component '{}' concentration {} does not match checkpoint concentration {}",
                input_comp.label, input_comp.concentration, ckpt_comp.concentration
            )));
        }
        if let Some(z) = input_comp.atomic_number
            && (z - ckpt_comp.atomic_number_z).abs() > 1e-12
        {
            return Err(KkrCliError::InvalidInput(format!(
                "post_scf_dos component '{}' atomic_number {} does not match checkpoint Z={}",
                input_comp.label, z, ckpt_comp.atomic_number_z
            )));
        }
        if let Some(ce) = input_comp.core_electrons
            && (ce - ckpt_comp.core_electrons).abs() > 1e-12
        {
            return Err(KkrCliError::InvalidInput(format!(
                "post_scf_dos component '{}' core_electrons {} does not match checkpoint core_electrons={}",
                input_comp.label, ce, ckpt_comp.core_electrons
            )));
        }
    }

    let conventions = KkrConventions::new(
        prepared.conventions.lmax,
        state.v_mtz_ha,
        prepared.conventions.spin,
    )?;
    let bz_tau = super::build_bz_tau(prepared)?;
    let e_fermi_ha = eg.e_fermi_ha.unwrap_or(state.e_fermi_ha);

    let (dos_csv, n_energy_points, integrated_dos, integrated_dos_at_ef) = if state.components.len()
        == 1
    {
        let ckpt_comp = &state.components[0];
        let potential = SphericalMuffinTinPotential::new(
            ckpt_comp.r_bohr.clone(),
            ckpt_comp.v_in_ha.clone(),
            prepared.conventions.lmax,
        )?;
        let calc = KkrDosCalculator::new(conventions, bz_tau)?;
        let points = match prepared.week2_options.valence_relativity {
            ValenceRelativityMode::NonRelativistic => {
                calc.dos_asa_grid_muffin_tin(&potential, &eg.energies_ha, prepared.eta_ha)?
            }
            mode @ ValenceRelativityMode::ScalarRelativistic { .. } => calc
                .dos_asa_grid_relativistic(
                    &potential,
                    ckpt_comp.atomic_number_z,
                    mode,
                    &eg.energies_ha,
                    prepared.eta_ha,
                )?,
            ValenceRelativityMode::FullyRelativistic => {
                return Err(KkrCliError::Unsupported(
                    "fully_relativistic valence post_scf_dos is not supported".into(),
                ));
            }
        };
        for pt in &points {
            if !pt.total_dos_per_ha.is_finite() || pt.dos_l_per_ha.iter().any(|v| !v.is_finite()) {
                return Err(KkrCliError::Physics(
                    dft_physics::kkr::conventions::KkrError::NonFinite(format!(
                        "non-finite post-SCF ASA DOS at E={:.6e} Ha",
                        pt.energy_ha
                    )),
                ));
            }
        }
        let integrated = KkrDosCalculator::integrate_asa_dos_trapezoid(&points);
        let integrated_ef = integrate_asa_dos_up_to_ef(&points, e_fermi_ha);
        let csv = format_pure_asa_dos_csv_with_anchor(
            prepared,
            state.v_mtz_ha,
            &points,
            Some((&source_checkpoint_sha256, state.iteration, state.e_fermi_ha)),
        );
        (csv, points.len(), integrated, integrated_ef)
    } else {
        let cpa_cfg = prepared.cpa.ok_or_else(|| {
            KkrCliError::Unsupported(
                "multi-component alloy post_scf_dos requires validated [cpa] configuration".into(),
            )
        })?;
        let potentials: Vec<SphericalMuffinTinPotential> = state
            .components
            .iter()
            .map(|c| {
                SphericalMuffinTinPotential::new(
                    c.r_bohr.clone(),
                    c.v_in_ha.clone(),
                    prepared.conventions.lmax,
                )
            })
            .collect::<Result<_, _>>()?;
        let asa_components: Vec<AsaCpaComponent<'_>> = state
            .components
            .iter()
            .zip(potentials.iter())
            .map(|(c, pot)| {
                AsaCpaComponent::new(c.label.clone(), c.concentration, c.atomic_number_z, pot)
            })
            .collect::<Result<_, _>>()?;
        let points = compute_asa_cpa_dos(
            conventions,
            &bz_tau,
            &asa_components,
            prepared.week2_options.valence_relativity,
            &eg.energies_ha,
            prepared.eta_ha,
            &cpa_cfg,
        )?;
        let _ = audit_asa_cpa_dos_points(&points, &cpa_cfg)?;
        let integrated = integrate_asa_cpa_dos_trapezoid(&points);
        let integrated_ef = integrate_asa_cpa_dos_up_to_ef(&points, e_fermi_ha);
        let csv = format_asa_cpa_dos_csv_with_anchor(
            prepared,
            state.v_mtz_ha,
            &points,
            Some((&source_checkpoint_sha256, state.iteration, state.e_fermi_ha)),
        );
        (csv, points.len(), integrated, integrated_ef)
    };

    if !integrated_dos.is_finite() || !integrated_dos_at_ef.is_finite() {
        return Err(KkrCliError::Physics(
            dft_physics::kkr::conventions::KkrError::NonFinite(
                "non-finite integrated post-SCF ASA DOS".into(),
            ),
        ));
    }

    let dos_bytes = dos_csv.into_bytes();
    let dos_sha = sha256_hex(&dos_bytes);

    let convergence = ConvergenceProvenance::PostScfDos {
        converged: true,
        energy_points: n_energy_points,
        integrated_dos_states_per_cell: integrated_dos,
        integrated_dos_at_ef,
        source_checkpoint_path: ckpt_path.display().to_string(),
        source_checkpoint_sha256: source_checkpoint_sha256.clone(),
        source_scf_iteration: state.iteration,
        source_e_fermi_ha: state.e_fermi_ha,
        source_v_mtz_ha: state.v_mtz_ha,
        source_potential_rms_ha: state.residuals.potential_rms_ha,
    };
    let exec_audit = baseline_execution_audit(prepared);
    let potentials_prov: Vec<PotentialProvenance> = state
        .components
        .iter()
        .map(|ckpt_comp| PotentialProvenance {
            label: ckpt_comp.label.clone(),
            concentration: ckpt_comp.concentration,
            path: ckpt_path.display().to_string(),
            sha256: source_checkpoint_sha256.clone(),
            z_atom: ckpt_comp.atomic_number_z,
            r_mt_bohr: *ckpt_comp.r_bohr.last().expect("validated len >= 3"),
            v_mtz_ha: state.v_mtz_ha,
            n_radial_points: ckpt_comp.r_bohr.len(),
            core_density_path: None,
            core_density_sha256: None,
        })
        .collect();
    let pot_override = PostScfProvenanceOverride {
        potentials: potentials_prov,
        v_mtz_ha: state.v_mtz_ha,
        e_fermi_ha,
    };
    let provenance = KkrProvenance::build_with_override(
        prepared,
        vec![("kkr_dos.csv".to_string(), dos_sha)],
        convergence,
        Some(&exec_audit),
        Some(pot_override),
    );
    let prov_bytes = provenance.to_json_bytes()?;

    let written_files = write_files_transactional(
        &prepared.output_dir,
        &[
            ("kkr_dos.csv", dos_bytes.as_slice()),
            ("kkr_provenance.json", prov_bytes.as_slice()),
        ],
    )?;

    Ok(KkrRunSummary {
        mode: prepared.mode,
        scope: prepared.scope_tag().to_string(),
        verification_status: prepared.verification_status_tag().to_string(),
        validated_only: false,
        output_dir: prepared.output_dir.clone(),
        written_files,
        energy_points: n_energy_points,
        integrated_dos: Some(integrated_dos),
        scf_iterations: Some(state.iteration),
        total_energy_ha: Some(state.total_energy_ha),
        e_fermi_ha: Some(e_fermi_ha),
    })
}

fn audit_asa_cpa_dos_points(
    points: &[AsaCpaDosPoint],
    cpa_cfg: &dft_physics::kkr::cpa::CpaConfig,
) -> Result<(usize, f64, f64), KkrCliError> {
    let mut max_iters = 0usize;
    let mut max_t_res = 0.0_f64;
    let mut max_tau_res = 0.0_f64;
    for pt in points {
        if !pt.cpa_t_residual.is_finite()
            || !pt.cpa_tau_residual.is_finite()
            || pt.cpa_t_residual > cpa_cfg.tolerance
            || pt.cpa_tau_residual > cpa_cfg.tolerance
        {
            return Err(KkrCliError::Physics(
                dft_physics::kkr::conventions::KkrError::CpaNotConverged {
                    iterations: pt.cpa_iterations,
                    residual: pt.cpa_t_residual.max(pt.cpa_tau_residual),
                    tolerance: cpa_cfg.tolerance,
                },
            ));
        }
        if !pt.total_dos_per_ha.is_finite()
            || pt.dos_by_l_per_ha.iter().any(|v| !v.is_finite())
            || pt.components.iter().any(|c| {
                !c.total_dos_per_ha.is_finite() || c.dos_by_l_per_ha.iter().any(|v| !v.is_finite())
            })
        {
            return Err(KkrCliError::Physics(
                dft_physics::kkr::conventions::KkrError::NonFinite(format!(
                    "non-finite ASA CPA DOS at E={:.6e} Ha",
                    pt.energy_ha
                )),
            ));
        }
        max_iters = max_iters.max(pt.cpa_iterations);
        max_t_res = max_t_res.max(pt.cpa_t_residual);
        max_tau_res = max_tau_res.max(pt.cpa_tau_residual);
    }
    Ok((max_iters, max_t_res, max_tau_res))
}

fn integrate_asa_cpa_dos_up_to_ef(points: &[AsaCpaDosPoint], e_fermi_ha: f64) -> f64 {
    if points.len() < 2 || e_fermi_ha <= points[0].energy_ha {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for w in points.windows(2) {
        let e0 = w[0].energy_ha;
        let e1 = w[1].energy_ha;
        let d0 = w[0].total_dos_per_ha;
        let d1 = w[1].total_dos_per_ha;
        if e1 <= e_fermi_ha {
            sum += 0.5 * (d0 + d1) * (e1 - e0);
        } else if e0 < e_fermi_ha {
            let t = (e_fermi_ha - e0) / (e1 - e0);
            let d_ef = d0 + t * (d1 - d0);
            sum += 0.5 * (d0 + d_ef) * (e_fermi_ha - e0);
            break;
        } else {
            break;
        }
    }
    sum
}

fn integrate_asa_dos_up_to_ef(points: &[AsaDosPoint], e_fermi_ha: f64) -> f64 {
    if points.len() < 2 || e_fermi_ha <= points[0].energy_ha {
        return 0.0;
    }
    let mut sum = 0.0_f64;
    for w in points.windows(2) {
        let e0 = w[0].energy_ha;
        let e1 = w[1].energy_ha;
        let d0 = w[0].total_dos_per_ha;
        let d1 = w[1].total_dos_per_ha;
        if e1 <= e_fermi_ha {
            sum += 0.5 * (d0 + d1) * (e1 - e0);
        } else if e0 < e_fermi_ha {
            let t = (e_fermi_ha - e0) / (e1 - e0);
            let d_ef = d0 + t * (d1 - d0);
            sum += 0.5 * (d0 + d_ef) * (e_fermi_ha - e0);
            break;
        } else {
            break;
        }
    }
    sum
}
