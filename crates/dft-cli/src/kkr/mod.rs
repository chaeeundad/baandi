//! Experimental native KKR-ASA / single-site CPA CLI front end (Issue #221).
//!
//! Exposes `baandi kkr <INPUT> [--output-dir <DIR>] [--validate-only]` with:
//! - strict versioned TOML contract (`schema_version = 1`, `deny_unknown_fields`),
//! - native fixed-potential pure-metal ASA DOS and experimental fixed-potential CPA DOS,
//! - pluggable `KkrScfBackend` hook for `mode = "experimental_scf"` (fails closed when unwired),
//! - transactional atomic file commits and machine-readable SHA-256 provenance.

pub mod config;
pub mod output;
pub mod run;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use dft_physics::kkr::conventions::KkrError;
use dft_physics::kkr::cpa::CpaConfig;
use dft_physics::kkr::scf_contract::{
    KkrScfAcceptedState, KkrScfCheckpointStore, KkrScfError, KkrScfOutcome,
};
use dft_physics::kkr::scf_control::{
    KkrContinuationMeta, KkrContinuationPolicy, KkrScfDriver, NoopCheckpointStore,
};
use dft_physics::kkr::scf_physics::{
    AsaKkrScfConfig, AsaKkrScfEvaluator, ContourNodeTestHook, FermiSolveConfig,
};
use dft_physics::kkr::tau_dos::BrillouinZoneTau;
use dft_physics::kkr::w2_contract::KkrPhysicsExecutionAudit;
use serde::Serialize;
use thiserror::Error;

use crate::kkr_checkpoint::FileTransactionalKkrStore;
use crate::kkr_deck_adapter::{
    CompatibilityGap, CompatibilityGapCode, ContourContract, DeckAdapterError,
    ElectrostaticsContract, EnergyOriginContract, KMeshContract, MixingContract,
    RadialResamplingAudit, RadialResamplingPolicy, RelativityContract, SpinProjectionAudit,
    StockSpinProjectionPolicy, XcContract, parse_kkr_deck_preflight_files,
    parse_stock_mt_potential_file, project_stock_potential_nonmagnetic, resample_log_radial_grid,
};

pub use config::{
    BravaisLattice, EnergyUnitInput, KMeshSymmetry, KkrMode, LengthUnitInput, PreparedComponent,
    PreparedEnergyGrid, PreparedKkrInput, PreparedPostScfDosConfig, PreparedScfConfig,
    ScfMixingToml,
};
pub use output::KkrProvenance;

/// Typed fail-closed error hierarchy for `baandi kkr`.
#[derive(Debug, Error)]
pub enum KkrCliError {
    #[error("KKR invalid input: {0}")]
    InvalidInput(String),
    #[error("KKR unsupported feature or combination: {0}")]
    Unsupported(String),
    #[error("KKR solver error: {0}")]
    Physics(#[from] KkrError),
    #[error("KKR SCF error: {0}")]
    Scf(#[from] KkrScfError),
    #[error("KKR I/O error: {0}")]
    Io(String),
}

impl KkrCliError {
    /// Deterministic CLI exit code (`2` = invalid/unsupported input, `3` = non-convergence / CPA failure, `1` = runtime/I/O).
    pub fn exit_code(&self) -> u8 {
        match self {
            Self::InvalidInput(_) | Self::Unsupported(_) => 2,
            Self::Physics(KkrError::InvalidInput(_)) => 2,
            Self::Physics(
                KkrError::CpaNotConverged { .. }
                | KkrError::CausalityViolation(_)
                | KkrError::CpaNonUniqueSolution { .. },
            ) => 3,
            Self::Physics(_) => 1,
            Self::Scf(
                KkrScfError::InvalidConfig(_)
                | KkrScfError::Unsupported(_)
                | KkrScfError::ContinuationLegacyMetadataMissing(_),
            ) => 2,
            Self::Scf(
                KkrScfError::NotConverged { .. }
                | KkrScfError::CpaStepRejected { .. }
                | KkrScfError::FermiLevelSpike { .. }
                | KkrScfError::SpeciesChargeCollapse { .. },
            ) => 3,
            Self::Scf(_) => 1,
            Self::Io(_) => 1,
        }
    }
}

/// Request payload passed to a wired `experimental_scf` backend (Workstreams B + C).
#[derive(Clone, Debug)]
pub struct KkrScfExecutionRequest<'a> {
    pub prepared: &'a PreparedKkrInput,
    pub scf: &'a PreparedScfConfig,
    pub initial_state: KkrScfAcceptedState,
    pub output_dir: &'a Path,
}

/// Provenance metadata recorded when an SCF run was seeded via `[scf] continuation_checkpoint`.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuationProvenance {
    pub checkpoint_path: String,
    pub checkpoint_sha256: String,
    pub concentrations: BTreeMap<String, f64>,
    pub legacy_grid_metadata_bypassed: bool,
}

/// Pluggable backend trait for `mode = "experimental_scf"`.
///
/// Standalone Workstream A supplies [`UnwiredScfBackend`], which fails closed with
/// `KkrScfError::Unsupported`. Coordinator integration wires Workstream B
/// (`AsaKkrScfEvaluator`) and Workstream C (`KkrScfDriver` + `FileTransactionalKkrStore`)
/// through a small adapter implementing this trait.
pub trait KkrScfBackend {
    fn run_scf(
        &mut self,
        request: KkrScfExecutionRequest<'_>,
    ) -> Result<KkrScfOutcome, KkrScfError>;

    /// Optional runtime physics execution audit populated by the most recent `run_scf` call.
    fn last_execution_audit(&self) -> Option<KkrPhysicsExecutionAudit> {
        None
    }

    /// Optional effective contour worker count executed in the most recent `run_scf` call.
    fn last_contour_workers_executed(&self) -> Option<usize> {
        None
    }

    /// Optional composition-continuation source provenance populated when `continuation_checkpoint` was used.
    fn last_continuation_provenance(&self) -> Option<ContinuationProvenance> {
        None
    }
}

/// Default fail-closed backend for standalone CLI branch A (never stubs success).
#[derive(Clone, Copy, Debug, Default)]
pub struct UnwiredScfBackend;

impl KkrScfBackend for UnwiredScfBackend {
    fn run_scf(
        &mut self,
        _request: KkrScfExecutionRequest<'_>,
    ) -> Result<KkrScfOutcome, KkrScfError> {
        Err(KkrScfError::Unsupported(
            "experimental_scf backend not wired in standalone CLI branch".into(),
        ))
    }
}

/// Human- and test-readable summary returned on successful `baandi kkr` execution.
#[derive(Clone, Debug)]
pub struct KkrRunSummary {
    pub mode: KkrMode,
    pub scope: String,
    pub verification_status: String,
    pub validated_only: bool,
    pub output_dir: PathBuf,
    pub written_files: Vec<PathBuf>,
    pub energy_points: usize,
    pub integrated_dos: Option<f64>,
    pub scf_iterations: Option<usize>,
    pub total_energy_ha: Option<f64>,
    pub e_fermi_ha: Option<f64>,
}

/// Execute `baandi kkr` using a caller-supplied [`KkrScfBackend`] for `experimental_scf`.
pub fn execute_kkr_with_scf_backend(
    input_path: &Path,
    output_dir_override: Option<&Path>,
    validate_only: bool,
    scf_backend: &mut dyn KkrScfBackend,
) -> Result<KkrRunSummary, KkrCliError> {
    let prepared = config::load_and_validate(input_path, output_dir_override)?;
    if validate_only {
        return Ok(KkrRunSummary {
            mode: prepared.mode,
            scope: prepared.scope_tag().to_string(),
            verification_status: prepared.verification_status_tag().to_string(),
            validated_only: true,
            output_dir: prepared.output_dir.clone(),
            written_files: Vec::new(),
            energy_points: prepared.energy_grid.as_ref().map_or(0, |g| g.n_points),
            integrated_dos: None,
            scf_iterations: None,
            total_energy_ha: None,
            e_fermi_ha: None,
        });
    }
    run::execute_prepared(&prepared, scf_backend)
}

/// Integrated experimental KKR-ASA / single-site CPA SCF backend wiring
/// Workstream B ([`AsaKkrScfEvaluator`]) and Workstream C ([`KkrScfDriver`] +
/// [`FileTransactionalKkrStore`]).
#[derive(Clone, Default)]
pub struct IntegratedAsaScfBackend {
    last_audit: Option<KkrPhysicsExecutionAudit>,
    last_contour_workers: Option<usize>,
    last_continuation: Option<ContinuationProvenance>,
    contour_node_test_hook: Option<ContourNodeTestHook>,
}

impl std::fmt::Debug for IntegratedAsaScfBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntegratedAsaScfBackend")
            .field("last_audit", &self.last_audit)
            .field("last_contour_workers", &self.last_contour_workers)
            .field("last_continuation", &self.last_continuation)
            .field(
                "contour_node_test_hook",
                &self.contour_node_test_hook.is_some(),
            )
            .finish()
    }
}

impl IntegratedAsaScfBackend {
    /// Test-only deterministic hook invoked once per contour node evaluation.
    #[doc(hidden)]
    pub fn with_contour_node_test_hook(mut self, hook: ContourNodeTestHook) -> Self {
        self.contour_node_test_hook = Some(hook);
        self
    }
}

/// Construct the Brillouin-zone `tau^{00}` integrator for a validated KKR input,
/// enabling exact cubic `O_h` site-matrix projection ONLY when `k_symmetry == FccOh`
/// and keeping Full-BZ (`Off`) bit-identical (`project_site_matrix == None`).
pub(crate) fn build_bz_tau(prepared: &PreparedKkrInput) -> Result<BrillouinZoneTau, KkrError> {
    let bz = BrillouinZoneTau::new(
        prepared.cell.clone(),
        prepared.kpoints.clone(),
        prepared.conventions.lmax,
    )?;
    match prepared.k_symmetry {
        KMeshSymmetry::Off => Ok(bz),
        KMeshSymmetry::FccOh => bz.with_cubic_oh_projection(),
    }
}

impl KkrScfBackend for IntegratedAsaScfBackend {
    fn run_scf(
        &mut self,
        request: KkrScfExecutionRequest<'_>,
    ) -> Result<KkrScfOutcome, KkrScfError> {
        self.last_audit = None;
        self.last_contour_workers = None;
        self.last_continuation = None;
        let bz_tau = build_bz_tau(request.prepared)?;
        let cpa = request.prepared.cpa.unwrap_or(CpaConfig {
            tolerance: request.scf.tolerances.cpa_tol,
            ..CpaConfig::default()
        });
        let fermi_solve = FermiSolveConfig {
            charge_tol: (request.scf.tolerances.charge_tol * 0.1).min(1e-9),
            ..FermiSolveConfig::default()
        };
        let asa_cfg = AsaKkrScfConfig {
            lmax: request.prepared.conventions.lmax,
            spin: request.prepared.conventions.spin,
            contour: request.scf.contour,
            mixing: request.scf.mixing,
            cpa,
            fermi_solve,
        };
        let mut evaluator = AsaKkrScfEvaluator::new_with_week2(
            bz_tau,
            asa_cfg,
            request.prepared.week2_options.clone(),
        )?
        .with_contour_workers(request.scf.contour_workers)?
        .with_cpa_dual_start_check(request.scf.cpa_dual_start_check);
        if let Some(hook) = &self.contour_node_test_hook {
            evaluator = evaluator.with_contour_node_test_hook(hook.clone());
        }
        let driver = KkrScfDriver::new(request.scf.tolerances, request.scf.resume)?
            .with_anomaly_config(request.scf.anomaly_config)?
            .with_damping_retry_config(request.scf.damping_retry)?;
        let target_fp = request.prepared.week2_options.checkpoint_fingerprint();

        let outcome = if let Some(cont_path) = &request.scf.continuation_checkpoint {
            if !cont_path.is_file() {
                return Err(KkrScfError::CheckpointIo(format!(
                    "continuation_checkpoint '{}' does not exist",
                    cont_path.display()
                )));
            }
            let raw_cont = fs::read(cont_path).map_err(|e| {
                KkrScfError::CheckpointIo(format!(
                    "failed to read continuation_checkpoint '{}': {e}",
                    cont_path.display()
                ))
            })?;
            let cont_sha256 = output::sha256_hex(&raw_cont);
            let cont_store =
                FileTransactionalKkrStore::with_expected_fingerprint(cont_path, target_fp.clone());
            let cont_state = cont_store.load_last_accepted()?.ok_or_else(|| {
                KkrScfError::CheckpointIo(format!(
                    "continuation_checkpoint '{}' could not be loaded",
                    cont_path.display()
                ))
            })?;
            let ckpt_fp = cont_store
                .read_verified_physics_fingerprint()?
                .ok_or_else(|| {
                    KkrScfError::CheckpointCorrupt(format!(
                        "continuation_checkpoint '{}' missing physics_fingerprint",
                        cont_path.display()
                    ))
                })?;
            let ckpt_meta = KkrContinuationMeta::from_state(&cont_state);
            let target_meta = KkrContinuationMeta::from_state_with_grid(
                &request.initial_state,
                Some(request.prepared.conventions.lmax),
                Some(request.prepared.k_grid),
            );
            let policy = KkrContinuationPolicy {
                allow_legacy_missing_grid_metadata: request.scf.allow_legacy_continuation_metadata,
            };
            let mut cont_concs = BTreeMap::new();
            for comp in &cont_state.components {
                cont_concs.insert(comp.label.clone(), comp.concentration);
            }
            let (out, cont_report) = if let Some(ckpt_path) = &request.scf.checkpoint_file {
                let mut store = FileTransactionalKkrStore::with_expected_fingerprint(
                    ckpt_path,
                    target_fp.clone(),
                );
                driver.run_from_continuation_with_policy(
                    &cont_state,
                    &ckpt_fp,
                    &ckpt_meta,
                    &target_fp,
                    &target_meta,
                    policy,
                    &mut evaluator,
                    &mut store,
                )?
            } else {
                let mut store = NoopCheckpointStore;
                driver.run_from_continuation_with_policy(
                    &cont_state,
                    &ckpt_fp,
                    &ckpt_meta,
                    &target_fp,
                    &target_meta,
                    policy,
                    &mut evaluator,
                    &mut store,
                )?
            };
            self.last_continuation = Some(ContinuationProvenance {
                checkpoint_path: cont_path.display().to_string(),
                checkpoint_sha256: cont_sha256,
                concentrations: cont_concs,
                legacy_grid_metadata_bypassed: cont_report.legacy_grid_metadata_bypassed,
            });
            out
        } else if let Some(ckpt_path) = &request.scf.checkpoint_file {
            let mut store =
                FileTransactionalKkrStore::with_expected_fingerprint(ckpt_path, target_fp);
            driver.run(request.initial_state, &mut evaluator, &mut store)?
        } else {
            let mut store = NoopCheckpointStore;
            driver.run(request.initial_state, &mut evaluator, &mut store)?
        };
        self.last_audit = evaluator
            .last_execution_audit()
            .cloned()
            .or_else(|| Some(output::baseline_execution_audit(request.prepared)));
        self.last_contour_workers = evaluator.last_contour_workers_executed();
        Ok(outcome)
    }

    fn last_execution_audit(&self) -> Option<KkrPhysicsExecutionAudit> {
        self.last_audit.clone()
    }

    fn last_contour_workers_executed(&self) -> Option<usize> {
        self.last_contour_workers
    }

    fn last_continuation_provenance(&self) -> Option<ContinuationProvenance> {
        self.last_continuation.clone()
    }
}

/// Standard CLI entry point for `baandi kkr`.
pub fn cli_execute(
    input_path: &Path,
    output_dir_override: Option<&Path>,
    validate_only: bool,
) -> Result<KkrRunSummary, KkrCliError> {
    let mut backend = IntegratedAsaScfBackend::default();
    execute_kkr_with_scf_backend(input_path, output_dir_override, validate_only, &mut backend)
}

/// CLI options for `baandi kkr-preflight`.
#[derive(Clone, Debug)]
pub struct KkrPreflightOptions {
    pub deck_dir: PathBuf,
    pub output: Option<PathBuf>,
    pub spin_policy: String,
    pub resampling_policy: String,
    pub vwn_variant: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ComponentSpinAuditReport {
    pub label: String,
    pub potential_file: String,
    pub accepted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audit: Option<SpinProjectionAudit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ComponentRadiusAuditReport {
    pub label: String,
    pub potential_file: String,
    pub accepted: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audit: Option<RadialResamplingAudit>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct PreflightPoliciesReport {
    pub spin_policy: StockSpinProjectionPolicy,
    pub resampling_policy: RadialResamplingPolicy,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub declared_vwn_variant: Option<String>,
}

/// Machine-readable diagnostic report emitted by `baandi kkr-preflight`.
#[derive(Clone, Debug, Serialize)]
pub struct KkrDeckPreflightReport {
    pub schema_version: u32,
    /// True iff zero `native_unsupported` and zero unresolved `policy_selection_required` gaps remain.
    pub native_executable: bool,
    /// True iff zero `native_unsupported`, zero `policy_selection_required`, and zero
    /// `upstream_equivalence_unconfirmed` gaps remain.
    pub upstream_equivalence_confirmed: bool,
    /// Strictly `native_executable && upstream_equivalence_confirmed` (fail-closed parity gate).
    pub compatible: bool,
    pub deck_dir: String,
    pub deck_sha256: String,
    pub position_sha256: String,
    pub system_id: String,
    pub policies: PreflightPoliciesReport,
    pub energy_origin: EnergyOriginContract,
    pub k_mesh: KMeshContract,
    pub contour: ContourContract,
    pub relativity: RelativityContract,
    pub xc: XcContract,
    pub electrostatics: ElectrostaticsContract,
    pub mixing: MixingContract,
    pub spin_audits: Vec<ComponentSpinAuditReport>,
    pub radius_audits: Vec<ComponentRadiusAuditReport>,
    pub blocking_gaps: Vec<CompatibilityGap>,
    pub native_blocking_gaps: Vec<CompatibilityGap>,
    pub upstream_equivalence_gaps: Vec<CompatibilityGap>,
}

/// Execute `baandi kkr-preflight <DECK_DIR> [--output <JSON>] [--spin-policy ...] [--resampling-policy ...] [--vwn-variant ...]`.
///
/// Defaults strictly to fail-closed policies (`reject_split`, `reject_deficit`, no VWN guess).
/// Distinguishes `native_executable` (zero `native_unsupported` and zero `policy_selection_required`
/// gaps) from `upstream_equivalence_confirmed` (zero gaps of any category) while preserving
/// fail-closed exit code `2` whenever `!compatible`.
pub fn cli_preflight(opts: &KkrPreflightOptions) -> Result<KkrDeckPreflightReport, KkrCliError> {
    let spin_policy = match opts.spin_policy.trim().to_ascii_lowercase().as_str() {
        "reject_split" => StockSpinProjectionPolicy::default(),
        "explicit_average" | "average" => StockSpinProjectionPolicy::ExplicitUnpolarizedAverage,
        "spin_up" => StockSpinProjectionPolicy::SelectSpinUp,
        "spin_down" => StockSpinProjectionPolicy::SelectSpinDown,
        other => {
            return Err(KkrCliError::InvalidInput(format!(
                "unknown --spin-policy '{other}'; expected 'reject_split', 'explicit_average' (or 'average'), 'spin_up', or 'spin_down'"
            )));
        }
    };
    let resampling_policy = match opts.resampling_policy.trim().to_ascii_lowercase().as_str() {
        "reject_deficit" => RadialResamplingPolicy::default(),
        "explicit_constant_extension" | "constant_boundary" => {
            RadialResamplingPolicy::ExplicitConstantBoundaryExtension
        }
        other => {
            return Err(KkrCliError::InvalidInput(format!(
                "unknown --resampling-policy '{other}'; expected 'reject_deficit' or 'explicit_constant_extension' (or 'constant_boundary')"
            )));
        }
    };
    let declared_vwn_variant = match opts.vwn_variant.as_deref() {
        None => None,
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "vwn5" | "lda_vwn5" => Some("vwn5".to_string()),
            "vwn_rpa" | "lda_vwn_rpa" => Some("vwn_rpa".to_string()),
            other => {
                return Err(KkrCliError::InvalidInput(format!(
                    "unknown --vwn-variant '{other}'; expected 'vwn5' or 'vwn_rpa'"
                )));
            }
        },
    };

    let i_new_path = opts.deck_dir.join("i_new");
    let pos_path = opts.deck_dir.join("position.dat");
    let mut pf = parse_kkr_deck_preflight_files(&i_new_path, &pos_path)
        .map_err(|e| KkrCliError::InvalidInput(e.to_string()))?;

    // If the user explicitly declared a VWN variant via CLI flag, resolve ONLY VwnVariantAmbiguous.
    if let Some(ref variant) = declared_vwn_variant
        && pf.xc.vwn_variant_unspecified
    {
        pf.xc.vwn_variant_unspecified = false;
        pf.xc.normalized = format!("lda_{variant}");
        pf.blocking_gaps
            .retain(|g| g.code != CompatibilityGapCode::VwnVariantAmbiguous);
    }

    let mut spin_audits = Vec::new();
    let mut radius_audits = Vec::new();

    for comp in &pf.components {
        let Some(ref pot_name) = comp.potential_file else {
            continue;
        };
        let pot_path = opts.deck_dir.join(pot_name);
        if !pot_path.is_file() {
            continue;
        }
        let stock = parse_stock_mt_potential_file(&pot_path).map_err(|e| {
            KkrCliError::InvalidInput(format!(
                "stock potential '{}' for component '{}': {e}",
                pot_path.display(),
                comp.label
            ))
        })?;

        match project_stock_potential_nonmagnetic(&stock, spin_policy) {
            Ok(projected) => {
                spin_audits.push(ComponentSpinAuditReport {
                    label: comp.label.clone(),
                    potential_file: pot_name.clone(),
                    accepted: true,
                    audit: Some(projected.audit.clone()),
                    rejection_reason: None,
                });
                let target_ndivin = pf.ndivin.max(4);
                match resample_log_radial_grid(
                    &projected,
                    pf.r_ws_bohr,
                    target_ndivin,
                    resampling_policy,
                ) {
                    Ok(resampled) => {
                        radius_audits.push(ComponentRadiusAuditReport {
                            label: comp.label.clone(),
                            potential_file: pot_name.clone(),
                            accepted: true,
                            audit: Some(resampled.resampling_audit),
                            rejection_reason: None,
                        });
                    }
                    Err(DeckAdapterError::RadiusDeficitRejected {
                        stock_r_max_bohr,
                        target_r_ws_bohr,
                        tol_bohr,
                    }) => {
                        let detail = format!(
                            "component '{}' stock r_max={stock_r_max_bohr:.6} Bohr < target R_WS={target_r_ws_bohr:.6} Bohr (tol={tol_bohr:.3e})",
                            comp.label
                        );
                        pf.blocking_gaps.push(CompatibilityGap::new(
                            CompatibilityGapCode::StockRadiusDeficit,
                            detail.clone(),
                        ));
                        radius_audits.push(ComponentRadiusAuditReport {
                            label: comp.label.clone(),
                            potential_file: pot_name.clone(),
                            accepted: false,
                            audit: None,
                            rejection_reason: Some(detail),
                        });
                    }
                    Err(e) => return Err(KkrCliError::InvalidInput(e.to_string())),
                }
            }
            Err(DeckAdapterError::SplitSpinChannelRejected {
                max_abs_v_diff_ha,
                max_abs_rv_diff_ha_bohr,
                split_tol_ha,
            }) => {
                let detail = format!(
                    "component '{}' stock potential has split nspin=2 channels (max|V_up-V_dn|={max_abs_v_diff_ha:.6e} Ha, max|r*(V_up-V_dn)|={max_abs_rv_diff_ha_bohr:.6e} Ha*Bohr > tol={split_tol_ha:.3e} Ha)",
                    comp.label
                );
                pf.blocking_gaps.push(CompatibilityGap::new(
                    CompatibilityGapCode::StockSpinChannelSplit,
                    detail.clone(),
                ));
                spin_audits.push(ComponentSpinAuditReport {
                    label: comp.label.clone(),
                    potential_file: pot_name.clone(),
                    accepted: false,
                    audit: None,
                    rejection_reason: Some(detail),
                });
            }
            Err(e) => return Err(KkrCliError::InvalidInput(e.to_string())),
        }
    }

    pf.recompute_status();
    let report = KkrDeckPreflightReport {
        schema_version: config::KKR_INPUT_SCHEMA_VERSION,
        native_executable: pf.native_executable,
        upstream_equivalence_confirmed: pf.upstream_equivalence_confirmed,
        compatible: pf.compatible,
        deck_dir: opts.deck_dir.display().to_string(),
        deck_sha256: pf.deck_sha256,
        position_sha256: pf.position_sha256,
        system_id: pf.system_id,
        policies: PreflightPoliciesReport {
            spin_policy,
            resampling_policy,
            declared_vwn_variant,
        },
        energy_origin: pf.energy_origin,
        k_mesh: pf.k_mesh,
        contour: pf.contour,
        relativity: pf.relativity,
        xc: pf.xc,
        electrostatics: pf.electrostatics,
        mixing: pf.mixing,
        spin_audits,
        radius_audits,
        blocking_gaps: pf.blocking_gaps,
        native_blocking_gaps: pf.native_blocking_gaps,
        upstream_equivalence_gaps: pf.upstream_equivalence_gaps,
    };

    let mut json = serde_json::to_string_pretty(&report)
        .map_err(|e| KkrCliError::Io(format!("failed to serialize preflight report: {e}")))?;
    json.push('\n');

    if let Some(ref out_path) = opts.output {
        let parent = out_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = out_path
            .file_name()
            .and_then(|n| n.to_str())
            .ok_or_else(|| {
                KkrCliError::InvalidInput(format!("invalid --output path '{}'", out_path.display()))
            })?;
        output::write_files_transactional(parent, &[(file_name, json.as_bytes())])?;
    } else {
        print!("{json}");
    }

    if !report.compatible {
        return Err(KkrCliError::Unsupported(format!(
            "KKR deck preflight found {} blocking compatibility gap(s) (native_executable={}, upstream_equivalence_confirmed={}, native_blocking_gaps={}, upstream_equivalence_gaps={})",
            report.blocking_gaps.len(),
            report.native_executable,
            report.upstream_equivalence_confirmed,
            report.native_blocking_gaps.len(),
            report.upstream_equivalence_gaps.len(),
        )));
    }
    Ok(report)
}
