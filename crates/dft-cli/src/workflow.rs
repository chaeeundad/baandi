//! Shared typed multi-stage TOML workflow planner, cache, and stage adapter contract.
//!
//! Architecture & ownership boundary (`docs/architecture/shared-toml-workflows.md`):
//! - This module owns the shared normalized workflow plan, deterministic IDs,
//!   fail-closed artifact certification/caching, explicit named sample sweeps
//!   (no implicit Cartesian expansion), and the generic [`WorkflowStageAdapter`]
//!   trait used by all stages.
//! - Built-in demonstrator adapters cover `scf -> bands` and `scf -> dos`,
//!   delegating directly to `crate::bands::execute_with_scf` and
//!   `crate::dos::execute_with_scf` (zero duplicate numerical engines).
//! - Downstream task families (e.g., future NEGF transport adapters owned by
//!   the NEGF session) plug into [`StageRegistry`] via [`WorkflowStageAdapter`]
//!   without duplicating shared dispatcher or cache-validation logic.

use crate::{
    bands::{self, Context as PostScfContext, Scf, err},
    config::{Config, SymmetryMode},
    dos,
    driver_select::Command as DriverCommand,
    run::{RunError, reference_profile, sha256},
};
use dft_physics::data::Array3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest as _, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read as _, Write as _},
    path::{Path, PathBuf},
    sync::OnceLock,
};

pub const PRODUCER_IDENTITY_SCHEMA_VERSION: u32 = 1;
pub const WORKFLOW_PLAN_SCHEMA_VERSION: u32 = 1;
pub const WORKFLOW_RESULT_SCHEMA_VERSION: u32 = 1;
pub const SCF_ARTIFACT_SCHEMA_VERSION: u32 = 2;
pub const SCF_ARTIFACT_KIND: &str = "baandi_workflow_scf_state_v2";
const LEGACY_SCF_ARTIFACT_KIND_V1: &str = "baandi_workflow_scf_state_v1";

// ---------------------------------------------------------------------------
// Strict Producer Identity Policy (shared across core workflow & downstream adapters)
// ---------------------------------------------------------------------------

/// Build-time git working-tree state embedded into [`ProducerIdentity`].
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SourceTreeState {
    /// Clean git commit checkout (no tracked modifications or untracked workspace sources).
    Clean,
    /// Git checkout with local modifications; cross-run cache is strictly isolated to
    /// the exact compiled binary (`executable_sha256`) and never shareable with clean builds.
    Dirty,
    /// Built outside a git working tree or git metadata unavailable; cross-run persistent
    /// cache (`workflow.cache = "reuse"`) fails closed (use `workflow.cache = "off"`).
    Unknown,
}

impl SourceTreeState {
    pub fn name(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Dirty => "dirty",
            Self::Unknown => "unknown",
        }
    }

    fn parse_build_state(raw: &str) -> Self {
        match raw {
            "clean" => Self::Clean,
            "dirty" => Self::Dirty,
            _ => Self::Unknown,
        }
    }
}

/// Strict build/producer identity stamped into normalized plans, workflow results,
/// and every persistent stage artifact (`baandi_workflow_scf_state_v2` and future
/// downstream adapters such as `%4` NEGF).
///
/// Policy:
/// - **Same-build reuse**: every field (including `git_commit`, `source_tree_state`,
///   sorted Cargo `features`, `backend`, `target`, `profile`, `rustc_version`, and
///   live `executable_sha256`) enters both the SCF fingerprint (`scf_id`) and the
///   artifact manifest. Two builds sharing the same `CARGO_PKG_VERSION` can never
///   silently reuse each other's cached SCF state.
/// - **Clean commit vs dirty/feature isolation**: clean commits, dirty trees, and
///   different feature sets produce distinct fingerprints and are never cross-reusable.
/// - **Fail-closed unknown/old/tampered rejection**: legacy `code_version`-only v1
///   artifacts, unknown git provenance (`git_commit = "unknown"` / `source_tree_state = "unknown"`),
///   malformed digests, or any tampered producer field fail closed with exit code `5`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ProducerIdentity {
    pub producer_schema_version: u32,
    pub package_name: String,
    pub package_version: String,
    pub git_commit: String,
    pub source_tree_state: SourceTreeState,
    pub features: Vec<String>,
    pub backend: String,
    pub target: String,
    pub profile: String,
    pub rustc_version: String,
    pub executable_sha256: String,
}

fn is_lowercase_hex(s: &str, expected_len: usize) -> bool {
    s.len() == expected_len
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_valid_feature_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

fn hash_executable_streaming(path: &Path) -> std::io::Result<String> {
    let mut file = fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let n = match file.read(&mut buffer) {
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            other => other?,
        };
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn current_executable_sha256() -> Result<String, String> {
    static EXE_SHA: OnceLock<Result<String, String>> = OnceLock::new();
    EXE_SHA
        .get_or_init(|| {
            let exe = std::env::current_exe().map_err(|e| {
                format!("unable to locate running executable for producer identity: {e}")
            })?;
            let digest = hash_executable_streaming(&exe).map_err(|e| {
                format!(
                    "unable to hash running executable {} for producer identity: {e}",
                    exe.display()
                )
            })?;
            if !is_lowercase_hex(&digest, 64) {
                return Err("internal error: invalid executable SHA-256 digest".into());
            }
            Ok(digest)
        })
        .clone()
}

impl ProducerIdentity {
    /// Deterministic SHA-256 fingerprint of this producer identity record.
    pub fn fingerprint_sha256(&self) -> Result<String, String> {
        let bytes =
            serde_json::to_vec(self).map_err(|e| format!("serialize producer identity: {e}"))?;
        Ok(sha256(&bytes))
    }

    /// Relevant external dynamic numerical/parallel runtimes linked into this build
    /// whose loaded shared-library bytes are not verified by `executable_sha256`.
    ///
    /// - `"mkl"`: dynamic Intel MKL (`libmkl_intel_lp64.so` / `libmkl_sequential.so` /
    ///   `libmkl_core.so`, linked by features `mkl` or `dgemm-timers` via `dft-mkl/build.rs`).
    /// - `"mpi"`: dynamic Open MPI (`libmpi.so`, linked by feature `mpi` via `dft-mpi/build.rs`).
    ///
    /// Minimal conservative gate for BAANDI's optional external numerical/parallel runtimes;
    /// does not claim to fingerprint the entire OS/libc/libm/dynamic-loader graph.
    pub fn unverified_external_runtimes(&self) -> Vec<&'static str> {
        let mut runtimes = Vec::new();
        if self.backend == "mkl"
            || self
                .features
                .iter()
                .any(|f| f == "mkl" || f == "dgemm-timers")
        {
            runtimes.push("mkl");
        }
        if self.features.iter().any(|f| f == "mpi") {
            runtimes.push("mpi");
        }
        runtimes
    }

    /// Explicit diagnostic explaining why cross-invocation persistent SCF caching is
    /// disabled for this producer, or `None` when the build uses only the verified
    /// pure-Rust `faer` numerical path (no dynamically linked `mkl` or `mpi` runtime).
    pub fn persistent_cache_runtime_block_reason(&self) -> Option<String> {
        let runtimes = self.unverified_external_runtimes();
        if runtimes.is_empty() {
            None
        } else {
            Some(format!(
                "cross-invocation persistent SCF cache reuse is disabled because this build links unverified external dynamic numerical/parallel runtime(s) [{}]; in-memory SCF sharing within this invocation remains enabled",
                runtimes.join(", ")
            ))
        }
    }

    /// Validate static build-provenance fields (commit, tree state, features, backend,
    /// target, profile, rustc, executable SHA-256) independently of the external-runtime gate.
    pub fn validate_provenance_fields(&self) -> Result<(), String> {
        if self.producer_schema_version != PRODUCER_IDENTITY_SCHEMA_VERSION {
            return Err(format!(
                "unsupported producer_schema_version {} (expected {})",
                self.producer_schema_version, PRODUCER_IDENTITY_SCHEMA_VERSION
            ));
        }
        if self.package_name.is_empty() || self.package_name == "unknown" {
            return Err(format!("invalid package_name {:?}", self.package_name));
        }
        if self.package_version.is_empty() || self.package_version == "unknown" {
            return Err(format!(
                "invalid package_version {:?}",
                self.package_version
            ));
        }
        if !is_lowercase_hex(&self.git_commit, 40) {
            return Err(format!(
                "unknown or invalid git_commit {:?} (expected 40 lowercase hex characters)",
                self.git_commit
            ));
        }
        if self.source_tree_state == SourceTreeState::Unknown {
            return Err(
                "unknown source_tree_state (persistent cache requires a known clean or dirty git checkout)"
                    .into(),
            );
        }
        for feat in &self.features {
            if !is_valid_feature_name(feat) {
                return Err(format!("invalid cargo feature name {feat:?}"));
            }
        }
        if self.features.windows(2).any(|w| w[0] >= w[1]) {
            return Err(
                "non-canonical producer feature list (must be strictly sorted and deduplicated)"
                    .into(),
            );
        }
        if !matches!(self.backend.as_str(), "mkl" | "faer") {
            return Err(format!(
                "unknown numerical backend {:?} (expected \"mkl\" or \"faer\")",
                self.backend
            ));
        }
        if self.target.is_empty() || self.target == "unknown" {
            return Err(format!("unknown target triple {:?}", self.target));
        }
        if self.profile.is_empty() || self.profile == "unknown" {
            return Err(format!("unknown build profile {:?}", self.profile));
        }
        if self.rustc_version.is_empty() || self.rustc_version == "unknown" {
            return Err(format!("unknown rustc_version {:?}", self.rustc_version));
        }
        if !is_lowercase_hex(&self.executable_sha256, 64) {
            return Err(format!(
                "unknown or invalid executable_sha256 {:?} (expected 64 lowercase hex characters)",
                self.executable_sha256
            ));
        }
        Ok(())
    }

    /// Validate that this producer identity carries complete, known, non-tampered
    /// build provenance AND no unverified external dynamic numerical/parallel runtime,
    /// making it eligible for persistent cross-invocation artifact caching.
    pub fn validate_for_persistent_cache(&self) -> Result<(), String> {
        self.validate_provenance_fields()?;
        if let Some(reason) = self.persistent_cache_runtime_block_reason() {
            return Err(reason);
        }
        Ok(())
    }
}

/// Fail-closed check that `candidate` (e.g. from an on-disk cache manifest) carries
/// qualified build provenance and matches `expected` (the running binary) on every field.
pub fn validate_same_producer(
    expected: &ProducerIdentity,
    candidate: &ProducerIdentity,
) -> Result<(), String> {
    expected
        .validate_for_persistent_cache()
        .map_err(|e| format!("running binary producer identity is not cache-qualified: {e}"))?;
    candidate
        .validate_for_persistent_cache()
        .map_err(|e| format!("cached artifact producer identity is invalid/unknown: {e}"))?;

    let mut diffs = Vec::new();
    if expected.package_name != candidate.package_name {
        diffs.push(format!(
            "package_name ({:?} != {:?})",
            candidate.package_name, expected.package_name
        ));
    }
    if expected.package_version != candidate.package_version {
        diffs.push(format!(
            "package_version ({:?} != {:?})",
            candidate.package_version, expected.package_version
        ));
    }
    if expected.git_commit != candidate.git_commit {
        diffs.push(format!(
            "git_commit ({} != {})",
            candidate.git_commit, expected.git_commit
        ));
    }
    if expected.source_tree_state != candidate.source_tree_state {
        diffs.push(format!(
            "source_tree_state ({} != {})",
            candidate.source_tree_state.name(),
            expected.source_tree_state.name()
        ));
    }
    if expected.features != candidate.features {
        diffs.push(format!(
            "features ({:?} != {:?})",
            candidate.features, expected.features
        ));
    }
    if expected.backend != candidate.backend {
        diffs.push(format!(
            "backend ({:?} != {:?})",
            candidate.backend, expected.backend
        ));
    }
    if expected.target != candidate.target {
        diffs.push(format!(
            "target ({:?} != {:?})",
            candidate.target, expected.target
        ));
    }
    if expected.profile != candidate.profile {
        diffs.push(format!(
            "profile ({:?} != {:?})",
            candidate.profile, expected.profile
        ));
    }
    if expected.rustc_version != candidate.rustc_version {
        diffs.push(format!(
            "rustc_version ({:?} != {:?})",
            candidate.rustc_version, expected.rustc_version
        ));
    }
    if expected.executable_sha256 != candidate.executable_sha256 {
        diffs.push(format!(
            "executable_sha256 ({} != {})",
            candidate.executable_sha256, expected.executable_sha256
        ));
    }
    if !diffs.is_empty() {
        return Err(format!(
            "producer identity mismatch (same-build reuse required): {}",
            diffs.join(", ")
        ));
    }
    Ok(())
}

/// Resolve the strict [`ProducerIdentity`] of the currently executing binary.
pub fn current_producer_identity() -> Result<ProducerIdentity, String> {
    let executable_sha256 = current_executable_sha256()?;
    let mut features: Vec<String> = env!("DFT_CARGO_FEATURES")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect();
    // Reflect transitive / workspace-unified optional dynamic runtimes too
    // (e.g. `--features dft-mpi/mpi` or `--features dft-numerics/mkl`).
    if dft_numerics::MKL_BACKEND {
        features.push("mkl".to_owned());
    }
    if dft_mpi::MPI_ENABLED {
        features.push("mpi".to_owned());
    }
    if dft_numerics::CUDA_BACKEND {
        features.push("cuda".to_owned());
    }
    features.sort();
    features.dedup();
    Ok(ProducerIdentity {
        producer_schema_version: PRODUCER_IDENTITY_SCHEMA_VERSION,
        package_name: env!("CARGO_PKG_NAME").to_owned(),
        package_version: env!("CARGO_PKG_VERSION").to_owned(),
        git_commit: env!("DFT_GIT_COMMIT").to_ascii_lowercase(),
        source_tree_state: SourceTreeState::parse_build_state(env!("DFT_GIT_STATE")),
        features,
        backend: if dft_numerics::MKL_BACKEND {
            "mkl".to_owned()
        } else {
            "faer".to_owned()
        },
        target: env!("DFT_TARGET").to_owned(),
        profile: env!("DFT_PROFILE").to_owned(),
        rustc_version: env!("DFT_RUSTC_VERSION").to_owned(),
        executable_sha256,
    })
}

// ---------------------------------------------------------------------------
// Typed TOML schema structs (`[workflow]`, `[[workflow.stages]]`, `[[workflow.samples]]`)
// ---------------------------------------------------------------------------

/// Artifact cache policy for a workflow run.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "kebab-case")]
pub enum WorkflowCacheMode {
    /// Persist certified SCF artifacts under `cache_dir/<scf_id>/` and reuse
    /// them across stages, samples, and runs after strict fail-closed validation.
    #[default]
    Reuse,
    /// Share certified SCF states only in memory within this workflow process;
    /// never read from or write to `cache_dir`.
    Off,
}

impl WorkflowCacheMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Reuse => "reuse",
            Self::Off => "off",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "reuse" => Ok(Self::Reuse),
            "off" => Ok(Self::Off),
            _ => Err(format!(
                "invalid workflow cache mode {s:?}: expected \"reuse\" or \"off\""
            )),
        }
    }
}

/// Supported stage kinds in the shared workflow demonstrator.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[serde(rename_all = "kebab-case")]
pub enum WorkflowStageKind {
    Scf,
    Bands,
    Dos,
}

impl WorkflowStageKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Scf => "scf",
            Self::Bands => "bands",
            Self::Dos => "dos",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "scf" => Ok(Self::Scf),
            "bands" => Ok(Self::Bands),
            "dos" => Ok(Self::Dos),
            _ => Err(format!(
                "unsupported workflow stage kind {s:?}: supported kinds in workflow v1 are \"scf\", \"bands\", \"dos\""
            )),
        }
    }
}

/// One explicit stage declared under `[[workflow.stages]]`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkflowStageSpec {
    /// Unique ASCII stage identifier (`[A-Za-z0-9_-]{1,64}`).
    pub id: String,
    /// Stage kind (`scf`, `bands`, `dos`).
    pub kind: WorkflowStageKind,
    /// Upstream stage `id` that produces the required certified artifact.
    /// Required for `bands` and `dos`; forbidden for `scf`.
    #[serde(default)]
    pub depends_on: Option<String>,
    /// Optional relative output subdirectory under the run/sample root
    /// (default: `stages/<id>`; must not contain `.`, `..`, or root prefixes).
    #[serde(default)]
    pub output_subdir: Option<String>,
    /// Optional `bands.nbands` override (valid on `kind = "bands"` only).
    #[serde(default)]
    pub bands_nbands: Option<usize>,
    /// Optional `bands.points_per_segment` override (valid on `kind = "bands"` only).
    #[serde(default)]
    pub bands_points_per_segment: Option<usize>,
    /// Optional `dos.dos_kgrid` override (valid on `kind = "dos"` only).
    #[serde(default)]
    pub dos_kgrid: Option<[usize; 3]>,
    /// Optional `dos.sigma_ev` override in eV (valid on `kind = "dos"` only).
    #[serde(default)]
    pub dos_sigma_ev: Option<f64>,
    /// Optional `dos.spacing_ev` override in eV (valid on `kind = "dos"` only).
    #[serde(default)]
    pub dos_spacing_ev: Option<f64>,
    /// Optional `dos.nbands` override (valid on `kind = "dos"` only).
    #[serde(default)]
    pub dos_nbands: Option<usize>,
}

/// One explicit named sample / parameter override under `[[workflow.samples]]`.
///
/// No implicit Cartesian expansion is ever performed: each entry executes once
/// into its own distinct output tree `<output_dir>/samples/<id>/`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkflowSampleSpec {
    /// Unique ASCII sample identifier (`[A-Za-z0-9_-]{1,64}`).
    pub id: String,
    /// Optional `basis.ecutwfc_ry` override in Ry (changes SCF physics -> distinct `scf_id`).
    #[serde(default)]
    pub ecutwfc_ry: Option<f64>,
    /// Optional `basis.kgrid` override (clears explicit `basis.kpoints`; changes SCF physics -> distinct `scf_id`).
    #[serde(default)]
    pub kgrid: Option<[usize; 3]>,
    /// Optional `bands.nbands` override (same SCF physics -> reuses certified SCF artifact).
    #[serde(default)]
    pub bands_nbands: Option<usize>,
    /// Optional `bands.points_per_segment` override (same SCF physics -> reuses certified SCF artifact).
    #[serde(default)]
    pub bands_points_per_segment: Option<usize>,
    /// Optional `dos.dos_kgrid` override (same SCF physics -> reuses certified SCF artifact).
    #[serde(default)]
    pub dos_kgrid: Option<[usize; 3]>,
    /// Optional `dos.sigma_ev` override in eV (same SCF physics -> reuses certified SCF artifact).
    #[serde(default)]
    pub dos_sigma_ev: Option<f64>,
    /// Optional `dos.spacing_ev` override in eV (same SCF physics -> reuses certified SCF artifact).
    #[serde(default)]
    pub dos_spacing_ev: Option<f64>,
    /// Optional `dos.nbands` override (same SCF physics -> reuses certified SCF artifact).
    #[serde(default)]
    pub dos_nbands: Option<usize>,
}

/// The `[workflow]` TOML table.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct WorkflowConfig {
    /// Artifact cache mode: `"reuse"` (default) or `"off"`.
    #[serde(default)]
    pub cache: WorkflowCacheMode,
    /// Optional explicit directory for immutable content-addressed stage artifacts
    /// (default: `<output.directory>/.workflow-cache`).
    #[serde(default)]
    pub cache_dir: Option<PathBuf>,
    /// Explicit ordered stage definitions (`[[workflow.stages]]`).
    pub stages: Vec<WorkflowStageSpec>,
    /// Optional explicit named samples (`[[workflow.samples]]`); no Cartesian product.
    #[serde(default)]
    pub samples: Vec<WorkflowSampleSpec>,
}

// ---------------------------------------------------------------------------
// Generic Stage Adapter Contract (shared boundary with downstream adapters e.g. %4 NEGF)
// ---------------------------------------------------------------------------

/// Upstream artifact families produced by shared workflow stages.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum UpstreamArtifactKind {
    CertifiedScf,
}

/// Immutable reference to a certified stage artifact.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct StageArtifactRef {
    pub artifact_id: String,
    pub artifact_kind: String,
    pub fingerprint_sha256: String,
    pub producer_fingerprint_sha256: String,
    pub density_sha256: String,
    pub cache_path: Option<String>,
}

/// Cache reuse disposition recorded for every executed stage.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CacheStatus {
    Computed,
    ReusedInRun,
    ReusedFromCache,
}

/// Read-only context handed to an adapter during zero-compute preflight validation.
pub struct StageValidationContext<'a> {
    pub stage: &'a WorkflowStageSpec,
    pub config: &'a Config,
    pub cell: &'a dft_geometry::Cell,
    pub scf_fingerprint_sha256: &'a str,
    pub producer: &'a ProducerIdentity,
}

/// Context handed to an adapter during stage execution.
pub struct StageExecutionContext<'a> {
    pub input_path: &'a Path,
    pub input_hash: &'a str,
    pub effective_config: Config,
    pub output_dir: &'a Path,
    pub stage_plan: &'a NormalizedStagePlan,
    pub producer: &'a ProducerIdentity,
}

/// Summary returned by an executed stage adapter.
#[derive(Clone, Debug, Serialize)]
pub struct StageOutcome {
    pub stage_instance_id: String,
    pub stage_id: String,
    pub sample_id: Option<String>,
    pub kind: WorkflowStageKind,
    pub scf_id: String,
    pub stage_fingerprint_sha256: String,
    pub cache_status: CacheStatus,
    pub output_dir: String,
    pub primary_outputs: Vec<String>,
    pub artifact: Option<StageArtifactRef>,
}

/// Generic stage adapter trait shared across built-in stages (`scf`, `bands`, `dos`)
/// and future external-session adapters (such as NEGF transport owned by session `%4`).
///
/// Ownership rule:
/// - The shared workflow engine owns DAG normalization, deterministic IDs,
///   sample fan-out (explicit only), artifact immutability, cache validation,
///   and manifest I/O.
/// - Each stage adapter owns stage-specific option validation, upstream artifact
///   requirement declaration, and delegating execution to its single underlying
///   numerical engine (never duplicating SCF/NSCF code).
pub trait WorkflowStageAdapter: Send + Sync {
    fn kind(&self) -> WorkflowStageKind;
    fn required_upstream(&self) -> Option<UpstreamArtifactKind>;
    /// Validate stage-specific options and return a canonical JSON summary of
    /// stage-specific parameters for deterministic stage fingerprinting.
    fn validate_stage(&self, ctx: &StageValidationContext<'_>) -> Result<Value, String>;
    /// Execute the stage into `ctx.output_dir`.
    fn execute_stage(
        &self,
        ctx: StageExecutionContext<'_>,
        upstream: Option<&CertifiedScf>,
    ) -> Result<(StageOutcome, Option<CertifiedScf>), RunError>;
}

/// Registry mapping [`WorkflowStageKind`] to its [`WorkflowStageAdapter`].
///
/// Downstream adapters register here rather than modifying shared dispatcher logic.
pub struct StageRegistry {
    adapters: BTreeMap<WorkflowStageKind, Box<dyn WorkflowStageAdapter>>,
}

impl StageRegistry {
    pub fn builtin() -> Self {
        let mut reg = Self {
            adapters: BTreeMap::new(),
        };
        reg.register(Box::new(ScfStageAdapter));
        reg.register(Box::new(BandsStageAdapter));
        reg.register(Box::new(DosStageAdapter));
        reg
    }

    pub fn register(&mut self, adapter: Box<dyn WorkflowStageAdapter>) {
        self.adapters.insert(adapter.kind(), adapter);
    }

    pub fn get(&self, kind: WorkflowStageKind) -> Option<&dyn WorkflowStageAdapter> {
        self.adapters.get(&kind).map(Box::as_ref)
    }
}

// ---------------------------------------------------------------------------
// Normalized Plan & Result Schemas (identical for TOML and CLI)
// ---------------------------------------------------------------------------

/// CLI invocation options for `baandi workflow`.
#[derive(Clone, Debug, Default)]
pub struct CliWorkflowOptions {
    pub output_dir: Option<PathBuf>,
    pub stages: Option<Vec<WorkflowStageKind>>,
    pub cache: Option<WorkflowCacheMode>,
    pub cache_dir: Option<PathBuf>,
    pub plan_only: bool,
    pub json: bool,
}

/// One normalized, deterministically identified stage instance in topological order.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NormalizedStagePlan {
    pub stage_instance_id: String,
    pub stage_id: String,
    pub sample_id: Option<String>,
    pub kind: WorkflowStageKind,
    pub depends_on_instance: Option<String>,
    pub scf_id: String,
    pub scf_fingerprint_sha256: String,
    pub stage_fingerprint_sha256: String,
    pub output_rel: String,
    pub resolved_stage_params: Value,
}

/// Canonical normalized workflow plan produced identically by TOML and CLI.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NormalizedWorkflowPlan {
    pub schema_version: u32,
    pub kind: String,
    pub plan_id: String,
    pub plan_sha256: String,
    pub producer: ProducerIdentity,
    pub producer_fingerprint_sha256: String,
    pub cache_mode: WorkflowCacheMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub persistent_cache_disabled_reason: Option<String>,
    pub cache_dir_rel: String,
    pub output_dir_display: String,
    pub unique_scf_ids: Vec<String>,
    pub sample_ids: Vec<String>,
    pub stages: Vec<NormalizedStagePlan>,
}

/// Final workflow execution record written to `workflow_result.json` and `results.json`.
#[derive(Clone, Debug, Serialize)]
pub struct WorkflowResult {
    pub schema_version: u32,
    pub kind: String,
    pub plan_id: String,
    pub plan_sha256: String,
    pub producer: ProducerIdentity,
    pub producer_fingerprint_sha256: String,
    pub cache_mode: WorkflowCacheMode,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub persistent_cache_disabled_reason: Option<String>,
    pub cache_dir: String,
    pub output_dir: String,
    pub scf_executions_count: usize,
    pub scf_reused_in_run_count: usize,
    pub scf_reused_from_cache_count: usize,
    pub unique_scf_ids: Vec<String>,
    pub stages: Vec<StageOutcome>,
    pub converged: bool,
}

// ---------------------------------------------------------------------------
// Immutable Certified SCF Artifact & Fail-Closed Cache
// ---------------------------------------------------------------------------

/// In-memory + content-addressed certified SCF state shared across downstream stages.
#[derive(Clone)]
pub struct CertifiedScf {
    pub scf_id: String,
    pub scf_fingerprint_sha256: String,
    pub producer: ProducerIdentity,
    pub producer_fingerprint_sha256: String,
    pub density_sha256: String,
    pub grid_dims: [usize; 3],
    pub scf: Scf,
    pub cache_path: Option<PathBuf>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ScfArtifactManifest {
    schema_version: u32,
    kind: String,
    scf_id: String,
    scf_fingerprint_sha256: String,
    producer: ProducerIdentity,
    producer_fingerprint_sha256: String,
    grid_dims: [usize; 3],
    channels: usize,
    occupied: Vec<usize>,
    energy_hartree: f64,
    iterations: usize,
    certified: bool,
    scf_path: Value,
    density_sha256: String,
    density_byte_len: usize,
}

fn density_to_bytes(density: &[Array3<f64>]) -> Vec<u8> {
    let mut out = Vec::new();
    for ch in density {
        out.reserve(ch.len() * 8);
        for &v in ch.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn check_regular_non_symlink(path: &Path) -> Result<(), RunError> {
    let meta = fs::symlink_metadata(path)
        .map_err(|e| err(5, format!("artifact I/O error for {}: {e}", path.display())))?;
    if !meta.file_type().is_file() {
        return Err(err(
            5,
            format!(
                "refusing non-regular or symlink artifact {}",
                path.display()
            ),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta.nlink() > 1 {
            return Err(err(
                5,
                format!("refusing hard-linked artifact {}", path.display()),
            ));
        }
    }
    Ok(())
}

fn atomic_write_new_or_identical(path: &Path, bytes: &[u8]) -> Result<(), RunError> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if !meta.file_type().is_file() {
            return Err(err(
                5,
                format!("refusing non-regular destination {}", path.display()),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.nlink() > 1 {
                return Err(err(
                    5,
                    format!("refusing hard-linked destination {}", path.display()),
                ));
            }
        }
        let existing = fs::read(path)?;
        if existing == bytes {
            return Ok(());
        }
        return Err(err(
            5,
            format!(
                "immutable artifact conflict at {}: existing bytes differ from newly certified payload",
                path.display()
            ),
        ));
    }
    let parent = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("artifact"),
        std::process::id()
    ));
    {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        err(5, format!("atomic commit {}: {e}", path.display()))
    })?;
    Ok(())
}

fn atomic_write_manifest(path: &Path, bytes: &[u8]) -> Result<(), RunError> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if !meta.file_type().is_file() {
            return Err(err(
                5,
                format!(
                    "refusing non-regular manifest destination {}",
                    path.display()
                ),
            ));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if meta.nlink() > 1 {
                return Err(err(
                    5,
                    format!(
                        "refusing hard-linked manifest destination {}",
                        path.display()
                    ),
                ));
            }
        }
    }
    let parent = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let tmp = parent.join(format!(
        ".{}.tmp.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("manifest"),
        std::process::id()
    ));
    {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        err(5, format!("atomic manifest commit {}: {e}", path.display()))
    })?;
    Ok(())
}

fn check_no_preexisting_entries_for_unverified_runtime(
    cache_dir: &Path,
    scf_ids: &[String],
    reason: &str,
) -> Result<(), RunError> {
    for scf_id in scf_ids {
        let entry_dir = cache_dir.join(scf_id);
        match fs::symlink_metadata(&entry_dir) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                return Err(err(
                    5,
                    format!(
                        "workflow cache entry I/O error at {}: {e}",
                        entry_dir.display()
                    ),
                ));
            }
            Ok(_) => {
                return Err(err(
                    5,
                    format!(
                        "refusing pre-existing workflow cache entry {} under unverified external runtime: {reason}; remove or switch cache_dir, or run with workflow.cache = \"off\"",
                        entry_dir.display()
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Fail-closed load of an immutable cached SCF artifact at `<cache_dir>/<scf_id>/`.
///
/// Returns `Ok(None)` ONLY when the cache entry directory does not exist at all.
/// Any partial, corrupted, legacy v1, unknown-producer, mismatched-producer, tampered,
/// or fingerprint-mismatched entry returns `Err(code = 5)` and is NEVER silently
/// ignored or overwritten.
fn load_verified_scf_cache_for_producer(
    cache_dir: &Path,
    expected_scf_id: &str,
    expected_fingerprint: &str,
    current_producer: &ProducerIdentity,
) -> Result<Option<CertifiedScf>, RunError> {
    current_producer
        .validate_for_persistent_cache()
        .map_err(|e| {
            err(
                5,
                format!(
                    "refusing persistent workflow cache reuse with unqualified producer identity: {e}; build from a git checkout or set workflow.cache = \"off\""
                ),
            )
        })?;
    let entry_dir = cache_dir.join(expected_scf_id);
    match fs::symlink_metadata(&entry_dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(err(
                5,
                format!(
                    "workflow cache entry I/O error at {}: {e}",
                    entry_dir.display()
                ),
            ));
        }
        Ok(meta) => {
            if !meta.file_type().is_dir() {
                return Err(err(
                    5,
                    format!(
                        "refusing non-directory or symlink workflow cache entry {}",
                        entry_dir.display()
                    ),
                ));
            }
        }
    }
    let meta_path = entry_dir.join("scf_state.json");
    let dens_path = entry_dir.join("density.bin");
    if !meta_path.exists() || !dens_path.exists() {
        return Err(err(
            5,
            format!(
                "corrupted workflow cache entry {}: missing scf_state.json or density.bin",
                entry_dir.display()
            ),
        ));
    }
    check_regular_non_symlink(&meta_path)?;
    check_regular_non_symlink(&dens_path)?;
    let meta_bytes = fs::read(&meta_path)?;
    // Inspect schema version / kind BEFORE strict struct decoding so legacy v1
    // (`code_version`-only without `producer`) yields an explicit actionable diagnostic.
    let raw_json: Value = serde_json::from_slice(&meta_bytes).map_err(|e| {
        err(
            5,
            format!(
                "corrupted workflow cache manifest {}: {e}",
                meta_path.display()
            ),
        )
    })?;
    let raw_obj = raw_json.as_object().ok_or_else(|| {
        err(
            5,
            format!(
                "corrupted workflow cache manifest {}: root must be a JSON object",
                meta_path.display()
            ),
        )
    })?;
    let raw_version = raw_obj.get("schema_version").and_then(Value::as_u64);
    let raw_kind = raw_obj.get("kind").and_then(Value::as_str);
    if raw_version == Some(1)
        || raw_kind == Some(LEGACY_SCF_ARTIFACT_KIND_V1)
        || (raw_obj.get("producer").is_none() && raw_obj.get("code_version").is_some())
    {
        return Err(err(
            5,
            format!(
                "incompatible legacy workflow cache manifest {} (schema v1 / code_version-only without strict producer identity); recompute into a clean cache directory",
                meta_path.display()
            ),
        ));
    }
    if raw_version != Some(u64::from(SCF_ARTIFACT_SCHEMA_VERSION))
        || raw_kind != Some(SCF_ARTIFACT_KIND)
    {
        return Err(err(
            5,
            format!(
                "incompatible workflow cache schema in {} (version {:?}, kind {:?}; expected version {} kind {:?})",
                meta_path.display(),
                raw_version,
                raw_kind,
                SCF_ARTIFACT_SCHEMA_VERSION,
                SCF_ARTIFACT_KIND
            ),
        ));
    }
    let meta: ScfArtifactManifest = serde_json::from_slice(&meta_bytes).map_err(|e| {
        err(
            5,
            format!(
                "corrupted or unknown-field workflow cache manifest {}: {e}",
                meta_path.display()
            ),
        )
    })?;
    let recomputed_producer_fp = meta.producer.fingerprint_sha256().map_err(|e| err(5, e))?;
    if recomputed_producer_fp != meta.producer_fingerprint_sha256 {
        return Err(err(
            5,
            format!(
                "tampered workflow cache producer fingerprint in {}: expected {}, manifest declared {}",
                meta_path.display(),
                recomputed_producer_fp,
                meta.producer_fingerprint_sha256
            ),
        ));
    }
    validate_same_producer(current_producer, &meta.producer).map_err(|e| {
        err(
            5,
            format!(
                "refusing workflow cache artifact {}: {e}",
                meta_path.display()
            ),
        )
    })?;
    if meta.scf_id != expected_scf_id || meta.scf_fingerprint_sha256 != expected_fingerprint {
        return Err(err(
            5,
            format!(
                "workflow cache fingerprint mismatch in {}: expected {expected_scf_id} ({expected_fingerprint}), found {} ({})",
                meta_path.display(),
                meta.scf_id,
                meta.scf_fingerprint_sha256
            ),
        ));
    }
    if !meta.certified {
        return Err(err(
            5,
            format!(
                "refusing uncertified SCF artifact in {}",
                meta_path.display()
            ),
        ));
    }
    if !meta.energy_hartree.is_finite()
        || meta.channels == 0
        || meta.occupied.len() != meta.channels
        || meta.grid_dims.contains(&0)
    {
        return Err(err(
            5,
            format!(
                "corrupted SCF artifact metadata in {}: invalid energy or channel layout",
                meta_path.display()
            ),
        ));
    }
    let points_per_channel = meta.grid_dims[0]
        .checked_mul(meta.grid_dims[1])
        .and_then(|v| v.checked_mul(meta.grid_dims[2]))
        .ok_or_else(|| err(5, "corrupted SCF artifact: grid_dims overflow"))?;
    let expected_bytes = points_per_channel
        .checked_mul(meta.channels)
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| err(5, "corrupted SCF artifact: density_byte_len overflow"))?;
    let raw = fs::read(&dens_path)?;
    if raw.len() != expected_bytes || meta.density_byte_len != expected_bytes {
        return Err(err(
            5,
            format!(
                "corrupted workflow cache density {}: expected {} bytes, found {} (manifest declared {})",
                dens_path.display(),
                expected_bytes,
                raw.len(),
                meta.density_byte_len
            ),
        ));
    }
    let actual_sha = sha256(&raw);
    if actual_sha != meta.density_sha256 {
        return Err(err(
            5,
            format!(
                "corrupted workflow cache density {}: SHA-256 mismatch (expected {}, got {})",
                dens_path.display(),
                meta.density_sha256,
                actual_sha
            ),
        ));
    }
    let mut channels = Vec::with_capacity(meta.channels);
    for ch in 0..meta.channels {
        let mut values = Vec::with_capacity(points_per_channel);
        let base = ch * points_per_channel * 8;
        for i in 0..points_per_channel {
            let offset = base + i * 8;
            let v = f64::from_le_bytes(raw[offset..offset + 8].try_into().unwrap());
            if !v.is_finite() {
                return Err(err(
                    5,
                    format!(
                        "corrupted workflow cache density {}: non-finite value at channel {ch}, index {i}",
                        dens_path.display()
                    ),
                ));
            }
            values.push(v);
        }
        let arr = Array3::from_shape_vec(meta.grid_dims, values)
            .map_err(|e| err(5, format!("corrupted SCF density shape: {e}")))?;
        channels.push(arr);
    }
    Ok(Some(CertifiedScf {
        scf_id: meta.scf_id,
        scf_fingerprint_sha256: meta.scf_fingerprint_sha256,
        producer: meta.producer,
        producer_fingerprint_sha256: meta.producer_fingerprint_sha256,
        density_sha256: meta.density_sha256,
        grid_dims: meta.grid_dims,
        scf: Scf {
            density: channels,
            occupied: meta.occupied,
            energy: meta.energy_hartree,
            iterations: meta.iterations,
            path: meta.scf_path,
            augmented: None,
        },
        cache_path: Some(entry_dir),
    }))
}

fn store_verified_scf_cache_for_producer(
    cache_dir: &Path,
    certified: &CertifiedScf,
    current_producer: &ProducerIdentity,
) -> Result<PathBuf, RunError> {
    validate_same_producer(current_producer, &certified.producer).map_err(|e| {
        err(
            5,
            format!("refusing to persist workflow cache artifact: {e}"),
        )
    })?;
    let expected_producer_fp = current_producer
        .fingerprint_sha256()
        .map_err(|e| err(5, e))?;
    if expected_producer_fp != certified.producer_fingerprint_sha256 {
        return Err(err(
            5,
            "internal error: producer fingerprint mismatch before cache commit",
        ));
    }
    let entry_dir = cache_dir.join(&certified.scf_id);
    fs::create_dir_all(&entry_dir)?;
    let raw = density_to_bytes(&certified.scf.density);
    let actual_sha = sha256(&raw);
    if actual_sha != certified.density_sha256 {
        return Err(err(
            5,
            "internal error: certified SCF density digest mismatch before cache commit",
        ));
    }
    let manifest = ScfArtifactManifest {
        schema_version: SCF_ARTIFACT_SCHEMA_VERSION,
        kind: SCF_ARTIFACT_KIND.to_owned(),
        scf_id: certified.scf_id.clone(),
        scf_fingerprint_sha256: certified.scf_fingerprint_sha256.clone(),
        producer: certified.producer.clone(),
        producer_fingerprint_sha256: certified.producer_fingerprint_sha256.clone(),
        grid_dims: certified.grid_dims,
        channels: certified.scf.density.len(),
        occupied: certified.scf.occupied.clone(),
        energy_hartree: certified.scf.energy,
        iterations: certified.scf.iterations,
        certified: true,
        scf_path: certified.scf.path.clone(),
        density_sha256: certified.density_sha256.clone(),
        density_byte_len: raw.len(),
    };
    let meta_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| err(5, format!("serialize cache: {e}")))?;
    // Commit payload first, then manifest (so a crash before manifest commit is
    // cleanly caught as a missing-manifest corrupted entry, never a half-written valid cache).
    atomic_write_new_or_identical(&entry_dir.join("density.bin"), &raw)?;
    atomic_write_new_or_identical(&entry_dir.join("scf_state.json"), &meta_bytes)?;
    Ok(entry_dir)
}

// ---------------------------------------------------------------------------
// Deterministic Identifiers, Overrides, & Fail-Closed Validation
// ---------------------------------------------------------------------------

fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

fn validate_identifier(kind: &str, id: &str) -> Result<(), String> {
    if id.is_empty() || id.len() > 64 {
        return Err(format!("{kind} id {id:?} must be 1..=64 ASCII characters"));
    }
    if !id
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err(format!(
            "{kind} id {id:?} must contain only ASCII letters, digits, '_' or '-'"
        ));
    }
    Ok(())
}

fn validate_subdir(subdir: &str) -> Result<(), String> {
    if subdir.is_empty() || subdir.len() > 128 {
        return Err(format!(
            "workflow stage output_subdir {subdir:?} must be 1..=128 characters"
        ));
    }
    let path = Path::new(subdir);
    if path.is_absolute() {
        return Err(format!(
            "workflow stage output_subdir {subdir:?} must be relative"
        ));
    }
    let mut comps = 0usize;
    for comp in path.components() {
        match comp {
            std::path::Component::Normal(s) => {
                let s = s.to_str().ok_or_else(|| {
                    format!("workflow stage output_subdir {subdir:?} must be valid UTF-8")
                })?;
                validate_identifier("output_subdir segment", s)?;
                comps += 1;
            }
            _ => {
                return Err(format!(
                    "workflow stage output_subdir {subdir:?} must not contain '.', '..' or root prefixes"
                ));
            }
        }
    }
    if comps == 0 {
        return Err(format!(
            "workflow stage output_subdir {subdir:?} must contain at least one path segment"
        ));
    }
    Ok(())
}

fn lexically_normalize(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

fn check_supported_workflow_physics(config: &Config) -> Result<(), String> {
    if crate::parallel::size() > 1 {
        return Err(
            "workflow: multi-rank MPI execution is not yet qualified for shared TOML workflows; run on 1 rank"
                .into(),
        );
    }
    if config.hubbard.is_some() {
        return Err(
            "workflow: [hubbard] (DFT+U) is not supported in shared workflow stages".into(),
        );
    }
    if config.collinear() {
        return Err(
            "workflow: collinear spin-polarized calculations are not yet qualified for shared workflow caching; use single-stage `baandi bands` / `baandi dos`"
                .into(),
        );
    }
    if config
        .finite_temperature()
        .map_err(|e| e.to_string())?
        .is_some()
    {
        return Err(
            "workflow: Fermi-Dirac smearing is not supported by fixed-occupation Bands/DOS workflow stages"
                .into(),
        );
    }
    if config
        .fixed_chemical_potential_ha()
        .map_err(|e| e.to_string())?
        .is_some()
    {
        return Err(
            "workflow: grand-canonical fixed chemical potential is not supported in workflow stages"
                .into(),
        );
    }
    if config.embedding.is_some() {
        return Err("workflow: [embedding] is not supported in workflow stages".into());
    }
    if config.solvation.is_some() {
        return Err("workflow: [solvation] is not supported in workflow stages".into());
    }
    if config.mixed_basis.is_some() {
        return Err(
            "workflow: [mixed_basis] (PW+AO) is not yet qualified in shared workflow v1; use single-stage `baandi bands` / `baandi dos`"
                .into(),
        );
    }
    if config.scf.as_ref().and_then(|s| s.verify.as_deref()) == Some("off") {
        return Err(
            "workflow: certified SCF artifact sharing requires scf.verify = \"fixed_point\" (remove scf.verify = \"off\")"
                .into(),
        );
    }
    let selection = crate::driver_select::preliminary(config);
    if !selection.reference() {
        return Err(format!(
            "workflow: requires the reference SCF driver (resolved {:?}: {:?})",
            selection.driver, selection.reason
        ));
    }
    Ok(())
}

fn ensure_table<'a>(
    root: &'a mut toml::value::Table,
    key: &str,
) -> Result<&'a mut toml::value::Table, String> {
    let entry = root
        .entry(key.to_owned())
        .or_insert_with(|| toml::Value::Table(toml::value::Table::new()));
    entry
        .as_table_mut()
        .ok_or_else(|| format!("expected [{key}] to be a TOML table"))
}

fn apply_sample_overrides(
    base: &toml::Value,
    sample: &WorkflowSampleSpec,
) -> Result<toml::Value, String> {
    let mut doc = base.clone();
    let root = doc
        .as_table_mut()
        .ok_or_else(|| "input TOML root must be a table".to_owned())?;
    if let Some(ecut) = sample.ecutwfc_ry {
        if !ecut.is_finite() || ecut <= 0.0 {
            return Err(format!(
                "workflow sample {:?}: ecutwfc_ry must be finite and positive",
                sample.id
            ));
        }
        let basis = ensure_table(root, "basis")?;
        basis.remove("cutoff");
        basis.insert("ecutwfc_ry".into(), toml::Value::Float(ecut));
    }
    if let Some(kgrid) = sample.kgrid {
        if kgrid.contains(&0) {
            return Err(format!(
                "workflow sample {:?}: kgrid entries must be positive",
                sample.id
            ));
        }
        let basis = ensure_table(root, "basis")?;
        basis.remove("kpoints");
        basis.insert(
            "kgrid".into(),
            toml::Value::Array(
                kgrid
                    .iter()
                    .map(|&v| toml::Value::Integer(v as i64))
                    .collect(),
            ),
        );
    }
    if sample.bands_nbands.is_some() || sample.bands_points_per_segment.is_some() {
        let bands = ensure_table(root, "bands")?;
        if let Some(nb) = sample.bands_nbands {
            bands.insert("nbands".into(), toml::Value::Integer(nb as i64));
        }
        if let Some(pps) = sample.bands_points_per_segment {
            bands.remove("spacing_inv_bohr");
            bands.insert(
                "points_per_segment".into(),
                toml::Value::Integer(pps as i64),
            );
        }
    }
    if sample.dos_kgrid.is_some()
        || sample.dos_sigma_ev.is_some()
        || sample.dos_spacing_ev.is_some()
        || sample.dos_nbands.is_some()
    {
        let dos = ensure_table(root, "dos")?;
        if let Some(g) = sample.dos_kgrid {
            if g.contains(&0) {
                return Err(format!(
                    "workflow sample {:?}: dos_kgrid entries must be positive",
                    sample.id
                ));
            }
            dos.insert(
                "dos_kgrid".into(),
                toml::Value::Array(g.iter().map(|&v| toml::Value::Integer(v as i64)).collect()),
            );
        }
        if let Some(s) = sample.dos_sigma_ev {
            dos.insert("sigma_ev".into(), toml::Value::Float(s));
        }
        if let Some(sp) = sample.dos_spacing_ev {
            dos.insert("spacing_ev".into(), toml::Value::Float(sp));
        }
        if let Some(nb) = sample.dos_nbands {
            dos.insert("nbands".into(), toml::Value::Integer(nb as i64));
        }
    }
    Ok(doc)
}

fn apply_stage_overrides(
    base: &toml::Value,
    stage: &WorkflowStageSpec,
) -> Result<toml::Value, String> {
    let mut doc = base.clone();
    let root = doc
        .as_table_mut()
        .ok_or_else(|| "input TOML root must be a table".to_owned())?;
    let has_bands = stage.bands_nbands.is_some() || stage.bands_points_per_segment.is_some();
    let has_dos = stage.dos_kgrid.is_some()
        || stage.dos_sigma_ev.is_some()
        || stage.dos_spacing_ev.is_some()
        || stage.dos_nbands.is_some();
    if has_bands && stage.kind != WorkflowStageKind::Bands {
        return Err(format!(
            "workflow stage {:?} (kind {:?}): bands_* overrides are valid only on kind = \"bands\"",
            stage.id,
            stage.kind.name()
        ));
    }
    if has_dos && stage.kind != WorkflowStageKind::Dos {
        return Err(format!(
            "workflow stage {:?} (kind {:?}): dos_* overrides are valid only on kind = \"dos\"",
            stage.id,
            stage.kind.name()
        ));
    }
    if has_bands {
        let bands = ensure_table(root, "bands")?;
        if let Some(nb) = stage.bands_nbands {
            bands.insert("nbands".into(), toml::Value::Integer(nb as i64));
        }
        if let Some(pps) = stage.bands_points_per_segment {
            bands.remove("spacing_inv_bohr");
            bands.insert(
                "points_per_segment".into(),
                toml::Value::Integer(pps as i64),
            );
        }
    }
    if has_dos {
        let dos = ensure_table(root, "dos")?;
        if let Some(g) = stage.dos_kgrid {
            if g.contains(&0) {
                return Err(format!(
                    "workflow stage {:?}: dos_kgrid entries must be positive",
                    stage.id
                ));
            }
            dos.insert(
                "dos_kgrid".into(),
                toml::Value::Array(g.iter().map(|&v| toml::Value::Integer(v as i64)).collect()),
            );
        }
        if let Some(s) = stage.dos_sigma_ev {
            dos.insert("sigma_ev".into(), toml::Value::Float(s));
        }
        if let Some(sp) = stage.dos_spacing_ev {
            dos.insert("spacing_ev".into(), toml::Value::Float(sp));
        }
        if let Some(nb) = stage.dos_nbands {
            dos.insert("nbands".into(), toml::Value::Integer(nb as i64));
        }
    }
    Ok(doc)
}

fn parse_effective_config(doc: &toml::Value, input_path: &Path) -> Result<Config, String> {
    let text = toml::to_string(doc).map_err(|e| format!("re-serialize overridden TOML: {e}"))?;
    Config::parse_at(&text, input_path).map_err(|e| e.to_string())
}

/// Compute the canonical SCF physics + producer fingerprint (independent of
/// `[bands]`, `[dos]`, `[output]`, `[workflow]`, `system.name`, host, or timestamps,
/// but strictly bound to the running binary's [`ProducerIdentity`]).
pub fn compute_scf_fingerprint(
    config: &Config,
    input_path: &Path,
) -> Result<(String, String), String> {
    let producer = current_producer_identity()?;
    compute_scf_fingerprint_with_producer(config, input_path, &producer)
}

/// Deterministic SCF fingerprint parameterized by an explicit [`ProducerIdentity`].
pub fn compute_scf_fingerprint_with_producer(
    config: &Config,
    input_path: &Path,
    producer: &ProducerIdentity,
) -> Result<(String, String), String> {
    let producer_fp = producer.fingerprint_sha256()?;
    let cell = config.cell().map_err(|e| e.to_string())?;
    let a = cell.lattice_columns_bohr();
    let lattice_bits: [[u64; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|j| canonical_f64_bits(a[i][j])));
    let atoms: Vec<Value> = config
        .system
        .atoms
        .iter()
        .map(|atom| {
            json!({
                "species": atom.species,
                "fractional_bits": [
                    canonical_f64_bits(atom.fractional[0]),
                    canonical_f64_bits(atom.fractional[1]),
                    canonical_f64_bits(atom.fractional[2]),
                ]
            })
        })
        .collect();
    let mut upfs_loaded = Vec::new();
    let mut pp_entries = Vec::new();
    for (species, rel_path) in &config.pseudopotentials {
        let full = input_path.parent().unwrap_or(Path::new(".")).join(rel_path);
        let data = fs::read(&full)
            .map_err(|e| format!("pseudopotential {species} ({}): {e}", full.display()))?;
        let text = std::str::from_utf8(&data)
            .map_err(|e| format!("pseudopotential {species} UTF-8: {e}"))?;
        let parsed = dft_upf::parse_upf(text)
            .map_err(|e| format!("pseudopotential {species} ({}): {e}", full.display()))?;
        pp_entries.push(json!({
            "species": species,
            "sha256": sha256(&data),
            "functional": parsed.functional(),
        }));
        upfs_loaded.push(parsed);
    }
    let upf_refs: Vec<_> = upfs_loaded.iter().collect();
    let selection = crate::driver_select::select(
        config,
        crate::driver_select::Mode::Classic,
        DriverCommand::Bands,
        &upf_refs,
    );
    if !selection.reference() {
        return Err(format!(
            "workflow: requires reference SCF driver after UPF resolution (got {:?})",
            selection.driver
        ));
    }
    let options = crate::run::options_for(config, selection).map_err(|e| e.to_string())?;
    let profile = reference_profile(config).map_err(|e| e.to_string())?;
    let kpoints = config.resolved_points().map_err(|e| e.to_string())?;
    let kpts_json: Vec<Value> = kpoints
        .iter()
        .map(|kp| {
            json!({
                "fractional_bits": [
                    canonical_f64_bits(kp.fractional[0]),
                    canonical_f64_bits(kp.fractional[1]),
                    canonical_f64_bits(kp.fractional[2]),
                ],
                "weight_bits": canonical_f64_bits(kp.weight),
            })
        })
        .collect();
    let canonical = json!({
        "schema_version": SCF_ARTIFACT_SCHEMA_VERSION,
        "artifact_kind": SCF_ARTIFACT_KIND,
        "producer": producer,
        "producer_fingerprint_sha256": producer_fp,
        "driver": "reference",
        "lattice_columns_bohr_bits": lattice_bits,
        "atoms": atoms,
        "pseudopotentials": pp_entries,
        "basis": {
            "ecutwfc_ha_bits": canonical_f64_bits(options.cutoff_hartree),
            "ecutrho_ha_bits": options.density_cutoff_hartree.map(canonical_f64_bits),
            "grid_override": options.grid_override,
            "smooth_grid_override": options.smooth_grid_override,
            "time_reversal": config.basis.time_reversal(),
            "kpoints_scf": kpts_json,
        },
        "symmetry": {
            "mode": match config.symmetry.mode {
                SymmetryMode::Off => "off",
                SymmetryMode::Auto => "auto",
            },
            "density_group": format!("{:?}", config.symmetry.density_group),
            "tolerance_bohr_bits": canonical_f64_bits(config.symmetry.tolerance_bohr),
        },
        "xc": {
            "functional": options.functional.name(),
            "pw92_prefactor": format!("{:?}", options.pw92_prefactor),
            "negative_density": config.xc.negative_density,
            "compat_mode": config.compat.mode,
            "pseudo_local_mesh": config.pseudo.local_mesh,
            "pseudo_radial_even_rule": config.pseudo.radial_even_rule,
        },
        "scf": {
            "max_iterations": options.max_iterations,
            "bands": options.bands,
            "extra_bands": options.extra_bands,
            "eigen_tolerance_bits": canonical_f64_bits(options.eigen_tolerance),
            "davidson_max_iterations": options.davidson_max_iterations,
            "davidson_subspace": options.davidson_subspace,
            "verification": options.verification.name(),
            "gamma_real": format!("{:?}", options.gamma_real),
            "seed": options.seed,
            "profile_beta_bits": canonical_f64_bits(profile.beta),
            "profile_history": profile.history,
            "profile_threshold_ry_bits": canonical_f64_bits(profile.threshold_ry),
            "profile_preconditioning": format!("{:?}", profile.preconditioning),
            "start_wavefunctions": config
                .scf
                .as_ref()
                .and_then(|s| s.start_wavefunctions.as_deref())
                .unwrap_or("atomic"),
            "start_density": config
                .scf
                .as_ref()
                .and_then(|s| s.start_density.as_deref())
                .unwrap_or("atomic"),
        },
    });
    let bytes = serde_json::to_vec(&canonical).map_err(|e| e.to_string())?;
    let fp = sha256(&bytes);
    let scf_id = format!("scf_{}", &fp[..16]);
    Ok((scf_id, fp))
}

// ---------------------------------------------------------------------------
// Built-in Stage Adapters (zero duplicate numerical engines)
// ---------------------------------------------------------------------------

struct ScfStageAdapter;
impl WorkflowStageAdapter for ScfStageAdapter {
    fn kind(&self) -> WorkflowStageKind {
        WorkflowStageKind::Scf
    }
    fn required_upstream(&self) -> Option<UpstreamArtifactKind> {
        None
    }
    fn validate_stage(&self, ctx: &StageValidationContext<'_>) -> Result<Value, String> {
        if ctx.stage.depends_on.is_some() {
            return Err(format!(
                "workflow stage {:?} (kind \"scf\"): scf stages must not declare depends_on",
                ctx.stage.id
            ));
        }
        Ok(json!({
            "kind": "scf",
            "scf_fingerprint_sha256": ctx.scf_fingerprint_sha256,
        }))
    }
    fn execute_stage(
        &self,
        ctx: StageExecutionContext<'_>,
        _upstream: Option<&CertifiedScf>,
    ) -> Result<(StageOutcome, Option<CertifiedScf>), RunError> {
        let post_ctx = PostScfContext::load_postscf_from_config(
            ctx.effective_config,
            ctx.input_path,
            ctx.input_hash.to_owned(),
            Some(ctx.output_dir),
            DriverCommand::Bands,
            &["scf_stage.json", "results.json"],
        )?;
        let scf = post_ctx.scf()?;
        let verified_ok = scf.path["verified"].as_bool() == Some(true)
            || scf.path["certified"].as_bool() == Some(true);
        if !verified_ok {
            return Err(err(
                4,
                format!(
                    "workflow: SCF finished without passing fixed-point verification (path={}); refusing to certify or cache unverified state",
                    scf.path
                ),
            ));
        }
        let (nx, ny, nz) = scf.density[0].dim();
        let grid_dims = [nx, ny, nz];
        let raw = density_to_bytes(&scf.density);
        let density_sha256 = sha256(&raw);
        let producer_fingerprint_sha256 =
            ctx.producer.fingerprint_sha256().map_err(|e| err(5, e))?;
        let certified = CertifiedScf {
            scf_id: ctx.stage_plan.scf_id.clone(),
            scf_fingerprint_sha256: ctx.stage_plan.scf_fingerprint_sha256.clone(),
            producer: ctx.producer.clone(),
            producer_fingerprint_sha256: producer_fingerprint_sha256.clone(),
            density_sha256: density_sha256.clone(),
            grid_dims,
            scf,
            cache_path: None,
        };
        write_scf_stage_summary(ctx.output_dir, &certified, CacheStatus::Computed)?;
        let outcome = StageOutcome {
            stage_instance_id: ctx.stage_plan.stage_instance_id.clone(),
            stage_id: ctx.stage_plan.stage_id.clone(),
            sample_id: ctx.stage_plan.sample_id.clone(),
            kind: WorkflowStageKind::Scf,
            scf_id: certified.scf_id.clone(),
            stage_fingerprint_sha256: ctx.stage_plan.stage_fingerprint_sha256.clone(),
            cache_status: CacheStatus::Computed,
            output_dir: ctx.output_dir.display().to_string(),
            primary_outputs: vec!["scf_stage.json".into(), "results.json".into()],
            artifact: Some(StageArtifactRef {
                artifact_id: certified.scf_id.clone(),
                artifact_kind: SCF_ARTIFACT_KIND.to_owned(),
                fingerprint_sha256: certified.scf_fingerprint_sha256.clone(),
                producer_fingerprint_sha256,
                density_sha256,
                cache_path: None,
            }),
        };
        Ok((outcome, Some(certified)))
    }
}

fn write_scf_stage_summary(
    output_dir: &Path,
    certified: &CertifiedScf,
    cache_status: CacheStatus,
) -> Result<(), RunError> {
    fs::create_dir_all(output_dir)?;
    let summary = json!({
        "schema_version": 1,
        "kind": "baandi_workflow_scf_stage_v1",
        "scf_id": certified.scf_id,
        "scf_fingerprint_sha256": certified.scf_fingerprint_sha256,
        "producer": certified.producer,
        "producer_fingerprint_sha256": certified.producer_fingerprint_sha256,
        "scf_density_sha256": certified.density_sha256,
        "grid_dims": certified.grid_dims,
        "occupied_bands": certified.scf.occupied,
        "scf_energy_hartree": certified.scf.energy,
        "scf_iterations": certified.scf.iterations,
        "scf_path": certified.scf.path,
        "cache_status": cache_status,
        "cache_path": certified.cache_path.as_ref().map(|p| p.display().to_string()),
        "converged": true,
    });
    let bytes = serde_json::to_vec_pretty(&summary).map_err(|e| err(5, e))?;
    atomic_write_manifest(&output_dir.join("scf_stage.json"), &bytes)?;
    atomic_write_manifest(&output_dir.join("results.json"), &bytes)?;
    Ok(())
}

struct BandsStageAdapter;
impl WorkflowStageAdapter for BandsStageAdapter {
    fn kind(&self) -> WorkflowStageKind {
        WorkflowStageKind::Bands
    }
    fn required_upstream(&self) -> Option<UpstreamArtifactKind> {
        Some(UpstreamArtifactKind::CertifiedScf)
    }
    fn validate_stage(&self, ctx: &StageValidationContext<'_>) -> Result<Value, String> {
        if ctx.stage.depends_on.is_none() {
            return Err(format!(
                "workflow stage {:?} (kind \"bands\") must specify depends_on pointing to an scf stage",
                ctx.stage.id
            ));
        }
        let n_kpoints = bands::validate_config(ctx.config, ctx.cell).map_err(|e| e.to_string())?;
        let b = ctx
            .config
            .bands
            .as_ref()
            .ok_or_else(|| "bands requires a [bands] table".to_owned())?;
        let explicit_points: Option<Vec<Value>> = b.points.as_ref().map(|pts| {
            pts.iter()
                .map(|p| {
                    json!({
                        "label": p.label,
                        "fractional_bits": [
                            canonical_f64_bits(p.fractional[0]),
                            canonical_f64_bits(p.fractional[1]),
                            canonical_f64_bits(p.fractional[2]),
                        ],
                        "break_before": p.break_before,
                    })
                })
                .collect()
        });
        Ok(json!({
            "kind": "bands",
            "preset": b.preset,
            "explicit_points": explicit_points,
            "points_per_segment": b.points_per_segment.unwrap_or(20),
            "spacing_inv_bohr_bits": b.spacing_inv_bohr.map(canonical_f64_bits),
            "nbands": b.nbands,
            "eigen_tolerance_ha_bits": b.eigen_tolerance_ha.map(canonical_f64_bits),
            "max_iterations": b.max_iterations,
            "resolved_kpoints_count": n_kpoints,
        }))
    }
    fn execute_stage(
        &self,
        ctx: StageExecutionContext<'_>,
        upstream: Option<&CertifiedScf>,
    ) -> Result<(StageOutcome, Option<CertifiedScf>), RunError> {
        let upstream = upstream.ok_or_else(|| {
            err(
                1,
                "bands workflow stage missing required upstream SCF state",
            )
        })?;
        let post_ctx = PostScfContext::load_postscf_from_config(
            ctx.effective_config,
            ctx.input_path,
            ctx.input_hash.to_owned(),
            Some(ctx.output_dir),
            DriverCommand::Bands,
            bands::OUTPUT_FILES,
        )?;
        bands::execute_with_scf(&post_ctx, &upstream.scf)?;
        let outcome = StageOutcome {
            stage_instance_id: ctx.stage_plan.stage_instance_id.clone(),
            stage_id: ctx.stage_plan.stage_id.clone(),
            sample_id: ctx.stage_plan.sample_id.clone(),
            kind: WorkflowStageKind::Bands,
            scf_id: upstream.scf_id.clone(),
            stage_fingerprint_sha256: ctx.stage_plan.stage_fingerprint_sha256.clone(),
            cache_status: CacheStatus::Computed,
            output_dir: ctx.output_dir.display().to_string(),
            primary_outputs: bands::OUTPUT_FILES.iter().map(|&s| s.to_owned()).collect(),
            artifact: Some(StageArtifactRef {
                artifact_id: upstream.scf_id.clone(),
                artifact_kind: SCF_ARTIFACT_KIND.to_owned(),
                fingerprint_sha256: upstream.scf_fingerprint_sha256.clone(),
                producer_fingerprint_sha256: upstream.producer_fingerprint_sha256.clone(),
                density_sha256: upstream.density_sha256.clone(),
                cache_path: upstream
                    .cache_path
                    .as_ref()
                    .map(|p| p.display().to_string()),
            }),
        };
        Ok((outcome, None))
    }
}

struct DosStageAdapter;
impl WorkflowStageAdapter for DosStageAdapter {
    fn kind(&self) -> WorkflowStageKind {
        WorkflowStageKind::Dos
    }
    fn required_upstream(&self) -> Option<UpstreamArtifactKind> {
        Some(UpstreamArtifactKind::CertifiedScf)
    }
    fn validate_stage(&self, ctx: &StageValidationContext<'_>) -> Result<Value, String> {
        if ctx.stage.depends_on.is_none() {
            return Err(format!(
                "workflow stage {:?} (kind \"dos\") must specify depends_on pointing to an scf stage",
                ctx.stage.id
            ));
        }
        let (grid, nk) = dos::validate_config(ctx.config).map_err(|e| e.to_string())?;
        let default = crate::config::Dos::default();
        let d = ctx.config.dos.as_ref().unwrap_or(&default);
        Ok(json!({
            "kind": "dos",
            "dos_kgrid": grid,
            "reduced_kpoints_count": nk,
            "sigma_ev_bits": canonical_f64_bits(d.sigma_ev.unwrap_or(0.1)),
            "spacing_ev_bits": canonical_f64_bits(d.spacing_ev.unwrap_or(0.01)),
            "window_ev_bits": d.window_ev.map(|w| [canonical_f64_bits(w[0]), canonical_f64_bits(w[1])]),
            "nbands": d.nbands,
            "eigen_tolerance_ha_bits": d.eigen_tolerance_ha.map(canonical_f64_bits),
            "max_iterations": d.max_iterations,
        }))
    }
    fn execute_stage(
        &self,
        ctx: StageExecutionContext<'_>,
        upstream: Option<&CertifiedScf>,
    ) -> Result<(StageOutcome, Option<CertifiedScf>), RunError> {
        let upstream = upstream
            .ok_or_else(|| err(1, "dos workflow stage missing required upstream SCF state"))?;
        let post_ctx = PostScfContext::load_postscf_from_config(
            ctx.effective_config,
            ctx.input_path,
            ctx.input_hash.to_owned(),
            Some(ctx.output_dir),
            DriverCommand::Dos,
            dos::OUTPUT_FILES,
        )?;
        dos::execute_with_scf(&post_ctx, &upstream.scf)?;
        let outcome = StageOutcome {
            stage_instance_id: ctx.stage_plan.stage_instance_id.clone(),
            stage_id: ctx.stage_plan.stage_id.clone(),
            sample_id: ctx.stage_plan.sample_id.clone(),
            kind: WorkflowStageKind::Dos,
            scf_id: upstream.scf_id.clone(),
            stage_fingerprint_sha256: ctx.stage_plan.stage_fingerprint_sha256.clone(),
            cache_status: CacheStatus::Computed,
            output_dir: ctx.output_dir.display().to_string(),
            primary_outputs: dos::OUTPUT_FILES.iter().map(|&s| s.to_owned()).collect(),
            artifact: Some(StageArtifactRef {
                artifact_id: upstream.scf_id.clone(),
                artifact_kind: SCF_ARTIFACT_KIND.to_owned(),
                fingerprint_sha256: upstream.scf_fingerprint_sha256.clone(),
                producer_fingerprint_sha256: upstream.producer_fingerprint_sha256.clone(),
                density_sha256: upstream.density_sha256.clone(),
                cache_path: upstream
                    .cache_path
                    .as_ref()
                    .map(|p| p.display().to_string()),
            }),
        };
        Ok((outcome, None))
    }
}

// ---------------------------------------------------------------------------
// Planning & Preflight (zero compute)
// ---------------------------------------------------------------------------

struct PreparedRun {
    plan: NormalizedWorkflowPlan,
    output_dir: PathBuf,
    cache_dir: PathBuf,
    input_hash: String,
    stage_configs: Vec<(NormalizedStagePlan, Config)>,
}

fn synthesize_cli_stages(kinds: &[WorkflowStageKind]) -> Result<Vec<WorkflowStageSpec>, String> {
    if kinds.is_empty() {
        return Err("workflow --stages list must not be empty".into());
    }
    let mut seen = BTreeSet::new();
    for &k in kinds {
        if !seen.insert(k) {
            return Err(format!(
                "workflow --stages contains duplicate kind {:?}; use [[workflow.stages]] in TOML for multiple stages of the same kind",
                k.name()
            ));
        }
    }
    if !seen.contains(&WorkflowStageKind::Scf) {
        return Err(
            "workflow --stages must include \"scf\" as the upstream certified ground-state stage"
                .into(),
        );
    }
    let mut out = Vec::with_capacity(kinds.len());
    out.push(WorkflowStageSpec {
        id: "scf".into(),
        kind: WorkflowStageKind::Scf,
        depends_on: None,
        output_subdir: None,
        bands_nbands: None,
        bands_points_per_segment: None,
        dos_kgrid: None,
        dos_sigma_ev: None,
        dos_spacing_ev: None,
        dos_nbands: None,
    });
    for &k in kinds {
        if k == WorkflowStageKind::Scf {
            continue;
        }
        out.push(WorkflowStageSpec {
            id: k.name().to_owned(),
            kind: k,
            depends_on: Some("scf".into()),
            output_subdir: None,
            bands_nbands: None,
            bands_points_per_segment: None,
            dos_kgrid: None,
            dos_sigma_ev: None,
            dos_spacing_ev: None,
            dos_nbands: None,
        });
    }
    Ok(out)
}

fn resolve_workflow_spec(
    base_config: &Config,
    cli: &CliWorkflowOptions,
) -> Result<WorkflowConfig, String> {
    let mut wf = match (&base_config.workflow, &cli.stages) {
        (Some(_), Some(_)) => {
            return Err(
                "cannot combine CLI --stages with an existing [workflow] table in input TOML; edit [workflow] or omit --stages"
                    .into(),
            );
        }
        (Some(wf), None) => wf.clone(),
        (None, Some(kinds)) => WorkflowConfig {
            cache: WorkflowCacheMode::Reuse,
            cache_dir: None,
            stages: synthesize_cli_stages(kinds)?,
            samples: Vec::new(),
        },
        (None, None) => {
            return Err(
                "workflow requires a [workflow] table in the input TOML or explicit CLI `--stages scf,bands,dos`"
                    .into(),
            );
        }
    };
    if let Some(cache) = cli.cache {
        wf.cache = cache;
    }
    if let Some(dir) = &cli.cache_dir {
        wf.cache_dir = Some(dir.clone());
    }
    Ok(wf)
}

/// Topologically sort declared stages, verifying uniqueness, valid IDs,
/// valid `depends_on` targets, and acyclicity.
fn topological_stages(stages: &[WorkflowStageSpec]) -> Result<Vec<WorkflowStageSpec>, String> {
    if stages.is_empty() {
        return Err("workflow.stages must declare at least one stage".into());
    }
    let mut by_id: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, st) in stages.iter().enumerate() {
        validate_identifier("workflow stage", &st.id)?;
        if by_id.insert(st.id.clone(), idx).is_some() {
            return Err(format!("duplicate workflow stage id {:?}", st.id));
        }
        if let Some(sub) = &st.output_subdir {
            validate_subdir(sub)?;
        }
    }
    // Verify dependency targets exist and match required upstream kind (no cycles).
    let mut visited = vec![0u8; stages.len()]; // 0=unvisited, 1=visiting, 2=done
    let mut order = Vec::with_capacity(stages.len());
    fn visit(
        idx: usize,
        stages: &[WorkflowStageSpec],
        by_id: &BTreeMap<String, usize>,
        visited: &mut [u8],
        order: &mut Vec<usize>,
    ) -> Result<(), String> {
        if visited[idx] == 2 {
            return Ok(());
        }
        if visited[idx] == 1 {
            return Err(format!(
                "workflow dependency cycle involving stage {:?}",
                stages[idx].id
            ));
        }
        visited[idx] = 1;
        if let Some(dep_id) = &stages[idx].depends_on {
            let &dep_idx = by_id.get(dep_id).ok_or_else(|| {
                format!(
                    "workflow stage {:?} depends_on unknown stage {:?}",
                    stages[idx].id, dep_id
                )
            })?;
            if stages[dep_idx].kind != WorkflowStageKind::Scf {
                return Err(format!(
                    "workflow stage {:?} depends_on {:?} (kind {:?}), but workflow v1 downstream stages require an \"scf\" upstream stage",
                    stages[idx].id,
                    dep_id,
                    stages[dep_idx].kind.name()
                ));
            }
            visit(dep_idx, stages, by_id, visited, order)?;
        }
        visited[idx] = 2;
        order.push(idx);
        Ok(())
    }
    for i in 0..stages.len() {
        visit(i, stages, &by_id, &mut visited, &mut order)?;
    }
    Ok(order.into_iter().map(|i| stages[i].clone()).collect())
}

fn prepare_workflow(
    input_path: &Path,
    cli: &CliWorkflowOptions,
    registry: &StageRegistry,
) -> Result<PreparedRun, String> {
    let bytes = fs::read(input_path).map_err(|e| format!("{}: {e}", input_path.display()))?;
    let input_hash = sha256(&bytes);
    let text = std::str::from_utf8(&bytes)
        .map_err(|e| format!("{}: invalid UTF-8: {e}", input_path.display()))?;
    let raw_toml: toml::Value =
        toml::from_str(text).map_err(|e| format!("{}: {e}", input_path.display()))?;
    let base_config = Config::parse_at(text, input_path).map_err(|e| e.to_string())?;
    check_supported_workflow_physics(&base_config)?;

    let wf = resolve_workflow_spec(&base_config, cli)?;
    let ordered_stages = topological_stages(&wf.stages)?;

    let output_dir = cli.output_dir.clone().unwrap_or_else(|| {
        PathBuf::from(
            base_config
                .output
                .as_ref()
                .and_then(|o| o.directory.as_deref())
                .unwrap_or("results"),
        )
    });
    let cache_dir = wf
        .cache_dir
        .clone()
        .unwrap_or_else(|| output_dir.join(".workflow-cache"));
    let cache_dir_rel = if wf.cache_dir.is_some() {
        cache_dir.display().to_string()
    } else {
        ".workflow-cache".to_owned()
    };

    // Validate explicit named samples (unique IDs, no implicit Cartesian product).
    let mut sample_id_set = BTreeSet::new();
    for s in &wf.samples {
        validate_identifier("workflow sample", &s.id)?;
        if !sample_id_set.insert(s.id.clone()) {
            return Err(format!("duplicate workflow sample id {:?}", s.id));
        }
    }

    let sample_runs: Vec<(Option<WorkflowSampleSpec>, toml::Value)> = if wf.samples.is_empty() {
        vec![(None, raw_toml.clone())]
    } else {
        let mut list = Vec::with_capacity(wf.samples.len());
        for s in &wf.samples {
            let doc = apply_sample_overrides(&raw_toml, s)?;
            list.push((Some(s.clone()), doc));
        }
        list
    };

    let mut stage_plans = Vec::new();
    let mut stage_configs = Vec::new();
    let mut seen_outputs = BTreeSet::new();
    let mut unique_scf_ids = BTreeSet::new();
    let mut sample_ids = Vec::new();
    let producer = current_producer_identity()?;
    let producer_fp = producer.fingerprint_sha256()?;

    for (sample_opt, sample_toml) in sample_runs {
        let sample_id = sample_opt.as_ref().map(|s| s.id.clone());
        if let Some(sid) = &sample_id {
            sample_ids.push(sid.clone());
        }
        let sample_config = parse_effective_config(&sample_toml, input_path)?;
        check_supported_workflow_physics(&sample_config)?;
        let (scf_id, scf_fp) =
            compute_scf_fingerprint_with_producer(&sample_config, input_path, &producer)?;
        unique_scf_ids.insert(scf_id.clone());

        for st in &ordered_stages {
            let adapter = registry.get(st.kind).ok_or_else(|| {
                format!(
                    "no workflow stage adapter registered for kind {:?}",
                    st.kind.name()
                )
            })?;
            let stage_toml = apply_stage_overrides(&sample_toml, st)?;
            let effective_config = parse_effective_config(&stage_toml, input_path)?;
            check_supported_workflow_physics(&effective_config)?;
            let cell = effective_config.cell().map_err(|e| e.to_string())?;
            let val_ctx = StageValidationContext {
                stage: st,
                config: &effective_config,
                cell: &cell,
                scf_fingerprint_sha256: &scf_fp,
                producer: &producer,
            };
            let resolved_params = adapter.validate_stage(&val_ctx)?;

            let stage_instance_id = match &sample_id {
                Some(sid) => format!("{sid}__{}", st.id),
                None => st.id.clone(),
            };
            let depends_on_instance = st.depends_on.as_ref().map(|dep| match &sample_id {
                Some(sid) => format!("{sid}__{dep}"),
                None => dep.clone(),
            });
            let subdir = st
                .output_subdir
                .clone()
                .unwrap_or_else(|| format!("stages/{}", st.id));
            let output_rel = match &sample_id {
                Some(sid) => format!("samples/{sid}/{subdir}"),
                None => subdir,
            };
            if !seen_outputs.insert(output_rel.clone()) {
                return Err(format!(
                    "workflow output path collision: multiple stages map to {output_rel:?}"
                ));
            }
            let full_stage_out = lexically_normalize(&output_dir.join(&output_rel));
            let norm_cache_dir = lexically_normalize(&cache_dir);
            if full_stage_out == norm_cache_dir
                || full_stage_out.starts_with(&norm_cache_dir)
                || norm_cache_dir.starts_with(&full_stage_out)
            {
                return Err(format!(
                    "workflow cache_dir ({}) must be disjoint from stage output directory ({})",
                    cache_dir.display(),
                    full_stage_out.display()
                ));
            }
            let stage_fp_payload = json!({
                "schema_version": WORKFLOW_PLAN_SCHEMA_VERSION,
                "stage_instance_id": stage_instance_id,
                "kind": st.kind,
                "scf_fingerprint_sha256": scf_fp,
                "resolved_stage_params": resolved_params,
            });
            let stage_fp =
                sha256(&serde_json::to_vec(&stage_fp_payload).map_err(|e| e.to_string())?);
            let sp = NormalizedStagePlan {
                stage_instance_id,
                stage_id: st.id.clone(),
                sample_id: sample_id.clone(),
                kind: st.kind,
                depends_on_instance,
                scf_id: scf_id.clone(),
                scf_fingerprint_sha256: scf_fp.clone(),
                stage_fingerprint_sha256: stage_fp,
                output_rel,
                resolved_stage_params: resolved_params,
            };
            stage_plans.push(sp.clone());
            stage_configs.push((sp, effective_config));
        }
    }

    let plan_canonical = json!({
        "schema_version": WORKFLOW_PLAN_SCHEMA_VERSION,
        "kind": "baandi_workflow_plan_v1",
        "producer_fingerprint_sha256": producer_fp,
        "cache_mode": wf.cache,
        "unique_scf_ids": unique_scf_ids.iter().collect::<Vec<_>>(),
        "sample_ids": sample_ids,
        "stages": stage_plans,
    });
    let plan_sha256 = sha256(&serde_json::to_vec(&plan_canonical).map_err(|e| e.to_string())?);
    let plan_id = format!("wf_{}", &plan_sha256[..16]);

    let persistent_cache_disabled_reason = if wf.cache == WorkflowCacheMode::Reuse {
        producer.persistent_cache_runtime_block_reason()
    } else {
        None
    };

    let plan = NormalizedWorkflowPlan {
        schema_version: WORKFLOW_PLAN_SCHEMA_VERSION,
        kind: "baandi_workflow_plan_v1".to_owned(),
        plan_id,
        plan_sha256,
        producer,
        producer_fingerprint_sha256: producer_fp,
        cache_mode: wf.cache,
        persistent_cache_disabled_reason,
        cache_dir_rel,
        output_dir_display: output_dir.display().to_string(),
        unique_scf_ids: unique_scf_ids.into_iter().collect(),
        sample_ids,
        stages: stage_plans,
    };

    Ok(PreparedRun {
        plan,
        output_dir,
        cache_dir,
        input_hash,
        stage_configs,
    })
}

/// Zero-compute workflow preflight used by both `baandi validate` and
/// `baandi workflow --plan-only`.
pub fn validate_workflow(
    input_path: &Path,
    cli: &CliWorkflowOptions,
) -> Result<NormalizedWorkflowPlan, String> {
    let registry = StageRegistry::builtin();
    let prepared = prepare_workflow(input_path, cli, &registry)?;
    Ok(prepared.plan)
}

/// Execute a normalized workflow plan (or print the plan with `--plan-only`, zero compute).
pub fn execute(input_path: &Path, cli: &CliWorkflowOptions) -> Result<WorkflowResult, RunError> {
    let registry = StageRegistry::builtin();
    let prepared = prepare_workflow(input_path, cli, &registry).map_err(|e| err(1, e))?;

    if cli.plan_only {
        if cli.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&prepared.plan).map_err(|e| err(5, e))?
            );
        } else {
            print_plan_text(&prepared.plan);
        }
        return Ok(WorkflowResult {
            schema_version: WORKFLOW_RESULT_SCHEMA_VERSION,
            kind: "baandi_workflow_result_v1".to_owned(),
            plan_id: prepared.plan.plan_id,
            plan_sha256: prepared.plan.plan_sha256,
            producer: prepared.plan.producer,
            producer_fingerprint_sha256: prepared.plan.producer_fingerprint_sha256,
            cache_mode: prepared.plan.cache_mode,
            persistent_cache_disabled_reason: prepared.plan.persistent_cache_disabled_reason,
            cache_dir: prepared.cache_dir.display().to_string(),
            output_dir: prepared.output_dir.display().to_string(),
            scf_executions_count: 0,
            scf_reused_in_run_count: 0,
            scf_reused_from_cache_count: 0,
            unique_scf_ids: prepared.plan.unique_scf_ids,
            stages: Vec::new(),
            converged: true,
        });
    }

    let effective_persistent_cache = if prepared.plan.cache_mode == WorkflowCacheMode::Reuse {
        prepared
            .plan
            .producer
            .validate_provenance_fields()
            .map_err(|e| {
                err(
                    5,
                    format!(
                        "workflow persistent cache requires qualified build provenance: {e}; build from a git checkout or set workflow.cache = \"off\""
                    ),
                )
            })?;
        if let Some(reason) = &prepared.plan.persistent_cache_disabled_reason {
            check_no_preexisting_entries_for_unverified_runtime(
                &prepared.cache_dir,
                &prepared.plan.unique_scf_ids,
                reason,
            )?;
            eprintln!(
                "warning: workflow persistent cache disabled: {reason}; running fresh with in-memory SCF sharing only (cache_dir {} will not be read or written)",
                prepared.cache_dir.display()
            );
            false
        } else {
            true
        }
    } else {
        false
    };

    fs::create_dir_all(&prepared.output_dir)?;
    let plan_bytes = serde_json::to_vec_pretty(&prepared.plan).map_err(|e| err(5, e))?;
    atomic_write_manifest(&prepared.output_dir.join("workflow_plan.json"), &plan_bytes)?;

    let mut in_run_scf: BTreeMap<String, CertifiedScf> = BTreeMap::new();
    let mut outcomes = Vec::with_capacity(prepared.stage_configs.len());
    let mut scf_executions_count = 0usize;
    let mut scf_reused_in_run_count = 0usize;
    let mut scf_reused_from_cache_count = 0usize;

    for (stage_plan, effective_config) in prepared.stage_configs {
        let stage_out = prepared.output_dir.join(&stage_plan.output_rel);
        fs::create_dir_all(&stage_out)?;

        if stage_plan.kind == WorkflowStageKind::Scf {
            if let Some(existing) = in_run_scf.get(&stage_plan.scf_id) {
                scf_reused_in_run_count += 1;
                write_scf_stage_summary(&stage_out, existing, CacheStatus::ReusedInRun)?;
                outcomes.push(StageOutcome {
                    stage_instance_id: stage_plan.stage_instance_id.clone(),
                    stage_id: stage_plan.stage_id.clone(),
                    sample_id: stage_plan.sample_id.clone(),
                    kind: WorkflowStageKind::Scf,
                    scf_id: existing.scf_id.clone(),
                    stage_fingerprint_sha256: stage_plan.stage_fingerprint_sha256.clone(),
                    cache_status: CacheStatus::ReusedInRun,
                    output_dir: stage_out.display().to_string(),
                    primary_outputs: vec!["scf_stage.json".into(), "results.json".into()],
                    artifact: Some(StageArtifactRef {
                        artifact_id: existing.scf_id.clone(),
                        artifact_kind: SCF_ARTIFACT_KIND.to_owned(),
                        fingerprint_sha256: existing.scf_fingerprint_sha256.clone(),
                        producer_fingerprint_sha256: existing.producer_fingerprint_sha256.clone(),
                        density_sha256: existing.density_sha256.clone(),
                        cache_path: existing
                            .cache_path
                            .as_ref()
                            .map(|p| p.display().to_string()),
                    }),
                });
                continue;
            }
            if effective_persistent_cache
                && let Some(cached) = load_verified_scf_cache_for_producer(
                    &prepared.cache_dir,
                    &stage_plan.scf_id,
                    &stage_plan.scf_fingerprint_sha256,
                    &prepared.plan.producer,
                )?
            {
                scf_reused_from_cache_count += 1;
                write_scf_stage_summary(&stage_out, &cached, CacheStatus::ReusedFromCache)?;
                outcomes.push(StageOutcome {
                    stage_instance_id: stage_plan.stage_instance_id.clone(),
                    stage_id: stage_plan.stage_id.clone(),
                    sample_id: stage_plan.sample_id.clone(),
                    kind: WorkflowStageKind::Scf,
                    scf_id: cached.scf_id.clone(),
                    stage_fingerprint_sha256: stage_plan.stage_fingerprint_sha256.clone(),
                    cache_status: CacheStatus::ReusedFromCache,
                    output_dir: stage_out.display().to_string(),
                    primary_outputs: vec!["scf_stage.json".into(), "results.json".into()],
                    artifact: Some(StageArtifactRef {
                        artifact_id: cached.scf_id.clone(),
                        artifact_kind: SCF_ARTIFACT_KIND.to_owned(),
                        fingerprint_sha256: cached.scf_fingerprint_sha256.clone(),
                        producer_fingerprint_sha256: cached.producer_fingerprint_sha256.clone(),
                        density_sha256: cached.density_sha256.clone(),
                        cache_path: cached.cache_path.as_ref().map(|p| p.display().to_string()),
                    }),
                });
                in_run_scf.insert(cached.scf_id.clone(), cached);
                continue;
            }

            let adapter = registry
                .get(WorkflowStageKind::Scf)
                .ok_or_else(|| err(1, "missing built-in SCF stage adapter"))?;
            let exec_ctx = StageExecutionContext {
                input_path,
                input_hash: &prepared.input_hash,
                effective_config,
                output_dir: &stage_out,
                stage_plan: &stage_plan,
                producer: &prepared.plan.producer,
            };
            let (mut outcome, certified_opt) = adapter.execute_stage(exec_ctx, None)?;
            let mut certified = certified_opt
                .ok_or_else(|| err(5, "SCF stage adapter returned no certified SCF artifact"))?;
            scf_executions_count += 1;
            if effective_persistent_cache {
                let path = store_verified_scf_cache_for_producer(
                    &prepared.cache_dir,
                    &certified,
                    &prepared.plan.producer,
                )?;
                certified.cache_path = Some(path.clone());
                if let Some(art) = &mut outcome.artifact {
                    art.cache_path = Some(path.display().to_string());
                }
                write_scf_stage_summary(&stage_out, &certified, CacheStatus::Computed)?;
            }
            in_run_scf.insert(certified.scf_id.clone(), certified);
            outcomes.push(outcome);
        } else {
            let adapter = registry.get(stage_plan.kind).ok_or_else(|| {
                err(
                    1,
                    format!("missing stage adapter for {:?}", stage_plan.kind.name()),
                )
            })?;
            let upstream = match adapter.required_upstream() {
                Some(UpstreamArtifactKind::CertifiedScf) => {
                    let s = in_run_scf.get(&stage_plan.scf_id).ok_or_else(|| {
                        err(
                            5,
                            format!(
                                "stage {:?} requires certified SCF {:?} which has not been materialized",
                                stage_plan.stage_instance_id, stage_plan.scf_id
                            ),
                        )
                    })?;
                    Some(s)
                }
                None => None,
            };
            let exec_ctx = StageExecutionContext {
                input_path,
                input_hash: &prepared.input_hash,
                effective_config,
                output_dir: &stage_out,
                stage_plan: &stage_plan,
                producer: &prepared.plan.producer,
            };
            let (outcome, _) = adapter.execute_stage(exec_ctx, upstream)?;
            outcomes.push(outcome);
        }
    }

    let result = WorkflowResult {
        schema_version: WORKFLOW_RESULT_SCHEMA_VERSION,
        kind: "baandi_workflow_result_v1".to_owned(),
        plan_id: prepared.plan.plan_id,
        plan_sha256: prepared.plan.plan_sha256,
        producer: prepared.plan.producer,
        producer_fingerprint_sha256: prepared.plan.producer_fingerprint_sha256,
        cache_mode: prepared.plan.cache_mode,
        persistent_cache_disabled_reason: prepared.plan.persistent_cache_disabled_reason,
        cache_dir: prepared.cache_dir.display().to_string(),
        output_dir: prepared.output_dir.display().to_string(),
        scf_executions_count,
        scf_reused_in_run_count,
        scf_reused_from_cache_count,
        unique_scf_ids: prepared.plan.unique_scf_ids,
        stages: outcomes,
        converged: true,
    };
    let result_bytes = serde_json::to_vec_pretty(&result).map_err(|e| err(5, e))?;
    atomic_write_manifest(
        &prepared.output_dir.join("workflow_result.json"),
        &result_bytes,
    )?;
    atomic_write_manifest(&prepared.output_dir.join("results.json"), &result_bytes)?;
    if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&result).map_err(|e| err(5, e))?
        );
    } else {
        println!(
            "Workflow {} completed: {} stages ({} SCF computed, {} reused in-run, {} reused from cache); outputs in {}",
            result.plan_id,
            result.stages.len(),
            result.scf_executions_count,
            result.scf_reused_in_run_count,
            result.scf_reused_from_cache_count,
            result.output_dir
        );
    }
    Ok(result)
}

fn print_plan_text(plan: &NormalizedWorkflowPlan) {
    println!(
        "Workflow plan {} (sha256: {}, cache: {}, cache_dir: {})",
        plan.plan_id,
        plan.plan_sha256,
        plan.cache_mode.name(),
        plan.cache_dir_rel
    );
    let short_commit: String = plan.producer.git_commit.chars().take(12).collect();
    let short_exe: String = plan.producer.executable_sha256.chars().take(12).collect();
    println!(
        "Producer: {} {} (commit {}, state {}, backend {}, features [{}], exe {})",
        plan.producer.package_name,
        plan.producer.package_version,
        short_commit,
        plan.producer.source_tree_state.name(),
        plan.producer.backend,
        plan.producer.features.join(","),
        short_exe
    );
    if let Some(reason) = &plan.persistent_cache_disabled_reason {
        println!("Persistent cache: disabled ({reason})");
    }
    println!(
        "Unique SCF states: {} ({})",
        plan.unique_scf_ids.len(),
        plan.unique_scf_ids.join(", ")
    );
    if !plan.sample_ids.is_empty() {
        println!("Named samples: {}", plan.sample_ids.join(", "));
    }
    for st in &plan.stages {
        let dep = st.depends_on_instance.as_deref().unwrap_or("-");
        println!(
            "  - {} [kind={}, depends_on={}, scf_id={}, out={}]",
            st.stage_instance_id,
            st.kind.name(),
            dep,
            st.scf_id,
            st.output_rel
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static TEST_SEQ: AtomicUsize = AtomicUsize::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "baandi-wf-unit-{tag}-{}-{}",
            std::process::id(),
            TEST_SEQ.fetch_add(1, Ordering::SeqCst)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample_producer(
        commit_char: char,
        state: SourceTreeState,
        features: &[&str],
        exe_char: char,
    ) -> ProducerIdentity {
        ProducerIdentity {
            producer_schema_version: PRODUCER_IDENTITY_SCHEMA_VERSION,
            package_name: "dft-cli".to_owned(),
            package_version: "0.1.0".to_owned(),
            git_commit: std::iter::repeat_n(commit_char, 40).collect(),
            source_tree_state: state,
            features: features.iter().map(|s| (*s).to_owned()).collect(),
            backend: "faer".to_owned(),
            target: "x86_64-unknown-linux-gnu".to_owned(),
            profile: "debug".to_owned(),
            rustc_version: "rustc 1.91.0 (test)".to_owned(),
            executable_sha256: std::iter::repeat_n(exe_char, 64).collect(),
        }
    }

    fn make_certified(scf_id: &str, scf_fp: &str, producer: &ProducerIdentity) -> CertifiedScf {
        let arr = Array3::from_shape_vec([2, 2, 2], vec![0.125; 8]).unwrap();
        let raw = density_to_bytes(std::slice::from_ref(&arr));
        CertifiedScf {
            scf_id: scf_id.to_owned(),
            scf_fingerprint_sha256: scf_fp.to_owned(),
            producer: producer.clone(),
            producer_fingerprint_sha256: producer.fingerprint_sha256().unwrap(),
            density_sha256: sha256(&raw),
            grid_dims: [2, 2, 2],
            scf: Scf {
                density: vec![arr],
                occupied: vec![1],
                energy: -1.2345,
                iterations: 5,
                path: json!({"verified": true, "mode": "fixed_point"}),
                augmented: None,
            },
            cache_path: None,
        }
    }

    #[test]
    fn producer_identity_clean_dirty_feature_and_binary_hash_isolation() {
        let clean_a = sample_producer('a', SourceTreeState::Clean, &[], '1');
        let clean_b = sample_producer('b', SourceTreeState::Clean, &[], '1');
        let dirty_a = sample_producer('a', SourceTreeState::Dirty, &[], '2');
        let feat_a = sample_producer('a', SourceTreeState::Clean, &["dftd3"], '3');
        let exe_diff = sample_producer('a', SourceTreeState::Clean, &[], '4');
        let mut rustc_diff = clean_a.clone();
        rustc_diff.rustc_version = "rustc 1.92.0 (test)".to_owned();

        assert!(validate_same_producer(&clean_a, &clean_a).is_ok());
        assert!(validate_same_producer(&dirty_a, &dirty_a).is_ok());
        assert!(validate_same_producer(&feat_a, &feat_a).is_ok());

        let fp_clean_a = clean_a.fingerprint_sha256().unwrap();
        for (label, other, needle) in [
            ("commit", &clean_b, "git_commit"),
            ("dirty", &dirty_a, "source_tree_state"),
            ("feature", &feat_a, "features"),
            ("executable", &exe_diff, "executable_sha256"),
            ("rustc", &rustc_diff, "rustc_version"),
        ] {
            assert_ne!(
                fp_clean_a,
                other.fingerprint_sha256().unwrap(),
                "{label} change must alter producer_fingerprint_sha256 even with same semver"
            );
            let err = validate_same_producer(&clean_a, other).unwrap_err();
            assert!(
                err.contains(needle),
                "{label} mismatch error missing {needle:?}: {err}"
            );
        }
    }

    #[test]
    fn producer_identity_rejects_unknown_and_malformed_provenance() {
        let base = sample_producer('a', SourceTreeState::Clean, &["dftd3"], '1');
        assert!(base.validate_for_persistent_cache().is_ok());

        let mut bad_commit = base.clone();
        bad_commit.git_commit = "unknown".to_owned();
        assert!(bad_commit.validate_for_persistent_cache().is_err());

        let mut upper_commit = base.clone();
        upper_commit.git_commit = "A".repeat(40);
        assert!(upper_commit.validate_for_persistent_cache().is_err());

        let mut unknown_state = base.clone();
        unknown_state.source_tree_state = SourceTreeState::Unknown;
        assert!(unknown_state.validate_for_persistent_cache().is_err());

        let mut bad_exe = base.clone();
        bad_exe.executable_sha256 = "unknown".to_owned();
        assert!(bad_exe.validate_for_persistent_cache().is_err());

        let mut unsorted_feats = base.clone();
        unsorted_feats.features = vec!["zeta".to_owned(), "alpha".to_owned()];
        assert!(unsorted_feats.validate_for_persistent_cache().is_err());

        let mut dup_feats = base.clone();
        dup_feats.features = vec!["dftd3".to_owned(), "dftd3".to_owned()];
        assert!(dup_feats.validate_for_persistent_cache().is_err());

        let mut bad_backend = base.clone();
        bad_backend.backend = "unknown".to_owned();
        assert!(bad_backend.validate_for_persistent_cache().is_err());

        let mut bad_schema = base.clone();
        bad_schema.producer_schema_version = 99;
        assert!(bad_schema.validate_for_persistent_cache().is_err());
    }

    #[test]
    fn unverified_external_runtime_blocks_persistent_cache_even_same_executable() {
        let default_faer = sample_producer('a', SourceTreeState::Clean, &[], '1');
        assert!(default_faer.unverified_external_runtimes().is_empty());
        assert!(
            default_faer
                .persistent_cache_runtime_block_reason()
                .is_none()
        );
        assert!(default_faer.validate_for_persistent_cache().is_ok());

        let mut mkl_backend = sample_producer('a', SourceTreeState::Clean, &["mkl"], '2');
        mkl_backend.backend = "mkl".to_owned();

        let mut mkl_timers =
            sample_producer('a', SourceTreeState::Clean, &["dgemm-timers", "mkl"], '3');
        mkl_timers.backend = "mkl".to_owned();

        let mpi_build = sample_producer('a', SourceTreeState::Clean, &["mpi"], '4');

        let mut mkl_and_mpi = sample_producer('a', SourceTreeState::Clean, &["mkl", "mpi"], '5');
        mkl_and_mpi.backend = "mkl".to_owned();

        for (label, prod, expected_runtimes) in [
            ("mkl", &mkl_backend, vec!["mkl"]),
            ("dgemm-timers", &mkl_timers, vec!["mkl"]),
            ("mpi", &mpi_build, vec!["mpi"]),
            ("mkl+mpi", &mkl_and_mpi, vec!["mkl", "mpi"]),
        ] {
            assert_eq!(
                prod.unverified_external_runtimes(),
                expected_runtimes,
                "{label} runtime classification"
            );
            assert!(
                prod.validate_provenance_fields().is_ok(),
                "{label} static provenance fields should still be valid"
            );
            let reason = prod
                .persistent_cache_runtime_block_reason()
                .expect("unverified external runtime must block persistent cache");
            assert!(reason.contains("unverified external dynamic"));
            // Even with the EXACT same ProducerIdentity and executable_sha256,
            // persistent cache validation and same-producer reuse MUST fail closed.
            let err_val = prod.validate_for_persistent_cache().unwrap_err();
            assert!(err_val.contains("unverified external dynamic"));
            let err_same = validate_same_producer(prod, prod).unwrap_err();
            assert!(err_same.contains("unverified external dynamic"));
        }
    }

    #[test]
    fn preexisting_cache_entry_rejected_under_unverified_external_runtime() {
        let dir = temp_dir("preexisting-unverified-runtime");
        let mut mkl_prod = sample_producer('a', SourceTreeState::Clean, &["mkl"], '7');
        mkl_prod.backend = "mkl".to_owned();
        let mpi_prod = sample_producer('a', SourceTreeState::Clean, &["mpi"], '8');

        for (label, prod) in [("mkl", &mkl_prod), ("mpi", &mpi_prod)] {
            let scf_id = format!("scf_{label}_1234567890");
            let scf_fp = "e".repeat(64);
            let cert = make_certified(&scf_id, &scf_fp, prod);

            // Storing must fail closed (exit 5)
            let e_store = store_verified_scf_cache_for_producer(&dir, &cert, prod)
                .expect_err("unverified runtime must never write persistent cache");
            assert_eq!(e_store.code, 5);
            assert!(!dir.join(&scf_id).exists());

            // Manually plant a pre-existing valid-looking v2 cache entry with the
            // EXACT SAME ProducerIdentity & executable_sha256.
            let entry_dir = dir.join(&scf_id);
            fs::create_dir_all(&entry_dir).unwrap();
            let raw = density_to_bytes(&cert.scf.density);
            let manifest = ScfArtifactManifest {
                schema_version: SCF_ARTIFACT_SCHEMA_VERSION,
                kind: SCF_ARTIFACT_KIND.to_owned(),
                scf_id: cert.scf_id.clone(),
                scf_fingerprint_sha256: cert.scf_fingerprint_sha256.clone(),
                producer: prod.clone(),
                producer_fingerprint_sha256: prod.fingerprint_sha256().unwrap(),
                grid_dims: cert.grid_dims,
                channels: 1,
                occupied: vec![1],
                energy_hartree: cert.scf.energy,
                iterations: 5,
                certified: true,
                scf_path: cert.scf.path.clone(),
                density_sha256: cert.density_sha256.clone(),
                density_byte_len: raw.len(),
            };
            fs::write(entry_dir.join("density.bin"), &raw).unwrap();
            fs::write(
                entry_dir.join("scf_state.json"),
                serde_json::to_vec_pretty(&manifest).unwrap(),
            )
            .unwrap();

            // 1) Direct cache load must fail closed (exit 5) even with identical executable_sha256
            let e_load = load_verified_scf_cache_for_producer(&dir, &scf_id, &scf_fp, prod)
                .err()
                .expect("pre-existing entry must not be reused under unverified runtime");
            assert_eq!(e_load.code, 5);
            assert!(e_load.cause.to_string().contains("unverified external"));

            // 2) Pre-existing entry guard in execute() must fail closed (exit 5) and preserve files
            let reason = prod.persistent_cache_runtime_block_reason().unwrap();
            let e_guard = check_no_preexisting_entries_for_unverified_runtime(
                &dir,
                std::slice::from_ref(&scf_id),
                &reason,
            )
            .expect_err("execute guard must reject pre-existing entry fail-closed");
            assert_eq!(e_guard.code, 5);
            assert!(e_guard.cause.to_string().contains("pre-existing"));
            assert!(entry_dir.join("scf_state.json").is_file());
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cache_roundtrip_and_fail_closed_old_unknown_tampered_and_cross_build() {
        let dir = temp_dir("cache-producer");
        let clean_a = sample_producer('a', SourceTreeState::Clean, &[], '1');
        let dirty_a = sample_producer('a', SourceTreeState::Dirty, &[], '2');
        let feat_b = sample_producer('a', SourceTreeState::Clean, &["dftd3"], '3');
        let unknown_bin = sample_producer('a', SourceTreeState::Unknown, &[], '4');

        let scf_id = "scf_0123456789abcdef";
        let scf_fp = "0123456789abcdef".repeat(4);
        let cert_clean = make_certified(scf_id, &scf_fp, &clean_a);

        // 1. Clean producer stores and reloads its own cache entry
        store_verified_scf_cache_for_producer(&dir, &cert_clean, &clean_a).unwrap();
        let loaded = load_verified_scf_cache_for_producer(&dir, scf_id, &scf_fp, &clean_a)
            .unwrap()
            .expect("same clean producer must hit cache");
        assert_eq!(loaded.producer, clean_a);

        // 2. Dirty or feature-different producer cannot load clean producer's slot
        let e_dirty = load_verified_scf_cache_for_producer(&dir, scf_id, &scf_fp, &dirty_a)
            .err()
            .expect("dirty producer must not reuse clean entry");
        assert_eq!(e_dirty.code, 5);
        assert!(e_dirty.cause.to_string().contains("source_tree_state"));

        let e_feat = load_verified_scf_cache_for_producer(&dir, scf_id, &scf_fp, &feat_b)
            .err()
            .expect("feature-different producer must not reuse default entry");
        assert_eq!(e_feat.code, 5);
        assert!(e_feat.cause.to_string().contains("features"));

        // 3. Unknown-provenance running binary cannot load or store persistent cache
        let e_unk_load = load_verified_scf_cache_for_producer(&dir, scf_id, &scf_fp, &unknown_bin)
            .err()
            .expect("unknown binary must fail closed on cache load");
        assert_eq!(e_unk_load.code, 5);
        let cert_unk = make_certified("scf_fedcba9876543210", &"f".repeat(64), &unknown_bin);
        let e_unk_store = store_verified_scf_cache_for_producer(&dir, &cert_unk, &unknown_bin)
            .expect_err("unknown binary must fail closed on cache store");
        assert_eq!(e_unk_store.code, 5);

        // 4. Dirty producer can reuse its OWN exact binary slot, isolated from clean
        let dirty_id = "scf_dddddddddddddddd";
        let dirty_fp = "d".repeat(64);
        let cert_dirty = make_certified(dirty_id, &dirty_fp, &dirty_a);
        store_verified_scf_cache_for_producer(&dir, &cert_dirty, &dirty_a).unwrap();
        assert!(
            load_verified_scf_cache_for_producer(&dir, dirty_id, &dirty_fp, &dirty_a)
                .unwrap()
                .is_some()
        );
        let e_clean_on_dirty =
            load_verified_scf_cache_for_producer(&dir, dirty_id, &dirty_fp, &clean_a)
                .err()
                .expect("clean binary must reject dirty cache entry");
        assert_eq!(e_clean_on_dirty.code, 5);

        // 5. Legacy v1 code_version-only manifest is rejected with actionable diagnostic
        let meta_path = dir.join(scf_id).join("scf_state.json");
        let orig_meta = fs::read_to_string(&meta_path).unwrap();
        let legacy_v1 = json!({
            "schema_version": 1,
            "kind": LEGACY_SCF_ARTIFACT_KIND_V1,
            "scf_id": scf_id,
            "scf_fingerprint_sha256": scf_fp,
            "code_version": "0.1.0",
            "grid_dims": [2, 2, 2],
            "channels": 1,
            "occupied": [1],
            "energy_hartree": -1.2345,
            "iterations": 5,
            "certified": true,
            "scf_path": {"verified": true},
            "density_sha256": cert_clean.density_sha256,
            "density_byte_len": 64
        });
        fs::write(&meta_path, serde_json::to_vec_pretty(&legacy_v1).unwrap()).unwrap();
        let e_legacy = load_verified_scf_cache_for_producer(&dir, scf_id, &scf_fp, &clean_a)
            .err()
            .expect("legacy v1 manifest must fail closed");
        assert_eq!(e_legacy.code, 5);
        assert!(e_legacy.cause.to_string().contains("code_version-only"));

        // 6. Tampered producer field (without updating fingerprint) -> exit 5
        let tampered_text = orig_meta.replace(&"a".repeat(40), &"c".repeat(40));
        fs::write(&meta_path, &tampered_text).unwrap();
        let e_tamper = load_verified_scf_cache_for_producer(&dir, scf_id, &scf_fp, &clean_a)
            .err()
            .expect("tampered producer must fail closed");
        assert_eq!(e_tamper.code, 5);
        assert!(e_tamper.cause.to_string().contains("tampered"));

        // 7. Unknown extra field inside producer (deny_unknown_fields) -> exit 5
        let mut extra_val: Value = serde_json::from_str(&orig_meta).unwrap();
        extra_val["producer"]["unexpected_key"] = json!("boom");
        fs::write(&meta_path, serde_json::to_vec_pretty(&extra_val).unwrap()).unwrap();
        let e_extra = load_verified_scf_cache_for_producer(&dir, scf_id, &scf_fp, &clean_a)
            .err()
            .expect("unknown field in producer must fail closed");
        assert_eq!(e_extra.code, 5);

        let _ = fs::remove_dir_all(&dir);
    }
}
