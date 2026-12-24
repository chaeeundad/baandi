//! Commit 1 verification suite for the first-class NEGF TOML workflow
//! (`[task] type = "negf"` + `[negf]`, Issue #222,
//! `docs/research/negf-toml-workflow-design.md`).
//!
//! Covers:
//! 1. Explicit `[task].type` parsing (`parse_task_type` never guesses from `[negf]`).
//! 2. JSON Schema Draft 2020-12 validity (`negf_workflow_json_schema()`) via `jsonschema`.
//! 3. End-to-end `mode = "run"` (real plane-wave SCF + atomic-orbital Löwdin `subspace`
//!    in-process via `SubspaceProvider`) -> `mode = "reuse"` (read-only `cache/`,
//!    `provider_calls == 0`, byte-for-byte preservation of prior runs) + exact parity
//!    against compiled `baandi negf-device` and `baandi negf-iv` binaries.
//! 4. Honest partial failure (`InvocationStatus::PartialFailure`, exit code 1, succeeded
//!    run preserved atomically, zero leftover `.tmp-*` staging directories).
//! 5. Exhaustive fail-closed invalidation, tamper, `certified_scf = false`, lock, and
//!    strict disjoint TOML schema negative controls.

#[allow(dead_code)]
mod common;

use dft_cli::negf::from_subspace_real_space;
use dft_cli::negf_workflow::{
    CACHE_SCHEMA_VERSION, InvocationStatus, OrbitalMetadataRecord,
    PRODUCER_IDENTITY_SCHEMA_VERSION, ProducerIdentity, RunOutcomeStatus, ScfSummaryRecord,
    SourceTreeState, SubspaceComponentOutput, SubspaceProvider, WORKFLOW_SCOPE_TAG, WorkflowError,
    execute_from_toml, execute_from_toml_with_producer, negf_workflow_json_schema, parse_task_type,
    validate_workflow_file,
};
use dft_cli::run::sha256;
use dft_engine::response::subspace::{
    BandWindow, ProjectionSelector, SubspaceOptions, gamma_mesh, subspace,
};
use dft_engine::{Functional, OccupationPolicy, ScfOptions, ScfProblem, SpeciesPotential};
use dft_geometry::{Atom, Cell};
use dft_negf::device_junction::{WrapAroundPolicy, build_pristine_supercell};
use dft_negf::principal_layer::{DEFAULT_HERMITICITY_TOL, RealSpaceHamiltonian, TransportAxis};
use dft_units::{EnergyUnit, from_hartree};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn synthetic_atomic_upf(z: f64) -> String {
    let mut pp = common::gaussian_with(z, 0.8, true, 401)
        .replace("SLA PZ", "SLA PW")
        .replace(
            "<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ>",
            "<PP_DIJ>-1 0.1 0 0.1 -0.5 0 0 0 0.8</PP_DIJ>",
        );
    let p = dft_upf::parse_upf(&pp).unwrap();
    let array = |f: &dyn Fn(f64) -> f64| {
        p.mesh()
            .r()
            .iter()
            .map(|&r| format!("{:.17e}", f(r)))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let rho = array(&|r| {
        4. * z
            * std::f64::consts::PI
            * r
            * r
            * (1. / (2.25 * std::f64::consts::PI)).powf(1.5)
            * (-r * r / 2.25).exp()
    });
    let start = pp.find("<PP_RHOATOM>").unwrap() + "<PP_RHOATOM>".len();
    let end = pp.find("</PP_RHOATOM>").unwrap();
    pp.replace_range(start..end, &rho);
    pp.replace("number_of_wfc=\"0\"", "number_of_wfc=\"2\"")
        .replace(
            "</UPF>",
            &format!(
                "<PP_PSWFC><PP_CHI.1 l=\"0\" label=\"s\" occupation=\"2\">{}</PP_CHI.1><PP_CHI.2 l=\"1\" label=\"p\" occupation=\"0\">{}</PP_CHI.2></PP_PSWFC></UPF>",
                array(&|r| r * (-0.6 * r * r).exp()),
                array(&|r| r * r * (-0.5 * r * r).exp())
            ),
        )
}

struct TempCase(PathBuf);
impl Drop for TempCase {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            let _ = set_tree_writable(&self.0, true);
        }
        let _ = fs::remove_dir_all(&self.0);
    }
}
impl TempCase {
    fn new(tag: &str) -> Self {
        let root = dft_numerics::switches::os(dft_numerics::switches::Id::TEST_TMP)
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        assert!(root.is_absolute(), "test scratch root must be absolute");
        let dir = root.join(format!("negf-wf-{tag}-{}", std::process::id()));
        #[cfg(unix)]
        {
            let _ = set_tree_writable(&dir, true);
        }
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn baandi_cmd(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_baandi"));
        for (key, _) in std::env::vars_os() {
            if key.as_encoded_bytes().starts_with(b"BAANDI_") {
                cmd.env_remove(key);
            }
        }
        if let Some(root) = dft_numerics::switches::os(dft_numerics::switches::Id::TEST_TMP) {
            cmd.env("BAANDI_TEST_TMP", root);
        }
        cmd.current_dir(&self.0);
        cmd
    }
}

#[cfg(unix)]
fn set_tree_writable(path: &Path, writable: bool) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    if !path.exists() {
        return Ok(());
    }
    if writable {
        let meta = fs::metadata(path)?;
        let mut perms = meta.permissions();
        let mode = perms.mode();
        perms.set_mode(mode | 0o200);
        fs::set_permissions(path, perms)?;
        if meta.is_dir() {
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                set_tree_writable(&entry.path(), true)?;
            }
        }
    } else {
        let meta = fs::metadata(path)?;
        if meta.is_dir() {
            for entry in fs::read_dir(path)? {
                let entry = entry?;
                set_tree_writable(&entry.path(), false)?;
            }
        }
        let mut perms = meta.permissions();
        let mode = perms.mode();
        perms.set_mode(mode & !0o222);
        fs::set_permissions(path, perms)?;
    }
    Ok(())
}

fn dir_sha256_snapshot(dir: &Path) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for entry in fs::read_dir(dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_file() {
            let name = entry.file_name().to_string_lossy().to_string();
            let bytes = fs::read(&path).unwrap();
            out.insert(name, sha256(&bytes));
        }
    }
    out
}

/// Real plane-wave SCF + atomic-orbital Löwdin `subspace` generator producing an
/// authentic `RealSpaceHamiltonian` (Ha) with `g(R) > 1` WS degeneracies and an
/// exact 5-PL pristine periodic supercell along `a2`.
fn build_real_subspace_lead_and_device() -> (RealSpaceHamiltonian, RealSpaceHamiltonian, f64) {
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let upf = dft_upf::parse_upf(&synthetic_atomic_upf(2.0)).unwrap();
    let atoms = vec![Atom::new("Xx", [0.0, 0.0, 0.0])];
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &upf,
    }];
    let scf_opts = ScfOptions {
        cutoff_hartree: 4.0,
        bands: Some(6),
        eigen_tolerance: 1e-8,
        functional: Functional::LdaPw,
        ..ScfOptions::strict_reference()
    };
    let points = gamma_mesh([2, 2, 2]).unwrap();
    let problem = ScfProblem::with_kpoints(
        &cell,
        &atoms,
        &potentials,
        scf_opts.clone(),
        &points,
        OccupationPolicy::Insulator {
            minimum_gap_hartree: 1e-7,
        },
    )
    .unwrap();
    let density = problem.starting_density();
    let start = dft_engine::refstart::StartInput {
        cell: &cell,
        atoms: &atoms,
        potentials: &potentials,
        options: &scf_opts,
    };
    let mut sub_opts = SubspaceOptions::new(
        [2, 2, 2],
        vec![ProjectionSelector {
            species: "Xx".into(),
            atoms: None,
            l: Some(0),
            channel: None,
            orbitals: vec![],
        }],
    );
    sub_opts.bands = Some(6);
    sub_opts.window = BandWindow::BandRange { first: 0, last: 0 };

    let sub_res = subspace(start, std::slice::from_ref(&density), &sub_opts).unwrap();
    let lead_hr = from_subspace_real_space(&sub_res.channels[0].real_space).unwrap();
    // 5-PL periodic supercell with a +0.02 Ha scalar offset (tests AutoScalar alignment!).
    let dev_hr = build_pristine_supercell(
        &lead_hr,
        TransportAxis::A2,
        5,
        WrapAroundPolicy::CutPeriodicBoundary,
        0.02,
        DEFAULT_HERMITICITY_TOL,
    )
    .unwrap();
    let gamma_e_ha = lead_hr.bloch_eigenvalues([0.0, 0.0, 0.0], 1e-10).unwrap()[0];
    (lead_hr, dev_hr, gamma_e_ha)
}

fn write_dft_toml(path: &Path, name: &str, upf_name: &str, n_atoms_z: usize) {
    let mut atoms = String::new();
    for i in 0..n_atoms_z {
        let fz = (i as f64) / (n_atoms_z as f64);
        atoms.push_str(&format!(
            "[[system.atoms]]\nspecies = 'Xx'\nfractional = [0.0, 0.0, {fz:.6}]\n"
        ));
    }
    let lz = 6.0 * (n_atoms_z as f64);
    let content = format!(
        "[system]\nname = '{name}'\nlattice_unit = 'bohr'\nlattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, {lz:.1}]]\n{atoms}[pseudopotentials]\nXx = '{upf_name}'\n[basis]\necutwfc_ry = 8.0\nkgrid = [2, 2, 2]\n[xc]\nfunctional = 'lda-pw'\n[scf]\nmax_iterations = 150\n[subspace]\nk_mesh = [2, 2, 2]\nbands = 8\nband_range = [1, {n_atoms_z}]\nspecies = 'Xx'\nl = 0\n"
    );
    fs::write(path, content).unwrap();
}

struct CountingSubspaceProvider {
    lead_path: PathBuf,
    lead_hr: RealSpaceHamiltonian,
    device_hr: RealSpaceHamiltonian,
    certified: bool,
    calls: usize,
    called_paths: Vec<PathBuf>,
}

impl CountingSubspaceProvider {
    fn make_output(&self, is_lead: bool) -> SubspaceComponentOutput {
        let hr = if is_lead {
            self.lead_hr.clone()
        } else {
            self.device_hr.clone()
        };
        let n_orb = hr.num_wann;
        let orbitals = (0..n_orb)
            .map(|i| OrbitalMetadataRecord {
                index: i + 1,
                atom_index: i,
                species: "Xx".to_string(),
                position_fractional: [0.0, 0.0, (i as f64) / (n_orb as f64)],
                orbital_name: "s".to_string(),
                l_values: vec![0],
                channel_labels: vec!["s".to_string()],
            })
            .collect();
        SubspaceComponentOutput {
            certified_scf: self.certified,
            scf_summary: ScfSummaryRecord {
                converged: true,
                iterations: 12,
                total_energy_ha: -1.234567 * (n_orb as f64),
                verification_status: "verified".to_string(),
                scf_path: json!({
                    "effective_profile": "strict",
                    "certified": self.certified,
                    "verified": self.certified,
                }),
            },
            projector_fingerprint: sha256(if is_lead { b"lead_fp" } else { b"device_fp" }),
            gauge_kind: "lowdin_atomic_projection".to_string(),
            reference_kind: "vbm".to_string(),
            reference_energy_ha: 0.0,
            lattice_vectors_bohr: [
                [6.0, 0.0, 0.0],
                [0.0, 6.0, 0.0],
                [0.0, 0.0, 6.0 * (n_orb as f64)],
            ],
            orbitals,
            wigner_seitz_points: hr.blocks.len(),
            hr_hermiticity_defect_ha: 0.0,
            hamiltonian: hr,
        }
    }
}

impl SubspaceProvider for CountingSubspaceProvider {
    fn compute_component(
        &mut self,
        dft_toml_path: &Path,
    ) -> Result<SubspaceComponentOutput, WorkflowError> {
        self.calls += 1;
        self.called_paths.push(dft_toml_path.to_path_buf());
        let is_lead = fs::canonicalize(dft_toml_path).ok()
            == fs::canonicalize(&self.lead_path).ok()
            || dft_toml_path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains("lead"));
        Ok(self.make_output(is_lead))
    }
}

// ============================================================================
// Test 1: Explicit [task].type Parsing (Never Guesses from [negf])
// ============================================================================

#[test]
fn parse_task_type_is_explicit_and_never_guesses() {
    assert_eq!(
        parse_task_type("[task]\ntype = \"negf\"\n[negf]\nmode = \"reuse\"\n").unwrap(),
        Some("negf".to_string())
    );
    assert_eq!(
        parse_task_type("[task]\ntype = \"scf\"\n").unwrap(),
        Some("scf".to_string())
    );
    // Presence of [negf] without [task] MUST return None (never guess!).
    assert_eq!(
        parse_task_type("[negf]\nmode = \"reuse\"\nwork_dir = \"w\"\n").unwrap(),
        None
    );
    assert!(parse_task_type("task = 42\n").is_err());
    assert!(parse_task_type("[task]\ntype = 123\n").is_err());
}

// ============================================================================
// Test 2: JSON Schema Draft 2020-12 Validation via `jsonschema`
// ============================================================================

#[test]
fn negf_workflow_json_schema_validates_examples_and_rejects_invalid() {
    let schema = negf_workflow_json_schema();
    let validator = jsonschema::validator_for(&schema).expect("valid Draft 2020-12 schema");

    let run_toml = r#"
[task]
type = "negf"

[negf]
mode = "run"
work_dir = "negf_work"

[negf.dft]
left = "lead.toml"
symmetric_leads = true
device = "device.toml"

[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"

[[negf.runs]]
name = "baseline_tx"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energy_grid = { min = -1.0, max = 1.0, count = 5 }
"#;
    let run_val: Value =
        serde_json::to_value(toml::from_str::<toml::Table>(run_toml).unwrap()).unwrap();
    assert!(
        validator.is_valid(&run_val),
        "run example failed schema: {:?}",
        validator.iter_errors(&run_val).collect::<Vec<_>>()
    );

    let reuse_toml = r#"
[task]
type = "negf"

[negf]
mode = "reuse"
work_dir = "negf_work"

[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"

[[negf.runs]]
name = "iv_300k"
kind = "iv"
energy_unit = "ev"
eta = 1e-7
k_perp = [2, 2]
spin_degeneracy = 2
fermi_energy = 0.0
temperature_k = 300.0
bias_split = 0.5
biases = [-0.2, 0.0, 0.2]
"#;
    let reuse_val: Value =
        serde_json::to_value(toml::from_str::<toml::Table>(reuse_toml).unwrap()).unwrap();
    assert!(
        validator.is_valid(&reuse_val),
        "reuse example failed schema: {:?}",
        validator.iter_errors(&reuse_val).collect::<Vec<_>>()
    );

    // Invalid: reuse + [negf.dft] must be rejected by JSON Schema.
    let bad_reuse = r#"
[task]
type = "negf"
[negf]
mode = "reuse"
work_dir = "negf_work"
[negf.dft]
left = "lead.toml"
symmetric_leads = true
device = "device.toml"
[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"
[[negf.runs]]
name = "r1"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energies = [0.0]
"#;
    let bad_val: Value =
        serde_json::to_value(toml::from_str::<toml::Table>(bad_reuse).unwrap()).unwrap();
    assert!(!validator.is_valid(&bad_val));

    // Invalid: flat [transport] must be rejected by JSON Schema.
    let bad_flat = json!({
        "task": { "type": "negf" },
        "transport": { "eta": 1e-7 },
        "negf": reuse_val["negf"]
    });
    assert!(!validator.is_valid(&bad_flat));
}

// ============================================================================
// Test 3: End-to-End Run -> Reuse, Read-Only Cache, Byte-for-Byte Preservation,
//         and Exact Old-CLI Parity (baandi negf-device & baandi negf-iv)
// ============================================================================

#[test]
fn run_reuse_readonly_cache_and_old_cli_parity() {
    let case = TempCase::new("parity");
    fs::write(case.0.join("ion.upf"), synthetic_atomic_upf(2.0)).unwrap();
    let lead_toml = case.0.join("lead.toml");
    let dev_toml = case.0.join("device.toml");
    write_dft_toml(&lead_toml, "Lead", "ion.upf", 1);
    write_dft_toml(&dev_toml, "Device 5PL", "ion.upf", 5);

    let (lead_hr, dev_hr, gamma_e_ha) = build_real_subspace_lead_and_device();
    let e_mid_ev = from_hartree(gamma_e_ha, EnergyUnit::ElectronVolt);
    let e1_ev = e_mid_ev - 0.15;
    let e2_ev = e_mid_ev;
    let e3_ev = e_mid_ev + 0.15;

    let workflow_toml = case.0.join("workflow.toml");
    fs::write(
        &workflow_toml,
        format!(
            r#"[task]
type = "negf"

[negf]
mode = "run"
work_dir = "work_negf"

[negf.dft]
left = "lead.toml"
symmetric_leads = true
device = "device.toml"

[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"

[negf.junction.tolerances]
preset = "exact"

[[negf.runs]]
name = "baseline_tx"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [2, 2]
spin_degeneracy = 2
energies = [{e1_ev:.12}, {e2_ev:.12}, {e3_ev:.12}]

[[negf.runs]]
name = "baseline_iv"
kind = "iv"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
fermi_energy = {e_mid_ev:.12}
temperature_k = 300.0
bias_split = 0.5
biases = [-0.2, 0.0, 0.2]
"#
        ),
    )
    .unwrap();

    let mut provider = CountingSubspaceProvider {
        lead_path: lead_toml.clone(),
        lead_hr,
        device_hr: dev_hr,
        certified: true,
        calls: 0,
        called_paths: Vec::new(),
    };

    let rep1 = execute_from_toml(&workflow_toml, &mut provider).expect("mode=run execute");
    assert_eq!(rep1.scope, WORKFLOW_SCOPE_TAG);
    assert_eq!(rep1.mode, "run");
    assert_eq!(rep1.status, InvocationStatus::Ok);
    assert_eq!(rep1.exit_code(), 0);
    assert!(rep1.dft_invoked);
    assert!(!rep1.cache_hit);
    // symmetric_leads = true -> ONLY 2 upstream calls (left + device; zero duplicate lead SCF!).
    assert_eq!(provider.calls, 2);
    assert_eq!(rep1.runs.len(), 2);
    assert_eq!(rep1.runs[0].status, RunOutcomeStatus::Ok);
    assert_eq!(rep1.runs[1].status, RunOutcomeStatus::Ok);

    let work_dir = case.0.join("work_negf");
    let cache_dir = work_dir.join("cache").join(&rep1.cache_key);
    assert!(cache_dir.join("bundle.json").is_file());
    assert!(cache_dir.join("left_hr.json").is_file());
    assert!(cache_dir.join("left_hr.dat").is_file());
    assert!(cache_dir.join("right_hr.json").is_file());
    assert!(cache_dir.join("right_hr.dat").is_file());
    assert!(cache_dir.join("device_hr.json").is_file());
    assert!(cache_dir.join("device_hr.dat").is_file());
    assert!(
        !work_dir.join(".negf.lock").exists(),
        "lock must be released"
    );

    // Old CLI parity 1: `baandi negf-device` on the cached `*_hr.dat` files!
    let eta_ha = dft_units::to_hartree(1e-7, EnergyUnit::ElectronVolt);
    let e1_ha = dft_units::to_hartree(e1_ev, EnergyUnit::ElectronVolt);
    let e2_ha = dft_units::to_hartree(e2_ev, EnergyUnit::ElectronVolt);
    let e3_ha = dft_units::to_hartree(e3_ev, EnergyUnit::ElectronVolt);
    let old_dev_dir = case.0.join("old_negf_device");
    let old_dev = case
        .baandi_cmd()
        .args([
            "negf-device",
            cache_dir.join("left_hr.dat").to_str().unwrap(),
            cache_dir.join("right_hr.dat").to_str().unwrap(),
            cache_dir.join("device_hr.dat").to_str().unwrap(),
        ])
        .args(["--output-dir", old_dev_dir.to_str().unwrap()])
        .args(["--axis", "2", "--k-perp", "2x2"])
        .args(["--eta", &format!("{eta_ha:.16e}")])
        .args([
            "--wrap-policy",
            "cut-periodic",
            "--energy-frame",
            "left-lead",
            "--preset",
            "exact",
        ])
        .args([
            "--energies",
            &format!("{e1_ha:.16e},{e2_ha:.16e},{e3_ha:.16e}"),
        ])
        .output()
        .unwrap();
    assert!(
        old_dev.status.success(),
        "old negf-device failed:\n{}\n{}",
        String::from_utf8_lossy(&old_dev.stdout),
        String::from_utf8_lossy(&old_dev.stderr)
    );
    let wf_tx: Value = serde_json::from_slice(
        &fs::read(work_dir.join("runs/baseline_tx/negf_device.json")).unwrap(),
    )
    .unwrap();
    let old_tx: Value =
        serde_json::from_slice(&fs::read(old_dev_dir.join("negf_device.json")).unwrap()).unwrap();
    for i in 0..3 {
        let t_wf = wf_tx["points"][i]["transmission"].as_f64().unwrap();
        let t_old = old_tx["points"][i]["transmission"].as_f64().unwrap();
        assert!(
            (t_wf - t_old).abs() <= 1e-6,
            "negf-device parity mismatch at point {i}: wf={t_wf} old={t_old} (diff={:.3e}; 8-decimal hr.dat quantization floor)",
            (t_wf - t_old).abs()
        );
    }

    // Old CLI parity 2: `baandi negf-iv` on the cached `*_hr.dat` files!
    let old_iv_dir = case.0.join("old_negf_iv");
    let old_iv = case
        .baandi_cmd()
        .args(["negf-iv"])
        .args(["--left-hr", cache_dir.join("left_hr.dat").to_str().unwrap()])
        .args([
            "--right-hr",
            cache_dir.join("right_hr.dat").to_str().unwrap(),
        ])
        .args([
            "--device-hr",
            cache_dir.join("device_hr.dat").to_str().unwrap(),
        ])
        .args(["--output-dir", old_iv_dir.to_str().unwrap()])
        .args(["--axis", "2", "--k-perp", "1x1"])
        .args(["--eta", &format!("{eta_ha:.16e}")])
        .args([
            "--wrap-policy",
            "cut-periodic",
            "--energy-frame",
            "left-lead",
            "--preset",
            "exact",
        ])
        .args(["--ef-ev", &format!("{e_mid_ev:.12}")])
        .args([
            "--temp-k",
            "300.0",
            "--bias-split",
            "0.5",
            "--spin-degeneracy",
            "2",
        ])
        .args(["--bias-ev", "-0.2,0.0,0.2"])
        .output()
        .unwrap();
    assert!(
        old_iv.status.success(),
        "old negf-iv failed:\n{}\n{}",
        String::from_utf8_lossy(&old_iv.stdout),
        String::from_utf8_lossy(&old_iv.stderr)
    );
    let wf_iv: Value =
        serde_json::from_slice(&fs::read(work_dir.join("runs/baseline_iv/negf_iv.json")).unwrap())
            .unwrap();
    let old_iv_json: Value =
        serde_json::from_slice(&fs::read(old_iv_dir.join("negf_iv.json")).unwrap()).unwrap();
    assert_eq!(wf_iv["model"], "fixed_h_landauer_non_self_consistent");
    for i in 0..3 {
        let i_wf = wf_iv["points"][i]["current_e_over_h_ha"].as_f64().unwrap();
        let i_old = old_iv_json["points"][i]["current_e_over_h_ha"]
            .as_f64()
            .unwrap();
        let i_au_wf = wf_iv["points"][i]["current_au"].as_f64().unwrap();
        let i_au_old = old_iv_json["points"][i]["current_au"].as_f64().unwrap();
        let g_wf = wf_iv["points"][i]["conductance_e2_over_h"]
            .as_f64()
            .unwrap();
        let g_old = old_iv_json["points"][i]["conductance_e2_over_h"]
            .as_f64()
            .unwrap();
        assert!(
            (i_wf - i_old).abs() <= 1e-6,
            "negf-iv I(Ha) parity mismatch at point {i}: wf={i_wf} old={i_old}"
        );
        assert!(
            (i_au_wf - i_au_old).abs() <= 1e-6,
            "negf-iv I(au) parity mismatch at point {i}: wf={i_au_wf} old={i_au_old}"
        );
        assert!(
            (g_wf - g_old).abs() <= 1e-6,
            "negf-iv dI/dV parity mismatch at point {i}: wf={g_wf} old={g_old}"
        );
    }

    // Snapshot first-run outputs byte-for-byte before running `mode = "reuse"`!
    let snap_tx = dir_sha256_snapshot(&work_dir.join("runs/baseline_tx"));
    let snap_iv = dir_sha256_snapshot(&work_dir.join("runs/baseline_iv"));

    // Make `<work_dir>/cache` read-only to prove `mode = "reuse"` never mutates cache!
    #[cfg(unix)]
    set_tree_writable(&work_dir.join("cache"), false).unwrap();

    let alt_toml = case.0.join("transport-alt.toml");
    fs::write(
        &alt_toml,
        format!(
            r#"[task]
type = "negf"

[negf]
mode = "reuse"
work_dir = "work_negf"

[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"

[negf.junction.tolerances]
preset = "exact"

[[negf.runs]]
name = "alt_tx_1x1"
kind = "transmission"
energy_unit = "ha"
eta = 1e-9
k_perp = [1, 1]
spin_degeneracy = 2
energy_grid = {{ min = {e1_ha:.12}, max = {e3_ha:.12}, count = 3 }}

[[negf.runs]]
name = "alt_iv_100k"
kind = "iv"
energy_unit = "ev"
eta = 1e-7
k_perp = [2, 2]
spin_degeneracy = 1
fermi_energy = {e_mid_ev:.12}
temperature_k = 100.0
bias_split = 0.5
bias_grid = {{ min = -0.1, max = 0.1, count = 3 }}
"#
        ),
    )
    .unwrap();

    let calls_before_reuse = provider.calls;
    let rep2 = execute_from_toml(&alt_toml, &mut provider).expect("mode=reuse on read-only cache");
    assert_eq!(rep2.mode, "reuse");
    assert_eq!(rep2.status, InvocationStatus::Ok);
    assert!(!rep2.dft_invoked);
    assert!(rep2.cache_hit);
    assert_eq!(rep2.cache_key, rep1.cache_key);
    assert_eq!(
        provider.calls, calls_before_reuse,
        "zero DFT calls in reuse"
    );

    // Verify first run outputs are 100% preserved byte-for-byte!
    assert_eq!(
        dir_sha256_snapshot(&work_dir.join("runs/baseline_tx")),
        snap_tx
    );
    assert_eq!(
        dir_sha256_snapshot(&work_dir.join("runs/baseline_iv")),
        snap_iv
    );

    // Verify partial failure: Run 1 (`fresh_partial_ok`) succeeds while Run 2 (`baseline_tx`)
    // collides with an existing directory -> status == PartialFailure, exit_code == 1,
    // fresh_partial_ok committed atomically, baseline_tx preserved byte-for-byte!
    let partial_toml = case.0.join("partial.toml");
    fs::write(
        &partial_toml,
        format!(
            r#"[task]
type = "negf"

[negf]
mode = "reuse"
work_dir = "work_negf"

[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"

[negf.junction.tolerances]
preset = "exact"

[[negf.runs]]
name = "fresh_partial_ok"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energies = [{e2_ev:.12}]

[[negf.runs]]
name = "baseline_tx"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energies = [{e2_ev:.12}]
"#
        ),
    )
    .unwrap();

    let rep_partial = execute_from_toml(&partial_toml, &mut provider).expect("partial report");
    assert_eq!(rep_partial.status, InvocationStatus::PartialFailure);
    assert_eq!(rep_partial.exit_code(), 1);
    assert_eq!(rep_partial.runs[0].status, RunOutcomeStatus::Ok);
    assert_eq!(rep_partial.runs[1].status, RunOutcomeStatus::Failed);
    assert!(
        rep_partial.runs[1]
            .error
            .as_deref()
            .unwrap()
            .contains("already exists")
    );
    assert!(
        work_dir
            .join("runs/fresh_partial_ok/run_summary.json")
            .is_file()
    );
    assert_eq!(
        dir_sha256_snapshot(&work_dir.join("runs/baseline_tx")),
        snap_tx
    );
    // Confirm zero leftover `.tmp-*` staging directories in runs/.
    for entry in fs::read_dir(work_dir.join("runs")).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_string();
        assert!(!name.starts_with(".tmp-"), "leftover temp dir: {name}");
    }

    #[cfg(unix)]
    set_tree_writable(&work_dir.join("cache"), true).unwrap();
}

// ============================================================================
// Test 4: Invalidation, Tamper, Uncertified SCF, Lock & Schema Negative Controls
// ============================================================================

#[test]
fn invalidation_tamper_uncertified_and_schema_fail_closed() {
    let case = TempCase::new("failclosed");
    let upf_path = case.0.join("ion.upf");
    fs::write(&upf_path, synthetic_atomic_upf(2.0)).unwrap();
    let lead_toml = case.0.join("lead.toml");
    let right_diff_toml = case.0.join("right_diff.toml");
    let dev_toml = case.0.join("device.toml");
    write_dft_toml(&lead_toml, "Lead", "ion.upf", 1);
    write_dft_toml(&right_diff_toml, "Different Lead", "ion.upf", 1);
    write_dft_toml(&dev_toml, "Device 5PL", "ion.upf", 5);

    let (lead_hr, dev_hr, gamma_e_ha) = build_real_subspace_lead_and_device();
    let e_ev = from_hartree(gamma_e_ha, EnergyUnit::ElectronVolt);

    let run_toml = case.0.join("run1.toml");
    fs::write(
        &run_toml,
        format!(
            r#"[task]
type = "negf"
[negf]
mode = "run"
work_dir = "w"
[negf.dft]
left = "lead.toml"
symmetric_leads = true
device = "device.toml"
[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"
[negf.junction.tolerances]
preset = "exact"
[[negf.runs]]
name = "r1"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energies = [{e_ev:.12}]
"#
        ),
    )
    .unwrap();

    // (a) Missing cache in mode = "reuse" fails closed with zero provider calls.
    let reuse_toml = case.0.join("reuse.toml");
    fs::write(
        &reuse_toml,
        format!(
            r#"[task]
type = "negf"
[negf]
mode = "reuse"
work_dir = "w"
[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"
[negf.junction.tolerances]
preset = "exact"
[[negf.runs]]
name = "r_reuse"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energies = [{e_ev:.12}]
"#
        ),
    )
    .unwrap();

    let mut uncert_provider = CountingSubspaceProvider {
        lead_path: lead_toml.clone(),
        lead_hr: lead_hr.clone(),
        device_hr: dev_hr.clone(),
        certified: false,
        calls: 0,
        called_paths: Vec::new(),
    };
    assert!(matches!(
        execute_from_toml(&reuse_toml, &mut uncert_provider),
        Err(WorkflowError::Cache(_))
    ));
    assert_eq!(uncert_provider.calls, 0);

    // (b) Provider returning certified_scf = false fails closed before committing cache!
    assert!(matches!(
        execute_from_toml(&run_toml, &mut uncert_provider),
        Err(WorkflowError::Provider(_))
    ));
    assert!(!case.0.join("w/cache/active.json").exists());

    // (c) Valid initial run creates verified cache.
    let mut provider = CountingSubspaceProvider {
        lead_path: lead_toml.clone(),
        lead_hr: lead_hr.clone(),
        device_hr: dev_hr.clone(),
        certified: true,
        calls: 0,
        called_paths: Vec::new(),
    };
    let rep1 = execute_from_toml(&run_toml, &mut provider).unwrap();
    assert_eq!(rep1.status, InvocationStatus::Ok);
    let key1 = rep1.cache_key.clone();
    let work_dir = case.0.join("w");
    let cache_dir1 = work_dir.join("cache").join(&key1);

    // (d) Exclusive `.negf.lock` already held -> LockBusy!
    fs::write(work_dir.join(".negf.lock"), "busy").unwrap();
    assert!(matches!(
        execute_from_toml(&reuse_toml, &mut provider),
        Err(WorkflowError::LockBusy(_))
    ));
    fs::remove_file(work_dir.join(".negf.lock")).unwrap();

    // (e) Tamper cached `device_hr.json` -> reuse fails closed!
    let dev_hr_path = cache_dir1.join("device_hr.json");
    let orig_dev_hr = fs::read(&dev_hr_path).unwrap();
    let mut tampered = orig_dev_hr.clone();
    tampered.push(b' ');
    fs::write(&dev_hr_path, &tampered).unwrap();
    assert!(matches!(
        execute_from_toml(&reuse_toml, &mut provider),
        Err(WorkflowError::Cache(_))
    ));
    fs::write(&dev_hr_path, &orig_dev_hr).unwrap();

    // (f) Tamper `bundle.json` hash against `active.json` -> reuse fails closed!
    let bundle_path = cache_dir1.join("bundle.json");
    let orig_bundle = fs::read(&bundle_path).unwrap();
    let mut tampered_bundle = orig_bundle.clone();
    tampered_bundle.push(b'\n');
    fs::write(&bundle_path, &tampered_bundle).unwrap();
    assert!(matches!(
        execute_from_toml(&reuse_toml, &mut provider),
        Err(WorkflowError::Cache(_))
    ));

    // (f2) Tamper provenance inside `bundle.json` under explicit `cache_key` (bypassing active.json)
    //      -> recomputed content-addressed key check MUST fail closed!
    let mut bval_prov: Value = serde_json::from_slice(&orig_bundle).unwrap();
    bval_prov["symmetric_leads"] = json!(false);
    fs::write(&bundle_path, serde_json::to_vec_pretty(&bval_prov).unwrap()).unwrap();
    let explicit_reuse = case.0.join("explicit_reuse.toml");
    fs::write(
        &explicit_reuse,
        format!(
            r#"[task]
type = "negf"
[negf]
mode = "reuse"
work_dir = "w"
cache_key = "{key1}"
[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"
[[negf.runs]]
name = "r_exp"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energies = [{e_ev:.12}]
"#
        ),
    )
    .unwrap();
    assert!(matches!(
        execute_from_toml(&explicit_reuse, &mut provider),
        Err(WorkflowError::Cache(_))
    ));

    // (g) Set `certified_scf = false` inside `bundle.json` (and re-sign active.json) -> fails closed!
    let active_path = work_dir.join("cache/active.json");
    let orig_active = fs::read(&active_path).unwrap();
    let mut bval: Value = serde_json::from_slice(&orig_bundle).unwrap();
    bval["left"]["certified_scf"] = json!(false);
    let uncert_bundle_bytes = serde_json::to_vec_pretty(&bval).unwrap();
    let uncert_sha = sha256(&uncert_bundle_bytes);
    fs::write(&bundle_path, &uncert_bundle_bytes).unwrap();
    let mut aval: Value = serde_json::from_slice(&orig_active).unwrap();
    aval["bundle_sha256"] = json!(uncert_sha);
    fs::write(&active_path, serde_json::to_vec_pretty(&aval).unwrap()).unwrap();
    assert!(matches!(
        execute_from_toml(&reuse_toml, &mut provider),
        Err(WorkflowError::Cache(_))
    ));
    // Restore clean bundle + active.json.
    fs::write(&bundle_path, &orig_bundle).unwrap();
    fs::write(&active_path, &orig_active).unwrap();

    // (h) Mutate DFT TOML -> reuse fails closed (zero DFT); run produces a NEW cache_key!
    let orig_lead_toml = fs::read_to_string(&lead_toml).unwrap();
    fs::write(&lead_toml, format!("{orig_lead_toml}\n# mutated\n")).unwrap();
    let calls_before = provider.calls;
    assert!(matches!(
        execute_from_toml(&reuse_toml, &mut provider),
        Err(WorkflowError::Cache(_))
    ));
    assert_eq!(provider.calls, calls_before);

    let run2_toml = case.0.join("run2.toml");
    fs::write(
        &run2_toml,
        fs::read_to_string(&run_toml)
            .unwrap()
            .replace("name = \"r1\"", "name = \"r2\""),
    )
    .unwrap();
    let rep2 = execute_from_toml(&run2_toml, &mut provider).unwrap();
    assert_ne!(
        rep2.cache_key, key1,
        "mutated DFT TOML must fork new cache_key"
    );
    assert!(rep2.dft_invoked);

    // (i) Mutate UPF content -> reuse fails closed (zero DFT); run produces a NEW cache_key!
    let orig_upf = fs::read_to_string(&upf_path).unwrap();
    fs::write(&upf_path, format!("{orig_upf}\n<!-- mutated -->\n")).unwrap();
    let calls_before_upf = provider.calls;
    assert!(matches!(
        execute_from_toml(&reuse_toml, &mut provider),
        Err(WorkflowError::Cache(_))
    ));
    assert_eq!(provider.calls, calls_before_upf);

    let run3_toml = case.0.join("run3.toml");
    fs::write(
        &run3_toml,
        fs::read_to_string(&run_toml)
            .unwrap()
            .replace("name = \"r1\"", "name = \"r3\""),
    )
    .unwrap();
    let rep3 = execute_from_toml(&run3_toml, &mut provider).unwrap();
    assert_ne!(
        rep3.cache_key, rep2.cache_key,
        "mutated UPF must fork new cache_key"
    );
    assert!(rep3.dft_invoked);

    // (j) Symmetric leads = true with mismatched right -> fails closed!
    let bad_sym = case.0.join("bad_sym.toml");
    fs::write(
        &bad_sym,
        format!(
            r#"[task]
type = "negf"
[negf]
mode = "run"
work_dir = "w"
[negf.dft]
left = "lead.toml"
right = "right_diff.toml"
symmetric_leads = true
device = "device.toml"
[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"
[[negf.runs]]
name = "r_sym"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energies = [{e_ev:.12}]
"#
        ),
    )
    .unwrap();
    assert!(matches!(
        execute_from_toml(&bad_sym, &mut provider),
        Err(WorkflowError::Validation(_))
    ));

    // (k) Schema negative controls: reuse+[negf.dft], flat [transport], unknown field,
    //     missing eta/energy_unit/k_perp, symmetric_leads=false without right, duplicate run name.
    let bad_cases = [
        (
            "reuse_with_dft",
            "[task]\ntype = 'negf'\n[negf]\nmode = 'reuse'\nwork_dir = 'w'\n[negf.dft]\nleft = 'lead.toml'\nsymmetric_leads = true\ndevice = 'device.toml'\n[negf.junction]\naxis = 'a2'\nwrap_around = 'cut_periodic_boundary'\nalignment = 'shift_device_to_leads'\nenergy_frame = 'left_lead'\n[[negf.runs]]\nname = 'a'\nkind = 'transmission'\nenergy_unit = 'ev'\neta = 1e-7\nk_perp = [1, 1]\nspin_degeneracy = 2\nenergies = [0.0]\n",
        ),
        (
            "flat_transport",
            "[task]\ntype = 'negf'\n[transport]\neta = 1e-7\n[negf]\nmode = 'reuse'\nwork_dir = 'w'\n[negf.junction]\naxis = 'a2'\nwrap_around = 'cut_periodic_boundary'\nalignment = 'shift_device_to_leads'\nenergy_frame = 'left_lead'\n[[negf.runs]]\nname = 'a'\nkind = 'transmission'\nenergy_unit = 'ev'\neta = 1e-7\nk_perp = [1, 1]\nspin_degeneracy = 2\nenergies = [0.0]\n",
        ),
        (
            "unknown_field",
            "[task]\ntype = 'negf'\n[negf]\nmode = 'reuse'\nwork_dir = 'w'\nbogus = 1\n[negf.junction]\naxis = 'a2'\nwrap_around = 'cut_periodic_boundary'\nalignment = 'shift_device_to_leads'\nenergy_frame = 'left_lead'\n[[negf.runs]]\nname = 'a'\nkind = 'transmission'\nenergy_unit = 'ev'\neta = 1e-7\nk_perp = [1, 1]\nspin_degeneracy = 2\nenergies = [0.0]\n",
        ),
        (
            "missing_eta",
            "[task]\ntype = 'negf'\n[negf]\nmode = 'reuse'\nwork_dir = 'w'\n[negf.junction]\naxis = 'a2'\nwrap_around = 'cut_periodic_boundary'\nalignment = 'shift_device_to_leads'\nenergy_frame = 'left_lead'\n[[negf.runs]]\nname = 'a'\nkind = 'transmission'\nenergy_unit = 'ev'\nk_perp = [1, 1]\nspin_degeneracy = 2\nenergies = [0.0]\n",
        ),
        (
            "asym_without_right",
            "[task]\ntype = 'negf'\n[negf]\nmode = 'run'\nwork_dir = 'w'\n[negf.dft]\nleft = 'lead.toml'\nsymmetric_leads = false\ndevice = 'device.toml'\n[negf.junction]\naxis = 'a2'\nwrap_around = 'cut_periodic_boundary'\nalignment = 'shift_device_to_leads'\nenergy_frame = 'left_lead'\n[[negf.runs]]\nname = 'a'\nkind = 'transmission'\nenergy_unit = 'ev'\neta = 1e-7\nk_perp = [1, 1]\nspin_degeneracy = 2\nenergies = [0.0]\n",
        ),
        (
            "duplicate_run_name",
            "[task]\ntype = 'negf'\n[negf]\nmode = 'reuse'\nwork_dir = 'w'\n[negf.junction]\naxis = 'a2'\nwrap_around = 'cut_periodic_boundary'\nalignment = 'shift_device_to_leads'\nenergy_frame = 'left_lead'\n[[negf.runs]]\nname = 'dup'\nkind = 'transmission'\nenergy_unit = 'ev'\neta = 1e-7\nk_perp = [1, 1]\nspin_degeneracy = 2\nenergies = [0.0]\n[[negf.runs]]\nname = 'dup'\nkind = 'transmission'\nenergy_unit = 'ev'\neta = 1e-7\nk_perp = [1, 1]\nspin_degeneracy = 2\nenergies = [0.1]\n",
        ),
    ];
    for (tag, toml_str) in bad_cases {
        let p = case.0.join(format!("bad_{tag}.toml"));
        fs::write(&p, toml_str).unwrap();
        assert!(
            validate_workflow_file(&p).is_err(),
            "expected validation error for {tag}"
        );
    }
}

// ============================================================================
// Test 5 (Commit 2): Real Compiled `baandi` Binary E2E CLI Tests
//   - `baandi transport-gnr.toml` (positional alias, REAL in-process SCF+subspace)
//   - `baandi -i transport-alt.toml` (`mode = "reuse"` + read-only cache)
//   - `baandi` (default `input.toml` in cwd)
//   - `baandi -i a.toml b.toml` (singular-source conflict rejection)
//   - `baandi validate` on valid/invalid `[task] type = "negf"` files
//   - non-zero exit code on `partial_failure` preserving succeeded run 1
// ============================================================================

#[test]
fn cli_e2e_positional_flag_default_and_conflict_guards() {
    let case = TempCase::new("cli_e2e");
    fs::write(case.0.join("ion.upf"), synthetic_atomic_upf(2.0)).unwrap();

    // Real plane-wave 1-atom primitive lead (`8x8x8 Bohr`, `ecutwfc_ry = 10.0`, `kgrid = [1, 1, 5]`,
    // `subspace k_mesh = [1, 1, 5]`) and exactly commensurate 5-atom supercell (`8x8x40 Bohr`,
    // `kgrid = [1, 1, 1]`, `subspace k_mesh = [1, 1, 1]` -> identical 5-cell BvK supercell,
    // |H(±2)| = 2.66e-6 Ha << 1e-4 Ha so explicit `[negf.junction.packing] max_layer_cells = 1`
    // gives exact n_PL = 1 with `left_outer=[0], left_inner=[1], central=[2], right_inner=[3],
    // right_outer=[4]` and outer H00/H01 match to ~1e-6).
    let lead_toml = case.0.join("lead.toml");
    fs::write(
        &lead_toml,
        concat!(
            "[system]\n",
            "name = 'NEGF CLI E2E 1-atom lead (5-cell BvK)'\n",
            "lattice_unit = 'bohr'\n",
            "lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.0]\n",
            "[pseudopotentials]\n",
            "Xx = 'ion.upf'\n",
            "[basis]\n",
            "ecutwfc_ry = 8.0\n",
            "kgrid = [1, 1, 12]\n",
            "[xc]\n",
            "functional = 'lda-pw'\n",
            "[scf]\n",
            "max_iterations = 150\n",
            "[subspace]\n",
            "k_mesh = [1, 1, 36]\n",
            "bands = 6\n",
            "band_range = [1, 1]\n",
            "species = 'Xx'\n",
            "l = 0\n",
        ),
    )
    .unwrap();

    let dev_toml = case.0.join("device.toml");
    fs::write(
        &dev_toml,
        concat!(
            "[system]\n",
            "name = 'NEGF CLI E2E 4-PL (12-atom, n_PL=3) commensurate supercell'\n",
            "lattice_unit = 'bohr'\n",
            "lattice_vectors = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 72.0]]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.0]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.08333333333333333]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.16666666666666666]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.25]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.3333333333333333]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.4166666666666667]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.5]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.5833333333333334]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.6666666666666666]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.75]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.8333333333333334]\n",
            "[[system.atoms]]\n",
            "species = 'Xx'\n",
            "fractional = [0.0, 0.0, 0.9166666666666666]\n",
            "[pseudopotentials]\n",
            "Xx = 'ion.upf'\n",
            "[basis]\n",
            "ecutwfc_ry = 8.0\n",
            "kgrid = [1, 1, 1]\n",
            "[xc]\n",
            "functional = 'lda-pw'\n",
            "[scf]\n",
            "max_iterations = 150\n",
            "[subspace]\n",
            "k_mesh = [1, 1, 3]\n",
            "bands = 16\n",
            "band_range = [1, 12]\n",
            "species = 'Xx'\n",
            "l = 0\n",
        ),
    )
    .unwrap();

    let wf_run = case.0.join("transport-gnr.toml");
    fs::write(
        &wf_run,
        concat!(
            "[task]\n",
            "type = \"negf\"\n\n",
            "[negf]\n",
            "mode = \"run\"\n",
            "work_dir = \"cli_work\"\n\n",
            "[negf.dft]\n",
            "left = \"lead.toml\"\n",
            "symmetric_leads = true\n",
            "device = \"device.toml\"\n\n",
            "[negf.junction]\n",
            "axis = \"a2\"\n",
            "wrap_around = \"cut_periodic_boundary\"\n",
            "alignment = \"shift_device_to_leads\"\n",
            "energy_frame = \"left_lead\"\n\n",
            "[negf.junction.packing]\n",
            "max_layer_cells = 3\n",
            "max_dropped_norm_ha = 2e-3\n\n",
            "[negf.junction.tolerances]\n",
            "preset = \"dft\"\n",
            "tol_h01 = 0.05\n",
            "tol_range = 0.05\n",
            "tol_wrap = 0.15\n\n",
            "[[negf.runs]]\n",
            "name = \"cli_tx\"\n",
            "kind = \"transmission\"\n",
            "energy_unit = \"ev\"\n",
            "eta = 1e-6\n",
            "k_perp = [1, 1]\n",
            "spin_degeneracy = 2\n",
            "energies = [-10.18, -10.14, -10.10, -5.0]\n\n",
            "[[negf.runs]]\n",
            "name = \"cli_iv\"\n",
            "kind = \"iv\"\n",
            "energy_unit = \"ev\"\n",
            "eta = 1e-6\n",
            "k_perp = [1, 1]\n",
            "spin_degeneracy = 2\n",
            "fermi_energy = -10.14\n",
            "temperature_k = 300.0\n",
            "bias_split = 0.5\n",
            "biases = [-0.1, 0.0, 0.1]\n",
        ),
    )
    .unwrap();

    let wf_reuse = case.0.join("transport-alt.toml");
    fs::write(
        &wf_reuse,
        concat!(
            "[task]\n",
            "type = \"negf\"\n\n",
            "[negf]\n",
            "mode = \"reuse\"\n",
            "work_dir = \"cli_work\"\n\n",
            "[negf.junction]\n",
            "axis = \"a2\"\n",
            "wrap_around = \"cut_periodic_boundary\"\n",
            "alignment = \"shift_device_to_leads\"\n",
            "energy_frame = \"left_lead\"\n\n",
            "[negf.junction.packing]\n",
            "max_layer_cells = 3\n",
            "max_dropped_norm_ha = 2e-3\n\n",
            "[negf.junction.tolerances]\n",
            "preset = \"dft\"\n",
            "tol_h01 = 0.05\n",
            "tol_range = 0.05\n",
            "tol_wrap = 0.15\n\n",
            "[[negf.runs]]\n",
            "name = \"cli_reuse_tx\"\n",
            "kind = \"transmission\"\n",
            "energy_unit = \"ev\"\n",
            "eta = 1e-6\n",
            "k_perp = [2, 2]\n",
            "spin_degeneracy = 2\n",
            "energy_grid = { min = -10.18, max = -10.10, count = 4 }\n",
        ),
    )
    .unwrap();

    // 1. `baandi validate` accepts valid run & reuse TOMLs and rejects invalid ones.
    let val_run = case
        .baandi_cmd()
        .args(["validate", "transport-gnr.toml", "--json"])
        .output()
        .unwrap();
    assert!(
        val_run.status.success(),
        "validate run failed:\n{}\n{}",
        String::from_utf8_lossy(&val_run.stdout),
        String::from_utf8_lossy(&val_run.stderr)
    );
    let val_json: Value = serde_json::from_slice(&val_run.stdout).unwrap();
    assert_eq!(val_json["valid"], true);
    assert_eq!(val_json["task"], "negf");
    assert_eq!(val_json["mode"], "run");

    let val_reuse = case
        .baandi_cmd()
        .args(["validate", "transport-alt.toml"])
        .output()
        .unwrap();
    assert!(val_reuse.status.success());

    let bad_toml = case.0.join("bad_negf.toml");
    fs::write(
        &bad_toml,
        "[task]\ntype = 'negf'\n[negf]\nmode = 'reuse'\nwork_dir = 'cli_work'\n[negf.dft]\nleft = 'lead.toml'\nsymmetric_leads = true\ndevice = 'device.toml'\n",
    )
    .unwrap();
    let val_bad = case
        .baandi_cmd()
        .args(["validate", "bad_negf.toml"])
        .output()
        .unwrap();
    assert!(
        !val_bad.status.success(),
        "bad NEGF TOML must fail validate"
    );

    for task in ["negf", "negf-poisson-3d-model"] {
        fs::write(
            case.0.join("mixed.toml"),
            format!("[task]\ntype = '{task}'\n[negf]\n[negf_poisson_3d_model]\n"),
        )
        .unwrap();
        for args in [vec!["mixed.toml"], vec!["validate", "mixed.toml", "--json"]] {
            let output = case.baandi_cmd().args(args).output().unwrap();
            assert!(!output.status.success(), "mixed tables accepted for {task}");
        }
    }

    // 2. Positional invocation: `baandi transport-gnr.toml` runs real in-process SCF + subspace!
    let out1 = case
        .baandi_cmd()
        .arg("transport-gnr.toml")
        .output()
        .unwrap();
    assert!(
        out1.status.success(),
        "baandi transport-gnr.toml failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out1.stdout),
        String::from_utf8_lossy(&out1.stderr)
    );
    assert!(
        !case.0.join("results").exists(),
        "must not create stray results/ dir in cwd"
    );
    let work_dir = case.0.join("cli_work");
    assert!(work_dir.join("cache/active.json").is_file());
    assert!(work_dir.join("runs/cli_tx/negf_device.json").is_file());
    assert!(work_dir.join("runs/cli_iv/negf_iv.json").is_file());
    let snap_tx = dir_sha256_snapshot(&work_dir.join("runs/cli_tx"));
    let snap_iv = dir_sha256_snapshot(&work_dir.join("runs/cli_iv"));

    // 3. Explicit `-i` flag: `baandi -i transport-alt.toml` under read-only cache!
    #[cfg(unix)]
    set_tree_writable(&work_dir.join("cache"), false).unwrap();

    let out2 = case
        .baandi_cmd()
        .args(["-i", "transport-alt.toml"])
        .output()
        .unwrap();
    assert!(
        out2.status.success(),
        "baandi -i transport-alt.toml failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out2.stdout),
        String::from_utf8_lossy(&out2.stderr)
    );
    let reuse_sum: Value = serde_json::from_slice(
        &fs::read(work_dir.join("runs/cli_reuse_tx/run_summary.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(reuse_sum["dft_invoked"], false);
    assert_eq!(dir_sha256_snapshot(&work_dir.join("runs/cli_tx")), snap_tx);
    assert_eq!(dir_sha256_snapshot(&work_dir.join("runs/cli_iv")), snap_iv);

    // 4. Bare `baandi` (default `input.toml` in cwd)!
    fs::write(
        case.0.join("input.toml"),
        concat!(
            "[task]\n",
            "type = \"negf\"\n\n",
            "[negf]\n",
            "mode = \"reuse\"\n",
            "work_dir = \"cli_work\"\n\n",
            "[negf.junction]\n",
            "axis = \"a2\"\n",
            "wrap_around = \"cut_periodic_boundary\"\n",
            "alignment = \"shift_device_to_leads\"\n",
            "energy_frame = \"left_lead\"\n\n",
            "[negf.junction.packing]\n",
            "max_layer_cells = 3\n",
            "max_dropped_norm_ha = 2e-3\n\n",
            "[negf.junction.tolerances]\n",
            "preset = \"dft\"\n",
            "tol_h01 = 0.05\n",
            "tol_range = 0.05\n",
            "tol_wrap = 0.15\n\n",
            "[[negf.runs]]\n",
            "name = \"cli_default_input\"\n",
            "kind = \"transmission\"\n",
            "energy_unit = \"ev\"\n",
            "eta = 1e-6\n",
            "k_perp = [1, 1]\n",
            "spin_degeneracy = 2\n",
            "energies = [0.0]\n",
        ),
    )
    .unwrap();
    let out_default = case.baandi_cmd().output().unwrap();
    assert!(
        out_default.status.success(),
        "bare `baandi` with default input.toml failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out_default.stdout),
        String::from_utf8_lossy(&out_default.stderr)
    );
    assert!(
        work_dir
            .join("runs/cli_default_input/run_summary.json")
            .is_file()
    );

    // 5. Singular-source conflict rejection: `baandi -i transport-alt.toml transport-gnr.toml`!
    let out_conflict = case
        .baandi_cmd()
        .args(["-i", "transport-alt.toml", "transport-gnr.toml"])
        .output()
        .unwrap();
    assert!(
        !out_conflict.status.success(),
        "conflicting -i and positional file must fail closed"
    );

    // 6. Partial failure through compiled CLI exits non-zero while preserving succeeded Run 1!
    let partial_cli = case.0.join("cli_partial.toml");
    fs::write(
        &partial_cli,
        concat!(
            "[task]\n",
            "type = \"negf\"\n\n",
            "[negf]\n",
            "mode = \"reuse\"\n",
            "work_dir = \"cli_work\"\n\n",
            "[negf.junction]\n",
            "axis = \"a2\"\n",
            "wrap_around = \"cut_periodic_boundary\"\n",
            "alignment = \"shift_device_to_leads\"\n",
            "energy_frame = \"left_lead\"\n\n",
            "[negf.junction.packing]\n",
            "max_layer_cells = 3\n",
            "max_dropped_norm_ha = 2e-3\n\n",
            "[negf.junction.tolerances]\n",
            "preset = \"dft\"\n",
            "tol_h01 = 0.05\n",
            "tol_range = 0.05\n",
            "tol_wrap = 0.15\n\n",
            "[[negf.runs]]\n",
            "name = \"cli_partial_ok\"\n",
            "kind = \"transmission\"\n",
            "energy_unit = \"ev\"\n",
            "eta = 1e-6\n",
            "k_perp = [1, 1]\n",
            "spin_degeneracy = 2\n",
            "energies = [0.0]\n\n",
            "[[negf.runs]]\n",
            "name = \"cli_tx\"\n",
            "kind = \"transmission\"\n",
            "energy_unit = \"ev\"\n",
            "eta = 1e-6\n",
            "k_perp = [1, 1]\n",
            "spin_degeneracy = 2\n",
            "energies = [0.0]\n",
        ),
    )
    .unwrap();
    let out_partial = case.baandi_cmd().arg("cli_partial.toml").output().unwrap();
    assert!(
        !out_partial.status.success(),
        "partial_failure must exit non-zero"
    );
    assert!(
        work_dir
            .join("runs/cli_partial_ok/run_summary.json")
            .is_file()
    );
    assert_eq!(dir_sha256_snapshot(&work_dir.join("runs/cli_tx")), snap_tx);

    #[cfg(unix)]
    set_tree_writable(&work_dir.join("cache"), true).unwrap();
}

// ============================================================================
// Test 6: Exact-Byte Cross-Build Producer Identity Isolation (PR #244 Aligned),
//         Dirty/Unknown Guards, Tampered Fingerprint & Legacy v1 Rejection
// ============================================================================

fn make_test_producer(
    git_commit: &str,
    source_tree_state: SourceTreeState,
    features: &[&str],
    executable_sha256: &str,
) -> ProducerIdentity {
    ProducerIdentity {
        producer_schema_version: PRODUCER_IDENTITY_SCHEMA_VERSION,
        package_name: env!("CARGO_PKG_NAME").to_string(),
        package_version: env!("CARGO_PKG_VERSION").to_string(),
        git_commit: git_commit.to_string(),
        source_tree_state,
        features: features.iter().map(|s| (*s).to_string()).collect(),
        backend: "faer".to_string(),
        target: "x86_64-unknown-linux-gnu".to_string(),
        profile: "release".to_string(),
        rustc_version: "rustc 1.99.1 (test-build)".to_string(),
        executable_sha256: executable_sha256.to_string(),
    }
}

fn write_producer_workflow_toml(
    path: &Path,
    mode: &str,
    work_dir: &str,
    cache_key: Option<&str>,
    run_name: &str,
    energy_ev: f64,
) {
    let dft_block = if mode == "run" {
        "[negf.dft]\nleft = \"lead.toml\"\nsymmetric_leads = true\ndevice = \"device.toml\"\n\n"
    } else {
        ""
    };
    let key_line = match cache_key {
        Some(k) => format!("cache_key = \"{k}\"\n"),
        None => String::new(),
    };
    fs::write(
        path,
        format!(
            r#"[task]
type = "negf"

[negf]
mode = "{mode}"
work_dir = "{work_dir}"
{key_line}
{dft_block}[negf.junction]
axis = "a2"
wrap_around = "cut_periodic_boundary"
alignment = "shift_device_to_leads"
energy_frame = "left_lead"

[negf.junction.tolerances]
preset = "exact"

[[negf.runs]]
name = "{run_name}"
kind = "transmission"
energy_unit = "ev"
eta = 1e-7
k_perp = [1, 1]
spin_degeneracy = 2
energies = [{energy_ev:.12}]
"#
        ),
    )
    .unwrap();
}

#[test]
fn cross_build_producer_identity_isolation_and_reuse_guards() {
    let case = TempCase::new("producer_id");
    fs::write(case.0.join("ion.upf"), synthetic_atomic_upf(2.0)).unwrap();
    let lead_toml = case.0.join("lead.toml");
    let dev_toml = case.0.join("device.toml");
    write_dft_toml(&lead_toml, "Lead", "ion.upf", 1);
    write_dft_toml(&dev_toml, "Device 5PL", "ion.upf", 5);

    let (lead_hr, dev_hr, gamma_e_ha) = build_real_subspace_lead_and_device();
    let e_ev = from_hartree(gamma_e_ha, EnergyUnit::ElectronVolt);

    let mut provider = CountingSubspaceProvider {
        lead_path: lead_toml.clone(),
        lead_hr,
        device_hr: dev_hr,
        certified: true,
        calls: 0,
        called_paths: Vec::new(),
    };

    let commit_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let commit_b = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    let exe_a = sha256(b"clean-binary-a");
    let exe_a_rebuilt = sha256(b"clean-binary-a-rebuilt-different-bytes");
    let exe_b = sha256(b"clean-binary-b");
    let exe_feat = sha256(b"clean-binary-dftd3");
    let exe_d1 = sha256(b"dirty-binary-1");
    let exe_d2 = sha256(b"dirty-binary-2");

    let build_a = make_test_producer(commit_a, SourceTreeState::Clean, &[], &exe_a);
    let build_a_diff_exe =
        make_test_producer(commit_a, SourceTreeState::Clean, &[], &exe_a_rebuilt);
    let build_b_commit = make_test_producer(commit_b, SourceTreeState::Clean, &[], &exe_b);
    let build_b_features =
        make_test_producer(commit_a, SourceTreeState::Clean, &["dftd3"], &exe_feat);
    let dirty_d1 = make_test_producer(commit_a, SourceTreeState::Dirty, &[], &exe_d1);
    let dirty_d2 = make_test_producer(commit_a, SourceTreeState::Dirty, &[], &exe_d2);
    let unknown_state = make_test_producer(commit_a, SourceTreeState::Unknown, &[], &exe_a);
    let unknown_commit = make_test_producer("unknown", SourceTreeState::Clean, &[], &exe_a);
    let invalid_exe_sha = make_test_producer(commit_a, SourceTreeState::Clean, &[], "not-a-sha");

    // 1. Build A (clean, commit A, exe_a) runs `mode = "run"` -> computes H(R) (calls == 2).
    let wf_a_run1 = case.0.join("a_run1.toml");
    write_producer_workflow_toml(&wf_a_run1, "run", "w", None, "a_run1", e_ev);
    let rep_a1 = execute_from_toml_with_producer(&wf_a_run1, &mut provider, &build_a).unwrap();
    assert_eq!(rep_a1.status, InvocationStatus::Ok);
    assert!(rep_a1.dft_invoked);
    assert!(!rep_a1.cache_hit);
    assert_eq!(provider.calls, 2);
    let key_a = rep_a1.cache_key.clone();
    let fp_a = build_a.fingerprint_sha256().unwrap();

    // Verify v2 schema, #244 producer_identity & producer_fingerprint_sha256 in bundle, active,
    // and run_summary.
    let work_dir = case.0.join("w");
    let bundle_a_val: Value = serde_json::from_slice(
        &fs::read(work_dir.join("cache").join(&key_a).join("bundle.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(bundle_a_val["cache_schema_version"], CACHE_SCHEMA_VERSION);
    assert_eq!(bundle_a_val["producer_fingerprint_sha256"], fp_a);
    assert_eq!(
        serde_json::from_value::<ProducerIdentity>(bundle_a_val["producer_identity"].clone())
            .unwrap(),
        build_a
    );
    let active_a_val: Value =
        serde_json::from_slice(&fs::read(work_dir.join("cache/active.json")).unwrap()).unwrap();
    assert_eq!(active_a_val["cache_schema_version"], CACHE_SCHEMA_VERSION);
    assert_eq!(active_a_val["producer_fingerprint_sha256"], fp_a);
    assert_eq!(
        serde_json::from_value::<ProducerIdentity>(active_a_val["producer_identity"].clone())
            .unwrap(),
        build_a
    );
    let sum_a_val: Value =
        serde_json::from_slice(&fs::read(work_dir.join("runs/a_run1/run_summary.json")).unwrap())
            .unwrap();
    assert_eq!(sum_a_val["producer_fingerprint_sha256"], fp_a);

    // 2. Build A (exact same ProducerIdentity) runs `mode = "reuse"` AND `mode = "run"`
    //    -> reuses cleanly with zero new DFT (provider.calls == 2).
    let wf_a_reuse = case.0.join("a_reuse.toml");
    write_producer_workflow_toml(&wf_a_reuse, "reuse", "w", None, "a_reuse", e_ev);
    let rep_a_reuse =
        execute_from_toml_with_producer(&wf_a_reuse, &mut provider, &build_a).unwrap();
    assert_eq!(rep_a_reuse.status, InvocationStatus::Ok);
    assert!(!rep_a_reuse.dft_invoked);
    assert!(rep_a_reuse.cache_hit);
    assert_eq!(rep_a_reuse.cache_key, key_a);
    assert_eq!(provider.calls, 2);

    let wf_a_run2 = case.0.join("a_run2.toml");
    write_producer_workflow_toml(&wf_a_run2, "run", "w", None, "a_run2", e_ev);
    let rep_a2 = execute_from_toml_with_producer(&wf_a_run2, &mut provider, &build_a).unwrap();
    assert_eq!(rep_a2.status, InvocationStatus::Ok);
    assert!(!rep_a2.dft_invoked);
    assert!(rep_a2.cache_hit);
    assert_eq!(rep_a2.cache_key, key_a);
    assert_eq!(provider.calls, 2);

    // 3. Same clean git_commit + same features EXCEPT different executable_sha256,
    //    different features (["dftd3"]), and different git_commit MUST ALL
    //    fail closed in `mode = "reuse"` (via active.json AND explicit key A) with zero DFT!
    let wf_other_reuse_act = case.0.join("other_reuse_active.toml");
    write_producer_workflow_toml(
        &wf_other_reuse_act,
        "reuse",
        "w",
        None,
        "other_reuse_active",
        e_ev,
    );
    let wf_other_reuse_exp = case.0.join("other_reuse_explicit.toml");
    write_producer_workflow_toml(
        &wf_other_reuse_exp,
        "reuse",
        "w",
        Some(&key_a),
        "other_reuse_explicit",
        e_ev,
    );

    for (tag, other_build, expected_field) in [
        (
            "same_commit_diff_exe",
            &build_a_diff_exe,
            "executable_sha256",
        ),
        ("diff_commit", &build_b_commit, "git_commit"),
        ("diff_features", &build_b_features, "features"),
    ] {
        let err_act =
            execute_from_toml_with_producer(&wf_other_reuse_act, &mut provider, other_build)
                .expect_err("cross-build reuse via active.json must fail closed");
        assert!(
            matches!(
                &err_act,
                WorkflowError::Cache(m)
                    if m.contains("producer identity mismatch") && m.contains(expected_field)
            ),
            "unexpected error for {tag} active reuse: {err_act:?}"
        );
        let err_exp =
            execute_from_toml_with_producer(&wf_other_reuse_exp, &mut provider, other_build)
                .expect_err("cross-build reuse via explicit key A must fail closed");
        assert!(
            matches!(
                &err_exp,
                WorkflowError::Cache(m)
                    if m.contains("producer identity mismatch") && m.contains(expected_field)
            ),
            "unexpected error for {tag} explicit reuse: {err_exp:?}"
        );
    }
    assert_eq!(provider.calls, 2, "zero DFT calls on rejected reuse");

    // Same clean commit + same features with different executable_sha256 MUST fork cache_key
    // in `mode = "run"` (the exact-byte #244 isolation guarantee!).
    let wf_a_diff_exe_run = case.0.join("a_diff_exe_run.toml");
    write_producer_workflow_toml(&wf_a_diff_exe_run, "run", "w", None, "a_diff_exe_run", e_ev);
    let rep_a_diff_exe =
        execute_from_toml_with_producer(&wf_a_diff_exe_run, &mut provider, &build_a_diff_exe)
            .unwrap();
    assert!(rep_a_diff_exe.dft_invoked);
    assert!(!rep_a_diff_exe.cache_hit);
    assert_ne!(
        rep_a_diff_exe.cache_key, key_a,
        "different executable_sha256 on same clean commit must fork cache_key"
    );
    assert_eq!(provider.calls, 4);

    // Different features (["dftd3"]) & different git_commit ALSO fork distinct keys
    // and leave Build A intact!
    let wf_feat_run = case.0.join("feat_run.toml");
    write_producer_workflow_toml(&wf_feat_run, "run", "w", None, "feat_run", e_ev);
    let rep_feat =
        execute_from_toml_with_producer(&wf_feat_run, &mut provider, &build_b_features).unwrap();
    assert!(rep_feat.dft_invoked);
    assert_ne!(rep_feat.cache_key, key_a);
    assert_ne!(rep_feat.cache_key, rep_a_diff_exe.cache_key);
    assert_eq!(provider.calls, 6);

    let wf_b_run = case.0.join("b_run.toml");
    write_producer_workflow_toml(&wf_b_run, "run", "w", None, "b_run", e_ev);
    let rep_b = execute_from_toml_with_producer(&wf_b_run, &mut provider, &build_b_commit).unwrap();
    assert!(rep_b.dft_invoked);
    assert_ne!(rep_b.cache_key, key_a);
    assert_ne!(rep_b.cache_key, rep_feat.cache_key);
    assert_eq!(provider.calls, 8);

    // Build A's cache dir must still be intact and explicitly reusable by Build A,
    // while active.json now belongs to Build B and rejects Build A!
    let wf_a_explicit = case.0.join("a_explicit_after_b.toml");
    write_producer_workflow_toml(
        &wf_a_explicit,
        "reuse",
        "w",
        Some(&key_a),
        "a_explicit_after_b",
        e_ev,
    );
    let rep_a_exp =
        execute_from_toml_with_producer(&wf_a_explicit, &mut provider, &build_a).unwrap();
    assert!(!rep_a_exp.dft_invoked);
    assert!(rep_a_exp.cache_hit);
    assert_eq!(rep_a_exp.cache_key, key_a);
    assert_eq!(provider.calls, 8);

    let wf_a_act_after_b = case.0.join("a_active_after_b.toml");
    write_producer_workflow_toml(
        &wf_a_act_after_b,
        "reuse",
        "w",
        None,
        "a_active_after_b",
        e_ev,
    );
    assert!(matches!(
        execute_from_toml_with_producer(&wf_a_act_after_b, &mut provider, &build_a),
        Err(WorkflowError::Cache(_))
    ));
    assert_eq!(provider.calls, 8);

    // 4. Dirty build self-reuse (Dirty + exact executable_sha256) vs clean / other-dirty isolation!
    let wf_dirty_reuse = case.0.join("dirty_reuse_a.toml");
    write_producer_workflow_toml(
        &wf_dirty_reuse,
        "reuse",
        "w",
        Some(&key_a),
        "dirty_reuse_a",
        e_ev,
    );
    assert!(matches!(
        execute_from_toml_with_producer(&wf_dirty_reuse, &mut provider, &dirty_d1),
        Err(WorkflowError::Cache(_))
    ));
    assert_eq!(provider.calls, 8);

    let wf_d1_run1 = case.0.join("d1_run1.toml");
    write_producer_workflow_toml(&wf_d1_run1, "run", "w", None, "d1_run1", e_ev);
    let rep_d1 = execute_from_toml_with_producer(&wf_d1_run1, &mut provider, &dirty_d1).unwrap();
    assert!(rep_d1.dft_invoked);
    assert_ne!(rep_d1.cache_key, key_a);
    assert_ne!(rep_d1.cache_key, rep_b.cache_key);
    assert_eq!(provider.calls, 10);
    let key_d1 = rep_d1.cache_key.clone();

    // Exact same dirty D1 reuses itself cleanly in both `reuse` and `run` modes!
    let wf_d1_reuse = case.0.join("d1_reuse.toml");
    write_producer_workflow_toml(&wf_d1_reuse, "reuse", "w", None, "d1_reuse", e_ev);
    let rep_d1_reuse =
        execute_from_toml_with_producer(&wf_d1_reuse, &mut provider, &dirty_d1).unwrap();
    assert!(!rep_d1_reuse.dft_invoked);
    assert!(rep_d1_reuse.cache_hit);
    assert_eq!(rep_d1_reuse.cache_key, key_d1);
    assert_eq!(provider.calls, 10);

    let wf_d1_run2 = case.0.join("d1_run2.toml");
    write_producer_workflow_toml(&wf_d1_run2, "run", "w", None, "d1_run2", e_ev);
    let rep_d1_run2 =
        execute_from_toml_with_producer(&wf_d1_run2, &mut provider, &dirty_d1).unwrap();
    assert!(!rep_d1_run2.dft_invoked);
    assert!(rep_d1_run2.cache_hit);
    assert_eq!(rep_d1_run2.cache_key, key_d1);
    assert_eq!(provider.calls, 10);

    // Dirty D2 (different executable_sha256) cannot reuse D1 and forks a new cache_key!
    let wf_d2_reuse_act = case.0.join("d2_reuse_act.toml");
    write_producer_workflow_toml(&wf_d2_reuse_act, "reuse", "w", None, "d2_reuse_act", e_ev);
    let wf_d2_reuse_exp = case.0.join("d2_reuse_exp.toml");
    write_producer_workflow_toml(
        &wf_d2_reuse_exp,
        "reuse",
        "w",
        Some(&key_d1),
        "d2_reuse_exp",
        e_ev,
    );
    assert!(matches!(
        execute_from_toml_with_producer(&wf_d2_reuse_act, &mut provider, &dirty_d2),
        Err(WorkflowError::Cache(_))
    ));
    assert!(matches!(
        execute_from_toml_with_producer(&wf_d2_reuse_exp, &mut provider, &dirty_d2),
        Err(WorkflowError::Cache(_))
    ));
    assert_eq!(provider.calls, 10);

    let wf_d2_run = case.0.join("d2_run.toml");
    write_producer_workflow_toml(&wf_d2_run, "run", "w", None, "d2_run", e_ev);
    let rep_d2 = execute_from_toml_with_producer(&wf_d2_run, &mut provider, &dirty_d2).unwrap();
    assert!(rep_d2.dft_invoked);
    assert_ne!(rep_d2.cache_key, key_d1);
    assert_ne!(rep_d2.cache_key, key_a);
    assert_eq!(provider.calls, 12);

    // 5. Unknown provenance (SourceTreeState::Unknown, git_commit = "unknown", or invalid
    //    executable_sha256) MUST fail closed in BOTH `mode = "run"` and `mode = "reuse"`!
    let wf_unk_run = case.0.join("unk_run.toml");
    write_producer_workflow_toml(&wf_unk_run, "run", "w", None, "unk_run", e_ev);
    for bad_prod in [&unknown_state, &unknown_commit, &invalid_exe_sha] {
        assert!(matches!(
            execute_from_toml_with_producer(&wf_unk_run, &mut provider, bad_prod),
            Err(WorkflowError::Cache(_))
        ));
        assert!(matches!(
            execute_from_toml_with_producer(&wf_dirty_reuse, &mut provider, bad_prod),
            Err(WorkflowError::Cache(_))
        ));
    }
    assert_eq!(provider.calls, 12);

    // 6. Legacy v1 stamps, missing producer_identity, and tampered producer_fingerprint_sha256
    //    MUST FAIL CLOSED in `mode = "reuse"` with zero new DFT!
    let legacy_root = case.0.join("w_legacy");
    let legacy_cache_dir = legacy_root.join("cache").join(&key_a);
    fs::create_dir_all(&legacy_cache_dir).unwrap();
    for entry in fs::read_dir(work_dir.join("cache").join(&key_a)).unwrap() {
        let entry = entry.unwrap();
        fs::copy(entry.path(), legacy_cache_dir.join(entry.file_name())).unwrap();
    }
    let orig_v2_bundle_bytes = fs::read(legacy_cache_dir.join("bundle.json")).unwrap();

    // (6a) Legacy `baandi_negf_cache_v1` bundle.json & active.json (no producer_identity).
    let mut v1_bundle: Value = serde_json::from_slice(&orig_v2_bundle_bytes).unwrap();
    v1_bundle["cache_schema_version"] = json!("baandi_negf_cache_v1");
    let v1_obj = v1_bundle.as_object_mut().unwrap();
    v1_obj.remove("producer_identity");
    v1_obj.remove("producer_fingerprint_sha256");
    let v1_bundle_bytes = serde_json::to_vec_pretty(&v1_bundle).unwrap();
    let v1_bundle_sha = sha256(&v1_bundle_bytes);
    fs::write(legacy_cache_dir.join("bundle.json"), &v1_bundle_bytes).unwrap();
    let v1_active = json!({
        "cache_schema_version": "baandi_negf_cache_v1",
        "engine_version": build_a.package_version,
        "cache_key": key_a,
        "bundle_sha256": v1_bundle_sha,
    });
    fs::write(
        legacy_root.join("cache/active.json"),
        serde_json::to_vec_pretty(&v1_active).unwrap(),
    )
    .unwrap();

    let wf_legacy_active = case.0.join("legacy_reuse_active.toml");
    write_producer_workflow_toml(
        &wf_legacy_active,
        "reuse",
        "w_legacy",
        None,
        "legacy_active",
        e_ev,
    );
    let wf_legacy_explicit = case.0.join("legacy_reuse_explicit.toml");
    write_producer_workflow_toml(
        &wf_legacy_explicit,
        "reuse",
        "w_legacy",
        Some(&key_a),
        "legacy_explicit",
        e_ev,
    );
    let err_v1_act = execute_from_toml_with_producer(&wf_legacy_active, &mut provider, &build_a)
        .expect_err("legacy v1 active.json must fail closed");
    assert!(
        matches!(&err_v1_act, WorkflowError::Cache(m) if m.contains("legacy or incompatible")),
        "unexpected v1 active.json error: {err_v1_act:?}"
    );
    let err_v1_exp = execute_from_toml_with_producer(&wf_legacy_explicit, &mut provider, &build_a)
        .expect_err("legacy v1 bundle.json must fail closed");
    assert!(
        matches!(&err_v1_exp, WorkflowError::Cache(m) if m.contains("legacy or incompatible")),
        "unexpected v1 bundle.json error: {err_v1_exp:?}"
    );
    assert_eq!(provider.calls, 12);

    // (6b) v2 schema version with missing `producer_identity` in active.json / bundle.json.
    v1_bundle["cache_schema_version"] = json!(CACHE_SCHEMA_VERSION);
    let no_prod_bundle_bytes = serde_json::to_vec_pretty(&v1_bundle).unwrap();
    let no_prod_bundle_sha = sha256(&no_prod_bundle_bytes);
    fs::write(legacy_cache_dir.join("bundle.json"), &no_prod_bundle_bytes).unwrap();
    let no_prod_active = json!({
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "engine_version": build_a.package_version,
        "cache_key": key_a,
        "bundle_sha256": no_prod_bundle_sha,
    });
    fs::write(
        legacy_root.join("cache/active.json"),
        serde_json::to_vec_pretty(&no_prod_active).unwrap(),
    )
    .unwrap();

    let err_missing_act =
        execute_from_toml_with_producer(&wf_legacy_active, &mut provider, &build_a)
            .expect_err("missing producer_identity in active.json must fail closed");
    assert!(
        matches!(
            &err_missing_act,
            WorkflowError::Cache(m) if m.contains("missing required producer_identity")
        ),
        "unexpected missing-producer active error: {err_missing_act:?}"
    );
    let err_missing_exp =
        execute_from_toml_with_producer(&wf_legacy_explicit, &mut provider, &build_a)
            .expect_err("missing producer_identity in bundle.json must fail closed");
    assert!(
        matches!(
            &err_missing_exp,
            WorkflowError::Cache(m) if m.contains("missing required producer_identity")
        ),
        "unexpected missing-producer bundle error: {err_missing_exp:?}"
    );
    assert_eq!(provider.calls, 12);

    // (6c) Tampered `producer_fingerprint_sha256` in active.json AND bundle.json MUST fail closed!
    let fake_fp = sha256(b"tampered-producer-fingerprint");
    let mut tampered_bundle: Value = serde_json::from_slice(&orig_v2_bundle_bytes).unwrap();
    tampered_bundle["producer_fingerprint_sha256"] = json!(fake_fp);
    let tampered_bundle_bytes = serde_json::to_vec_pretty(&tampered_bundle).unwrap();
    let tampered_bundle_sha = sha256(&tampered_bundle_bytes);
    fs::write(legacy_cache_dir.join("bundle.json"), &tampered_bundle_bytes).unwrap();
    let tampered_active = json!({
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "engine_version": build_a.package_version,
        "producer_identity": build_a,
        "producer_fingerprint_sha256": fake_fp,
        "cache_key": key_a,
        "bundle_sha256": tampered_bundle_sha,
    });
    fs::write(
        legacy_root.join("cache/active.json"),
        serde_json::to_vec_pretty(&tampered_active).unwrap(),
    )
    .unwrap();

    let err_fp_act = execute_from_toml_with_producer(&wf_legacy_active, &mut provider, &build_a)
        .expect_err("tampered producer_fingerprint_sha256 in active.json must fail closed");
    assert!(
        matches!(
            &err_fp_act,
            WorkflowError::Cache(m) if m.contains("tampered producer_fingerprint_sha256")
        ),
        "unexpected tampered active fp error: {err_fp_act:?}"
    );
    let err_fp_exp = execute_from_toml_with_producer(&wf_legacy_explicit, &mut provider, &build_a)
        .expect_err("tampered producer_fingerprint_sha256 in bundle.json must fail closed");
    assert!(
        matches!(
            &err_fp_exp,
            WorkflowError::Cache(m) if m.contains("tampered producer_fingerprint_sha256")
        ),
        "unexpected tampered bundle fp error: {err_fp_exp:?}"
    );
    assert_eq!(provider.calls, 12);
}

// ============================================================================
// Test 7: Unverified External Dynamic Runtimes (mkl / dgemm-timers / mpi) &
//         Stale / Corrupt / Truncated / Tampered Cache Fail-Closed Guards
// ============================================================================

#[test]
fn unverified_dynamic_runtime_and_corrupt_cache_fail_closed() {
    let case = TempCase::new("runtime_gate");
    let upf_path = case.0.join("ion.upf");
    fs::write(&upf_path, synthetic_atomic_upf(2.0)).unwrap();
    let lead_toml = case.0.join("lead.toml");
    let dev_toml = case.0.join("device.toml");
    write_dft_toml(&lead_toml, "Lead", "ion.upf", 1);
    write_dft_toml(&dev_toml, "Device 5PL", "ion.upf", 5);

    let (lead_hr, dev_hr, gamma_e_ha) = build_real_subspace_lead_and_device();
    let e_ev = from_hartree(gamma_e_ha, EnergyUnit::ElectronVolt);

    let mut provider = CountingSubspaceProvider {
        lead_path: lead_toml.clone(),
        lead_hr,
        device_hr: dev_hr,
        certified: true,
        calls: 0,
        called_paths: Vec::new(),
    };

    let commit_a = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    let exe_faer = sha256(b"clean-faer-runtime-binary");
    let exe_mkl = sha256(b"clean-mkl-runtime-binary");
    let exe_timers = sha256(b"clean-dgemm-timers-binary");
    let exe_mpi = sha256(b"clean-mpi-runtime-binary");

    let faer_prod = make_test_producer(commit_a, SourceTreeState::Clean, &[], &exe_faer);
    assert!(faer_prod.unverified_external_runtimes().is_empty());
    assert!(faer_prod.persistent_cache_runtime_block_reason().is_none());

    let mut mkl_backend_prod = make_test_producer(commit_a, SourceTreeState::Clean, &[], &exe_mkl);
    mkl_backend_prod.backend = "mkl".to_string();
    let mut mkl_feat_prod =
        make_test_producer(commit_a, SourceTreeState::Clean, &["mkl"], &exe_mkl);
    mkl_feat_prod.backend = "mkl".to_string();
    let timers_prod = make_test_producer(
        commit_a,
        SourceTreeState::Clean,
        &["dgemm-timers"],
        &exe_timers,
    );
    let mpi_prod = make_test_producer(commit_a, SourceTreeState::Clean, &["mpi"], &exe_mpi);

    // Seed one valid pure-Rust `faer` cache bundle first (provider.calls == 2).
    let wf_seed = case.0.join("seed_run.toml");
    write_producer_workflow_toml(&wf_seed, "run", "w", None, "seed_run", e_ev);
    let rep_seed = execute_from_toml_with_producer(&wf_seed, &mut provider, &faer_prod).unwrap();
    assert_eq!(rep_seed.status, InvocationStatus::Ok);
    assert_eq!(provider.calls, 2);
    let key_faer = rep_seed.cache_key.clone();

    let wf_rt_run = case.0.join("rt_run.toml");
    write_producer_workflow_toml(&wf_rt_run, "run", "w", None, "rt_run", e_ev);
    let wf_rt_reuse_act = case.0.join("rt_reuse_act.toml");
    write_producer_workflow_toml(&wf_rt_reuse_act, "reuse", "w", None, "rt_reuse_act", e_ev);
    let wf_rt_reuse_exp = case.0.join("rt_reuse_exp.toml");
    write_producer_workflow_toml(
        &wf_rt_reuse_exp,
        "reuse",
        "w",
        Some(&key_faer),
        "rt_reuse_exp",
        e_ev,
    );

    // 1. All four unverified external dynamic runtime combinations MUST fail closed in
    //    BOTH `mode = "run"` and `mode = "reuse"` with zero DFT calls!
    for (tag, prod, expected_rt) in [
        ("mkl_backend", &mkl_backend_prod, "mkl"),
        ("mkl_feature", &mkl_feat_prod, "mkl"),
        ("dgemm_timers", &timers_prod, "mkl"),
        ("mpi_feature", &mpi_prod, "mpi"),
    ] {
        assert!(
            prod.validate_provenance_fields().is_ok(),
            "{tag}: static provenance fields should still validate"
        );
        assert!(
            prod.unverified_external_runtimes().contains(&expected_rt),
            "{tag}: expected {expected_rt} in unverified_external_runtimes"
        );
        let reason = prod
            .persistent_cache_runtime_block_reason()
            .expect("unverified runtime must report block reason");
        assert!(reason.contains("unverified external dynamic"));

        for (mode_tag, wf_path) in [
            ("run", &wf_rt_run),
            ("reuse_active", &wf_rt_reuse_act),
            ("reuse_explicit", &wf_rt_reuse_exp),
        ] {
            let err = execute_from_toml_with_producer(wf_path, &mut provider, prod)
                .expect_err("unverified dynamic runtime must fail closed");
            assert!(
                matches!(
                    &err,
                    WorkflowError::Cache(m)
                        if m.contains("unverified external dynamic") && m.contains(expected_rt)
                ),
                "unexpected error for {tag}/{mode_tag}: {err:?}"
            );
        }
    }
    assert_eq!(
        provider.calls, 2,
        "zero DFT calls under unverified external runtimes"
    );
    assert!(!case.0.join("w/.negf.lock").exists());

    // 2. Pre-existing cache entries stamped with `mkl` or `mpi` MUST fail closed in
    //    `mode = "reuse"` (via BOTH active.json and explicit cache_key, under BOTH the
    //    matching mkl/mpi producer AND the clean faer producer) with zero DFT calls!
    let src_cache_dir = case.0.join("w/cache").join(&key_faer);
    let orig_bundle_bytes = fs::read(src_cache_dir.join("bundle.json")).unwrap();
    for (tag, stamped_prod) in [("mkl", &mkl_feat_prod), ("mpi", &mpi_prod)] {
        let work_name = format!("w_pre_{tag}");
        let pre_root = case.0.join(&work_name);
        let pre_cache_dir = pre_root.join("cache").join(&key_faer);
        fs::create_dir_all(&pre_cache_dir).unwrap();
        for entry in fs::read_dir(&src_cache_dir).unwrap() {
            let entry = entry.unwrap();
            fs::copy(entry.path(), pre_cache_dir.join(entry.file_name())).unwrap();
        }
        let stamped_fp = stamped_prod.fingerprint_sha256().unwrap();
        let mut bval: Value = serde_json::from_slice(&orig_bundle_bytes).unwrap();
        bval["producer_identity"] = serde_json::to_value(stamped_prod).unwrap();
        bval["producer_fingerprint_sha256"] = json!(stamped_fp);
        let bbytes = serde_json::to_vec_pretty(&bval).unwrap();
        let bsha = sha256(&bbytes);
        fs::write(pre_cache_dir.join("bundle.json"), &bbytes).unwrap();
        let active_val = json!({
            "cache_schema_version": CACHE_SCHEMA_VERSION,
            "engine_version": stamped_prod.package_version,
            "producer_identity": stamped_prod,
            "producer_fingerprint_sha256": stamped_fp,
            "cache_key": key_faer,
            "bundle_sha256": bsha,
        });
        fs::write(
            pre_root.join("cache/active.json"),
            serde_json::to_vec_pretty(&active_val).unwrap(),
        )
        .unwrap();

        let wf_pre_act = case.0.join(format!("pre_{tag}_act.toml"));
        write_producer_workflow_toml(&wf_pre_act, "reuse", &work_name, None, "pre_act", e_ev);
        let wf_pre_exp = case.0.join(format!("pre_{tag}_exp.toml"));
        write_producer_workflow_toml(
            &wf_pre_exp,
            "reuse",
            &work_name,
            Some(&key_faer),
            "pre_exp",
            e_ev,
        );

        for (caller_tag, caller) in [("same_runtime", stamped_prod), ("faer", &faer_prod)] {
            for (path_tag, wf_path) in [("active", &wf_pre_act), ("explicit", &wf_pre_exp)] {
                let err = execute_from_toml_with_producer(wf_path, &mut provider, caller)
                    .expect_err("pre-existing mkl/mpi cache entry must fail closed");
                assert!(
                    matches!(
                        &err,
                        WorkflowError::Cache(m) if m.contains("unverified external dynamic")
                    ),
                    "unexpected error for pre-existing {tag} ({caller_tag}/{path_tag}): {err:?}"
                );
            }
        }
    }
    assert_eq!(
        provider.calls, 2,
        "zero DFT calls when rejecting pre-existing mkl/mpi cache bundles"
    );

    // 3. Stale, corrupt, truncated, and tampered `active.json`, `bundle.json`, and
    //    `*_hr.dat` entries MUST all fail closed in `mode = "reuse"` with zero DFT calls!
    let work_dir = case.0.join("w");
    let active_path = work_dir.join("cache/active.json");
    let bundle_path = src_cache_dir.join("bundle.json");
    let left_dat_path = src_cache_dir.join("left_hr.dat");
    let dev_dat_path = src_cache_dir.join("device_hr.dat");

    let orig_active = fs::read(&active_path).unwrap();
    let orig_left_dat = fs::read(&left_dat_path).unwrap();
    let orig_dev_dat = fs::read(&dev_dat_path).unwrap();

    // (3a) Truncated and corrupt `active.json`.
    fs::write(&active_path, &orig_active[..orig_active.len() / 2]).unwrap();
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_act, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    fs::write(&active_path, b"not valid json {{{").unwrap();
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_act, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    fs::write(&active_path, &orig_active).unwrap();

    // (3b) Truncated and corrupt `bundle.json` (both active.json and explicit cache_key).
    fs::write(
        &bundle_path,
        &orig_bundle_bytes[..orig_bundle_bytes.len() / 2],
    )
    .unwrap();
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_act, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_exp, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    fs::write(&bundle_path, b"corrupt-non-json").unwrap();
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_exp, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    fs::write(&bundle_path, &orig_bundle_bytes).unwrap();

    // (3c) Tampered `left_hr.dat` and truncated `device_hr.dat`.
    let mut tampered_left = orig_left_dat.clone();
    tampered_left.push(b'\n');
    fs::write(&left_dat_path, &tampered_left).unwrap();
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_act, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    fs::write(&left_dat_path, &orig_left_dat).unwrap();

    fs::write(&dev_dat_path, &orig_dev_dat[..16.min(orig_dev_dat.len())]).unwrap();
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_exp, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    fs::write(&dev_dat_path, &orig_dev_dat).unwrap();

    // (3d) Stale source DFT TOML fails closed with zero DFT calls.
    let orig_lead = fs::read_to_string(&lead_toml).unwrap();
    fs::write(&lead_toml, format!("{orig_lead}\n# stale\n")).unwrap();
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_act, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    assert!(matches!(
        execute_from_toml_with_producer(&wf_rt_reuse_exp, &mut provider, &faer_prod),
        Err(WorkflowError::Cache(_))
    ));
    fs::write(&lead_toml, &orig_lead).unwrap();

    assert_eq!(
        provider.calls, 2,
        "zero DFT calls across all corrupt/truncated/tampered/stale reuse checks"
    );
}
