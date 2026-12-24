//! BAANDI-internal single-site `t_l(z)` / `delta_l(z)` mesh-transfer round-trip gate
//! (Issue #221, Stage A of §2.5 in `docs/validation/kkr_native_nonzero_transfer_contract.md`).
//!
//! Isolates radial-mesh resampling and `4D20.12` Fortran ASCII serialization error
//! purely inside BAANDI before any external JuKKR execution:
//! 1. Always-on synthetic pure-`Ag`-shaped (`Z = 47`, `501`-pt log mesh) single-site gate.
//! 2. Live frozen converged pure-`Ag` (`b45bdea6...`) single-site gate when
//!    `BAANDI_TEST_FROZEN_AG_CHECKPOINT` is set.
//!
//! Covers:
//! - Full `export -> 4D20.12 ASCII -> parse -> reconstruct` across `IRWS349_A025`,
//!   `IRWS485_A025`, and `IRWS485_A018`.
//! - Channels `l = 0..=4`, both `ScalarRelativistic` (`c = 137.035999084`) and
//!   `NonRelativistic`, across all `28` complex energies (`25` uniform on `[-0.80, +0.40] Ha`
//!   step `0.05 Ha` + `4d` anchors `+0.1401, +0.1763, +0.268768 Ha`, `eta = 0.005 Ha`).
//! - Unrelaxed §2.5 gates:
//!   - `G_A1`: `max |t_rec - t_orig| / max(1, |t_orig|) < 1e-5`
//!   - `G_A2`: mod-`pi` `max |ddelta_l| < 1e-4 rad` (`< 1e-5 rad` at `l = 2` `4d` resonance)
//!   - `G_A3`: explicit gauge-shift (`+0.125 Ha` vs `0.0 Ha`) invariance `< 1e-10`.

use std::f64::consts::{FRAC_PI_2, PI};
use std::path::Path;

use dft_cli::kkr_jukkr_potential::{
    JukkrAsaExportOptions, export_baandi_checkpoint_file_to_jukkr_asa,
    export_baandi_checkpoint_to_jukkr_asa, load_verified_baandi_checkpoint,
    parse_jukkr_asa_potential, reconstruct_baandi_potential,
};
use dft_physics::kkr::conventions::ComplexEnergy;
use dft_physics::kkr::scalar_rel::{
    C_LIGHT_AU, ScalarRelativisticScatterer, ValenceRelativityMode,
};
use dft_physics::kkr::scattering::SphericalMuffinTinPotential;
use dft_physics::kkr::scf_contract::{
    KKR_SCF_STATE_SCHEMA_VERSION, KkrScfAcceptedState, KkrScfComponentState, KkrScfResiduals,
};
use dft_physics::kkr::w2_contract::{CoreEigenvalueAudit, KkrCheckpointPhysicsFingerprint};

const LMAX_AG: usize = 4;
const ALAT_AG_BOHR: f64 = 7.5967;
const ETA_HA: f64 = 0.005;
const E_4D_RES_HA: f64 = 0.1401;
const E_4D_TOP_HA: f64 = 0.1763;
const E_FERMI_AG_HA: f64 = 0.268_768_022_209_558;
const GAUGE_SHIFT_TEST_HA: f64 = 0.125;

const GATE_A1_REL_T_MAX: f64 = 1.0e-5;
const GATE_A2_DELTA_RAD_MAX: f64 = 1.0e-4;
const GATE_A2_RESONANCE_L2_RAD_MAX: f64 = 1.0e-5;
const GATE_A3_GAUGE_INVARIANCE_MAX: f64 = 1.0e-10;

#[derive(Clone, Copy)]
struct MeshSpec {
    id: &'static str,
    irws: usize,
    mesh_a: f64,
}

const JUKKR_MESH_SPECS: [MeshSpec; 3] = [
    MeshSpec {
        id: "IRWS349_A025",
        irws: 349,
        mesh_a: 0.025,
    },
    MeshSpec {
        id: "IRWS485_A025",
        irws: 485,
        mesh_a: 0.025,
    },
    MeshSpec {
        id: "IRWS485_A018",
        irws: 485,
        mesh_a: 0.018,
    },
];

#[derive(Clone, Copy)]
struct RelativitySpec {
    label: &'static str,
    mode: ValenceRelativityMode,
}

const RELATIVITY_SPECS: [RelativitySpec; 2] = [
    RelativitySpec {
        label: "ScalarRelativistic",
        mode: ValenceRelativityMode::ScalarRelativistic {
            speed_of_light_au: C_LIGHT_AU,
        },
    },
    RelativitySpec {
        label: "NonRelativistic",
        mode: ValenceRelativityMode::NonRelativistic,
    },
];

struct TransferAuditMetrics {
    max_rel_t: f64,
    max_pure_rel_t: f64,
    max_ddelta_rad: f64,
    d_res_l2_ddelta_rad: f64,
    worst_l: usize,
    worst_e_ha: f64,
}

fn ag_28_energy_grid_ha() -> Vec<f64> {
    let mut grid = Vec::with_capacity(28);
    for k in 0..=24_i32 {
        grid.push((-80 + 5 * k) as f64 / 100.0);
    }
    grid.push(E_4D_RES_HA);
    grid.push(E_4D_TOP_HA);
    grid.push(E_FERMI_AG_HA);
    assert_eq!(grid.len(), 28);
    grid
}

fn gauge_anchor_grid_ha() -> [f64; 4] {
    [-0.80, E_4D_RES_HA, E_FERMI_AG_HA, 0.40]
}

fn wrap_mod_pi(angle_rad: f64) -> f64 {
    (angle_rad + FRAC_PI_2).rem_euclid(PI) - FRAC_PI_2
}

fn compare_single_site_scattering(
    orig_pot: &SphericalMuffinTinPotential,
    rec_pot: &SphericalMuffinTinPotential,
    z_atom: f64,
    mode: ValenceRelativityMode,
    energies_ha: &[f64],
) -> TransferAuditMetrics {
    let orig_scat = ScalarRelativisticScatterer::new(orig_pot, z_atom, mode)
        .expect("construct original scatterer");
    let rec_scat = ScalarRelativisticScatterer::new(rec_pot, z_atom, mode)
        .expect("construct reconstructed scatterer");

    let mut max_rel_t = 0.0_f64;
    let mut max_pure_rel_t = 0.0_f64;
    let mut max_ddelta_rad = 0.0_f64;
    let mut d_res_l2_ddelta_rad = 0.0_f64;
    let mut saw_d_res_l2 = false;
    let mut worst_l = 0usize;
    let mut worst_e_ha = energies_ha[0];

    for &e_ha in energies_ha {
        let z = ComplexEnergy::retarded_ha(e_ha, ETA_HA).expect("valid retarded complex energy");
        let is_d_res = (e_ha - E_4D_RES_HA).abs() < 1e-12;
        for l in 0..=LMAX_AG {
            let ch_orig = orig_scat
                .solve_channel(l, z)
                .expect("solve original single-site channel");
            let ch_rec = rec_scat
                .solve_channel(l, z)
                .expect("solve reconstructed single-site channel");

            assert!(
                ch_orig.t_l.re.is_finite()
                    && ch_orig.t_l.im.is_finite()
                    && ch_rec.t_l.re.is_finite()
                    && ch_rec.t_l.im.is_finite(),
                "non-finite t_l at l={l}, E={e_ha}"
            );
            assert!(
                ch_orig.phase_shift.re.is_finite()
                    && ch_orig.phase_shift.im.is_finite()
                    && ch_rec.phase_shift.re.is_finite()
                    && ch_rec.phase_shift.im.is_finite(),
                "non-finite phase_shift at l={l}, E={e_ha}"
            );
            assert!(
                ch_orig.jost_alpha.re.is_finite()
                    && ch_orig.jost_alpha.im.is_finite()
                    && ch_rec.jost_alpha.re.is_finite()
                    && ch_rec.jost_alpha.im.is_finite(),
                "non-finite jost_alpha at l={l}, E={e_ha}"
            );

            let diff_t = (ch_rec.t_l - ch_orig.t_l).norm();
            let orig_t_norm = ch_orig.t_l.norm();
            let rel_t = diff_t / orig_t_norm.max(1.0);
            let pure_rel_t = diff_t / orig_t_norm.max(1.0e-12);

            let diff_delta = ch_rec.phase_shift - ch_orig.phase_shift;
            let ddelta_rad = wrap_mod_pi(diff_delta.re).hypot(diff_delta.im);

            if rel_t > max_rel_t {
                max_rel_t = rel_t;
                worst_l = l;
                worst_e_ha = e_ha;
            }
            max_pure_rel_t = max_pure_rel_t.max(pure_rel_t);
            max_ddelta_rad = max_ddelta_rad.max(ddelta_rad);

            if is_d_res && l == 2 {
                d_res_l2_ddelta_rad = ddelta_rad;
                saw_d_res_l2 = true;
            }
        }
    }

    assert!(saw_d_res_l2, "missing l=2 4d resonance anchor in grid");

    TransferAuditMetrics {
        max_rel_t,
        max_pure_rel_t,
        max_ddelta_rad,
        d_res_l2_ddelta_rad,
        worst_l,
        worst_e_ha,
    }
}

fn measure_gauge_shift_invariance(
    rec_zero_pot: &SphericalMuffinTinPotential,
    rec_shifted_pot: &SphericalMuffinTinPotential,
    z_atom: f64,
    mode: ValenceRelativityMode,
) -> f64 {
    let scat_zero = ScalarRelativisticScatterer::new(rec_zero_pot, z_atom, mode)
        .expect("construct zero-gauge scatterer");
    let scat_shifted = ScalarRelativisticScatterer::new(rec_shifted_pot, z_atom, mode)
        .expect("construct shifted-gauge scatterer");

    let mut max_diff = 0.0_f64;
    for e_ha in gauge_anchor_grid_ha() {
        let z = ComplexEnergy::retarded_ha(e_ha, ETA_HA).expect("valid retarded complex energy");
        for l in 0..=LMAX_AG {
            let t0 = scat_zero
                .solve_channel(l, z)
                .expect("solve zero-gauge channel")
                .t_l;
            let t1 = scat_shifted
                .solve_channel(l, z)
                .expect("solve shifted-gauge channel")
                .t_l;
            max_diff = max_diff.max((t1 - t0).norm());
        }
    }
    max_diff
}

fn assert_stage_a_gates(context: &str, metrics: &TransferAuditMetrics, gauge_err: f64) {
    assert!(
        metrics.max_rel_t < GATE_A1_REL_T_MAX,
        "{context}: G_A1 failed: max_rel_t={:.3e} >= {:.1e} (worst l={} at E={:.4} Ha)",
        metrics.max_rel_t,
        GATE_A1_REL_T_MAX,
        metrics.worst_l,
        metrics.worst_e_ha
    );
    assert!(
        metrics.max_ddelta_rad < GATE_A2_DELTA_RAD_MAX,
        "{context}: G_A2 failed: max_ddelta_rad={:.3e} >= {:.1e}",
        metrics.max_ddelta_rad,
        GATE_A2_DELTA_RAD_MAX
    );
    assert!(
        metrics.d_res_l2_ddelta_rad < GATE_A2_RESONANCE_L2_RAD_MAX,
        "{context}: G_A2 4d-resonance gate failed: l=2 E={E_4D_RES_HA} ddelta={:.3e} >= {:.1e}",
        metrics.d_res_l2_ddelta_rad,
        GATE_A2_RESONANCE_L2_RAD_MAX
    );
    assert!(
        gauge_err < GATE_A3_GAUGE_INVARIANCE_MAX,
        "{context}: G_A3 gauge invariance failed: max |t(+{GAUGE_SHIFT_TEST_HA}) - t(0)| = {gauge_err:.3e} >= {:.1e}",
        GATE_A3_GAUGE_INVARIANCE_MAX
    );
}

fn log_mesh(r_min: f64, r_max: f64, n: usize) -> Vec<f64> {
    let ratio = (r_max / r_min).powf(1.0 / ((n - 1) as f64));
    (0..n)
        .map(|i| {
            if i + 1 == n {
                r_max
            } else {
                r_min * ratio.powi(i as i32)
            }
        })
        .collect()
}

fn r_ws_for_fcc_a(a_bohr: f64) -> f64 {
    a_bohr * (3.0 / (16.0 * PI)).cbrt()
}

fn screened_coulomb_v_in(r_bohr: &[f64], z: f64, kappa: f64) -> Vec<f64> {
    let r_ws = *r_bohr.last().expect("non-empty radial mesh");
    let v_edge = -(z / r_ws) * (-kappa * r_ws).exp();
    r_bohr
        .iter()
        .map(|&r| -(z / r) * (-kappa * r).exp() - v_edge)
        .collect()
}

fn ag_12_dirac_eigs_abs_ha() -> Vec<CoreEigenvalueAudit> {
    vec![
        CoreEigenvalueAudit {
            n: 1,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -929.123,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -136.761,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: 1,
            degeneracy: 2,
            eigenvalue_ha: -127.163,
        },
        CoreEigenvalueAudit {
            n: 2,
            kappa: -2,
            degeneracy: 4,
            eigenvalue_ha: -120.730,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -25.017,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: 1,
            degeneracy: 2,
            eigenvalue_ha: -21.195,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: -2,
            degeneracy: 4,
            eigenvalue_ha: -20.060,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: 2,
            degeneracy: 4,
            eigenvalue_ha: -13.267,
        },
        CoreEigenvalueAudit {
            n: 3,
            kappa: -3,
            degeneracy: 6,
            eigenvalue_ha: -13.038,
        },
        CoreEigenvalueAudit {
            n: 4,
            kappa: -1,
            degeneracy: 2,
            eigenvalue_ha: -3.440,
        },
        CoreEigenvalueAudit {
            n: 4,
            kappa: 1,
            degeneracy: 2,
            eigenvalue_ha: -2.232,
        },
        CoreEigenvalueAudit {
            n: 4,
            kappa: -2,
            degeneracy: 4,
            eigenvalue_ha: -2.042,
        },
    ]
}

fn synthetic_ag_state_and_fingerprint() -> (KkrScfAcceptedState, KkrCheckpointPhysicsFingerprint) {
    let r_ws = r_ws_for_fcc_a(ALAT_AG_BOHR);
    let r_bohr = log_mesh(1.0e-5, r_ws, 501);
    let v_in_ha = screened_coulomb_v_in(&r_bohr, 47.0, 1.85);
    let m = r_bohr.len();

    let state = KkrScfAcceptedState {
        schema_version: KKR_SCF_STATE_SCHEMA_VERSION,
        iteration: 85,
        e_fermi_ha: E_FERMI_AG_HA,
        v_mtz_ha: -0.343_509_939_492_106,
        total_energy_ha: -10_792.247,
        residuals: KkrScfResiduals {
            energy_diff_ha: Some(2.0e-8),
            charge_neutrality_err: 1.0e-10,
            density_rms: 1.5e-8,
            potential_rms_ha: 1.9e-8,
            max_cpa_t_residual: 0.0,
            max_cpa_tau_residual: 0.0,
        },
        components: vec![KkrScfComponentState {
            label: "Ag".to_string(),
            concentration: 1.0,
            atomic_number_z: 47.0,
            core_electrons: 36.0,
            r_bohr,
            v_in_ha: v_in_ha.clone(),
            v_out_ha: v_in_ha,
            n_val_r: vec![1.0e-2; m],
            n_core_r: vec![1.0e-3; m],
            valence_electrons: 11.0,
        }],
        converged: true,
        lmax: Some(LMAX_AG),
        k_mesh: Some([20, 20, 20]),
    };

    let fp = KkrCheckpointPhysicsFingerprint {
        valence_relativity: "scalar_relativistic".to_string(),
        valence_speed_of_light_au: Some(C_LIGHT_AU),
        xc_functional: "lda_vwn5".to_string(),
        core_mode: "dirac_live".to_string(),
        core_speed_of_light_au: Some(C_LIGHT_AU),
        core_shell_specs: vec![vec![
            (1, -1),
            (2, -1),
            (2, 1),
            (2, -2),
            (3, -1),
            (3, 1),
            (3, -2),
            (3, 2),
            (3, -3),
            (4, -1),
            (4, 1),
            (4, -2),
        ]],
        electrostatics_model: "none".to_string(),
        beta_scr: None,
        alpha_onsite: None,
    };

    (state, fp)
}

#[test]
fn synthetic_ag_single_site_mesh_transfer_roundtrip_passes_section_2_5_gates() {
    let (state, fp) = synthetic_ag_state_and_fingerprint();
    let comp = &state.components[0];
    let orig_pot =
        SphericalMuffinTinPotential::new(comp.r_bohr.clone(), comp.v_in_ha.clone(), LMAX_AG)
            .expect("build original synthetic Ag potential");
    let energies = ag_28_energy_grid_ha();

    for mesh in JUKKR_MESH_SPECS {
        let mut opts_zero = JukkrAsaExportOptions::for_fcc_alat(ALAT_AG_BOHR);
        opts_zero.irws = mesh.irws;
        opts_zero.mesh_a = mesh.mesh_a;
        opts_zero.core_eigenvalues_abs_ha = Some(ag_12_dirac_eigs_abs_ha());

        let bundle_zero = export_baandi_checkpoint_to_jukkr_asa(&state, &fp, &opts_zero)
            .expect("export synthetic Ag potential (gauge 0)");
        let parsed_zero = parse_jukkr_asa_potential(&bundle_zero.ascii)
            .expect("parse synthetic Ag JuKKR ASCII (gauge 0)");
        let recon_zero = reconstruct_baandi_potential(&parsed_zero, 0.0, None)
            .expect("reconstruct synthetic Ag potential (gauge 0)");
        let rec_zero_pot =
            SphericalMuffinTinPotential::new(recon_zero.r_bohr, recon_zero.v_total_ha, LMAX_AG)
                .expect("build reconstructed synthetic Ag potential (gauge 0)");

        let mut opts_shifted = opts_zero.clone();
        opts_shifted.v_gauge_shift_ha = GAUGE_SHIFT_TEST_HA;
        let bundle_shifted = export_baandi_checkpoint_to_jukkr_asa(&state, &fp, &opts_shifted)
            .expect("export synthetic Ag potential (shifted gauge)");
        let parsed_shifted = parse_jukkr_asa_potential(&bundle_shifted.ascii)
            .expect("parse synthetic Ag JuKKR ASCII (shifted gauge)");
        let recon_shifted =
            reconstruct_baandi_potential(&parsed_shifted, GAUGE_SHIFT_TEST_HA, None)
                .expect("reconstruct synthetic Ag potential (shifted gauge)");
        let rec_shifted_pot = SphericalMuffinTinPotential::new(
            recon_shifted.r_bohr,
            recon_shifted.v_total_ha,
            LMAX_AG,
        )
        .expect("build reconstructed synthetic Ag potential (shifted gauge)");

        for rel in RELATIVITY_SPECS {
            let metrics = compare_single_site_scattering(
                &orig_pot,
                &rec_zero_pot,
                comp.atomic_number_z,
                rel.mode,
                &energies,
            );
            let gauge_err = measure_gauge_shift_invariance(
                &rec_zero_pot,
                &rec_shifted_pot,
                comp.atomic_number_z,
                rel.mode,
            );
            let ctx = format!("synthetic_ag/{}/{}", mesh.id, rel.label);
            assert_stage_a_gates(&ctx, &metrics, gauge_err);
        }
    }
}

#[test]
fn live_frozen_ag_single_site_mesh_transfer_roundtrip_passes_section_2_5_gates() {
    let Ok(ckpt_env) = std::env::var("BAANDI_TEST_FROZEN_AG_CHECKPOINT") else {
        return;
    };
    let ckpt_path = Path::new(&ckpt_env);
    assert!(
        ckpt_path.is_file(),
        "BAANDI_TEST_FROZEN_AG_CHECKPOINT does not exist: {}",
        ckpt_path.display()
    );

    let loaded = load_verified_baandi_checkpoint(ckpt_path)
        .expect("load and cryptographically verify frozen Ag checkpoint");
    assert_eq!(loaded.state.components.len(), 1);
    let comp = &loaded.state.components[0];
    assert_eq!(comp.label, "Ag");
    assert!((comp.atomic_number_z - 47.0).abs() < 1e-12);
    assert_eq!(comp.r_bohr.len(), 501);

    let orig_pot =
        SphericalMuffinTinPotential::new(comp.r_bohr.clone(), comp.v_in_ha.clone(), LMAX_AG)
            .expect("build original frozen Ag potential");
    let energies = ag_28_energy_grid_ha();

    for mesh in JUKKR_MESH_SPECS {
        let mut opts_zero = JukkrAsaExportOptions::for_fcc_alat(ALAT_AG_BOHR);
        opts_zero.irws = mesh.irws;
        opts_zero.mesh_a = mesh.mesh_a;

        let bundle_zero = export_baandi_checkpoint_file_to_jukkr_asa(ckpt_path, opts_zero.clone())
            .expect("export frozen Ag checkpoint (gauge 0)");
        assert_eq!(bundle_zero.potential.header.ncore, 8);
        assert_eq!(bundle_zero.potential.header.irws, mesh.irws);
        let parsed_zero = parse_jukkr_asa_potential(&bundle_zero.ascii)
            .expect("parse frozen Ag JuKKR ASCII (gauge 0)");
        let recon_zero = reconstruct_baandi_potential(&parsed_zero, 0.0, None)
            .expect("reconstruct frozen Ag potential (gauge 0)");
        let rec_zero_pot =
            SphericalMuffinTinPotential::new(recon_zero.r_bohr, recon_zero.v_total_ha, LMAX_AG)
                .expect("build reconstructed frozen Ag potential (gauge 0)");

        let mut opts_shifted = opts_zero;
        opts_shifted.v_gauge_shift_ha = GAUGE_SHIFT_TEST_HA;
        let bundle_shifted = export_baandi_checkpoint_file_to_jukkr_asa(ckpt_path, opts_shifted)
            .expect("export frozen Ag checkpoint (shifted gauge)");
        let parsed_shifted = parse_jukkr_asa_potential(&bundle_shifted.ascii)
            .expect("parse frozen Ag JuKKR ASCII (shifted gauge)");
        let recon_shifted =
            reconstruct_baandi_potential(&parsed_shifted, GAUGE_SHIFT_TEST_HA, None)
                .expect("reconstruct frozen Ag potential (shifted gauge)");
        let rec_shifted_pot = SphericalMuffinTinPotential::new(
            recon_shifted.r_bohr,
            recon_shifted.v_total_ha,
            LMAX_AG,
        )
        .expect("build reconstructed frozen Ag potential (shifted gauge)");

        for rel in RELATIVITY_SPECS {
            let metrics = compare_single_site_scattering(
                &orig_pot,
                &rec_zero_pot,
                comp.atomic_number_z,
                rel.mode,
                &energies,
            );
            let gauge_err = measure_gauge_shift_invariance(
                &rec_zero_pot,
                &rec_shifted_pot,
                comp.atomic_number_z,
                rel.mode,
            );
            let ctx = format!("live_frozen_ag/{}/{}", mesh.id, rel.label);
            assert_stage_a_gates(&ctx, &metrics, gauge_err);

            println!(
                "STAGE_A_LIVE_AG_PASS ckpt_sha={} pot_sha={} mesh={} mode={} max_rel_t={:.3e} max_pure_rel_t={:.3e} max_ddelta_rad={:.3e} d_res_l2_ddelta_rad={:.3e} worst_l={} worst_e_ha={:.4} gauge_err={:.3e}",
                loaded.file_sha256,
                bundle_zero.receipt.exported_potential_sha256,
                mesh.id,
                rel.label,
                metrics.max_rel_t,
                metrics.max_pure_rel_t,
                metrics.max_ddelta_rad,
                metrics.d_res_l2_ddelta_rad,
                metrics.worst_l,
                metrics.worst_e_ha,
                gauge_err
            );
        }
    }
}
