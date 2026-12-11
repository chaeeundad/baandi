//! Verification-Driven Development (VDD) suite for native phonon DFPT
//! (`dft_engine::dfpt`, Issue #228).
//!
//! - Stage 1: Fail-closed scope guards, `k`-to-`k+q` Bloch/Umklapp mapping,
//!   and independent dense linear-algebra Sternheimer oracle (`faer` EVD) at
//!   both `q = 0` and nonzero `q`.
//! - Stage 2: Self-consistent linear-response loop vs central finite-difference
//!   displacement ladder (`O(delta^2)` convergence of `dn_q`, `dV_SCF`, and
//!   gauge-invariant `P_c (dP_v / dtau) |psi> = |dpsi>`) at `q = 0` and nonzero `q`.
//! - Stage 3: Full `3N x 3N` dynamical matrix assembly, raw Hermiticity, raw
//!   translational ASR residual at Gamma, `q/-q` conjugation symmetry, exact
//!   agreement against `run_fd_phonons` (#210) at Gamma and commensurate `q != 0`,
//!   interleaved multi-species + unwrapped coordinates, and `LdaPw` XC kernel.
//! - Stage 4 (`#[ignore]`): Real diamond Si (`Si.pz-vbc.UPF`, `a = 10.26 Bohr`,
//!   `ecutwfc = 16 Ry`, `kgrid = [2, 2, 2]`) at Gamma, L, X, and `±0.5*L`.
//!   Run in release mode via:
//!   `BAANDI_SI_UPF=/path/to/Si.pz-vbc.UPF cargo test --release -p dft-engine --test phonon_dfpt stage4_diamond_si -- --ignored --nocapture`

#[allow(dead_code)]
mod common;

use dft_engine::{
    Functional, GammaReal, ScfOptions, SpeciesPotential, StandardProfile, StartDensity,
    StartWavefunctions,
    dfpt::{
        DfptSettings, ResponseWorkspace,
        kmap::{build_kq_mapping, prepare_ground_state, wrap_k_plus_q},
        run_dfpt_phonons, solve_mode_response,
        sternheimer::{
            KineticPreconditioner, ShiftedSternheimerOp, SternheimerOptions,
            recommended_shift_alpha, solve_sternheimer_cg, solve_sternheimer_dense_oracle,
        },
        validate_dfpt_scope,
    },
    ionic::{NcPurePwConfig, NcPurePwEvaluator},
    phonon::{AsrMode, PhononSettings, run_fd_phonons},
    refscf::profile::Profile,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_numerics::linalg::norm;
use dft_physics::data::Complex64;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

fn synthetic_cell_cubic(a_bohr: f64) -> Cell {
    Cell::from_user_rows_bohr([[a_bohr, 0.0, 0.0], [0.0, a_bohr, 0.0], [0.0, 0.0, a_bohr]]).unwrap()
}

fn synthetic_dfpt_options(cutoff_ha: f64) -> ScfOptions {
    ScfOptions {
        cutoff_hartree: cutoff_ha,
        functional: Functional::LdaPz,
        gamma_real: GammaReal::Off,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        standard: Some(StandardProfile {
            threshold_ha: 5.0e-15,
        }),
        max_iterations: 150,
        ..ScfOptions::default()
    }
}

fn tight_profile() -> Profile {
    Profile {
        threshold_ry: 1.0e-14,
        ..Profile::default()
    }
}

fn ultra_tight_profile() -> Profile {
    Profile {
        threshold_ry: 1.0e-18,
        ..Profile::default()
    }
}

fn deterministic_complex_rhs(len: usize, seed: u64) -> Vec<Complex64> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut next_f64 = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    };
    (0..len)
        .map(|i| {
            let damp = 1.0 / (1.0 + 0.1 * (i as f64));
            Complex64::new(next_f64() * damp, next_f64() * damp)
        })
        .collect()
}

fn diff_norm(a: &[Complex64], b: &[Complex64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let diff: Vec<Complex64> = a.iter().zip(b).map(|(x, y)| *x - *y).collect();
    norm(&diff)
}

fn displace_atom_cart(
    cell: &Cell,
    atoms: &[Atom],
    kappa: usize,
    axis: usize,
    delta_bohr: f64,
) -> Vec<Atom> {
    let mut cart_shift = [0.0; 3];
    cart_shift[axis] = delta_bohr;
    let frac_shift = cell.cartesian_bohr_to_fractional(cart_shift);
    let mut displaced = atoms.to_vec();
    for (pos, &shift) in displaced[kappa]
        .fractional_position
        .iter_mut()
        .zip(&frac_shift)
    {
        *pos += shift;
    }
    displaced
}

fn l2_real_vs_complex(fd: &[f64], dfpt: &[Complex64], volume: f64) -> f64 {
    assert_eq!(fd.len(), dfpt.len());
    let sum_sq: f64 = fd
        .iter()
        .zip(dfpt)
        .map(|(&a, &b)| (Complex64::new(a, 0.0) - b).norm_sqr())
        .sum();
    (volume * sum_sq / (fd.len() as f64)).sqrt()
}

fn l2_complex_norm(field: &[Complex64], volume: f64) -> f64 {
    let sum_sq: f64 = field.iter().map(|z| z.norm_sqr()).sum();
    (volume * sum_sq / (field.len() as f64)).sqrt()
}

#[test]
fn stage1_scope_guard_fail_closed() {
    let cell = synthetic_cell_cubic(7.0);
    let atoms = [Atom::new("Xx", [0.0, 0.0, 0.0])];
    let pp = common::potential_with_atomic_start(2.0, 1.4, true, 161, "SLA PZ");
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let gamma = [KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];
    let q0 = [[0.0; 3]];
    let opts = synthetic_dfpt_options(2.0);

    // Valid Phase 1 NC LDA-PZ Gamma setup passes.
    assert!(validate_dfpt_scope(&cell, &atoms, &potentials, &opts, &gamma, &q0).is_ok());

    // Valid LDA-PW setup also passes.
    let pp_pw = common::potential_with_atomic_start(2.0, 1.4, true, 161, "SLA PW");
    let pots_pw = [SpeciesPotential {
        label: "Xx",
        potential: &pp_pw,
    }];
    let mut opts_pw = opts.clone();
    opts_pw.functional = Functional::LdaPw;
    assert!(validate_dfpt_scope(&cell, &atoms, &pots_pw, &opts_pw, &gamma, &q0).is_ok());

    // Reject empty atoms / potentials / k-points / q-points / non-finite q.
    assert!(validate_dfpt_scope(&cell, &[], &potentials, &opts, &gamma, &q0).is_err());
    assert!(validate_dfpt_scope(&cell, &atoms, &[], &opts, &gamma, &q0).is_err());
    assert!(validate_dfpt_scope(&cell, &atoms, &potentials, &opts, &[], &q0).is_err());
    assert!(validate_dfpt_scope(&cell, &atoms, &potentials, &opts, &gamma, &[]).is_err());
    assert!(
        validate_dfpt_scope(
            &cell,
            &atoms,
            &potentials,
            &opts,
            &gamma,
            &[[f64::NAN, 0.0, 0.0]]
        )
        .is_err()
    );

    // Reject non-time-reversal-symmetric k-mesh.
    let asymmetric_k = [KPoint {
        fractional: [0.25, 0.0, 0.0],
        weight: 1.0,
    }];
    assert!(validate_dfpt_scope(&cell, &atoms, &potentials, &opts, &asymmetric_k, &q0).is_err());

    // Reject PBE functional in Phase 1.
    let pp_pbe = common::potential_with_atomic_start(2.0, 1.4, true, 161, "PBE");
    let pots_pbe = [SpeciesPotential {
        label: "Xx",
        potential: &pp_pbe,
    }];
    let mut opts_pbe = opts.clone();
    opts_pbe.functional = Functional::Pbe;
    assert!(validate_dfpt_scope(&cell, &atoms, &pots_pbe, &opts_pbe, &gamma, &q0).is_err());

    // Reject symmetry != off.
    let mut opts_sym = opts.clone();
    opts_sym.crystal_density_group = true;
    assert!(validate_dfpt_scope(&cell, &atoms, &potentials, &opts_sym, &gamma, &q0).is_err());

    // Reject spin / magnetization.
    let mut opts_mag = opts.clone();
    opts_mag.starting_magnetization = Some(Box::new(vec![("Xx".to_string(), 0.2)]));
    assert!(validate_dfpt_scope(&cell, &atoms, &potentials, &opts_mag, &gamma, &q0).is_err());

    // Reject dual density grid.
    let mut opts_dual = opts.clone();
    opts_dual.density_cutoff_hartree = Some(8.0 * opts.cutoff_hartree);
    assert!(validate_dfpt_scope(&cell, &atoms, &potentials, &opts_dual, &gamma, &q0).is_err());

    // Reject strain reference.
    let mut opts_strain = opts.clone();
    opts_strain.strain_reference = Some(Box::new(cell.clone()));
    assert!(validate_dfpt_scope(&cell, &atoms, &potentials, &opts_strain, &gamma, &q0).is_err());

    // Reject odd valence electron count (metal / non-integer spin-unpolarized occupancy).
    let pp_odd = common::potential_with_atomic_start(3.0, 1.4, true, 161, "SLA PZ");
    let pots_odd = [SpeciesPotential {
        label: "Xx",
        potential: &pp_odd,
    }];
    assert!(validate_dfpt_scope(&cell, &atoms, &pots_odd, &opts, &gamma, &q0).is_err());

    // Reject NLCC (core_correction="T" / non-empty PP_NLCC) in Phase 1.
    let mut r = Vec::new();
    let mut rab = Vec::new();
    let mut loc = Vec::new();
    let mut nlcc = Vec::new();
    let pts = 81usize;
    let r0 = 0.02_f64;
    let dx = (1.0 + 12.0 / r0).ln() / (pts - 1) as f64;
    for i in 0..pts {
        let ri = r0 * (i as f64 * dx).exp_m1();
        r.push(format!("{ri:.12e}"));
        rab.push(format!("{:.12e}", dx * (ri + r0)));
        loc.push(format!(
            "{:.12e}",
            if ri == 0.0 {
                -4.0 * 2.0 / (1.4 * std::f64::consts::PI.sqrt())
            } else {
                -4.0 * dft_physics::data::erf(ri / 1.4) / ri
            }
        ));
        nlcc.push(format!("{:.12e}", 0.05 * (-ri * ri).exp()));
    }
    let nlcc_upf = format!(
        r#"<UPF version="2.0.1"><PP_HEADER generated="syn" author="t" date="2026" comment="syn" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="T" functional="SLA PZ" z_valence="2" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="0" l_max_rho="0" l_local="-1" mesh_size="{pts}" number_of_wfc="0" number_of_proj="0" /><PP_MESH dx="{dx}" mesh="{pts}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_NLCC>{}</PP_NLCC><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL></PP_NONLOCAL><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        r.join(" "),
        rab.join(" "),
        nlcc.join(" "),
        loc.join(" "),
        vec!["0.0"; pts].join(" ")
    );
    let pp_nlcc = dft_engine::input::parse_upf(&nlcc_upf).unwrap();
    let pots_nlcc = [SpeciesPotential {
        label: "Xx",
        potential: &pp_nlcc,
    }];
    assert!(validate_dfpt_scope(&cell, &atoms, &pots_nlcc, &opts, &gamma, &q0).is_err());
}

#[test]
fn stage1_kmap_wrap_and_reuse_vs_nscf() {
    let (kp, g0) = wrap_k_plus_q([0.25, 0.25, -0.25], [0.5, 0.5, -0.5]).unwrap();
    assert_eq!(g0, [1, 1, -1]);
    for a in 0..3 {
        let raw = [0.25, 0.25, -0.25][a] + [0.5, 0.5, -0.5][a];
        assert!((raw - (kp[a] + f64::from(g0[a]))).abs() < 1.0e-14);
        assert!((-0.5..0.5).contains(&kp[a]));
    }

    // Tightly bound closed-shell dimer in an 8x8x8 Bohr box (wide insulating gap across 2x2x2 BZ).
    let cell = synthetic_cell_cubic(8.0);
    let atoms = [
        Atom::new("Xx", [0.375, 0.5, 0.5]),
        Atom::new("Xx", [0.625, 0.5, 0.5]),
    ];
    let pp = common::potential_with_atomic_start_dij(
        1.0,
        1.2,
        true,
        161,
        "SLA PZ",
        "0.5 0.1 0 0.1 0.8 0 0 0 0.6",
    );
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let k_points = dft_geometry::kpoints::monkhorst_pack([2, 2, 2], [0.0; 3]).unwrap();
    let opts = synthetic_dfpt_options(1.6);
    let settings = DfptSettings {
        q_points: vec![[0.0; 3], [0.5, 0.0, 0.0], [0.25, 0.125, 0.0]],
        scf_profile: tight_profile(),
        ground_state_eigen_tolerance_ha: 1.0e-11,
        ..DfptSettings::default()
    };

    let gs = prepare_ground_state(&cell, &atoms, &potentials, &opts, &k_points, &settings).unwrap();
    assert_eq!(gs.n_occ, 1);
    assert_eq!(gs.k_blocks.len(), 8);
    assert!(gs.indirect_gap_ha > 1.0e-3);
    for kb in &gs.k_blocks {
        assert!(kb.max_occ_residual_ha <= 1.0e-11);
    }

    let map_gamma = build_kq_mapping(&gs, &potentials, &opts, [0.0; 3], 1.0e-11, 1.0e-4).unwrap();
    assert_eq!(map_gamma.reused_count(), 8);
    assert!(map_gamma.extra_blocks.is_empty());
    assert!(map_gamma.entries.iter().all(|e| e.g0_miller == [0, 0, 0]));

    let map_comm =
        build_kq_mapping(&gs, &potentials, &opts, [0.5, 0.0, 0.0], 1.0e-11, 1.0e-4).unwrap();
    assert_eq!(map_comm.reused_count(), 8);
    assert!(map_comm.extra_blocks.is_empty());
    assert!(map_comm.entries.iter().any(|e| e.g0_miller != [0, 0, 0]));

    let map_off =
        build_kq_mapping(&gs, &potentials, &opts, [0.25, 0.125, 0.0], 1.0e-11, 1.0e-4).unwrap();
    assert_eq!(map_off.reused_count(), 0);
    assert_eq!(map_off.extra_blocks.len(), 8);
    for blk in &map_off.extra_blocks {
        assert!(blk.max_occ_residual_ha <= 1.0e-11);
    }
}

#[test]
fn stage1_sternheimer_dense_oracle_gamma_and_nonzero_q() {
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let atoms = [
        Atom::new("Xx", [0.32, 0.5, 0.5]),
        Atom::new("Xx", [0.68, 0.5, 0.5]),
    ];
    let pp = common::potential_with_atomic_start_dij(
        1.0,
        1.5,
        true,
        161,
        "SLA PZ",
        "0.5 0.1 0 0.1 0.8 0 0 0 0.6",
    );
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let k_points = dft_geometry::kpoints::monkhorst_pack([2, 1, 1], [0.0; 3]).unwrap();
    let opts = synthetic_dfpt_options(2.5);
    let q_list = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.15, -0.10]];
    let settings = DfptSettings {
        q_points: q_list.to_vec(),
        scf_profile: tight_profile(),
        ground_state_eigen_tolerance_ha: 1.0e-11,
        ..DfptSettings::default()
    };

    let gs = prepare_ground_state(&cell, &atoms, &potentials, &opts, &k_points, &settings).unwrap();
    assert_eq!(gs.n_occ, 1);
    assert!(gs.indirect_gap_ha > 0.05);

    for (iq, &q_frac) in q_list.iter().enumerate() {
        let kq_map = build_kq_mapping(&gs, &potentials, &opts, q_frac, 1.0e-11, 1.0e-4).unwrap();
        for ik in 0..gs.k_blocks.len() {
            let k_blk = &gs.k_blocks[ik];
            let kq_blk = kq_map.kq_block(&gs, ik);
            let n_pw_kq = kq_blk.basis.vectors().len();
            assert!((20..=256).contains(&n_pw_kq), "basis size {n_pw_kq}");

            for n in 0..gs.n_occ {
                let eps_nk = k_blk.eigenvalues[n];
                let alpha = recommended_shift_alpha(
                    eps_nk,
                    kq_blk.valence_min_ha,
                    kq_blk.conduction_min_ha,
                );
                let op = ShiftedSternheimerOp::new(
                    &kq_blk.hamiltonian,
                    &kq_blk.occupied_projector,
                    eps_nk,
                    alpha,
                )
                .unwrap();
                let precond = KineticPreconditioner::new(
                    kq_blk.hamiltonian.kinetic_diagonal(),
                    gs.v_eff_mean,
                    eps_nk,
                    kq_map.combined_indirect_gap_ha.max(0.5),
                )
                .unwrap();

                let seed = ((iq as u64 + 1) << 20) ^ ((ik as u64 + 1) << 10) ^ (n as u64 + 1);
                let rhs = deterministic_complex_rhs(n_pw_kq, seed);

                let cg = solve_sternheimer_cg(
                    &op,
                    &rhs,
                    &precond,
                    None,
                    SternheimerOptions {
                        tolerance_ha: 1.0e-12,
                        relative_tolerance: None,
                        max_iterations: 400,
                    },
                )
                .unwrap();
                let oracle = solve_sternheimer_dense_oracle(&op, &rhs).unwrap();

                assert!(cg.converged);
                assert!(cg.projected_residual < 1.0e-11);
                assert!(cg.occupied_leakage < 1.0e-13);
                assert!(oracle.shifted_min_eigenvalue_ha > 0.0);
                assert_eq!(oracle.projected_kernel_dim, gs.n_occ);

                assert!(diff_norm(&cg.dpsi, &oracle.dpsi_shifted) < 1.0e-11);
                assert!(diff_norm(&cg.dpsi, &oracle.dpsi_projected) < 1.0e-11);
                assert!(diff_norm(&oracle.dpsi_shifted, &oracle.dpsi_projected) < 1.0e-11);

                let warm = solve_sternheimer_cg(
                    &op,
                    &rhs,
                    &precond,
                    Some(&cg.dpsi),
                    SternheimerOptions {
                        tolerance_ha: 1.0e-12,
                        relative_tolerance: None,
                        max_iterations: 50,
                    },
                )
                .unwrap();
                assert!(warm.converged);
                assert_eq!(warm.iterations, 0);
                assert!(warm.occupied_leakage < 1.0e-13);
            }
        }
    }
}

#[test]
fn stage2_displacement_ladder_gamma_local_and_nonlocal() {
    // 2-atom synthetic NC crystal with local + multi-projector nonlocal (s, s, p + off-diag D_ij).
    let cell =
        Cell::from_user_rows_bohr([[7.5, 0.0, 0.0], [0.0, 6.5, 0.0], [0.0, 0.0, 6.5]]).unwrap();
    let atoms = [
        Atom::new("Xx", [0.11, 0.05, 0.03]),
        Atom::new("Xx", [0.58, 0.52, 0.49]),
    ];
    let pp = common::potential_with_atomic_start(2.0, 1.5, true, 161, "SLA PZ");
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let k_points = dft_geometry::kpoints::monkhorst_pack([2, 1, 1], [0.0; 3]).unwrap();
    let mut opts = synthetic_dfpt_options(2.0);
    opts.standard = Some(StandardProfile {
        threshold_ha: 5.0e-19,
    });
    let settings = DfptSettings {
        q_points: vec![[0.0; 3]],
        scf_profile: ultra_tight_profile(),
        ground_state_eigen_tolerance_ha: 1.0e-11,
        scf_tolerance: 1.0e-11,
        sternheimer_tolerance_ha: 1.0e-12,
        ..DfptSettings::default()
    };

    let gs = prepare_ground_state(&cell, &atoms, &potentials, &opts, &k_points, &settings).unwrap();
    let kq_map = build_kq_mapping(&gs, &potentials, &opts, [0.0; 3], 1.0e-11, 1.0e-4).unwrap();
    let mut ws = ResponseWorkspace::new(&gs, &kq_map, opts.functional).unwrap();
    let resp =
        solve_mode_response(&gs, &kq_map, &mut ws, &potentials, &opts, &settings, 0, 0).unwrap();

    assert!(resp.converged);
    assert!(resp.potential_residual_l2 < 1.0e-10);
    assert!(resp.max_sternheimer_residual_ha < 1.0e-11);
    assert!(resp.max_occupied_leakage < 1.0e-13);
    assert!(resp.charge_neutrality_residual < 1.0e-12);
    // At Gamma, dn_0(r) and dV_SCF(r) are purely real.
    let max_imag_dn = resp.dn_r.iter().map(|z| z.im.abs()).fold(0.0_f64, f64::max);
    assert!(
        max_imag_dn < 1.0e-11,
        "Gamma dn imaginary leakage {max_imag_dn:e}"
    );

    let volume = cell.volume_bohr3();
    let dn_norm = l2_complex_norm(resp.dn_r.as_slice().unwrap(), volume);
    let dv_norm = l2_complex_norm(resp.dv_scf_r.as_slice().unwrap(), volume);
    assert!(dn_norm > 1.0e-3 && dv_norm > 1.0e-3);

    // Central finite-difference ladder over delta = 2e-2, 1e-2, 5e-3, 2.5e-3 Bohr.
    let deltas = [2.0e-2, 1.0e-2, 5.0e-3, 2.5e-3];
    let mut err_dn = Vec::new();
    let mut err_dv = Vec::new();
    let mut err_dpsi = Vec::new();

    for &delta in &deltas {
        let atoms_p = displace_atom_cart(&cell, &atoms, 0, 0, delta);
        let atoms_m = displace_atom_cart(&cell, &atoms, 0, 0, -delta);
        let gs_p = prepare_ground_state(&cell, &atoms_p, &potentials, &opts, &k_points, &settings)
            .unwrap();
        let gs_m = prepare_ground_state(&cell, &atoms_m, &potentials, &opts, &k_points, &settings)
            .unwrap();

        let dn_fd: Vec<f64> = gs_p
            .density
            .iter()
            .zip(&gs_m.density)
            .map(|(&p, &m)| (p - m) / (2.0 * delta))
            .collect();
        let dv_fd: Vec<f64> = gs_p
            .v_eff
            .iter()
            .zip(&gs_m.v_eff)
            .map(|(&p, &m)| (p - m) / (2.0 * delta))
            .collect();

        err_dn.push(l2_real_vs_complex(
            &dn_fd,
            resp.dn_r.as_slice().unwrap(),
            volume,
        ));
        err_dv.push(l2_real_vs_complex(
            &dv_fd,
            resp.dv_scf_r.as_slice().unwrap(),
            volume,
        ));

        // Gauge-invariant occupied-projector derivative oracle:
        // P_c(0) * [(P_v(+d) - P_v(-d)) / (2 d)] * |psi_{n,k}(0)> = |dpsi_{n,k}^{DFPT}> + O(d^2).
        let mut max_psi_err = 0.0_f64;
        for ik in 0..gs.k_blocks.len() {
            let n_pw = gs.k_blocks[ik].basis.vectors().len();
            let mut pv_p = vec![Complex64::default(); n_pw];
            let mut pv_m = vec![Complex64::default(); n_pw];
            for n in 0..gs.n_occ {
                let psi0 = gs.k_blocks[ik].occupied_column(n);
                gs_p.k_blocks[ik]
                    .occupied_projector
                    .apply_pv(psi0, &mut pv_p);
                gs_m.k_blocks[ik]
                    .occupied_projector
                    .apply_pv(psi0, &mut pv_m);
                let mut dpsi_fd: Vec<Complex64> = pv_p
                    .iter()
                    .zip(&pv_m)
                    .map(|(&a, &b)| (a - b) / (2.0 * delta))
                    .collect();
                gs.k_blocks[ik]
                    .occupied_projector
                    .project_conduction_in_place(&mut dpsi_fd);
                max_psi_err = max_psi_err.max(diff_norm(&dpsi_fd, &resp.dpsi[ik][n]));
            }
        }
        err_dpsi.push(max_psi_err);
    }

    // Verify clean quadratic O(delta^2) decay (factor ~4 per halving) and tight final agreement.
    for i in 0..(deltas.len() - 1) {
        let r_dn = err_dn[i] / err_dn[i + 1];
        let r_dv = err_dv[i] / err_dv[i + 1];
        let r_psi = err_dpsi[i] / err_dpsi[i + 1];
        assert!(
            (3.7..=4.3).contains(&r_dn),
            "dn O(delta^2) ratio {r_dn:.3} outside [3.7, 4.3]: errs={err_dn:?}"
        );
        assert!(
            (3.7..=4.3).contains(&r_dv),
            "dV_SCF O(delta^2) ratio {r_dv:.3} outside [3.7, 4.3]: errs={err_dv:?}"
        );
        assert!(
            (3.7..=4.3).contains(&r_psi),
            "dpsi O(delta^2) ratio {r_psi:.3} outside [3.7, 4.3]: errs={err_dpsi:?}"
        );
    }
    assert!(
        err_dn[3] / dn_norm < 1.0e-5,
        "final dn rel err {:e}",
        err_dn[3] / dn_norm
    );
    assert!(
        err_dv[3] / dv_norm < 1.0e-5,
        "final dV rel err {:e}",
        err_dv[3] / dv_norm
    );
    assert!(err_dpsi[3] < 1.0e-5, "final dpsi abs err {:e}", err_dpsi[3]);
}

#[test]
fn stage2_nonzero_q_complex_density_supercell_oracle() {
    // Verify COMPLEX dn_q(r) and dV_SCF(q; r) at q = (0.5, 0, 0) with nonzero Umklapp G_0
    // against a 2x1x1 supercell standing-wave displacement u_{R,0} = (+1, -1) * delta.
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    // Asymmetric atom coordinate guarantees BOTH Re(dn_q) and Im(dn_q) are large and nonzero!
    let atoms = [Atom::new("Xx", [0.17, 0.11, 0.07])];
    let pp = common::potential_with_atomic_start(2.0, 1.4, true, 161, "SLA PZ");
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let k_prim = dft_geometry::kpoints::monkhorst_pack([2, 1, 1], [0.0; 3]).unwrap();
    let mut opts_prim = synthetic_dfpt_options(1.8);
    opts_prim.standard = Some(StandardProfile {
        threshold_ha: 5.0e-19,
    });
    let q_frac = [0.5, 0.0, 0.0];
    let settings = DfptSettings {
        q_points: vec![q_frac],
        scf_profile: ultra_tight_profile(),
        ground_state_eigen_tolerance_ha: 1.0e-11,
        scf_tolerance: 1.0e-11,
        sternheimer_tolerance_ha: 1.0e-12,
        ..DfptSettings::default()
    };

    let gs =
        prepare_ground_state(&cell, &atoms, &potentials, &opts_prim, &k_prim, &settings).unwrap();
    let kq_map = build_kq_mapping(&gs, &potentials, &opts_prim, q_frac, 1.0e-11, 1.0e-4).unwrap();
    let mut ws = ResponseWorkspace::new(&gs, &kq_map, opts_prim.functional).unwrap();
    let resp = solve_mode_response(
        &gs,
        &kq_map,
        &mut ws,
        &potentials,
        &opts_prim,
        &settings,
        0,
        0,
    )
    .unwrap();

    // Confirm dn_q(r) is genuinely complex (not trivially real!).
    let max_re = resp.dn_r.iter().map(|z| z.re.abs()).fold(0.0_f64, f64::max);
    let max_im = resp.dn_r.iter().map(|z| z.im.abs()).fold(0.0_f64, f64::max);
    assert!(
        max_im > 0.1 * max_re && max_re > 1.0e-3,
        "expected genuinely complex dn_q(r): max_re={max_re:e}, max_im={max_im:e}"
    );

    // Build commensurate 2x1x1 supercell with folded k = [0, 0, 0] and exact 2x FFT grid.
    let [nx, ny, nz] = gs.grid_dims;
    let sc_cell =
        Cell::from_user_rows_bohr([[12.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let sc_atoms = [
        Atom::new("Xx", [0.17 / 2.0, 0.11, 0.07]),
        Atom::new("Xx", [(0.17 + 1.0) / 2.0, 0.11, 0.07]),
    ];
    let k_sc = vec![KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];
    let mut opts_sc = opts_prim.clone();
    opts_sc.grid_override = Some([2 * nx, ny, nz]);
    let settings_sc = DfptSettings {
        q_points: vec![[0.0; 3]],
        scf_profile: ultra_tight_profile(),
        ground_state_eigen_tolerance_ha: 1.0e-11,
        ..DfptSettings::default()
    };

    let deltas = [2.0e-2, 1.0e-2, 5.0e-3];
    let mut errs = Vec::new();
    let volume = cell.volume_bohr3();

    for &delta in &deltas {
        // Standing wave u_{R=0} = +delta, u_{R=a1} = -delta -> exact Re[dn_q(r) exp(i q.r)]!
        let mut sc_p = displace_atom_cart(&sc_cell, &sc_atoms, 0, 0, delta);
        sc_p = displace_atom_cart(&sc_cell, &sc_p, 1, 0, -delta);
        let mut sc_m = displace_atom_cart(&sc_cell, &sc_atoms, 0, 0, -delta);
        sc_m = displace_atom_cart(&sc_cell, &sc_m, 1, 0, delta);

        let gs_p =
            prepare_ground_state(&sc_cell, &sc_p, &potentials, &opts_sc, &k_sc, &settings_sc)
                .unwrap();
        let gs_m =
            prepare_ground_state(&sc_cell, &sc_m, &potentials, &opts_sc, &k_sc, &settings_sc)
                .unwrap();

        let mut err_sq = 0.0_f64;
        for i in 0..nx {
            let phase =
                Complex64::from_polar(1.0, TAU * resp.q_wrapped[0] * (i as f64) / (nx as f64));
            for j in 0..ny {
                for k in 0..nz {
                    let dn_fd_0 =
                        (gs_p.density[(i, j, k)] - gs_m.density[(i, j, k)]) / (2.0 * delta);
                    let dn_fd_1 = (gs_p.density[(i + nx, j, k)] - gs_m.density[(i + nx, j, k)])
                        / (2.0 * delta);
                    // For q = (0.5, 0, 0): exp(i q.(r + a1)) = -exp(i q.r), so
                    // dn_sc(r) = Re[dn_q(r) exp(i q.r)] and dn_sc(r + a1) = -dn_sc(r).
                    let pred = (resp.dn_r[(i, j, k)] * phase).re;
                    err_sq += (dn_fd_0 - pred).powi(2) + (dn_fd_1 + pred).powi(2);
                }
            }
        }
        errs.push((volume * err_sq / (2.0 * (nx * ny * nz) as f64)).sqrt());
    }

    let r01 = errs[0] / errs[1];
    let r12 = errs[1] / errs[2];
    assert!(
        (3.7..=4.3).contains(&r01) && (3.7..=4.3).contains(&r12),
        "nonzero-q complex dn_q O(delta^2) ratios ({r01:.3}, {r12:.3}) outside [3.7, 4.3]: {errs:?}"
    );
    assert!(
        errs[2] < 1.0e-5,
        "nonzero-q dn_q err at d=5e-3: {:e}",
        errs[2]
    );
}

#[test]
fn stage3_dfpt_vs_fd_gamma_commensurate_q_and_conjugation() {
    // 2-atom synthetic NC crystal with local + multi-projector nonlocal + Ewald.
    let cell =
        Cell::from_user_rows_bohr([[7.0, 0.0, 0.0], [0.0, 6.2, 0.0], [0.0, 0.0, 6.2]]).unwrap();
    let atoms = [
        Atom::new("Xx", [0.0, 0.0, 0.0]),
        Atom::new("Xx", [0.43, 0.37, 0.29]),
    ];
    let pp = common::potential_with_atomic_start(2.0, 1.5, true, 161, "SLA PZ");
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let k_prim = dft_geometry::kpoints::monkhorst_pack([2, 1, 1], [0.0; 3]).unwrap();
    let opts = synthetic_dfpt_options(1.8);

    let mut masses = BTreeMap::new();
    masses.insert("Xx".to_string(), 28.085);

    let q_points = vec![
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.25, 0.15, 0.0],
        [-0.25, -0.15, 0.0],
    ];
    let settings = DfptSettings {
        q_points: q_points.clone(),
        scf_profile: tight_profile(),
        ground_state_eigen_tolerance_ha: 1.0e-11,
        scf_tolerance: 1.0e-10,
        sternheimer_tolerance_ha: 1.0e-11,
        asr: AsrMode::Simple,
        mass_overrides_amu: masses.clone(),
        ..DfptSettings::default()
    };

    let dfpt = run_dfpt_phonons(&cell, &atoms, &potentials, &opts, &k_prim, &settings).unwrap();
    assert_eq!(dfpt.q_results.len(), 4);

    // 1. Raw Hermiticity, raw Gamma ASR, and q / -q conjugation consistency!
    for qr in &dfpt.q_results {
        assert!(
            qr.raw_hermiticity_max_ha_bohr2 < 1.0e-7,
            "raw Hermiticity defect {:e} at q={:?}",
            qr.raw_hermiticity_max_ha_bohr2,
            qr.q_fractional
        );
    }
    let gamma_q = &dfpt.q_results[0];
    assert!(gamma_q.is_gamma);
    assert!(gamma_q.raw_asr_residual_ha_bohr2.is_some());
    assert!(
        gamma_q.raw_gamma_imag_max_ha_bohr2.unwrap() < 1.0e-10,
        "Gamma C_raw imaginary leak {:e}",
        gamma_q.raw_gamma_imag_max_ha_bohr2.unwrap()
    );
    assert!(
        gamma_q.asr_residual_after_ha_bohr2.unwrap() < 1.0e-12,
        "post-ASR residual {:e}",
        gamma_q.asr_residual_after_ha_bohr2.unwrap()
    );
    let zero_acoustic_count = gamma_q
        .asr
        .frequencies_cm_inv
        .iter()
        .filter(|&&f| f.abs() < 1.0e-4)
        .count();
    assert_eq!(
        zero_acoustic_count, 3,
        "expected exactly 3 post-ASR acoustic zero modes, got {:?}",
        gamma_q.asr.frequencies_cm_inv
    );

    // Verify q / -q conjugation at non-TRIM ±(0.25, 0.15, 0) where Im(C(q)) is genuinely nonzero!
    let q_pos = &dfpt.q_results[2];
    let max_imag_qpos = q_pos
        .raw_force_constants_ha_bohr2
        .iter()
        .flatten()
        .map(|z| z.im.abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_imag_qpos > 1.0e-4,
        "expected genuinely complex C(q) at non-TRIM q, got max_im={max_imag_qpos:e}"
    );
    assert!(
        q_pos.q_minus_q_max_diff_ha_bohr2.unwrap() < 1.0e-8,
        "C(-q) - conj(C(q)) defect {:e}",
        q_pos.q_minus_q_max_diff_ha_bohr2.unwrap()
    );

    // 2. Compare Gamma (0, 0, 0) against #210 run_fd_phonons (1x1x1, delta = 0.005 Bohr).
    let mut fd_eval_gamma = NcPurePwEvaluator::new(
        &potentials,
        NcPurePwConfig {
            options: opts.clone(),
            profile: tight_profile(),
            k_points: k_prim.clone(),
            save_ionic_seed: true,
        },
    )
    .unwrap();
    let fd_gamma = run_fd_phonons(
        &mut fd_eval_gamma,
        &cell,
        &atoms,
        &potentials,
        &PhononSettings {
            displacement_bohr: 0.005,
            supercell: [1, 1, 1],
            asr: AsrMode::Simple,
            q_points: vec![[0.0; 3]],
            mass_overrides_amu: masses.clone(),
            ..PhononSettings::default()
        },
    )
    .unwrap();

    // Entrywise raw force-constant agreement at Gamma.
    let mut max_fc_diff_gamma = 0.0_f64;
    for i in 0..6 {
        for j in 0..6 {
            let diff = (gamma_q.raw_force_constants_ha_bohr2[i][j].re
                - fd_gamma.raw_force_constants_ha_bohr2[i][j])
                .abs();
            max_fc_diff_gamma = max_fc_diff_gamma.max(diff);
        }
    }
    assert!(
        max_fc_diff_gamma < 1.0e-4,
        "Gamma raw C(0) DFPT vs FD max diff = {max_fc_diff_gamma:e} Ha/Bohr^2"
    );
    for m in 0..6 {
        let df_raw = (gamma_q.raw.frequencies_cm_inv[m]
            - fd_gamma.q_results[0].raw.frequencies_cm_inv[m])
            .abs();
        let df_asr = (gamma_q.asr.frequencies_cm_inv[m]
            - fd_gamma.q_results[0].asr.frequencies_cm_inv[m])
            .abs();
        assert!(df_raw < 0.5, "Gamma raw mode {m} diff {df_raw:.4} cm^-1");
        assert!(df_asr < 0.5, "Gamma ASR mode {m} diff {df_asr:.4} cm^-1");
        assert_eq!(
            gamma_q.raw.is_imaginary[m],
            fd_gamma.q_results[0].raw.is_imaginary[m]
        );
    }

    // 3. Compare commensurate nonzero q = (0.5, 0, 0) against #210 run_fd_phonons on 2x1x1 supercell!
    let [nx, ny, nz] = dfpt.grid_dims;
    let mut opts_sc = opts.clone();
    opts_sc.grid_override = Some([2 * nx, ny, nz]);
    let k_sc = vec![KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];
    let mut fd_eval_sc = NcPurePwEvaluator::new(
        &potentials,
        NcPurePwConfig {
            options: opts_sc,
            profile: tight_profile(),
            k_points: k_sc,
            save_ionic_seed: true,
        },
    )
    .unwrap();
    let fd_qhalf = run_fd_phonons(
        &mut fd_eval_sc,
        &cell,
        &atoms,
        &potentials,
        &PhononSettings {
            displacement_bohr: 0.005,
            supercell: [2, 1, 1],
            asr: AsrMode::Simple,
            q_points: vec![[0.5, 0.0, 0.0]],
            mass_overrides_amu: masses,
            ..PhononSettings::default()
        },
    )
    .unwrap();

    let dfpt_qhalf = &dfpt.q_results[1];
    for m in 0..6 {
        let df_raw = (dfpt_qhalf.raw.frequencies_cm_inv[m]
            - fd_qhalf.q_results[0].raw.frequencies_cm_inv[m])
            .abs();
        assert!(
            df_raw < 0.5,
            "q=(0.5,0,0) mode {m}: DFPT={} vs FD={} cm^-1 (diff={df_raw:.4})",
            dfpt_qhalf.raw.frequencies_cm_inv[m],
            fd_qhalf.q_results[0].raw.frequencies_cm_inv[m]
        );
        assert_eq!(
            dfpt_qhalf.raw.is_imaginary[m],
            fd_qhalf.q_results[0].raw.is_imaginary[m]
        );
    }
}

#[test]
fn stage3_interleaved_multispecies_unwrapped_and_ldapw_vs_fd() {
    // Tests:
    // 1. Interleaved species [A, B, A] (catches any species-grouping atom permutation bug!).
    // 2. Unwrapped fractional coordinate [-0.15, 1.12, 0.0] (catches wrapped/unwrapped C-type mismatch!).
    // 3. Functional::LdaPw end-to-end (exercises analytic PW92 f_xc!).
    let cell =
        Cell::from_user_rows_bohr([[7.6, 0.0, 0.0], [0.0, 6.4, 0.0], [0.0, 0.0, 6.4]]).unwrap();
    // Closed-shell triatomic A-B-A with unwrapped negative/exceeding-1 fractional coordinate
    // and well-separated insulating levels across [2, 1, 1].
    let atoms = [
        Atom::new("Aa", [-0.15, 1.12, 0.0]),
        Atom::new("Bb", [0.33, 0.45, 0.50]),
        Atom::new("Aa", [0.68, 0.18, 0.22]),
    ];
    let pp_a = common::potential_with_atomic_start_dij(
        2.0,
        1.1,
        true,
        161,
        "SLA PW",
        "0.5 0.1 0 0.1 0.8 0 0 0 0.6",
    );
    let pp_b = common::potential_with_atomic_start(2.0, 1.0, false, 161, "SLA PW");
    let potentials = [
        SpeciesPotential {
            label: "Aa",
            potential: &pp_a,
        },
        SpeciesPotential {
            label: "Bb",
            potential: &pp_b,
        },
    ];
    let mut opts = synthetic_dfpt_options(2.2);
    opts.functional = Functional::LdaPw;
    let k_prim = dft_geometry::kpoints::monkhorst_pack([2, 1, 1], [0.0; 3]).unwrap();

    let mut masses = BTreeMap::new();
    masses.insert("Aa".to_string(), 16.0);
    masses.insert("Bb".to_string(), 24.0);

    let settings = DfptSettings {
        q_points: vec![[0.0; 3], [0.5, 0.0, 0.0]],
        scf_profile: tight_profile(),
        ground_state_eigen_tolerance_ha: 1.0e-11,
        scf_tolerance: 1.0e-10,
        sternheimer_tolerance_ha: 1.0e-11,
        asr: AsrMode::Simple,
        mass_overrides_amu: masses.clone(),
        ..DfptSettings::default()
    };

    let dfpt = run_dfpt_phonons(&cell, &atoms, &potentials, &opts, &k_prim, &settings).unwrap();
    for qr in &dfpt.q_results {
        assert!(
            qr.raw_hermiticity_max_ha_bohr2 < 1.0e-7,
            "LdaPw interleaved raw Hermiticity {:e}",
            qr.raw_hermiticity_max_ha_bohr2
        );
    }

    // Compare against #210 FD on 2x1x1 supercell (covers both Gamma and q=(0.5, 0, 0) in one sweep!).
    let [nx, ny, nz] = dfpt.grid_dims;
    let mut opts_sc = opts.clone();
    opts_sc.grid_override = Some([2 * nx, ny, nz]);
    let k_sc = vec![KPoint {
        fractional: [0.0; 3],
        weight: 1.0,
    }];
    let mut fd_eval = NcPurePwEvaluator::new(
        &potentials,
        NcPurePwConfig {
            options: opts_sc,
            profile: tight_profile(),
            k_points: k_sc,
            save_ionic_seed: true,
        },
    )
    .unwrap();
    let fd = run_fd_phonons(
        &mut fd_eval,
        &cell,
        &atoms,
        &potentials,
        &PhononSettings {
            displacement_bohr: 0.005,
            supercell: [2, 1, 1],
            asr: AsrMode::Simple,
            q_points: vec![[0.0; 3], [0.5, 0.0, 0.0]],
            mass_overrides_amu: masses,
            ..PhononSettings::default()
        },
    )
    .unwrap();

    for (iq, q_label) in [(0, "Gamma"), (1, "q=(0.5,0,0)")] {
        for m in 0..9 {
            let diff = (dfpt.q_results[iq].raw.frequencies_cm_inv[m]
                - fd.q_results[iq].raw.frequencies_cm_inv[m])
                .abs();
            assert!(
                diff < 0.5,
                "LdaPw interleaved {q_label} mode {m}: DFPT={} vs FD={} cm^-1 (diff={diff:.4})",
                dfpt.q_results[iq].raw.frequencies_cm_inv[m],
                fd.q_results[iq].raw.frequencies_cm_inv[m]
            );
        }
    }
}

/// Stage 4 real-material diamond Si validation against frozen QE 7.6 `ph.x`
/// and BAANDI `#210` FD receipts (`docs/validation/phonon-dfpt-acceptance.md`).
///
/// Run in release mode with:
/// `BAANDI_SI_UPF=/path/to/Si.pz-vbc.UPF cargo test --release -p dft-engine --test phonon_dfpt stage4_diamond_si -- --ignored --nocapture`
#[test]
#[ignore]
fn stage4_diamond_si_gamma_and_nonzero_q() {
    let upf_path = std::env::var("BAANDI_SI_UPF")
        .expect("set BAANDI_SI_UPF to the local path of Si.pz-vbc.UPF");
    let upf_text = std::fs::read_to_string(&upf_path).expect("read Si.pz-vbc.UPF");
    let pp = dft_engine::input::parse_upf(&upf_text).expect("parse Si.pz-vbc.UPF");

    let a = 10.26;
    let cell = Cell::from_user_rows_bohr([
        [0.0, a / 2.0, a / 2.0],
        [a / 2.0, 0.0, a / 2.0],
        [a / 2.0, a / 2.0, 0.0],
    ])
    .unwrap();
    let atoms = [Atom::new("Si", [0.0; 3]), Atom::new("Si", [0.25; 3])];
    let potentials = [SpeciesPotential {
        label: "Si",
        potential: &pp,
    }];
    let k_points = dft_geometry::kpoints::monkhorst_pack([2, 2, 2], [0.0; 3]).unwrap();
    let opts = ScfOptions {
        cutoff_hartree: 8.0, // 16.0 Ry
        functional: Functional::LdaPz,
        gamma_real: GammaReal::Off,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        standard: Some(StandardProfile {
            threshold_ha: 5.0e-13,
        }),
        max_iterations: 150,
        ..ScfOptions::default()
    };
    let settings = DfptSettings {
        q_points: vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.25, 0.0, 0.0],
            [-0.25, 0.0, 0.0],
        ],
        scf_profile: tight_profile(),
        ground_state_eigen_tolerance_ha: 1.0e-11,
        scf_tolerance: 1.0e-10,
        sternheimer_tolerance_ha: 1.0e-11,
        asr: AsrMode::Simple,
        ..DfptSettings::default()
    };

    let res = run_dfpt_phonons(&cell, &atoms, &potentials, &opts, &k_points, &settings).unwrap();
    println!(
        "Diamond Si DFPT (16 Ry, 2x2x2): E_SCF = {:.10} Ha, grid = {:?}, gap = {:.6} Ha",
        res.scf_energy_ha, res.grid_dims, res.indirect_gap_ha
    );
    for qr in &res.q_results {
        println!(
            "  q={:?}: raw_herm={:.3e}, raw_asr={:?}, q_-q={:?}, raw_cm^-1={:?}, asr_cm^-1={:?}",
            qr.q_fractional,
            qr.raw_hermiticity_max_ha_bohr2,
            qr.raw_asr_residual_ha_bohr2,
            qr.q_minus_q_max_diff_ha_bohr2,
            qr.raw.frequencies_cm_inv,
            qr.asr.frequencies_cm_inv
        );
        assert!(qr.raw_hermiticity_max_ha_bohr2 < 1.0e-7);
    }
    // Check q / -q conjugation and Im(C_{0,3}) sign at ±0.5*L = (±0.25, 0, 0).
    let c_03_pos = res.q_results[3].raw_force_constants_ha_bohr2[0][3];
    let c_03_neg = res.q_results[4].raw_force_constants_ha_bohr2[0][3];
    println!(
        "  C[0][3](+0.25,0,0) = {:.8e} + {:.8e}i, C[0][3](-0.25,0,0) = {:.8e} + {:.8e}i",
        c_03_pos.re, c_03_pos.im, c_03_neg.re, c_03_neg.im
    );
    assert!(
        c_03_pos.im > 0.0,
        "expected positive Im(C_12,xx(+0.25,0,0)) matching C-type QE"
    );
    assert!(res.q_results[3].q_minus_q_max_diff_ha_bohr2.unwrap() < 1.0e-8);

    // Check pre-frozen Stage 4 gates against QE 7.6 ph.x receipt (docs/validation/phonon-dfpt-acceptance.md):
    // Gamma (0,0,0) post-ASR: [0 x3, 581.880 x3] cm^-1
    let gamma_asr = &res.q_results[0].asr.frequencies_cm_inv;
    for (m, &freq) in gamma_asr.iter().enumerate().take(3) {
        assert!(freq.abs() < 1e-3, "Gamma acoustic {m}: {freq}");
    }
    for (m, &freq) in gamma_asr.iter().enumerate().take(6).skip(3) {
        assert!(
            (freq - 581.880).abs() <= 2.0,
            "Diamond Si Gamma optical {m} = {freq:.3} cm^-1 vs QE 581.880 cm^-1"
        );
    }
    // L (0.5, 0, 0): [-59.948, -59.948, 355.264, 421.936, 470.513, 470.513] cm^-1 (verbatim imaginary TA!)
    let l_ref = [-59.948, -59.948, 355.264, 421.936, 470.513, 470.513];
    assert!(res.q_results[1].raw.is_imaginary[0] && res.q_results[1].raw.is_imaginary[1]);
    for (m, &target) in l_ref.iter().enumerate() {
        let got = res.q_results[1].raw.frequencies_cm_inv[m];
        assert!(
            (got - target).abs() <= 2.0,
            "Diamond Si L mode {m} = {got:.3} cm^-1 vs QE {target:.3} cm^-1"
        );
    }
    // X (0.5, 0.5, 0): [-179.955, -179.955, 356.047, 356.047, 411.240, 411.242] cm^-1 (verbatim imaginary TA!)
    let x_ref = [-179.955, -179.955, 356.047, 356.047, 411.240, 411.242];
    assert!(res.q_results[2].raw.is_imaginary[0] && res.q_results[2].raw.is_imaginary[1]);
    for (m, &target) in x_ref.iter().enumerate() {
        let got = res.q_results[2].raw.frequencies_cm_inv[m];
        assert!(
            (got - target).abs() <= 2.0,
            "Diamond Si X mode {m} = {got:.3} cm^-1 vs QE {target:.3} cm^-1"
        );
    }
    // ±0.5*L (±0.25, 0, 0): [116.107, 116.107, 278.833, 469.417, 533.442, 533.442] cm^-1
    let half_l_ref = [116.107, 116.107, 278.833, 469.417, 533.442, 533.442];
    for iq in [3, 4] {
        for (m, &target) in half_l_ref.iter().enumerate() {
            let got = res.q_results[iq].raw.frequencies_cm_inv[m];
            assert!(
                (got - target).abs() <= 2.0,
                "Diamond Si ±0.5*L (iq={iq}) mode {m} = {got:.3} cm^-1 vs QE {target:.3} cm^-1"
            );
        }
    }
}
