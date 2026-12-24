//! Engine-level integration tests for Transport T1 (`dft_engine::transport`):
//! - Fast debug tests: scope fail-closed guards (spin, k-path, reduced k-mesh,
//!   out-of-scope modifiers) and synthetic NC end-to-end velocity FD + CRTA.
//! - Ignored release test (`DFT_NC_DIR=/abs/pseudodojo/ex`): real bulk bcc Na
//!   converged SCF -> Hellmann-Feynman velocity vs central difference on the
//!   identical PW Miller set -> CRTA transport convergence.

use dft_engine::{
    Functional, ScfOptions, SpeciesPotential,
    refscf::{
        self,
        electronic::Policy,
        nscf::{BandOptions, BandSolver, NoStore, nscf_bands_with},
    },
    refstart::StartInput,
    transport::{MuReference, TransportOptions, TransportPointOutcome, transport},
};
use dft_geometry::{
    Atom, Cell,
    kpoints::{KPoint, monkhorst_pack, reduce_time_reversal},
};
use dft_physics::hamiltonian::Species;
use dft_response::velocity::velocity;
use dft_units::{Angstrom, Bohr, HARTREE_IN_EV};
use std::f64::consts::PI;

fn fmt_array(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{v:.16e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Synthetic 1-electron NC UPF (not a real element) with s and p nonlocal
/// projectors so the nonlocal commutator i[V_NL, r] contributes measurably.
fn synthetic_metal_nc_upf() -> dft_upf::Pseudopotential {
    let points = 401usize;
    let end = 10.0_f64;
    let r0 = 0.01_f64;
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    // Smooth local potential behaving as -Z/r (in Ry -> -2/r) at large r.
    let vloc: Vec<f64> = r.iter().map(|&rv| -2.0 / rv.hypot(1.2)).collect();
    let beta0: Vec<f64> = r.iter().map(|&rv| rv * (-rv * rv / 1.2).exp()).collect();
    let beta1: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-rv * rv / 1.5).exp())
        .collect();
    let dij = [0.6_f64, 0.0, 0.0, -0.5];
    let rhoatom: Vec<f64> = r
        .iter()
        .map(|&rv| {
            // Normalized 4*pi*r^2*n(r) integrating to z_valence = 1.
            let a = 1.5_f64;
            let norm = 4.0 / (a * a * a * PI.sqrt());
            norm * rv * rv * (-rv * rv / (a * a)).exp()
        })
        .collect();
    let text = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC metal test fixture.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="SLA PZ" z_valence="1" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0" l_local="-1" mesh_size="{points}" number_of_wfc="0" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="{end}" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="{end}" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="{end}" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>{}</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        fmt_array(&r),
        fmt_array(&rab),
        fmt_array(&vloc),
        fmt_array(&beta0),
        fmt_array(&beta1),
        fmt_array(&dij),
        fmt_array(&rhoatom),
    );
    dft_upf::parse_upf(&text).unwrap()
}

fn make_start<'a>(
    cell: &'a Cell,
    atoms: &'a [Atom],
    potentials: &'a [SpeciesPotential<'a>],
    options: &'a ScfOptions,
) -> StartInput<'a> {
    StartInput {
        cell,
        atoms,
        potentials,
        options,
    }
}

/// Hellmann-Feynman central-difference check on a fixed converged density and
/// identical PW Miller set. Returns `(best_rel_err_full, best_rel_err_richardson, best_rel_err_local_only, nonlocal_share, checked_bands)`.
#[allow(clippy::too_many_arguments)]
fn check_velocity_fd_same_miller(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    density: &dft_physics::data::Array3<f64>,
    ks: &[[f64; 3]],
    bands: usize,
    steps: &[f64],
    separation_ha: f64,
) -> (f64, f64, f64, f64, usize) {
    let volume = cell.volume_bohr3();
    let a = cell.lattice_columns_bohr();
    let positions: Vec<Vec<[f64; 3]>> = potentials
        .iter()
        .map(|p| {
            atoms
                .iter()
                .filter(|at| at.species == p.label)
                .map(|at| cell.fractional_to_cartesian_bohr(at.fractional_position))
                .collect()
        })
        .collect();
    let species: Vec<Species<'_>> = potentials
        .iter()
        .zip(&positions)
        .filter(|(_, r)| !r.is_empty())
        .map(|(p, r)| Species {
            potential: p.potential,
            positions_bohr: r,
        })
        .collect();

    let mut err_full = vec![0.0_f64; steps.len()];
    let mut err_rich = vec![0.0_f64; steps.len().saturating_sub(1)];
    let mut err_local = vec![0.0_f64; steps.len()];
    let mut nonlocal_share = 0.0_f64;
    let mut checked = 0usize;

    for &k in ks {
        let mut pts = vec![k];
        for row in &a {
            for &h in steps {
                for s in [h, -h] {
                    pts.push(std::array::from_fn(|j| k[j] + s * row[j] / (2.0 * PI)));
                }
            }
        }
        let w = 1.0 / pts.len() as f64;
        let kpts: Vec<KPoint> = pts
            .into_iter()
            .map(|fractional| KPoint {
                fractional,
                weight: w,
            })
            .collect();
        let res = nscf_bands_with(
            make_start(cell, atoms, potentials, options),
            std::slice::from_ref(density),
            &kpts,
            BandOptions::new(bands, 1e-11, BandSolver::Davidson),
            &refscf::metric::Serial,
            &mut NoStore,
        )
        .unwrap();
        let miller = |i: usize| -> Vec<[i32; 3]> {
            res.bases[i].vectors().iter().map(|g| g.miller).collect()
        };
        let ref_miller = miller(0);
        for i in 1..kpts.len() {
            assert_eq!(
                miller(i),
                ref_miller,
                "PW Miller set changed at k={k:?} shifted index {i}"
            );
        }
        let basis = &res.bases[0];
        let b0 = &res.channels[0][0];
        let momenta: Vec<[f64; 3]> = basis.momenta().iter().map(|g| g.cartesian).collect();
        let grad = dft_physics::stress::projector_k_gradient(basis, volume, &species).unwrap();
        let p_full = velocity(&momenta, Some(&grad), &b0.eigenvectors, &b0.eigenvectors).unwrap();
        let p_local = velocity(&momenta, None, &b0.eigenvectors, &b0.eigenvectors).unwrap();

        let e0 = &b0.eigenvalues;
        let nondeg: Vec<usize> = (0..bands)
            .filter(|&n| {
                let lo = n == 0 || e0[n] - e0[n - 1] > separation_ha;
                let hi = n + 1 == bands || e0[n + 1] - e0[n] > separation_ha;
                lo && hi
            })
            .collect();
        checked += nondeg.len();
        let mut scale = 1e-12_f64;
        let mut nl_scale = 0.0_f64;
        for &n in &nondeg {
            for axis in 0..3 {
                let vf = p_full[axis][(n, n)].re;
                let vl = p_local[axis][(n, n)].re;
                scale = scale.max(vf.abs());
                nl_scale = nl_scale.max((vf - vl).abs());
            }
        }
        nonlocal_share = nonlocal_share.max(nl_scale / scale);

        let per_axis = 2 * steps.len();
        for axis in 0..3 {
            let mut prev_fd: Vec<f64> = Vec::new();
            for (s_idx, &h) in steps.iter().enumerate() {
                let idx_p = 1 + axis * per_axis + 2 * s_idx;
                let idx_m = idx_p + 1;
                let ep = &res.channels[0][idx_p].eigenvalues;
                let em = &res.channels[0][idx_m].eigenvalues;
                let mut cur_fd = Vec::with_capacity(nondeg.len());
                for (ni, &n) in nondeg.iter().enumerate() {
                    let fd = (ep[n] - em[n]) / (2.0 * h);
                    cur_fd.push(fd);
                    let vf = p_full[axis][(n, n)].re;
                    let vl = p_local[axis][(n, n)].re;
                    err_full[s_idx] = err_full[s_idx].max((fd - vf).abs() / scale);
                    err_local[s_idx] = err_local[s_idx].max((fd - vl).abs() / scale);
                    if s_idx > 0 {
                        // Consecutive steps are (h, h/2) -> Richardson (4 D(h/2) - D(h)) / 3.
                        let rich = (4.0 * fd - prev_fd[ni]) / 3.0;
                        err_rich[s_idx - 1] = err_rich[s_idx - 1].max((rich - vf).abs() / scale);
                    }
                }
                prev_fd = cur_fd;
            }
        }
    }
    let best_full = err_full.iter().copied().fold(f64::INFINITY, f64::min);
    let best_rich = err_rich.iter().copied().fold(f64::INFINITY, f64::min);
    let best_local = err_local.iter().copied().fold(f64::INFINITY, f64::min);
    (best_full, best_rich, best_local, nonlocal_share, checked)
}

#[test]
fn synthetic_nc_metal_velocity_fd_transport_and_scope_guards() {
    let pp = synthetic_metal_nc_upf();
    // Simple cubic metallic cell with 1 atom (z_valence = 1 -> half-filled s band).
    let cell =
        Cell::from_user_rows_bohr([[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 6.0]]).unwrap();
    let atoms = vec![Atom::new("Xx", [0.0, 0.0, 0.0])];
    let potentials = vec![SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let mut options = ScfOptions {
        cutoff_hartree: 4.0,
        bands: Some(6),
        eigen_tolerance: 1e-8,
        functional: Functional::LdaPz,
        allow_functional_override: false,
        ..ScfOptions::default()
    };
    options.threads = 1;

    // Converge a quick Fermi-Dirac SCF on 2x2x2 shifted mesh.
    let scf_mesh =
        reduce_time_reversal(&monkhorst_pack([2, 2, 2], [0.5, 0.5, 0.5]).unwrap()).unwrap();
    let profile = refscf::profile::Profile::from_standard_ha(1e-10).unwrap();
    let mut req = refscf::api::Request::new(profile, scf_mesh);
    req.policy = Some(Policy::FermiDirac {
        theta_ha: 0.01,
        band_cap: 8,
    });
    let scf = refscf::api::solve(make_start(&cell, &atoms, &potentials, &options), req).unwrap();
    let refscf::api::Run::Electronic(el) = scf.run else {
        panic!("expected Electronic SCF run");
    };
    assert!(el.converged);
    let density = &el.density[0];

    // 1. Velocity vs central difference on identical PW Miller set.
    let (best_full, best_rich, best_local, nl_share, checked) = check_velocity_fd_same_miller(
        &cell,
        &atoms,
        &potentials,
        &options,
        density,
        &[[0.17, -0.23, 0.11]],
        6,
        &[8e-4, 4e-4, 2e-4, 1e-4, 5e-5],
        5e-3,
    );
    println!(
        "synthetic NC velocity FD: checked={checked} bands, nl_share={nl_share:.3e}, \
         best_full={best_full:.3e}, best_rich={best_rich:.3e}, best_local={best_local:.3e}"
    );
    assert!(checked >= 1);
    assert!(nl_share > 1e-3, "nonlocal velocity must be non-trivial");
    assert!(best_full < 1e-5, "full velocity vs FD: {best_full:e}");
    assert!(
        best_rich < 1e-9,
        "full velocity vs Richardson FD: {best_rich:e}"
    );
    assert!(
        best_local > 100.0 * best_full,
        "omitting nonlocal velocity must degrade FD agreement"
    );

    // 2. End-to-end transport on uniform full-BZ meshes:
    //    (a) Verify `TransportOptions::default()` uses qualified `TricubicHermite` (subdivisions = 12)
    //        rather than diagnostic `Direct`.
    assert_eq!(
        TransportOptions::default().quadrature,
        dft_response::transport::TransportQuadrature::TricubicHermite {
            subdivisions: dft_response::transport::DEFAULT_TRICUBIC_SUBDIVISIONS,
        }
    );
    //    (b) On 4x4x4 shifted cubic direct mesh with 1 electron, shells (1/8,1/8,1/8)[8] +
    //        (1/8,1/8,3/8)[24] = 32/64 k-points close an accidental ~72 kBT discrete k-mesh gap,
    //        so explicit diagnostic direct automatic mu_reference="fermi" must fail-closed as an
    //        unresolved plateau rather than returning an arbitrary midpoint; whereas tricubic_hermite
    //        on the same 4x4x4 mesh resolves the continuous metallic Fermi surface cleanly.
    let mesh_4 = monkhorst_pack([4, 4, 4], [0.5, 0.5, 0.5]).unwrap();
    let opts_4_direct = TransportOptions {
        bands: Some(6),
        solver: BandSolver::Dense,
        eigen_tolerance_ha: 1e-10,
        expected_k_mesh: Some([4, 4, 4]),
        expected_k_shift: Some([0.5, 0.5, 0.5]),
        temperatures_k: vec![300.0],
        mu_offsets_ev: vec![0.0],
        mu_reference: MuReference::Fermi,
        quadrature: dft_response::transport::TransportQuadrature::Direct,
        ..TransportOptions::default()
    };
    let plateau_err = transport(
        make_start(&cell, &atoms, &potentials, &options),
        std::slice::from_ref(density),
        &mesh_4,
        opts_4_direct.clone(),
    )
    .expect_err("accidental 32/64 shell-closure gap in 4^3 direct must reject automatic fermi");
    let plateau_msg = plateau_err.to_string();
    assert!(
        plateau_msg.contains("unresolved automatic Fermi level")
            && plateau_msg.contains("vbm")
            && plateau_msg.contains("absolute"),
        "unexpected 4^3 direct plateau error: {plateau_msg}"
    );

    let opts_4_hermite = TransportOptions {
        quadrature: dft_response::transport::TransportQuadrature::TricubicHermite {
            subdivisions: 4,
        },
        ..opts_4_direct
    };
    let tr_h = transport(
        make_start(&cell, &atoms, &potentials, &options),
        std::slice::from_ref(density),
        &mesh_4,
        opts_4_hermite,
    )
    .unwrap();
    assert_eq!(tr_h.k_mesh, [4, 4, 4]);
    assert_eq!(tr_h.k_points, 64);
    assert!(tr_h.max_residual_ha <= 1e-10);
    match &tr_h.points[0].outcome {
        TransportPointOutcome::Ok(t) => {
            let sxx = t.sigma_over_tau_s_per_m_s[0][0];
            assert!(sxx > 0.0);
            for a in 0..3 {
                assert!(
                    ((t.sigma_over_tau_s_per_m_s[a][a] - sxx) / sxx).abs() < 1e-8,
                    "hermite anisotropy on axis {a}: {} vs {sxx}",
                    t.sigma_over_tau_s_per_m_s[a][a]
                );
                assert!(t.kappa_e_over_tau_w_per_m_k_s[a][a] > 0.0);
            }
            assert!(t.l0_solve_rel_residual < 1e-13);
        }
        other => panic!("expected Ok outcome on synthetic 4^3 hermite metal, got {other:?}"),
    }

    //    (c) On 3x3x3 shifted mesh (27 k-points -> 13.5 occupied, no accidental shell closure),
    //        both default tricubic_hermite and explicit diagnostic direct resolve uniquely and pass
    //        isotropy/positivity.
    let full_mesh = monkhorst_pack([3, 3, 3], [0.5, 0.5, 0.5]).unwrap();
    let opts = TransportOptions {
        bands: Some(6),
        solver: BandSolver::Dense,
        eigen_tolerance_ha: 1e-10,
        expected_k_mesh: Some([3, 3, 3]),
        expected_k_shift: Some([0.5, 0.5, 0.5]),
        temperatures_k: vec![300.0],
        mu_offsets_ev: vec![0.0],
        mu_reference: MuReference::Fermi,
        quadrature: dft_response::transport::TransportQuadrature::Direct,
        ..TransportOptions::default()
    };
    let tr = transport(
        make_start(&cell, &atoms, &potentials, &options),
        std::slice::from_ref(density),
        &full_mesh,
        opts.clone(),
    )
    .unwrap();
    assert_eq!(tr.k_mesh, [3, 3, 3]);
    assert_eq!(tr.k_points, 27);
    assert!(tr.max_residual_ha <= 1e-10);
    assert_eq!(tr.points.len(), 1);
    match &tr.points[0].outcome {
        TransportPointOutcome::Ok(t) => {
            // Cubic isotropy and positivity (within SCF density convergence precision).
            let sxx = t.sigma_over_tau_s_per_m_s[0][0];
            assert!(sxx > 0.0);
            println!(
                "synthetic 4^3 sigma/tau tensor = {:?}",
                t.sigma_over_tau_s_per_m_s
            );
            for a in 0..3 {
                assert!(
                    ((t.sigma_over_tau_s_per_m_s[a][a] - sxx) / sxx).abs() < 1e-8,
                    "anisotropy on axis {a}: {} vs {sxx}",
                    t.sigma_over_tau_s_per_m_s[a][a]
                );
                assert!(t.kappa_e_over_tau_w_per_m_k_s[a][a] > 0.0);
            }
            assert!(t.l0_solve_rel_residual < 1e-13);
            println!(
                "synthetic 4^3 CRTA: Ef={:.4} eV, sigma/tau={sxx:.4e} S/(m*s), S={:.3} uV/K, kappa/tau={:.4e} W/(m*K*s)",
                tr.points[0].reference_energy_ev,
                t.seebeck_v_per_k[0][0] * 1e6,
                t.kappa_e_over_tau_w_per_m_k_s[0][0]
            );
        }
        other => panic!("expected Ok outcome on synthetic metal, got {other:?}"),
    }

    // 3. Scope guard: reject spin-polarized (2-channel) density.
    let two_ch = vec![density.clone(), density.clone()];
    assert!(
        transport(
            make_start(&cell, &atoms, &potentials, &options),
            &two_ch,
            &full_mesh,
            opts.clone(),
        )
        .is_err()
    );

    // 4. Scope guard: reject time-reversal-reduced mesh.
    let reduced = reduce_time_reversal(&full_mesh).unwrap();
    let opts_any = TransportOptions {
        expected_k_mesh: None,
        expected_k_shift: None,
        ..opts.clone()
    };
    assert!(
        transport(
            make_start(&cell, &atoms, &potentials, &options),
            std::slice::from_ref(density),
            &reduced,
            opts_any.clone(),
        )
        .is_err()
    );

    // 5. Scope guard: reject band-plot k-path.
    let kpath = vec![
        KPoint {
            fractional: [0.0, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.1, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.2, 0.0, 0.0],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.3, 0.0, 0.0],
            weight: 0.25,
        },
    ];
    assert!(
        transport(
            make_start(&cell, &atoms, &potentials, &options),
            std::slice::from_ref(density),
            &kpath,
            opts_any.clone(),
        )
        .is_err()
    );

    // 7. Reject unverified radial integration rules (both non-default local_mesh and radial_even_rule).
    let mut non_default_local = options.clone();
    non_default_local.local_mesh = dft_engine::LocalMesh::QeLike;
    let err_local = transport(
        make_start(&cell, &atoms, &potentials, &non_default_local),
        std::slice::from_ref(density),
        &full_mesh,
        opts_any.clone(),
    )
    .expect_err("non-default local_mesh must be rejected");
    assert!(
        err_local.to_string().contains("local_mesh"),
        "unexpected error: {err_local}"
    );

    let mut non_default_radial = options.clone();
    non_default_radial.radial_even_rule = dft_engine::RadialEvenRule::SimpsonQuadraticEnd;
    let err_rad = transport(
        make_start(&cell, &atoms, &potentials, &non_default_radial),
        std::slice::from_ref(density),
        &full_mesh,
        opts_any,
    )
    .expect_err("non-default radial_even_rule must be rejected");
    assert!(
        err_rad.to_string().contains("radial_even_rule"),
        "unexpected error: {err_rad}"
    );
}

#[test]
#[ignore = "external PseudoDojo PBE Na.upf; run with DFT_NC_DIR=/abs/pseudodojo/ex cargo test --release -p dft-engine --test transport bulk_na -- --ignored --nocapture"]
fn bulk_na_velocity_fd_and_transport_convergence() {
    let dir = std::path::PathBuf::from(
        std::env::var_os("DFT_NC_DIR").expect("set DFT_NC_DIR=/abs/pseudodojo/ex"),
    );
    let na_path = dir.join("Na.upf");
    let pp = dft_upf::parse_upf(&std::fs::read_to_string(&na_path).unwrap()).unwrap();

    // Bulk bcc Na primitive cell (a = 4.225 Angstrom).
    let a_ang = 4.225_f64;
    let half_bohr = Bohr::from(Angstrom(0.5 * a_ang)).0;
    let cell = Cell::from_user_rows_bohr([
        [-half_bohr, half_bohr, half_bohr],
        [half_bohr, -half_bohr, half_bohr],
        [half_bohr, half_bohr, -half_bohr],
    ])
    .unwrap();
    let atoms = vec![Atom::new("Na", [0.0, 0.0, 0.0])];
    let potentials = vec![SpeciesPotential {
        label: "Na",
        potential: &pp,
    }];
    let options = ScfOptions {
        cutoff_hartree: 30.0,
        bands: Some(12),
        eigen_tolerance: 1e-10,
        functional: Functional::Pbe,
        allow_functional_override: false,
        threads: 4,
        ..ScfOptions::default()
    };

    // Converge bcc Na SCF on 8x8x8 shifted reduced mesh with Fermi-Dirac smearing (0.1 eV).
    let scf_kpts =
        reduce_time_reversal(&monkhorst_pack([8, 8, 8], [0.5, 0.5, 0.5]).unwrap()).unwrap();
    let profile = refscf::profile::Profile::from_standard_ha(1e-10).unwrap();
    let mut req = refscf::api::Request::new(profile, scf_kpts);
    req.policy = Some(Policy::FermiDirac {
        theta_ha: 0.1 / HARTREE_IN_EV,
        band_cap: 12,
    });
    let scf = refscf::api::solve(make_start(&cell, &atoms, &potentials, &options), req).unwrap();
    let refscf::api::Run::Electronic(el) = scf.run else {
        panic!("expected Electronic SCF run for metallic Na");
    };
    assert!(el.converged, "bulk Na SCF did not converge");
    println!(
        "bulk bcc Na SCF converged: E_tot={:.10} Ha, iters={}",
        el.energy.total_hartree(),
        el.history.len()
    );
    let density = &el.density[0];

    // 1. Velocity vs central difference on identical PW Miller set for non-degenerate Na bands.
    let (best_full, best_rich, best_local, nl_share, checked) = check_velocity_fd_same_miller(
        &cell,
        &atoms,
        &potentials,
        &options,
        density,
        &[[0.19, 0.07, -0.13], [0.29, -0.11, 0.23]],
        10,
        &[1e-4, 5e-5, 2.5e-5],
        5e-3,
    );
    println!(
        "bulk Na velocity FD (fixed converged H, identical PW Miller set): checked={checked}, \
         nl_share={nl_share:.3e}, best_full={best_full:.3e}, best_rich={best_rich:.3e}, best_local={best_local:.3e}"
    );
    assert!(checked >= 4);
    assert!(best_full < 1e-5, "bulk Na velocity vs FD: {best_full:e}");
    assert!(
        best_rich < 1e-8,
        "bulk Na velocity vs Richardson FD: {best_rich:e}"
    );
    assert!(
        best_local > 5.0 * best_full,
        "nonlocal commutator must measurably improve Na velocity"
    );

    // 2. Dense uniform full-BZ k-mesh convergence scan at 300 K (Davidson, certified <= 1e-10 Ha).
    for n in [8usize, 12, 16] {
        let full = monkhorst_pack([n, n, n], [0.0, 0.0, 0.0]).unwrap();
        let opts = TransportOptions {
            bands: Some(10),
            solver: BandSolver::Davidson,
            eigen_tolerance_ha: 1e-10,
            expected_k_mesh: Some([n, n, n]),
            expected_k_shift: Some([0.0, 0.0, 0.0]),
            temperatures_k: vec![300.0],
            mu_offsets_ev: vec![0.0],
            mu_reference: MuReference::Fermi,
            ..TransportOptions::default()
        };
        let tr = transport(
            make_start(&cell, &atoms, &potentials, &options),
            std::slice::from_ref(density),
            &full,
            opts,
        )
        .unwrap();
        match &tr.points[0].outcome {
            TransportPointOutcome::Ok(t) => {
                println!(
                    "bulk Na {n}x{n}x{n} (300 K, Ef={:.6} eV, max_res={:.2e} Ha): \
                     sigma/tau={:.6e} S/(m*s), S={:.4} uV/K, kappa_e/tau={:.6e} W/(m*K*s)",
                    tr.points[0].reference_energy_ev,
                    tr.max_residual_ha,
                    t.sigma_over_tau_s_per_m_s[0][0],
                    t.seebeck_v_per_k[0][0] * 1e6,
                    t.kappa_e_over_tau_w_per_m_k_s[0][0]
                );
            }
            other => panic!("bulk Na {n}^3 unexpected outcome: {other:?}"),
        }
    }
}
