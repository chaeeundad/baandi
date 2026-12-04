//! S4c PW+AO symmetry integration tests (`symmetry.mode = "auto"`):
//! - Full-BZ (`symmetry = None`) vs IBZ (`symmetry = Some(Prepared)`) invariance for
//!   total energy, every energy term, real-space density, and every analytic force term
//!   (`ewald`, `local`, `nonlocal`, `core`, `pulay`) under PBE + NLCC.
//! - Fermi-Dirac smearing IBZ invariance and central finite-difference force verification
//!   along a symmetry-preserving distortion.
//! - Simulated 2-rank MPI parity with serial execution under IBZ symmetry.
//! - Fail-closed rejection of incompatible explicit FFT grids and `crystal_density_group` forces.

use dft_engine::{
    ElectronicState, ForceResult, ForceState, Functional, Mixing, ScfOptions, SpeciesPotential,
    StandardProfile, Verification,
    refscf::{
        api::{self, Derivatives, Request},
        electronic::Policy,
        profile::Profile,
        symmetry,
    },
    refstart::StartInput,
};
use dft_geometry::{
    Atom, Cell,
    kpoints::{self, KPoint},
};
use dft_physics::{
    data::erf,
    mixed_basis::{AoEnrichmentMode, MixedBasisConfig},
};
use dft_upf::{Pseudopotential, parse_upf};
use std::f64::consts::PI;

fn fmt_arr(v: &[f64]) -> String {
    v.iter()
        .map(|x| format!("{x:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Synthetic norm-conserving PBE pseudopotential with NLCC (`PP_NLCC`) and `PP_PSWFC` (s + p).
fn synthetic_pbe_nlcc_pswfc_upf() -> Pseudopotential {
    let points = 161usize;
    let z = 2.0;
    let rc = 0.75;
    let end = 12.0;
    let r0 = 0.02;
    let dx = (1.0_f64 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|rv| dx * (rv + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&rv| {
            if rv == 0.0 {
                -4.0 * z / (rc * PI.sqrt())
            } else {
                -2.0 * z * erf(rv / rc) / rv
            }
        })
        .collect();
    let beta_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.4 * rv * rv).exp()).collect();
    let beta_p: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-1.1 * rv * rv).exp())
        .collect();
    let chi_s: Vec<f64> = r.iter().map(|&rv| rv * (-1.2 * rv * rv).exp()).collect();
    let chi_p: Vec<f64> = r
        .iter()
        .map(|&rv| rv * rv * (-0.9 * rv * rv).exp())
        .collect();
    // Smooth positive atomic charge density and core density (NLCC) for testing atomic start + core forces.
    let rhoatom: Vec<f64> = r
        .iter()
        .map(|&rv| 4.0 * PI * rv * rv * 0.25 * (-1.1 * rv * rv).exp())
        .collect();
    let nlcc: Vec<f64> = r.iter().map(|&rv| 0.08 * (-1.6 * rv * rv).exp()).collect();
    let xml = format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC S4C SYMMETRY TEST ONLY</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="He"
pseudo_type="NC" relativistic="scalar" is_ultrasoft="F" is_paw="F" is_coulomb="F"
has_so="F" has_wfc="F" has_gipaw="F" core_correction="T" functional="PBE"
z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="0"
l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="2" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH>
<PP_NLCC>{}</PP_NLCC>
<PP_LOCAL>{}</PP_LOCAL>
<PP_NONLOCAL>
<PP_BETA.1 index="1" angular_momentum="0" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.1>
<PP_BETA.2 index="2" angular_momentum="1" cutoff_radius="12" cutoff_radius_index="{points}">{}</PP_BETA.2>
<PP_DIJ>1.8 0.0 0.0 2.4</PP_DIJ>
</PP_NONLOCAL>
<PP_RHOATOM>{}</PP_RHOATOM>
<PP_PSWFC>
<PP_CHI.1 l="0" label="1s" occupation="2">{}</PP_CHI.1>
<PP_CHI.2 l="1" label="2p" occupation="0">{}</PP_CHI.2>
</PP_PSWFC>
</UPF>"#,
        fmt_arr(&r),
        fmt_arr(&rab),
        fmt_arr(&nlcc),
        fmt_arr(&local),
        fmt_arr(&beta_s),
        fmt_arr(&beta_p),
        fmt_arr(&rhoatom),
        fmt_arr(&chi_s),
        fmt_arr(&chi_p),
    );
    parse_upf(&xml).unwrap()
}

/// Symmetric 2-atom cubic crystal with atoms at `[u, u, u]` and `[1-u, 1-u, 1-u]`:
/// retains inversion + 3-fold `[111]` + mirror symmetries (12 space-group ops),
/// while having large non-zero forces along `[111]` for `u != 0.25`.
fn symmetric_dimer_cell(u: f64) -> (Cell, Vec<Atom>) {
    let a = 6.5;
    let cell = Cell::from_user_rows_bohr([[a, 0.0, 0.0], [0.0, a, 0.0], [0.0, 0.0, a]]).unwrap();
    let atoms = vec![
        Atom::new("He", [u, u, u]),
        Atom::new("He", [1.0 - u, 1.0 - u, 1.0 - u]),
    ];
    (cell, atoms)
}

fn mp_2x2x2_shifted() -> Vec<KPoint> {
    kpoints::monkhorst_pack([2, 2, 2], [0.5, 0.5, 0.5]).unwrap()
}

fn make_mb_options(
    ecut_pw_ha: f64,
    ecut_aug_ha: f64,
    nbands: usize,
    thresh_ha: f64,
    grid_override: Option<[usize; 3]>,
    enrichment: AoEnrichmentMode,
) -> ScfOptions {
    let mut cfg = MixedBasisConfig::new(ecut_aug_ha);
    cfg.enrichment = enrichment;
    cfg.dense_solver_max_dim = 768;
    ScfOptions {
        functional: Functional::Pbe,
        cutoff_hartree: ecut_pw_ha,
        grid_override,
        bands: Some(nbands),
        max_iterations: 80,
        energy_tolerance: thresh_ha,
        density_tolerance: (thresh_ha * 100.0).min(1e-9),
        eigen_tolerance: (thresh_ha * 10.0).min(1e-10),
        standard: Some(StandardProfile {
            threshold_ha: thresh_ha,
        }),
        verification: Verification::FixedPoint,
        mixing: Mixing::Pulay {
            beta: 0.4,
            history: 8,
        },
        mixed_basis: Some(Box::new(cfg)),
        ..ScfOptions::default()
    }
}

fn scf_profile(thresh_ha: f64) -> Profile {
    let mut p = Profile::from_standard_ha(thresh_ha).unwrap();
    p.beta = 0.4;
    p.history = 8;
    p
}

fn max_force_diff(a: &[[f64; 3]], b: &[[f64; 3]]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .flat_map(|(fa, fb)| (0..3).map(move |c| (fa[c] - fb[c]).abs()))
        .fold(0.0_f64, f64::max)
}

fn run_fixed_with_forces(
    cell: &Cell,
    atoms: &[Atom],
    pp: &Pseudopotential,
    opts: &ScfOptions,
    full_k: &[KPoint],
    use_symmetry: bool,
    thresh_ha: f64,
) -> (Box<dft_engine::refscf::driver::Run>, ForceResult) {
    let species = vec![SpeciesPotential {
        label: "He",
        potential: pp,
    }];
    let input = StartInput {
        cell,
        atoms,
        potentials: &species,
        options: opts,
    };
    let (points, prepared) = if use_symmetry {
        let p =
            symmetry::Prepared::new_for_grid(cell, atoms, full_k, 1e-6, true, opts.grid_override)
                .unwrap();
        let pts = p.points().to_vec();
        (pts, Some(p))
    } else {
        (full_k.to_vec(), None)
    };
    let mut req = Request::new(scf_profile(thresh_ha), points);
    req.symmetry = prepared;
    req.derivatives = Derivatives {
        forces: true,
        stress: false,
        deferred: false,
        pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
    };
    let delivery = api::solve(input, req).unwrap();
    let run = delivery.run.into_scalar().unwrap();
    let forces = delivery.derivatives.forces.unwrap();
    (Box::new(run), forces)
}

#[test]
fn mixed_basis_symmetry_ibz_matches_full_bz_energy_density_and_forces() {
    let pp = synthetic_pbe_nlcc_pswfc_upf();
    // u = 0.21 gives off-equilibrium dimer spacing along [111] with strong forces and Pulay term.
    let (cell, atoms) = symmetric_dimer_cell(0.21);
    let full_k = mp_2x2x2_shifted();
    assert_eq!(full_k.len(), 8);

    let thresh = 1e-12;
    let opts_full = make_mb_options(2.0, 4.5, 5, thresh, None, AoEnrichmentMode::Pswfc);
    let (run_full, f_full) =
        run_fixed_with_forces(&cell, &atoms, &pp, &opts_full, &full_k, false, thresh);
    assert!(run_full.outcome.converged);
    assert!(run_full.symmetry.is_none());

    // Run with automatic symmetry-compatible grid (grid_override = None) AND confirm identical grid/physics.
    let opts_sym = make_mb_options(2.0, 4.5, 5, thresh, None, AoEnrichmentMode::Pswfc);
    let (run_sym, f_sym) =
        run_fixed_with_forces(&cell, &atoms, &pp, &opts_sym, &full_k, true, thresh);
    assert!(run_sym.outcome.converged);

    let sym_rep = run_sym
        .symmetry
        .as_ref()
        .expect("symmetry report must be populated for mixed_basis symmetry run");
    assert!(
        sym_rep.group_order >= 6,
        "expected >= 6 symmetry operations, got {}",
        sym_rep.group_order
    );
    assert!(
        sym_rep.irreducible_k_count < full_k.len(),
        "expected real IBZ reduction: {} vs {}",
        sym_rep.irreducible_k_count,
        full_k.len()
    );
    assert!(!sym_rep.maps.is_empty());
    assert!(
        sym_rep.maps.iter().any(|m| m.verification),
        "symmetry report must record verification map"
    );
    for m in &sym_rep.maps {
        assert!(
            m.post_projection_invariance_norm < 1e-11,
            "post-projection invariance norm too large: {:.3e}",
            m.post_projection_invariance_norm
        );
    }

    let r_full = &run_full.outcome.result;
    let r_sym = &run_sym.outcome.result;
    let e_diff = (r_sym.energy.total_hartree() - r_full.energy.total_hartree()).abs();
    assert!(
        e_diff < 1e-10,
        "IBZ ({:.12}) vs full-BZ ({:.12}) energy mismatch: {e_diff:.3e} Ha",
        r_sym.energy.total_hartree(),
        r_full.energy.total_hartree()
    );

    // Every energy component must match full-BZ.
    for (name, a, b) in [
        ("kinetic", r_sym.energy.kinetic, r_full.energy.kinetic),
        ("local", r_sym.energy.local, r_full.energy.local),
        ("nonlocal", r_sym.energy.nonlocal, r_full.energy.nonlocal),
        ("hartree", r_sym.energy.hartree, r_full.energy.hartree),
        ("xc", r_sym.energy.xc, r_full.energy.xc),
        ("ewald", r_sym.energy.ewald, r_full.energy.ewald),
    ] {
        assert!(
            (a - b).abs() < 1e-9,
            "energy term {name} mismatch: sym={a:.12}, full={b:.12}, diff={:.3e}",
            (a - b).abs()
        );
    }

    // Real-space density match (same automatic grid on cubic cell).
    assert_eq!(r_sym.density.shape(), r_full.density.shape());
    let max_rho_diff = r_sym
        .density
        .iter()
        .zip(&r_full.density)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_rho_diff < 1e-8,
        "IBZ vs full-BZ density max diff too large: {max_rho_diff:.3e}"
    );

    // Total and per-term force invariance (including Pulay!).
    let max_f = f_full.maximum_absolute_component;
    let pulay_full = f_full.pulay.as_ref().expect("pulay forces present");
    let pulay_sym = f_sym.pulay.as_ref().expect("pulay forces present");
    let max_pulay = pulay_full
        .iter()
        .flat_map(|v| v.iter().map(|x| x.abs()))
        .fold(0.0_f64, f64::max);
    assert!(
        max_f > 1e-3,
        "test must exercise non-trivial total forces, got {max_f:.3e}"
    );
    assert!(
        max_pulay > 1e-5,
        "test must exercise non-trivial Pulay forces, got {max_pulay:.3e}"
    );
    eprintln!(
        "S4c IBZ({} k, {} ops) vs full({} k): |dE|={e_diff:.3e} Ha, max|drho|={max_rho_diff:.3e}, max|F|={max_f:.3e}, max|F_pulay|={max_pulay:.3e}, |dF_tot|={:.3e}, |dF_pulay|={:.3e}",
        sym_rep.irreducible_k_count,
        sym_rep.group_order,
        full_k.len(),
        max_force_diff(&f_sym.values, &f_full.values),
        max_force_diff(pulay_sym, pulay_full),
    );

    for (name, a, b) in [
        ("total", &f_sym.values, &f_full.values),
        ("ewald", &f_sym.ewald, &f_full.ewald),
        ("local", &f_sym.local, &f_full.local),
        ("nonlocal", &f_sym.nonlocal, &f_full.nonlocal),
        ("core", &f_sym.core, &f_full.core),
        ("pulay", pulay_sym, pulay_full),
    ] {
        let diff = max_force_diff(a, b);
        assert!(
            diff < 1e-7,
            "force term {name} IBZ vs full-BZ mismatch: {diff:.3e} Ha/Bohr\nsym={a:?}\nfull={b:?}"
        );
    }
    assert!(
        f_sym.timings.iter().any(|(n, _)| *n == "symmetrize"),
        "expected symmetrize timing entry on mixed_basis forces"
    );
}

#[test]
fn mixed_basis_symmetry_fermi_dirac_and_finite_difference_forces() {
    let pp = synthetic_pbe_nlcc_pswfc_upf();
    let u0 = 0.21;
    let (cell, atoms) = symmetric_dimer_cell(u0);
    let full_k = mp_2x2x2_shifted();
    let thresh = 1e-11;
    let species = vec![SpeciesPotential {
        label: "He",
        potential: &pp,
    }];

    // 1. Fermi-Dirac IBZ vs full-BZ invariance.
    let run_fd = |use_sym: bool, atoms_cur: &[Atom]| {
        let opts = make_mb_options(2.0, 4.5, 6, thresh, None, AoEnrichmentMode::Pswfc);
        let input = StartInput {
            cell: &cell,
            atoms: atoms_cur,
            potentials: &species,
            options: &opts,
        };
        let (points, prepared) = if use_sym {
            let p = symmetry::Prepared::new(&cell, atoms_cur, &full_k, 1e-6, true).unwrap();
            let pts = p.points().to_vec();
            (pts, Some(p))
        } else {
            (full_k.clone(), None)
        };
        let mut req = Request::new(scf_profile(thresh), points);
        req.symmetry = prepared;
        req.policy = Some(Policy::FermiDirac {
            theta_ha: 0.02,
            band_cap: 8,
        });
        req.derivatives = Derivatives {
            forces: true,
            stress: false,
            deferred: false,
            pulay_assessment: dft_engine::stress::PulayAssessmentMode::Off,
        };
        let delivery = api::solve(input, req).unwrap();
        let el = delivery.run.into_electronic().unwrap();
        let forces = delivery.derivatives.forces.unwrap();
        (el, forces)
    };

    let (fd_full, f_fd_full) = run_fd(false, &atoms);
    let (fd_sym, f_fd_sym) = run_fd(true, &atoms);
    assert!(fd_full.converged && fd_sym.converged);
    assert!(fd_sym.symmetry.is_some());
    let df = (fd_sym.thermodynamics.free_energy_ha - fd_full.thermodynamics.free_energy_ha).abs();
    assert!(
        df < 1e-9,
        "FD IBZ vs full-BZ free energy mismatch: {df:.3e} Ha"
    );
    let fd_f_diff = max_force_diff(&f_fd_sym.values, &f_fd_full.values);
    assert!(
        fd_f_diff < 1e-7,
        "FD IBZ vs full-BZ force mismatch: {fd_f_diff:.3e} Ha/Bohr"
    );

    // 2. Central finite difference F = -dF/dR along the symmetry-preserving [1,1,1] mode:
    //    R_0(s) = (u0 + s/a) * a * [1,1,1], R_1(s) = (1 - u0 - s/a) * a * [1,1,1].
    //    Then dF/ds = sum_I (-F_I) . (dR_I/ds) = -(F_0 - F_1) . [1,1,1].
    let a = 6.5;
    let ds = 2e-3; // Bohr per Cartesian axis
    let du = ds / a;
    let (_, atoms_p) = symmetric_dimer_cell(u0 + du);
    let (_, atoms_m) = symmetric_dimer_cell(u0 - du);
    let (fd_p, _) = run_fd(true, &atoms_p);
    let (fd_m, _) = run_fd(true, &atoms_m);
    let df_ds_numeric =
        (fd_p.thermodynamics.free_energy_ha - fd_m.thermodynamics.free_energy_ha) / (2.0 * ds);
    let f0 = f_fd_sym.values[0];
    let f1 = f_fd_sym.values[1];
    let df_ds_analytic = -((f0[0] - f1[0]) + (f0[1] - f1[1]) + (f0[2] - f1[2]));
    let fd_err = (df_ds_numeric - df_ds_analytic).abs();
    assert!(
        fd_err < 5e-5,
        "symmetry FD force check failed: analytic={df_ds_analytic:.10}, numeric={df_ds_numeric:.10}, err={fd_err:.3e}"
    );
}

#[test]
fn mixed_basis_symmetry_mpi_simulated_matches_serial() {
    let pp = synthetic_pbe_nlcc_pswfc_upf();
    let (cell, atoms) = symmetric_dimer_cell(0.21);
    let full_k = mp_2x2x2_shifted();
    let thresh = 1e-11;
    let opts = make_mb_options(2.0, 4.5, 5, thresh, None, AoEnrichmentMode::Pswfc);

    let (serial_run, serial_f) =
        run_fixed_with_forces(&cell, &atoms, &pp, &opts, &full_k, true, thresh);
    let e_serial = serial_run.outcome.result.energy.total_hartree();

    let mpi_results = dft_mpi::simulate(2, |comm| {
        dft_engine::parallel::set_communicator(Some(std::sync::Arc::new(comm.clone())));
        let out = run_fixed_with_forces(&cell, &atoms, &pp, &opts, &full_k, true, thresh);
        dft_engine::parallel::set_communicator(None);
        out
    });

    for (rank, (mpi_run, mpi_f)) in mpi_results.iter().enumerate() {
        assert!(mpi_run.outcome.converged);
        let e_mpi = mpi_run.outcome.result.energy.total_hartree();
        assert!(
            (e_mpi - e_serial).abs() < 1e-11,
            "rank {rank}: MPI ({e_mpi:.12}) vs serial ({e_serial:.12}) energy mismatch"
        );
        let rho_diff = mpi_run
            .outcome
            .result
            .density
            .iter()
            .zip(&serial_run.outcome.result.density)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            rho_diff < 1e-10,
            "rank {rank}: MPI vs serial density diff {rho_diff:.3e}"
        );
        let f_diff = max_force_diff(&mpi_f.values, &serial_f.values);
        assert!(
            f_diff < 1e-9,
            "rank {rank}: MPI vs serial force diff {f_diff:.3e}"
        );
    }
}

#[test]
fn mixed_basis_symmetry_fail_closed_incompatible_grid_and_crystal_forces() {
    let pp = synthetic_pbe_nlcc_pswfc_upf();
    let (cell, atoms) = symmetric_dimer_cell(0.21);
    let full_k = mp_2x2x2_shifted();
    let thresh = 1e-10;
    let species = vec![SpeciesPotential {
        label: "He",
        potential: &pp,
    }];

    // 1. Explicit grid [15, 16, 16] breaks cubic 3-fold rotation of the Prepared::new group.
    let opts_bad_grid = make_mb_options(
        2.0,
        4.5,
        5,
        thresh,
        Some([15, 16, 16]),
        AoEnrichmentMode::Pswfc,
    );
    let prepared_full_group = symmetry::Prepared::new(&cell, &atoms, &full_k, 1e-6, true).unwrap();
    let mut req_bad = Request::new(scf_profile(thresh), prepared_full_group.points().to_vec());
    req_bad.symmetry = Some(prepared_full_group);
    let err = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_bad_grid,
        },
        req_bad,
    )
    .err()
    .expect("incompatible explicit FFT grid must fail closed");
    assert!(
        err.to_string().contains("FFT grid") || err.to_string().contains("symmetry"),
        "unexpected error for incompatible explicit FFT grid: {err}"
    );

    // 2. crystal_density_group = true succeeds for SCF, but forces fail closed (matching pure PW).
    let mut opts_crystal = make_mb_options(2.0, 4.5, 5, thresh, None, AoEnrichmentMode::Pswfc);
    opts_crystal.crystal_density_group = true;
    let prepared = symmetry::Prepared::new(&cell, &atoms, &full_k, 1e-6, true).unwrap();
    let ops_crystal = prepared.operations(true).to_vec();
    let mut req_crystal = Request::new(scf_profile(thresh), prepared.points().to_vec());
    req_crystal.symmetry = Some(prepared);
    let del = api::solve(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &species,
            options: &opts_crystal,
        },
        req_crystal,
    )
    .expect("crystal_density_group SCF should succeed");
    let run = del.run.into_scalar().unwrap();
    assert!(run.outcome.converged);
    assert!(run.outcome.result.crystal_density_group);

    let f_err = dft_engine::forces(&ForceState {
        cell: &cell,
        atoms: &atoms,
        potentials: &species,
        options: &opts_crystal,
        electronic: ElectronicState::Fixed(&run.outcome.result),
        density_floor: None,
        symmetry: &ops_crystal,
    })
    .expect_err("forces with crystal_density_group must fail closed");
    assert!(
        f_err.to_string().contains("crystal"),
        "unexpected error for crystal_density_group forces: {f_err}"
    );
}

#[test]
fn mixed_basis_symmetry_nonsymmorphic_fcc_and_davidson() {
    let pp = synthetic_pbe_nlcc_pswfc_upf();
    // Diamond FCC primitive cell (skewed lattice + nonsymmorphic tau = [1/4, 1/4, 1/4] translations).
    let half_a = 4.2;
    let cell = Cell::from_user_rows_bohr([
        [0.0, half_a, half_a],
        [half_a, 0.0, half_a],
        [half_a, half_a, 0.0],
    ])
    .unwrap();
    let atoms = vec![
        Atom::new("He", [0.0, 0.0, 0.0]),
        Atom::new("He", [0.25, 0.25, 0.25]),
    ];
    // Gamma-centered 2x2x2 mesh on FCC primitive cell is invariant under the full 48-op Fd-3m group.
    let full_k = kpoints::monkhorst_pack([2, 2, 2], [0.0, 0.0, 0.0]).unwrap();
    assert_eq!(full_k.len(), 8);

    let thresh = 1e-11;
    let mut opts = make_mb_options(2.0, 4.5, 5, thresh, None, AoEnrichmentMode::Pswfc);
    // Force iterative Davidson path instead of dense eigensolver.
    opts.mixed_basis.as_mut().unwrap().dense_solver_max_dim = 0;

    let (run_sym, f_sym) = run_fixed_with_forces(&cell, &atoms, &pp, &opts, &full_k, true, thresh);
    let sym_dims: [usize; 3] = run_sym.outcome.result.density.shape().try_into().unwrap();
    // Run full-BZ on the exact same symmetry-compatible FFT grid so XC quadrature grids match.
    let mut opts_full = opts.clone();
    opts_full.grid_override = Some(sym_dims);
    let (run_full, f_full) =
        run_fixed_with_forces(&cell, &atoms, &pp, &opts_full, &full_k, false, thresh);
    assert!(run_full.outcome.converged && run_sym.outcome.converged);

    let sym_rep = run_sym
        .symmetry
        .as_ref()
        .expect("symmetry report must be populated for nonsymmorphic fcc run");
    assert!(
        sym_rep.group_order >= 24,
        "expected >= 24 diamond symmetry operations, got {}",
        sym_rep.group_order
    );
    assert!(
        sym_rep.irreducible_k_count < full_k.len(),
        "expected IBZ reduction on diamond 2x2x2 mesh: {} vs {}",
        sym_rep.irreducible_k_count,
        full_k.len()
    );

    let e_diff = (run_sym.outcome.result.energy.total_hartree()
        - run_full.outcome.result.energy.total_hartree())
    .abs();
    assert!(
        e_diff < 1e-9,
        "nonsymmorphic fcc IBZ vs full-BZ energy mismatch: {e_diff:.3e} Ha"
    );
    let f_diff = max_force_diff(&f_sym.values, &f_full.values);
    assert!(
        f_diff < 1e-7,
        "nonsymmorphic fcc IBZ vs full-BZ force mismatch: {f_diff:.3e} Ha/Bohr"
    );
    assert!(
        f_sym.maximum_absolute_component < 1e-8,
        "diamond symmetry forces must vanish, got {:.3e}",
        f_sym.maximum_absolute_component
    );
    eprintln!(
        "S4c nonsymmorphic FCC Davidson IBZ({} k, {} ops) vs full({} k): |dE|={e_diff:.3e} Ha, max|F_sym|={:.3e}",
        sym_rep.irreducible_k_count,
        sym_rep.group_order,
        full_k.len(),
        f_sym.maximum_absolute_component,
    );
}
