//! Track B Phase B2 Level-3 End-to-End Grand-Canonical DFT Verification Suite
//! (`L3-1`–`L3-7`, ADR 0062).
//!
//! Covers off-path canonical bit identity, fail-closed GC-DFT contracts,
//! fixed-mu vs fixed-N_e canonical equivalence, exact Maxwell relation and
//! differential capacitance, charged fixed-mu Hellmann-Feynman forces vs
//! grand-potential finite differences, grand-canonical Bregman bound and
//! ionic-width invariance, free-moment collinear spin GC-DFT, dynamic band
//! growth under reducing chemical potentials, and simulated MPI rank parity
//! using compact synthetic norm-conserving pseudopotentials (no external UPFs).
//!
//! All tolerances match the pre-declared Gate 3 verification plan
//! (`docs/research/extensible-dft/gc-dft-theory-and-architecture.md` §4).

#[allow(dead_code)]
mod common;

use dft_engine::{
    ElectronicState, ForceState, Functional, forces,
    model::{
        GammaReal, ScfError, ScfOptions, SolvationConfig, SpeciesPotential, SpinSector,
        StandardProfile, StartDensity, StartWavefunctions, Verification,
    },
    parallel,
    refscf::{
        api::{Derivatives, Request, solve},
        delivered,
        electronic::{BandGrowth, Policy},
        profile::{Preconditioning, Profile},
    },
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_mpi::{Collective, SimRank, simulate};
use dft_numerics::switches::RunConfig;
use dft_physics::solvation::{CavityModel, SolvationParams, SolverConfig, SolverKind};
use dft_upf::Pseudopotential;
use std::sync::Arc;

const GAMMA_POINT: [f64; 3] = [0.0, 0.0, 0.0];
const Q_ION_DIMER: f64 = 7.0;

fn gamma_kpoints() -> Vec<KPoint> {
    vec![KPoint {
        fractional: GAMMA_POINT,
        weight: 1.0,
    }]
}

struct PolarDimerFixture {
    cell: Cell,
    atoms: Vec<Atom>,
    pp_a: Pseudopotential,
    pp_b: Pseudopotential,
}

impl PolarDimerFixture {
    fn cubic(length_bohr: f64, pp_functional: &str) -> Self {
        let cell = Cell::from_user_rows_bohr([
            [length_bohr, 0.0, 0.0],
            [0.0, length_bohr, 0.0],
            [0.0, 0.0, length_bohr],
        ])
        .unwrap();
        let atoms = vec![
            Atom::new("Xa", [0.42, 0.49, 0.495]),
            Atom::new("Xb", [0.58, 0.51, 0.505]),
        ];
        Self::with_geometry(cell, atoms, pp_functional)
    }

    fn skewed(pp_functional: &str) -> Self {
        let cell =
            Cell::from_user_rows_bohr([[10.5, 0.0, 0.0], [0.45, 10.3, 0.0], [0.30, 0.35, 10.7]])
                .unwrap();
        let atoms = vec![
            Atom::new("Xa", [0.42, 0.48, 0.49]),
            Atom::new("Xb", [0.58, 0.52, 0.51]),
        ];
        Self::with_geometry(cell, atoms, pp_functional)
    }

    fn with_geometry(cell: Cell, atoms: Vec<Atom>, pp_functional: &str) -> Self {
        // Bound-frontier heteronuclear electrochemical dimer (Z_a = 4, Z_b = 3;
        // 7 valence electrons, open-shell metallic frontier with bound HOMO/LUMO
        // well below vacuum and dense inner valence core so anodic and cathodic
        // charging maintain an intact VASPsol cavity and positive capacitance).
        let pp_a = common::potential_with_atomic_start(4.0, 0.80, false, 161, pp_functional);
        let pp_b = common::potential_with_atomic_start(3.0, 0.95, false, 161, pp_functional);
        Self {
            cell,
            atoms,
            pp_a,
            pp_b,
        }
    }

    fn species(&self) -> [SpeciesPotential<'_>; 2] {
        [
            SpeciesPotential {
                label: "Xa",
                potential: &self.pp_a,
            },
            SpeciesPotential {
                label: "Xb",
                potential: &self.pp_b,
            },
        ]
    }
}

fn water_solvation(
    epsilon_bulk: f64,
    kappa_inv_bohr: f64,
    tau_ha_bohr2: f64,
    ionic_width_bohr: f64,
    tolerance: f64,
    adaptive_tolerance: bool,
) -> SolvationConfig {
    SolvationConfig {
        params: SolvationParams {
            epsilon_bulk,
            kappa_inv_bohr,
            tau_ha_bohr2,
            beta_ha_bohr3: 0.0,
            cavity_grad_reg: 1.0e-4,
            density_floor_bohr3: 1.0e-16,
            cavity: CavityModel::vaspsol_water(),
        },
        solver: SolverConfig {
            kind: SolverKind::DirectPcg,
            tolerance,
            max_iterations: 400,
            diis_history: 8,
            warm_start: true,
        },
        ionic_width_bohr,
        adaptive_tolerance,
    }
}

fn gc_options(
    cutoff_hartree: f64,
    bands: Option<usize>,
    threshold_ha: f64,
    functional: Functional,
    solvation: Option<SolvationConfig>,
    grid_override: Option<[usize; 3]>,
) -> ScfOptions {
    ScfOptions {
        standard: Some(StandardProfile { threshold_ha }),
        verification: Verification::FixedPoint,
        cutoff_hartree,
        bands,
        gamma_real: GammaReal::Off,
        functional,
        start_density: StartDensity::Atomic,
        start_wavefunctions: StartWavefunctions::Atomic,
        max_iterations: 200,
        grid_override,
        solvation: solvation.map(Box::new),
        ..ScfOptions::default()
    }
}

fn gc_profile(threshold_ha: f64, preconditioning: Preconditioning) -> Profile {
    Profile {
        beta: 0.35,
        history: 8,
        threshold_ry: 2.0 * threshold_ha,
        preconditioning,
    }
    .validate()
    .unwrap()
}

fn test_run_config() -> RunConfig {
    RunConfig::from_pairs(&[("xc_screen_negative", "off")]).unwrap()
}

fn forces_bits(values: &[[f64; 3]]) -> Vec<u64> {
    values.iter().flatten().copied().map(f64::to_bits).collect()
}

struct CommGuard;
impl Drop for CommGuard {
    fn drop(&mut self) {
        parallel::set_communicator(None);
    }
}

fn install_comm(comm: Option<Arc<dyn Collective + Send + Sync>>) -> CommGuard {
    parallel::set_communicator(comm);
    CommGuard
}

/// Locate a clean, fixed chemical potential (rounded to 0.001 Ha) near a target
/// electron count so tests reliably probe the charged regime (`|Q_net| >= 0.15 e`)
/// without hardcoding fragile synthetic-PP eigenvalue offsets.
#[allow(clippy::too_many_arguments)]
fn find_charged_mu(
    fixture: &PolarDimerFixture,
    ecut_ha: f64,
    grid: [usize; 3],
    functional: Functional,
    mut solv: SolvationConfig,
    theta_ha: f64,
    bands: usize,
    band_cap: usize,
    target_electrons: f64,
) -> f64 {
    let species = fixture.species();
    let threshold_ha = 1.0e-5;
    let profile = gc_profile(threshold_ha, Preconditioning::Plain);
    solv.solver.tolerance = 1.0e-7;
    solv.adaptive_tolerance = true;
    let mut opts = gc_options(
        ecut_ha,
        Some(bands),
        threshold_ha,
        functional,
        Some(solv),
        Some(grid),
    );
    opts.verification = Verification::Off;
    let mut req = Request::new(profile, gamma_kpoints());
    req.policy = Some(Policy::FermiDiracCharged {
        target_electrons,
        theta_ha,
        band_cap,
    });
    let run = solve(
        StartInput {
            cell: &fixture.cell,
            atoms: &fixture.atoms,
            potentials: &species,
            options: &opts,
        },
        req,
    )
    .expect("find_charged_mu canonical charged hint failed")
    .run
    .into_electronic()
    .unwrap();
    assert!(run.converged, "find_charged_mu hint did not converge");
    let mu_raw = run.occupations.expect("canonical FD occupations").roots[0]
        .expect("common chemical potential root")
        .mu_ha;
    (mu_raw * 1000.0).round() / 1000.0
}

/// L3-1: Pure-PW and Phase B1 fixed-N_e finite-T solvated SCF preserve
/// bit-identical energies and forces, leave `grand_potential_ha == None`,
/// and emit no `"chemical_potential"` derivative ledger entry.
#[test]
fn l3_1_off_path_canonical_bit_identity() {
    let _scope = test_run_config().enter();
    let fixture = PolarDimerFixture::cubic(10.5, "SLA PZ");
    let species = fixture.species();
    let threshold_ha = 5.0e-11;
    let profile = gc_profile(threshold_ha, Preconditioning::Plain);

    let cases = [
        ("pure_pw_fd", None, None, 8usize),
        (
            "solvated_b1_fd",
            Some(water_solvation(78.4, 0.20, 5.0e-6, 0.60, 1.0e-12, true)),
            Some([32, 32, 32]),
            9usize,
        ),
    ];

    for (label, solv, grid, expected_ledger_len) in cases {
        let opts = gc_options(5.0, Some(16), threshold_ha, Functional::LdaPz, solv, grid);
        let run_once = || {
            let mut req = Request::new(profile, gamma_kpoints());
            req.policy = Some(Policy::FermiDirac {
                theta_ha: 0.015,
                band_cap: 28,
            });
            req.derivatives = Derivatives {
                forces: true,
                stress: false,
                ..Default::default()
            };
            solve(
                StartInput {
                    cell: &fixture.cell,
                    atoms: &fixture.atoms,
                    potentials: &species,
                    options: &opts,
                },
                req,
            )
            .unwrap()
        };

        let a = run_once();
        let b = run_once();
        let fa = a.derivatives.forces.as_ref().unwrap();
        let fb = b.derivatives.forces.as_ref().unwrap();
        let ra = a.run.into_electronic().unwrap();
        let rb = b.run.into_electronic().unwrap();

        assert!(ra.converged && rb.converged, "{label}: failed to converge");
        assert_eq!(
            ra.energy.total_hartree().to_bits(),
            rb.energy.total_hartree().to_bits(),
            "{label}: total energy not bit-identical"
        );
        assert_eq!(
            ra.thermodynamics.free_energy_ha.to_bits(),
            rb.thermodynamics.free_energy_ha.to_bits(),
            "{label}: free energy not bit-identical"
        );
        assert_eq!(
            forces_bits(&fa.values),
            forces_bits(&fb.values),
            "{label}: forces not bit-identical"
        );
        assert!(
            ra.thermodynamics.grand_potential_ha.is_none(),
            "{label}: canonical run must not set grand_potential_ha"
        );
        assert!(
            ra.thermodynamics.chemical_potential_ha.is_none(),
            "{label}: canonical run must not set chemical_potential_ha"
        );
        assert!(
            ra.thermodynamics.electron_count.is_none(),
            "{label}: canonical run must not set electron_count"
        );
        assert!(
            ra.history.iter().all(|h| h.grand_potential_ha.is_none()),
            "{label}: canonical iteration history must have grand_potential_ha == None"
        );
        assert_eq!(fa.quantity, "F", "{label}: expected quantity F");
        assert_eq!(
            fa.ledger.len(),
            expected_ledger_len,
            "{label}: unexpected derivative ledger length"
        );
        assert!(
            fa.ledger.iter().all(|e| e.term_id != "chemical_potential"),
            "{label}: canonical ledger must not contain chemical_potential"
        );
    }
}

/// L3-2: Fail-closed GC-DFT contracts on missing solvation, `kappa == 0`,
/// nonpositive `theta_ha`, non-finite `mu_ha`, `stress = true`, and mismatched
/// `mu_ha` in `ForceIdentity` (`evaluate_forces` / `forces`).
#[test]
fn l3_2_fail_closed_gc_contracts() {
    let _scope = test_run_config().enter();
    let fixture = PolarDimerFixture::cubic(10.5, "SLA PZ");
    let species = fixture.species();
    let threshold_ha = 5.0e-11;
    let profile = gc_profile(threshold_ha, Preconditioning::Plain);
    let valid_solv = water_solvation(78.4, 0.20, 5.0e-6, 0.60, 1.0e-11, true);
    let zero_kappa_solv = water_solvation(78.4, 0.0, 5.0e-6, 0.60, 1.0e-11, true);

    let mu_e = find_charged_mu(
        &fixture,
        5.0,
        [32, 32, 32],
        Functional::LdaPz,
        valid_solv,
        0.015,
        16,
        28,
        6.50,
    );

    // 1. Missing solvation.
    {
        let opts = gc_options(5.0, Some(16), threshold_ha, Functional::LdaPz, None, None);
        let mut req = Request::new(profile, gamma_kpoints());
        req.policy = Some(Policy::GrandCanonical {
            mu_ha: mu_e,
            theta_ha: 0.015,
            band_cap: 28,
        });
        let res = solve(
            StartInput {
                cell: &fixture.cell,
                atoms: &fixture.atoms,
                potentials: &species,
                options: &opts,
            },
            req,
        );
        assert!(
            matches!(res, Err(ScfError::InvalidInput(_))),
            "GC-DFT without solvation must fail closed"
        );
    }

    // 2. kappa_inv_bohr == 0.0 (GC unpolarized, GC collinear, and charged canonical).
    {
        let opts = gc_options(
            5.0,
            Some(16),
            threshold_ha,
            Functional::LdaPz,
            Some(zero_kappa_solv),
            Some([32, 32, 32]),
        );
        for (tag, policy) in [
            (
                "gc_zero_kappa",
                Policy::GrandCanonical {
                    mu_ha: mu_e,
                    theta_ha: 0.015,
                    band_cap: 28,
                },
            ),
            (
                "charged_can_zero_kappa",
                Policy::FermiDiracCharged {
                    target_electrons: 6.50,
                    theta_ha: 0.015,
                    band_cap: 28,
                },
            ),
        ] {
            let mut req = Request::new(profile, gamma_kpoints());
            req.policy = Some(policy);
            let res = solve(
                StartInput {
                    cell: &fixture.cell,
                    atoms: &fixture.atoms,
                    potentials: &species,
                    options: &opts,
                },
                req,
            );
            assert!(
                matches!(res, Err(ScfError::InvalidInput(_))),
                "{tag}: kappa == 0 must fail closed"
            );
        }

        // SpinGrandCanonical with kappa == 0 (using LdaPw so the kappa guard triggers).
        let mut spin_opts = opts;
        spin_opts.functional = Functional::LdaPw;
        spin_opts.allow_functional_override = true;
        let mut req = Request::new(profile, gamma_kpoints());
        req.policy = Some(Policy::SpinGrandCanonical {
            sector: SpinSector {
                n_up: 4,
                n_down: 3,
                axis_cartesian: [0.0, 0.0, 1.0],
                initial_moment_seed: Some(0.5),
            },
            mu_ha: mu_e,
            theta_ha: 0.015,
            band_cap: 28,
        });
        let res = solve(
            StartInput {
                cell: &fixture.cell,
                atoms: &fixture.atoms,
                potentials: &species,
                options: &spin_opts,
            },
            req,
        );
        assert!(
            matches!(res, Err(ScfError::InvalidInput(_))),
            "spin_gc_zero_kappa: kappa == 0 must fail closed"
        );
    }

    // 3. Nonpositive theta_ha and non-finite mu_ha.
    {
        let opts = gc_options(
            5.0,
            Some(16),
            threshold_ha,
            Functional::LdaPz,
            Some(valid_solv),
            Some([32, 32, 32]),
        );
        for (tag, mu_bad, theta_bad) in [
            ("zero_theta", mu_e, 0.0),
            ("neg_theta", mu_e, -0.01),
            ("nan_mu", f64::NAN, 0.015),
            ("inf_mu", f64::INFINITY, 0.015),
        ] {
            let mut req = Request::new(profile, gamma_kpoints());
            req.policy = Some(Policy::GrandCanonical {
                mu_ha: mu_bad,
                theta_ha: theta_bad,
                band_cap: 28,
            });
            let res = solve(
                StartInput {
                    cell: &fixture.cell,
                    atoms: &fixture.atoms,
                    potentials: &species,
                    options: &opts,
                },
                req,
            );
            assert!(
                matches!(res, Err(ScfError::InvalidInput(_))),
                "{tag}: invalid GC parameter must fail closed"
            );
        }
    }

    // 4. stress = true (immediate) fails closed.
    let opts = gc_options(
        5.0,
        Some(16),
        threshold_ha,
        Functional::LdaPz,
        Some(valid_solv),
        Some([32, 32, 32]),
    );
    let input = || StartInput {
        cell: &fixture.cell,
        atoms: &fixture.atoms,
        potentials: &species,
        options: &opts,
    };
    {
        let mut req = Request::new(profile, gamma_kpoints());
        req.policy = Some(Policy::GrandCanonical {
            mu_ha: mu_e,
            theta_ha: 0.015,
            band_cap: 28,
        });
        req.derivatives = Derivatives {
            forces: true,
            stress: true,
            deferred: false,
            ..Default::default()
        };
        let err = match solve(input(), req) {
            Ok(_) => panic!("GC-DFT stress request must fail closed"),
            Err(e) => e,
        };
        assert!(
            matches!(
                err,
                ScfError::InvalidInput(msg) if msg.contains("incomplete derivative coverage")
            ),
            "unexpected GC stress error: {err:?}"
        );
    }

    // 5. Mismatched `mu_ha` in `ForceIdentity` fails `evaluate_forces_electronic`,
    //    `forces::forces`, and `delivered::electronic_state`; exact `mu_ha` succeeds;
    //    deferred `evaluate_stress_electronic` fails closed.
    {
        let mut req = Request::new(profile, gamma_kpoints());
        req.policy = Some(Policy::GrandCanonical {
            mu_ha: mu_e,
            theta_ha: 0.015,
            band_cap: 28,
        });
        req.derivatives = Derivatives {
            forces: true,
            stress: true,
            deferred: true,
            ..Default::default()
        };
        let mut delivered = solve(input(), req).unwrap();
        let mut run = delivered.run.into_electronic().unwrap();
        assert!(run.converged);
        delivered
            .derivatives
            .prepare_electronic(input(), &mut run)
            .unwrap();

        // Tamper `mu_ha` on the delivered run and verify every derivative entry fails closed.
        run.policy = Policy::GrandCanonical {
            mu_ha: mu_e + 0.05,
            theta_ha: 0.015,
            band_cap: 28,
        };
        let eval_err = delivered
            .derivatives
            .evaluate_forces_electronic(input(), &run)
            .unwrap_err();
        assert!(
            matches!(
                eval_err,
                ScfError::InvalidInput(msg) if msg.contains("model or occupation policy differs")
            ),
            "unexpected evaluate_forces_electronic mu mismatch error: {eval_err:?}"
        );
        let direct_err = forces(&ForceState {
            cell: &fixture.cell,
            atoms: &fixture.atoms,
            potentials: &species,
            options: &opts,
            electronic: ElectronicState::Reference(&run),
            density_floor: None,
            symmetry: &[],
        })
        .unwrap_err();
        assert!(
            matches!(
                direct_err,
                ScfError::InvalidInput(msg) if msg.contains("model or occupation policy differs")
            ),
            "unexpected forces() mu mismatch error: {direct_err:?}"
        );
        let delivery_err = delivered::electronic_state(input(), &mut run, &[])
            .err()
            .expect("delivered::electronic_state must reject mismatched mu_ha");
        assert!(
            matches!(delivery_err, ScfError::InvalidInput(_)),
            "unexpected delivered::electronic_state error: {delivery_err:?}"
        );

        // Restore exact `mu_ha`: deferred forces succeed and deferred stress fails closed.
        run.policy = Policy::GrandCanonical {
            mu_ha: mu_e,
            theta_ha: 0.015,
            band_cap: 28,
        };
        delivered
            .derivatives
            .evaluate_forces_electronic(input(), &run)
            .unwrap();
        let f_ok = delivered.derivatives.forces.as_ref().unwrap();
        assert_eq!(f_ok.quantity, "Omega");
        assert!(
            f_ok.ledger
                .iter()
                .any(|e| e.term_id == "chemical_potential" && e.active && e.force_available)
        );
        let stress_err = delivered
            .derivatives
            .evaluate_stress_electronic(input(), &run)
            .unwrap_err();
        assert!(
            matches!(
                stress_err,
                ScfError::InvalidInput(msg) if msg.contains("incomplete derivative coverage")
            ),
            "unexpected deferred GC stress error: {stress_err:?}"
        );
    }
}

/// L3-3: Converged GC-DFT at a charged `mu_e` (`|Q_net| >= 0.15 e`) matches
/// canonical `Policy::FermiDiracCharged { target_electrons: N_e^* }` identically.
#[test]
fn l3_3_fixed_mu_matches_fixed_ne_canonical() {
    let _scope = test_run_config().enter();
    let fixture = PolarDimerFixture::cubic(10.5, "SLA PZ");
    let species = fixture.species();
    let threshold_ha = 5.0e-17;
    let theta_ha = 0.015;
    let solv = water_solvation(78.4, 0.20, 5.0e-6, 0.60, 1.0e-13, true);
    let mu_e = find_charged_mu(
        &fixture,
        5.0,
        [32, 32, 32],
        Functional::LdaPz,
        solv,
        theta_ha,
        16,
        28,
        6.50,
    );

    let opts = gc_options(
        5.0,
        Some(16),
        threshold_ha,
        Functional::LdaPz,
        Some(solv),
        Some([32, 32, 32]),
    );
    let input = || StartInput {
        cell: &fixture.cell,
        atoms: &fixture.atoms,
        potentials: &species,
        options: &opts,
    };

    // Exercise uniform real-space-local GC Broyden mixing (even when ThomasFermi is configured).
    let gc_prof = gc_profile(threshold_ha, Preconditioning::ThomasFermi);
    let mut gc_req = Request::new(gc_prof, gamma_kpoints());
    gc_req.policy = Some(Policy::GrandCanonical {
        mu_ha: mu_e,
        theta_ha,
        band_cap: 28,
    });
    let run_gc = solve(input(), gc_req)
        .unwrap()
        .run
        .into_electronic()
        .unwrap();
    assert!(
        run_gc.converged && run_gc.verification.as_ref().unwrap().passed(),
        "GC-DFT did not converge/verify"
    );
    let omega_gc = run_gc
        .thermodynamics
        .grand_potential_ha
        .expect("grand_potential_ha");
    let n_e_star = run_gc
        .thermodynamics
        .electron_count
        .expect("electron_count");
    let q_net = Q_ION_DIMER - n_e_star;
    assert!(
        q_net.abs() >= 0.15,
        "expected charged GC state |Q_net| >= 0.15 e, got Q_net = {q_net:.6} e"
    );

    // Independent canonical solve at fixed fractional N_e = N_e^*.
    let can_prof = gc_profile(threshold_ha, Preconditioning::Plain);
    let mut can_req = Request::new(can_prof, gamma_kpoints());
    can_req.policy = Some(Policy::FermiDiracCharged {
        target_electrons: n_e_star,
        theta_ha,
        band_cap: 28,
    });
    let run_can = solve(input(), can_req)
        .unwrap()
        .run
        .into_electronic()
        .unwrap();
    assert!(
        run_can.converged && run_can.verification.as_ref().unwrap().passed(),
        "canonical charged SCF did not converge/verify"
    );
    let f_can = run_can.thermodynamics.free_energy_ha;
    let mu_can = run_can.occupations.expect("canonical FD occupations").roots[0]
        .expect("common chemical potential root")
        .mu_ha;

    let d_omega = (omega_gc - (f_can - mu_e * n_e_star)).abs();
    let d_mu = (mu_can - mu_e).abs();
    let max_dn = run_gc.density[0]
        .iter()
        .zip(run_can.density[0].iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    assert!(
        d_omega < 1.0e-10,
        "|Omega_gc - (F_can - mu_e N_e*)| = {d_omega:.3e} Ha >= 1e-10 Ha"
    );
    assert!(d_mu < 1.0e-9, "|mu_can - mu_e| = {d_mu:.3e} Ha >= 1e-9 Ha");
    assert!(
        max_dn < 1.0e-8,
        "max |n_gc - n_can| = {max_dn:.3e} Bohr^-3 >= 1e-8 Bohr^-3"
    );
}

/// L3-4: Exact Maxwell relation `dOmega/dmu_e = -N_e(mu_e)` and positive
/// differential capacitance `C_diff = dN_e/dmu_e = -d^2Omega/dmu_e^2`.
#[test]
fn l3_4_maxwell_relation_and_differential_capacitance() {
    let _scope = test_run_config().enter();
    let fixture = PolarDimerFixture::cubic(10.5, "SLA PZ");
    let species = fixture.species();
    let threshold_ha = 5.0e-16;
    let theta_ha = 0.015;
    let dmu = 5.0e-5;
    let solv = water_solvation(78.4, 0.20, 5.0e-6, 0.60, 1.0e-13, false);
    let mu_e = find_charged_mu(
        &fixture,
        5.0,
        [32, 32, 32],
        Functional::LdaPz,
        solv,
        theta_ha,
        16,
        28,
        6.50,
    );

    let profile = gc_profile(threshold_ha, Preconditioning::Plain);
    let opts = gc_options(
        5.0,
        Some(16),
        threshold_ha,
        Functional::LdaPz,
        Some(solv),
        Some([32, 32, 32]),
    );

    let eval_mu = |mu_ha: f64| -> (f64, f64) {
        let mut req = Request::new(profile, gamma_kpoints());
        req.policy = Some(Policy::GrandCanonical {
            mu_ha,
            theta_ha,
            band_cap: 28,
        });
        let run = solve(
            StartInput {
                cell: &fixture.cell,
                atoms: &fixture.atoms,
                potentials: &species,
                options: &opts,
            },
            req,
        )
        .unwrap()
        .run
        .into_electronic()
        .unwrap();
        assert!(
            run.converged && run.verification.as_ref().unwrap().passed(),
            "GC-DFT at mu={mu_ha:.6} did not converge"
        );
        (
            run.thermodynamics.grand_potential_ha.unwrap(),
            run.thermodynamics.electron_count.unwrap(),
        )
    };

    let (omega_0, n_e_0) = eval_mu(mu_e);
    let (omega_p, n_e_p) = eval_mu(mu_e + dmu);
    let (omega_m, n_e_m) = eval_mu(mu_e - dmu);

    let q_net = Q_ION_DIMER - n_e_0;
    assert!(
        q_net.abs() >= 0.15,
        "expected charged regime |Q_net| >= 0.15 e, got Q_net = {q_net:.6} e"
    );

    let domega_dmu = (omega_p - omega_m) / (2.0 * dmu);
    let maxwell_err = (domega_dmu + n_e_0).abs();
    assert!(
        maxwell_err < 1.0e-7,
        "Maxwell relation error |dOmega/dmu + N_e| = {maxwell_err:.3e} e >= 1e-7 e"
    );

    let c1 = (n_e_p - n_e_m) / (2.0 * dmu);
    let c2 = -(omega_p - 2.0 * omega_0 + omega_m) / (dmu * dmu);
    assert!(c1 > 0.0, "expected positive C_1 = dN_e/dmu, got {c1:.6e}");
    assert!(
        c2 > 0.0,
        "expected positive C_2 = -d^2Omega/dmu^2, got {c2:.6e}"
    );
    let c_rel = (c1 - c2).abs() / c1;
    assert!(
        c_rel < 1.0e-4,
        "|C_1 - C_2| / C_1 = {c_rel:.3e} >= 1e-4 (C_1={c1:.8e}, C_2={c2:.8e})"
    );
}

/// L3-5: Charged fixed-mu Hellmann-Feynman forces match central finite
/// differences of the grand potential `-dOmega/dR` to `< 1e-6 Ha/Bohr` even
/// as `N_e(R)` varies with ionic position.
#[test]
fn l3_5_charged_fixed_mu_hellmann_feynman_forces() {
    let _scope = test_run_config().enter();
    let fixture = PolarDimerFixture::skewed("SLA PZ");
    let species = fixture.species();
    let threshold_ha = 5.0e-13;
    let theta_ha = 0.015;
    let h_bohr = 5.0e-4;
    let solv = water_solvation(78.4, 0.20, 5.0e-6, 0.60, 1.0e-12, false);
    let mu_e = find_charged_mu(
        &fixture,
        5.0,
        [32, 32, 32],
        Functional::LdaPz,
        solv,
        theta_ha,
        16,
        28,
        6.50,
    );

    let profile = gc_profile(threshold_ha, Preconditioning::Plain);
    let opts = gc_options(
        5.0,
        Some(16),
        threshold_ha,
        Functional::LdaPz,
        Some(solv),
        Some([32, 32, 32]),
    );

    let mut center_req = Request::new(profile, gamma_kpoints());
    center_req.policy = Some(Policy::GrandCanonical {
        mu_ha: mu_e,
        theta_ha,
        band_cap: 28,
    });
    center_req.derivatives.forces = true;
    let center = solve(
        StartInput {
            cell: &fixture.cell,
            atoms: &fixture.atoms,
            potentials: &species,
            options: &opts,
        },
        center_req,
    )
    .unwrap();
    let f_ana = center.derivatives.forces.expect("analytic GC forces");
    let center_run = center.run.into_electronic().unwrap();
    assert!(
        center_run.converged && center_run.verification.as_ref().unwrap().passed(),
        "center GC-DFT did not converge"
    );
    let n_e_0 = center_run.thermodynamics.electron_count.unwrap();
    let q_net = Q_ION_DIMER - n_e_0;
    assert!(
        q_net.abs() >= 0.15,
        "expected charged GC state |Q_net| >= 0.15 e, got Q_net = {q_net:.6} e"
    );
    assert_eq!(f_ana.quantity, "Omega");
    assert!(f_ana.solvation.is_some());
    assert!(f_ana.ledger.iter().any(|e| {
        e.term_id == "chemical_potential" && e.active && e.force_available && !e.stress_available
    }));

    let mut max_err = 0.0_f64;
    let mut max_dn = 0.0_f64;
    for axis in 0..3 {
        let mut shift_cart = [0.0; 3];
        shift_cart[axis] = h_bohr;
        let shift_frac = fixture.cell.cartesian_bohr_to_fractional(shift_cart);

        let eval_displaced = |sign: f64| -> (f64, f64) {
            let mut displaced = fixture.atoms.clone();
            for (pos, delta) in displaced[0].fractional_position.iter_mut().zip(shift_frac) {
                *pos += sign * delta;
            }
            let mut req = Request::new(profile, gamma_kpoints());
            req.policy = Some(Policy::GrandCanonical {
                mu_ha: mu_e,
                theta_ha,
                band_cap: 28,
            });
            let run = solve(
                StartInput {
                    cell: &fixture.cell,
                    atoms: &displaced,
                    potentials: &species,
                    options: &opts,
                },
                req,
            )
            .unwrap()
            .run
            .into_electronic()
            .unwrap();
            assert!(
                run.converged && run.verification.as_ref().unwrap().passed(),
                "displaced GC-DFT axis={axis} sign={sign} did not converge"
            );
            (
                run.thermodynamics.grand_potential_ha.unwrap(),
                run.thermodynamics.electron_count.unwrap(),
            )
        };

        let (omega_p, n_e_p) = eval_displaced(1.0);
        let (omega_m, n_e_m) = eval_displaced(-1.0);
        max_dn = max_dn.max((n_e_p - n_e_m).abs());

        let f_fd = -(omega_p - omega_m) / (2.0 * h_bohr);
        let err = (f_ana.values[0][axis] - f_fd).abs();
        max_err = max_err.max(err);
        assert!(
            err < 1.0e-6,
            "axis={axis}: |F_ana - F_fd| = {err:.3e} Ha/Bohr >= 1e-6 (ana={:.10}, fd={f_fd:.10})",
            f_ana.values[0][axis]
        );
    }
    assert!(
        max_dn > 1.0e-6,
        "expected N_e to vary with ionic displacement at fixed mu_e, got max |Delta N_e| = {max_dn:.3e}"
    );
    assert!(max_err < 1.0e-6);
}

/// L3-6: Grand-canonical Bregman / Harris-Foulkes audit identity and ionic
/// pseudo-charge width `r_c in {0.45, 0.60}` Bohr invariance on a charged state.
#[test]
fn l3_6_grand_canonical_bregman_and_width_invariance() {
    let _scope = test_run_config().enter();
    let fixture = PolarDimerFixture::cubic(10.5, "SLA PZ");
    let species = fixture.species();
    let threshold_ha = 5.0e-13;
    let theta_ha = 0.015;
    let profile = gc_profile(threshold_ha, Preconditioning::Plain);

    let solv_ref = water_solvation(78.4, 0.20, 5.0e-6, 0.60, 1.0e-12, true);
    let mu_e = find_charged_mu(
        &fixture,
        5.0,
        [48, 48, 48],
        Functional::LdaPz,
        solv_ref,
        theta_ha,
        16,
        28,
        6.50,
    );

    let run_width = |r_c: f64| -> (f64, f64) {
        let solv = water_solvation(78.4, 0.20, 5.0e-6, r_c, 1.0e-12, true);
        let opts = gc_options(
            5.0,
            Some(16),
            threshold_ha,
            Functional::LdaPz,
            Some(solv),
            Some([48, 48, 48]),
        );
        let mut req = Request::new(profile, gamma_kpoints());
        req.policy = Some(Policy::GrandCanonical {
            mu_ha: mu_e,
            theta_ha,
            band_cap: 28,
        });
        let run = solve(
            StartInput {
                cell: &fixture.cell,
                atoms: &fixture.atoms,
                potentials: &species,
                options: &opts,
            },
            req,
        )
        .unwrap()
        .run
        .into_electronic()
        .unwrap();
        assert!(
            run.converged && run.verification.as_ref().unwrap().passed(),
            "GC-DFT width r_c={r_c} did not converge"
        );
        let omega_direct = run.thermodynamics.grand_potential_ha.unwrap();
        let n_e = run.thermodynamics.electron_count.unwrap();
        let q_net = Q_ION_DIMER - n_e;
        assert!(
            q_net.abs() >= 0.15,
            "r_c={r_c}: expected |Q_net| >= 0.15 e, got Q_net = {q_net:.6} e"
        );
        let omega_hf = run.energy.harris_foulkes - run.thermodynamics.entropy_term_ha - mu_e * n_e;
        let d_hf = (omega_direct - omega_hf).abs();
        assert!(
            d_hf < 1.0e-9,
            "r_c={r_c}: |Omega_direct - Omega_hf| = {d_hf:.3e} Ha >= 1e-9 Ha"
        );
        assert!(
            d_hf <= run.energy.functional_difference_bound + 1.0e-12,
            "r_c={r_c}: |Omega_direct - Omega_hf| = {d_hf:.3e} > bound {:.3e} + 1e-12",
            run.energy.functional_difference_bound
        );
        (omega_direct, n_e)
    };

    let (omega_045, n_e_045) = run_width(0.45);
    let (omega_060, n_e_060) = run_width(0.60);
    let d_omega = (omega_045 - omega_060).abs();
    let d_n = (n_e_045 - n_e_060).abs();
    assert!(
        d_omega < 1.0e-6,
        "|Omega(0.45) - Omega(0.60)| = {d_omega:.3e} Ha >= 1e-6 Ha"
    );
    assert!(
        d_n < 1.0e-6,
        "|N_e(0.45) - N_e(0.60)| = {d_n:.3e} e >= 1e-6 e"
    );
}

/// L3-7: (a) Free-moment collinear `Policy::SpinGrandCanonical`,
/// (b) dynamic automatic band growth under reducing `mu_e`, and
/// (c) MPI rank independence across `P in {1, 2, 4}` via `dft_mpi::simulate`.
#[test]
fn l3_7_collinear_spin_dynamic_band_growth_and_mpi_parity() {
    let _scope = test_run_config().enter();

    // (a) Free-moment collinear SpinGrandCanonical: convergence, Bregman audit, Maxwell check.
    {
        let fixture = PolarDimerFixture::cubic(10.5, "SLA PW");
        let species = fixture.species();
        let threshold_ha = 5.0e-13;
        let theta_ha = 0.015;
        let dmu = 1.0e-4;
        let solv = water_solvation(78.4, 0.20, 5.0e-6, 0.60, 1.0e-12, false);
        let mu_e = find_charged_mu(
            &fixture,
            5.0,
            [32, 32, 32],
            Functional::LdaPw,
            solv,
            theta_ha,
            16,
            28,
            6.50,
        );
        let profile = gc_profile(threshold_ha, Preconditioning::Plain);
        let opts = gc_options(
            5.0,
            Some(16),
            threshold_ha,
            Functional::LdaPw,
            Some(solv),
            Some([32, 32, 32]),
        );
        let sector = SpinSector {
            n_up: 4,
            n_down: 3,
            axis_cartesian: [0.0, 0.0, 1.0],
            initial_moment_seed: Some(0.5),
        };

        let eval_spin = |mu_ha: f64| -> (f64, f64, f64) {
            let mut req = Request::new(profile, gamma_kpoints());
            req.policy = Some(Policy::SpinGrandCanonical {
                sector: sector.clone(),
                mu_ha,
                theta_ha,
                band_cap: 28,
            });
            let run = solve(
                StartInput {
                    cell: &fixture.cell,
                    atoms: &fixture.atoms,
                    potentials: &species,
                    options: &opts,
                },
                req,
            )
            .unwrap()
            .run
            .into_electronic()
            .unwrap();
            assert!(
                run.converged && run.verification.as_ref().unwrap().passed(),
                "SpinGrandCanonical at mu={mu_ha:.6} did not converge"
            );
            let omega = run.thermodynamics.grand_potential_ha.unwrap();
            let n_e = run.thermodynamics.electron_count.unwrap();
            let omega_hf =
                run.energy.harris_foulkes - run.thermodynamics.entropy_term_ha - mu_ha * n_e;
            (omega, n_e, (omega - omega_hf).abs())
        };

        let (omega_0, n_e_0, d_hf) = eval_spin(mu_e);
        assert!(
            (Q_ION_DIMER - n_e_0).abs() >= 0.15,
            "SpinGrandCanonical expected |Q_net| >= 0.15 e, got {:.6}",
            Q_ION_DIMER - n_e_0
        );
        assert!(
            d_hf < 1.0e-9,
            "SpinGrandCanonical |Omega_direct - Omega_hf| = {d_hf:.3e} Ha >= 1e-9 Ha"
        );
        let (omega_p, _, _) = eval_spin(mu_e + dmu);
        let (omega_m, _, _) = eval_spin(mu_e - dmu);
        let maxwell_err = ((omega_p - omega_m) / (2.0 * dmu) + n_e_0).abs();
        assert!(
            maxwell_err < 1.0e-6,
            "SpinGrandCanonical Maxwell error = {maxwell_err:.3e} e >= 1e-6 e"
        );
        let c_spin = -(omega_p - 2.0 * omega_0 + omega_m) / (dmu * dmu);
        assert!(
            c_spin > 0.0,
            "SpinGrandCanonical expected positive capacitance, got {c_spin:.6e}"
        );
    }

    // (b) Dynamic band growth under reducing chemical potential.
    {
        let fixture = PolarDimerFixture::cubic(10.5, "SLA PZ");
        let species = fixture.species();
        let threshold_ha = 5.0e-17;
        let theta_ha = 0.025;
        let band_cap = 32;
        let solv = water_solvation(78.4, 0.25, 5.0e-6, 0.60, 1.0e-13, true);
        let mu_red = find_charged_mu(
            &fixture,
            5.0,
            [32, 32, 32],
            Functional::LdaPz,
            solv,
            theta_ha,
            band_cap,
            band_cap,
            7.60,
        );
        let profile = gc_profile(threshold_ha, Preconditioning::Plain);

        let opts_auto = gc_options(
            5.0,
            None,
            threshold_ha,
            Functional::LdaPz,
            Some(solv),
            Some([32, 32, 32]),
        );
        let mut req_auto = Request::new(profile, gamma_kpoints());
        req_auto.policy = Some(Policy::GrandCanonical {
            mu_ha: mu_red,
            theta_ha,
            band_cap,
        });
        req_auto.band_growth = Some(BandGrowth::Automatic);
        let run_auto = solve(
            StartInput {
                cell: &fixture.cell,
                atoms: &fixture.atoms,
                potentials: &species,
                options: &opts_auto,
            },
            req_auto,
        )
        .unwrap()
        .run
        .into_electronic()
        .unwrap();
        assert!(
            run_auto.converged && run_auto.verification.as_ref().unwrap().passed(),
            "dynamic band-growth GC-DFT did not converge"
        );
        let growth = run_auto
            .band_growth
            .as_ref()
            .expect("expected BandGrowthReport");
        assert!(
            !growth.events.is_empty() && growth.final_bands > growth.initial_bands,
            "expected reducing mu_e to trigger automatic band growth: {growth:?}"
        );

        let opts_fixed = gc_options(
            5.0,
            Some(band_cap),
            threshold_ha,
            Functional::LdaPz,
            Some(solv),
            Some([32, 32, 32]),
        );
        let mut req_fixed = Request::new(profile, gamma_kpoints());
        req_fixed.policy = Some(Policy::GrandCanonical {
            mu_ha: mu_red,
            theta_ha,
            band_cap,
        });
        let run_fixed = solve(
            StartInput {
                cell: &fixture.cell,
                atoms: &fixture.atoms,
                potentials: &species,
                options: &opts_fixed,
            },
            req_fixed,
        )
        .unwrap()
        .run
        .into_electronic()
        .unwrap();
        assert!(
            run_fixed.converged && run_fixed.verification.as_ref().unwrap().passed(),
            "large-fixed-bands GC-DFT did not converge"
        );

        let omega_auto = run_auto.thermodynamics.grand_potential_ha.unwrap();
        let omega_fixed = run_fixed.thermodynamics.grand_potential_ha.unwrap();
        let n_auto = run_auto.thermodynamics.electron_count.unwrap();
        let n_fixed = run_fixed.thermodynamics.electron_count.unwrap();
        assert!(
            n_fixed > Q_ION_DIMER + 0.15,
            "expected reducing excess electrons, got N_e = {n_fixed:.6}"
        );
        let d_omega = (omega_auto - omega_fixed).abs();
        let d_n = (n_auto - n_fixed).abs();
        assert!(
            d_omega < 1.0e-10,
            "band-growth |Delta Omega| = {d_omega:.3e} Ha >= 1e-10 Ha"
        );
        assert!(
            d_n < 1.0e-9,
            "band-growth |Delta N_e| = {d_n:.3e} e >= 1e-9 e"
        );
    }

    // (c) MPI rank independence for P in {1, 2, 4}.
    {
        let fixture = PolarDimerFixture::cubic(10.5, "SLA PZ");
        let species = fixture.species();
        let threshold_ha = 5.0e-16;
        let theta_ha = 0.015;
        let solv = water_solvation(78.4, 0.20, 5.0e-6, 0.60, 1.0e-13, true);
        let mu_e = find_charged_mu(
            &fixture,
            5.0,
            [32, 32, 32],
            Functional::LdaPz,
            solv,
            theta_ha,
            16,
            28,
            6.50,
        );
        let profile = gc_profile(threshold_ha, Preconditioning::Plain);
        let opts = gc_options(
            5.0,
            Some(16),
            threshold_ha,
            Functional::LdaPz,
            Some(solv),
            Some([32, 32, 32]),
        );

        let run_for_ranks = |ranks: usize| -> Vec<(f64, f64)> {
            simulate(ranks, |comm: &SimRank| {
                let _s = test_run_config().enter();
                let _comm_guard = install_comm(Some(Arc::new(comm.clone())));
                let mut req = Request::new(profile, gamma_kpoints());
                req.policy = Some(Policy::GrandCanonical {
                    mu_ha: mu_e,
                    theta_ha,
                    band_cap: 28,
                });
                let run = solve(
                    StartInput {
                        cell: &fixture.cell,
                        atoms: &fixture.atoms,
                        potentials: &species,
                        options: &opts,
                    },
                    req,
                )
                .unwrap()
                .run
                .into_electronic()
                .unwrap();
                assert!(run.converged && run.verification.as_ref().unwrap().passed());
                (
                    run.thermodynamics.grand_potential_ha.unwrap(),
                    run.thermodynamics.electron_count.unwrap(),
                )
            })
        };

        let ref_p1 = run_for_ranks(1);
        let (omega_1, n_1) = ref_p1[0];
        for ranks in [2usize, 4usize] {
            let results = run_for_ranks(ranks);
            for (rank, &(omega_p, n_p)) in results.iter().enumerate() {
                assert_eq!(
                    omega_p.to_bits(),
                    results[0].0.to_bits(),
                    "P={ranks} rank={rank}: ranks disagree on Omega"
                );
                assert_eq!(
                    n_p.to_bits(),
                    results[0].1.to_bits(),
                    "P={ranks} rank={rank}: ranks disagree on N_e"
                );
                let d_omega = (omega_p - omega_1).abs();
                let d_n = (n_p - n_1).abs();
                assert!(
                    d_omega < 1.0e-10,
                    "P={ranks}: |Omega(P) - Omega(1)| = {d_omega:.3e} Ha >= 1e-10 Ha"
                );
                assert!(
                    d_n < 1.0e-10,
                    "P={ranks}: |N_e(P) - N_e(1)| = {d_n:.3e} e >= 1e-10 e"
                );
            }
        }
    }
}

/// START-COMPLETENESS-227 trace (diagnostic, `#[ignore]`): part (b) of
/// `l3_7_collinear_spin_dynamic_band_growth_and_mpi_parity` (automatic band
/// growth against fixed `band_cap` bands, threshold 5e-17 Ha) with the start
/// switch off and on. Prints Omega, N_e and maps of every arm so the arm that
/// moves is visible.
#[test]
#[ignore = "diagnostic: START-COMPLETENESS-227 trace, run in release with --ignored --nocapture"]
fn start_random_trace_l3_7_band_growth() {
    let fixture = PolarDimerFixture::cubic(10.5, "SLA PZ");
    let species = fixture.species();
    let threshold_ha = 5.0e-17;
    let theta_ha = 0.025;
    let band_cap = 32;
    let solv = water_solvation(78.4, 0.25, 5.0e-6, 0.60, 1.0e-13, true);
    let mu_red = {
        let _scope = test_run_config().enter();
        find_charged_mu(
            &fixture,
            5.0,
            [32, 32, 32],
            Functional::LdaPz,
            solv,
            theta_ha,
            band_cap,
            band_cap,
            7.60,
        )
    };
    let profile = gc_profile(threshold_ha, Preconditioning::Plain);
    let mut rows = Vec::new();
    for start in ["off", "on"] {
        let _scope = RunConfig::from_pairs(&[
            ("xc_screen_negative", "off"),
            ("refscf_start_random", start),
        ])
        .unwrap()
        .enter();
        for auto in [true, false] {
            let opts = gc_options(
                5.0,
                if auto { None } else { Some(band_cap) },
                threshold_ha,
                Functional::LdaPz,
                Some(solv),
                Some([32, 32, 32]),
            );
            let mut req = Request::new(profile, gamma_kpoints());
            req.policy = Some(Policy::GrandCanonical {
                mu_ha: mu_red,
                theta_ha,
                band_cap,
            });
            if auto {
                req.band_growth = Some(BandGrowth::Automatic);
            }
            let run = solve(
                StartInput {
                    cell: &fixture.cell,
                    atoms: &fixture.atoms,
                    potentials: &species,
                    options: &opts,
                },
                req,
            )
            .unwrap()
            .run
            .into_electronic()
            .unwrap();
            let omega = run.thermodynamics.grand_potential_ha.unwrap();
            let n_e = run.thermodynamics.electron_count.unwrap();
            println!(
                "[trace l3_7] start {start} {}: converged {}, verification {}, maps {}, final bands {:?}, Omega {:.15} Ha, N_e {:.12}",
                if auto { "auto growth" } else { "fixed cap" },
                run.converged,
                run.verification.as_ref().is_some_and(|v| v.passed()),
                run.history.len(),
                run.band_growth.as_ref().map(|g| g.final_bands),
                omega,
                n_e
            );
            rows.push((omega, n_e));
        }
    }
    let (o0, n0) = rows[1];
    for (i, (o, n)) in rows.iter().enumerate() {
        println!(
            "[trace l3_7] arm {i} against start-off fixed cap: |dOmega| {:.3e} Ha, |dN_e| {:.3e}",
            (o - o0).abs(),
            (n - n0).abs()
        );
    }
}
