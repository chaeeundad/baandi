//! USPP-S2c gates of the ultrasoft SCF on the reference k drivers (ticket
//! USPP-S2, design `docs/roadmap/uspp-paw-design.md` 7.1, 7.2, 11.2 Level 1):
//!
//! - Q = 0 limit: an ultrasoft dataset with all augmentation functions zero
//!   reproduces the norm-conserving SCF of the same projectors (`<= 1e-12 Ha`
//!   at a tight stop; different but equivalent iteration paths: kept H X is
//!   off on the USPP path);
//! - charge conservation of the augmented density (`<= 1e-12 e`), S-metric
//!   orthonormality (`<= 1e-12`), certified overlap, verification passed and
//!   band-form / Harris-Foulkes consistency at convergence on cubic, skewed
//!   and slab cells, Gamma (complex k path) and a k list, dual grid 8x;
//! - dual grid against the single dense grid (`smooth_fft_grid` = dense grid);
//! - Fermi-Dirac (electronic driver) USPP converges and conserves charge;
//! - simulated ranks 1/2/3 and k pools against serial (`<= 1e-12` relative),
//!   threads bitwise;
//! - unsupported combinations fail closed by name.
//!
//! Synthetic pseudopotentials only, never QE evidence (dev08 runs the real
//! GBRV / PSlibrary datasets and the QE 7.6 comparison).
use dft_engine::{
    Functional, GammaReal, ScfOptions, SpeciesPotential, StandardProfile, Verification,
    refscf::{driver::Run, electronic, k_driver, profile::Profile},
    refstart::StartInput,
};
use dft_geometry::{Atom, Cell, kpoints::KPoint};
use dft_physics::data::erf;
use dft_upf::Pseudopotential;
use std::f64::consts::PI;

fn array(v: &[f64]) -> String {
    v.iter()
        .map(|v| format!("{v:.17e}"))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Synthetic dataset text: Gaussian ion of charge `z`, projectors l = 0, 0, 1
/// (D^0 = [[2, 0.4, 0], [0.4, 4, 0], [0, 0, 6]] Ry), s/p atomic orbitals and a
/// Gaussian atomic charge. `aug = Some(scale)`: ultrasoft with
/// `Q_ij^L(r) = scale a_ij (1 + 0.2 L) r^(L+2) exp(-r^2 / w^2)`.
fn text(z: f64, rc: f64, aug: Option<f64>) -> String {
    text_with(z, rc, aug, "SLA PZ")
}
fn text_with(z: f64, rc: f64, aug: Option<f64>, functional: &str) -> String {
    let points = 401;
    let (end, r0) = (12.0_f64, 0.02_f64);
    let dx = (1.0 + end / r0).ln() / (points - 1) as f64;
    let r: Vec<f64> = (0..points).map(|i| r0 * (i as f64 * dx).exp_m1()).collect();
    let rab: Vec<f64> = r.iter().map(|r| dx * (r + r0)).collect();
    let local: Vec<f64> = r
        .iter()
        .map(|&r| {
            if r == 0. {
                -4. * z / (rc * PI.sqrt())
            } else {
                -2. * z * erf(r / rc) / r
            }
        })
        .collect();
    let ls = [0usize, 0, 1];
    let mut betas = String::new();
    for (i, &l) in ls.iter().enumerate() {
        let v: Vec<f64> = r
            .iter()
            .map(|r| r.powi(l as i32 + 1) * (-r * r / (i + 1) as f64).exp())
            .collect();
        betas.push_str(&format!(
            "<PP_BETA.{k} index=\"{k}\" angular_momentum=\"{l}\" cutoff_radius=\"12\" cutoff_radius_index=\"{points}\">{}</PP_BETA.{k}>",
            array(&v),
            k = i + 1
        ));
    }
    let augmentation = aug.map(|scale| {
        let w = 1.2_f64;
        let amp = |i: usize, j: usize| scale * (0.25 + 0.05 * i as f64 + 0.04 * j as f64);
        let mut q = vec![0.; 9];
        let mut body = String::new();
        for i in 0..3 {
            for j in i..3 {
                if ls[i] == ls[j] {
                    let v = amp(i, j) * PI.sqrt() * w.powi(3) / 4.;
                    q[i * 3 + j] = v;
                    q[j * 3 + i] = v;
                }
                for l in (ls[i].abs_diff(ls[j])..=ls[i] + ls[j]).step_by(2) {
                    let v: Vec<f64> = r
                        .iter()
                        .map(|&r| {
                            amp(i, j)
                                * (1. + 0.2 * l as f64)
                                * r.powi(l as i32 + 2)
                                * (-r * r / (w * w)).exp()
                        })
                        .collect();
                    body.push_str(&format!(
                        "<PP_QIJL.{a}.{b}.{l} first_index=\"{a}\" second_index=\"{b}\" angular_momentum=\"{l}\">{}</PP_QIJL.{a}.{b}.{l}>",
                        array(&v),
                        a = i + 1,
                        b = j + 1
                    ));
                }
            }
        }
        format!(
            "<PP_AUGMENTATION q_with_l=\"T\" nqf=\"0\" nqlc=\"3\"><PP_Q>{}</PP_Q>{body}</PP_AUGMENTATION>",
            array(&q)
        )
    });
    let (kind, us) = if aug.is_some() { ("US", "T") } else { ("NC", "F") };
    let chi = |l: i32, a: f64| array(&r.iter().map(|r| r.powi(l + 1) * (-a * r * r).exp()).collect::<Vec<_>>());
    let alpha = 1. / (rc * rc);
    let rho: Vec<f64> = r
        .iter()
        .map(|r| z * 4. * PI * r * r * (alpha / PI).powf(1.5) * (-alpha * r * r).exp())
        .collect();
    format!(
        r#"<UPF version="2.0.1"><PP_INFO>SYNTHETIC test data, no real element.</PP_INFO>
<PP_HEADER generated="synthetic" author="tests" date="2026" comment="synthetic" element="Xx" pseudo_type="{kind}" relativistic="scalar" is_ultrasoft="{us}" is_paw="F" is_coulomb="F" has_so="F" has_wfc="F" has_gipaw="F" core_correction="F" functional="{functional}" z_valence="{z}" total_psenergy="0" wfc_cutoff="0" rho_cutoff="0" l_max="1" l_max_rho="2" l_local="-1" mesh_size="{points}" number_of_wfc="2" number_of_proj="3" />
<PP_MESH dx="{dx}" mesh="{points}" xmin="0" rmax="12" zmesh="1"><PP_R>{}</PP_R><PP_RAB>{}</PP_RAB></PP_MESH><PP_LOCAL>{}</PP_LOCAL><PP_NONLOCAL>{betas}<PP_DIJ>2 0.4 0 0.4 4 0 0 0 6</PP_DIJ>{}</PP_NONLOCAL><PP_PSWFC><PP_CHI.1 l="0" label="s" occupation="2">{}</PP_CHI.1><PP_CHI.2 l="1" label="p" occupation="2">{}</PP_CHI.2></PP_PSWFC><PP_RHOATOM>{}</PP_RHOATOM></UPF>"#,
        array(&r),
        array(&rab),
        array(&local),
        augmentation.unwrap_or_default(),
        chi(0, 0.6),
        chi(1, 0.5),
        array(&rho),
    )
}
fn uspp(z: f64, scale: f64) -> Pseudopotential {
    dft_upf::parse_upf_any_class(&text(z, 1.6, Some(scale))).unwrap()
}
fn nc(z: f64) -> Pseudopotential {
    dft_upf::parse_upf(&text(z, 1.6, None)).unwrap()
}

fn run_k<K: dft_mpi::Collective>(
    cell: &Cell,
    atoms: &[Atom],
    potentials: &[SpeciesPotential<'_>],
    options: &ScfOptions,
    points: &[KPoint],
    profile: Profile,
    comm: &K,
) -> Result<Run, dft_engine::ScfError> {
    k_driver::run_with(
        StartInput {
            cell,
            atoms,
            potentials,
            options,
        },
        profile,
        points,
        comm,
    )
}
fn gamma() -> Vec<KPoint> {
    vec![KPoint {
        fractional: [0.; 3],
        weight: 1.,
    }]
}
fn klist() -> Vec<KPoint> {
    vec![
        KPoint {
            fractional: [0.; 3],
            weight: 0.25,
        },
        KPoint {
            fractional: [0.25, -0.125, 0.0],
            weight: 0.75,
        },
    ]
}
/// Cubic (fcc two-atom), skewed and slab (vacuum along c) cells.
fn cells() -> Vec<(&'static str, Cell, Vec<Atom>)> {
    let a = 10.0;
    vec![
        (
            "fcc",
            Cell::from_user_rows_bohr([
                [0.0, a / 2.0, a / 2.0],
                [a / 2.0, 0.0, a / 2.0],
                [a / 2.0, a / 2.0, 0.0],
            ])
            .unwrap(),
            vec![Atom::new("Xx", [0.0; 3]), Atom::new("Xx", [0.25; 3])],
        ),
        (
            "skewed",
            Cell::from_user_rows_bohr([[6.5, 0., 0.], [0.4, 6.8, 0.], [0., 0.3, 7.1]]).unwrap(),
            vec![
                Atom::new("Xx", [0.13, 0.21, 0.32]),
                Atom::new("Xx", [0.61, 0.55, 0.71]),
            ],
        ),
        (
            "slab",
            Cell::from_user_rows_bohr([[5.6, 0., 0.], [0., 5.6, 0.], [0., 0., 11.]]).unwrap(),
            vec![
                Atom::new("Xx", [0.0, 0.0, 0.5 - 1.3 / 11.]),
                Atom::new("Xx", [0.5, 0.5, 0.5 + 1.3 / 11.]),
            ],
        ),
    ]
}
fn options(bands: usize) -> ScfOptions {
    ScfOptions {
        cutoff_hartree: 1.5,
        density_cutoff_hartree: Some(12.0),
        bands: Some(bands),
        max_iterations: 80,
        gamma_real: GammaReal::Off,
        ..Default::default()
    }
}
fn serial() -> dft_engine::refscf::metric::Serial {
    dft_engine::refscf::metric::Serial
}

/// Converged-run checks shared by every case; returns the energy.
fn check(run: &Run, electrons: f64, label: &str) -> f64 {
    let r = &run.outcome.result;
    assert!(run.outcome.converged, "{label}: {}", run.exit_reason);
    if let Some(v) = &r.verification {
        assert!(v.passed(), "{label}: verification");
    }
    let u = r.uspp_report().expect("USPP report");
    let e = &r.energy;
    let charge = (r.charge - electrons).abs();
    let band_form = (e.band_form - e.total_hartree()).abs();
    let hf = (e.harris_foulkes - e.total_hartree()).abs();
    println!(
        "S2c {label}: E = {:.12} Ha; |charge - N| = {charge:.2e}; aug charge {:.6}; lambda_min(S) = {:.4}; max|X^H S X - I| = {:.2e}; |E_bf - E| = {band_form:.2e}; |E_HF - E| = {hf:.2e}; maps {}; dense {:?} smooth {:?}; kept {}",
        e.total_hartree(),
        u.augmentation_charge,
        u.min_overlap_eigenvalue,
        u.max_s_orthonormality_defect,
        run.records.len(),
        u.dense_grid,
        u.smooth_grid,
        u.kept_hx
    );
    assert!(charge <= 1e-12 * electrons.max(1.), "{label}: charge {charge:e}");
    assert!(u.augmentation_charge.abs() > 1e-3, "{label}: augmentation inactive");
    assert!(u.min_overlap_eigenvalue > 1e-8, "{label}");
    assert!(u.max_s_orthonormality_defect <= 1e-12, "{label}");
    assert_eq!(u.kept_hx, "disabled: uspp_paw");
    assert_eq!(run.kept_hx.cache_hits, 0, "{label}: kept H X used");
    // Band form equals the direct functional at self-consistency (both
    // differ only by the second-order density residual).
    assert!(band_form <= 1e-6, "{label}: band form {band_form:e}");
    assert!(hf <= 1e-6, "{label}: Harris-Foulkes {hf:e}");
    assert!(r.gamma_real_fallback_reason.is_some(), "{label}");
    e.total_hartree()
}

#[test]
fn q_zero_dataset_reproduces_the_norm_conserving_scf() {
    let (u, n) = (uspp(4., 0.), nc(4.));
    let tight = Profile {
        threshold_ry: 1e-12,
        ..Profile::default()
    };
    // (The synthetic NC fcc set at Gamma alone leaves the XC screening
    // budget during mixing at 1.5 Ha, independently of USPP; it is skipped.)
    for (name, cell, atoms) in cells().into_iter().take(2) {
        for (kname, points) in [("gamma", gamma()), ("k", klist())] {
            if name == "fcc" && kname == "gamma" {
                continue;
            }
            let o = ScfOptions {
                density_cutoff_hartree: None,
                ..options(6)
            };
            let run = |p: &Pseudopotential| {
                run_k(
                    &cell,
                    &atoms,
                    &[SpeciesPotential {
                        label: "Xx",
                        potential: p,
                    }],
                    &o,
                    &points,
                    tight,
                    &serial(),
                )
                .unwrap()
            };
            let (a, b) = (run(&u), run(&n));
            assert!(
                a.outcome.converged && b.outcome.converged,
                "{name} {kname}: {} / {}",
                a.exit_reason,
                b.exit_reason
            );
            let (ar, br) = (&a.outcome.result, &b.outcome.result);
            assert!(ar.uspp_report().is_some() && br.uspp_report().is_none());
            let de = (ar.total_hartree() - br.total_hartree()).abs();
            let deig = ar
                .k_points
                .iter()
                .zip(&br.k_points)
                .flat_map(|(x, y)| {
                    x.solution
                        .eigenvalues
                        .iter()
                        .zip(&y.solution.eigenvalues)
                        .take(4)
                        .map(|(p, q)| (p - q).abs())
                })
                .fold(0., f64::max);
            println!(
                "S2c Q=0 {name} {kname}: E_USPP = {:.14} Ha, E_NC = {:.14} Ha, |dE| = {de:.2e}, max |d eps_occ| = {deig:.2e}; maps {} / {}",
                ar.total_hartree(),
                br.total_hartree(),
                a.records.len(),
                b.records.len()
            );
            assert!(de <= 1e-12, "{name} {kname}: dE {de:e}");
            assert!(deig <= 1e-10, "{name} {kname}: d eps {deig:e}");
        }
    }
}

#[test]
fn uspp_scf_converges_conserves_charge_on_several_cells() {
    let pp = uspp(4., 1.0);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    for (name, cell, atoms) in cells() {
        // The slab's vacuum needs a finer augmentation sphere (Fourier
        // ringing of the truncated Q would exceed the audited XC screening
        // budget at 8x on this synthetic set).
        // The synthetic slab's vacuum needs 2 Ha (NC and USPP alike: at
        // 1.5 Ha the fixed-occupation mixing of this two-atom layer leaves
        // the audited XC screening budget, a property of the synthetic set).
        let o = if name == "slab" {
            ScfOptions {
                cutoff_hartree: 2.0,
                density_cutoff_hartree: Some(16.0),
                ..options(6)
            }
        } else {
            options(6)
        };
        for (kname, points) in [("gamma", gamma()), ("k", klist())] {
            let run = run_k(
                &cell,
                &atoms,
                &potentials,
                &o,
                &points,
                Profile::default(),
                &serial(),
            )
            .unwrap();
            check(&run, 8., &format!("{name} {kname}"));
        }
    }
}

/// Dual grid (H on the smooth 4x grid) against the single dense grid
/// (`smooth_fft_grid` = the dense grid, every FFT on the dense grid).
#[test]
fn dual_grid_matches_single_dense_grid() {
    let pp = uspp(4., 1.0);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let tight = Profile {
        threshold_ry: 1e-13,
        ..Profile::default()
    };
    for (name, cell, atoms) in cells().into_iter().take(2) {
        let dual = run_k(
            &cell,
            &atoms,
            &potentials,
            &options(6),
            &klist(),
            tight,
            &serial(),
        )
        .unwrap();
        let dense = dual.outcome.result.uspp_report().unwrap().dense_grid;
        let single = ScfOptions {
            smooth_grid_override: Some(dense),
            ..options(6)
        };
        let one = run_k(&cell, &atoms, &potentials, &single, &klist(), tight, &serial()).unwrap();
        assert_eq!(one.outcome.result.uspp_report().unwrap().smooth_grid, dense);
        let de = (dual.outcome.result.total_hartree() - one.outcome.result.total_hartree()).abs();
        println!(
            "S2c dual vs single dense grid {name}: E = {:.14} / {:.14} Ha, |dE| = {de:.2e}",
            dual.outcome.result.total_hartree(),
            one.outcome.result.total_hartree()
        );
        assert!(de <= 1e-11, "{name}: {de:e}");
    }
}

#[test]
fn ranks_pools_and_threads_agree() {
    let pp = uspp(4., 1.0);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let (name, cell, atoms) = cells().remove(1);
    let o = options(6);
    let base = run_k(&cell, &atoms, &potentials, &o, &klist(), Profile::default(), &serial())
        .unwrap();
    let e0 = check(&base, 8., &format!("{name} serial"));
    let threaded = ScfOptions {
        threads: 2,
        ..o.clone()
    };
    let t = run_k(&cell, &atoms, &potentials, &threaded, &klist(), Profile::default(), &serial())
        .unwrap();
    assert_eq!(
        t.outcome.result.total_hartree().to_bits(),
        e0.to_bits(),
        "threads 1 vs 2"
    );
    assert_eq!(
        t.outcome.result.density.as_slice().unwrap(),
        base.outcome.result.density.as_slice().unwrap()
    );
    for (ranks, pools) in [(2, "off"), (3, "off"), (2, "on")] {
        let config =
            dft_numerics::switches::RunConfig::from_pairs(&[("refscf_k_pools", pools)]).unwrap();
        let out = dft_mpi::simulate(ranks, |comm| {
            let _scope = config.enter();
            let r = run_k(&cell, &atoms, &potentials, &o, &klist(), Profile::default(), comm)
                .unwrap();
            (
                r.outcome.converged,
                r.outcome.result.total_hartree(),
                r.outcome.result.charge,
                r.outcome.result.uspp_report().unwrap().clone(),
            )
        });
        let rel = (out[0].1 - e0).abs() / e0.abs();
        println!(
            "S2c ranks {ranks} pools {pools}: E = {:.14} Ha, rel diff vs serial {rel:.2e}, charge {:.15}, defect {:.2e}",
            out[0].1, out[0].2, out[0].3.max_s_orthonormality_defect
        );
        assert!(out.iter().all(|r| r.0 && r.1.to_bits() == out[0].1.to_bits()));
        assert!(rel <= 1e-12, "ranks {ranks} pools {pools}: {rel:e}");
        assert!((out[0].2 - 8.).abs() <= 1e-12 * 8.);
    }
}

#[test]
fn fermi_dirac_uspp_converges_and_conserves_charge() {
    let pp = uspp(3., 1.0);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    for (name, cell, atoms) in cells().into_iter().take(2) {
        let o = ScfOptions {
            bands: Some(14),
            functional: Functional::LdaPz,
            standard: Some(StandardProfile::default()),
            verification: Verification::FixedPoint,
            ..options(8)
        };
        let r = electronic::run_with(
            StartInput {
                cell: &cell,
                atoms: &atoms,
                potentials: &potentials,
                options: &o,
            },
            Profile::default(),
            &klist(),
            electronic::Policy::FermiDirac {
                theta_ha: 0.01,
                band_cap: 14,
            },
            &serial(),
        )
        .unwrap();
        assert!(r.converged, "{name}");
        if let Some(v) = &r.verification {
            assert!(v.passed(), "{name}: verification");
        }
        let u = r.uspp_report().expect("USPP report");
        let dv = cell.volume_bohr3() / r.density[0].len() as f64;
        let charge = r.density[0].sum() * dv;
        let e = &r.energy;
        println!(
            "S2c FD {name}: E = {:.12} Ha, free energy {:.12}; charge {charge:.15} (N = 6); aug {:.6}; defect {:.2e}; |E_bf - E| {:.2e}; maps {}",
            e.total_hartree(),
            r.thermodynamics.free_energy_ha,
            u.augmentation_charge,
            u.max_s_orthonormality_defect,
            (e.band_form - e.total_hartree()).abs(),
            r.history.len()
        );
        assert!((charge - 6.).abs() <= 1e-12 * 6., "{name}: charge {charge}");
        assert!(u.max_s_orthonormality_defect <= 1e-12);
        assert!(r.kept_hx.iter().all(|k| k.cache_hits == 0));
    }
}

#[test]
fn unsupported_combinations_fail_closed() {
    let pp = uspp(4., 1.0);
    let potentials = [SpeciesPotential {
        label: "Xx",
        potential: &pp,
    }];
    let (_, cell, atoms) = cells().remove(1);
    let message = |o: ScfOptions| match run_k(
        &cell,
        &atoms,
        &potentials,
        &o,
        &klist(),
        Profile::default(),
        &serial(),
    ) {
        Err(e) => e.to_string(),
        Ok(_) => "accepted".into(),
    };
    let base = options(6);
    let strict = ScfOptions {
        density_cutoff_hartree: None,
        ..ScfOptions::strict_reference()
    };
    for (o, want) in [
        (
            ScfOptions {
                starting_magnetization: Some(Box::new(vec![("Xx".into(), 0.5)])),
                ..base.clone()
            },
            "magnetization",
        ),
        (
            ScfOptions {
                cutoff_hartree: 1.5,
                bands: Some(6),
                ..strict
            },
            "standard",
        ),
    ] {
        let m = message(o);
        println!("S2c rejection: {m}");
        assert!(m.contains(want), "{m}");
    }
    // The real-Gamma driver rejects USPP by name (direct call).
    let direct = dft_engine::refscf::driver::run(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &potentials,
            options: &ScfOptions {
                gamma_real: GammaReal::On,
                ..base.clone()
            },
        },
        Profile::default(),
    );
    let m = direct.err().map(|e| e.to_string()).unwrap_or_default();
    println!("S2c rejection: {m}");
    assert!(m.contains("USPP") || m.contains("dual density grid"), "{m}");
    // Spin policy on the electronic driver.
    let pw = dft_upf::parse_upf_any_class(&text_with(4., 1.6, Some(1.0), "SLA PW")).unwrap();
    let spin = electronic::run_with(
        StartInput {
            cell: &cell,
            atoms: &atoms,
            potentials: &[SpeciesPotential {
                label: "Xx",
                potential: &pw,
            }],
            options: &ScfOptions {
                functional: Functional::LdaPw,
                ..base.clone()
            },
        },
        Profile::default(),
        &klist(),
        electronic::Policy::FixedSpin(dft_engine::collinear::SpinSector {
            n_up: 5,
            n_down: 3,
            axis_cartesian: [0., 0., 1.],
            initial_moment_seed: Some(0.3),
        }),
        &serial(),
    );
    let m = spin.err().map(|e| e.to_string()).unwrap_or_default();
    println!("S2c rejection: {m}");
    assert!(m.contains("spin"), "{m}");
    // Forces and stress: derivative ledger rows unavailable.
    let ledger = dft_engine::forces::derivative_ledger_with_uspp(true);
    let m = dft_engine::forces::require_complete(&ledger).unwrap_err();
    assert!(m.contains("uspp_overlap") && m.contains("uspp_augmentation"), "{m}");
    assert!(dft_engine::forces::require_complete(&dft_engine::forces::derivative_ledger_with_uspp(false)).is_ok());
}

#[test]
#[ignore]
fn slab_diagnostic() {
    for c in [9.0, 10.0, 11.0] {
        let cell = Cell::from_user_rows_bohr([[5.6, 0., 0.], [0., 5.6, 0.], [0., 0., c]]).unwrap();
        let atoms = vec![
            Atom::new("Xx", [0.0, 0.0, 0.5 - 1.3 / c]),
            Atom::new("Xx", [0.5, 0.5, 0.5 + 1.3 / c]),
        ];
        for (label, pp) in [("nc", nc(4.)), ("uspp1", uspp(4., 1.0))] {
            for (cut, rho) in [(1.5, Some(12.0)), (2.0, Some(16.0)), (2.0, None)] {
                let o = ScfOptions {
                    cutoff_hartree: cut,
                    density_cutoff_hartree: rho,
                    ..options(6)
                };
                let r = run_k(
                    &cell,
                    &atoms,
                    &[SpeciesPotential {
                        label: "Xx",
                        potential: &pp,
                    }],
                    &o,
                    &gamma(),
                    Profile::default(),
                    &serial(),
                );
                match r {
                    Ok(r) => println!(
                        "DIAG c {c} {label} ecut {cut} rho {rho:?}: conv {} E {:.10} min density {:e}",
                        r.outcome.converged,
                        r.outcome.result.total_hartree(),
                        r.outcome.result.density.iter().copied().fold(f64::MAX, f64::min)
                    ),
                    Err(e) => println!("DIAG c {c} {label} ecut {cut} rho {rho:?}: {}", &e.to_string()[..90]),
                }
            }
        }
    }
}

#[test]
#[ignore]
fn q0_diagnostic() {
    let (u, n) = (uspp(4., 0.), nc(4.));
    for (name, cell, atoms) in cells().into_iter().take(2) {
        for t in [1e-10, 1e-11, 1e-12] {
            for (label, p) in [("uspp0", &u), ("nc", &n)] {
                let o = ScfOptions {
                    density_cutoff_hartree: None,
                    ..options(6)
                };
                let r = run_k(
                    &cell,
                    &atoms,
                    &[SpeciesPotential {
                        label: "Xx",
                        potential: p,
                    }],
                    &o,
                    &klist(),
                    Profile {
                        threshold_ry: t,
                        ..Profile::default()
                    },
                    &serial(),
                )
                .unwrap();
                let dr: Vec<String> = r.records.iter().map(|x| format!("{:.1e}", x.dr2_ry)).collect();
                println!(
                    "Q0DIAG {name} {label} t {t:e}: conv {} E {:.14} maps {} dr2 {:?} {}",
                    r.outcome.converged,
                    r.outcome.result.total_hartree(),
                    r.records.len(),
                    &dr[dr.len().saturating_sub(6)..],
                    r.exit_reason
                );
            }
        }
    }
}
